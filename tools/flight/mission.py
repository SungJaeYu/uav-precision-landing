"""Run one x500 marker-guided landing with separate Gazebo truth capture."""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
import json
from math import hypot, isfinite
from pathlib import Path
from queue import Empty
import signal
import sys
from threading import Lock
import time

import cv2
import numpy as np
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.contacts_pb2 import Contacts
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

from geometry import camera_pose_ned, velocity_request
from evidence_writer import ControlTiming, EvidenceWriter
from handoff import LandingDwell
from perception_worker import PerceptionWorker, create_detector
from scene import CAMERA_TOPIC, PAD_CONTACT_TOPIC, ROOT, VEHICLE, WORLD
from vehicle import Vehicle
from watchdog import (
    OBSERVATION_LIFETIME_NS, DecisionBridge, LeaseExpiration, VelocityWatchdog,
    drain_after_shutdown, frame_rejection, guidance_fault,
)

sys.path.insert(0, str(ROOT))
from vision.observation import Frame, Observer


NANOSECONDS = 1_000_000_000
# Camera is 0.13 m below the body. At 0.95 m body height, the vertical
# half-image spans ~0.33 m at the pad (240 px / 600 px × 0.82 m optical height).
# This is the handoff threshold; C++ observation gates and terminal acceptance
# use the existing 200 ms / 0.10 m and acceptance.json limits.
LAND_HANDOFF_HEIGHT_M = 0.95
TERMINAL_APPROACH_HEIGHT_M = 1.30
TERMINAL_APPROACH_SPEED_M_S = 0.16
LAND_HANDOFF_DWELL_NS = 300_000_000
LAND_HANDOFF_MIN_DISTINCT_FRAMES = 3
ATTITUDE_LIFETIME_S = 0.2
BLACKOUT_MIN_DESCENT_SPEED_M_S = 0.12


def stamp_ns(stamp):
    return stamp.sec * NANOSECONDS + stamp.nsec


class Gazebo:
    def __init__(self):
        self.node = Node()
        self.lock = Lock()
        self.clock_ns = 0
        self.last_image = None
        self.frame_id = 0
        self.image_epoch = 0
        self.truth = deque(maxlen=500)
        self.last_truth_ns = -1
        self.contacts = deque(maxlen=500)
        self.last_contact_ns = -1
        self.reset = False
        self.capture_gap = False
        for message, topic, handler in [
            (Clock, f"/world/{WORLD}/clock", self.on_clock),
            (Image, CAMERA_TOPIC, self.on_image),
            (Pose_V, f"/world/{WORLD}/dynamic_pose/info", self.on_poses),
            (Contacts, PAD_CONTACT_TOPIC, self.on_contact),
        ]:
            if not self.node.subscribe(message, topic, handler):
                raise RuntimeError(f"could not subscribe to {topic}")

    def on_clock(self, message):
        current = stamp_ns(message.sim)
        with self.lock:
            self.reset |= current < self.clock_ns
            self.clock_ns = current

    def on_image(self, message):
        with self.lock:
            self.frame_id += 1
            stamp = stamp_ns(message.header.stamp)
            frame = Frame(1, self.image_epoch, self.frame_id, stamp,
                          max(stamp, self.clock_ns), "simulation")
            self.last_image = frame, time.monotonic(), message

    def restart_image_epoch(self):
        with self.lock:
            self.image_epoch += 1
            self.last_image = None
            return self.image_epoch

    def on_poses(self, message):
        for pose in message.pose:
            if pose.name != VEHICLE:
                continue
            stamp = stamp_ns(message.header.stamp)
            with self.lock:
                if stamp > self.last_truth_ns:
                    self.capture_gap |= len(self.truth) == self.truth.maxlen
                    self.last_truth_ns = stamp
                    self.truth.append((stamp, pose.position.x, pose.position.y, pose.position.z))
            break

    def on_contact(self, message):
        for contact in message.contact:
            first, second = contact.collision1, contact.collision2
            vehicles_known = first.name and second.name
            if vehicles_known and not any(VEHICLE in collision.name for collision in (first, second)):
                continue
            stamp = stamp_ns(contact.header.stamp) or stamp_ns(message.header.stamp)
            with self.lock:
                if stamp > 0 and stamp >= self.last_contact_ns:
                    self.capture_gap |= len(self.contacts) == self.contacts.maxlen
                    self.contacts.append((
                        stamp, first.name, first.id, second.name, second.id,
                        "collision_name" if vehicles_known else "pad_sensor",
                    ))
                    self.last_contact_ns = stamp

    def snapshot(self):
        with self.lock:
            records = list(self.truth)
            contacts = list(self.contacts)
            self.truth.clear()
            self.contacts.clear()
            return self.clock_ns, self.last_image, records, contacts, self.reset, self.capture_gap


class Evidence:
    def __init__(self, sink, truth, events, decisions, contacts, frames, safety, timing, lease, out):
        self.sink = sink
        self.truth = sink.csv(truth)
        self.events = sink.csv(events)
        self.decisions = sink.csv(decisions)
        self.contacts = sink.csv(contacts)
        self.frames = sink.csv(frames)
        self.safety = sink.csv(safety)
        self.timing = ControlTiming(sink.csv(timing))
        self.lease = sink.csv(lease)
        self.lease.writerow(["recorded_sim_s", *LeaseExpiration._fields])
        self.output = out
        self.frame_dir = out / "camera"
        self.frame_dir.mkdir(exist_ok=True)
        self.last_saved_frame_ns = -NANOSECONDS
        self.saved_first_valid = False
        self.truth.writerow(["sim_time_s", "x_m", "y_m", "z_m"])
        self.events.writerow(["sim_time_s", "source", "event", "value"])
        self.decisions.writerow(["sim_time_s", "frame_id", "frame_age_ms", "observation_reason",
                                 "state", "decision_reason", "north_m", "east_m", "down_m",
                                 "vn_m_s", "ve_m_s", "vd_m_s"])
        self.contacts.writerow(["sim_time_s", "collision1_name", "collision1_id",
                                "collision2_name", "collision2_id", "identified_by"])
        self.frames.writerow(["captured_sim_s", "frame_id", "path", "roll_rad",
                              "pitch_rad", "yaw_rad", "phase"])
        self.safety.writerow(["recorded_sim_s", "sent_monotonic_s", "cause", "vd_m_s"])
        self.clock_ns = 0
        self.states = {}

    def event(self, source, event, value):
        key = source, event
        if self.states.get(key) != value:
            self.states[key] = value
            self.events.writerow([self.clock_ns / NANOSECONDS, source, event, value])


    def camera(self, image, attitude, phase, valid=False):
        frame, _, message = image
        save_periodic = frame.captured_ns - self.last_saved_frame_ns >= NANOSECONDS // 3
        save_first_valid = valid and not self.saved_first_valid
        if not save_periodic and not save_first_valid:
            return
        path = self.frame_dir / (
            "first-valid.png" if save_first_valid else f"{frame.frame_id:07d}.jpg"
        )
        saved = self.sink.submit(self._write_camera, message, path, frame, attitude, phase,
                                 camera=True)
        self.last_saved_frame_ns = frame.captured_ns
        self.saved_first_valid |= save_first_valid and saved

    def _write_camera(self, message, path, frame, attitude, phase):
        rgb = image_pixels(message)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 82]):
            raise RuntimeError(f"could not save camera evidence to {path}")
        self.frames.writer.writerow([frame.captured_ns / NANOSECONDS, frame.frame_id,
                                     str(path.relative_to(self.output)), *attitude, phase])


def image_pixels(message):
    if message.width != 640 or message.height != 480 or message.step != 640 * 3:
        raise RuntimeError("camera dimensions or format do not match calibration")
    return np.frombuffer(message.data, dtype=np.uint8).reshape(480, 640, 3)


def raw_observation(observer, image, attitude):
    frame, received, message = image
    gray = cv2.cvtColor(image_pixels(message), cv2.COLOR_RGB2GRAY)
    if isinstance(observer, PerceptionWorker):
        return observer.observe((gray, frame, attitude)), received
    observer.camera_to_ned, observer.camera_origin_ned = (
        np.asarray(value) for value in camera_pose_ned(*attitude)
    )
    return observer.observe(gray, frame), received


def log_expirations(watchdog, evidence):
    while True:
        try:
            expiration = watchdog.expirations.get_nowait()
        except Empty:
            return
        sim_s = evidence.clock_ns / NANOSECONDS
        if expiration.zero_send_returned_s is not None:
            evidence.safety.writerow([sim_s, expiration.decision_s, expiration.cause, 0])
        evidence.lease.writerow([sim_s, *expiration])


def finish_evidence(watchdog, evidence):
    if evidence.sink.error:
        return
    if watchdog.expired:
        evidence.event("watchdog", "velocity_intent_expired", "true")
    evidence.timing.flush()
    log_expirations(watchdog, evidence)


def run(gazebo, vehicle, observer, bridge, watchdog, evidence, max_sim_s, blackout_s, injected_fault):
    wall_started = time.monotonic()
    started_ns = None
    home = None
    last_stream_request = last_mission_command = float("-inf")
    phase = "prepare"
    last_frame_id = 0
    last_observation = None
    received = float("-inf")
    landing_dwell = LandingDwell(
        LAND_HANDOFF_DWELL_NS, LAND_HANDOFF_MIN_DISTINCT_FRAMES, OBSERVATION_LIFETIME_NS,
    )
    was_airborne = False
    land_handoff_observed = False
    first_airborne_ns = None
    blackout_start_ns = None
    blackout_end_ns = None
    blackout_recovered = False
    injected = False
    passive_mode_changed_ns = None
    image_epoch = 0
    replayed_image = None
    replay_until_ns = 0
    recovery_pending = False
    reached_deadline = False
    while time.monotonic() - wall_started < 180:
        tick = time.monotonic()
        evidence.timing.start("snapshot", tick, tick)
        now_ns, image, truth, contacts, reset, capture_gap = gazebo.snapshot()
        evidence.timing.begin(tick, now_ns / NANOSECONDS, phase)
        evidence.timing.mark("snapshot", tick)
        queue_started = time.monotonic()
        evidence.timing.start("evidence_queue", queue_started)
        if capture_gap:
            evidence.sink.error = "Gazebo truth or contact capture buffer overflow"
            raise RuntimeError(evidence.sink.error)
        if now_ns:
            evidence.clock_ns = max(evidence.clock_ns, now_ns)
            if started_ns is None:
                started_ns = now_ns
            if reset:
                evidence.event("gazebo", "reset", "true")
                raise RuntimeError("Gazebo clock reset")
            evidence.truth.writerows([
                (stamp / NANOSECONDS, x, y, z) for stamp, x, y, z in truth
            ])
        log_expirations(watchdog, evidence)
        evidence.timing.mark("evidence_queue", queue_started)
        with evidence.timing.measure("telemetry"):
            vehicle.poll(tick, evidence.event)
        if vehicle.landed is False and now_ns and first_airborne_ns is None:
            first_airborne_ns = now_ns
        if first_airborne_ns is not None:
            contacts_after_takeoff = [
                (stamp / NANOSECONDS, *contact)
                for stamp, *contact in contacts if stamp > first_airborne_ns
            ]
            if contacts_after_takeoff:
                evidence.contacts.writerows(contacts_after_takeoff)
                evidence.event("gazebo", "pad_contact", "true")
        if vehicle.heartbeat and tick - last_stream_request >= 5:
            vehicle.request_streams()
            last_stream_request = tick
        if started_ns is not None and (now_ns - started_ns) / NANOSECONDS > max_sim_s:
            reached_deadline = True
            break
        position = vehicle.position
        if phase == "prepare" and now_ns and position and image and vehicle.landed is True:
            home = (position.x, position.y, position.z - 2.8)
            warm_until = tick + 1.5
            phase = "takeoff"
            evidence.event("controller", "phase", phase)
        if phase == "takeoff":
            vehicle.setpoint(position=home)
            if tick >= warm_until and tick - last_mission_command > 1:
                if vehicle.mode != "OFFBOARD":
                    vehicle.offboard()
                elif not vehicle.armed:
                    vehicle.arm()
                last_mission_command = tick
            if (vehicle.armed and vehicle.mode == "OFFBOARD" and vehicle.landed is False
                    and abs(position.z - home[2]) < 0.12 and abs(position.vz) < 0.15):
                was_airborne = True
                phase = "guidance"
                evidence.event("controller", "phase", phase)
        if phase == "passive_stream_loss":
            if passive_mode_changed_ns is None and vehicle.mode != "OFFBOARD":
                passive_mode_changed_ns = now_ns
                evidence.event("watchdog", "px4_mode_after_stream_loss", vehicle.mode)
            if passive_mode_changed_ns is not None and vehicle.landed is True and not vehicle.armed:
                evidence.event("watchdog", "stream_loss_grounded", "true")
                return
            if passive_mode_changed_ns is not None and now_ns - passive_mode_changed_ns >= 5 * NANOSECONDS:
                evidence.event("watchdog", "stream_loss_capture_complete", "true")
                return
        if phase != "guidance" and image and vehicle.attitude:
            evidence.camera(image, vehicle.attitude, phase)
        if phase == "guidance":
            fault = guidance_fault(vehicle, tick)
            if fault:
                evidence.event("watchdog", "guidance_abort", fault)
                raise RuntimeError(fault)
            if injected and injected_fault == "px4_mode_loss":
                time.sleep(max(0.0, 0.05 - (time.monotonic() - tick)))
                continue
            attitude_received = vehicle.received.get("ATTITUDE", float("-inf"))
            fresh_attitude = tick - attitude_received < ATTITUDE_LIFETIME_S
            if replayed_image is not None and now_ns < replay_until_ns:
                image = replayed_image
            supply_frame = True
            if recovery_pending and now_ns >= replay_until_ns:
                supply_frame = bool(image) and image[0].captured_ns >= replay_until_ns
            if blackout_start_ns is not None:
                if now_ns < blackout_end_ns:
                    evidence.event("controller", "image_blackout", "active")
                    last_observation = None
                    supply_frame = False
                elif not blackout_recovered:
                    evidence.event("controller", "image_blackout", "complete")
                    supply_frame = bool(image) and image[0].captured_ns >= blackout_end_ns
            rejection = "missing_frame"
            if image and fresh_attitude and supply_frame:
                rejection = frame_rejection(
                    image[0], now_ns, last_frame_id, run_id=1, epoch=image_epoch,
                )
                if rejection is None:
                    last_frame_id = image[0].frame_id
                    with evidence.timing.measure("perception"):
                        last_observation, received = raw_observation(observer, image, vehicle.attitude)
                    if last_observation is None:
                        rejection = "perception_worker_pending"
                    else:
                        evidence.camera(image, vehicle.attitude, phase, valid=last_observation["valid"])
                elif rejection in ("expired_image", "wrong_image_epoch"):
                    last_observation = None
                    evidence.event("watchdog", "image_rejected", rejection)
            offset = None
            captured_ms = -1
            observation_reason = rejection
            if not supply_frame:
                observation_reason = ("injected_image_blackout" if blackout_start_ns is not None
                                      else "awaiting_post_fault_image")
            if last_observation is not None:
                observation_reason = last_observation["reason"]
                if fresh_attitude and tick - received < 0.25 and last_observation["valid"]:
                    offset = last_observation["offset_ned_m"]
                    captured_ms = last_observation["frame"]["captured_ns"] // 1_000_000
            now_ms = now_ns // 1_000_000
            center = hypot(*offset[:2]) if offset is not None else 0
            with evidence.timing.measure("decision"):
                state, descend, reason = bridge.decide(now_ms, captured_ms, center)
            descent_allowed = state == "Descend" and descend == "1"
            velocity = velocity_request(state, descent_allowed, offset)
            if offset is not None and offset[2] <= TERMINAL_APPROACH_HEIGHT_M:
                down_limit = (0.0 if offset[2] <= LAND_HANDOFF_HEIGHT_M
                              else TERMINAL_APPROACH_SPEED_M_S)
                velocity = (*velocity[:2], min(velocity[2], down_limit))
            remaining_s = None
            valid_until = float("-inf")
            capture_ns = None
            if offset is not None:
                capture_ns = last_observation["frame"]["captured_ns"]
                clock_age = (now_ns - capture_ns) / NANOSECONDS
                after_decision = time.monotonic()
                age_s = max(clock_age + after_decision - tick, after_decision - received)
                remaining_s = min(
                    OBSERVATION_LIFETIME_NS / NANOSECONDS - age_s,
                    ATTITUDE_LIFETIME_S - (after_decision - attitude_received),
                )
                valid_until = after_decision + remaining_s
            with evidence.timing.measure("setpoint"):
                velocity = watchdog.publish(velocity, observation_remaining_s=remaining_s)
            if time.monotonic() >= valid_until and offset is not None:
                observation_reason = "expired_before_publish"
            guided = state != "Hold" and time.monotonic() < valid_until
            evidence.event("controller", "vision_guidance", str(guided).lower())
            evidence.decisions.writerow([
                now_ns / NANOSECONDS, last_frame_id, now_ms - captured_ms if offset else "",
                observation_reason, state, reason, *(offset or ("", "", "")), *velocity,
            ])
            if injected_fault and not injected and velocity[2] > 0:
                injected = True
                evidence.event("controller", "fault_injected", injected_fault)
                if injected_fault == "stalled_guidance":
                    with evidence.timing.measure("injected_stall"):
                        time.sleep(watchdog.lease_s * 2)
                elif injected_fault == "exited_bridge":
                    bridge.process.kill()
                    bridge.process.wait()
                elif injected_fault == "stalled_bridge":
                    bridge.process.send_signal(signal.SIGSTOP)
                elif injected_fault == "px4_mode_loss":
                    watchdog.hold()
                    evidence.event("watchdog", "zero_velocity_before_mode_change", "true")
                    vehicle.land()
                elif injected_fault == "setpoint_stream_loss":
                    watchdog.disarm()
                    phase = "passive_stream_loss"
                    evidence.event("controller", "phase", phase)
                    continue
                elif injected_fault == "restarted_worker":
                    watchdog.hold()
                    evidence.safety.writerow([
                        now_ns / NANOSECONDS, time.monotonic(), "perception_worker_restart", 0,
                    ])
                    old_pid = observer.process.pid
                    observer.restart()
                    image_epoch = gazebo.restart_image_epoch()
                    evidence.event("watchdog", "perception_worker_old_pid", old_pid)
                    evidence.event("watchdog", "perception_worker_new_pid", observer.process.pid)
                    evidence.event("watchdog", "perception_worker_epoch", image_epoch)
                    last_observation = None
                    recovery_pending = True
                    replay_until_ns = now_ns + 350_000_000
                elif injected_fault in ("previous_image_epoch", "aged_image"):
                    frame, arrival, pixels = image
                    if injected_fault == "previous_image_epoch":
                        image_epoch = gazebo.restart_image_epoch()
                    else:
                        frame = replace(frame, captured_ns=max(
                            1, now_ns - OBSERVATION_LIFETIME_NS - 1,
                        ))
                    replayed_image = frame, arrival, pixels
                    replay_until_ns = now_ns + 350_000_000
                    last_observation = None
                    recovery_pending = True
            if (recovery_pending and now_ns >= replay_until_ns and guided
                    and last_observation["frame"]["captured_ns"] >= replay_until_ns):
                recovery_pending = False
                evidence.event("watchdog", "fresh_image_reacquired", last_frame_id)
            if (blackout_s and velocity[2] > 0 and blackout_start_ns is None
                    and position.vz >= BLACKOUT_MIN_DESCENT_SPEED_M_S):
                blackout_start_ns = now_ns
                blackout_end_ns = now_ns + round(blackout_s * NANOSECONDS)
                evidence.event("controller", "blackout_duration_s", blackout_s)
                evidence.event("controller", "blackout_trigger_vz_m_s", position.vz)
                evidence.event("controller", "image_blackout", "scheduled")
            elif blackout_end_ns is not None and not blackout_recovered:
                if not supply_frame and state == "Hold":
                    evidence.event("controller", "blackout_hold", "true")
                if supply_frame and guided:
                    blackout_recovered = True
                    evidence.event("controller", "blackout_recovery_s",
                                   (now_ns - blackout_start_ns) / NANOSECONDS)
                    evidence.event("controller", "image_blackout", "recovered")
            stable = (guided and time.monotonic() < valid_until and descent_allowed
                      and center < 0.06 and offset[2] <= LAND_HANDOFF_HEIGHT_M
                      and hypot(position.vx, position.vy) < 0.12 and abs(position.vz) < 0.25
                      and not recovery_pending
                      and (blackout_start_ns is None or blackout_recovered))
            if landing_dwell.observe(capture_ns, stable=stable):
                phase = "land"
                watchdog.disarm()
                last_mission_command = float("-inf")
                evidence.event("controller", "phase", phase)
        if phase == "land":
            land_handoff_observed |= vehicle.mode in ("LAND", "AUTO_LAND")
            if land_handoff_observed and was_airborne and vehicle.landed is True and not vehicle.armed:
                evidence.event("controller", "phase", "finished")
                return
            if vehicle.mode == "OFFBOARD" and vehicle.armed:
                vehicle.setpoint(velocity=(0, 0, 0))
                if not land_handoff_observed and tick - last_mission_command > 0.75:
                    vehicle.land()
                    last_mission_command = tick
        evidence.timing.finish()
        time.sleep(max(0.0, 0.05 - (time.monotonic() - tick)))
    raise RuntimeError(f"{'simulation' if reached_deadline else 'wall-clock'} deadline in {phase}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    parser.add_argument("--detector", choices=("classical", "learned"), default="classical")
    parser.add_argument("--model", type=Path, help="learned ONNX model with a sibling JSON manifest")
    parser.add_argument("--blackout-s", type=float, default=0,
                        help="one simulated camera outage after the first Descend")
    parser.add_argument("--inject-fault",
                        choices=("stalled_guidance", "exited_bridge", "stalled_bridge", "px4_mode_loss",
                                 "setpoint_stream_loss", "previous_image_epoch", "aged_image",
                                 "restarted_worker"),
                        help="fault after first nonzero downward setpoint")
    args = parser.parse_args()
    if (args.detector == "learned") != (args.model is not None):
        parser.error("--model is required exactly when --detector learned is selected")
    if not isfinite(args.blackout_s) or (args.blackout_s != 0 and args.blackout_s < 0.1):
        parser.error("--blackout-s must be zero or at least 0.1 seconds")
    if args.blackout_s and args.inject_fault:
        parser.error("test camera blackout and abort faults in separate trials")
    config = json.loads((ROOT / "sim/pad/camera.json").read_text())
    limits = json.loads((Path(__file__).parent / "acceptance.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    gazebo = Gazebo()
    if args.inject_fault == "restarted_worker":
        observer_context = PerceptionWorker(create_detector, config, args.model)
    elif args.detector == "learned":
        from vision.learned_runtime import OnnxObserver

        observer_context = nullcontext(OnnxObserver(config, args.model))
    else:
        observer_context = nullcontext(Observer(config))
    vehicle = Vehicle()
    with observer_context as observer, DecisionBridge(args.decision.resolve()) as bridge, (
            args.out / "truth.csv").open("x") as truth, (
            args.out / "events.csv").open("x") as events, (
            args.out / "decisions.csv").open("x") as decisions, (
            args.out / "contacts.csv").open("x") as contacts, (
            args.out / "frames.csv").open("x") as frames, (
            args.out / "safety.csv").open("x") as safety, (
            args.out / "control-timing.csv").open("x") as timing, (
            args.out / "lease-timing.csv").open("x") as lease, EvidenceWriter(args.out) as sink:
        evidence = Evidence(sink, truth, events, decisions, contacts, frames, safety, timing,
                            lease, args.out)
        watchdog = VelocityWatchdog(vehicle.setpoint, control_timing=evidence.timing)
        with drain_after_shutdown(watchdog, lambda: finish_evidence(watchdog, evidence)):
            evidence.event("controller", "detector", args.detector)
            evidence.event("controller", "land_handoff_height_m", LAND_HANDOFF_HEIGHT_M)
            try:
                if isinstance(observer, PerceptionWorker) and not observer.ready(timeout=5):
                    raise RuntimeError("initial perception worker did not start")
                run(gazebo, vehicle, observer, bridge, watchdog, evidence,
                    limits["timeout_s"] + 1.0, args.blackout_s, args.inject_fault)
            except Exception:
                if (vehicle.armed and vehicle.mode == "OFFBOARD"
                        and evidence.states.get(("controller", "phase")) != "passive_stream_loss"):
                    watchdog.hold()
                    if not sink.error:
                        evidence.event("watchdog", "zero_velocity_on_abort", "true")
                raise


if __name__ == "__main__":
    main()
