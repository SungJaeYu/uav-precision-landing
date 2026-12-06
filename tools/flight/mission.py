"""Run one x500 marker-guided landing with separate Gazebo truth capture."""

import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from math import hypot, isfinite
from os import environ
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

from alignment import DistinctAlignment, FrameOrder, ImageMailbox
from camera_weather import (
    CAMERA_VIBRATION_PROFILES, CAMERA_WEATHER_PROFILES, CAMERA_WEATHER_VERSION, RainView,
    apply_camera_vibration, apply_camera_weather, apply_rain_lens, snow_metadata, vibration_metadata,
)
from geometry import CAMERA_MOUNT_DOWN_M, velocity_request
from evidence_writer import ControlTiming, EvidenceWriter
from handoff import (
    GROUND_MAX_HORIZONTAL_SPEED_M_S, TAKEOFF_MAX_VERTICAL_SPEED_M_S, LandingDwell,
    TakeoffSettle, retry_land_due,
)
from perception_worker import PerceptionWorker, create_detector
from pad_selection import PadSelection
from scene import CAMERA_TOPIC, PAD_CONTACT_TOPIC, PAD_MODEL, ROOT, VEHICLE, WORLD
from vehicle import Vehicle
from watchdog import (
    AIRBORNE_STATE_LIFETIME_S, DEFAULT_DECISION_TIMEOUT_S, DEFAULT_EXECUTION_LEASE_S,
    OBSERVATION_LIFETIME_NS, DecisionBridge, LeaseExpiration, VelocityWatchdog,
    drain_after_shutdown, guidance_fault, telemetry_deadlines, telemetry_freshness_fault,
)

sys.path.insert(0, str(ROOT))
from vision.observation import Frame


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
DISARM_CONFIRMATION_GRACE_S = 5.0
PX4_LAND_MODES = ("LAND", "AUTO_LAND")
GROUND_SETTLE_DWELL_MS = 1000
BLACKOUT_MIN_DESCENT_SPEED_M_S = 0.12
DEFAULT_TAKEOFF_HEIGHT_M = 2.8
NO_APPROACH_OFFSET = (0.0, 0.0)
WEATHER_POSE_MAX_SKEW_NS = 50_000_000
WEATHER_POSE_HISTORY_NS = 200_000_000
WEATHER_POSE_HISTORY_CAPACITY = 256
PAD_SURFACE_COLLISION = f"{PAD_MODEL}::platform::surface"


def stamp_ns(stamp):
    return stamp.sec * NANOSECONDS + stamp.nsec


class Gazebo:
    def __init__(self, camera_weather="clear", camera_config=None, *, camera_vibration="off",
                 record_pad_truth=False):
        self.node = Node()
        self.lock = Lock()
        self.camera_weather = camera_weather
        self.camera_vibration = camera_vibration
        self._processed_image = None
        self._weather_poses = None
        if camera_weather in ("rain", "snow"):
            if camera_config is None:
                camera_config = json.loads((ROOT / "sim/pad/camera.json").read_text())
            matrix = camera_config["camera_matrix"]
            self._weather_intrinsics = matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2]
            self._weather_wind = tuple(float(environ.get(f"SITL_WIND_{axis}_M_S") or "0")
                                    for axis in ("EAST", "NORTH", "UP"))
            if not all(map(isfinite, self._weather_wind)):
                raise ValueError("SITL wind components must be finite")
            self._weather_poses = deque(maxlen=WEATHER_POSE_HISTORY_CAPACITY)
            self._weather_epoch_start_ns = 0
            self._weather_native_pose_frames = 0
            self._weather_unprojected_frames = 0
            self._weather_max_pose_skew_ns = None
        self.clock_ns = 0
        self.images = ImageMailbox()
        self.last_image = None
        self.frame_id = 0
        self.last_callback_capture_ns = 0
        self.camera_callback_advances = 0
        self.image_epoch = 0
        self.truth = deque(maxlen=500)
        self.last_truth_ns = -1
        self.pad_truth = deque(maxlen=500) if record_pad_truth else None
        self.last_pad_truth_ns = -1
        self.contacts = deque(maxlen=500)
        self.last_contact_ns = -1
        self.reset = False
        self.capture_gap = False
        self.on_observation_change = lambda: None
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
            if current < self.clock_ns:
                self.reset = True
                if self._weather_poses is not None:
                    self._weather_poses.clear()
            self.clock_ns = current
        self.on_observation_change()

    def on_image(self, message):
        with self.lock:
            stamp = stamp_ns(message.header.stamp)
            if stamp > self.last_callback_capture_ns:
                self.camera_callback_advances += 1
                self.last_callback_capture_ns = stamp
            frame = Frame(1, self.image_epoch, 0, stamp, max(stamp, self.clock_ns), "simulation")
            self.images.offer((frame, time.monotonic(), message), self.clock_ns)

    def camera_counts(self):
        with self.lock:
            return self.camera_callback_advances, self.frame_id

    def restart_image_epoch(self):
        with self.lock:
            self.image_epoch += 1
            self.images = ImageMailbox()
            self.last_image = None
            if self._weather_poses is not None:
                self._weather_poses.clear()
                self._weather_epoch_start_ns = self.clock_ns
            epoch = self.image_epoch
        self.on_observation_change()
        return epoch

    @contextmanager
    def observation_current(self, captured_ns, epoch):
        # Keep clock and epoch stable through the checks and the transport write.
        with self.lock:
            yield (not self.reset and epoch == self.image_epoch
                   and 0 <= self.clock_ns - captured_ns < OBSERVATION_LIFETIME_NS)

    def on_poses(self, message):
        stamp = stamp_ns(message.header.stamp)
        for pose in message.pose:
            if self.pad_truth is not None and pose.name == PAD_MODEL:
                with self.lock:
                    if stamp > self.last_pad_truth_ns:
                        self.capture_gap |= len(self.pad_truth) == self.pad_truth.maxlen
                        self.last_pad_truth_ns = stamp
                        position = pose.position
                        self.pad_truth.append((stamp, position.x, position.y, position.z))
            if pose.name != VEHICLE:
                continue
            with self.lock:
                if stamp > self.last_truth_ns:
                    self.capture_gap |= len(self.truth) == self.truth.maxlen
                    self.last_truth_ns = stamp
                    position, orientation = pose.position, pose.orientation
                    record = (
                        stamp, position.x, position.y, position.z,
                        orientation.x, orientation.y, orientation.z, orientation.w,
                    )
                    self.truth.append(record)
                    if (self._weather_poses is not None and not self.reset
                            and stamp > self._weather_epoch_start_ns):
                        self._weather_poses.append(record)
                        keep_since = stamp - WEATHER_POSE_HISTORY_NS
                        while self._weather_poses[0][0] < keep_since:
                            self._weather_poses.popleft()
            if self.pad_truth is None:
                break

    def drain_pad_truth(self):
        with self.lock:
            records = list(self.pad_truth)
            self.pad_truth.clear()
            return records

    def on_contact(self, message):
        for contact in message.contact:
            first, second = contact.collision1, contact.collision2
            vehicles_known = first.name and second.name
            if self.pad_truth is not None:
                pad_collision, aircraft_collision = first.name, second.name
                if aircraft_collision == PAD_SURFACE_COLLISION:
                    pad_collision, aircraft_collision = aircraft_collision, pad_collision
                if (pad_collision != PAD_SURFACE_COLLISION
                        or not aircraft_collision.startswith(f"{VEHICLE}::")):
                    continue
            elif vehicles_known and not any(VEHICLE in collision.name for collision in (first, second)):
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

    def _weather_pose_at_capture(self, frame):
        if (self.reset or frame.epoch != self.image_epoch
                or frame.captured_ns <= self._weather_epoch_start_ns):
            return None
        # Pose and image callbacks are independent. Select the closest timestamp
        # already available to this snapshot, with older samples winning ties.
        nearest = min(
            self._weather_poses, key=lambda pose: abs(pose[0] - frame.captured_ns), default=None,
        )
        if nearest is not None and abs(nearest[0] - frame.captured_ns) <= WEATHER_POSE_MAX_SKEW_NS:
            return nearest
        return None

    def _weather_view(self, pose):
        if pose is None or not all(map(isfinite, pose)):
            return None
        _, east, north, up, x, y, z, w = pose
        length = hypot(x, y, z, w)
        if length == 0 or not isfinite(length):
            return None
        x, y, z, w = (component / length for component in (x, y, z, w))
        flu_to_enu = (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        )
        # Optical right, down, forward are negative model left, forward, up.
        optical_to_enu = tuple((-left, -forward, -up) for forward, left, up in flu_to_enu)
        origin = tuple(position + CAMERA_MOUNT_DOWN_M * row[2]
                       for position, row in zip((east, north, up), optical_to_enu))
        return RainView(origin, optical_to_enu, *self._weather_intrinsics, self._weather_wind)

    def weather_metadata(self):
        metadata = {"profile": self.camera_weather, "version": CAMERA_WEATHER_VERSION}
        if self.camera_vibration != "off":
            metadata["vibration"] = vibration_metadata(self.camera_vibration)
            metadata["effect_order"] = (
                ["airborne rain", "vibration", "lens droplets"]
                if self.camera_weather == "rain" else ["weather", "vibration"]
            )
            metadata["time_source"] = "Gazebo camera capture stamp, simulation nanoseconds"
        if self.camera_weather == "snow":
            metadata["snow"] = snow_metadata()
        if self._weather_poses is not None:
            metadata["wind_enu_m_s"] = self._weather_wind
            metadata["intrinsics_px"] = dict(zip(("fx", "fy", "cx", "cy"), self._weather_intrinsics))
            metadata["camera_mount_flu_m"] = (0, 0, -CAMERA_MOUNT_DOWN_M)
            metadata["optical_axes_flu"] = ("-left", "-forward", "-up")
            metadata["pose_topic"] = f"/world/{WORLD}/dynamic_pose/info"
            metadata["pose_model"] = VEHICLE
            metadata["pose_max_abs_skew_ns"] = WEATHER_POSE_MAX_SKEW_NS
            metadata["pose_history_duration_ns"] = WEATHER_POSE_HISTORY_NS
            metadata["pose_history_capacity"] = WEATHER_POSE_HISTORY_CAPACITY
            metadata["pose_sampling"] = "nearest available at first snapshot, ties prefer older"
            metadata["time_source"] = "Gazebo camera capture stamp, simulation nanoseconds"
            metadata["native_pose_frames"] = self._weather_native_pose_frames
            if self.camera_weather == "rain":
                metadata["missing_pose"] = "lens only"
                metadata["lens_only_frames"] = self._weather_unprojected_frames
            else:
                metadata["missing_pose"] = "omit airborne snow"
                metadata["unprojected_frames"] = self._weather_unprojected_frames
            metadata["max_selected_pose_abs_skew_ns"] = self._weather_max_pose_skew_ns
        return metadata

    def snapshot(self):
        weather_pose = None
        with self.lock:
            candidate = self.images.read(self.clock_ns, time.monotonic())
            if candidate is not None:
                frame, received, message = candidate
                if self.last_image is None or frame.captured_ns > self.last_image[0].captured_ns:
                    self.frame_id += 1
                    self.last_image = replace(frame, frame_id=self.frame_id), received, message
                    if self._weather_poses is not None:
                        weather_pose = self._weather_pose_at_capture(frame)
            records = list(self.truth)
            contacts = list(self.contacts)
            self.truth.clear()
            self.contacts.clear()
            clock_ns, image = self.clock_ns, self.last_image
            reset, capture_gap = self.reset, self.capture_gap
        if image is not None and (self.camera_weather != "clear" or self.camera_vibration != "off"):
            # Only the mission snapshot consumer owns this cache. The
            # transport callbacks continue receiving images during conversion.
            frame, received, message = image
            if self._processed_image is None or self._processed_image[0].frame_id != frame.frame_id:
                pixels = image_pixels(message)
                defer_rain_lens = self.camera_weather == "rain" and self.camera_vibration != "off"
                if self._weather_poses is not None:
                    rain_view = self._weather_view(weather_pose)
                    pixels = apply_camera_weather(
                        pixels, self.camera_weather, frame.captured_ns, rain_view=rain_view,
                        wet_lens=not defer_rain_lens,
                    )
                    if rain_view is None:
                        self._weather_unprojected_frames += 1
                    else:
                        self._weather_native_pose_frames += 1
                        skew_ns = abs(weather_pose[0] - frame.captured_ns)
                        self._weather_max_pose_skew_ns = max(self._weather_max_pose_skew_ns or 0, skew_ns)
                else:
                    pixels = apply_camera_weather(pixels, self.camera_weather, frame.captured_ns)
                if self.camera_vibration != "off":
                    pixels = apply_camera_vibration(pixels, self.camera_vibration, frame.captured_ns)
                if defer_rain_lens:
                    pixels = apply_rain_lens(pixels)
                self._processed_image = frame, received, pixels.tobytes()
            image = self._processed_image
        return clock_ns, image, records, contacts, reset, capture_gap


class Evidence:
    def __init__(self, sink, truth, events, decisions, contacts, frames, safety, timing, lease, out,
                 camera_weather="clear", camera_vibration="off", *, pad_truth=None):
        self.sink = sink
        self.truth = sink.csv(truth)
        self.pad_truth = None
        if pad_truth is not None:
            self.pad_truth = sink.csv(pad_truth)
            self.pad_truth.writerow(["sim_time_s", "x_m", "y_m", "z_m"])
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
        self.camera_suffix = (
            ".jpg" if camera_weather == "clear" and camera_vibration == "off" else ".png"
        )
        self.last_eligible_capture_ns = 0
        self.last_attempted_capture_ns = -NANOSECONDS
        self.saved_first_valid = False
        self.truth.writerow(["sim_time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])
        self.events.writerow(["sim_time_s", "source", "event", "value"])
        self.decisions.writerow(["sim_time_s", "frame_id", "frame_age_ms", "observation_reason",
                                 "state", "decision_reason", "north_m", "east_m", "down_m",
                                 "vn_m_s", "ve_m_s", "vd_m_s", "publish_started_monotonic_s",
                                 "frame_captured_sim_ns", "publish_started_realtime_ns"])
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


    def camera(self, image, attitude, phase, valid=False, *, selection_decided=False):
        frame, _, message = image
        # The simulation capture stamp identifies an image even if the
        # mailbox assigns it another frame ID after a camera epoch restart.
        captured_ns = frame.captured_ns
        if captured_ns > self.last_eligible_capture_ns:
            self.sink.camera_eligible_frames += 1
            self.last_eligible_capture_ns = captured_ns
        dense = self.sink.camera_recording == "dense"
        if dense and (captured_ns <= 0 or captured_ns < self.last_eligible_capture_ns
                      or captured_ns <= self.last_attempted_capture_ns):
            return
        save_periodic = captured_ns - self.last_attempted_capture_ns >= NANOSECONDS // 3
        save_first_valid = (valid or selection_decided) and not self.saved_first_valid
        if not dense and not save_periodic and not save_first_valid:
            return
        self.last_attempted_capture_ns = captured_ns
        path = self.frame_dir / (
            "first-valid.png" if save_first_valid else f"{frame.frame_id:07d}{self.camera_suffix}"
        )
        saved = self.sink.submit(self._write_camera, message, path, frame, attitude, phase,
                                 camera=True, required=selection_decided)
        self.saved_first_valid |= save_first_valid and saved

    def _write_camera(self, message, path, frame, attitude, phase):
        rgb = image_pixels(message)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 82]):
            raise RuntimeError(f"could not save camera evidence to {path}")
        self.frames.writer.writerow([frame.captured_ns / NANOSECONDS, frame.frame_id,
                                     str(path.relative_to(self.output)), *attitude, phase])


def image_bytes(message):
    # Non-clear snapshots already hold validated RGB888 bytes shared by both consumers.
    if isinstance(message, bytes):
        return message
    if message.width != 640 or message.height != 480 or message.step != 640 * 3:
        raise RuntimeError("camera dimensions or format do not match calibration")
    pixels = message.data
    if len(pixels) != message.step * message.height:
        raise RuntimeError("camera payload size does not match calibration")
    return pixels


def image_pixels(message):
    return np.frombuffer(image_bytes(message), dtype=np.uint8).reshape(480, 640, 3)


def raw_observation(observer, image, attitude):
    frame, received, message = image
    return observer.observe((image_bytes(message), frame, attitude)), received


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


def finish_evidence(watchdog, evidence, gazebo):
    (evidence.sink.camera_callback_advances,
     evidence.sink.camera_snapshot_frames) = gazebo.camera_counts()
    if gazebo.camera_weather in ("rain", "snow"):
        path = evidence.output / "camera-weather.json"
        path.write_text(json.dumps(gazebo.weather_metadata(), indent=2) + "\n")
    if evidence.sink.error:
        return
    if watchdog.expired:
        evidence.event("watchdog", "velocity_intent_expired", "true")
    evidence.timing.flush()
    log_expirations(watchdog, evidence)


def transfer_arrived(position, target):
    return (hypot(position.x - target[0], position.y - target[1]) < 0.12
            and abs(position.z - target[2]) < 0.12
            and hypot(position.vx, position.vy) < 0.15 and abs(position.vz) < 0.15)


def landed_state_is_fresh(vehicle, now):
    landed_received = vehicle.received.get("EXTENDED_SYS_STATE", float("-inf"))
    return vehicle.landed is not None and now - landed_received < AIRBORNE_STATE_LIFETIME_S


def approach_fault(vehicle, now):
    fault = guidance_fault(vehicle, now)
    if fault:
        return fault
    if vehicle.landed is not False or not landed_state_is_fresh(vehicle, now):
        return "px4_airborne_state_lost"
    return None


def departure_targets(position, takeoff_height_m, approach_offset_ne_m):
    home = (position.x, position.y, position.z - takeoff_height_m)
    approach = None
    if approach_offset_ne_m != NO_APPROACH_OFFSET:
        north, east = approach_offset_ne_m
        approach = (home[0] + north, home[1] + east, home[2])
    if not all(map(isfinite, home)) or (approach is not None and not all(map(isfinite, approach))):
        raise RuntimeError("non-finite mission position target")
    return home, approach


def run(gazebo, vehicle, observer, bridge, watchdog, evidence, max_sim_s, blackout_s, injected_fault,
        *, approach_offset_ne_m=NO_APPROACH_OFFSET, takeoff_height_m=DEFAULT_TAKEOFF_HEIGHT_M,
        record_pad_truth=False, select_pad_pixel=None):
    gazebo.on_observation_change = watchdog.clock_updated
    wall_started = time.monotonic()
    started_ns = None
    home = None
    approach = None
    last_stream_request = last_mission_command = float("-inf")
    arm_requested = False
    phase = "prepare"
    selection = PadSelection(select_pad_pixel) if select_pad_pixel is not None else None
    if selection is not None:
        evidence.event("controller", "pad_selection", json.dumps({
            "outcome": "pending", "pixel": selection.pixel,
        }))
    frame_order = FrameOrder(run_id=1)
    alignment = DistinctAlignment()
    alignment_valid_until = float("-inf")
    last_observation = None
    received = float("-inf")
    landing_dwell = LandingDwell(
        LAND_HANDOFF_DWELL_NS, LAND_HANDOFF_MIN_DISTINCT_FRAMES, OBSERVATION_LIFETIME_NS,
    )
    ground_settle = TakeoffSettle(duration_ms=GROUND_SETTLE_DWELL_MS, check_horizontal=True)
    takeoff_settle = TakeoffSettle()
    confirmed_airborne = False
    was_airborne = False
    land_handoff_requested_s = None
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
    resume_frame_after_ns = 0
    approach_arrival_ns = 0
    reached_deadline = False
    while time.monotonic() - wall_started < 180:
        tick = time.monotonic()
        evidence.timing.start("snapshot", tick, tick)
        pad_truth = gazebo.drain_pad_truth() if record_pad_truth else ()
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
                (stamp / NANOSECONDS, *pose) for stamp, *pose in truth
            ])
            if record_pad_truth:
                evidence.pad_truth.writerows([
                    (stamp / NANOSECONDS, *pose) for stamp, *pose in pad_truth
                ])
        log_expirations(watchdog, evidence)
        evidence.timing.mark("evidence_queue", queue_started)
        with evidence.timing.measure("telemetry"):
            telemetry_ready = vehicle.poll(tick, evidence.event)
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
        # Polling can span the deadline or a Gazebo reset. Recheck before
        # refreshing streams or dispatching any phase commands.
        with gazebo.lock:
            deadline_clock_ns = max(now_ns, gazebo.clock_ns)
            clock_reset = gazebo.reset
        if clock_reset:
            evidence.event("gazebo", "reset", "true")
            raise RuntimeError("Gazebo clock reset")
        sim_limit_s = max_sim_s
        if phase == "confirm_disarm":
            sim_limit_s += DISARM_CONFIRMATION_GRACE_S
        if started_ns is not None and (deadline_clock_ns - started_ns) / NANOSECONDS > sim_limit_s:
            reached_deadline = True
            if blackout_start_ns is not None and not blackout_recovered and vehicle.position:
                evidence.event("controller", "blackout_end_px4_time_boot_ms",
                               vehicle.position.time_boot_ms)
            break
        if (phase != "confirm_disarm" and "HEARTBEAT" in vehicle.received
                and tick - last_stream_request >= 5):
            vehicle.request_streams()
            last_stream_request = tick
        if phase in ("prepare", "takeoff", "approach") and telemetry_ready:
            telemetry_ready = telemetry_freshness_fault(vehicle, time.monotonic()) is None
        if not telemetry_ready:
            if phase == "confirm_disarm":
                evidence.event("controller", "disarm_confirmation_abort", "telemetry_unavailable")
                raise RuntimeError("telemetry_unavailable")
            if phase == "takeoff":
                for settle in (ground_settle, takeoff_settle):
                    settle.observe(
                        vehicle.position, received_s=vehicle.received.get("LOCAL_POSITION_NED"),
                        stable=False,
                    )
            if phase == "guidance":
                sent_neutral = False
                if vehicle.mode == "OFFBOARD" and vehicle.armed:
                    with evidence.timing.measure("setpoint"):
                        publish_started = time.monotonic()
                        publish_realtime_ns = time.time_ns()
                        velocity = watchdog.publish((0, 0, 0))
                    sent_neutral = True
                alignment.invalidate()
                last_observation = None
                alignment_valid_until = float("-inf")
                landing_dwell.observe(None, stable=False)
                resume_frame_after_ns = now_ns
                reason = "telemetry_unavailable"
                if (blackout_end_ns is not None and not blackout_recovered
                        and ("controller", "blackout_end_px4_time_boot_ms") not in evidence.states):
                    reason = "injected_image_blackout"
                    evidence.event("controller", "image_blackout", "active")
                    evidence.event("controller", "blackout_hold", "true")
                evidence.event("controller", "vision_guidance", "false")
                if sent_neutral:
                    evidence.decisions.writerow([
                        now_ns / NANOSECONDS, "", "", reason,
                        "Hold", "telemetry_unavailable", "", "", "", *velocity,
                        publish_started, "", publish_realtime_ns,
                    ])
            elif phase in ("takeoff", "approach", "land") and vehicle.mode == "OFFBOARD" and vehicle.armed:
                vehicle.setpoint(velocity=(0, 0, 0))
            if phase in ("approach", "guidance") or (phase == "takeoff" and arm_requested):
                fault = guidance_fault(vehicle, time.monotonic())
                waiting_for_arm_or_land = phase == "takeoff" or (
                    land_handoff_requested_s is not None and vehicle.mode in PX4_LAND_MODES
                )
                if fault and not (fault == "px4_left_offboard" and waiting_for_arm_or_land):
                    evidence.event("watchdog", "guidance_abort", fault)
                    raise RuntimeError(fault)
            evidence.timing.finish()
            time.sleep(max(0.0, 0.05 - (time.monotonic() - tick)))
            continue
        position = vehicle.position
        if phase == "prepare" and now_ns and position and image and vehicle.landed is True:
            home, approach = departure_targets(position, takeoff_height_m, approach_offset_ne_m)
            warm_until = tick + 1.5
            phase = "takeoff"
            evidence.event("controller", "phase", phase)
        if phase == "takeoff":
            checked_at = time.monotonic()
            fresh_telemetry = telemetry_freshness_fault(vehicle, checked_at) is None
            fresh_landed_state = landed_state_is_fresh(vehicle, checked_at)
            if fresh_telemetry and fresh_landed_state and vehicle.landed is False:
                confirmed_airborne = True
            ground_ready = ground_settle.observe(
                position, received_s=vehicle.received["LOCAL_POSITION_NED"],
                stable=(not confirmed_airborne and not vehicle.armed and fresh_telemetry
                        and fresh_landed_state and vehicle.landed is True
                        and all(map(isfinite, (position.x, position.y, position.z)))
                        and hypot(position.vx, position.vy) < GROUND_MAX_HORIZONTAL_SPEED_M_S
                        and abs(position.vz) < TAKEOFF_MAX_VERTICAL_SPEED_M_S),
            )
            command_due = tick >= warm_until and tick - last_mission_command > 1
            arm_ready = command_due and vehicle.mode == "OFFBOARD" and ground_ready
            target, transfer = home, approach
            if arm_ready and not arm_requested:
                # The warm-up stream can start before the ground estimate settles.
                target, transfer = departure_targets(position, takeoff_height_m, approach_offset_ne_m)
            vehicle.setpoint(position=target)
            checked_at = time.monotonic()
            fresh_telemetry = telemetry_freshness_fault(vehicle, checked_at) is None
            fresh_landed_state = landed_state_is_fresh(vehicle, checked_at)
            if not (fresh_telemetry and fresh_landed_state):
                ground_settle.observe(position, received_s=vehicle.received["LOCAL_POSITION_NED"],
                                      stable=False)
            if command_due and fresh_telemetry:
                if vehicle.mode != "OFFBOARD":
                    vehicle.offboard()
                    last_mission_command = tick
                elif arm_ready and fresh_landed_state:
                    vehicle.arm()
                    home, approach = target, transfer
                    arm_requested = True
                    last_mission_command = tick
            takeoff_stable = (
                approach_fault(vehicle, checked_at) is None
                and abs(position.z - home[2]) < 0.12
                and abs(position.vz) < TAKEOFF_MAX_VERTICAL_SPEED_M_S
                and (approach is None or transfer_arrived(position, home))
            )
            if takeoff_settle.observe(
                position, received_s=vehicle.received["LOCAL_POSITION_NED"],
                stable=takeoff_stable,
            ):
                was_airborne = True
                phase = "approach" if approach is not None else "guidance"
                if selection is not None and phase == "guidance":
                    with gazebo.lock:
                        approach_arrival_ns = max(now_ns, gazebo.clock_ns)
                evidence.event("controller", "phase", phase)
        elif phase == "approach":
            arrived = transfer_arrived(position, approach)
            if arrived:
                with gazebo.lock:
                    approach_arrival_ns = max(now_ns, gazebo.clock_ns)
            fault = approach_fault(vehicle, time.monotonic())
            if fault:
                if vehicle.mode == "OFFBOARD" and vehicle.armed:
                    vehicle.setpoint(velocity=(0, 0, 0))
                evidence.event("watchdog", "guidance_abort", fault)
                raise RuntimeError(fault)
            if arrived:
                evidence.event("controller", "guidance_entry_north_m", position.x)
                evidence.event("controller", "guidance_entry_east_m", position.y)
                evidence.event("controller", "guidance_entry_down_m", position.z)
                phase = "guidance"
                evidence.event("controller", "phase", phase)
            else:
                @contextmanager
                def transfer_current():
                    nonlocal fault
                    fault = approach_fault(vehicle, time.monotonic())
                    yield fault is None

                vehicle.setpoint(position=approach, send_guard=transfer_current)
                if fault:
                    evidence.event("watchdog", "guidance_abort", fault)
                    raise RuntimeError(fault)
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
        if (phase == "guidance" and land_handoff_requested_s is not None
                and vehicle.mode in PX4_LAND_MODES):
            watchdog.disarm()
            phase = "land"
            evidence.event("controller", "phase", phase)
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
            telemetry_valid_until = min(telemetry_deadlines(vehicle))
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
                    supply_frame = False
                elif not blackout_recovered:
                    evidence.event("controller", "image_blackout", "complete")
                    if ("controller", "blackout_end_px4_time_boot_ms") not in evidence.states:
                        evidence.event("controller", "blackout_end_px4_time_boot_ms",
                                       position.time_boot_ms)
                    supply_frame = bool(image) and image[0].captured_ns >= blackout_end_ns
            fresh_frame_after_ns = max(resume_frame_after_ns, approach_arrival_ns)
            if fresh_frame_after_ns:
                supply_frame = (supply_frame and bool(image)
                                and image[0].captured_ns > fresh_frame_after_ns)
            rejection = "missing_frame"
            new_observation = False
            if (not fresh_attitude or not supply_frame or tick >= alignment_valid_until
                    or (last_observation is not None
                        and now_ns - last_observation["frame"]["captured_ns"]
                        >= OBSERVATION_LIFETIME_NS)):
                alignment.invalidate()
                last_observation = None
            if image and supply_frame:
                rejection = frame_order.accept(image[0], now_ns, image_epoch)
                if rejection is None and not fresh_attitude:
                    rejection = "stale_attitude"
                if rejection is None:
                    with evidence.timing.measure("perception"):
                        last_observation, received = raw_observation(observer, image, vehicle.attitude)
                    if last_observation is None:
                        rejection = "perception_worker_pending"
                    else:
                        new_observation = True
                        selection_decided = False
                        record_valid = selection is None and last_observation["valid"]
                        if selection is not None and last_observation["valid"]:
                            frame = image[0]
                            with gazebo.observation_current(frame.captured_ns, frame.epoch) as fresh:
                                checked_at = time.monotonic()
                                selection_fresh = (
                                    fresh
                                    and checked_at < received + OBSERVATION_LIFETIME_NS / NANOSECONDS
                                    and checked_at < attitude_received + ATTITUDE_LIFETIME_S
                                )
                                if selection_fresh:
                                    first_selection = selection.result is None
                                    last_observation = selection.filter(last_observation)
                            if not selection_fresh:
                                last_observation = None
                                rejection = "expired_before_pad_selection"
                            elif first_selection:
                                selection_decided = True
                                evidence.event("controller", "pad_selection",
                                               json.dumps(selection.result))
                        evidence.camera(image, vehicle.attitude, phase, valid=record_valid,
                                        selection_decided=selection_decided)
                elif rejection != "reused_image":
                    last_observation = None
                    evidence.event("watchdog", "image_rejected", rejection)
            offset = None
            captured_ms = -1
            observation_reason = rejection
            if not supply_frame:
                if blackout_start_ns is not None:
                    observation_reason = "injected_image_blackout"
                elif fresh_frame_after_ns == approach_arrival_ns and approach_arrival_ns:
                    observation_reason = "awaiting_post_approach_image"
                else:
                    observation_reason = "awaiting_post_fault_image"
            if last_observation is not None:
                observation_reason = last_observation["reason"]
                if fresh_attitude and last_observation["valid"]:
                    offset = last_observation["offset_ned_m"]
                    captured_ms = last_observation["frame"]["captured_ns"] // 1_000_000
            now_ms = now_ns // 1_000_000
            center = hypot(*offset[:2]) if offset is not None else 0
            frame = None
            if offset is not None:
                metadata = last_observation["frame"]
                frame = metadata["epoch"], metadata["captured_ns"]
            with evidence.timing.measure("decision"):
                decision = bridge.decide(now_ms, captured_ms, center)
                state, descend, reason = alignment.gate(decision, frame, center)
            descent_allowed = state == "Descend" and descend == "1"
            velocity = velocity_request(state, descent_allowed, offset)
            if offset is not None and offset[2] <= TERMINAL_APPROACH_HEIGHT_M:
                down_limit = (0.0 if offset[2] <= LAND_HANDOFF_HEIGHT_M
                              else TERMINAL_APPROACH_SPEED_M_S)
                velocity = (*velocity[:2], min(velocity[2], down_limit))
            observation_valid_until = None
            command_valid_until = None
            capture_ns = None
            guidance_current = None
            if offset is not None:
                capture_ns = metadata["captured_ns"]
                observation_valid_until = min(
                    tick + (capture_ns + OBSERVATION_LIFETIME_NS - now_ns) / NANOSECONDS,
                    received + OBSERVATION_LIFETIME_NS / NANOSECONDS,
                    attitude_received + ATTITUDE_LIFETIME_S,
                )
                if not new_observation:
                    observation_valid_until = min(observation_valid_until, alignment_valid_until)
                command_valid_until = min(observation_valid_until, telemetry_valid_until)

                @contextmanager
                def guidance_current(captured_ns=capture_ns, epoch=metadata["epoch"]):
                    with gazebo.observation_current(captured_ns, epoch) as fresh:
                        yield fresh and guidance_fault(vehicle, time.monotonic()) is None

            alignment_valid_until = (observation_valid_until if observation_valid_until is not None
                                     else float("-inf"))
            publish_started = time.monotonic()
            publish_realtime_ns = time.time_ns()
            with evidence.timing.measure("setpoint"):
                velocity = watchdog.publish(
                    velocity, observation_deadline_s=command_valid_until,
                    observation_current=guidance_current,
                )
            guided = False
            if guidance_current is not None:
                with guidance_current() as fresh:
                    fresh = fresh and time.monotonic() < command_valid_until
                if not fresh:
                    observation_reason = "expired_before_publish"
                    alignment.invalidate()
                    last_observation = None
                guided = fresh and state != "Hold"
            evidence.event("controller", "vision_guidance", str(guided).lower())
            evidence.decisions.writerow([
                now_ns / NANOSECONDS, frame_order.last_id, now_ms - captured_ms if offset else "",
                observation_reason, state, reason, *(offset or ("", "", "")), *velocity,
                publish_started, capture_ns if capture_ns is not None else "", publish_realtime_ns,
            ])
            if injected_fault and not injected and velocity[2] > 0:
                injected = True
                evidence.event("controller", "fault_injected", injected_fault)
                if injected_fault == "stalled_guidance":
                    with evidence.timing.measure("injected_stall"):
                        time.sleep(watchdog.lease_s + 0.05)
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
                evidence.event("watchdog", "fresh_image_reacquired", frame_order.last_id)
            if (blackout_s and velocity[2] > 0 and blackout_start_ns is None
                    and position.vz >= BLACKOUT_MIN_DESCENT_SPEED_M_S):
                blackout_start_ns = now_ns
                blackout_end_ns = now_ns + round(blackout_s * NANOSECONDS)
                evidence.event("controller", "blackout_duration_s", blackout_s)
                evidence.event("controller", "blackout_trigger_vz_m_s", position.vz)
                evidence.event("controller", "blackout_trigger_px4_time_boot_ms",
                               position.time_boot_ms)
                evidence.event("controller", "image_blackout", "scheduled")
            elif blackout_end_ns is not None and not blackout_recovered:
                if not supply_frame and state == "Hold":
                    evidence.event("controller", "blackout_hold", "true")
                if supply_frame and guided:
                    blackout_recovered = True
                    evidence.event("controller", "blackout_recovery_s",
                                   (now_ns - blackout_start_ns) / NANOSECONDS)
                    evidence.event("controller", "image_blackout", "recovered")
            stable = (guided and time.monotonic() < command_valid_until and descent_allowed
                      and center < 0.06 and offset[2] <= LAND_HANDOFF_HEIGHT_M
                      and hypot(position.vx, position.vy) < 0.12 and abs(position.vz) < 0.25
                      and not recovery_pending
                      and (blackout_start_ns is None or blackout_recovered))
            if landing_dwell.observe(capture_ns, stable=stable):
                @contextmanager
                def land_guard():
                    with guidance_current() as fresh:
                        yield fresh and time.monotonic() < command_valid_until

                watchdog.hold()
                if vehicle.land(send_guard=land_guard):
                    phase = "land"
                    land_handoff_requested_s = time.monotonic()
                    evidence.event("controller", "phase", phase)
                else:
                    alignment.invalidate()
                    last_observation = None
                    landing_dwell.observe(capture_ns, stable=False)
        if phase == "land":
            heartbeat_received = vehicle.received.get("HEARTBEAT", float("-inf"))
            landed_received = vehicle.received.get("EXTENDED_SYS_STATE", float("-inf"))
            current = time.monotonic()
            fresh_heartbeat = (land_handoff_requested_s < heartbeat_received
                               and current < telemetry_deadlines(vehicle)[0])
            land_mode = vehicle.mode in PX4_LAND_MODES
            land_handoff_observed |= fresh_heartbeat and land_mode
            if (was_airborne and land_handoff_observed and fresh_heartbeat
                    and (land_mode or not vehicle.armed) and vehicle.landed is True
                    and land_handoff_requested_s < landed_received
                    and current - landed_received < AIRBORNE_STATE_LIFETIME_S):
                # Polling may span the cutoff. Check the clock again before
                # authorizing any observation time beyond the normal deadline.
                with gazebo.lock:
                    observed_ns = max(now_ns, gazebo.clock_ns)
                    if not gazebo.reset and (observed_ns - started_ns) / NANOSECONDS <= max_sim_s:
                        phase = "confirm_disarm"
                if phase == "confirm_disarm":
                    evidence.event("controller", "phase", phase)
            if vehicle.mode == "OFFBOARD" and vehicle.armed and tick > land_handoff_requested_s:
                vehicle.setpoint(velocity=(0, 0, 0))
                if not land_handoff_observed and retry_land_due(
                    tick, land_handoff_requested_s, heartbeat_received,
                ):
                    alignment.invalidate()
                    last_observation = None
                    landing_dwell.observe(None, stable=False)
                    phase = "guidance"
                    evidence.event("controller", "phase", phase)
        if phase == "confirm_disarm":
            current = time.monotonic()
            landed_received = vehicle.received.get("EXTENDED_SYS_STATE", float("-inf"))
            fault = None
            if watchdog.expired:
                fault = "companion velocity intent expired"
            elif current >= telemetry_deadlines(vehicle)[0]:
                fault = "stale_px4_heartbeat"
            elif vehicle.armed and vehicle.mode not in PX4_LAND_MODES:
                fault = "px4_left_land"
            elif current - landed_received >= AIRBORNE_STATE_LIFETIME_S:
                fault = "stale_px4_landed_state"
            elif vehicle.landed is not True:
                fault = "px4_landing_state_revoked"
            if fault:
                evidence.event("controller", "disarm_confirmation_abort", fault)
                raise RuntimeError(fault)
            if not vehicle.armed:
                evidence.event("controller", "phase", "finished")
                return
        evidence.timing.finish()
        time.sleep(max(0.0, 0.05 - (time.monotonic() - tick)))
    raise RuntimeError(f"{'simulation' if reached_deadline else 'wall-clock'} deadline in {phase}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    parser.add_argument("--detector", choices=("classical", "learned"), default="classical")
    parser.add_argument("--model", type=Path, help="learned ONNX model with a sibling JSON manifest")
    parser.add_argument("--camera-recording", choices=("sampled", "dense"), default="sampled",
                        help="sample camera evidence or queue every eligible distinct frame")
    parser.add_argument("--camera-weather", choices=CAMERA_WEATHER_PROFILES, default="clear",
                        help="transform simulated RGB before perception and evidence capture")
    parser.add_argument("--camera-vibration", choices=CAMERA_VIBRATION_PROFILES, default="off",
                        help="apply illustrative mount motion and exposure blur to simulated RGB")
    parser.add_argument("--record-pad-truth", action="store_true",
                        help="record Gazebo pad pose for evaluation and require named aircraft contacts")
    parser.add_argument("--select-pad-pixel", type=float, nargs=2, metavar=("U", "V"),
                        help="script a one-time click in the first valid post-takeoff marker frame")
    parser.add_argument("--execution-lease-s", type=float, default=DEFAULT_EXECUTION_LEASE_S,
                        help="maximum time between velocity intent publications")
    parser.add_argument("--decision-timeout-s", type=float, default=DEFAULT_DECISION_TIMEOUT_S,
                        help="maximum wait for a decision process response")
    parser.add_argument("--blackout-s", type=float, default=0,
                        help="one simulated camera outage after the first Descend")
    parser.add_argument("--approach-offset-ne-m", type=float, nargs=2, metavar=("NORTH", "EAST"),
                        default=NO_APPROACH_OFFSET,
                        help="fixed approach offset from local takeoff in meters")
    parser.add_argument("--takeoff-height-m", type=float, default=DEFAULT_TAKEOFF_HEIGHT_M,
                        help="height above local takeoff in meters, also used for the approach")
    parser.add_argument("--inject-fault",
                        choices=("stalled_guidance", "exited_bridge", "stalled_bridge", "px4_mode_loss",
                                 "setpoint_stream_loss", "previous_image_epoch", "aged_image",
                                 "restarted_worker"),
                        help="fault after first nonzero downward setpoint")
    args = parser.parse_args()
    if (args.detector == "learned") != (args.model is not None):
        parser.error("--model is required exactly when --detector learned is selected")
    if not isfinite(args.execution_lease_s) or args.execution_lease_s <= 0:
        parser.error("--execution-lease-s must be positive and finite")
    if not isfinite(args.decision_timeout_s) or args.decision_timeout_s <= 0:
        parser.error("--decision-timeout-s must be positive and finite")
    if not isfinite(args.blackout_s) or (args.blackout_s != 0 and args.blackout_s < 0.1):
        parser.error("--blackout-s must be zero or at least 0.1 seconds")
    if not all(isfinite(offset) for offset in args.approach_offset_ne_m):
        parser.error("--approach-offset-ne-m must contain finite offsets")
    if not isfinite(args.takeoff_height_m) or args.takeoff_height_m <= 0:
        parser.error("--takeoff-height-m must be positive and finite")
    if args.blackout_s and args.inject_fault:
        parser.error("test camera blackout and abort faults in separate trials")
    config = json.loads((ROOT / "sim/pad/camera.json").read_text())
    if args.select_pad_pixel is not None and (
        args.detector != "classical"
        or not all(0 <= pixel < size for pixel, size in
                   zip(args.select_pad_pixel, config["image_size"]))
    ):
        parser.error("--select-pad-pixel requires classical detection and a pixel inside the image")
    limits = json.loads((Path(__file__).parent / "acceptance.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    gazebo = Gazebo(camera_weather=args.camera_weather, camera_config=config,
                    camera_vibration=args.camera_vibration, record_pad_truth=args.record_pad_truth)
    observer_context = PerceptionWorker(create_detector, config, args.model)
    vehicle = Vehicle()
    bridge_context = DecisionBridge(args.decision.resolve(), timeout=args.decision_timeout_s)
    with observer_context as observer, bridge_context as bridge, (
            args.out / "truth.csv").open("x") as truth, (
            args.out / "events.csv").open("x") as events, (
            args.out / "decisions.csv").open("x") as decisions, (
            args.out / "contacts.csv").open("x") as contacts, (
            args.out / "frames.csv").open("x") as frames, (
            args.out / "safety.csv").open("x") as safety, (
            args.out / "control-timing.csv").open("x") as timing, (
            args.out / "lease-timing.csv").open("x") as lease, (
            (args.out / "pad_truth.csv").open("x") if args.record_pad_truth else nullcontext()
    ) as pad_truth, EvidenceWriter(
                args.out, camera_recording=args.camera_recording) as sink:
        evidence = Evidence(sink, truth, events, decisions, contacts, frames, safety, timing,
                            lease, args.out, camera_weather=args.camera_weather,
                            camera_vibration=args.camera_vibration, pad_truth=pad_truth)
        with (args.out / "camera-weather.json").open("x") as weather:
            json.dump(gazebo.weather_metadata(), weather, indent=2)
            weather.write("\n")
        watchdog = VelocityWatchdog(vehicle.setpoint, lease_s=args.execution_lease_s,
                                    control_timing=evidence.timing)
        with drain_after_shutdown(watchdog, lambda: finish_evidence(watchdog, evidence, gazebo)):
            evidence.event("controller", "detector", args.detector)
            evidence.event("controller", "land_handoff_height_m", LAND_HANDOFF_HEIGHT_M)
            north, east = args.approach_offset_ne_m
            evidence.event("controller", "approach_offset_north_m", north)
            evidence.event("controller", "approach_offset_east_m", east)
            evidence.event("controller", "takeoff_height_m", args.takeoff_height_m)
            evidence.event("watchdog", "execution_lease_s", args.execution_lease_s)
            evidence.event("watchdog", "decision_timeout_s", args.decision_timeout_s)
            try:
                if not observer.ready(timeout=5):
                    raise RuntimeError("initial perception worker did not start")
                run(gazebo, vehicle, observer, bridge, watchdog, evidence,
                    limits["timeout_s"] + 1.0, args.blackout_s, args.inject_fault,
                    approach_offset_ne_m=(north, east), takeoff_height_m=args.takeoff_height_m,
                    record_pad_truth=args.record_pad_truth, select_pad_pixel=args.select_pad_pixel)
            except Exception:
                if (vehicle.armed and vehicle.mode == "OFFBOARD"
                        and evidence.states.get(("controller", "phase")) != "passive_stream_loss"):
                    abort_hold_started_ns = time.time_ns()
                    watchdog.hold()
                    if not sink.error:
                        evidence.event("watchdog", "abort_hold_started_realtime_ns",
                                       abort_hold_started_ns)
                        evidence.event("watchdog", "zero_velocity_on_abort", "true")
                raise


if __name__ == "__main__":
    main()
