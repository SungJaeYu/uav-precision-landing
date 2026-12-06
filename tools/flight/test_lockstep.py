"""Replay the guidance mission through the outbound MAVLink call boundary."""

from contextlib import nullcontext
from dataclasses import dataclass
import os
from queue import Queue
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_mission_perception import load_mission
from test_vehicle_telemetry import load_vehicle
from watchdog import DecisionBridge, VelocityWatchdog


ZERO = (0, 0, 0)
BRIDGE = os.environ.get("LANDING_DECISION_TEST_BINARY")
RENDEZVOUS_TIMEOUT_S = 5
# MAVLink common dialect POSITION_TARGET_TYPEMASK, omitting FORCE_SET (bit 9).
MASK_BITS = {"X": 0, "Y": 1, "Z": 2, "VX": 3, "VY": 4, "VZ": 5,
             "AX": 6, "AY": 7, "AZ": 8, "YAW": 10, "YAW_RATE": 11}
MAVLINK = SimpleNamespace(
    MAV_FRAME_LOCAL_NED=1,
    MAV_TYPE_ONBOARD_CONTROLLER=18,
    MAV_AUTOPILOT_INVALID=8,
    MAV_STATE_ACTIVE=4,
    MAV_MODE_FLAG_SAFETY_ARMED=128,
    MAV_LANDED_STATE_UNDEFINED=0,
    MAV_LANDED_STATE_ON_GROUND=1,
    MAV_LANDED_STATE_IN_AIR=2,
    MAV_CMD_NAV_LAND=21,
    MAV_CMD_DO_SET_MODE=176,
    MAV_CMD_COMPONENT_ARM_DISARM=400,
    MAV_CMD_SET_MESSAGE_INTERVAL=511,
    MAV_CMD_REQUEST_MESSAGE=512,
    MAVLINK_MSG_ID_HEARTBEAT=0,
    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED=1,
    **{f"POSITION_TARGET_TYPEMASK_{name}_IGNORE": 1 << bit
       for name, bit in MASK_BITS.items()},
)
VELOCITY_MASK = sum(1 << bit for name, bit in MASK_BITS.items() if not name.startswith("V"))
POSITION_MASK = sum(1 << bit for name, bit in MASK_BITS.items() if name not in ("X", "Y", "Z"))


class DepartureLockstepTest(unittest.TestCase):
    def replay(self, disturbance, *, arm_confirmation_delay_ms=0, delayed_send_ms=None):
        vehicle_type = load_vehicle()
        vehicle = vehicle_type()
        sink = vehicle.link.mav
        clock = SimpleNamespace(ms=1000, wall_offset_s=0.0)
        clock.monotonic = lambda: clock.ms / 1000 + clock.wall_offset_s
        clock.time_ns = lambda: clock.ms * 1_000_000

        def sleep(_):
            clock.ms += 50

        clock.sleep = sleep
        vehicle.started = clock.monotonic()
        watchdog = VelocityWatchdog(vehicle.setpoint)
        gazebo = Mock(lock=Lock(), clock_ns=0, reset=False)
        evidence = Mock(clock_ns=0, states={})
        evidence.timing.measure.side_effect = lambda *_: nullcontext()
        bridge = Mock()
        outbound = []
        mode = "POSCTL"
        armed_ms = None
        delay_injected = False

        def command(target_system, target_component, code, confirmation, *params):
            nonlocal mode, armed_ms
            outbound.append((clock.ms, "command", (target_system, target_component,
                                                     code, confirmation, *params)))
            if code == MAVLINK.MAV_CMD_DO_SET_MODE:
                mode = "OFFBOARD"
            if code == MAVLINK.MAV_CMD_COMPONENT_ARM_DISARM and armed_ms is None:
                armed_ms = clock.ms

        def setpoint(*packet):
            nonlocal delay_injected
            outbound.append((clock.ms, "setpoint", packet))
            if clock.ms == delayed_send_ms and not delay_injected:
                clock.wall_offset_s += 0.55
                delay_injected = True

        def snapshot():
            stamp = clock.time_ns()
            gazebo.clock_ns = stamp
            image = SimpleNamespace(run_id=1, epoch=0, frame_id=clock.ms, captured_ns=stamp)
            return stamp, (image, clock.monotonic(), None), [], [], False, False

        def poll(now, _event):
            # ENU starting point east=-2 m, north=1 m, up=-0.5 m.
            down, vz = 0.5, 0.0
            north, vx = 1, 0.0
            elapsed_ms = clock.ms - 1000
            if disturbance == "persistent" or (disturbance == "late" and elapsed_ms < 20_000):
                # Synthetic triangular estimate with a 0.75 m/s slope. The
                # vehicle stays grounded. The late profile then resets to the
                # settled reference and reports zero vertical velocity.
                cycle_s = (elapsed_ms % 2000) / 1000
                down += 0.75 * abs(1 - cycle_s)
                vz = -0.75 if cycle_s < 1 else 0.75
            since_arm_ms = None if armed_ms is None else clock.ms - armed_ms
            armed = since_arm_ms is not None and since_arm_ms > arm_confirmation_delay_ms
            if since_arm_ms is not None and not armed:
                # A 0.1 m/s horizontal estimate drift while the reported state
                # remains grounded. It must not affect the first ARM's target.
                north += since_arm_ms / 10_000
                vx = 0.1
            if armed:
                climb_s = max(0.0, (since_arm_ms - arm_confirmation_delay_ms - 50) / 1000)
                down -= min(climb_s, 4.0)
                vz = -1.0 if 0 < climb_s < 4.0 else 0.0
            vehicle.position = SimpleNamespace(x=north, y=-2, z=down, vx=vx, vy=0, vz=vz,
                                               time_boot_ms=clock.ms)
            vehicle.mode = mode
            vehicle.armed = armed
            vehicle.landed = not armed or since_arm_ms - arm_confirmation_delay_ms <= 50
            vehicle.attitude = ZERO
            vehicle.received = dict.fromkeys(
                ("HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE", "EXTENDED_SYS_STATE"), now,
            )
            return True

        sink.command_long_send.side_effect = command
        sink.set_position_target_local_ned_send.side_effect = setpoint
        gazebo.snapshot.side_effect = snapshot
        vehicle.poll = poll
        with (
            load_mission() as mission,
            patch.object(mission, "time", clock),
            patch.dict(vehicle_type.setpoint.__globals__, time=clock, MAV=MAVLINK),
            self.assertRaisesRegex(RuntimeError, "simulation deadline in (takeoff|approach)"),
        ):
            mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 28, 0, None,
                        approach_offset_ne_m=(4, -2), takeoff_height_m=4)
        bridge.decide.assert_not_called()
        return outbound

    def test_startup_estimate_blocks_arm_until_stationary_and_anchors_targets(self):
        for profile, arm_ms, approach_ms in (
            ("steady", 3550, 8150), ("persistent", None, None), ("late", 22_000, 26_600),
        ):
            with self.subTest(profile=profile):
                trace = self.replay(profile)
                self.assertEqual(trace, self.replay(profile))
                arms = [entry for entry in trace if entry[1] == "command" and entry[2][2] == 400]
                positions = [(stamp, packet[5:8]) for stamp, kind, packet in trace
                             if kind == "setpoint" and packet[4] == POSITION_MASK]
                for _, kind, packet in trace:
                    if kind == "command":
                        self.assertNotEqual(packet[2], MAVLINK.MAV_CMD_NAV_LAND)
                    else:
                        self.assertEqual(packet[1:4], (1, 1, MAVLINK.MAV_FRAME_LOCAL_NED))
                        self.assertIn(packet[4], (POSITION_MASK, VELOCITY_MASK))
                        if packet[4] == VELOCITY_MASK:
                            self.assertEqual(packet[8:11], ZERO)
                self.assertTrue(positions)
                grounded_positions = [xyz for stamp, xyz in positions
                                      if arm_ms is None or stamp < arm_ms]
                self.assertTrue(grounded_positions)
                self.assertEqual({xyz[:2] for xyz in grounded_positions}, {(1, -2)})
                if arm_ms is None:
                    self.assertEqual(arms, [])
                    continue
                self.assertEqual(arms, [(arm_ms, "command", (1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0))])
                preceding = trace[trace.index(arms[0]) - 1]
                self.assertEqual(preceding[:2], (arm_ms, "setpoint"))
                self.assertEqual(preceding[2][4:8], (POSITION_MASK, 1, -2, -3.5))
                self.assertEqual({xyz for stamp, xyz in positions if arm_ms <= stamp < approach_ms},
                                 {(1, -2, -3.5)})
                approach = [(stamp, xyz) for stamp, xyz in positions if stamp >= approach_ms]
                self.assertEqual(approach[0], (approach_ms, (5, -4, -3.5)))
                self.assertEqual({xyz for _, xyz in approach}, {(5, -4, -3.5)})

    def test_delayed_arm_confirmation_keeps_targets_fixed_across_retry(self):
        trace = self.replay("steady", arm_confirmation_delay_ms=1500)
        arms = [stamp for stamp, kind, packet in trace if kind == "command"
                and packet[2] == MAVLINK.MAV_CMD_COMPONENT_ARM_DISARM and packet[4] == 1]
        self.assertEqual(arms, [3550, 4600])
        targets = dict.fromkeys(packet[5:8] for stamp, kind, packet in trace
                                if stamp >= arms[0] and kind == "setpoint"
                                and packet[4] == POSITION_MASK)
        self.assertEqual(list(targets), [(1, -2, -3.5), (5, -4, -3.5)])

    def test_stale_arm_candidate_does_not_replace_warmup_target_or_skip_requalification(self):
        trace = self.replay("late", delayed_send_ms=22_000)
        arms = [stamp for stamp, kind, packet in trace if kind == "command"
                and packet[2] == MAVLINK.MAV_CMD_COMPONENT_ARM_DISARM]
        self.assertEqual(arms, [23_050])
        positions = {stamp: packet[5:8] for stamp, kind, packet in trace
                     if kind == "setpoint" and packet[4] == POSITION_MASK}
        self.assertEqual(positions[22_000], (1, -2, -3.5))
        self.assertEqual(positions[22_050], (1, -2, -2.75))
        self.assertEqual(positions[23_050], (1, -2, -3.5))


@dataclass(frozen=True)
class SceneTick:
    now_ms: int
    frame_id: int | None
    capture_ms: int | None
    visible: bool = True
    wall_advance_ms: int = 10


class WatchdogTicks:
    """Let the real watchdog worker poll once per logical clock step."""

    def __init__(self, watchdog):
        self.watchdog = watchdog
        self.polled = Queue()
        self.steps = Queue()

    def clear(self):
        pass

    def set(self):
        if self.watchdog.stop:
            self.steps.put(None)

    def wait(self, _timeout):
        self.polled.put(None)
        self.steps.get()

    def ready(self):
        self.polled.get(timeout=RENDEZVOUS_TIMEOUT_S)

    def poll(self):
        self.steps.put(None)
        self.ready()


@unittest.skipUnless(BRIDGE, "run via the landing_lockstep CTest target")
class LandingLockstepTest(unittest.TestCase):
    def replay(self, frames, *, stall=False):
        # Prepend 500 ms of distinct takeoff positions before the original
        # first guidance frame. Keep its capture time and replay tick number.
        prepare_ms = frames[1].now_ms - 550
        prepare = SceneTick(prepare_ms, frames[0].frame_id, prepare_ms, wall_advance_ms=50)
        settle = [SceneTick(stamp, None, None, wall_advance_ms=50)
                  for stamp in range(prepare_ms + 50, frames[1].now_ms, 50)]
        # Keep the guidance wall clock at its original values so the
        # watchdog test still exercises the exact floating-point lease boundary.
        wall_start_ms = frames[0].wall_advance_ms - 50 * (1 + len(settle))
        frames = [prepare, *settle, *frames[1:]]
        vehicle_type = load_vehicle()
        vehicle = vehicle_type()
        sink = vehicle.link.mav
        vehicle.request_streams = Mock()
        vehicle.land = Mock()
        clock = SimpleNamespace(wall_ms=wall_start_ms, sensor_ms=0, tick=0)
        clock.monotonic = lambda: clock.wall_ms / 1000
        clock.time_ns = lambda: clock.wall_ms * 1_000_000
        vehicle.started = clock.monotonic()
        packets = []
        stalled_ticks = []
        sink.set_position_target_local_ned_send.side_effect = (
            lambda *args: packets.append((clock.tick - len(settle), args))
        )
        watchdog = VelocityWatchdog(vehicle.setpoint, lease_s=5.0 if stall else 0.20)
        worker = WatchdogTicks(watchdog)
        watchdog.changed = worker

        def sleep(duration):
            if stall and duration > watchdog.lease_s:
                for _ in range(round(duration * 100)):
                    clock.wall_ms += 10
                    worker.poll()
                    stalled_ticks.append((len(packets), watchdog.expired))
            else:
                clock.wall_ms += frames[clock.tick - 1].wall_advance_ms

        clock.sleep = sleep

        def snapshot():
            index = clock.tick
            clock.tick += 1
            if index >= len(frames):
                clock.sensor_ms += 1000
                return clock.sensor_ms * 1_000_000, None, [], [], False, False
            frame_tick = frames[index]
            clock.sensor_ms = frame_tick.now_ms
            seconds, remainder_ms = divmod(clock.sensor_ms, 1000)
            gazebo.on_clock(
                SimpleNamespace(sim=SimpleNamespace(sec=seconds, nsec=remainder_ms * 1_000_000))
            )
            worker.poll()
            image = None
            if frame_tick.frame_id is not None:
                frame = SimpleNamespace(run_id=1, epoch=0, frame_id=frame_tick.frame_id,
                                        captured_ns=frame_tick.capture_ms * 1_000_000)
                image = (frame, clock.monotonic(), frame_tick.visible)
            return clock.sensor_ms * 1_000_000, image, [], [], False, False

        def poll(now, _event):
            vehicle.position = SimpleNamespace(
                x=0, y=0, z=0 if clock.tick == 1 else -2.8, vx=0, vy=0, vz=0.1,
                time_boot_ms=clock.sensor_ms,
            )
            vehicle.mode = "OFFBOARD"
            vehicle.armed = clock.tick > 1
            vehicle.landed = clock.tick == 1
            vehicle.attitude = ZERO
            vehicle.received = dict.fromkeys(("HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE", "EXTENDED_SYS_STATE"), now)
            return True

        def observe(_observer, image, _attitude):
            frame, received, visible = image
            return {
                "frame": vars(frame), "offset_ned_m": (0, 0, 2.8),
                "valid": visible, "reason": "detected" if visible else "pad_occluded",
            }, received

        evidence = Mock(clock_ns=0, states={})
        evidence.timing.measure.side_effect = lambda *_: nullcontext()
        vehicle.poll = poll
        with (
            load_mission() as mission,
            patch.object(mission, "time", clock),
            patch.object(mission, "raw_observation", side_effect=observe),
            patch.dict(vehicle_type.setpoint.__globals__, time=clock, MAV=MAVLINK),
            patch("watchdog.time", clock),
            DecisionBridge(BRIDGE, timeout=2.0) as bridge,
            watchdog,
        ):
            gazebo = mission.Gazebo.__new__(mission.Gazebo)
            gazebo.lock = Lock()
            gazebo.clock_ns = 0
            gazebo.image_epoch = 0
            gazebo.reset = False
            gazebo.snapshot = snapshot
            worker.ready()
            with self.assertRaisesRegex(RuntimeError, (
                "companion velocity intent expired" if stall else "simulation deadline"
            )):
                mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 1.55, 0,
                            "stalled_guidance" if stall else None)

        vehicle.land.assert_not_called()
        rows = [tuple(call.args[0]) for call in evidence.decisions.writerow.call_args_list]
        expirations = [tuple(call.args[0]) for call in evidence.lease.writerow.call_args_list]
        return packets, rows, stalled_ticks, expirations

    def test_replay_drops_stale_or_missing_frame_and_requalifies_distinct_frames(self):
        frames = [
            SceneTick(1000, 1, 1000),  # prepare
            SceneTick(1010, 2, 1010), SceneTick(1020, 2, 1010), SceneTick(1030, 3, 1030),
            SceneTick(1229, 3, 1030, wall_advance_ms=0),
            SceneTick(1230, 3, 1030), SceneTick(1231, 3, 1030),
            SceneTick(1240, 4, 1240), SceneTick(1250, 4, 1240), SceneTick(1260, 5, 1260),
            SceneTick(1270, 6, 1270, visible=False), SceneTick(1280, None, None),
            SceneTick(1290, 7, 1290), SceneTick(1300, 8, 1300),
        ]
        trace = self.replay(frames)
        self.assertEqual(trace, self.replay(frames))
        packets, rows, _, expirations = trace
        self.assertEqual([row[4] for row in rows], [
            "Align", "Align", "Descend", "Descend", "Hold", "Hold", "Align",
            "Align", "Descend", "Hold", "Hold", "Align", "Descend",
        ])
        descents = [tick for tick, packet in packets if packet[4] == VELOCITY_MASK
                    and packet[10] > 0]
        self.assertEqual(descents, [4, 5, 10, 14])
        for tick in (6, 7, 11, 12):
            self.assertIn(ZERO, [packet[8:11] for sent_tick, packet in packets
                                 if sent_tick == tick and packet[4] == VELOCITY_MASK])
        self.assertEqual(rows[3][2], 199)
        self.assertEqual([row[2] for row in rows[4:6]], ["", ""])
        self.assertEqual(rows[9][3], "pad_occluded")
        self.assertIn("observation_sim_invalid", [entry[1] for entry in expirations])

    def test_stopped_guidance_clears_command_and_stays_neutral(self):
        frames = [
            SceneTick(1000, 1, 1000), SceneTick(1010, 2, 1010),
            SceneTick(1020, 3, 1020), SceneTick(1030, 4, 1030),
        ]
        trace = self.replay(frames, stall=True)
        self.assertEqual(trace, self.replay(frames, stall=True))
        packets, _, stalled_ticks, expirations = trace
        last_descent = max(index for index, (_, packet) in enumerate(packets) if packet[10] > 0)
        first_zero = last_descent + 1
        self.assertEqual(packets[first_zero][1][8:11], ZERO)
        self.assertEqual(stalled_ticks[:19], [(first_zero, False)] * 19)
        self.assertEqual(stalled_ticks[19:499], [(first_zero + 1, False)] * 480)
        self.assertEqual(stalled_ticks[499:], [(first_zero + 1, True)] * 6)
        self.assertEqual([entry[1:3] for entry in expirations], [
            ("observation_lease", "watchdog"), ("execution_lease", "watchdog"),
        ])
        self.assertTrue(all(packet[8:11] == ZERO for _, packet in packets[first_zero:]))


if __name__ == "__main__":
    unittest.main()
