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
    **{f"POSITION_TARGET_TYPEMASK_{name}_IGNORE": 1 << bit
       for name, bit in MASK_BITS.items()},
)
VELOCITY_MASK = sum(1 << bit for name, bit in MASK_BITS.items() if not name.startswith("V"))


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
