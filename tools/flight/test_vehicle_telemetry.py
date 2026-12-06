from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_mission_perception import load_mission
from watchdog import VelocityWatchdog


def load_vehicle():
    pymavlink = ModuleType("pymavlink")
    pymavlink.mavutil = SimpleNamespace(
        mavlink=SimpleNamespace(MAV_MODE_FLAG_SAFETY_ARMED=128),
        mavlink_connection=Mock(),
        mode_string_v10=lambda _: "OFFBOARD",
    )
    spec = spec_from_file_location("vehicle", Path(__file__).with_name("vehicle.py"))
    vehicle = module_from_spec(spec)
    with patch.dict(sys.modules, {"pymavlink": pymavlink}):
        spec.loader.exec_module(vehicle)
    return vehicle.Vehicle


def attitude(roll):
    return SimpleNamespace(get_type=lambda: "ATTITUDE", get_srcSystem=lambda: 1,
                           get_srcComponent=lambda: 1, roll=roll, pitch=0, yaw=0)


class VehicleTelemetryTest(unittest.TestCase):
    def setUp(self):
        self.vehicle = load_vehicle()()
        self.vehicle.link.select.return_value = False
        self.vehicle.link.mav.buf_len.return_value = 0
        self.tick = self.vehicle.started
        self.vehicle.last_heartbeat_sent = self.tick
        self.on_event = Mock()

    def test_endless_receive_yields_without_applying_incomplete_batch(self):
        def recv(**_):
            if self.vehicle.link.recv_match.call_count > 64:
                self.fail("one poll consumed more than its receive budget")
            return attitude(1)

        self.vehicle.link.recv_match.side_effect = recv
        self.vehicle.link.select.return_value = True
        self.vehicle.received = {kind: self.tick for kind in ("HEARTBEAT", "LOCAL_POSITION_NED")}
        self.vehicle.mode = "OFFBOARD"
        self.vehicle.armed = True
        self.vehicle.position = object()
        with patch("time.thread_time", return_value=0):
            self.assertFalse(self.vehicle.poll(self.tick + 0.05, self.on_event))
        self.assertEqual(self.vehicle.mode, "OFFBOARD")
        self.assertTrue(self.vehicle.armed)
        self.assertEqual(self.vehicle.received, {
            kind: self.tick for kind in ("HEARTBEAT", "LOCAL_POSITION_NED")
        })
        self.assertIsNone(self.vehicle.attitude)

    def test_small_batch_after_a_gap_does_not_refresh_old_attitude(self):
        self.vehicle.link.recv_match.side_effect = [None, attitude(1), None]
        self.vehicle.poll(self.tick + 0.05, self.on_event)
        self.vehicle.poll(self.tick + 0.90, self.on_event)
        self.assertAlmostEqual(self.vehicle.received["ATTITUDE"], self.tick + 0.05)

    def test_cpu_budget_limits_receive(self):
        self.vehicle.link.recv_match.return_value = attitude(1)
        self.vehicle.link.select.return_value = True
        with patch("time.thread_time", side_effect=[0, 0.002, 0.03]):
            self.assertFalse(self.vehicle.poll(self.tick + 0.05, self.on_event))
        self.assertEqual(self.vehicle.link.recv_match.call_count, 2)
        self.assertIsNone(self.vehicle.attitude)

    def test_slow_last_message_without_backlog_does_not_abort(self):
        self.vehicle.link.recv_match.return_value = attitude(1)
        with patch("time.thread_time", side_effect=[0, 0.03]):
            self.vehicle.poll(self.tick + 0.05, self.on_event)
        self.assertEqual(self.vehicle.link.recv_match.call_count, 1)
        self.assertEqual(self.vehicle.attitude, (1, 0, 0))

    def test_undefined_landed_state_does_not_refresh_cached_airborne_status(self):
        extended = SimpleNamespace(**vars(attitude(0)))
        extended.get_type = lambda: "EXTENDED_SYS_STATE"
        extended.landed_state = 0
        self.vehicle.landed = False
        self.vehicle.received["EXTENDED_SYS_STATE"] = self.tick - 1
        self.vehicle.link.recv_match.side_effect = [extended, None]
        mav = SimpleNamespace(MAV_LANDED_STATE_UNDEFINED=0)
        with patch.dict(self.vehicle.poll.__globals__, MAV=mav):
            self.vehicle.poll(self.tick + 0.05, self.on_event)
        self.assertIs(self.vehicle.landed, False)
        self.assertEqual(self.vehicle.received["EXTENDED_SYS_STATE"], self.tick - 1)
        self.on_event.assert_not_called()

    def test_startup_burst_requires_fresh_complete_telemetry_before_takeoff(self):
        self.vehicle.link.recv_match.return_value = attitude(1)
        self.vehicle.link.select.return_value = True
        self.vehicle.position = object()
        self.vehicle.landed = True
        self.vehicle.received = {kind: self.tick for kind in ("HEARTBEAT", "LOCAL_POSITION_NED")}
        with patch("time.thread_time", side_effect=[0, 0.03]):
            self.assertFalse(self.vehicle.poll(self.tick + 0.05, self.on_event))
        self.assertIsNone(self.vehicle.position)
        self.assertIsNone(self.vehicle.landed)
        self.assertEqual(self.vehicle.received, {
            kind: self.tick for kind in ("HEARTBEAT", "LOCAL_POSITION_NED")
        })

        heartbeat = SimpleNamespace(**vars(attitude(1)))
        heartbeat.get_type = lambda: "HEARTBEAT"
        heartbeat.custom_mode = 0
        heartbeat.base_mode = 0
        position = SimpleNamespace(**vars(attitude(1)))
        position.get_type = lambda: "LOCAL_POSITION_NED"
        self.vehicle.link.select.return_value = False
        self.vehicle.link.recv_match.side_effect = [
            heartbeat, position, None,  # remainder of the ambiguous startup burst
            position, None,  # newer position alone cannot authorize takeoff
            heartbeat, attitude(3), None,
        ]
        for shift in (0.10, 0.15):
            self.assertFalse(self.vehicle.poll(
                self.tick + shift, self.on_event,
            ))
        self.assertEqual(self.vehicle.received["HEARTBEAT"], self.tick)
        self.assertTrue(self.vehicle.poll(self.tick + 0.20, self.on_event))
        self.assertIs(self.vehicle.position, position)
        self.assertAlmostEqual(self.vehicle.received["HEARTBEAT"], self.tick + 0.15)

    def test_mission_holds_on_backlog_and_requires_fresh_alignment_to_resume(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent), load_mission() as mission:
                tick = 0
                vehicle = self.vehicle
                vehicle.setpoint = Mock(side_effect=lambda *, velocity=None, **_: velocity)
                vehicle.request_streams = Mock()
                vehicle.land = Mock()
                clock = Mock()
                clock.monotonic.side_effect = lambda: 1 + tick * 0.05
                clock.time_ns.side_effect = lambda: 1_000_000_000 + tick * 50_000_000
                gazebo = Mock()
                gazebo.observation_current.side_effect = lambda *_: nullcontext(True)
                evidence = Mock(clock_ns=0, states={})
                evidence.timing.measure.side_effect = lambda *_: nullcontext()
                watchdog = VelocityWatchdog(vehicle.setpoint)
                bridge = Mock()
                bridge.decide.return_value = "Descend", "1", "centered"

                def snapshot():
                    nonlocal tick
                    tick += 1
                    now = clock.time_ns()
                    frame = SimpleNamespace(run_id=1, epoch=0, frame_id=tick, captured_ns=now)
                    return now, (frame, clock.monotonic(), None), [], [], False, False

                def poll(now, _):
                    if tick == 4 or (persistent and tick >= 4):
                        return False
                    vehicle.position = SimpleNamespace(
                        x=0, y=0, z=0 if tick == 1 else -2.8, vx=0, vy=0, vz=0.1,
                    )
                    vehicle.mode = "OFFBOARD"
                    vehicle.armed = tick > 1
                    vehicle.landed = tick == 1
                    vehicle.received = {
                        kind: now for kind in ("HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE")
                    }
                    return True

                def observe(_observer, image, _attitude):
                    frame, received, _ = image
                    return {
                        "frame": vars(frame), "offset_ned_m": (0, 0, 2.8),
                        "valid": True, "reason": "detected",
                    }, received

                gazebo.snapshot.side_effect = snapshot
                vehicle.poll = Mock(side_effect=poll)
                with (
                    patch.object(mission, "time", clock),
                    patch("watchdog.time", clock),
                    patch.object(mission, "raw_observation", side_effect=observe),
                ):
                    error = "stale_px4_local_position" if persistent else "simulation deadline"
                    with self.assertRaisesRegex(RuntimeError, error):
                        mission.run(gazebo, vehicle, None, bridge, watchdog, evidence,
                                    2 if persistent else 0.26, 0, None)

                sent = [item.kwargs["velocity"] for item in vehicle.setpoint.call_args_list
                        if "velocity" in item.kwargs]
                self.assertGreater(sent[1][2], 0)
                self.assertEqual(sent[2], (0, 0, 0))
                if persistent:
                    self.assertTrue(all(velocity == (0, 0, 0) for velocity in sent[2:]))
                else:
                    self.assertEqual(sent[3], (0, 0, 0))
                    self.assertGreater(sent[4][2], 0)
                vehicle.land.assert_not_called()
                hold = evidence.decisions.writerow.call_args_list[2].args[0]
                self.assertEqual(hold[1:3], ["", ""])
                self.assertEqual(hold[9:12], [0, 0, 0])
                self.assertEqual(len(hold), 15)

    def test_prearm_commands_require_fresh_heartbeat_and_position(self):
        cases = (
            ("HEARTBEAT", 2.5, "MANUAL", "offboard"),
            ("LOCAL_POSITION_NED", 0.5, "OFFBOARD", "arm"),
            ("LOCAL_POSITION_NED", None, "OFFBOARD", "arm"),
        )
        for stale_kind, age, mode, expected_command in cases:
            with self.subTest(stale_kind=stale_kind, age=age), load_mission() as mission:
                tick = 0
                clock = Mock()
                clock.monotonic.side_effect = lambda: (10, 12, 12.1, 12.2)[tick]
                gazebo = Mock()
                vehicle = self.vehicle
                vehicle.position = SimpleNamespace(x=0, y=0, z=0)
                vehicle.mode, vehicle.armed, vehicle.landed = mode, False, True
                vehicle.setpoint, vehicle.request_streams = Mock(), Mock()
                commands = []
                vehicle.offboard = lambda: commands.append((tick, "offboard"))
                vehicle.arm = lambda: commands.append((tick, "arm"))
                evidence = Mock(clock_ns=0)
                evidence.timing.measure.side_effect = lambda *_: nullcontext()

                def sleep(_):
                    nonlocal tick
                    tick += 1

                def snapshot():
                    return (1 + tick) * 1_000_000_000, object(), [], [], False, False

                clock.sleep.side_effect = sleep
                def poll(now, _):
                    vehicle.received = {kind: now for kind in ("HEARTBEAT", "LOCAL_POSITION_NED")}
                    if tick == 1:
                        if age is None:
                            del vehicle.received[stale_kind]
                        else:
                            vehicle.received[stale_kind] = now - age
                    return True

                gazebo.snapshot.side_effect = snapshot
                vehicle.poll = poll
                with (
                    patch.object(mission, "time", clock),
                    self.assertRaisesRegex(RuntimeError, "simulation deadline in takeoff"),
                ):
                    mission.run(gazebo, vehicle, None, Mock(), VelocityWatchdog(vehicle.setpoint),
                                evidence, 2, 0, None)

                self.assertEqual(commands, [(2, expected_command)])

    def test_guidance_and_land_recheck_telemetry_after_the_tick(self):
        for phase in ("velocity", "land", "held_velocity"):
            for stale_kind, age in ((None, 0), ("LOCAL_POSITION_NED", 0.49), ("HEARTBEAT", 2.49)):
                with self.subTest(phase=phase, kind=stale_kind), load_mission() as mission:
                    velocities, land_commands, deadline = self.run_delayed_guidance(
                        mission, phase, stale_kind, age,
                    )
                    if phase == "land":
                        self.assertEqual(land_commands, [] if stale_kind else [True])
                    elif phase == "held_velocity":
                        self.assertGreater(velocities[-2 if stale_kind else -1][2], 0)
                        if stale_kind:
                            self.assertEqual(velocities[-1], (0, 0, 0))
                        self.assertAlmostEqual(deadline, 10.11 if stale_kind else 10.30)
                    elif stale_kind:
                        self.assertTrue(all(velocity == (0, 0, 0) for velocity in velocities))
                    else:
                        self.assertGreater(velocities[-1][2], 0)

    def run_delayed_guidance(self, mission, phase, stale_kind, age):
        tick = 0
        delay = 0.0
        held_deadline = None
        wall_time = 10.0

        def sleep(_):
            nonlocal wall_time
            wall_time += 0.05

        clock = SimpleNamespace(
            monotonic=lambda: wall_time + delay,
            time_ns=lambda: tick * 50_000_000,
            sleep=sleep,
        )
        vehicle = self.vehicle
        vehicle.request_streams = Mock()
        velocities = []
        land_commands = []

        def setpoint(*, velocity=None, send_guard=None, **_):
            if velocity is not None:
                with send_guard() if send_guard else nullcontext(True) as allowed:
                    transmitted = velocity if allowed else (0, 0, 0)
                    velocities.append(transmitted)
                    return transmitted

        def land(*, send_guard):
            nonlocal delay
            delay = 0.02
            with send_guard() as allowed:
                if allowed:
                    land_commands.append(allowed)
                return allowed

        vehicle.setpoint = setpoint
        vehicle.land = Mock(side_effect=land)
        watchdog = VelocityWatchdog(vehicle.setpoint, lease_s=5)
        gazebo = Mock()
        gazebo.observation_current.side_effect = lambda *_: nullcontext(True)
        evidence = Mock(clock_ns=0, states={})
        evidence.timing.measure.side_effect = lambda *_: nullcontext()

        def snapshot():
            nonlocal tick, held_deadline
            tick += 1
            if phase == "held_velocity" and tick == 4:
                held_deadline = watchdog.observation_deadline
                watchdog._expire_due(clock.monotonic(), "watchdog")
            now_ns = clock.time_ns()
            frame = SimpleNamespace(run_id=1, epoch=0, frame_id=tick, captured_ns=now_ns)
            return now_ns, (frame, clock.monotonic(), None), [], [], False, False

        def poll(now, _event):
            vehicle.position = SimpleNamespace(x=0, y=0, z=0 if tick == 1 else -2.8,
                                               vx=0, vy=0, vz=0.1)
            vehicle.mode = "OFFBOARD"
            vehicle.armed = tick > 1
            vehicle.landed = tick == 1
            vehicle.received = dict.fromkeys(("HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE"), now)
            if tick == 3 and stale_kind:
                vehicle.received[stale_kind] = now - age
            return True

        def observe(_observer, image, _attitude):
            frame, received, _ = image
            return {"frame": vars(frame), "offset_ned_m": (0, 0, 0.9 if phase == "land" else 2.8),
                    "valid": True, "reason": "detected"}, received

        def decide(*_):
            nonlocal delay
            if phase == "velocity" and tick == 3:
                delay = 0.02
            return "Descend", "1", "centered"

        gazebo.snapshot.side_effect = snapshot
        vehicle.poll = poll
        bridge = SimpleNamespace(decide=decide)
        with (
            patch.object(mission, "time", clock),
            patch("watchdog.time", clock),
            patch.object(mission, "raw_observation", side_effect=observe),
            patch.object(mission, "LAND_HANDOFF_DWELL_NS", 0),
            patch.object(mission, "LAND_HANDOFF_MIN_DISTINCT_FRAMES", 1),
            self.assertRaisesRegex(RuntimeError, "simulation deadline"),
        ):
            mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 0.11, 0, None)
        if phase == "land":
            vehicle.land.assert_called_once()
        return velocities, land_commands, held_deadline
