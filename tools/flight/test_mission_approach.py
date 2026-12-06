"""Verify the fixed approach phase through the SITL mission loop."""

from contextlib import nullcontext
from queue import Queue
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from test_lockstep import MAVLINK, VELOCITY_MASK
from test_mission_perception import load_mission
from test_vehicle_telemetry import load_vehicle


POSITION_MASK = (VELOCITY_MASK & ~7) | 56


class GuidanceStarted(Exception):
    """End the fake flight when the guidance decision stage is reached."""


class MissionApproachTest(unittest.TestCase):
    def test_transfers_only_after_takeoff_and_waits_for_stable_arrival(self):
        # Local takeoff (1, -2, 0.5), height 4, followed by a (4, -2) transfer.
        home = (1, -2, -3.5)
        approach = (5, -4, -3.5)
        rows = [
            (1, -2, 0.5),
            (1.2, -2, -3.5),  # takeoff must first settle at home
            *[home] * 11,
            (5, -3.85, -3.5),
            (5, -4, -3.35),
            (*approach, 0.12, 0.12, 0),
            (*approach, 0, 0, -0.16),
            approach,
        ]
        evidence, vehicle, commands = self.run_mission(
            rows, approach_offset_ne_m=(4, -2), takeoff_height_m=4)
        self.assertEqual(commands, [(i, call(position=home)) for i in range(13)]
                         + [(i, call(position=approach)) for i in range(13, 17)])
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (12, "approach"), (17, "guidance")])
        self.assert_no_commands(vehicle)

    def test_takeoff_waits_for_altitude_to_stop_changing(self):
        rows = [(0, 0, 0), (0, 0, -2.70), (0, 0, -2.72), (0, 0, -2.74)]
        rows += [(0, 0, -2.74)] * 10
        evidence, _, _ = self.run_mission(rows)
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (13, "guidance")])

    def test_takeoff_dwell_uses_px4_time_on_a_slow_host(self):
        home = (0, 0, -2.8)
        evidence, _, _ = self.run_mission(
            [(0, 0, 0)] + [home] * 11, wall_interval_s=0.175, receive_age_s=0.175)
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (11, "guidance")])

    def test_nonfinite_home_or_transfer_target_is_never_sent(self):
        for initial, offset in (
            ((float("nan"), 0, 0), (0, 0)),
            ((1e308, 0, 0), (1e308, 0)),
        ):
            with self.subTest(initial=initial, offset=offset):
                evidence, vehicle, commands = self.run_mission(
                    [initial], stop=RuntimeError, fault="non-finite mission position target",
                    approach_offset_ne_m=offset)
                self.assertEqual(evidence.phase_changes, [])
                self.assertEqual(commands, [])
                self.assert_no_commands(vehicle)

    def test_takeoff_restarts_dwell_after_stale_or_unknown_telemetry(self):
        home = (0, 0, -2.8)
        for state in (
            {"stale": "LOCAL_POSITION_NED"},
            {"stale": "EXTENDED_SYS_STATE"},
            {"landed": None},
        ):
            with self.subTest(state=state):
                evidence, _, _ = self.run_mission(
                    [(0, 0, 0)] + [home] * 22, tick_overrides={11: state})
                self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (22, "guidance")])

    def test_default_enters_guidance_from_takeoff(self):
        home = (0, 0, -2.8)
        evidence, vehicle, commands = self.run_mission([(0, 0, 0)] + [home] * 11)
        self.assertEqual(commands, [(i, call(position=home)) for i in range(12)])
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (11, "guidance")])
        self.assert_no_commands(vehicle)

    def test_approach_aborts_on_stale_or_revoked_telemetry(self):
        for fault, override, neutral in (
            ("stale_px4_heartbeat", {"stale": "HEARTBEAT"}, True),
            ("stale_px4_local_position", {"stale": "LOCAL_POSITION_NED"}, True),
            ("px4_left_offboard", {"mode": "AUTO_LAND"}, False),
            ("px4_left_offboard", {"armed": False}, False),
            ("px4_airborne_state_lost", {"landed": True}, True),
            ("px4_airborne_state_lost", {"stale": "EXTENDED_SYS_STATE"}, True),
        ):
            with self.subTest(fault=fault, override=override):
                home = (0, 0, -2.8)
                evidence, vehicle, commands = self.run_mission(
                    [(0, 0, 0)] + [home] * 11 + [(1, 0, -2.8), (4, 0, -2.8)],
                    stop=RuntimeError, fault=fault, override=override, approach_offset_ne_m=(4, 0))
                self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (11, "approach")])
                self.assertEqual(commands[12:], [(12, call(position=(4, 0, -2.8)))]
                                 + ([(13, call(velocity=(0, 0, 0)))] if neutral else []))
                self.assert_no_commands(vehicle)

    def test_transfer_send_checks_freshness_after_waiting_for_mavlink_lock(self):
        evidence, vehicle, commands = self.run_mission(
            [(0, 0, 0)] + [(0, 0, -2.8)] * 11 + [(1, 0, -2.8)],
            stop=RuntimeError, fault="stale_px4_local_position", lock_delay=0.55,
            approach_offset_ne_m=(4, 0))
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (11, "approach")])
        self.assertEqual(commands[-1], (12, call(velocity=(0, 0, 0))))
        packet = vehicle.link.mav.set_position_target_local_ned_send.call_args.args
        self.assertEqual(packet[3:11], (MAVLINK.MAV_FRAME_LOCAL_NED, VELOCITY_MASK, *(0,) * 6))
        self.assert_no_commands(vehicle)

    def test_cached_arrival_image_is_ignored_until_a_new_frame(self):
        home = (0, 0, -2.8)
        approach = (4, 0, -2.8)
        evidence, _, _ = self.run_mission(
            [(0, 0, 0)] + [home] * 11 + [approach] * 3,
            approach_offset_ne_m=(4, 0), entry_frame_check=True)
        self.assertEqual(evidence.phase_changes, [(0, "takeoff"), (11, "approach"), (12, "guidance")])
        reasons = [entry.args[0][3] for entry in evidence.decisions.writerow.call_args_list]
        self.assertEqual(reasons, ["awaiting_post_approach_image"] * 2)

    def run_mission(self, rows, *, stop=GuidanceStarted, fault=None, override=None,
                    lock_delay=0, entry_frame_check=False, wall_interval_s=0.05, receive_age_s=0,
                    tick_overrides=None, **options):
        index = 0
        delayed_s = 0
        commands = []
        evidence = Mock(clock_ns=0, states={})
        evidence.phase_changes = []
        evidence.timing.measure.side_effect = lambda *_: nullcontext()
        clock = Mock()
        clock.monotonic.side_effect = lambda: 1 + index * wall_interval_s + delayed_s
        clock.time_ns.return_value = 0
        gazebo = Mock(lock=Lock(), reset=False)
        vehicle_type = load_vehicle()
        vehicle = vehicle_type()
        vehicle.attitude = (0, 0, 0)
        vehicle.arm, vehicle.offboard, vehicle.land, vehicle.request_streams = (Mock() for _ in range(4))
        bridge = Mock()
        if entry_frame_check:
            bridge.decide.return_value = ("Hold", "0", "missing_frame")
        else:
            bridge.decide.side_effect = GuidanceStarted
        watchdog = Mock(expirations=Queue())
        watchdog.publish.side_effect = lambda velocity, **_: velocity

        def snapshot():
            stamp = (index + 1) * 50_000_000
            gazebo.clock_ns = stamp
            capture = 675_000_000 if entry_frame_check and index == 13 else stamp
            frame = SimpleNamespace(captured_ns=capture, run_id=1, epoch=0, frame_id=index + 1)
            return stamp, (frame, 0, None), [], [], False, False

        def poll(now, _event):
            if entry_frame_check and index == 12:
                with gazebo.lock:
                    gazebo.clock_ns = 675_000_000
            state = (tick_overrides or {}).get(index, {})
            if override is not None and index == len(rows) - 1:
                state = override
            xyz = rows[index]
            vehicle.position = SimpleNamespace(**dict(zip(
                ("x", "y", "z", "vx", "vy", "vz"), xyz if len(xyz) == 6 else (*xyz, 0, 0, 0))))
            vehicle.position.time_boot_ms = index * 50
            vehicle.mode = state.get("mode", "OFFBOARD")
            vehicle.armed = state.get("armed", index > 0)
            vehicle.landed = state.get("landed", index == 0)
            vehicle.received = dict.fromkeys(
                ("HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE", "EXTENDED_SYS_STATE"),
                now - receive_age_s)
            if "stale" in state:
                vehicle.received[state["stale"]] = now - 4
            return True

        def sleep(_):
            nonlocal index
            index += 1

        def event(subsystem, name, value):
            if (subsystem, name) == ("controller", "phase"):
                evidence.phase_changes.append((index, value))

        def add_lock_delay():
            nonlocal delayed_s
            if index == len(rows) - 1:
                delayed_s += lock_delay

        def transmit(_stamp, _system, _component, _frame, mask, *fields):
            command = call(position=tuple(fields[:3])) if mask == POSITION_MASK else call(
                velocity=tuple(fields[3:6]))
            commands.append((index, command))

        def observe(_observer, image, _attitude):
            if entry_frame_check:
                self.assertEqual(index, 14)
                self.assertEqual(image[0].captured_ns, 750_000_000)
                raise GuidanceStarted
            return None, 0.0

        clock.sleep.side_effect = sleep
        gazebo.snapshot.side_effect = snapshot
        vehicle.poll = poll
        vehicle.send_lock = MagicMock()
        vehicle.send_lock.__enter__.side_effect = add_lock_delay
        vehicle.link.mav.set_position_target_local_ned_send.side_effect = transmit
        evidence.event.side_effect = event
        expected_error = self.assertRaisesRegex(stop, fault) if fault else self.assertRaises(stop)

        with (
            load_mission() as mission,
            patch.object(mission, "time", clock),
            patch.object(mission, "raw_observation", side_effect=observe),
            patch.dict(vehicle_type.setpoint.__globals__, time=clock, MAV=MAVLINK),
            expected_error,
        ):
            mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 10, 0, None, **options)
        return evidence, vehicle, commands

    def assert_no_commands(self, vehicle):
        vehicle.arm.assert_not_called()
        vehicle.offboard.assert_not_called()
        vehicle.land.assert_not_called()
