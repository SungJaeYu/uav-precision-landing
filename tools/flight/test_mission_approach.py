"""Verify the fixed approach phase through the SITL mission loop."""

from collections import deque
from contextlib import nullcontext
from queue import Queue
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from test_lockstep import MAVLINK, POSITION_MASK, VELOCITY_MASK
from test_mission_perception import load_mission
from test_vehicle_telemetry import load_vehicle


def px4_message(kind, **fields):
    return SimpleNamespace(get_type=lambda: kind, get_srcSystem=lambda: 1,
                           get_srcComponent=lambda: 1, **fields)


def approach_telemetry(tick, xyz):
    return {
        "position": px4_message("LOCAL_POSITION_NED", x=xyz[0], y=xyz[1], z=xyz[2],
                                vx=0, vy=0, vz=0, time_boot_ms=tick * 50),
        "attitude": px4_message("ATTITUDE", roll=0, pitch=0, yaw=0),
        "heartbeat": px4_message("HEARTBEAT", custom_mode=6 << 16,
                                 base_mode=MAVLINK.MAV_MODE_FLAG_SAFETY_ARMED if tick else 0),
        "airborne": px4_message("EXTENDED_SYS_STATE", landed_state=(
            MAVLINK.MAV_LANDED_STATE_IN_AIR if tick else MAVLINK.MAV_LANDED_STATE_ON_GROUND)),
    }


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

    def test_receive_batch_resync_gates_approach_packets_and_guidance(self):
        target = (4, 0, -2.8)
        in_transit = (1, 0, -2.8)
        rows = [(0, 0, 0)] + [(0, 0, -2.8)] * 11 + [in_transit] * 11 + [target]
        cases = (
            ("control", None, range(12, 23), range(0)),
            ("cpu_budget_empty", None, range(12, 23), range(0)),
            ("heartbeat_last", None, (12, 21, 22), range(13, 21)),
            ("attitude_last", None, (12, 21, 22), range(13, 21)),
            ("missing_airborne", "px4_airborne_state_lost", (12,), range(13, 22)),
            ("on_ground", "px4_airborne_state_lost", (12,), range(13, 22)),
            ("revoked", "px4_left_offboard", (12,), range(13, 16)),
            ("stale_position", "stale_px4_local_position", (12,), range(13, 22)),
        )
        for case, fault, position_ticks, hold_ticks in cases:
            with self.subTest(case=case):
                def batch(tick, messages):
                    revoked = px4_message("HEARTBEAT", custom_mode=(6 << 24) | (4 << 16),
                                          base_mode=MAVLINK.MAV_MODE_FLAG_SAFETY_ARMED)
                    if case == "cpu_budget_empty" and tick == 13:
                        return [messages["position"]]
                    if case in ("control", "cpu_budget_empty") or tick < 13 or tick >= 22:
                        return messages.values()
                    if tick == 13:
                        # Leave one packet queued behind the real receive budget.
                        return [messages["attitude"]] * 64 + [revoked]
                    if tick == 14:
                        # Script the queued revocation and a plausible airborne
                        # report into the drain that must be discarded.
                        return [messages[kind] for kind in ("position", "attitude", "airborne")]
                    if case == "stale_position":
                        return [messages["attitude"]]
                    if case == "revoked" and tick == 16:
                        return [revoked]
                    if tick < 21:
                        if tick == 20:
                            # Apparent arrival while one required kind is still missing.
                            messages["position"].x = target[0]
                        first = "heartbeat" if case == "attitude_last" else "attitude"
                        kinds = ("position",) if tick == 15 else ("position", first)
                        return [messages[kind] for kind in kinds]
                    if case == "on_ground":
                        messages["airborne"].landed_state = MAVLINK.MAV_LANDED_STATE_ON_GROUND
                    missing = "attitude" if case == "attitude_last" else "heartbeat"
                    kinds = ["position", missing]
                    if case != "missing_airborne":
                        kinds.append("airborne")
                    return [messages[kind] for kind in kinds]

                evidence, vehicle, commands = self.run_mission(
                    rows, stop=RuntimeError if fault else GuidanceStarted, fault=fault,
                    approach_offset_ne_m=(4, 0), receive_batch=batch,
                    cpu_overrun_tick=13 if case == "cpu_budget_empty" else None,
                )
                phases = [(0, "takeoff"), (11, "approach")]
                if fault is None:
                    phases.append((23, "guidance"))
                self.assertEqual(evidence.phase_changes, phases)
                self.assertEqual(commands[12:], sorted(
                    [(tick, call(position=target)) for tick in position_ticks]
                    + [(tick, call(velocity=(0, 0, 0))) for tick in hold_ticks]
                ))
                self.assertEqual(
                    [sent.args[2] for sent in vehicle.link.mav.command_long_send.call_args_list],
                    [MAVLINK.MAV_CMD_SET_MESSAGE_INTERVAL] * 3,
                )

    def test_post_drain_heartbeat_request_bounds_the_approach_hold(self):
        target = (4, 0, -2.8)
        rows = [(0, 0, 0)] + [(0, 0, -2.8)] * 11 + [(1, 0, -2.8)] + [target] * 60
        cases = (
            ("early", 15, 16, None),
            ("late", 15, 24, None),
            ("missing", 15, None, "stale_px4_heartbeat"),
            ("accepted_ack_only", 15, None, "stale_px4_heartbeat"),
            ("unsupported_ack_only", 15, None, "stale_px4_heartbeat"),
            ("regular_after_unsupported", 15, 24, None),
            ("revoked", 15, 16, "px4_left_offboard"),
            ("delayed_airborne", 17, 18, None),
            ("undefined_airborne", None, None, "stale_px4_heartbeat"),
            ("regular_heartbeat_first", None, 15, "px4_airborne_state_lost"),
        )
        for case, request_at, reply_at, fault in cases:
            with self.subTest(case=case):
                requests = []

                def command_sent(tick, *packet):
                    if packet[2] == MAVLINK.MAV_CMD_REQUEST_MESSAGE:
                        self.assertEqual(packet, (1, 1, 512, 0, *(0,) * 7))
                        requests.append(tick)

                def batch(tick, messages):
                    if tick < 13:
                        return messages.values()
                    if tick == 13:
                        return [messages["heartbeat"]] * 65
                    packets = [messages[kind] for kind in ("position", "attitude", "airborne")]
                    if (case == "undefined_airborne"
                            or (case in ("delayed_airborne", "regular_heartbeat_first") and tick < 17)):
                        messages["airborne"].landed_state = MAVLINK.MAV_LANDED_STATE_UNDEFINED
                    if tick == 16 and requests and case != "missing":
                        result = 3 if "unsupported" in case else 0
                        packets.append(px4_message("COMMAND_ACK", command=512, result=result))
                    regular_heartbeat = case in ("regular_heartbeat_first", "regular_after_unsupported")
                    if tick == reply_at and (requests or regular_heartbeat):
                        heartbeat = messages["heartbeat"]
                        if case == "revoked":
                            heartbeat.custom_mode = (6 << 24) | (4 << 16)
                        packets.append(heartbeat)
                    return packets

                evidence, vehicle, commands = self.run_mission(
                    rows, stop=RuntimeError if fault else GuidanceStarted, fault=fault,
                    approach_offset_ne_m=(4, 0), receive_batch=batch,
                    on_mavlink_command=command_sent,
                )
                self.assertEqual(requests, [] if request_at is None else [request_at])
                phases = [(0, "takeoff"), (11, "approach")]
                if fault is None:
                    phases.append((reply_at, "guidance"))
                self.assertEqual(evidence.phase_changes, phases)
                self.assertEqual(commands[12], (12, call(position=target)))
                last_hold = (reply_at - 1) if reply_at is not None else 61
                if case == "regular_heartbeat_first":
                    last_hold = reply_at
                self.assertEqual(commands[13:], [(tick, call(velocity=(0, 0, 0)))
                                                 for tick in range(13, last_hold + 1)])
                self.assertEqual(
                    [entry.args[2] for entry in vehicle.link.mav.command_long_send.call_args_list],
                    [MAVLINK.MAV_CMD_SET_MESSAGE_INTERVAL] * 3
                    + [MAVLINK.MAV_CMD_REQUEST_MESSAGE] * len(requests),
                )

    def run_mission(self, rows, *, stop=GuidanceStarted, fault=None, override=None,
                    lock_delay=0, entry_frame_check=False, wall_interval_s=0.05, receive_age_s=0,
                    tick_overrides=None, receive_batch=None, cpu_overrun_tick=None,
                    on_mavlink_command=None, **options):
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
        if on_mavlink_command is not None:
            vehicle.link.mav.command_long_send.side_effect = lambda *args: on_mavlink_command(index, *args)
        incoming = deque()
        if receive_batch is None:
            vehicle.attitude = (0, 0, 0)
            vehicle.arm, vehicle.offboard, vehicle.land, vehicle.request_streams = (Mock() for _ in range(4))
        else:
            vehicle.last_drained = clock.monotonic()
            vehicle.link.recv_match.side_effect = lambda **_: incoming.popleft() if incoming else None
            vehicle.link.select.side_effect = lambda _: bool(incoming)
            vehicle.link.mav.buf_len.return_value = 0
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
            if receive_batch is not None:
                incoming.extend(receive_batch(index, approach_telemetry(index, rows[index])))
            return stamp, (frame, 0, None), [], [], False, False

        def thread_time():
            overrun_s = 0.03 if index == cpu_overrun_tick and not incoming else 0.0
            return index * 0.05 + overrun_s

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

        def transmit(_stamp, system, component, frame, mask, *fields):
            self.assertEqual((system, component, frame), (1, 1, MAVLINK.MAV_FRAME_LOCAL_NED))
            self.assertIn(mask, (POSITION_MASK, VELOCITY_MASK))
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
        if receive_batch is None:
            vehicle.poll = poll
        clock.thread_time.side_effect = thread_time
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
