from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
from subprocess import Popen as subprocess_popen
import sys
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from check_blackout import BlackoutEvidenceError, BlackoutViolation, check, main
from evidence_writer import ControlTiming
from watchdog import (
    DecisionBridge, VelocityWatchdog, drain_after_shutdown, frame_rejection, guidance_fault,
    is_current_frame,
)


class DecisionBridgeTest(unittest.TestCase):
    def decide(self, child):
        bridge = DecisionBridge(sys.executable, timeout=0.15)
        with patch("watchdog.subprocess.Popen", side_effect=lambda args, **kwargs:
                   subprocess_popen([args[0], "-c", child], **kwargs)):
            with bridge:
                return bridge.decide(1, 0, 0.0)

    def test_child_exit_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "bridge"):
            self.decide("pass")

    def test_partial_response_has_deadline(self):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.decide("import time; print('Descend ', end='', flush=True); time.sleep(2)")

    def test_response(self):
        self.assertEqual(self.decide("input(); print('Hold 0 expired', flush=True)"),
                         ["Hold", "0", "expired"])


class VelocityWatchdogTest(unittest.TestCase):
    @staticmethod
    def record_velocity(commands):
        def send(*, velocity, send_guard=None):
            with send_guard() if send_guard else nullcontext(True) as current:
                transmitted = velocity if current else (0, 0, 0)
                commands.append(transmitted)
                return transmitted

        return send

    def test_observation_expires_before_execution_lease_but_fresh_intent_recovers(self):
        held = Event()
        commands = []
        record = self.record_velocity(commands)

        def send(**kwargs):
            transmitted = record(**kwargs)
            if transmitted == (0, 0, 0):
                held.set()
            return transmitted

        with VelocityWatchdog(send, lease_s=5.0) as watchdog:
            watchdog.publish((0, 0, 0.32), observation_deadline_s=time.monotonic() + 0.01)
            self.assertTrue(held.wait(0.5))
            self.assertEqual(watchdog.expirations.get(timeout=0.5).cause, "observation_lease")
            self.assertFalse(watchdog.expired)
            watchdog.publish((0, 0, 0.16), observation_deadline_s=time.monotonic() + 0.5)
            self.assertEqual(commands, [(0, 0, 0.32), (0, 0, 0), (0, 0, 0.16)])

    def test_absolute_observation_deadline_is_not_renewed_on_publish(self):
        commands = []
        watchdog = VelocityWatchdog(self.record_velocity(commands))
        with patch("watchdog.time.monotonic", return_value=10.2):
            self.assertEqual(watchdog.publish((0, 0, 0.32), observation_deadline_s=10.2),
                             (0, 0, 0))
        self.assertEqual(commands, [(0, 0, 0)])

    def test_clock_update_neutralizes_held_intent_before_wall_deadline(self):
        commands = []
        current = True
        with VelocityWatchdog(self.record_velocity(commands), lease_s=5.0) as watchdog:
            watchdog.publish((0, 0, 0.32), observation_deadline_s=time.monotonic() + 5,
                             observation_current=lambda: nullcontext(current))
            current = False
            watchdog.clock_updated()
            expiry = watchdog.expirations.get(timeout=1.0)
            self.assertFalse(watchdog.expired)
        self.assertEqual(commands, [(0, 0, 0.32), (0, 0, 0)])
        self.assertEqual(expiry.cause, "observation_sim_invalid")
        self.assertIsNone(expiry.deadline_s)
        self.assertEqual(expiry.checked_by, "watchdog")

    def test_stalled_producer_expires_downward_setpoint(self):
        commands = []
        held = Event()
        timing = ControlTiming(SimpleNamespace(writerow=lambda row: None))
        tick = time.monotonic()
        timing.begin(tick, 0, "guidance")

        def send(*, velocity):
            commands.append(velocity)
            if velocity == (0, 0, 0):
                held.set()

        with VelocityWatchdog(send, lease_s=0.05,
                              control_timing=timing) as watchdog:
            with watchdog.condition:
                watchdog.publish((0, 0, 0.32))
                timing.start("injected_stall", time.monotonic())
            expiry = watchdog.expirations.get(timeout=1.0)
            self.assertTrue(held.is_set())
            with self.assertRaisesRegex(RuntimeError, "expired"):
                watchdog.publish((0, 0, 0.32))
        self.assertEqual(commands, [(0, 0, 0.32), (0, 0, 0)])
        self.assertEqual(expiry.cause, "execution_lease")
        self.assertEqual(expiry.checked_by, "watchdog")
        self.assertEqual(expiry.control_stage, "injected_stall")
        self.assertEqual(expiry.control_tick_s, tick)
        self.assertAlmostEqual(expiry.deadline_s - expiry.publish_started_s, 0.05)
        self.assertLessEqual(expiry.publish_started_s, expiry.publish_returned_s)
        self.assertLessEqual(expiry.publish_returned_s, expiry.stage_started_s)
        self.assertLessEqual(expiry.stage_started_s, expiry.decision_s)
        self.assertLessEqual(expiry.deadline_s, expiry.decision_s)
        self.assertLessEqual(expiry.decision_s, expiry.zero_send_started_s)
        self.assertLessEqual(expiry.zero_send_started_s, expiry.zero_send_returned_s)

    def test_refresh_and_disarm_do_not_record_expirations(self):
        commands = []
        with VelocityWatchdog(lambda **command: commands.append(command["velocity"]),
                              lease_s=2.0) as watchdog:
            watchdog.publish((0, 0, 0.32))
            watchdog.publish((0, 0, 0.16))
            watchdog.disarm()
        self.assertEqual(commands, [(0, 0, 0.32), (0, 0, 0.16)])
        self.assertTrue(watchdog.expirations.empty())

    def test_abort_can_drain_expiry_that_finishes_during_watchdog_shutdown(self):
        sending_zero = Event()
        release_zero = Event()
        expirations = []

        def send(*, velocity):
            if velocity == (0, 0, 0):
                sending_zero.set()
                release_zero.wait(2.0)

        class WatchdogWithPendingSend(VelocityWatchdog):
            def __exit__(self, *args):
                release_zero.set()
                return super().__exit__(*args)

        watchdog = WatchdogWithPendingSend(send, lease_s=0.01)

        def drain():
            self.assertFalse(watchdog.thread.is_alive())
            expirations.append(watchdog.expirations.get_nowait())

        with self.assertRaisesRegex(RuntimeError, "PX4 left Offboard"):
            with drain_after_shutdown(watchdog, drain):
                watchdog.publish((0, 0, 0.32))
                self.assertTrue(sending_zero.wait(1.0))
                raise RuntimeError("PX4 left Offboard")
        self.assertEqual(expirations[0].cause, "execution_lease")

    def test_expiry_ignores_stage_that_started_during_zero_send(self):
        timing = ControlTiming(SimpleNamespace(writerow=lambda row: None))

        def send(*, velocity):
            if velocity == (0, 0, 0):
                timing.start("later_stage", time.monotonic())

        with VelocityWatchdog(send, lease_s=0.01, control_timing=timing) as watchdog:
            watchdog.publish((0, 0, 0.32))
            expiry = watchdog.expirations.get(timeout=1.0)
        self.assertIsNone(expiry.control_stage)
        self.assertIsNotNone(expiry.zero_send_returned_s)

    def test_px4_loss(self):
        vehicle = SimpleNamespace(armed=True, mode="OFFBOARD",
                                  received={"HEARTBEAT": 1.0, "LOCAL_POSITION_NED": 1.3})
        self.assertIsNone(guidance_fault(vehicle, 1.4))
        self.assertEqual(guidance_fault(vehicle, 1.9), "stale_px4_local_position")
        self.assertEqual(guidance_fault(vehicle, 4.0), "stale_px4_heartbeat")
        vehicle.mode = "LAND"
        self.assertEqual(guidance_fault(vehicle, 1.4), "px4_left_offboard")

    def test_previous_image_epoch_is_rejected(self):
        image = SimpleNamespace(run_id=1, epoch=2, frame_id=11, captured_ns=90)
        self.assertFalse(is_current_frame(image, 100, 10, run_id=1, epoch=3))
        self.assertFalse(is_current_frame(image, 100, 11, run_id=1, epoch=2))
        self.assertTrue(is_current_frame(image, 100, 10, run_id=1, epoch=2))

    def test_old_image_rejected_and_fresh_image_recovers(self):
        old = SimpleNamespace(run_id=1, epoch=2, frame_id=11, captured_ns=1)
        fresh = SimpleNamespace(run_id=1, epoch=2, frame_id=12, captured_ns=200_000_001)
        self.assertEqual(frame_rejection(old, 200_000_002, 10, run_id=1, epoch=2),
                         "expired_image")
        self.assertIsNone(frame_rejection(fresh, 200_000_002, 10, run_id=1, epoch=2))


class SerializedTransportTest(unittest.TestCase):
    def setUp(self):
        names = ("AX", "AY", "AZ", "YAW", "YAW_RATE", "X", "Y", "Z", "VX", "VY", "VZ")
        mav = SimpleNamespace(**{f"POSITION_TARGET_TYPEMASK_{name}_IGNORE": 1 << index
                                 for index, name in enumerate(names)},
                              MAV_FRAME_LOCAL_NED=1, MAV_CMD_NAV_LAND=21)
        pymavlink = SimpleNamespace(mavutil=SimpleNamespace(mavlink=mav))
        spec = spec_from_file_location("vehicle", Path(__file__).with_name("vehicle.py"))
        module = module_from_spec(spec)
        with patch.dict(sys.modules, {"pymavlink": pymavlink}):
            spec.loader.exec_module(module)
        self.clock = SimpleNamespace(now=10.0)
        self.clock.monotonic = lambda: self.clock.now
        self.addCleanup(patch.stopall)
        patch.object(module, "time", self.clock).start()
        patch("watchdog.time", self.clock).start()
        self.velocity_packets = []
        self.commands = []
        self.vehicle = module.Vehicle.__new__(module.Vehicle)
        self.vehicle.started = 10.0
        self.vehicle.link = SimpleNamespace(mav=SimpleNamespace(
            set_position_target_local_ned_send=lambda *fields: self.velocity_packets.append(fields),
            command_long_send=lambda *fields: self.commands.append(fields),
        ))

    def advance_clock_under_send_lock(self, now):
        clock = self.clock

        class SendLock:
            def __enter__(self):
                clock.now = now

            def __exit__(self, *_):
                pass

        self.vehicle.send_lock = SendLock()

    def test_absolute_lease_expires_while_waiting_for_transport(self):
        self.advance_clock_under_send_lock(10.2)
        watchdog = VelocityWatchdog(self.vehicle.setpoint)
        self.assertEqual(watchdog.publish((0, 0, 0.32), observation_deadline_s=10.2),
                         (0, 0, 0))
        self.assertEqual([packet[8:11] for packet in self.velocity_packets], [(0, 0, 0)])

    def test_gazebo_freshness_is_checked_after_transport_lock(self):
        self.advance_clock_under_send_lock(10.05)
        watchdog = VelocityWatchdog(self.vehicle.setpoint)
        self.assertEqual(watchdog.publish(
            (0, 0, 0.32), observation_deadline_s=10.2,
            observation_current=lambda: nullcontext(self.clock.now < 10.05),
        ), (0, 0, 0))
        self.assertEqual([packet[8:11] for packet in self.velocity_packets], [(0, 0, 0)])

    def test_land_command_rechecks_freshness_after_transport_lock(self):
        send_guard = lambda: nullcontext(self.clock.now < 10.2)
        self.advance_clock_under_send_lock(10.2)
        self.assertFalse(self.vehicle.land(send_guard=send_guard))
        self.assertEqual(self.commands, [])
        self.advance_clock_under_send_lock(10.1)
        self.assertTrue(self.vehicle.land(send_guard=send_guard))
        self.assertEqual([command[2] for command in self.commands], [21])


class BlackoutProofTest(unittest.TestCase):
    @staticmethod
    def evidence():
        events = [
            dict(sim_time_s=time_s, source="controller", event="image_blackout", value=phase)
            for time_s, phase in [(1, "scheduled"), (1.05, "active"),
                                  (1.25, "complete"), (1.3, "recovered")]
        ]
        events.append(dict(sim_time_s=1, source="controller", event="blackout_duration_s",
                           value=0.25))
        decisions = [
            dict(sim_time_s=time_s, frame_id=frame, frame_age_ms=age, state=state,
                 observation_reason=reason, vn_m_s=0, ve_m_s=0, vd_m_s=down)
            for time_s, frame, age, state, reason, down in [
                (1, 4, 3, "Descend", "detected", 0.32),
                (1.05, 4, "", "Hold", "injected_image_blackout", 0),
                (1.15, 4, "", "Hold", "injected_image_blackout", 0),
                (1.3, 10, 15, "Align", "detected", 0),
                (1.4, 10, 115, "Align", "detected", 0),
                (1.5, 11, 15, "Descend", "detected", 0.32),
            ]
        ]
        return events, decisions

    def test_hold_and_reacquisition(self):
        self.assertEqual(check(*self.evidence())["hold_commands"], 2)

    def test_commanded_descent_during_blackout_fails(self):
        events, decisions = self.evidence()
        decisions[1]["vd_m_s"] = 0.1
        with self.assertRaisesRegex(BlackoutViolation, "non-hold"):
            check(events, decisions)

    def test_preblackout_frame_recovery_fails(self):
        events, decisions = self.evidence()
        decisions[-3]["frame_age_ms"] = 80
        with self.assertRaisesRegex(ValueError, "fresh post-blackout"):
            check(events, decisions)


    def test_motion_between_complete_and_recovered_fails(self):
        events, decisions = self.evidence()
        decisions.insert(3, dict(decisions[-1], sim_time_s=1.25))
        with self.assertRaisesRegex(BlackoutViolation, "before recovery"):
            check(events, decisions)

    def test_descent_on_recovery_frame_fails(self):
        events, decisions = self.evidence()
        decisions[3].update(state="Descend", vd_m_s=0.32)
        with self.assertRaisesRegex(BlackoutViolation, "Align"):
            check(events, decisions)

    def test_stale_age_at_exact_expiry_fails(self):
        events, decisions = self.evidence()
        decisions[3].update(frame_captured_sim_ns=1_285_000_000)
        decisions[-1].update(frame_age_ms=200, frame_captured_sim_ns=1_300_000_000)
        with self.assertRaisesRegex(BlackoutViolation, "fresh post-blackout"):
            check(events, decisions)

    def test_exact_capture_resolves_rounded_age_at_expiry(self):
        events, decisions = self.evidence()
        decisions[3].update(frame_captured_sim_ns=1_285_000_000)
        decisions[-1].update(frame_age_ms=200, frame_captured_sim_ns=1_300_001_000)
        self.assertAlmostEqual(check(events, decisions)["resume_frame_age_ms"], 199.999)

    def test_legacy_capture_bucket_overlapping_boundary_is_insufficient(self):
        events, decisions = self.evidence()
        events[4]["value"] = 0.2495
        decisions[3]["frame_age_ms"] = 51
        with self.assertRaisesRegex(BlackoutEvidenceError, "rounded evidence cannot establish"):
            check(events, decisions)

    def test_exact_capture_resolves_rounded_blackout_end(self):
        events, decisions = self.evidence()
        events[4]["value"] = 0.2495
        decisions[3].update(frame_age_ms=51, frame_captured_sim_ns=1_249_600_000)
        decisions[-1].update(frame_captured_sim_ns=1_485_000_000)
        self.assertAlmostEqual(check(events, decisions)["recovery_frame_age_ms"], 50.4)
        decisions[3]["frame_captured_sim_ns"] = 1_249_400_000
        with self.assertRaisesRegex(ValueError, "fresh post-blackout"):
            check(events, decisions)

    def test_reused_frame_on_first_descent_fails(self):
        events, decisions = self.evidence()
        decisions[-1].update(frame_id=10, frame_age_ms=15)
        with self.assertRaisesRegex(BlackoutViolation, "distinct"):
            check(events, decisions)

    def test_missing_descent_fails(self):
        events, decisions = self.evidence()
        with self.assertRaisesRegex(BlackoutEvidenceError, "no evidence of resumed descent"):
            check(events, decisions[:-1])

    def test_later_confirmation_after_neutral_hold(self):
        events, decisions = self.evidence()
        decisions[4].update(state="Hold", frame_age_ms="", observation_reason="no_marker")
        self.assertEqual(check(events, decisions)["resume_frame_id"], 11)

    def test_gap_before_resumed_descent_fails(self):
        events, decisions = self.evidence()
        with self.assertRaisesRegex(ValueError, "evidence has a gap"):
            check(events, decisions[:4] + decisions[5:])

    def test_new_frame_identifier_with_same_capture_fails(self):
        events, decisions = self.evidence()
        decisions[4]["frame_age_ms"] = 115
        decisions.pop()
        decisions[4].update(state="Descend", frame_id=11, vd_m_s=0.32)
        with self.assertRaisesRegex(BlackoutEvidenceError, "distinct newer capture"):
            check(events, decisions)

    def test_invalid_recovery_observation_fails(self):
        events, decisions = self.evidence()
        decisions[3]["observation_reason"] = "no_marker"
        with self.assertRaisesRegex(ValueError, "fresh post-blackout"):
            check(events, decisions)

    def test_nonfinite_evidence_fails(self):
        events, decisions = self.evidence()
        decisions[-1]["sim_time_s"] = "nan"
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            check(events, decisions)

    @staticmethod
    def sustained_evidence():
        events, decisions = BlackoutProofTest.evidence()
        events = events[:2] + events[4:]
        events[-1]["value"] = 10
        events.append(dict(sim_time_s=2.03, source="watchdog", event="zero_velocity_on_abort",
                           value="true"))
        decisions = decisions[:3]
        decisions.extend(dict(decisions[-1], sim_time_s=1.15 + step / 10)
                         for step in range(1, 9))
        timeout = ("RuntimeError: simulation deadline in guidance", 0.1, 0.9)
        return events, decisions, timeout

    def test_sustained_suppression_through_deadline_aborts(self):
        events, decisions, timeout = self.sustained_evidence()
        result = check(events, decisions, timeout=timeout)
        self.assertEqual(result["outcome"], "safe_deadline_abort")
        self.assertEqual(result["abort_time_s"], 2.03)

    def test_sustained_blackout_with_missing_last_decision_fails(self):
        events, decisions, timeout = self.sustained_evidence()
        with self.assertRaisesRegex(ValueError, "evidence has a gap"):
            check(events, decisions[:-1], timeout=timeout)

    def test_sustained_blackout_requires_terminal_zero_event(self):
        events, decisions, timeout = self.sustained_evidence()
        with self.assertRaisesRegex(ValueError, "zero_velocity_on_abort"):
            check(events[:-1], decisions, timeout=timeout)

    def test_sustained_blackout_rejects_non_deadline_abort(self):
        events, decisions, timeout = self.sustained_evidence()
        with self.assertRaisesRegex(ValueError, "unexpected terminal failure"):
            check(events, decisions, timeout=("RuntimeError: lease expired", *timeout[1:]))

    def test_sustained_blackout_rejects_touchdown_evidence(self):
        events, decisions, timeout = self.sustained_evidence()
        events.append(dict(sim_time_s=1.9, source="px4", event="landed", value="true"))
        with self.assertRaisesRegex(ValueError, "landing evidence"):
            check(events, decisions, timeout=timeout)

    def test_cli_distinguishes_violations_from_insufficient_evidence(self):
        events, decisions = self.evidence()
        violating = [dict(row) for row in decisions]
        violating[1]["vd_m_s"] = 0.1
        for rows, code, status in (
                (decisions, 0, "pass"),
                (violating, 1, "fail"),
                (decisions[:-1], 2, "inconclusive")):
            with self.subTest(status=status):
                def run_check(_trial, *, expect_timeout=False):
                    return check(events, rows)

                with (patch("sys.argv", ["check_blackout.py", "trial"]),
                      patch("sys.stdout", new_callable=StringIO) as output,
                      patch("check_blackout.check_trial", run_check)):
                    self.assertEqual(main(), code)
                self.assertEqual(json.loads(output.getvalue())["status"], status)
