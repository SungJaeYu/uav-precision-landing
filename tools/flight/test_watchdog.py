from subprocess import Popen as subprocess_popen
import sys
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from check_blackout import check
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
    def test_observation_expires_before_execution_lease_but_fresh_intent_recovers(self):
        held = Event()
        commands = []

        def send(*, velocity):
            commands.append(velocity)
            if velocity == (0, 0, 0):
                held.set()

        with VelocityWatchdog(send, lease_s=2.0) as watchdog:
            watchdog.publish((0, 0, 0.32), observation_remaining_s=0.01)
            self.assertTrue(held.wait(0.5))
            self.assertFalse(watchdog.expired)
            watchdog.publish((0, 0, 0.16), observation_remaining_s=0.5)
            self.assertEqual(commands, [(0, 0, 0.32), (0, 0, 0), (0, 0, 0.16)])

    def test_nonpositive_observation_lease_suppresses_movement_immediately(self):
        commands = []
        with VelocityWatchdog(lambda **command: commands.append(command["velocity"])) as watchdog:
            watchdog.publish((0, 0, 0.32), observation_remaining_s=0)
        self.assertEqual(commands, [(0, 0, 0)])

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
                (1, 4, 3, "Descend", "valid", 0.32),
                (1.05, 4, "", "Hold", "injected_image_blackout", 0),
                (1.15, 4, "", "Hold", "injected_image_blackout", 0),
                (1.3, 10, 15, "Align", "valid", 0),
            ]
        ]
        return events, decisions

    def test_hold_and_reacquisition(self):
        self.assertEqual(check(*self.evidence())["hold_commands"], 2)

    def test_commanded_descent_during_blackout_fails(self):
        events, decisions = self.evidence()
        decisions[1]["vd_m_s"] = 0.1
        with self.assertRaisesRegex(ValueError, "non-hold"):
            check(events, decisions)

    def test_preblackout_frame_recovery_fails(self):
        events, decisions = self.evidence()
        decisions[-1]["frame_age_ms"] = 80
        with self.assertRaisesRegex(ValueError, "fresh post-blackout"):
            check(events, decisions)
