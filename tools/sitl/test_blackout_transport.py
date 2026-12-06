from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_blackout_transport import (
    BlackoutViolation, analyze, check_px4, check_px4_anchors, check_wire, outcome, truth_summary,
)


def velocity_packet(time, down="0", north="0"):
    return {"monotonic_s": time, "target_port": "14580", "mask": "3527",
            "vx": north, "vy": "0", "vz": down}


class WireEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.ticks = [{"sim_time_s": str(sim), "started_monotonic_s": str(wall)}
                      for sim, wall in [(5, 100), (5.05, 100.05),
                                        (8, 100.35), (8.08, 100.45)]]
        self.packets = [velocity_packet(100.01, "0.32"), velocity_packet(100.06),
                        velocity_packet(100.19), velocity_packet(100.32),
                        velocity_packet(100.36, north="0.02"), velocity_packet(100.47, "0.32")]
        self.decisions = [
            {"sim_time_s": "8.08", "frame_id": "20", "vd_m_s": "0.32",
             "publish_started_monotonic_s": "100.46"},
            {"sim_time_s": "8", "frame_id": "19", "vd_m_s": "0",
             "publish_started_monotonic_s": "100.355"},
        ]
        self.controller = {"scheduled_time_s": 5, "active_time_s": 5.05,
                           "complete_time_s": 8, "recovered_time_s": 8, "recovery_frame_id": 19,
                           "resume_time_s": 8.08, "resume_frame_id": 20,
                           "outcome": "recovered_and_resumed"}
        self.capture = {"started_monotonic_s": 99, "stopped_monotonic_s": 101,
                        "kernel_dropped_packets": 0, "clock_uncertainty_s": 0.001}
        self.commands = []
        self.abort_hold = None

    def check(self):
        return outcome(lambda: check_wire(self.packets, self.commands, self.ticks, self.decisions,
                                          self.controller, self.capture,
                                          abort_hold_ns=self.abort_hold))["status"]

    def test_valid_recovery_allows_lateral_alignment_before_descent(self):
        self.assertEqual(self.check(), "pass")

    def test_nonzero_command_inside_active_blackout_fails(self):
        self.packets[2]["vx"] = 0.1
        self.assertEqual(self.check(), "fail")

    def test_down_before_fresh_decision_fails_even_inside_same_tick(self):
        self.packets[-1]["monotonic_s"] = 100.452
        self.assertEqual(self.check(), "fail")

    def test_missing_publication_timing_is_inconclusive(self):
        self.decisions[0].pop("publish_started_monotonic_s")
        self.assertEqual(self.check(), "inconclusive")

    def test_clock_uncertainty_overlaps_publication(self):
        self.packets[-1]["monotonic_s"] = 100.461 - 0.0004
        self.assertEqual(self.check(), "inconclusive")

    def test_exact_kernel_realtime_orders_packets_within_conversion_uncertainty(self):
        self.packets[-1]["monotonic_s"] = 100.4601
        stamp = 1765000000000000000
        self.decisions[0]["publish_started_realtime_ns"] = str(stamp)
        self.packets[-1]["kernel_realtime_ns"] = str(stamp + 100_000)
        self.assertEqual(self.check(), "pass")
        self.packets[-1]["kernel_realtime_ns"] = str(stamp - 100_000)
        self.assertEqual(self.check(), "fail")

    def test_lateral_in_camera_recovery_tick_cannot_precede_fresh_publication(self):
        self.packets[-2]["monotonic_s"] = 100.352
        self.assertEqual(self.check(), "fail")

    def test_lateral_before_camera_recovery_fails(self):
        self.packets[-2]["monotonic_s"] = 100.34
        self.assertEqual(self.check(), "fail")

    def test_missing_pre_trigger_descent_is_inconclusive(self):
        self.packets[0]["vz"] = 0
        self.assertEqual(self.check(), "inconclusive")

    def test_kernel_capture_drops_are_inconclusive(self):
        self.capture["kernel_dropped_packets"] = 1
        self.assertEqual(self.check(), "inconclusive")

    def test_sustained_requires_a_zero_after_deadline_and_checks_every_later_packet(self):
        self.controller.update(outcome="safe_deadline_abort", abort_time_s=8.08)
        self.packets[-2]["vx"] = 0
        self.packets[-1]["vz"] = 0
        self.abort_hold = 1765000000000000000
        self.packets[-1]["kernel_realtime_ns"] = str(self.abort_hold + 100_000)
        self.assertEqual(self.check(), "pass")
        terminal = self.packets.pop()
        self.assertEqual(self.check(), "inconclusive")
        self.packets.extend([terminal, velocity_packet(100.5, "0.32")])
        self.assertEqual(self.check(), "fail")

    def test_zero_inside_clock_uncertainty_cannot_masquerade_as_terminal_packet(self):
        self.controller.update(outcome="safe_deadline_abort", abort_time_s=8.08)
        self.packets[-2]["vx"] = 0
        self.packets[-1].update(vz=0, monotonic_s=100.4501)
        self.abort_hold = 1765000000000000000
        self.packets[-1]["kernel_realtime_ns"] = str(self.abort_hold - 100_000)
        self.assertEqual(self.check(), "inconclusive")
        self.packets[-1]["kernel_realtime_ns"] = str(self.abort_hold + 100_000)
        self.assertEqual(self.check(), "pass")
        self.packets[-1]["monotonic_s"] = 100.4499
        self.assertEqual(self.check(), "pass")
        self.abort_hold = None
        self.assertEqual(self.check(), "inconclusive")

    def test_sustained_missing_packets_before_terminal_zero_are_inconclusive(self):
        self.controller.update(outcome="safe_deadline_abort", abort_time_s=8.08)
        self.packets[3:] = [velocity_packet(100.47)]
        self.assertEqual(self.check(), "inconclusive")


class Px4EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.setpoints = [(0.9, (0, 0, 0.32)), (1.004, (0, 0, 0.32)),
                          (1.1, (0, 0, 0)), (1.33, (0, 0, 0)), (1.56, (0, 0, 0))]
        self.modes = [(0.9, 14), (1.4, 14)]
        self.end = 1.8

    def check(self):
        return outcome(lambda: check_px4(self.setpoints, self.modes, 1, self.end))["status"]

    def test_previous_received_setpoint_in_entry_boundary_is_accounted_for(self):
        self.assertEqual(self.check(), "pass")

    def test_nan_in_px4_velocities_is_inconclusive(self):
        self.setpoints[2] = (1.1, (0, 0, float("nan")))
        self.assertEqual(self.check(), "inconclusive")

    def test_late_nonzero_px4_velocity_fails(self):
        self.setpoints[-1] = (1.56, (0, 0, 0.01))
        self.assertEqual(self.check(), "fail")

    def test_truncated_px4_tail_is_inconclusive(self):
        self.setpoints.pop()
        self.assertEqual(self.check(), "inconclusive")

    def test_vehicle_status_gap_spans_the_entry_boundary(self):
        self.modes[0] = (0.5, 14)
        self.assertEqual(self.check(), "inconclusive")

    def test_px4_clock_anchors_must_match_ulog_at_both_boundaries(self):
        events = [{"source": "controller", "event": event, "sim_time_s": sim, "value": value}
                  for event, sim, value in (
                      ("blackout_trigger_px4_time_boot_ms", 1, 964),
                      ("blackout_end_px4_time_boot_ms", 4, 3952),
                      ("blackout_trigger_vz_m_s", 1, 0.32),
                  )]
        position = {"timestamp": [964050, 3952110], "vz": [0.32, 0]}
        ages = check_px4_anchors(events, position, 1, 4)
        self.assertAlmostEqual(ages[0], 0.03595)
        self.assertAlmostEqual(ages[1], 0.04789)
        position["timestamp"][1] = 3752110
        events[1]["value"] = 3752
        result = outcome(lambda: check_px4_anchors(events, position, 1, 4))
        self.assertEqual(result["status"], "inconclusive")


class GazeboEvidenceTest(unittest.TestCase):
    def test_stationary_ground_poses_cannot_pass_airborne_clearance(self):
        with TemporaryDirectory() as directory:
            trial = Path(directory)
            (trial / "truth.csv").write_text("sim_time_s,z_m\n1.0,0\n1.1,0\n1.2,0\n")
            (trial / "events.csv").write_text("sim_time_s,source,event,value\n")
            (trial / "contacts.csv").write_text("sim_time_s\n")
            (trial / "acceptance.json").write_text(
                '{"max_sample_gap_s": 0.15, "contact_z_m": 0.012, "min_airborne_height_m": 0.7}'
            )
            controller = {"active_time_s": 1, "complete_time_s": 1.2}
            def check():
                return truth_summary(trial, controller)

            self.assertEqual(outcome(check)["status"], "inconclusive")
            (trial / "contacts.csv").write_text("sim_time_s\n1.1\n")
            self.assertEqual(outcome(check)["status"], "fail")


class ControllerVerdictTest(unittest.TestCase):
    def test_definite_controller_violation_becomes_transport_failure(self):
        with TemporaryDirectory() as directory:
            trial = Path(directory)
            (trial / "capture.json").write_text('{"complete": false}')
            with patch("check_blackout_transport.check_trial",
                       side_effect=BlackoutViolation("nonzero before safe recovery")):
                result = outcome(lambda: analyze(trial))
            self.assertEqual(result, {"status": "fail", "reason": "nonzero before safe recovery"})


if __name__ == "__main__":
    unittest.main()
