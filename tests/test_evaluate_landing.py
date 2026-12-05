import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EvaluateLandingTest(unittest.TestCase):
    def run_case(self, *, x_m=0.15, guidance=True, landed=True, airborne=True,
                 reset=False, timeout=5.0, hard_landing=False, gap=False, contact=False,
                 offboard_before_liftoff=False, leave_offboard=False, max_gap=0.9,
                 stamped_contacts=None, hover_at_end=False):
        truth = [
            (0.0, x_m, 0, 0.2),
            (0.8, x_m, 0, 0.8),
            (1.6, x_m, 0, 0.7),
            (2.0, x_m, 0, 0.4 if not hard_landing else 0.7),
            (2.4, x_m, 0, 0.24),
            (2.6, x_m, 0, 0.16),
            (2.8, x_m, 0, 0.2),
        ]
        if not airborne:
            truth = [(time, x, y, 0.2) for time, x, y, _ in truth]
        if hover_at_end:
            truth = [(time, x, y, 0.8 if time >= 0.8 else z) for time, x, y, z in truth]
        if gap:
            truth.pop(4)
        events = [
            (0.0, 'px4', 'landed', 'true'),
            (0.4, 'px4', 'landed', 'false'),
            (0.6, 'px4', 'mode', 'OFFBOARD'),
            (1.0, 'controller', 'vision_guidance', 'true' if guidance else 'false'),
            (1.5, 'px4', 'mode', 'AUTO_LAND'),
        ]
        if offboard_before_liftoff:
            events[2] = (0.3, 'px4', 'mode', 'OFFBOARD')
            events.sort()
        if leave_offboard:
            events.insert(4, (1.25, 'px4', 'mode', 'HOLD'))
        if reset:
            events.append((2.45, 'gazebo', 'reset', 'true'))
        if landed:
            events.append((2.7, 'px4', 'landed', 'true'))
        config = {
            'pad_x_m': 0, 'pad_y_m': 0, 'pad_radius_m': 0.5,
            'vehicle_radius_m': 0.3, 'contact_z_m': 0.2,
            'max_sink_rate_m_s': 0.6, 'timeout_s': timeout,
            'max_sample_gap_s': max_gap, 'max_landed_delay_s': 0.5,
            'min_airborne_height_m': 0.3,
        }
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            truth_path = directory / 'truth.csv'
            with truth_path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                header = ['sim_time_s', 'x_m', 'y_m', 'z_m']
                if contact:
                    header.append('contact')
                    truth = [row + (int(row[0] in (0.0, 2.6, 2.8)),) for row in truth]
                writer.writerow(header)
                writer.writerows(truth)
            events_path = directory / 'events.csv'
            with events_path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sim_time_s', 'source', 'event', 'value'])
                writer.writerows(events)
            config_path = directory / 'acceptance.json'
            config_path.write_text(json.dumps(config))
            script = Path(__file__).resolve().parents[1] / 'tools/evaluate_landing.py'
            contacts_arguments = []
            if stamped_contacts is not None:
                contact_path = directory / "contacts.csv"
                contact_path.write_text(
                    "sim_time_s,collision1_name,collision1_id,collision2_name,collision2_id,identified_by\n"
                    + "".join(
                        f"{stamp},model::collision,31,evaluation_pad::surface,32,collision_name\n"
                        for stamp in stamped_contacts
                    )
                )
                contacts_arguments = ["--contacts", contact_path]
            result = subprocess.run(
                [sys.executable, script, '--truth', truth_path, '--events',
                 events_path, '--config', config_path, *contacts_arguments], capture_output=True, text=True,
            )
        self.assertTrue(result.stdout, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_landing_reports_center_error_footprint_margin_and_sink_rate(self):
        code, report = self.run_case()
        self.assertEqual((0, 'pass'), (code, report['status']))
        metrics = report['metrics']
        self.assertAlmostEqual(2.5, metrics['contact_time_s'])
        self.assertAlmostEqual(0.15, metrics['center_error_m'])
        self.assertAlmostEqual(0.05, metrics['footprint_margin_m'])
        self.assertAlmostEqual(0.4, metrics['sink_rate_m_s'])

    def test_direct_contact_signal_takes_precedence_over_altitude_crossing(self):
        code, report = self.run_case(contact=True)
        self.assertEqual((0, 'pass'), (code, report['status']))
        self.assertAlmostEqual(2.6, report['metrics']['contact_time_s'])

    def test_stamped_contact_interpolates_pose_on_simulation_clock(self):
        code, report = self.run_case(stamped_contacts=[2.54])
        self.assertEqual((0, "pass"), (code, report["status"]))
        self.assertEqual("gazebo_contact", report["metrics"]["contact_method"])
        self.assertAlmostEqual(2.54, report["metrics"]["contact_time_s"])
        self.assertAlmostEqual(0.184, report["metrics"]["contact_z_m"])

    def test_ignores_takeoff_contacts_and_uses_first_return_contact(self):
        takeoff = [0.404 + step / 250 for step in range(48)]
        touchdown = [2.54 + step / 250 for step in range(60)]
        code, report = self.run_case(stamped_contacts=takeoff + touchdown)
        self.assertEqual((0, "pass"), (code, report["status"]))
        self.assertAlmostEqual(2.54, report["metrics"]["contact_time_s"])

    def test_vehicle_center_on_pad_can_still_fail_footprint_margin(self):
        code, report = self.run_case(x_m=0.21)
        self.assertEqual((1, 'fail'), (code, report['status']))
        self.assertLess(report['metrics']['footprint_margin_m'], 0)

    def test_stationary_spawn_cannot_pass(self):
        code, report = self.run_case(airborne=False)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_reset_invalidates_run(self):
        code, report = self.run_case(reset=True)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_vision_only_detection_or_disabled_guidance_cannot_pass(self):
        code, report = self.run_case(guidance=False)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_missing_px4_landed_evidence_is_inconclusive(self):
        code, report = self.run_case(landed=False)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_contact_after_deadline_fails(self):
        code, report = self.run_case(timeout=2.45)
        self.assertEqual((1, 'fail'), (code, report['status']))

    def test_stamped_contact_missing_at_deadline_with_airborne_evidence_fails(self):
        code, report = self.run_case(timeout=2.45, stamped_contacts=[], landed=False,
                                     hover_at_end=True)
        self.assertEqual((1, "fail"), (code, report["status"]))

    def test_stamped_contact_missing_at_deadline_near_surface_is_inconclusive(self):
        code, report = self.run_case(timeout=2.45, stamped_contacts=[], landed=False)
        self.assertEqual((2, "inconclusive"), (code, report["status"]))

    def test_airborne_capture_ending_before_deadline_is_inconclusive(self):
        code, report = self.run_case(stamped_contacts=[], landed=False, hover_at_end=True)
        self.assertEqual((2, "inconclusive"), (code, report["status"]))

    def test_offboard_may_begin_before_liftoff(self):
        code, report = self.run_case(offboard_before_liftoff=True)
        self.assertEqual((0, 'pass'), (code, report['status']))

    def test_interrupted_mode_sequence_cannot_pass(self):
        code, report = self.run_case(leave_offboard=True)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_sparse_truth_near_contact_is_inconclusive(self):
        code, report = self.run_case(gap=True, max_gap=0.5)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))

    def test_excessive_sink_rate_fails(self):
        code, report = self.run_case(hard_landing=True)
        self.assertEqual((1, 'fail'), (code, report['status']))
        self.assertGreater(report['metrics']['sink_rate_m_s'], 0.6)


if __name__ == '__main__':
    unittest.main()
