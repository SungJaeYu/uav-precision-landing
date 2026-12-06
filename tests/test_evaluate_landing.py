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
                 stamped_contacts=None, hover_at_end=False, pad_samples=None,
                 pad_speed=0.2, contact_vehicle='landing_x500', contact_pad='evaluation_pad',
                 selection=None):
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
        if selection is not None:
            events.extend((time, 'controller', 'pad_selection', json.dumps(value))
                          for time, value in selection)
            events.sort(key=lambda event: event[0])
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
                        f"{stamp},{contact_vehicle}::link::collision,31,"
                        f"{contact_pad}::platform::surface,32,collision_name\n"
                        for stamp in stamped_contacts
                    )
                )
                contacts_arguments = ["--contacts", contact_path]
            pad_arguments = []
            if pad_samples is not None:
                pad_path = directory / 'pad_truth.csv'
                with pad_path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['sim_time_s', 'x_m', 'y_m', 'z_m'])
                    writer.writerows(pad_samples)
                pad_arguments = ['--pad-truth', pad_path, '--pad-speed-m-s', str(pad_speed)]
            result = subprocess.run(
                [sys.executable, script, '--truth', truth_path, '--events',
                 events_path, '--config', config_path, *contacts_arguments, *pad_arguments],
                capture_output=True, text=True,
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

    def run_moving_case(self, *, measured_speed=0.2,
                        pad_times=(0.0, 0.6, 1.4, 2.2, 2.5, 2.8),
                        stamped_contacts=(2.54,), selection=None, pad_position=None, **kwargs):
        if pad_position is None:
            pad_position = lambda time: 0.3 + time * measured_speed
        pad_samples = [(time, pad_position(time), 0, 0.009) for time in pad_times]
        return self.run_case(x_m=0.82, stamped_contacts=stamped_contacts,
                             pad_samples=pad_samples, selection=selection, **kwargs)

    def selected_click(self, **overrides):
        selected = {
            'outcome': 'selected', 'marker_id': 7, 'pixel': [320, 240],
            'frame': {'frame_id': 2, 'captured_ns': 850_000_000},
            'corners_px': [[300, 220], [340, 220], [340, 260], [300, 260]],
        }
        selected.update(overrides)
        return ((0.0, {'outcome': 'pending', 'pixel': [320, 240]}), (0.9, selected))

    def test_moving_landing_uses_interpolated_pad_pose_and_relative_velocity(self):
        code, report = self.run_moving_case(selection=self.selected_click())
        self.assertEqual((0, 'pass'), (code, report['status']))
        metrics = report['metrics']
        self.assertEqual('verified', metrics['selection_status'])
        self.assertEqual('pass', metrics['physical_status'])
        self.assertTrue(metrics['pad_sensor_contact'])
        self.assertAlmostEqual(0.808, metrics['pad_contact_x_m'])
        self.assertAlmostEqual(0.012, metrics['center_error_m'])
        self.assertAlmostEqual(0.2, metrics['relative_horizontal_speed_m_s'])
        self.assertAlmostEqual(-0.4, metrics['relative_vertical_speed_m_s'])

    def test_moving_landing_requires_named_vehicle_and_pad_contact(self):
        for overrides in ({'contact_vehicle': 'other_x500'}, {'contact_pad': 'ground'},
                          {'contact_vehicle': 'ground', 'contact_pad': 'landing_x500::evaluation_pad'}):
            with self.subTest(**overrides):
                code, report = self.run_moving_case(**overrides)
                self.assertEqual((2, 'inconclusive'), (code, report['status']))
                self.assertNotIn('pad_sensor_contact', report['metrics'])

    def test_moving_landing_cannot_use_height_crossing(self):
        code, report = self.run_moving_case(stamped_contacts=None)
        self.assertEqual((2, 'inconclusive'), (code, report['status']))
        self.assertIn('requires --pad-truth', report['reasons'][0])

    def test_moving_landing_keeps_contact_evidence_if_pad_measurements_invalid(self):
        for overrides in ({'measured_speed': 0.0}, {'measured_speed': -0.2},
                          {'pad_times': (0.0, 0.8, 2.0, 2.8)},
                          {'pad_times': ()}, {'pad_times': (0.0, 0.8, 1.6, 2.4)}):
            with self.subTest(**overrides):
                code, report = self.run_moving_case(**overrides)
                self.assertEqual((2, 'inconclusive'), (code, report['status']))
                self.assertTrue(report['metrics']['pad_sensor_contact'])
                self.assertAlmostEqual(2.54, report['metrics']['contact_time_s'])

    def test_moving_landing_requires_constant_speed_until_touchdown(self):
        def late_stop(time):
            return 0.3 + 0.2 * min(time, 2.4)

        def same_mean_speed(time):
            return 0.3 + 0.16 * time + 0.08 * max(time - 1.67, 0)

        for motion in (late_stop, same_mean_speed):
            with self.subTest(motion=motion.__name__):
                code, report = self.run_moving_case(
                    pad_position=motion, pad_times=(0., 0.8, 1.6, 2.2, 2.4, 2.5, 2.54, 2.8),
                    selection=self.selected_click(),
                )
                self.assertEqual((2, 'inconclusive'), (code, report['status']))
                self.assertIn('pad segment', report['reasons'][0])
                self.assertTrue(report['metrics']['pad_sensor_contact'])

    def test_contact_interval_is_used_for_pose_but_may_include_impact_impulse(self):
        for final_time in (2.54, 2.8):
            with self.subTest(final_time=final_time):
                code, report = self.run_moving_case(
                    pad_position=lambda time: 0.3 + 0.2 * min(time, 2.5),
                    pad_times=(0.0, 0.6, 1.4, 2.2, 2.5, final_time),
                    selection=self.selected_click(),
                )
                self.assertEqual((0, 'pass'), (code, report['status']))
                self.assertAlmostEqual(0.8, report['metrics']['pad_contact_x_m'])
                self.assertAlmostEqual(0.2, report['metrics']['pad_precontact_east_speed_m_s'])

    def test_moving_pass_requires_valid_airborne_selection(self):
        pending, (_, selected) = self.selected_click()
        for selection in (None, self.selected_click(marker_id=8),
                          self.selected_click(frame={'frame_id': 3, 'captured_ns': 100_000_000}),
                          self.selected_click(frame={'frame_id': 3, 'captured_ns': 700_000_000}),
                          self.selected_click(frame={'frame_id': 3, 'captured_ns': 850_000_000,
                                                     'received_ns': 910_000_000}),
                          (pending, (1.0, selected)),
                          self.selected_click(corners_px=[[0, 0], [1, 0], [1, 1], [0, 1]])):
            with self.subTest(selection=selection):
                code, report = self.run_moving_case(selection=selection)
                self.assertEqual((2, 'inconclusive'), (code, report['status']))
                self.assertEqual('pass', report['metrics']['physical_status'])
                self.assertEqual('unverified', report['metrics']['selection_status'])


if __name__ == '__main__':
    unittest.main()
