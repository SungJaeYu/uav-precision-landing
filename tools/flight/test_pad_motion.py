import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_landing import Event, Sample, evaluate, moving_pad_motion
from pad_motion import distance_ramp_speed


class PadMotionTest(unittest.TestCase):
    def test_speed_changes_at_predeclared_east_displacements(self):
        for distance, speed in (
            (0.1, 0.02), (0.32, 0.02), (0.34375, 0.0275),
            (0.375, 0.035), (0.45, 0.035), (0.48, 0.025),
            (0.50, 0.015), (0.70, 0.015),
        ):
            with self.subTest(distance=distance):
                self.assertAlmostEqual(distance_ramp_speed(distance), speed)

    def ramp_trajectory(self):
        trajectory = []
        for tick in range(281):
            stamp = tick / 10
            if stamp <= 16:
                distance = 0.02 * stamp
            elif stamp <= 18:
                elapsed = stamp - 16
                distance = 0.32 + 0.02 * elapsed + 0.00375 * elapsed**2
            elif stamp <= 18 + 0.075 / 0.035:
                distance = 0.375 + 0.035 * (stamp - 18)
            elif stamp <= 20 + 0.075 / 0.035:
                elapsed = stamp - (18 + 0.075 / 0.035)
                distance = 0.45 + 0.035 * elapsed - 0.005 * elapsed**2
            else:
                distance = 0.5 + 0.015 * (stamp - (20 + 0.075 / 0.035))
            trajectory.append(Sample(stamp, 0.48 + distance, 0.32, 0.009, None))

        return trajectory

    def test_scoring_requires_both_measured_ramps(self):
        trajectory = self.ramp_trajectory()
        metrics = {}
        moving_pad_motion(trajectory, 10, trajectory[-1], 0.15, 0.02, metrics,
                          ramp_origin_x=0.48)
        self.assertAlmostEqual(metrics['pad_acceleration_started_time_s'], 16)
        self.assertAlmostEqual(metrics['pad_deceleration_completed_time_s'],
                               20 + 0.075 / 0.035, places=2)
        with self.assertRaisesRegex(ValueError, 'both speed ramps'):
            moving_pad_motion(trajectory, 10, trajectory[210], 0.15, 0.02, {},
                              ramp_origin_x=0.48)

    def test_scoring_rejects_constant_motion_past_both_ramps(self):
        trajectory = [
            Sample(tick / 10, 0.48 + 0.002 * tick, 0.32, 0.009, None)
            for tick in range(281)
        ]
        with self.assertRaisesRegex(ValueError, 'inconsistent with expected eastward motion'):
            moving_pad_motion(trajectory, 10, trajectory[-1], 0.15, 0.02, {},
                              ramp_origin_x=0.48)

    def evaluate_ramp_trial(self, *, guidance_events=(), land_request=25.0,
                            trajectory=None, east_error=0, contact_time=27.0):
        if trajectory is None:
            trajectory = self.ramp_trajectory()
        limits = {
            'pad_x_m': 0.48, 'pad_y_m': 0.32, 'pad_radius_m': 0.55,
            'vehicle_radius_m': 0.43, 'contact_z_m': 0.2,
            'max_sink_rate_m_s': 0.8, 'timeout_s': 75,
            'max_sample_gap_s': 0.15, 'max_landed_delay_s': 5,
            'min_airborne_height_m': 0.7,
        }
        contact_x = trajectory[round(contact_time * 10)].x + east_error
        vehicle = []
        for pose in trajectory:
            height = min(0.8, max(0, 0.4 * (contact_time - pose.time))) if pose.time >= 2 else 0
            vehicle.append(Sample(pose.time, contact_x, 0.32, 0.2 + height, None))
        pixel = [250, 98]
        events = [
            Event(0, 'px4', 'landed', 'true'),
            Event(0, 'controller', 'pad_selection', json.dumps({'outcome': 'pending', 'pixel': pixel})),
            Event(1, 'px4', 'landed', 'false'),
            Event(2, 'px4', 'mode', 'OFFBOARD'),
            Event(14.9, 'controller', 'pad_selection', json.dumps({
                'outcome': 'selected', 'marker_id': 7, 'pixel': pixel,
                'frame': {'frame_id': 3, 'captured_ns': 14_850_000_000},
                'corners_px': [[240, 90], [260, 90], [260, 110], [240, 110]],
            })),
            Event(15, 'controller', 'vision_guidance', 'true'),
            *(Event(stamp, 'controller', 'vision_guidance', state)
              for stamp, state in guidance_events),
            Event(land_request, 'controller', 'phase', 'land'),
            Event(land_request + 0.1, 'px4', 'mode', 'AUTO_LAND'),
            Event(contact_time + 0.2, 'px4', 'landed', 'true'),
        ]
        return evaluate(vehicle, sorted(events, key=lambda event: event.time), limits,
                        [contact_time], trajectory, 0.02, 'distance-ramps')

    def test_sustained_guidance_requires_only_one_true_transition(self):
        result = self.evaluate_ramp_trial()
        self.assertEqual(result['status'], 'pass', result['reasons'])

    def test_guidance_lost_during_deceleration_does_not_pass_stage(self):
        result = self.evaluate_ramp_trial(guidance_events=((19, 'false'), (23, 'true')))
        self.assertEqual(result['status'], 'inconclusive')
        self.assertIn('deceleration', result['reasons'][0])
        self.assertEqual(result['metrics']['physical_status'], 'pass')

    def test_ramps_cannot_finish_after_the_land_request(self):
        result = self.evaluate_ramp_trial(land_request=21)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertIn('Land handoff', result['reasons'][0])
        self.assertEqual(result['metrics']['physical_status'], 'pass')

    def test_pad_motion_mismatch_does_not_hide_off_center_contact(self):
        trajectory = [
            Sample(tick / 10, 0.48 + 0.002 * tick, 0.32, 0.009, None)
            for tick in range(281)
        ]
        result = self.evaluate_ramp_trial(trajectory=trajectory, east_error=0.3)
        self.assertEqual(result['status'], 'fail')
        self.assertIn('vehicle footprint extends beyond pad', result['reasons'])
        self.assertEqual(result['metrics']['physical_status'], 'fail')

    def test_early_touchdown_reports_physical_pass_without_full_ramps(self):
        result = self.evaluate_ramp_trial(contact_time=21, land_request=20.5)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertIn('both speed ramps', result['reasons'][0])
        self.assertEqual(result['metrics']['physical_status'], 'pass')

    def test_brief_guidance_during_each_ramp_does_not_pass_stage(self):
        result = self.evaluate_ramp_trial(guidance_events=(
            (15.5, 'false'), (17, 'true'), (17.004, 'false'),
            (21, 'true'), (21.004, 'false'), (23, 'true'),
        ))
        self.assertEqual(result['status'], 'inconclusive')
        self.assertIn('acceleration', result['reasons'][0])
        self.assertEqual(result['metrics']['physical_status'], 'pass')
        self.assertAlmostEqual(result['metrics']['pad_acceleration_vision_guidance_s'], 0.004)
        self.assertAlmostEqual(result['metrics']['pad_deceleration_vision_guidance_s'], 0.004)
