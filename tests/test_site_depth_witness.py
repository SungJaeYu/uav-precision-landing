import unittest
from dataclasses import replace
from math import hypot, radians, sqrt, tan

import numpy as np

from recorded_sensor_quality import Timestamp
from site_assessment import Intrinsics, Limits, assess


class DepthWitnessTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((180, 220, 3), 120, dtype=np.uint8)
        self.height_m = 2.0
        self.camera = Intrinsics(160, 160, 110, 90)
        self.click = (134, 90)
        self.limits = Limits()

    def sparse_ledge(self, rise, edge_relative_to_click):
        """Ray-trace two horizontal surfaces joined by a vertical riser."""
        _, u = np.indices(self.image.shape[:2])
        ray = (u - self.camera.cx) / self.camera.fx
        center_x = (self.click[0] - self.camera.cx) * self.height_m / self.camera.fx
        edge_x = center_x + edge_relative_to_click
        lower, upper = self.height_m, self.height_m - rise
        with np.errstate(divide="ignore", invalid="ignore"):
            wall = edge_x / ray
        depth = np.minimum.reduce([
            np.where(ray * lower <= edge_x, lower, np.inf),
            np.where(ray * upper >= edge_x, upper, np.inf),
            np.where((wall >= upper) & (wall <= lower), wall, np.inf),
        ])
        # Only the central rows have valid returns.
        depth[:86] = np.nan
        depth[95:] = np.nan
        return depth

    def evaluate(self, depth, **kwargs):
        return assess(
            [self.image], [self.height_m], self.camera, self.click,
            depth_m=depth, surface_visible=True, limits=self.limits, **kwargs,
        )

    def test_sparse_ledge_has_observed_violation(self):
        report = self.evaluate(self.sparse_ledge(.24, .08))
        self.assertEqual(report.status, "unsuitable")
        self.assertIn("observed_depth_plane_violation", report.reasons)
        self.assertLess(report.metrics["coverage"], self.limits.min_coverage)
        self.assertGreater(
            report.metrics["witness_min_rise_m"], report.metrics["witness_max_allowed_rise_m"]
        )

    def test_outside_disk_ledge_and_flat_holes_stay_unknown(self):
        for rise, edge in ((.24, .505), (0.0, .08)):
            with self.subTest(rise=rise, edge=edge):
                self.assertEqual(
                    self.evaluate(self.sparse_ledge(rise, edge)).reasons,
                    ("insufficient_footprint_coverage",),
                )

    def test_nominally_interior_return_with_uncertain_rim_membership_stays_unknown(self):
        depth = np.full(self.image.shape[:2], np.nan)
        depth[self.click[1], self.click[0]] = self.height_m
        x_center = (self.click[0] - self.camera.cx) * self.height_m / self.camera.fx
        pixel_x = 182
        ray = (pixel_x - self.camera.cx) / self.camera.fx
        for distance, status in ((.48, "unsuitable"), (.498, "unknown")):
            with self.subTest(distance=distance):
                depth[self.click[1], pixel_x] = (x_center + distance) / ray
                self.assertEqual(self.evaluate(depth).status, status)

    def test_explicitly_out_of_model_pose_never_supplies_witness(self):
        report = self.evaluate(
            self.sparse_ledge(.24, .08),
            attitude_offsets_rad=np.array([[0.01, 0.0, 0.0]]),
        )
        self.assertEqual(report.reasons, ("incorrect_camera_attitude",))

    def test_occluded_upper_surface_cannot_supply_negative_evidence(self):
        depth = self.sparse_ledge(.24, .08)
        depth[depth < self.height_m] = np.nan
        self.assertEqual(self.evaluate(depth).reasons, ("insufficient_footprint_coverage",))

    def test_explicitly_stale_depth_never_supplies_witness(self):
        report = self.evaluate(
            self.sparse_ledge(.24, .08),
            rgb_reference_timestamp=Timestamp(8, "capture"),
            depth_timestamp=Timestamp(9, "capture"),
        )
        self.assertEqual(report.reasons, ("depth_time_skew",))

    def test_strict_limit_including_xyz_and_attitude_uncertainty(self):
        self.click = (110, 90)
        depth = np.full(self.image.shape[:2], np.nan)
        depth[90, 110] = 2.0
        depth[90, 126] = 1.75
        second_ray = 16 / 160
        depth_error = self.limits.depth_error_m
        measured_horizontal = 1.75 * second_ray
        measured_rise = 2.0 - 1.75
        rotation_error = sqrt(3) * self.limits.max_attitude_offset_rad * (
            hypot(measured_horizontal, measured_rise)
            + depth_error * (1 + hypot(1, second_ray))
        )
        rise_lower = measured_rise - 2 * depth_error - rotation_error
        separation_upper = measured_horizontal + second_ray * depth_error + rotation_error
        equality_relief = (
            rise_lower - tan(radians(self.limits.max_slope_deg)) * separation_upper
        ) / 2
        for offset, status in ((1e-6, "unknown"), (0, "unknown"), (-1e-6, "unsuitable")):
            with self.subTest(offset=offset):
                self.limits = replace(self.limits, max_relief_m=equality_relief + offset)
                self.assertEqual(self.evaluate(depth).status, status)


if __name__ == "__main__":
    unittest.main()
