import importlib.util
import json
import unittest
from dataclasses import replace

import numpy as np

from recorded_sensor_quality import Timestamp
from site_assessment import Intrinsics, Limits, assess


class DepthAssessmentTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((160, 200, 3), 100, dtype=np.uint8)
        self.intrinsics = Intrinsics(160, 160, 100, 80)
        self.click = (100, 80)

    def assess(self, depth=None, **kwargs):
        return assess(
            [self.rgb], [2.0], self.intrinsics, self.click, depth_m=depth, **kwargs
        )

    def test_flat_depth_requires_surface_confirmation(self):
        depth = np.full(self.rgb.shape[:2], 2.0)
        self.assertEqual(self.assess(depth).reasons, ("contact_surface_unconfirmed",))
        report = self.assess(depth, surface_visible=True)
        self.assertEqual(report.status, "suitable")
        self.assertEqual(report.metrics["coverage"], 1.0)
        json.dumps(report.to_dict(), allow_nan=False)

    def test_sloped_depth_exceeds_limit(self):
        slope = np.tan(np.deg2rad(24))
        ray_x = (np.arange(self.rgb.shape[1]) - self.intrinsics.cx) / self.intrinsics.fx
        depth = np.broadcast_to(2 / (1 + slope * ray_x), self.rgb.shape[:2])
        report = self.assess(depth, surface_visible=True)
        self.assertEqual(report.status, "unsuitable")
        self.assertIn("slope_exceeds_limit", report.reasons)
        self.assertAlmostEqual(report.metrics["slope_deg"], 24.0)

    def test_direct_capture_time_bounds(self):
        depth = np.full(self.rgb.shape[:2], 2.0)
        reference = Timestamp(10_000, "capture")
        for delta, clock, reason in (
            (-21, "capture", "depth_time_skew"),
            (-20, "capture", "observed_geometry_within_limits"),
            (20, "capture", "observed_geometry_within_limits"),
            (21, "capture", "depth_time_skew"),
            (0, "other_clock", "depth_timebase_mismatch"),
        ):
            with self.subTest(delta=delta, clock=clock):
                report = self.assess(
                    depth, surface_visible=True, limits=Limits(max_depth_skew_ns=20),
                    rgb_reference_timestamp=reference,
                    depth_timestamp=Timestamp(reference.ns + delta, clock),
                )
                self.assertEqual(report.reasons, (reason,))
                self.assertEqual(report.status, "suitable" if reason.startswith("observed") else "unknown")

    def test_direct_invalid_capture_metadata(self):
        depth = np.full(self.rgb.shape[:2], 2.0)
        reference = Timestamp(10_000, "capture")
        for actual_depth, reference_time, depth_time in (
            (None, reference, reference), (depth, reference, None),
            (depth, Timestamp(True, "capture"), reference),
            (depth, reference, Timestamp(-1, "capture")),
            (depth, reference, Timestamp(10_000, " ")),
        ):
            with self.subTest(reference=reference_time, sample=depth_time):
                with self.assertRaises(ValueError):
                    self.assess(actual_depth, rgb_reference_timestamp=reference_time,
                                depth_timestamp=depth_time)
        for limit in (True, 0.5, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                Limits(max_depth_skew_ns=limit)

    def test_missing_interior_patch(self):
        depth = np.full(self.rgb.shape[:2], 2.0)
        depth[70:79, 108:117] = np.nan
        report = self.assess(depth, surface_visible=True)
        self.assertEqual(report.reasons, ("insufficient_footprint_coverage",))

    def test_camera_baseline_required(self):
        self.assertEqual(self.assess().reasons, ("insufficient_vertical_baseline",))

    def test_logged_pose_outside_camera_model(self):
        depth = np.full(self.rgb.shape[:2], 2.0)
        report = self.assess(
            depth, surface_visible=True,
            horizontal_offsets_m=np.array([[0.0, 0.02]]),
            attitude_offsets_rad=np.array([[0.0, 0.01, 0.0]]),
        )
        self.assertEqual(report.status, "unknown")
        self.assertEqual(
            report.reasons, ("nonvertical_camera_translation", "incorrect_camera_attitude")
        )

    def test_invalid_relief_bound_does_not_yield_suitable(self):
        image = np.zeros((201, 201, 3), dtype=np.uint8)
        camera = Intrinsics(260, 260, 100, 100)
        depth = np.full(image.shape[:2], 3.0)
        depth[100, 141] -= 0.069
        report = assess([image], [3.0], camera, (100, 100), depth_m=depth, surface_visible=True)
        self.assertEqual(report.status, "unknown")
        self.assertIn("relief_uncertainty_crosses_limit", report.reasons)

    def test_invalid_depth_and_limits_raise(self):
        with self.assertRaises(ValueError):
            self.assess(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            replace(Limits(), max_slope_deg=91)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "assessment OpenCV extra unavailable")
class RgbAssessmentTest(unittest.TestCase):
    def test_small_post_on_repeating_surface_requires_depth(self):
        camera = Intrinsics(520, 520, 320, 220)
        click = (464, 222)
        heights = (3.0, 4.2, 5.0)
        u, v = np.meshgrid(np.arange(640), np.arange(440))
        rays = ((u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy)
        center = tuple(
            (pixel - principal) * heights[0] / 520
            for pixel, principal in zip(click, (camera.cx, camera.cy))
        )
        for axis, rise, expected_rgb in (
            (1, 0.0, "unknown"), (0, 0.12, "unsuitable"), (1, 0.12, "unknown")
        ):
            # Analytic ray-box intersection gives both independently known depth
            # and physically rendered RGB, including the visible post side faces.
            extent = [0.02, 0.02]
            extent[axis] = 0.01
            post_center = list(center)
            post_center[axis] += 0.12
            near, far = [], []
            for ray, midpoint, half_size in zip(rays, post_center, extent):
                left, right = midpoint - half_size, midpoint + half_size
                parallel = ray == 0
                with np.errstate(divide="ignore", invalid="ignore"):
                    first, last = left / ray, right / ray
                near.append(np.where(parallel, -np.inf if left <= 0 <= right else np.inf,
                                     np.minimum(first, last)))
                far.append(np.where(parallel, np.inf, np.maximum(first, last)))

            frames = []
            for height in heights:
                entry = np.maximum.reduce((*near, np.full_like(u, height - rise, dtype=float)))
                exit_depth = np.minimum.reduce((*far, np.full_like(u, height, dtype=float)))
                axial_depth = np.where(entry <= exit_depth, entry, height)
                if not frames:
                    reference_depth = axial_depth
                x, y = (ray * axial_depth for ray in rays)
                intensity = 120 + 47 * np.sin(2 * np.pi * x / .06) * np.sin(2 * np.pi * y / .06)
                rgb = intensity[..., None] * np.array([1.05, .97, .86])
                frames.append(np.clip(rgb, 0, 255).astype(np.uint8))
            with self.subTest(post_axis=axis, rise=rise):
                report = assess(frames, heights, camera, click, surface_visible=True)
                self.assertEqual(report.status, expected_rgb)
                if expected_rgb == "unknown":
                    self.assertEqual(report.reasons, ("repeating_reference_texture",))
                with_depth = assess(
                    frames, heights, camera, click, depth_m=reference_depth, surface_visible=True
                )
                self.assertEqual(with_depth.status, "unsuitable" if rise else "suitable")
                if rise:
                    self.assertAlmostEqual(with_depth.metrics["relief_m"], rise, delta=0.001)

    def test_calibrated_axial_geometry_with_exposure_change(self):
        camera = Intrinsics(420, 420, 320, 190)
        u, v = np.meshgrid(np.arange(640), np.arange(380))
        ray_x = (u - camera.cx) / camera.fx
        ray_y = (v - camera.cy) / camera.fy
        heights = [3.0, 4.5, 6.0]
        for slope_deg, status in ((3, "suitable"), (19, "unsuitable")):
            slope = np.tan(np.deg2rad(slope_deg))
            frames = []
            for height, gain, offset in zip(heights, [1.0, 1.05, 0.82], [0, 5, 17]):
                depth = height / (1 + slope * ray_x)
                x = ray_x * depth
                y = ray_y * depth
                texture = (130 + 42 * np.sin(81*x + 27*y) + 34 * np.sin(36*x + 63*y)
                           + 10 * np.sin(40*x + 19*y))
                intensity = np.clip(gain * texture + offset, 0, 255).astype(np.uint8)
                frames.append(np.repeat(intensity[..., None], 3, axis=2))
            with self.subTest(slope_deg=slope_deg):
                report = assess(frames, heights, camera, (465, 190), surface_visible=True)
                self.assertEqual(report.status, status)
                self.assertAlmostEqual(report.metrics["slope_deg"], slope_deg, delta=0.3)


if __name__ == "__main__":
    unittest.main()
