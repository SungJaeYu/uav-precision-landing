import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from site_assessment import Limits
from site_assessment.cli import _review_bounds, load_recording, main


class AssessmentCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "recording.npz"
        self.frames = np.zeros((2, 12, 18, 3), dtype=np.uint8)
        self.heights_m = np.array([4.0, 5.0])
        self.calibration = np.array([30.0, 31.0, 8.5, 5.5])
        self.write_recording()
        self.args = [str(self.path), "--footprint-radius-m", "0.5"]

    def write_recording(self, **extra):
        np.savez(
            self.path,
            rgb_frames=self.frames,
            heights_m=self.heights_m,
            intrinsics=self.calibration,
            **extra,
        )

    def test_numeric_recording_loads_optional_aligned_depth(self):
        depth_m = np.full(self.frames.shape[1:3], 4.0)
        self.write_recording(depth_m=depth_m)
        recording = load_recording(self.path)
        np.testing.assert_array_equal(recording.frames, self.frames)
        np.testing.assert_array_equal(recording.heights_m, self.heights_m)
        np.testing.assert_array_equal(recording.depth_m, depth_m)
        self.assertEqual(recording.intrinsics.fx, 30.0)
        self.assertEqual(recording.intrinsics.cy, 5.5)

    def test_numeric_recording_rejects_misaligned_depth(self):
        self.write_recording(depth_m=np.ones((2, 2)))
        with self.assertRaisesRegex(ValueError, "depth_m"):
            load_recording(self.path)

    def test_headless_pixel_outputs_assessment_and_skips_viewer(self):
        horizontal_offsets_m = np.array([[0.0, 0.0], [0.0, 0.02]])
        attitude_offsets_rad = np.zeros((2, 3))
        self.write_recording(
            horizontal_offsets_m=horizontal_offsets_m,
            attitude_offsets_rad=attitude_offsets_rad,
        )
        output = io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            patch("site_assessment.cli.review_selection") as select,
            patch("site_assessment.cli.assess") as evaluate,
        ):
            evaluate.return_value.to_dict.return_value = {"status": "unknown"}
            self.assertEqual(
                main([*self.args, "--pixel", "14", "10", "--surface-visible"]), 0
            )
        select.assert_not_called()
        self.assertEqual(evaluate.call_args.args[3], (14, 10))
        self.assertEqual(evaluate.call_args.kwargs["limits"].footprint_radius_m, 0.5)
        self.assertTrue(evaluate.call_args.kwargs["surface_visible"])
        self.assertIsNone(evaluate.call_args.kwargs["depth_m"])
        np.testing.assert_array_equal(
            evaluate.call_args.kwargs["horizontal_offsets_m"], horizontal_offsets_m
        )
        np.testing.assert_array_equal(
            evaluate.call_args.kwargs["attitude_offsets_rad"], attitude_offsets_rad
        )
        self.assertEqual(
            json.loads(output.getvalue()), {"click_xy": [14, 10], "status": "unknown"}
        )

    def test_viewer_shows_first_frame_and_leaves_visibility_unconfirmed(self):
        self.frames[0].fill(191)
        self.write_recording()
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch("site_assessment.cli.review_selection", return_value=((2, 3), False)) as select,
            patch("site_assessment.cli.assess") as evaluate,
        ):
            evaluate.return_value.to_dict.return_value = {"status": "unknown"}
            self.assertEqual(main([*self.args, "--surface-visible"]), 0)
        np.testing.assert_array_equal(select.call_args.args[0].frames[0], self.frames[0])
        self.assertEqual(evaluate.call_args.args[3], (2, 3))
        self.assertFalse(evaluate.call_args.kwargs["surface_visible"])
        self.assertIsNone(evaluate.call_args.kwargs["horizontal_offsets_m"])
        self.assertIsNone(evaluate.call_args.kwargs["attitude_offsets_rad"])

    def test_viewer_can_explicitly_confirm_selected_point(self):
        example = Path(__file__).resolve().parents[1] / "tools/benchmark/site/example.npz"
        for visible, expected in ((True, "suitable"), (False, "unknown")):
            with self.subTest(visible=visible):
                output = io.StringIO()
                with (
                    contextlib.redirect_stdout(output),
                    patch(
                        "site_assessment.cli.review_selection",
                        return_value=((235, 114), visible),
                    ),
                ):
                    self.assertEqual(
                        main([str(example), "--footprint-radius-m", "0.5", "--surface-visible"]),
                        0,
                    )
                report = json.loads(output.getvalue())
                self.assertEqual(report["click_xy"], [235, 114])
                self.assertEqual(report["status"], expected)

    def test_review_bounds_enclose_projections_across_full_height_band(self):
        recording = load_recording(self.path)
        camera = recording.intrinsics
        radius = 0.5
        bounds = _review_bounds(recording, Limits(footprint_radius_m=radius), (13, 8))
        self.assertIsNotNone(bounds)
        left, top, right, bottom = bounds
        click_ray_x = (13 - camera.cx) / camera.fx
        click_ray_y = (8 - camera.cy) / camera.fy
        for click_depth in (3.5, 4, 4.5):
            for point_depth in (3.5, 4, 4.5):
                for offset_x in (-radius, radius):
                    for offset_y in (-radius, radius):
                        px = camera.cx + camera.fx * (click_ray_x * click_depth + offset_x) / point_depth
                        py = camera.cy + camera.fy * (click_ray_y * click_depth + offset_y) / point_depth
                        self.assertTrue(left <= px < right, (px, bounds))
                        self.assertTrue(top <= py < bottom, (py, bounds))

    def test_capture_metadata_changes_real_assessment_output(self):
        self.frames = np.zeros((1, 160, 200, 3), dtype=np.uint8)
        self.heights_m = np.array([2.0])
        self.calibration = np.array([160.0, 160.0, 100.0, 80.0])
        depth = np.full(self.frames.shape[1:3], 2.0)
        args = [*self.args, "--pixel", "100", "80", "--surface-visible"]
        good_fields = dict(
            rgb_reference_timestamp_ns=10_000, depth_timestamp_ns=10_000,
            rgb_timebase="capture", depth_timebase="capture",
        )
        cases = [
            ("legacy", {}, [], "observed_geometry_within_limits"),
            ("exact default", good_fields, [], "observed_geometry_within_limits"),
            ("default late", {**good_fields, "depth_timestamp_ns": 10_001}, [], "depth_time_skew"),
            ("file cannot set tolerance",
             {**good_fields, "depth_timestamp_ns": 10_001, "max_depth_skew_ns": 100},
             [], "depth_time_skew"),
            ("different clocks", {**good_fields, "depth_timebase": "other_clock"},
             [], "depth_timebase_mismatch"),
        ]
        for delta in (-21, -20, 20, 21):
            reason = "observed_geometry_within_limits" if abs(delta) == 20 else "depth_time_skew"
            fields = {**good_fields, "depth_timestamp_ns": 10_000 + delta}
            cases.append((f"delta {delta}", fields, ["--max-depth-skew-ns", "20"], reason))
        for label, fields, tolerance, reason in cases:
            with self.subTest(case=label):
                self.write_recording(depth_m=depth, **fields)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(main([*args, *tolerance]), 0)
                result = json.loads(output.getvalue())
                self.assertEqual(result["mode"], "rgb_depth")
                self.assertEqual(result["reasons"], [reason])
                self.assertEqual(
                    result["status"], "suitable" if reason.startswith("observed") else "unknown"
                )

    def test_incomplete_or_malformed_capture_metadata_exits(self):
        shape = self.frames.shape[1:3]
        timing = dict(
            rgb_reference_timestamp_ns=10_000, depth_timestamp_ns=10_000,
            rgb_timebase="capture", depth_timebase="capture",
        )
        for label, fields, error in (
            ("partial", {"depth_m": np.ones(shape), "depth_timestamp_ns": 10_000},
             "depth timing requires"),
            ("orphan", timing, "depth timing requires"),
            ("floating timestamp", {**timing, "depth_m": np.ones(shape), "depth_timestamp_ns": 1.0},
             "nonnegative scalar integer"),
            ("blank timebase", {**timing, "depth_m": np.ones(shape), "depth_timebase": " "},
             "nonblank scalar Unicode string"),
        ):
            with self.subTest(case=label):
                self.write_recording(**fields)
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as exit_error:
                    main([*self.args, "--pixel", "12", "7"])
                self.assertEqual(exit_error.exception.code, 2)
                self.assertIn(error, errors.getvalue())

    def test_cancel_stops_before_assessment(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            patch("site_assessment.cli.review_selection", return_value=None),
            patch("site_assessment.cli.assess") as evaluate,
        ):
            self.assertEqual(main(self.args), 1)
        evaluate.assert_not_called()

    def test_outside_pixel_exits_before_assessment(self):
        errors = io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            patch("site_assessment.cli.assess") as evaluate,
            self.assertRaises(SystemExit) as exit_error,
        ):
            main([*self.args, "--pixel", "18", "4"])
        self.assertEqual(exit_error.exception.code, 2)
        self.assertIn("inside the first RGB frame", errors.getvalue())
        evaluate.assert_not_called()
