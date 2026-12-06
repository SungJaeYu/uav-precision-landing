import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from site_assessment.cli import load_recording, main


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
            patch("site_assessment.cli.select_pixel") as select,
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
            patch("site_assessment.cli.select_pixel", return_value=(2, 3)) as select,
            patch("site_assessment.cli.assess") as evaluate,
        ):
            evaluate.return_value.to_dict.return_value = {"status": "unknown"}
            self.assertEqual(main(self.args), 0)
        np.testing.assert_array_equal(select.call_args.args[0], self.frames[0])
        self.assertEqual(evaluate.call_args.args[3], (2, 3))
        self.assertFalse(evaluate.call_args.kwargs["surface_visible"])
        self.assertIsNone(evaluate.call_args.kwargs["horizontal_offsets_m"])
        self.assertIsNone(evaluate.call_args.kwargs["attitude_offsets_rad"])

    def test_cancel_stops_before_assessment(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            patch("site_assessment.cli.select_pixel", return_value=None),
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
