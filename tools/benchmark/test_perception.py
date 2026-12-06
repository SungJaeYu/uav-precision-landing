import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import cv2
import numpy as np
import torch

from tools.benchmark.perception import Renderer, split_seeds
from vision.learned import CornerNet, LearnedObserver, export_model
from vision.learned_runtime import OnnxObserver
from vision.observation import Frame, Observer


ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "sim/pad/camera.json").read_text())
MODEL = ROOT / "vision/models/uav-corners-gazebo-like.onnx"


class BoundaryObservationTest(unittest.TestCase):
    def setUp(self):
        self.renderer = Renderer(CONFIG, "gazebo-like")
        self.observer = OnnxObserver(CONFIG, MODEL)
        self.frame = Frame(1, 0, 1, 0, 0, "simulation")

    def render_edge(self, scenario, margin, episode=224, side="top"):
        scene = self.renderer.frame(episode, (scenario + 1 - episode) % 5)
        corners = scene.corners_px
        offset = {
            "top": (0, margin - corners[:, 1].min()),
            "bottom": (0, 479 - margin - corners[:, 1].max()),
            "right": (639 - margin - corners[:, 0].max(), 0),
        }[side]
        image = cv2.warpAffine(
            scene.image, np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]), (640, 480),
            borderValue=int(np.median(scene.image)),
        )
        return image, corners + offset

    def test_fully_visible_marker_near_top_returns_source_image_corners(self):
        image, expected = self.render_edge(0, 12)
        result = self.observer.observe(image, self.frame)
        self.assertTrue(result["valid"], result["reason"])
        np.testing.assert_allclose(result["corners_px"], expected, atol=2)

    def test_padding_cannot_recover_wrong_absent_or_clipped_markers(self):
        for scenario, margin in ((4, 12), (3, 12), (0, -8)):
            with self.subTest(scenario=scenario, margin=margin):
                image, _ = self.render_edge(scenario, margin)
                self.assertFalse(self.observer.observe(image, self.frame)["valid"])

    def test_primary_boundary_prediction_rejects_clipped_marker(self):
        image, _ = self.render_edge(0, -32, episode=104001, side="bottom")
        self.assertFalse(self.observer.observe(image, self.frame)["valid"])
        self.assertGreater(self.observer.detector.timings_ns["boundary_primary_verification"], 0)

    def test_primary_boundary_prediction_rejects_wrong_marker(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 11, 96)
        self.renderer.markers["wrong_id"] = cv2.copyMakeBorder(
            marker, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255,
        )
        image, _ = self.render_edge(4, 12, episode=104004, side="right")
        self.assertFalse(self.observer.observe(image, self.frame)["valid"])
        self.assertGreater(self.observer.detector.timings_ns["boundary_primary_verification"], 0)

    def test_boundary_recovery_timing_resets_on_next_plain_detection(self):
        image, _ = self.render_edge(0, 12)
        self.assertTrue(self.observer.observe(image, self.frame)["valid"])
        self.assertGreater(self.observer.detector.timings_ns.get("boundary_recovery_overhead", 0), 0)
        centered, _ = self.render_edge(0, 160)
        self.assertTrue(self.observer.observe(centered, self.frame)["valid"])
        self.assertEqual(self.observer.detector.timings_ns["boundary_recovery_overhead"], 0)


class PerceptionTest(unittest.TestCase):
    def test_evaluation_episodes_cannot_enter_training(self):
        training, evaluation = split_seeds(12, 6)
        self.assertEqual((12, 6), (len(training), len(evaluation)))
        self.assertFalse(set(training) & set(evaluation))

    def test_stationary_scene_is_reproducible_and_corners_are_ordered(self):
        renderer = Renderer(CONFIG)
        first = renderer.frame(101, 0)
        second = renderer.frame(101, 0)
        self.assertTrue(first.present)
        np.testing.assert_array_equal(first.image, second.image)
        np.testing.assert_array_equal(first.corners_px, second.corners_px)
        self.assertGreater(np.linalg.det(first.corners_px[[1, 3]] - first.corners_px[0]), 0)

    def test_calibrated_clear_frame_supports_classical_observer(self):
        scene = Renderer(CONFIG).frame(100050, 1)
        self.assertEqual("clear", scene.scenario)
        result = Observer(CONFIG).observe(scene.image, Frame(1, 0, 1, 0, 0, "simulation"))
        self.assertTrue(result["valid"], result["reason"])
        np.testing.assert_allclose(result["corners_px"], scene.corners_px, atol=2)

    def test_onnx_bundle_runs_without_importing_torch(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "corner.pt"
            model = CornerNet().eval()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            export_model(model, checkpoint, CONFIG["marker_id"], export_onnx=True)
            checkpoint.unlink()
            runtime = """
import json
import sys
sys.modules["torch"] = None
from pathlib import Path
import numpy as np
from vision.learned_runtime import OnnxObserver
from vision.observation import Frame
config = json.loads(Path("sim/pad/camera.json").read_text())
observer = OnnxObserver(config, sys.argv[1], confidence_threshold=0.9)
image = np.zeros((480, 640), dtype=np.uint8)
result = observer.observe(image, Frame(1, 0, 1, 0, 0, "simulation"))
assert result["reason"] == "no_marker"
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", runtime, str(checkpoint.with_suffix(".onnx"))],
                cwd=ROOT, capture_output=True, text=True,
            )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_gazebo_like_projection_preserves_marker_identity_and_orientation(self):
        scene = Renderer(CONFIG, "gazebo-like").frame(100051, 0)
        self.assertEqual("clear", scene.scenario)
        direction = scene.corners_px[1] - scene.corners_px[0]
        self.assertLess(direction[1], -abs(direction[0]))
        result = Observer(CONFIG).observe(scene.image, Frame(1, 0, 1, 0, 0, "simulation"))
        self.assertTrue(result["valid"], result["reason"])
        np.testing.assert_allclose(result["corners_px"], scene.corners_px, atol=2)

    def test_checkpoint_round_trip_and_confidence_rejects_frame(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corner.pt"
            model = CornerNet()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            export_model(model, path, CONFIG["marker_id"])
            observer = LearnedObserver(CONFIG, path, confidence_threshold=0.9)
            pose = observer.observe(
                np.zeros((480, 640), dtype=np.uint8), Frame(1, 0, 1, 0, 0, "simulation"),
            )
        self.assertFalse(pose["valid"])
        self.assertEqual("no_marker", pose["reason"])


if __name__ == "__main__":
    unittest.main()
