import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import numpy as np
import torch

from tools.benchmark.perception import Renderer, split_seeds
from vision.learned import CornerNet, LearnedObserver, export_model
from vision.observation import Frame, Observer


ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "sim/pad/camera.json").read_text())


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
