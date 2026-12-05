import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET



ROOT = Path(__file__).resolve().parents[2]


class MatrixTest(unittest.TestCase):
    def test_pairs_share_scene_and_seed_and_alternate_detector_order(self):
        from tools.sitl import matrix
        trials = matrix.plan()
        self.assertEqual(len(trials), 30)
        self.assertEqual(len({trial["name"] for trial in trials}), 30)
        self.assertEqual({tuple(trial["spawn_xy_m"]) for trial in trials},
                         {(0, 0), (-0.3, 0.45), (0.65, -0.35)})
        self.assertEqual(len({trial["seed"] for trial in trials}), 15)
        for first, second in zip(trials[::2], trials[1::2]):
            self.assertEqual(first["spawn_xy_m"], second["spawn_xy_m"])
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual({first["detector"], second["detector"]}, {"classical", "learned"})
        self.assertNotEqual(trials[0]["detector"], trials[2]["detector"])

    def test_retains_nonzero_results_and_resumes_only_finalized_trials(self):
        from tools.sitl import matrix
        trial = matrix.plan()[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".partial-existing").mkdir()
            with patch("tools.sitl.matrix.subprocess.run") as docker:
                def fail_launch(command, **kwargs):
                    self.assertIn("--pull=never", command)
                    self.assertIn("type=bind,src=" + str(ROOT) + ",dst=/project,readonly", command)
                    self.assertIn("isolated", command)
                    self.assertNotIn("-p", command)
                    mount = next(arg for arg in command if arg.endswith(",dst=/evidence"))
                    staging = Path(mount.removeprefix("type=bind,src=").removesuffix(",dst=/evidence"))
                    (staging / "trial").mkdir()
                    (staging / "trial/evaluation.json").write_text(json.dumps({
                        "status": "pass", "reasons": ["touchdown confirmed"], "metrics": {"time": 3},
                    }))
                    return subprocess.CompletedProcess(command, 7)

                docker.side_effect = fail_launch
                first = matrix.run_trial(root, "sha256:verified", "isolated", trial)
                second = matrix.run_trial(root, "sha256:verified", "isolated", trial)
                docker.assert_called_once()
                self.assertEqual(first, second)
                self.assertEqual(first["outcome"], "wrapper_error")
                self.assertEqual(first["exit_code"], 7)
                self.assertTrue(first["reasons"])
                self.assertTrue((root / trial["name"] / "evaluation.json").is_file())
                self.assertTrue((root / ".partial-existing").exists())


class SceneTest(unittest.TestCase):
    def test_scene_offset_moves_vehicle_and_keeps_pad_stationary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scene.sdf"
            process = subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(output),
                 "--spawn-xy", "-0.3", "0.45"], capture_output=True, text=True,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            world = ET.parse(output).find("world")
            vehicle = world.find("model[@name='landing_x500']/pose").text.split()
            pad = world.find("model[@name='evaluation_pad']/pose").text.split()
            self.assertEqual([float(value) for value in vehicle[:3]], [-0.3, 0.45, 0.30])
            self.assertEqual([float(value) for value in pad[:2]], [0.48, 0.32])
