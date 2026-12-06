import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "matrix_summary", Path(__file__).resolve().parents[1] / "docs/validation/summarize_matrix.py",
)


class MatrixSummaryTest(unittest.TestCase):
    def test_pairs_require_successful_wrapper_and_preserve_observed_failure_error(self):
        module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, results = [], []
            for position in range(1, 4):
                for repeat in range(1, 6):
                    for detector in ("classical", "learned"):
                        name = f"p{position}-r{repeat}-{detector}"
                        trial = {"position": position, "repeat": repeat, "detector": detector,
                                 "name": name, "spawn_xy_m": [position, 0]}
                        failing = detector == "learned" and repeat == 5
                        contact = not failing or position == 1
                        metrics = {"contact_method": "gazebo_contact",
                                   "center_error_m": 0.7 if failing else 0.1} if contact else {}
                        trial_dir = root / name
                        trial_dir.mkdir()
                        (trial_dir / "evaluation.json").write_text(json.dumps({
                            "status": "pass", "metrics": metrics, "reasons": [],
                        }))
                        plan.append(trial)
                        results.append({
                            "trial": trial, "outcome": "wrapper_error" if failing else "pass",
                            "exit_code": int(failing), "phase": "mission" if failing else "evaluation",
                            "reasons": ["mission failed"] if failing else [],
                        })
            (root / "matrix.json").write_text(json.dumps({"trials": plan}))
            summary = root / "summary.json"
            summary.write_text(json.dumps({"results": results}))

            report = module.summarize(root)

            self.assertEqual(report["pairs"]["pass_pass"], 12)
            self.assertEqual(report["pairs"]["classical_only"], 3)
            self.assertEqual(report["by_detector"]["learned"]["pass"], 12)
            self.assertEqual(report["by_detector"]["learned"]["observed_contacts"], 13)
            self.assertEqual(report["by_position"][0]["detectors"]["learned"]["max_error_m"], 0.7)
            self.assertEqual(report["max_error"]["trial"], "p1-r5-learned")

            summary.write_text(json.dumps({"results": results[:-1]}))
            with self.assertRaisesRegex(ValueError, "30"):
                module.summarize(root)
