"""Compare plain and boundary-verified observations on synthetic and optional archived frames."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from tools.benchmark.perception import Renderer, SCENARIOS
from tools.benchmark.replay import compare
from vision.learned_runtime import LearnedDetector, OnnxObserver
from vision.observation import Frame, Observer


class PlainDetector(LearnedDetector):
    """Reproduce the original single-pass detector without boundary checks."""

    def detectMarkers(self, image):
        corners, _ = self.predict(image)
        if corners is None:
            return (), None, ()
        return (corners.reshape(1, 4, 2),), np.array([[self.marker_id]], dtype=np.int32), ()


def move_to_boundary(scene, side, margin, width, height):
    x, y = scene.corners_px.T
    shift = {
        "top": (0, margin - y.min()),
        "bottom": (0, height - 1 - margin - y.max()),
        "left": (margin - x.min(), 0),
        "right": (width - 1 - margin - x.max(), 0),
    }[side]
    return shift


def render_cases(renderer, first_seed):
    width, height = renderer.width, renderer.height
    target_id = renderer.observer.marker_id
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    boundary_cases = (
        ("clear_boundary", "clear", 10),
        ("clear_boundary", "clear", 30),
        ("wrong_id", "wrong_id", 12),
        ("absent", "absent", 12),
        ("clipped", "clear", -2),
        ("clipped", "clear", -8),
        ("clipped", "clear", -16),
        ("clipped", "clear", -32),
    )
    for seed in range(first_seed, first_seed + 24):
        for side_index, side in enumerate(("top", "bottom", "left", "right")):
            wrong_id = (seed + side_index * 11) % 49
            wrong_id += wrong_id >= target_id
            marker = cv2.aruco.generateImageMarker(dictionary, wrong_id, 96)
            renderer.markers["wrong_id"] = cv2.copyMakeBorder(
                marker, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255,
            )
            cases = boundary_cases
            if side == "top":
                cases += (("centered", "clear", None),)
            for label, scenario, margin in cases:
                index = (SCENARIOS.index(scenario) + 1 - seed) % len(SCENARIOS)
                scene = renderer.frame(seed, index)
                if margin is None:
                    shift = np.array([width, height]) / 2 - scene.corners_px.mean(axis=0)
                else:
                    shift = move_to_boundary(scene, side, margin, width, height)
                corners = scene.corners_px + shift
                if label in ("clear_boundary", "centered") and (
                    np.any(corners < 0) or np.any(corners >= [width, height])
                ):
                    continue
                matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
                image = cv2.warpAffine(
                    scene.image, matrix, (width, height), borderValue=int(np.median(scene.image)),
                )
                yield label, image, corners


def score_synthetic(renderer, first_seed, observers):
    totals = Counter()
    accepts = {name: Counter() for name in observers}
    errors = {name: [] for name in observers}
    for index, (label, image, corners) in enumerate(render_cases(renderer, first_seed)):
        totals[label] += 1
        frame = Frame(1, 0, index, 0, 0, "simulation")
        for name, observer in observers.items():
            result = observer.observe(image, frame)
            if result["valid"]:
                accepts[name][label] += 1
                if label == "clear_boundary":
                    residual = np.asarray(result["corners_px"]) - corners
                    errors[name].append(float(np.linalg.norm(residual, axis=1).max()))
    return {
        "episodes": [first_seed, first_seed + 23],
        "scenarios": {
            label: {"frames": count, "accepted": {name: values[label] for name, values in accepts.items()}}
            for label, count in totals.items()
        },
        "accepted_boundary_max_corner_error_px": {
            name: {f"p{pct}": float(np.percentile(values, pct)) for pct in (50, 95)}
            for name, values in errors.items() if values
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", type=Path, default=[])
    parser.add_argument("--camera", type=Path, default=Path("sim/pad/camera.json"))
    parser.add_argument("--model", type=Path, default=Path("vision/models/uav-corners-gazebo-like.onnx"))
    parser.add_argument("--first-seed", type=int, default=104000)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    camera = json.loads(args.camera.read_text())
    plain = OnnxObserver(camera, args.model)
    plain.detector = PlainDetector(plain.detector.model, plain.marker_id, plain.detector.threshold)
    observers = {"aruco": Observer(camera), "plain": plain, "boundary": OnnxObserver(camera, args.model)}
    report = {
        "synthetic": score_synthetic(Renderer(camera, "gazebo-like"), args.first_seed, observers),
        "archives": [compare(path, observers) for path in args.archive],
    }
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
