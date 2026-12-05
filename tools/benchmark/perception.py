"""Generate and compare paired synthetic stationary-pad camera episodes."""

from collections import Counter
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from vision.learned import CornerNet, LearnedObserver, export_model
from vision.learned_runtime import MAP_SIZE, OnnxObserver, resized_pixels
from vision.observation import Frame, Observer

SCENARIOS = ("clear", "dim", "partial_occlusion", "absent", "wrong_id")
FRAMES_PER_EPISODE = 5


@dataclass(frozen=True)
class SceneFrame:
    image: np.ndarray
    corners_px: np.ndarray
    offset_ned_m: np.ndarray
    present: bool
    scenario: str


def split_seeds(training_count, evaluation_count):
    if min(training_count, evaluation_count) <= 0:
        raise ValueError("episode counts must be positive")
    return (range(10, 10 + training_count),
            range(100_010 + training_count, 100_010 + training_count + evaluation_count))


class Renderer:
    """Make camera images and labels with the same pinhole convention as Observer."""

    def __init__(self, config, scene="original"):
        self.scene = scene
        if np.any(config["distortion"]):
            raise ValueError("the synthetic renderer requires zero lens distortion")
        self.width, self.height = config["image_size"]
        self.observer = Observer(config)
        self.marker_side_m = config["marker_size_m"]
        marker_id = self.observer.marker_id
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        rim = 12 if scene == "gazebo-like" else 24
        self.markers = {
            scenario: cv2.copyMakeBorder(
                cv2.aruco.generateImageMarker(dictionary, identity, 96),
                rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=255,
            )
            for scenario, identity in (("target", marker_id), ("wrong_id", (marker_id + 1) % 50))
        }
        self.marker_coordinates = np.array(
            [[rim, rim], [rim + 95, rim], [rim + 95, rim + 95], [rim, rim + 95]], dtype=np.float32,
        )

    def frame(self, episode, frame_id):
        episode_random = np.random.default_rng(episode)
        rng = np.random.default_rng(np.random.SeedSequence([episode, frame_id]))
        scenario = SCENARIOS[(episode + frame_id - 1) % len(SCENARIOS)]
        gazebo_like = self.scene == "gazebo-like"
        if gazebo_like:
            z = episode_random.uniform(0.78, 3.6)
        else:
            z = episode_random.uniform(1.2, 4.0)
        translation = np.array([
            episode_random.uniform(-0.29, 0.29) * z,
            episode_random.uniform(-0.22, 0.22) * z,
            z,
        ])
        translation[:2] += rng.uniform(-0.025, 0.025, 2)
        rotation = episode_random.uniform([-0.20, -0.20, -0.48], [0.20, 0.20, 0.48])
        if gazebo_like:
            # Vehicle body-aligned camera and pad texture UV orientation in this SITL world.
            rotation[2] -= np.pi / 2
            translation[:2] *= 0.7 if z < 1.2 else 1
        observer = self.observer
        corners, _ = cv2.projectPoints(
            observer.object_points, rotation, translation, observer.camera_matrix,
            observer.distortion,
        )
        corners = corners.reshape(4, 2)
        offset = observer.camera_origin_ned + observer.camera_to_ned @ translation
        brightness = episode_random.uniform(85, 165)
        lowres_background = rng.normal(brightness, 12, (8, 12)).astype(np.float32)
        image = cv2.resize(lowres_background, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if gazebo_like:
            brightness = episode_random.uniform(118, 174)
            image = np.asarray(image * 0.12 + brightness - image.mean() * 0.12, np.float32)
            platform, _ = cv2.projectPoints(
                observer.object_points * 1.1 / self.marker_side_m, rotation, translation,
                observer.camera_matrix, observer.distortion,
            )
            cv2.fillConvexPoly(image, np.rint(platform.reshape(4, 2)).astype(np.int32),
                               brightness + episode_random.uniform(19, 55))

        if scenario != "absent":
            marker = self.markers.get(scenario, self.markers["target"])
            transform = cv2.getPerspectiveTransform(
                self.marker_coordinates, corners.astype(np.float32),
            )
            marker = marker.astype(np.float32)
            if gazebo_like:
                black = rng.uniform(0, 11)
                white = rng.uniform(205, 244)
                marker = marker * ((white - black) / 255) + black
            cv2.warpPerspective(marker, transform,
                                (self.width, self.height), dst=image,
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        if scenario == "partial_occlusion":
            index = rng.integers(0, 4)
            x, y = corners[index].astype(int)
            radius = max(4, int(self.width * rng.uniform(0.012, 0.028)))
            cv2.circle(image, (x, y), radius, brightness, -1)
        if scenario == "dim":
            image = image * 0.30 + 5
        if gazebo_like:
            image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.36, 0.84))
        image += rng.normal(0, 1.4 if gazebo_like else 2.5, image.shape).astype(np.float32)
        return SceneFrame(np.clip(image, 0, 255).astype(np.uint8), corners, offset,
                          scenario not in ("absent", "wrong_id"), scenario)


def train(renderer, episodes, epochs, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = CornerNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    frames = [renderer.frame(episode, index) for episode in episodes
              for index in range(FRAMES_PER_EPISODE)]
    pixels = torch.from_numpy(np.stack([resized_pixels(frame.image) for frame in frames]))
    pixels = pixels[:, None].float().div_(255)
    present = torch.tensor([frame.present for frame in frames], dtype=torch.float32)
    corners = np.stack([frame.corners_px for frame in frames])
    map_corners = np.floor(
        corners * np.array(MAP_SIZE) / [renderer.width, renderer.height],
    ).astype(np.int64)
    map_corners = np.clip(map_corners, [0, 0], np.array(MAP_SIZE) - 1)
    indices = torch.from_numpy(map_corners[:, :, 1] * MAP_SIZE[0] + map_corners[:, :, 0])
    for _ in range(epochs):
        for batch in torch.randperm(len(frames), generator=rng).split(48):
            heatmaps, logits = model(pixels[batch])
            positive = present[batch].bool()
            loss = F.binary_cross_entropy_with_logits(logits, present[batch])
            if positive.any():
                loss += F.cross_entropy(heatmaps[positive].reshape(-1, np.prod(MAP_SIZE)),
                                        indices[batch][positive].flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def _timing(values):
    return {f"p{pct}_ms": float(np.percentile(values, pct) / 1e6) for pct in (50, 95)}


def score(renderer, episodes, observers, budget_ms):
    statistics = {
        name: {"total": [], "stage_ns": {}, "scenarios": {}, "corners": [], "position": [],
               "errors": Counter(), "results": []}
        for name in observers
    }
    warmup_image = renderer.frame(episodes[0], 0).image
    frame_rate = 20
    for backend in observers.values():
        for i in range(12):
            backend.observe(warmup_image, Frame(0, 0, i, 0, 0, "simulation"))

    for sequence, episode in enumerate(episodes):
        for index in range(FRAMES_PER_EPISODE):
            scene = renderer.frame(episode, index)
            identity = sequence * FRAMES_PER_EPISODE + index
            capture_ns = identity * (1_000_000_000 // frame_rate)
            metadata = Frame(0, episode, index, capture_ns, capture_ns, "simulation")
            # Alternate backend order on the exact same frame to reduce measurement order bias.
            ordered = list(observers.items())
            shift = identity % len(ordered)
            for name, observer in ordered[shift:] + ordered[:shift]:
                started = perf_counter_ns()
                result = observer.observe(scene.image, metadata)
                duration = perf_counter_ns() - started
                stats = statistics[name]
                stats["total"].append(duration)
                stats["results"].append(result)
                for stage, elapsed in getattr(observer.detector, "timings_ns", {}).items():
                    stats["stage_ns"].setdefault(stage, []).append(elapsed)
                scenario = stats["scenarios"].setdefault(scene.scenario, Counter())
                scenario["frames"] += 1
                scenario["budget_exceeded"] += duration > budget_ms * 1e6
                if result["valid"] and scene.present:
                    scenario["true_accepted"] += 1
                    position_error = np.linalg.norm(np.asarray(result["offset_ned_m"]) - scene.offset_ned_m)
                    stats["position"].append(float(position_error))
                if result["valid"] and not scene.present:
                    scenario["false_accepted"] += 1
                if scene.present and result["corners_px"] is not None:
                    residual = np.asarray(result["corners_px"]) - scene.corners_px
                    stats["corners"].append(float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
                if not result["valid"]:
                    scenario["rejected"] += 1
                    stats["errors"][result["reason"]] += 1
    return statistics


def summarize(stats):
    scenarios = stats["scenarios"]
    return {
        "frames": len(stats["total"]),
        "rejected": sum(counts["rejected"] for counts in scenarios.values()),
        "budget_exceeded": sum(counts["budget_exceeded"] for counts in scenarios.values()),
        "scenario_counts": scenarios,
        "rejection_reasons": stats["errors"],
        "corner_rmse_median_px": float(np.median(stats["corners"])) if stats["corners"] else None,
        "position_error_median_m": float(np.median(stats["position"])) if stats["position"] else None,
        "observe": _timing(stats["total"]),
        "stages": {stage: _timing(values) for stage, values in stats["stage_ns"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, default=Path("sim/pad/camera.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scene", choices=("original", "gazebo-like"), default="original")
    parser.add_argument("--training-episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--budget-ms", type=float, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    config = json.loads(args.camera.read_text())
    renderer = Renderer(config, args.scene)
    training, evaluation = split_seeds(args.training_episodes, args.eval_episodes)
    if args.epochs <= 0 or args.budget_ms <= 0:
        parser.error("epochs and frame budget must be positive")
    started = perf_counter_ns()
    model = train(renderer, training, args.epochs, args.seed)
    training_duration_s = (perf_counter_ns() - started) / 1e9
    export_model(model, args.checkpoint, config["marker_id"], export_onnx=True)
    results = score(renderer, evaluation, {
        "aruco": Observer(config),
        "learned_eager": LearnedObserver(config, args.checkpoint, args.threshold),
        "learned_onnx_dnn": OnnxObserver(config, args.checkpoint.with_suffix(".onnx"), args.threshold),
    }, args.budget_ms)
    eager, optimized = (results[name]["results"] for name in ("learned_eager", "learned_onnx_dnn"))
    report = {
        "source": "offline synthetic pinhole scenes",
        "scene": args.scene,
        "training_episode_seeds": [training.start, training.stop - 1],
        "evaluation_episode_seeds": [evaluation.start, evaluation.stop - 1],
        "frames_per_episode": FRAMES_PER_EPISODE,
        "epochs": args.epochs, "seed": args.seed, "confidence_threshold": args.threshold,
        "training_duration_s": training_duration_s,
        "host": {"platform": platform.platform(), "torch_threads": 1, "opencv_threads": 1},
        "frame_budget_ms": args.budget_ms,
        "opencv_version": cv2.__version__, "torch_version": torch.__version__,
        "optimized_output_frames_different": sum(a != b for a, b in zip(eager, optimized)),
        "backends": {name: summarize(stats) for name, stats in results.items()},
    }
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
