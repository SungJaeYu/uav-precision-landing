"""Pair observers on archived Gazebo camera frames without closing the flight loop."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from tools.flight.geometry import camera_pose_ned
from vision.learned_runtime import OnnxObserver
from vision.observation import Frame, Observer


def compare(archive, observers):
    """Replay the saved guidance images using the recorded camera orientation."""
    stats = {name: {"reasons": Counter(), "latency_ns": [], "relative_offset_m": []}
             for name in observers}
    with (archive / "frames.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["phase"] == "guidance"]
    if not rows:
        raise ValueError("archive has no saved guidance frames")
    for index, row in enumerate(rows):
        image = cv2.imread(str(archive / row["path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"cannot read archived frame {row['path']}")
        capture = round(float(row["captured_sim_s"]) * 1e9)
        frame = Frame(1, 0, int(row["frame_id"]), capture, capture, "simulation")
        rotation, origin = camera_pose_ned(*(float(row[key]) for key in (
            "roll_rad", "pitch_rad", "yaw_rad",
        )))
        ordered = list(observers.items())
        shift = index % len(ordered)
        observations = {}
        for name, observer in ordered[shift:] + ordered[:shift]:
            observer.camera_to_ned = np.asarray(rotation)
            observer.camera_origin_ned = np.asarray(origin)
            if index == 0:
                for _ in range(12):
                    observer.observe(image, frame)
            started = perf_counter_ns()
            observation = observer.observe(image, frame)
            stats[name]["latency_ns"].append(perf_counter_ns() - started)
            stats[name]["reasons"][observation["reason"]] += 1
            observations[name] = observation
        reference = observations["aruco"]["offset_ned_m"]
        if reference is not None:
            for name, finding in observations.items():
                if name != "aruco" and finding["offset_ned_m"] is not None:
                    error = np.linalg.norm(np.asarray(finding["offset_ned_m"]) - reference)
                    stats[name]["relative_offset_m"].append(float(error))
    backends = {}
    for name, backend in stats.items():
        elapsed = backend["latency_ns"]
        summary = {
            "reasons": backend["reasons"],
            "p50_ms": float(np.percentile(elapsed, 50) / 1e6),
            "p95_ms": float(np.percentile(elapsed, 95) / 1e6),
        }
        if name != "aruco":
            offsets = backend["relative_offset_m"]
            summary["common_with_aruco"] = len(offsets)
            summary["median_aruco_offset_disagreement_m"] = (
                float(np.median(offsets)) if offsets else None
            )
        backends[name] = summary
    return {
        "source": "offline replay of saved Gazebo guidance camera frames",
        "archive": str(archive),
        "frames": len(rows),
        "backends": backends,
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--camera", type=Path, default=Path("sim/pad/camera.json"))
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    camera = json.loads(args.camera.read_text())
    observers = {"aruco": Observer(camera)}
    for path in args.model:
        if path.stem in observers:
            parser.error(f"duplicate detector name {path.stem}")
        observers[path.stem] = OnnxObserver(camera, path)
    report = compare(args.archive, observers)
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
