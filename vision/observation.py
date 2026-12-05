"""Estimate the pad position relative to the vehicle from a calibrated image."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    run_id: int
    epoch: int
    frame_id: int
    captured_ns: int
    received_ns: int
    clock: str


class Observer:
    def __init__(self, config):
        self.marker_id = config["marker_id"]
        self.camera_matrix = np.asarray(config["camera_matrix"], dtype=np.float64)
        self.distortion = np.asarray(config["distortion"], dtype=np.float64)
        self.image_size = tuple(config["image_size"])
        self.camera_to_ned = np.asarray(config["camera_to_ned_rotation"], dtype=np.float64)
        self.camera_origin_ned = np.asarray(config["camera_origin_ned_m"], dtype=np.float64)
        side = float(config["marker_size_m"])
        self.max_reprojection_error = float(config["max_reprojection_rmse_px"])
        self._validate_config(side)

        half = side / 2
        self.object_points = np.array([
            [-half, -half, 0],
            [half, -half, 0],
            [half, half, 0],
            [-half, half, 0],
        ], dtype=np.float64)

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def _validate_config(self, side):
        if not isinstance(self.marker_id, int) or not 0 <= self.marker_id < 50:
            raise ValueError("marker_id must be in DICT_4X4_50")
        if not np.isfinite(side) or side <= 0:
            raise ValueError("marker_size_m must be finite and positive")
        if not np.isfinite(self.max_reprojection_error) or self.max_reprojection_error <= 0:
            raise ValueError("max_reprojection_rmse_px must be finite and positive")
        if len(self.image_size) != 2 or any(
            not isinstance(size, int) or size <= 0 for size in self.image_size
        ):
            raise ValueError("image_size must contain positive width and height")
        if (self.camera_matrix.shape != (3, 3)
                or not np.isfinite(self.camera_matrix).all()
                or np.any(self.camera_matrix.diagonal()[:2] <= 0)
                or not np.allclose(self.camera_matrix[2], [0, 0, 1])):
            raise ValueError("invalid pinhole camera matrix")
        if (self.distortion.ndim != 1 or self.distortion.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(self.distortion).all()):
            raise ValueError("invalid OpenCV distortion vector")
        if (self.camera_to_ned.shape != (3, 3)
                or not np.isfinite(self.camera_to_ned).all()
                or not np.allclose(self.camera_to_ned.T @ self.camera_to_ned,
                                    np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(self.camera_to_ned), 1)):
            raise ValueError("camera_to_ned_rotation must be a proper rotation matrix")
        if (self.camera_origin_ned.shape != (3,)
                or not np.isfinite(self.camera_origin_ned).all()):
            raise ValueError("camera_origin_ned_m must be a finite NED vector")

    def observe(self, image, frame):
        """Process an 8-bit grayscale or BGR frame with its original metadata."""
        result = {
            "frame": asdict(frame),
            "valid": False,
            "reason": None,
            "marker_id": self.marker_id,
            "corners_px": None,
            "reprojection_rmse_px": None,
            "offset_ned_m": None,
        }
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.shape[:2][::-1] != self.image_size
                or (image.ndim != 2 and image.shape[2:] != (3,))):
            return dict(result, reason="invalid_image")
        detected_corners, ids, _ = self.detector.detectMarkers(image)
        if ids is None:
            return dict(result, reason="no_marker")
        targets = np.flatnonzero(ids.ravel() == self.marker_id)
        if targets.size == 0:
            return dict(result, reason="wrong_marker_id")
        if targets.size > 1:
            return dict(result, reason="ambiguous_marker")

        corners = detected_corners[targets[0]].reshape(4, 2).astype(np.float64)
        if not np.isfinite(corners).all():
            return dict(result, reason="invalid_corners")
        result["corners_px"] = corners.tolist()
        ok, rotation, translation = cv2.solvePnP(
            self.object_points, corners, self.camera_matrix, self.distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            return dict(result, reason="pose_unavailable")
        marker_to_camera, _ = cv2.Rodrigues(rotation)
        camera_points = self.object_points @ marker_to_camera.T + translation.ravel()
        if not np.isfinite(camera_points).all():
            return dict(result, reason="pose_unavailable")
        if np.any(camera_points[:, 2] <= 0):
            return dict(result, reason="nonpositive_depth")
        projected, _ = cv2.projectPoints(self.object_points, rotation, translation,
                                         self.camera_matrix, self.distortion)
        residual = projected.reshape(4, 2) - corners
        error = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if not np.isfinite(error):
            return dict(result, reason="pose_unavailable")
        result["reprojection_rmse_px"] = error
        if error > self.max_reprojection_error:
            return dict(result, reason="reprojection_error")

        offset = self.camera_origin_ned + self.camera_to_ned @ translation.ravel()
        if not np.isfinite(offset).all():
            return dict(result, reason="pose_unavailable")
        return dict(result, valid=True, reason="detected", offset_ned_m=offset.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--frame-id", type=int, required=True)
    parser.add_argument("--captured-ns", type=int, required=True)
    parser.add_argument("--received-ns", type=int, required=True)
    parser.add_argument("--clock", choices=("simulation", "monotonic"), required=True)
    args = parser.parse_args()
    if min(args.run_id, args.epoch, args.frame_id, args.captured_ns) < 0:
        parser.error("frame identifiers and timestamps must be nonnegative")
    if args.received_ns < args.captured_ns:
        parser.error("received timestamp precedes capture on the selected clock")
    try:
        observer = Observer(json.loads(args.config.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error(f"could not read image: {args.image}")
    frame = Frame(args.run_id, args.epoch, args.frame_id, args.captured_ns,
                  args.received_ns, args.clock)
    print(json.dumps(observer.observe(image, frame), allow_nan=False))


if __name__ == "__main__":
    main()
