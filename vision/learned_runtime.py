"""OpenCV-only inference for a learned stationary-pad corner model."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from vision.observation import Observer

INPUT_SIZE = (112, 84)
MAP_SIZE = (56, 42)


class OpenCVDNN:
    def __init__(self, path, expected_digest):
        if sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ValueError("ONNX weights do not match the checkpoint")
        self.network = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, pixels):
        self.network.setInput(pixels)
        return self.network.forward(["corners", "presence"])



def grayscale(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resized_pixels(image):
    return cv2.resize(grayscale(image), INPUT_SIZE, interpolation=cv2.INTER_AREA)


class LearnedDetector:
    """Match the ArUco detector interface so Observer uses identical pose gates."""

    def __init__(self, model, marker_id, threshold):
        if not 0 < threshold <= 1:
            raise ValueError("confidence threshold must be in (0, 1]")
        self.model = model
        self.marker_id = marker_id
        self.threshold = threshold
        self.timings_ns = {}
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.marker_cells = cv2.aruco.generateImageMarker(dictionary, marker_id, 6) != 0

    def predict(self, image):
        """Return ordered source-image corners when accepted, and model confidence."""
        started = perf_counter_ns()
        gray = grayscale(image)
        pixels = resized_pixels(gray)[None, None].astype(np.float32) / 255
        preprocessed = perf_counter_ns()
        heatmaps, logit = self.model(pixels)
        inferred = perf_counter_ns()
        value = logit.item()
        confidence = float("nan")
        if np.isfinite(value):
            confidence = float(1 / (1 + np.exp(-np.clip(value, -80, 80))))
        corners = None
        if confidence >= self.threshold and np.isfinite(heatmaps).all():
            peak = heatmaps.reshape(4, -1).argmax(axis=1)
            height, width = gray.shape
            corners = np.column_stack((
                ((peak % MAP_SIZE[0]) + 0.5) * width / MAP_SIZE[0] - 0.5,
                ((peak // MAP_SIZE[0]) + 0.5) * height / MAP_SIZE[1] - 0.5,
            )).astype(np.float32)
            scale = width / MAP_SIZE[0]
            window = min(12, max(3, int(scale)))
            if (corners.min() >= window + 1
                    and np.all(corners < np.array([width, height]) - window - 1)):
                cv2.cornerSubPix(
                    gray, corners, (window, window), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.02),
                )
            if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) <= 0:
                corners = None
        finished = perf_counter_ns()
        self.timings_ns = {
            "preprocess": preprocessed - started, "forward": inferred - preprocessed,
            "decode_and_refine": finished - inferred,
        }
        return corners, confidence

    def detectMarkers(self, image):
        corners, _ = self.predict(image)
        height, width = image.shape[:2]
        padding = np.rint(np.array([width, height]) * 0.175).astype(int)
        self.timings_ns["boundary_primary_verification"] = 0
        if corners is not None and self._near_boundary(corners, width, height, padding):
            started = perf_counter_ns()
            if not self._matches_marker(grayscale(image), corners):
                corners = None
            self.timings_ns["boundary_primary_verification"] = perf_counter_ns() - started
        if corners is None:
            timings = self.timings_ns
            started = perf_counter_ns()
            corners = self._recover_boundary_corners(grayscale(image), padding)
            recovery_ns = perf_counter_ns() - started
            retry_timings = self.timings_ns
            self.timings_ns = {
                stage: elapsed + retry_timings.get(stage, 0) for stage, elapsed in timings.items()
            }
            self.timings_ns["boundary_recovery_overhead"] = recovery_ns - sum(retry_timings.values())
        else:
            self.timings_ns["boundary_recovery_overhead"] = 0
        if corners is None:
            return (), None, ()
        return (corners.reshape(1, 4, 2),), np.array([[self.marker_id]], dtype=np.int32), ()

    def _recover_boundary_corners(self, gray, padding):
        height, width = gray.shape
        pad_x, pad_y = padding
        padded = cv2.copyMakeBorder(
            gray, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT,
            value=int(np.median(gray)),
        )
        corners, _ = self.predict(padded)
        if corners is None:
            return None

        corners -= padding.astype(np.float32)
        if self._near_boundary(corners, width, height, padding) and self._matches_marker(gray, corners):
            return corners
        return None

    @staticmethod
    def _near_boundary(corners, width, height, padding):
        image_max = np.array([width - 1, height - 1])
        return np.any(np.minimum(corners, image_max - corners) < padding)

    def _matches_marker(self, gray, corners):
        # Check the marker and its quiet zone using only pixels in the original image.
        square = np.float32([[4, 4], [63, 4], [63, 63], [4, 63]])
        exterior = np.float32([[[0, 0], [67, 0], [67, 67], [0, 67]]])
        inverse = cv2.getPerspectiveTransform(square, corners)
        outer_corners = cv2.perspectiveTransform(exterior, inverse)
        height, width = gray.shape
        if np.any(outer_corners < 0) or np.any(outer_corners > [width - 1, height - 1]):
            return False
        patch = cv2.warpPerspective(gray, inverse, (68, 68), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        threshold, binary = cv2.threshold(patch[4:64, 4:64], 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        cells = binary.reshape(6, 10, 6, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3)) > 0.5
        if not np.array_equal(cells, self.marker_cells):
            return False
        quiet_zone = (patch[:3, 9:59], patch[-3:, 9:59], patch[9:59, :3], patch[9:59, -3:])
        return all(np.mean(side > threshold) >= 0.8 for side in quiet_zone)


class OnnxObserver(Observer):
    """Load the ONNX model and its sibling JSON manifest using only OpenCV and NumPy."""

    def __init__(self, config, model_path, confidence_threshold=0.5):
        super().__init__(config)
        model_path = Path(model_path)
        metadata = json.loads(model_path.with_suffix(".json").read_text())
        if metadata["schema"] != 1 or metadata["marker_id"] != self.marker_id:
            raise ValueError("ONNX manifest schema or marker ID does not match configuration")
        model = OpenCVDNN(model_path, metadata["onnx_sha256"])
        self.detector = LearnedDetector(model, self.marker_id, confidence_threshold)
