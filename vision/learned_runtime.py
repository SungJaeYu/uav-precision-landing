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
        if corners is None:
            return (), None, ()
        return (corners.reshape(1, 4, 2),), np.array([[self.marker_id]], dtype=np.int32), ()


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
