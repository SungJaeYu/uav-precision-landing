import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np

from vision import observation

ROOT = Path(__file__).resolve().parents[1]
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def render(center=(320, 240), rotation=0, marker_id=7, distorted=False):
    marker = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, 120)
    marker = np.rot90(marker, rotation).copy()
    if distorted:
        original = np.float32([[0, 0], [119, 0], [119, 119], [0, 119]])
        warped = np.float32([[260, 180], [379, 180], [398, 338], [260, 299]])
        homography = cv2.getPerspectiveTransform(original, warped)
        return cv2.warpPerspective(marker, homography, (640, 480), borderValue=255)

    image = np.full((480, 640), 255, dtype=np.uint8)
    x, y = center
    image[y - 60:y + 60, x - 60:x + 60] = marker
    return image


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "sim/pad/camera.json").read_text())
        self.frame = observation.Frame(12, 2, 44, 1000, 1050, "simulation")

    def observe(self, image):
        return observation.Observer(self.config).observe(image, self.frame)

    def test_metric_offsets_at_center_and_in_all_four_directions(self):
        cases = [
            ((320, 240), (0, 0, 2)),
            ((380, 240), (0, 0.2, 2)),
            ((260, 240), (0, -0.2, 2)),
            ((320, 180), (0.2, 0, 2)),
            ((320, 300), (-0.2, 0, 2)),
        ]
        for center, expected in cases:
            with self.subTest(center=center):
                result = self.observe(render(center))
                self.assertTrue(result["valid"], result)
                np.testing.assert_allclose(result["offset_ned_m"], expected, atol=0.02)

    def test_rotated_marker_keeps_its_own_corner_order(self):
        result = self.observe(render((380, 180), rotation=1))
        self.assertTrue(result["valid"], result)
        np.testing.assert_allclose(result["offset_ned_m"], [0.2, 0.2, 2], atol=0.02)
        np.testing.assert_allclose(result["corners_px"],
                                   [[320, 239], [320, 120], [439, 120], [439, 239]],
                                   atol=1)

    def test_camera_origin_translation_and_attitude_are_applied(self):
        self.config["camera_to_ned_rotation"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.config["camera_origin_ned_m"] = [0.1, -0.4, 0.25]
        result = self.observe(render((380, 180)))
        self.assertTrue(result["valid"], result)
        np.testing.assert_allclose(result["offset_ned_m"], [0.3, -0.6, 2.25], atol=0.02)

    def test_unusable_pixels_invalidate_observation(self):
        for image in (np.zeros((480, 640), dtype=np.float32),
                      np.zeros((480, 640, 2), dtype=np.uint8)):
            with self.subTest(dtype=image.dtype, shape=image.shape):
                result = self.observe(image)
                self.assertEqual(result["reason"], "invalid_image")
                self.assertFalse(result["valid"])

    def test_blank_frame_invalidates_observation(self):
        result = self.observe(np.full((480, 640), 255, dtype=np.uint8))
        self.assertEqual(result["reason"], "no_marker")
        self.assertFalse(result["valid"])
        self.assertIsNone(result["offset_ned_m"])

    def test_wrong_marker_id_invalidates_observation(self):
        result = self.observe(render(marker_id=8))
        self.assertEqual(result["reason"], "wrong_marker_id")
        self.assertFalse(result["valid"])

    def test_duplicate_target_is_ambiguous(self):
        combined = np.minimum(render(center=(160, 240)), render(center=(480, 240)))
        result = self.observe(combined)
        self.assertEqual(result["reason"], "ambiguous_marker")
        self.assertFalse(result["valid"])

    def test_inconsistent_projection_is_rejected(self):
        result = self.observe(render(distorted=True))
        self.assertEqual(result["reason"], "reprojection_error")
        self.assertFalse(result["valid"])
        self.assertGreater(result["reprojection_rmse_px"], 2.0)

    def test_capture_metadata_is_preserved(self):
        result = self.observe(render())
        self.assertEqual(result["frame"], {
            "run_id": 12, "epoch": 2, "frame_id": 44, "captured_ns": 1000,
            "received_ns": 1050, "clock": "simulation"
        })

    def test_cli_uses_supplied_capture_time(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "frame.png"
            self.assertTrue(cv2.imwrite(str(image_path), render()))
            process = subprocess.run(
                [sys.executable, "-B", "-m", "vision.observation", str(image_path),
                 "--config", str(ROOT / "sim/pad/camera.json"), "--run-id", "12",
                 "--epoch", "2", "--frame-id", "44", "--captured-ns", "1000",
                 "--received-ns", "1050", "--clock", "simulation"],
                cwd=ROOT, capture_output=True, text=True, check=True
            )
        result = json.loads(process.stdout)
        self.assertEqual(result["frame"]["captured_ns"], 1000)
        self.assertTrue(result["valid"])

    def test_world_calibration_matches_detector_config(self):
        directory = ROOT / "sim/pad"
        world = ElementTree.parse(directory / "observation.sdf")
        camera = world.find(".//sensor/camera")
        self.assertEqual([int(camera.findtext(f"image/{axis}"))
                          for axis in ("width", "height")], self.config["image_size"])
        matrix = self.config["camera_matrix"]
        for name, expected in (
            ("fx", matrix[0][0]), ("fy", matrix[1][1]),
            ("cx", matrix[0][2]), ("cy", matrix[1][2]),
        ):
            self.assertEqual(float(camera.findtext(f"lens/intrinsics/{name}")), expected)

    def test_pad_geometry_and_texture_agree_on_marker_size(self):
        directory = ROOT / "sim/pad"
        model = ElementTree.parse(directory / "landing_pad/model.sdf")
        mesh_uri = model.findtext(".//mesh/uri")
        self.assertTrue(mesh_uri.startswith("model://"))
        mesh_path = directory / mesh_uri.removeprefix("model://")
        coordinates = np.array([list(map(float, line.split()[1:]))
                                for line in mesh_path.read_text().splitlines()
                                if line.startswith("v ")])
        sides = np.ptp(coordinates, axis=0)[:2]
        np.testing.assert_allclose(sides * (600 / 720),
                                   [self.config["marker_size_m"]] * 2, atol=1e-6)

    def test_pad_texture_has_physical_marker_fraction_and_white_margin(self):
        path = ROOT / "sim/pad/landing_pad/materials/aruco.png"
        self.assertTrue(path.is_file())
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(image.shape, (720, 720))
        self.assertTrue(np.all(image[:60] == 255))
        corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        np.testing.assert_allclose(corners[0].reshape(4, 2),
                                   [[60, 60], [659, 60], [659, 659], [60, 659]],
                                   atol=1)

    def test_light_snow_covers_black_marker_pixels_and_preserves_detection(self):
        materials = ROOT / "sim/pad/landing_pad/materials"
        marker = cv2.imread(str(materials / "aruco.png"), cv2.IMREAD_GRAYSCALE)
        cover = cv2.imread(str(materials / "cover_snow-light.png"), cv2.IMREAD_GRAYSCALE)
        side = 480
        inset = (cover.shape[0] - side) // 2
        original = cv2.resize(marker, (side, side), interpolation=cv2.INTER_NEAREST)
        covered = cover[inset:inset + side, inset:inset + side]
        self.assertGreater(np.count_nonzero((original == 0) & (covered > 200)), 1000)

        detector = cv2.aruco.ArucoDetector(DICTIONARY)
        for side in (1100, 550, 220, 110, 55):
            with self.subTest(pad_width_px=side):
                overhead = cv2.resize(cover, (side, side), interpolation=cv2.INTER_AREA)
                _, ids, _ = detector.detectMarkers(overhead)
                self.assertIsNotNone(ids)
                self.assertEqual(ids.ravel().tolist(), [self.config["marker_id"]])


if __name__ == "__main__":
    unittest.main()
