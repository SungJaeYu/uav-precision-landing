"""Check synthetic camera effects and their use in mission evidence."""

from dataclasses import make_dataclass
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from camera_weather import apply_camera_weather
from test_mission_perception import load_mission

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "requires OpenCV and NumPy")
class CameraWeatherTest(unittest.TestCase):
    def test_profiles_are_repeatable_and_preserve_source(self):
        rgb = np.random.default_rng(9).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        original = rgb.copy()
        self.assertIs(apply_camera_weather(rgb, "clear", 123), rgb)
        for profile in ("rain", "fog", "lowlight"):
            with self.subTest(profile=profile):
                weather = apply_camera_weather(rgb, profile, 123)
                np.testing.assert_array_equal(weather, apply_camera_weather(rgb, profile, 123))
                self.assertEqual((weather.shape, weather.dtype), (rgb.shape, rgb.dtype))
                self.assertFalse(np.array_equal(weather, rgb))
        np.testing.assert_array_equal(rgb, original)
        with self.assertRaises(ValueError):
            apply_camera_weather(rgb, "hail", 123)

    def test_rain_adds_moving_streaks_and_blurs_detail_behind_lens_droplets(self):
        flat = np.full((480, 640, 3), 128, np.uint8)
        rain = apply_camera_weather(flat, "rain", 0)
        later = apply_camera_weather(flat, "rain", 200_000_000)
        # This crop contains streaks away from the fixed lens droplets.
        streaks = rain[0:90, :, 0]
        self.assertGreater(np.count_nonzero(streaks > 145), 100)
        self.assertFalse(np.array_equal(streaks, later[0:90, :, 0]))

        detail = flat.copy()
        detail[:, ::2] = 45
        detail[:, 1::2] = 185
        rain = apply_camera_weather(detail, "rain", 0)
        droplet = rain[140:159, 138:157, 0].astype(float)
        outside = rain[140:159, 183:202, 0].astype(float)
        self.assertLess(np.abs(np.diff(droplet, axis=1)).mean(),
                        0.6 * np.abs(np.diff(outside, axis=1)).mean())

    def test_fog_reduces_contrast_and_lowlight_reduces_exposure_with_noise(self):
        rgb = np.full((480, 640, 3), 60, np.uint8)
        rgb[:, 320:] = 180
        fog = apply_camera_weather(rgb, "fog", 0)
        self.assertGreater(fog[:, :320].mean(), 60)
        self.assertLess(fog[:, 320:].mean() - fog[:, :320].mean(), 120)
        night = apply_camera_weather(rgb, "lowlight", 0)
        self.assertLess(night.mean(), 0.4 * rgb.mean())
        self.assertGreater(night[:, 320:].std(), 4)
        self.assertFalse(np.array_equal(night, apply_camera_weather(rgb, "lowlight", 1)))

    def test_perception_and_lossless_evidence_use_one_transformed_snapshot(self):
        frame_type = make_dataclass("Frame", [
            "run_id", "epoch", "frame_id", "captured_ns", "received_ns", "clock",
        ])
        with (
            load_mission() as mission,
            TemporaryDirectory() as output,
            patch.multiple(mission, Node=Mock(), Frame=frame_type, np=np, cv2=cv2),
            patch.dict(sys.modules, {"cv2": cv2, "numpy": np}),
        ):
            gazebo = mission.Gazebo(camera_weather="rain")
            gazebo.clock_ns = 203
            raw = np.full((480, 640, 3), (70, 110, 150), np.uint8)
            message = SimpleNamespace(
                width=640, height=480, step=1920, data=raw.tobytes(),
                header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nsec=200)),
            )
            gazebo.on_image(message)

            def transform(image, profile, captured_ns):
                self.assertTrue(gazebo.lock.acquire(blocking=False))
                gazebo.lock.release()
                return apply_camera_weather(image, profile, captured_ns)

            with patch.object(mission, "apply_camera_weather", side_effect=transform) as apply:
                snapshot = gazebo.snapshot()[1]
                self.assertIs(gazebo.snapshot()[1], snapshot)
                apply.assert_called_once()

            expected = apply_camera_weather(raw, "rain", 200)
            frame, _, pixels = snapshot
            self.assertEqual((frame.frame_id, frame.captured_ns, frame.received_ns, frame.epoch),
                             (1, 200, 203, 0))
            self.assertEqual(pixels, expected.tobytes())
            observer = Mock()
            attitude = (0.1, 0.2, 0.3)
            mission.raw_observation(observer, snapshot, attitude)
            observer.observe.assert_called_once_with((pixels, frame, attitude))

            path = Path(output)
            with mission.EvidenceWriter(path, camera_recording="dense") as sink:
                evidence = mission.Evidence(sink, *(StringIO() for _ in range(8)), path,
                                            camera_weather="rain")
                evidence.camera(snapshot, attitude, "guidance")
            self.assertIsNone(sink.error)
            stored = cv2.imread(str(path / "camera" / "0000001.png"))
            np.testing.assert_array_equal(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB), expected)
