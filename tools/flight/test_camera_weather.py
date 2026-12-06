"""Check synthetic camera effects and their use in mission evidence."""

from dataclasses import make_dataclass
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import camera_weather
from camera_weather import apply_camera_vibration, apply_camera_weather, apply_rain_lens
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
        for profile in ("rain", "fog", "lowlight", "snow"):
            with self.subTest(profile=profile):
                weather = apply_camera_weather(rgb, profile, 123)
                np.testing.assert_array_equal(weather, apply_camera_weather(rgb, profile, 123))
                self.assertEqual((weather.shape, weather.dtype), (rgb.shape, rgb.dtype))
                self.assertFalse(np.array_equal(weather, rgb))
        np.testing.assert_array_equal(rgb, original)
        with self.assertRaises(ValueError):
            apply_camera_weather(rgb, "hail", 123)

    def test_snow_moves_continuously_and_changes_with_camera_pose(self):
        flat = np.full((480, 640, 3), 95, np.uint8)
        snow = apply_camera_weather(flat, "snow", 0)
        nearby = apply_camera_weather(flat, "snow", 1_000_000)
        later = apply_camera_weather(flat, "snow", 300_000_000)
        np.testing.assert_array_equal(
            flat, apply_camera_weather(flat, "snow", 0, rain_view=None),
        )
        self.assertGreater(np.count_nonzero(snow != flat), 0)
        self.assertLess(np.count_nonzero(snow != nearby), np.count_nonzero(snow != later))
        diagonal = 2**-0.5
        tilted = camera_weather.RainView(
            (0, 0, 2.8), ((1, 0, 0), (0, -diagonal, diagonal), (0, -diagonal, -diagonal)),
            600, 600, 320, 240,
        )
        self.assertFalse(np.array_equal(snow, apply_camera_weather(flat, "snow", 0, rain_view=tilted)))

    def test_microvibration_blurs_only_when_enabled_and_moves_continuously(self):
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, 320:] = 255
        self.assertIs(apply_camera_vibration(rgb, "off", 0), rgb)
        shaken = apply_camera_vibration(rgb, "micro", 0)
        np.testing.assert_array_equal(shaken, apply_camera_vibration(rgb, "micro", 0))
        with patch.object(camera_weather, "_VIBRATION_SAMPLE_COUNT", 1):
            instantaneous = apply_camera_vibration(rgb, "micro", 0)
        self.assertGreater(np.count_nonzero((shaken > 0) & (shaken < 255)),
                           np.count_nonzero((instantaneous > 0) & (instantaneous < 255)))
        np.testing.assert_array_equal(shaken[:, :310], rgb[:, :310])
        np.testing.assert_array_equal(shaken[:, 330:], rgb[:, 330:])
        near = apply_camera_vibration(rgb, "micro", 100_000)
        later = apply_camera_vibration(rgb, "micro", 10_000_000)
        near_distance = np.abs(near.astype(np.int16) - shaken).sum()
        later_distance = np.abs(later.astype(np.int16) - shaken).sum()
        self.assertLess(near_distance, later_distance)

    def test_seeded_atmospheric_streaks_move_over_time(self):
        flat = np.full((480, 640, 3), 128, np.uint8)
        rain = apply_camera_weather(flat, "rain", 0, wet_lens=False)
        later = apply_camera_weather(flat, "rain", 200_000_000, wet_lens=False)
        self.assertGreater(np.count_nonzero(rain[:, :, 0] > 145), 100)
        self.assertFalse(np.array_equal(rain, later))

    def test_lens_droplets_blur_detail(self):
        detail = np.empty((480, 640, 3), dtype=np.uint8)
        detail[:, ::2] = 45
        detail[:, 1::2] = 185
        rain = apply_camera_weather(detail, "rain", 0, rain_view=None)
        droplet = rain[140:159, 138:157, 0].astype(float)
        outside = rain[140:159, 183:202, 0].astype(float)
        self.assertLess(np.abs(np.diff(droplet, axis=1)).mean(),
                        0.6 * np.abs(np.diff(outside, axis=1)).mean())

    def test_gravity_streaks_converge_toward_the_principal_point(self):
        view = camera_weather.RainView(
            (0, 0, 3), ((1, 0, 0), (0, -1, 0), (0, 0, -1)), 100, 100, 40, 30,
        )
        top = np.array([[0.4, -0.2, 2], [-0.4, -0.2, 2], [-0.4, 0.2, 2],
                        [0.4, 0.2, 2], [0.001, 0.001, 2]])
        bottom = top.copy()
        bottom[:, 2] = 1
        starts, ends, _ = camera_weather._project_rain_segments(top, bottom, view)
        np.testing.assert_allclose(starts[:4], [[80, 50], [0, 50], [0, 10], [80, 10]])
        np.testing.assert_allclose(ends[:4], [[60, 40], [20, 40], [20, 20], [60, 20]])
        self.assertLess(np.linalg.norm(starts[4] - ends[4]), 0.1)

    def test_oblique_camera_projects_gravity_using_its_optical_axes(self):
        diagonal = 2**-0.5
        view = camera_weather.RainView(
            (2, 1, 3),
            ((1, 0, 0), (0, -diagonal, diagonal), (0, -diagonal, -diagonal)),
            100, 100, 40, 30,
        )
        starts, ends, _ = camera_weather._project_rain_segments(
            np.array([[2, 2, 2]]), np.array([[2, 2, 1]]), view,
        )
        np.testing.assert_allclose(starts, [[40, 30]])
        np.testing.assert_allclose(ends, [[40, 30 + 100 / 3]])

    def test_ground_and_depth_reject_invalid_streaks(self):
        view = camera_weather.RainView(
            (0, 0, 3), ((1, 0, 0), (0, -1, 0), (0, 0, -1)), 100, 100, 40, 30,
        )
        starts, ends, _ = camera_weather._project_rain_segments(
            np.array([[0, 0, 2], [0, 0, 0.03], [0, 0, 2.99]]),
            np.array([[0, 0, 1], [0, 0, 0.01], [0, 0, 2.98]]),
            view,
        )
        self.assertEqual(starts.shape, (1, 2))
        self.assertEqual(ends.shape, (1, 2))

    def test_explicitly_unavailable_pose_keeps_only_fixed_lens_droplets(self):
        rgb = np.full((480, 640, 3), 128, np.uint8)
        lens = apply_camera_weather(rgb, "rain", 0, rain_view=None)
        later = apply_camera_weather(rgb, "rain", 200_000_000, rain_view=None)
        np.testing.assert_array_equal(lens, later)
        self.assertFalse(np.array_equal(lens, rgb))
        self.assertFalse(np.array_equal(lens, apply_camera_weather(rgb, "rain", 0)))
        np.testing.assert_array_equal(
            rgb, apply_camera_weather(rgb, "rain", 0, rain_view=None, wet_lens=False),
        )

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

            def transform(image, profile, captured_ns, *, rain_view, wet_lens):
                self.assertTrue(gazebo.lock.acquire(blocking=False))
                gazebo.lock.release()
                self.assertIsNone(rain_view)
                return apply_camera_weather(image, profile, captured_ns, rain_view=rain_view,
                                            wet_lens=wet_lens)

            with patch.object(mission, "apply_camera_weather", side_effect=transform) as apply:
                snapshot = gazebo.snapshot()[1]
                self.assertIs(gazebo.snapshot()[1], snapshot)
                apply.assert_called_once()

            expected = apply_camera_weather(raw, "rain", 200, rain_view=None)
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

    def test_wet_lens_remains_fixed_with_vibration_when_scene_is_uniform(self):
        raw = np.full((480, 640, 3), 100, np.uint8)
        lens = apply_camera_weather(raw, "rain", 0, rain_view=None)
        for captured_ns in (0, 10_000_000, 20_000_000):
            moved_scene = apply_camera_vibration(raw, "micro", captured_ns)
            np.testing.assert_array_equal(apply_rain_lens(moved_scene), lens)
        self.assertFalse(np.array_equal(apply_camera_vibration(lens, "micro", 0), lens))

    def test_airborne_weather_and_microvibration_share_detector_and_png_input(self):
        for profile in ("rain", "snow"):
            with self.subTest(profile=profile):
                self.check_weather_and_vibration_pipeline(profile)

    def check_weather_and_vibration_pipeline(self, profile):
        frame_type = make_dataclass("Frame", [
            "run_id", "epoch", "frame_id", "captured_ns", "received_ns", "clock",
        ])
        with (
            load_mission() as mission,
            TemporaryDirectory() as output,
            patch.multiple(mission, Node=Mock(), Frame=frame_type, np=np, cv2=cv2),
            patch.dict(sys.modules, {"cv2": cv2, "numpy": np}),
        ):
            gazebo = mission.Gazebo(camera_weather=profile, camera_vibration="micro")
            header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nsec=200_000_000))
            gazebo.on_poses(SimpleNamespace(header=header, pose=[
                SimpleNamespace(name=mission.VEHICLE, position=SimpleNamespace(x=1., y=2., z=3.),
                                orientation=SimpleNamespace(x=0., y=0., z=0., w=1.)),
            ]))
            gazebo.clock_ns = 203_000_000
            raw = np.full((480, 640, 3), 100, np.uint8)
            raw[:, 320:] = 180
            gazebo.on_image(SimpleNamespace(width=640, height=480, step=1920,
                                            data=raw.tobytes(), header=header))
            with patch.object(mission, "apply_camera_weather", wraps=apply_camera_weather) as effect:
                snapshot = gazebo.snapshot()[1]
                self.assertIs(gazebo.snapshot()[1], snapshot)
                effect.assert_called_once()
            view = effect.call_args.kwargs["rain_view"]
            self.assertIsNotNone(view)
            expected = apply_camera_vibration(
                apply_camera_weather(raw, profile, 200_000_000, rain_view=view, wet_lens=False),
                "micro", 200_000_000,
            )
            if profile == "rain":
                self.assertFalse(effect.call_args.kwargs["wet_lens"])
                expected = apply_rain_lens(expected)
                lens_moved_with_scene = apply_camera_vibration(
                    apply_camera_weather(raw, "rain", 200_000_000, rain_view=view),
                    "micro", 200_000_000,
                )
                self.assertFalse(np.array_equal(expected, lens_moved_with_scene))
                self.assertEqual(gazebo.weather_metadata()["effect_order"],
                                 ["airborne rain", "vibration", "lens droplets"])
            frame, _, pixels = snapshot
            self.assertEqual(pixels, expected.tobytes())
            observer = Mock()
            attitude = (0.1, 0.2, 0.3)
            mission.raw_observation(observer, snapshot, attitude)
            observer.observe.assert_called_once_with((pixels, frame, attitude))
            directory = Path(output)
            with mission.EvidenceWriter(directory, camera_recording="dense") as sink:
                evidence = mission.Evidence(sink, *(StringIO() for _ in range(8)), directory,
                                            camera_weather=profile, camera_vibration="micro")
                evidence.camera(snapshot, attitude, "guidance")
            self.assertIsNone(sink.error)
            stored = cv2.imread(str(directory / "camera" / "0000001.png"))
            np.testing.assert_array_equal(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB), expected)
