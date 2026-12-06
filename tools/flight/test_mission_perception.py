"""Exercise the normal mission entry point without the SITL transport bindings."""

from contextlib import contextmanager, nullcontext
import csv
from dataclasses import make_dataclass
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from perception_worker import PerceptionWorker


def unavailable_detector(*_):
    raise AssertionError("mission initialized an inline detector")


@contextmanager
def load_mission():
    # The host suite runs without Gazebo, pymavlink or OpenCV.
    modules = {}
    for name, attributes in {
        "cv2": {"setNumThreads": lambda _: None},
        "numpy": {},
        "gz.msgs10.clock_pb2": {"Clock": object},
        "gz.msgs10.contacts_pb2": {"Contacts": object},
        "gz.msgs10.image_pb2": {"Image": object},
        "gz.msgs10.pose_v_pb2": {"Pose_V": object},
        "gz.transport13": {"Node": object},
        "vehicle": {"Vehicle": lambda: SimpleNamespace(armed=False, setpoint=Mock())},
        "vision.observation": {"Frame": object, "Observer": unavailable_detector},
        "vision.learned_runtime": {"OnnxObserver": unavailable_detector},
    }.items():
        modules[name] = ModuleType(name)
        vars(modules[name]).update(attributes)
    spec = spec_from_file_location("mission", Path(__file__).with_name("mission.py"))
    mission = module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(mission)
        yield mission


class MissionPerceptionTest(unittest.TestCase):
    def test_both_normal_detectors_use_bounded_same_request_perception(self):
        for detector, model in (("classical", None), ("learned", Path("model.onnx"))):
            with (
                self.subTest(detector=detector),
                TemporaryDirectory() as output,
                load_mission() as mission,
            ):
                args = ["mission", "--out", output, "--decision", "decision",
                        "--detector", detector]
                record_pad_truth = model is not None
                if model:
                    args.extend(["--model", str(model), "--execution-lease-s", "5.0",
                                 "--decision-timeout-s", "1.0", "--camera-recording", "dense",
                                 "--camera-weather", "snow", "--camera-vibration", "micro",
                                 "--record-pad-truth"])
                camera_weather = "snow" if model else "clear"
                camera_vibration = "micro" if model else "off"
                execution_lease_s, decision_timeout_s = (5.0, 1.0) if model else (0.2, 0.1)
                latest = {"valid": True}
                requests = Mock()
                results = Mock()
                results.get.side_effect = [(0, {"valid": False}), (1, latest), Empty]
                starts = Mock()

                def start(worker):
                    starts(worker.factory, worker.arguments[-1])
                    worker.started = Mock()
                    worker.started.wait.return_value = True
                    worker.process = Mock()
                    worker.process.is_alive.return_value = True
                    worker.requests = requests
                    worker.results = results

                def run(_gazebo, _vehicle, observer, _bridge, watchdog, *_, **options):
                    self.assertEqual(options["approach_offset_ne_m"], (0, 0))
                    self.assertEqual(options["takeoff_height_m"], 2.8)
                    self.assertEqual(options["record_pad_truth"], record_pad_truth)
                    self.assertEqual(watchdog.lease_s, execution_lease_s)
                    pixels = bytes(640 * 480 * 3)
                    message = SimpleNamespace(width=640, height=480, step=1920, data=pixels)
                    attitude = (0.0, 0.1, 0.2)
                    frame, next_frame = object(), object()
                    self.assertEqual(mission.raw_observation(
                        observer, (frame, 1.0, message), attitude), (latest, 1.0))
                    self.assertEqual(mission.raw_observation(
                        observer, (next_frame, 1.1, message), attitude), (None, 1.1))
                    self.assertEqual(requests.put_nowait.call_args_list, [
                        call((1, (pixels, frame, attitude))),
                        call((2, (pixels, next_frame, attitude))),
                    ])
                    self.assertEqual(results.get.call_count, 3)
                    for wait in results.get.call_args_list:
                        self.assertAlmostEqual(wait.kwargs["timeout"], 0.04)

                def start_gazebo(**options):
                    gazebo = gazebo_type(**options)
                    gazebo.camera_counts = Mock(return_value=(12, 10))
                    return gazebo

                gazebo_type = mission.Gazebo
                with (
                    patch.object(sys, "argv", args),
                    patch.object(mission, "Node"),
                    patch.object(PerceptionWorker, "_start", start),
                    patch.object(PerceptionWorker, "_close"),
                    patch("perception_worker.time", SimpleNamespace(monotonic=lambda: 0.0)),
                    patch.object(mission, "Gazebo", side_effect=start_gazebo) as gazebo,
                    patch.object(mission, "DecisionBridge", return_value=nullcontext()) as bridge,
                    patch.object(mission, "run", side_effect=run) as run_mission,
                ):
                    mission.main()

                starts.assert_called_once_with(mission.create_detector, model)
                bridge.assert_called_once_with(Path("decision").resolve(), timeout=decision_timeout_s)
                run_mission.assert_called_once()
                config = json.loads((mission.ROOT / "sim/pad/camera.json").read_text())
                gazebo.assert_called_once_with(camera_weather=camera_weather, camera_config=config,
                                               camera_vibration=camera_vibration,
                                               record_pad_truth=record_pad_truth)
                weather = json.loads((Path(output) / "camera-weather.json").read_text())
                self.assertEqual(weather["profile"], camera_weather)
                self.assertEqual(weather["version"], mission.CAMERA_WEATHER_VERSION)
                if model:
                    self.assertEqual(weather["effect_order"], ["weather", "vibration"])
                    self.assertEqual(weather["vibration"]["profile"], "micro")
                    self.assertEqual(weather["missing_pose"], "omit airborne snow")
                else:
                    self.assertEqual(set(weather), {"profile", "version"})
                capture = json.loads((Path(output) / "capture.json").read_text())
                self.assertTrue(capture["complete"])
                self.assertEqual(capture["camera_recording"], "dense" if model else "sampled")
                self.assertEqual(capture["camera_callback_advances"], 12)
                self.assertEqual(capture["camera_snapshot_frames"], 10)
                pad_truth = Path(output) / "pad_truth.csv"
                if record_pad_truth:
                    self.assertEqual(pad_truth.read_text(), "sim_time_s,x_m,y_m,z_m\n")
                else:
                    self.assertFalse(pad_truth.exists())


class MissionTruthRecordingTest(unittest.TestCase):
    def test_vehicle_and_pad_poses_are_written_to_separate_truth_csvs(self):
        with load_mission() as mission, TemporaryDirectory() as output:
            directory = Path(output)
            with patch.object(mission, "Node"):
                gazebo = mission.Gazebo(record_pad_truth=True)
            stamp = SimpleNamespace(sec=2, nsec=250_000_000)
            gazebo.on_clock(SimpleNamespace(sim=stamp))
            gazebo.on_poses(SimpleNamespace(header=SimpleNamespace(stamp=stamp), pose=[
                SimpleNamespace(
                    name=mission.VEHICLE,
                    position=SimpleNamespace(x=1.0, y=-2.0, z=3.0),
                    orientation=SimpleNamespace(x=0.1, y=-0.2, z=0.3, w=-0.9273618495495703),
                ),
                SimpleNamespace(
                    name=mission.PAD_MODEL, position=SimpleNamespace(x=4.0, y=5.0, z=0.009),
                ),
            ]))
            gazebo.on_poses(SimpleNamespace(header=SimpleNamespace(stamp=stamp), pose=[
                SimpleNamespace(
                    name=mission.PAD_MODEL, position=SimpleNamespace(x=6.0, y=5.0, z=0.009),
                ),
            ]))
            vehicle = SimpleNamespace(landed=None, received={}, poll=lambda *_: False)
            watchdog = SimpleNamespace(clock_updated=lambda: None, expirations=Queue())

            def advance_clock(_):
                gazebo.on_clock(SimpleNamespace(sim=SimpleNamespace(sec=3, nsec=0)))

            truth_path = directory / "truth.csv"
            pad_truth_path = directory / "pad_truth.csv"
            with (truth_path.open("w", newline="") as truth,
                  pad_truth_path.open("w", newline="") as pad_truth,
                  mission.EvidenceWriter(directory) as sink):
                evidence = mission.Evidence(sink, truth, *(StringIO() for _ in range(7)), directory,
                                            pad_truth=pad_truth)
                with patch.object(mission.time, "sleep", advance_clock):
                    with self.assertRaisesRegex(RuntimeError, "simulation deadline in prepare"):
                        mission.run(gazebo, vehicle, None, None, watchdog, evidence, 0.5, 0, None,
                                    record_pad_truth=True)

            with truth_path.open(newline="") as truth:
                rows = list(csv.DictReader(truth))
            self.assertEqual(rows, [{
                "sim_time_s": "2.25", "x_m": "1.0", "y_m": "-2.0", "z_m": "3.0",
                "qx": "0.1", "qy": "-0.2", "qz": "0.3", "qw": "-0.9273618495495703",
            }])
            with pad_truth_path.open(newline="") as pad_truth:
                self.assertEqual(list(csv.DictReader(pad_truth)), [{
                    "sim_time_s": "2.25", "x_m": "4.0", "y_m": "5.0", "z_m": "0.009",
                }])

    def test_moving_pad_contacts_require_named_aircraft_and_pad_collisions(self):
        with load_mission() as mission, patch.object(mission, "Node"):
            gazebo = mission.Gazebo(record_pad_truth=True)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=2, nsec=0))
            pad = f"{mission.PAD_MODEL}::platform::surface"
            aircraft = f"{mission.VEHICLE}::base_link::leg"

            def contact(first, second):
                return SimpleNamespace(
                    header=header, collision1=SimpleNamespace(name=first, id=1),
                    collision2=SimpleNamespace(name=second, id=2),
                )

            gazebo.on_contact(SimpleNamespace(header=header, contact=[
                contact(pad, "ground::link::surface"),
                contact(pad, ""),
                contact(pad, f"mock_{aircraft}"),
                contact(f"{mission.PAD_MODEL}::platform::decor", aircraft),
                contact(aircraft, pad),
                contact(pad, aircraft),
            ]))
            self.assertEqual(list(gazebo.contacts), [
                (2_000_000_000, aircraft, 1, pad, 2, "collision_name"),
                (2_000_000_000, pad, 1, aircraft, 2, "collision_name"),
            ])


class MissionCameraRecordingTest(unittest.TestCase):
    def test_counts_advancing_callbacks_and_mission_snapshots_separately(self):
        with load_mission() as mission:
            frame_type = make_dataclass("Frame", [
                "run_id", "epoch", "frame_id", "captured_ns", "received_ns", "clock",
            ])
            with patch.object(mission, "Node"), patch.object(mission, "Frame", frame_type):
                gazebo = mission.Gazebo()
                gazebo.clock_ns = 4

                def offer(stamp):
                    gazebo.on_image(SimpleNamespace(header=SimpleNamespace(
                        stamp=SimpleNamespace(sec=0, nsec=stamp))))

                for stamp in (0, 1, 3, 3, 2):
                    offer(stamp)
                self.assertEqual(gazebo.snapshot()[1][0].captured_ns, 3)
                self.assertEqual(gazebo.snapshot()[1][0].frame_id, 1)
                self.assertEqual(gazebo.camera_counts(), (2, 1))
                gazebo.restart_image_epoch()
                offer(4)
                self.assertEqual(gazebo.snapshot()[1][0].frame_id, 2)
                self.assertEqual(gazebo.camera_counts(), (3, 2))

    def test_dense_attempts_each_distinct_frame_once_and_never_duplicates_first_valid(self):
        self.check_recording("dense", [True, False, True, True], [
            (1, "0000001.jpg"), (2, "first-valid.png"), (3, "first-valid.png"), (4, "0000004.jpg"),
        ])

    def test_default_sampling_can_save_previously_sampled_frame_as_first_valid(self):
        self.check_recording("sampled", [True, True, True], [
            (1, "0000001.jpg"), (1, "first-valid.png"), (4, "0000004.jpg"),
        ])

    def test_sampled_selection_frame_is_saved_even_when_camera_slots_are_busy(self):
        with load_mission() as mission, TemporaryDirectory() as output:
            sink = mission.EvidenceWriter(Path(output))
            evidence = mission.Evidence(sink, *(StringIO() for _ in range(8)), Path(output))
            attitude = (0.0, 0.1, 0.2)
            with patch.object(evidence, "_write_camera") as write:
                for frame_id in (1, 2):
                    frame = SimpleNamespace(frame_id=frame_id, captured_ns=frame_id * 400_000_000)
                    evidence.camera((frame, 0.0, None), attitude, "guidance")
                deciding_frame = SimpleNamespace(frame_id=3, captured_ns=850_000_000)
                evidence.camera((deciding_frame, 0.0, None), attitude, "guidance",
                                selection_decided=True)
                with sink:
                    pass

            self.assertEqual([(call.args[2].frame_id, call.args[1].name)
                              for call in write.call_args_list], [
                (1, "0000001.jpg"), (2, "0000002.jpg"), (3, "first-valid.png"),
            ])
            self.assertEqual(sink.camera_eligible_frames, 3)
            self.assertEqual(sink.camera_admitted, 3)
            self.assertEqual(sink.camera_saved, 3)
            self.assertEqual(sink.camera_dropped, 0)

    def check_recording(self, mode, admissions, expected_paths):
        with load_mission() as mission, TemporaryDirectory() as output:
            sink = mission.EvidenceWriter(Path(output), camera_recording=mode)
            evidence = mission.Evidence(sink, *(StringIO() for _ in range(8)), Path(output))
            attitude = (0.0, 0.1, 0.2)

            def offer(frame_id, stamp, valid=False):
                frame = SimpleNamespace(frame_id=frame_id, captured_ns=stamp)
                evidence.camera((frame, 0.0, None), attitude, "guidance", valid=valid)

            with patch.object(sink, "submit", side_effect=admissions) as submit:
                offer(1, 10)
                offer(1, 10, valid=True)
                offer(5, 10, valid=True)
                offer(2, 20, valid=mode == "dense")
                offer(2, 20, valid=True)
                offer(2, 20, valid=True)
                offer(3, 30, valid=True)
                offer(4, mission.NANOSECONDS)
                offer(1, 10, valid=True)

            self.assertEqual(sink.camera_eligible_frames, 4)
            self.assertEqual([(call.args[3].frame_id, call.args[2].name)
                              for call in submit.call_args_list], expected_paths)
            self.assertTrue(evidence.saved_first_valid)


class MissionRainTest(unittest.TestCase):
    @contextmanager
    def setup_rain(self):
        with load_mission() as mission:
            frame_type = make_dataclass("Frame", [
                "run_id", "epoch", "frame_id", "captured_ns", "received_ns", "clock",
            ])
            wind = {
                "SITL_WIND_EAST_M_S": "-2", "SITL_WIND_NORTH_M_S": "1",
                "SITL_WIND_UP_M_S": "0.25",
            }
            with (
                patch.object(mission, "Node"),
                patch.object(mission, "Frame", frame_type),
                patch.object(mission, "image_pixels", return_value=object()),
                patch.dict("os.environ", wind),
            ):
                gazebo = mission.Gazebo(camera_weather="rain")

                def render(rgb, profile, timestamp, *, rain_view=None, wet_lens=True):
                    self.assertFalse(gazebo.lock.locked())
                    return SimpleNamespace(tobytes=lambda: b"weather pixels")

                with patch.object(mission, "apply_camera_weather", side_effect=render) as transform:
                    yield mission, gazebo, transform

    def submit_pose(self, gazebo, milliseconds, x, orientation=(0, 0, 0, 1)):
        qx, qy, qz, qw = orientation
        gazebo.on_poses(SimpleNamespace(header=self.header(milliseconds), pose=[
            SimpleNamespace(
                name="landing_x500", position=SimpleNamespace(x=x, y=2., z=3.),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            ),
        ]))

    def header(self, milliseconds):
        return SimpleNamespace(stamp=SimpleNamespace(sec=0, nsec=milliseconds * 1_000_000))

    def submit_frame(self, gazebo, capture_ms, current_ms):
        gazebo.on_clock(SimpleNamespace(sim=self.header(current_ms).stamp))
        gazebo.on_image(SimpleNamespace(header=self.header(capture_ms)))
        return gazebo.snapshot()[1]

    def test_rain_projects_nearest_capture_pose_and_caches_rgb(self):
        with self.setup_rain() as (mission, gazebo, transform):
            # A positive 90 degree roll maps the body down axis to world north.
            self.submit_pose(gazebo, 156, 1., (1., 0., 0., 1.))
            self.submit_pose(gazebo, 212, 9.)
            frame, _, pixels = self.submit_frame(gazebo, 160, 215)
            self.assertEqual(pixels, b"weather pixels")
            self.assertEqual(gazebo.snapshot()[1][2], pixels)
            transform.assert_called_once()
            self.assertEqual(transform.call_args.args[1:], ("rain", frame.captured_ns))
            view = transform.call_args.kwargs.get("rain_view")
            self.assertIsNotNone(view)
            for observed, expected in zip(view.origin_enu_m, (1., 2.13, 3.)):
                self.assertAlmostEqual(observed, expected)
            for row, expected_row in zip(view.optical_to_enu, ((0, -1, 0), (0, 0, 1), (-1, 0, 0))):
                for observed, expected in zip(row, expected_row):
                    self.assertAlmostEqual(observed, expected)
            self.assertEqual((view.fx, view.fy, view.cx, view.cy), (600, 600, 320, 240))
            self.assertEqual(view.wind_enu_m_s, (-2., 1., 0.25))
            self.submit_frame(gazebo, 263, 264)
            gazebo.snapshot()
            with TemporaryDirectory() as output:
                directory = Path(output)
                watchdog = SimpleNamespace(expired=False, expirations=Queue())
                with mission.EvidenceWriter(directory) as sink:
                    evidence = mission.Evidence(sink, *(StringIO() for _ in range(8)), directory)
                    mission.finish_evidence(watchdog, evidence, gazebo)
                metadata = json.loads((directory / "camera-weather.json").read_text())
            self.assertEqual(metadata["native_pose_frames"], 1)
            self.assertEqual(metadata["lens_only_frames"], 1)
            self.assertEqual(metadata["max_selected_pose_abs_skew_ns"], 4_000_000)
            self.assertEqual(metadata["wind_enu_m_s"], [-2., 1., 0.25])
            self.assertEqual(metadata["pose_topic"], "/world/landing_flight/dynamic_pose/info")
            self.assertEqual(metadata["pose_max_abs_skew_ns"], 50_000_000)
            self.assertEqual(metadata["missing_pose"], "lens only")

    def test_rain_uses_lens_only_when_capture_pose_is_stale_or_ineligible(self):
        for pose_ms, capture_ms, reset in (
                (100, 151, None), (151, 100, None), (100, 105, "epoch"),
                (100, 105, "clock")):
            with self.subTest(pose_ms=pose_ms, capture_ms=capture_ms, reset=reset):
                with self.setup_rain() as (_, gazebo, transform):
                    self.submit_pose(gazebo, pose_ms, 1.)
                    if reset == "epoch":
                        gazebo.restart_image_epoch()
                    if reset == "clock":
                        gazebo.on_clock(SimpleNamespace(sim=self.header(200).stamp))
                    self.submit_frame(gazebo, capture_ms, 160)
                    self.assertIn("rain_view", transform.call_args.kwargs)
                    self.assertIsNone(transform.call_args.kwargs["rain_view"])
