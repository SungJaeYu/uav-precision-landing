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
                if model:
                    args.extend(["--model", str(model), "--execution-lease-s", "5.0",
                                 "--decision-timeout-s", "1.0", "--camera-recording", "dense",
                                 "--camera-weather", "fog"])
                camera_weather = "fog" if model else "clear"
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

                with (
                    patch.object(sys, "argv", args),
                    patch.object(PerceptionWorker, "_start", start),
                    patch.object(PerceptionWorker, "_close"),
                    patch("perception_worker.time", SimpleNamespace(monotonic=lambda: 0.0)),
                    patch.object(mission, "Gazebo", return_value=Mock(
                        camera_counts=Mock(return_value=(12, 10)))) as gazebo,
                    patch.object(mission, "DecisionBridge", return_value=nullcontext()) as bridge,
                    patch.object(mission, "run", side_effect=run) as run_mission,
                ):
                    mission.main()

                starts.assert_called_once_with(mission.create_detector, model)
                bridge.assert_called_once_with(Path("decision").resolve(), timeout=decision_timeout_s)
                run_mission.assert_called_once()
                gazebo.assert_called_once_with(camera_weather=camera_weather)
                weather = json.loads((Path(output) / "camera-weather.json").read_text())
                self.assertEqual(weather, {"profile": camera_weather, "version": 1})
                capture = json.loads((Path(output) / "capture.json").read_text())
                self.assertTrue(capture["complete"])
                self.assertEqual(capture["camera_recording"], "dense" if model else "sampled")
                self.assertEqual(capture["camera_callback_advances"], 12)
                self.assertEqual(capture["camera_snapshot_frames"], 10)


class MissionTruthRecordingTest(unittest.TestCase):
    def test_model_pose_quaternion_is_written_to_truth_csv(self):
        with load_mission() as mission, TemporaryDirectory() as output:
            directory = Path(output)
            with patch.object(mission, "Node"):
                gazebo = mission.Gazebo()
            stamp = SimpleNamespace(sec=2, nsec=250_000_000)
            gazebo.on_clock(SimpleNamespace(sim=stamp))
            gazebo.on_poses(SimpleNamespace(header=SimpleNamespace(stamp=stamp), pose=[
                SimpleNamespace(
                    name=mission.VEHICLE,
                    position=SimpleNamespace(x=1.0, y=-2.0, z=3.0),
                    orientation=SimpleNamespace(x=0.1, y=-0.2, z=0.3, w=-0.9273618495495703),
                ),
            ]))
            vehicle = SimpleNamespace(landed=None, received={}, poll=lambda *_: False)
            watchdog = SimpleNamespace(clock_updated=lambda: None, expirations=Queue())

            def advance_clock(_):
                gazebo.on_clock(SimpleNamespace(sim=SimpleNamespace(sec=3, nsec=0)))

            truth_path = directory / "truth.csv"
            with truth_path.open("w", newline="") as truth, mission.EvidenceWriter(directory) as sink:
                evidence = mission.Evidence(sink, truth, *(StringIO() for _ in range(7)), directory)
                with patch.object(mission.time, "sleep", advance_clock):
                    with self.assertRaisesRegex(RuntimeError, "simulation deadline in prepare"):
                        mission.run(gazebo, vehicle, None, None, watchdog, evidence, 0.5, 0, None)

            with truth_path.open(newline="") as truth:
                rows = list(csv.DictReader(truth))
            self.assertEqual(rows, [{
                "sim_time_s": "2.25", "x_m": "1.0", "y_m": "-2.0", "z_m": "3.0",
                "qx": "0.1", "qy": "-0.2", "qz": "0.3", "qw": "-0.9273618495495703",
            }])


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
