"""Exercise the normal mission entry point without the SITL transport bindings."""

from contextlib import contextmanager, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from queue import Empty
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
                                 "--decision-timeout-s", "1.0"])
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

                def run(_gazebo, _vehicle, observer, _bridge, watchdog, *_):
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
                    patch.object(mission, "Gazebo"),
                    patch.object(mission, "DecisionBridge", return_value=nullcontext()) as bridge,
                    patch.object(mission, "run", side_effect=run) as run_mission,
                ):
                    mission.main()

                starts.assert_called_once_with(mission.create_detector, model)
                bridge.assert_called_once_with(Path("decision").resolve(), timeout=decision_timeout_s)
                run_mission.assert_called_once()
