import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from evidence_writer import ControlTiming, EvidenceWriter


class EvidenceWriterTest(unittest.TestCase):
    def test_orders_rows_and_flushes_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "rows.csv"
            with path.open("w") as stream, EvidenceWriter(output) as sink:
                writer = sink.csv(stream)
                writer.writerow([1, 2])
                writer.writerows([(3, 4), (5, 6)])
            self.assertEqual(path.read_text(), "1,2\n3,4\n5,6\n")
            self.assertTrue(json.loads((output / "capture.json").read_text())["complete"])

    def test_optional_frames_drop_and_critical_overflow_fails_without_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            running, release = Event(), Event()

            def blocked_camera_write():
                running.set()
                release.wait(timeout=2)

            with EvidenceWriter(output, capacity=1) as sink:
                try:
                    self.assertTrue(sink.submit(blocked_camera_write, camera=True))
                    self.assertTrue(running.wait(timeout=1))
                    self.assertTrue(sink.submit(lambda: None, camera=True))
                    self.assertFalse(sink.submit(lambda: None, camera=True))
                    with self.assertRaisesRegex(RuntimeError, "critical evidence queue overflow"):
                        sink.submit(lambda: None)
                finally:
                    release.set()
            status = json.loads((output / "capture.json").read_text())
            self.assertFalse(status["complete"])
            self.assertEqual(status["camera_admitted"], 2)
            self.assertEqual(status["camera_saved"], 2)
            self.assertEqual(status["camera_dropped"], 1)

    def test_failed_camera_write_is_admitted_without_being_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)

            def failed_write():
                raise OSError("write failed")

            with EvidenceWriter(output, camera_recording="dense") as sink:
                self.assertTrue(sink.submit(failed_write, camera=True))
            status = json.loads((output / "capture.json").read_text())
            self.assertFalse(status["complete"])
            self.assertEqual(status["error"], "evidence write failed: write failed")
            self.assertEqual(status["camera_admitted"], 1)
            self.assertEqual(status["camera_saved"], 0)
            self.assertEqual(status["camera_dropped"], 0)


class ControlTimingTest(unittest.TestCase):
    def test_telemetry_cpu_time_is_recorded_on_error_and_blank_when_skipped(self):
        stream = StringIO()
        timing = ControlTiming(csv.writer(stream))
        timing.begin(1.0, 10, "guidance")
        with (patch("evidence_writer.time.monotonic", side_effect=[1.0, 1.25]),
              patch("evidence_writer.time.thread_time_ns",
                    side_effect=[10_000_000, 13_500_000])):
            with self.assertRaisesRegex(RuntimeError, "telemetry error"):
                with timing.measure("telemetry"):
                    raise RuntimeError("telemetry error")
            timing.begin(1.5, 10.25, "guidance")
            timing.flush()

        measured, skipped = csv.DictReader(StringIO(stream.getvalue()))
        self.assertEqual(float(measured["telemetry_ms"]), 250.0)
        self.assertEqual(float(measured["telemetry_thread_cpu_ms"]), 3.5)
        self.assertEqual(skipped["telemetry_ms"], "")
        self.assertEqual(skipped["telemetry_thread_cpu_ms"], "")
