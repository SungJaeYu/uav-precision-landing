import json
from pathlib import Path
import tempfile
from threading import Event
import unittest

from evidence_writer import EvidenceWriter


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
            self.assertEqual(status["camera_dropped"], 1)
