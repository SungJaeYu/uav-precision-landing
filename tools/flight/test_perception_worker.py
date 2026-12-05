import os
import time
import unittest

from perception_worker import PerceptionWorker


def create_detector():
    def detect(task):
        if task == "stall":
            time.sleep(10)
        return os.getpid(), task
    return detect


class PerceptionWorkerTest(unittest.TestCase):
    def test_restart_changes_pid_and_retires_old_instance(self):
        with PerceptionWorker(create_detector) as worker:
            self.assertTrue(worker.ready(timeout=3))
            old = worker.process
            self.assertEqual(worker.observe("before"), (old.pid, "before"))
            worker.restart()
            self.assertIsNotNone(old.exitcode)
            self.assertTrue(worker.ready(timeout=3))
            self.assertNotEqual(old.pid, worker.process.pid)
            self.assertEqual(worker.observe("after"), (worker.process.pid, "after"))

    def test_stall_does_not_block_caller(self):
        with PerceptionWorker(create_detector) as worker:
            self.assertTrue(worker.ready(timeout=3))
            start = time.monotonic()
            self.assertIsNone(worker.observe("stall", timeout=0.05))
            self.assertLess(time.monotonic() - start, 0.5)
