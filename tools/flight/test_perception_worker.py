import os
import time
import unittest
from multiprocessing import get_context

from perception_worker import PerceptionWorker


def create_detector():
    def detect(task):
        if task == "stall":
            time.sleep(10)
        return os.getpid(), task
    return detect


def create_delayed_detector(started, release):
    def detect(task):
        if task == "delayed":
            started.set()
            release.wait(timeout=5)
        return task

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
            self.assertIsNone(worker.observe("stall"))
            self.assertLess(time.monotonic() - start, 0.20)

    def test_late_result_cannot_answer_next_request(self):
        context = get_context("spawn")
        started, release = context.Event(), context.Event()
        with PerceptionWorker(create_delayed_detector, started, release) as worker:
            self.assertTrue(worker.ready(timeout=3))
            self.assertIsNone(worker.observe("delayed"))
            self.assertTrue(started.wait(timeout=3))
            release.set()
            self.assertEqual(worker.observe("current", timeout=3), "current")
