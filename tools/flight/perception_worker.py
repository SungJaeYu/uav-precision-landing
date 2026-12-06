"""Run a replaceable perception worker with one queued input and bounded waits."""

import multiprocessing
from queue import Empty, Full
import time


def _run(factory, arguments, requests, results, started):
    detect = factory(*arguments)
    started.set()
    while True:
        request_id, payload = requests.get()
        results.put((request_id, detect(payload)))


class PerceptionWorker:
    def __init__(self, factory, *arguments):
        self.factory = factory
        self.arguments = arguments
        self.context = multiprocessing.get_context("spawn")
        self.request_id = 0

    def __enter__(self):
        self._start()
        return self

    def _start(self):
        self.requests = self.context.Queue(maxsize=1)
        self.results = self.context.Queue(maxsize=1)
        self.started = self.context.Event()
        self.process = self.context.Process(
            target=_run, args=(self.factory, self.arguments, self.requests,
                               self.results, self.started),
        )
        self.process.start()

    def ready(self, timeout=0):
        return self.started.wait(timeout=timeout)

    def observe(self, payload, timeout=0.04):
        if not self.ready() or not self.process.is_alive():
            return None
        self.request_id += 1
        request_id = self.request_id
        deadline = time.monotonic() + timeout
        try:
            self.requests.put_nowait((request_id, payload))
        except Full:
            pass
        while time.monotonic() < deadline:
            try:
                returned_id, output = self.results.get(timeout=max(0, deadline - time.monotonic()))
            except Empty:
                return None
            if returned_id == request_id:
                return output
        return None

    def restart(self):
        self._close()
        self._start()

    def _close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=0.1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        for channel in (self.requests, self.results):
            channel.cancel_join_thread()
            channel.close()

    def __exit__(self, *_):
        self._close()


def create_detector(config, model):
    import cv2
    import numpy as np

    from geometry import camera_pose_ned
    from vision.observation import Observer

    cv2.setNumThreads(1)
    if model is None:
        observer = Observer(config)
    else:
        from vision.learned_runtime import OnnxObserver

        observer = OnnxObserver(config, model)

    def observe(payload):
        pixels, frame, attitude = payload
        rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(480, 640, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        observer.camera_to_ned, observer.camera_origin_ned = (
            np.asarray(value) for value in camera_pose_ned(*attitude)
        )
        return observer.observe(gray, frame)

    return observe
