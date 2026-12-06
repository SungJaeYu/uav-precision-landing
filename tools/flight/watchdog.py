"""Bound the decision response and lease for companion velocity intents."""

from collections import namedtuple
from contextlib import contextmanager
import os
import selectors
import subprocess
from queue import SimpleQueue
from threading import Condition, Thread
import time


LeaseExpiration = namedtuple("LeaseExpiration", (
    "cause", "checked_by", "publish_started_s", "publish_returned_s",
    "deadline_s", "decision_s", "zero_send_started_s", "zero_send_returned_s",
    "control_stage", "stage_started_s", "control_tick_s",
))


class DecisionBridge:
    def __init__(self, path, timeout=0.10):
        self.path = path
        self.timeout = timeout

    def __enter__(self):
        self.process = subprocess.Popen(
            [self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        return self

    def decide(self, now_ms, captured_ms, center):
        try:
            self.process.stdin.write(f"{now_ms} {captured_ms} {center}\n".encode())
        except BrokenPipeError as error:
            raise RuntimeError("decision bridge exited") from error
        deadline = time.monotonic() + self.timeout
        response = bytearray()
        while len(response) < 256:
            if not self.selector.select(max(0, deadline - time.monotonic())):
                raise RuntimeError("decision bridge response timed out")
            chunk = os.read(self.process.stdout.fileno(), 256)
            if not chunk:
                raise RuntimeError("decision bridge closed its output")
            response.extend(chunk)
            if b"\n" in response:
                parts = response.decode(errors="replace").split()
                if (len(parts) == 3 and parts[0] in ("Align", "Descend", "Hold")
                        and parts[1] in ("0", "1")):
                    return parts
                break
        raise RuntimeError("decision bridge returned a malformed response")

    def __exit__(self, *_):
        self.selector.close()
        self.process.stdin.close()
        try:
            self.process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


class VelocityWatchdog:
    """Send a zero setpoint independently when the latest intent expires."""

    def __init__(self, send, lease_s=0.20, *, control_timing=None):
        self.send = send
        self.lease_s = lease_s
        self.control_timing = control_timing
        self.condition = Condition()
        self.stop = False
        self.execution_deadline = None
        self.observation_deadline = None
        self.expirations = SimpleQueue()
        self.neutral = True
        self.expired = False

    def __enter__(self):
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def publish(self, velocity, *, observation_remaining_s=None):
        with self.condition:
            now = time.monotonic()
            self._expire_due(now, "publish")
            if self.expired:
                raise RuntimeError("companion velocity intent expired")
            if observation_remaining_s is not None and observation_remaining_s <= 0:
                velocity = (0, 0, 0)
            self.send(velocity=velocity)
            self.publish_started_s = now
            self.publish_returned_s = time.monotonic()
            self.neutral = velocity == (0, 0, 0)
            self.execution_deadline = now + self.lease_s
            self.observation_deadline = (
                None if self.neutral or observation_remaining_s is None
                else now + observation_remaining_s
            )
            self.condition.notify()
            return velocity

    def hold(self):
        with self.condition:
            self._cancel()
            self.send(velocity=(0, 0, 0))
            self.neutral = True

    def disarm(self):
        with self.condition:
            self._cancel()

    def _cancel(self):
        self.execution_deadline = None
        self.observation_deadline = None
        self.condition.notify()

    def _expire_due(self, now, checked_by):
        execution_due = self.execution_deadline is not None and now >= self.execution_deadline
        observation_due = (
            self.observation_deadline is not None and now >= self.observation_deadline
        )
        if not (execution_due or observation_due):
            return
        reason, deadline = (
            ("execution_lease", self.execution_deadline) if execution_due
            else ("observation_lease", self.observation_deadline)
        )
        if execution_due:
            self.expired = True
            self.execution_deadline = None
        self.observation_deadline = None
        zero_started = zero_returned = None
        if not self.neutral:
            zero_started = time.monotonic()
            self.send(velocity=(0, 0, 0))
            zero_returned = time.monotonic()
            self.neutral = True
        progress = self.control_timing.progress if self.control_timing else (None, None, None)
        if progress[1] is not None and progress[1] > now:
            progress = (None, None, None)
        self.expirations.put(LeaseExpiration(
            reason, checked_by, self.publish_started_s, self.publish_returned_s,
            deadline, now, zero_started, zero_returned, *progress,
        ))

    def _run(self):
        with self.condition:
            while not self.stop:
                now = time.monotonic()
                self._expire_due(now, "watchdog")
                deadlines = [
                    deadline for deadline in (self.execution_deadline, self.observation_deadline)
                    if deadline is not None
                ]
                self.condition.wait(max(0, min(deadlines) - now) if deadlines else None)

    def __exit__(self, *_):
        with self.condition:
            self.stop = True
            self.condition.notify()
        self.thread.join()


@contextmanager
def drain_after_shutdown(watchdog, drain):
    try:
        with watchdog:
            yield
    finally:
        drain()


def guidance_fault(vehicle, now):
    if now - vehicle.received.get("HEARTBEAT", float("-inf")) >= 2.5:
        return "stale_px4_heartbeat"
    if now - vehicle.received.get("LOCAL_POSITION_NED", float("-inf")) >= 0.5:
        return "stale_px4_local_position"
    if vehicle.mode != "OFFBOARD" or not vehicle.armed:
        return "px4_left_offboard"
    return None


def is_current_frame(frame, now_ns, previous_id, *, run_id, epoch):
    return frame_rejection(frame, now_ns, previous_id, run_id=run_id, epoch=epoch) is None


OBSERVATION_LIFETIME_NS = 200_000_000


def frame_rejection(frame, now_ns, previous_id, *, run_id, epoch):
    if frame.run_id != run_id or frame.epoch != epoch:
        return "wrong_image_epoch"
    if not 0 < frame.captured_ns <= now_ns:
        return "invalid_image_time"
    if now_ns - frame.captured_ns > OBSERVATION_LIFETIME_NS:
        return "expired_image"
    if frame.frame_id <= previous_id:
        return "reused_image"
    return None
