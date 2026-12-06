"""Bound the decision response and lease for companion velocity intents."""

from collections import namedtuple
from contextlib import contextmanager, nullcontext
import os
import selectors
import subprocess
from queue import SimpleQueue
from threading import Event, RLock, Thread
import time


LeaseExpiration = namedtuple("LeaseExpiration", (
    "cause", "checked_by", "publish_started_s", "publish_returned_s",
    "deadline_s", "decision_s", "zero_send_started_s", "zero_send_returned_s",
    "control_stage", "stage_started_s", "control_tick_s",
))

DEFAULT_EXECUTION_LEASE_S = 0.20
DEFAULT_DECISION_TIMEOUT_S = 0.10
AIRBORNE_STATE_LIFETIME_S = 0.5


class DecisionBridge:
    def __init__(self, path, timeout=DEFAULT_DECISION_TIMEOUT_S):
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

    def __init__(self, send, lease_s=DEFAULT_EXECUTION_LEASE_S, *, control_timing=None):
        self.send = send
        self.lease_s = lease_s
        self.control_timing = control_timing
        self.condition = RLock()
        self.changed = Event()
        self.stop = False
        self.execution_deadline = None
        self.observation_deadline = None
        self.observation_current = None
        self.expirations = SimpleQueue()
        self.neutral = True
        self.expired = False

    def __enter__(self):
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def publish(self, velocity, *, observation_deadline_s=None, observation_current=None):
        with self.condition:
            now = time.monotonic()
            self._expire_due(now, "publish")
            if self.expired:
                raise RuntimeError("companion velocity intent expired")
            execution_deadline = self.execution_deadline
            if observation_deadline_s is None:
                self.send(velocity=velocity)
            else:
                @contextmanager
                def send_guard():
                    with observation_current() if observation_current else nullcontext(True) as fresh:
                        send_time = time.monotonic()
                        yield (fresh and send_time < observation_deadline_s
                               and (execution_deadline is None or send_time < execution_deadline))

                velocity = self.send(velocity=velocity, send_guard=send_guard)
            sent_at = time.monotonic()
            self.neutral = velocity == (0, 0, 0)
            self.observation_deadline = None
            self.observation_current = None
            self._expire_due(sent_at, "publish")
            if self.expired:
                raise RuntimeError("companion velocity intent expired")
            self.publish_started_s = now
            self.publish_returned_s = sent_at
            self.execution_deadline = now + self.lease_s
            self.observation_deadline = None if self.neutral else observation_deadline_s
            self.observation_current = None if self.neutral else observation_current
            self.changed.set()
            return velocity

    def clock_updated(self):
        if self.observation_current is not None:
            self.changed.set()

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
        self.observation_current = None
        self.changed.set()

    def _expire_due(self, now, checked_by):
        execution_due = self.execution_deadline is not None and now >= self.execution_deadline
        observation_due = (
            self.observation_deadline is not None and now >= self.observation_deadline
        )
        simulation_invalid = False
        if not (execution_due or observation_due) and self.observation_current is not None:
            with self.observation_current() as fresh:
                simulation_invalid = not fresh
        if not (execution_due or observation_due or simulation_invalid):
            return
        if execution_due:
            reason, deadline = "execution_lease", self.execution_deadline
            self.expired = True
            self.execution_deadline = None
        elif observation_due:
            reason, deadline = "observation_lease", self.observation_deadline
        else:
            reason, deadline = "observation_sim_invalid", None
        self.observation_deadline = None
        self.observation_current = None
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
        while True:
            with self.condition:
                self.changed.clear()
                if self.stop:
                    return
                now = time.monotonic()
                self._expire_due(now, "watchdog")
                deadlines = [
                    deadline for deadline in (self.execution_deadline, self.observation_deadline)
                    if deadline is not None
                ]
            self.changed.wait(max(0, min(deadlines) - time.monotonic()) if deadlines else None)

    def __exit__(self, *_):
        with self.condition:
            self.stop = True
            self.changed.set()
        self.thread.join()


@contextmanager
def drain_after_shutdown(watchdog, drain):
    try:
        with watchdog:
            yield
    finally:
        drain()


def telemetry_deadlines(vehicle):
    return (
        vehicle.received.get("HEARTBEAT", float("-inf")) + 2.5,
        vehicle.received.get("LOCAL_POSITION_NED", float("-inf")) + 0.5,
    )


def telemetry_freshness_fault(vehicle, now):
    heartbeat_deadline, position_deadline = telemetry_deadlines(vehicle)
    if now >= heartbeat_deadline:
        return "stale_px4_heartbeat"
    if now >= position_deadline:
        return "stale_px4_local_position"
    return None


def guidance_fault(vehicle, now):
    fault = telemetry_freshness_fault(vehicle, now)
    if fault:
        return fault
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
