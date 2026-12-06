"""Move evidence encoding and file writes outside the control loop."""

import csv
from contextlib import contextmanager
import json
from queue import Empty, Full, Queue
from threading import BoundedSemaphore, Event, Thread
import time


class EvidenceWriter:
    def __init__(self, output, capacity=256, camera_recording="sampled"):
        self.output = output
        self.jobs = Queue(maxsize=capacity)
        self.camera_slots = BoundedSemaphore(2)
        self.stopping = Event()
        self.streams = []
        self.error = None
        self.camera_recording = camera_recording
        self.camera_callback_advances = 0
        self.camera_snapshot_frames = 0
        self.camera_eligible_frames = 0
        self.camera_admitted = 0
        self.camera_saved = 0
        self.camera_dropped = 0

    def __enter__(self):
        self.thread = Thread(target=self._write, daemon=True)
        self.thread.start()
        return self

    def csv(self, stream):
        self.streams.append(stream)
        return QueuedCsv(self, csv.writer(stream))

    def submit(self, write, *args, camera=False, required=False):
        if self.error is not None:
            raise RuntimeError(self.error)
        # A one-time selection frame shares the evidence queue and camera metrics
        # but must survive saturation of the periodic camera slots.
        camera_slot = camera and self.camera_slots.acquire(blocking=False)
        if camera and not camera_slot and not required:
            self.camera_dropped += 1
            return False
        try:
            self.jobs.put_nowait((write, args, camera, camera_slot))
            if camera:
                self.camera_admitted += 1
            return True
        except Full:
            if camera_slot:
                self.camera_slots.release()
            if camera and not required:
                self.camera_dropped += 1
                return False
            self.error = "critical evidence queue overflow"
            raise RuntimeError(self.error) from None

    def _write(self):
        while not self.stopping.is_set() or not self.jobs.empty():
            try:
                write, args, camera, camera_slot = self.jobs.get(timeout=0.05)
            except Empty:
                continue
            try:
                write(*args)
                if camera:
                    self.camera_saved += 1
            except Exception as error:
                if self.error is None:
                    self.error = f"evidence write failed: {error}"
            finally:
                if camera_slot:
                    self.camera_slots.release()
        try:
            for stream in self.streams:
                stream.flush()
        except OSError as error:
            self.error = self.error or f"evidence flush failed: {error}"

    def __exit__(self, *_):
        self.stopping.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.error = self.error or "evidence writer did not finish"
        status = {"complete": self.error is None, "error": self.error,
                  "camera_recording": self.camera_recording,
                  "camera_callback_advances": self.camera_callback_advances,
                  "camera_snapshot_frames": self.camera_snapshot_frames,
                  "camera_eligible_frames": self.camera_eligible_frames,
                  "camera_admitted": self.camera_admitted,
                  "camera_saved": self.camera_saved,
                  "camera_dropped": self.camera_dropped}
        (self.output / "capture.json").write_text(json.dumps(status, indent=2) + "\n")


class QueuedCsv:
    def __init__(self, sink, writer):
        self.sink = sink
        self.writer = writer

    def writerow(self, row):
        self.sink.submit(self.writer.writerow, row)

    def writerows(self, rows):
        if rows:
            self.sink.submit(self.writer.writerows, rows)


class ControlTiming:
    stages = ("snapshot", "evidence_queue", "telemetry", "perception", "decision", "setpoint")

    def __init__(self, writer):
        self.writer = writer
        writer.writerow(["sim_time_s", "started_monotonic_s", "phase", "period_ms",
                         "active_ms", *(f"{stage}_ms" for stage in self.stages),
                         "telemetry_thread_cpu_ms"])
        self.tick = None
        self.progress = (None, None, None)

    def start(self, stage, started, tick=None):
        self.progress = (stage, started, self.tick if tick is None else tick)

    def begin(self, tick, sim_s, phase):
        self.flush(tick)
        self.tick = tick
        self.context = sim_s, phase
        self.durations = {}
        self.telemetry_thread_cpu_ms = ""
        self.active_until = tick

    def mark(self, stage, started):
        now = time.monotonic()
        self.durations[stage] = 1000 * (now - started)
        self.active_until = now
        self.start("control", now)

    @contextmanager
    def measure(self, stage):
        started = time.monotonic()
        self.start(stage, started)
        cpu_started_ns = time.thread_time_ns() if stage == "telemetry" else None
        try:
            yield
        finally:
            if cpu_started_ns is not None:
                self.telemetry_thread_cpu_ms = (time.thread_time_ns() - cpu_started_ns) / 1_000_000
            self.mark(stage, started)

    def finish(self):
        self.active_until = time.monotonic()
        self.start("loop_wait", self.active_until)

    def flush(self, next_tick=None):
        if self.tick is None:
            return
        sim_s, phase = self.context
        period = "" if next_tick is None else 1000 * (next_tick - self.tick)
        self.writer.writerow([sim_s, self.tick, phase, period,
                              1000 * (self.active_until - self.tick),
                              *(self.durations.get(stage, "") for stage in self.stages),
                              self.telemetry_thread_cpu_ms])
        self.tick = None
