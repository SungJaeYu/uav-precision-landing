"""Track camera order and distinct-frame descent authorization for the SITL mission."""

from collections import deque
from math import isfinite

from watchdog import OBSERVATION_LIFETIME_NS, frame_rejection


# Match the landing core's center bound when it reports observation_recovered,
# which deliberately leaves alignment unclassified.
MAX_CENTER_ERROR_M = 0.10
OBSERVATION_LIFETIME_S = OBSERVATION_LIFETIME_NS / 1_000_000_000


class ImageMailbox:
    def __init__(self):
        self.latest = None
        # Image and clock callbacks are independent. Park future captures
        # briefly until the mission can check them against the snapshot clock.
        self.pending = deque(maxlen=8)

    def offer(self, image, now_ns):
        capture_ns = image[0].captured_ns
        if capture_ns <= 0 or (self.latest and capture_ns <= self.latest[0].captured_ns):
            return
        if capture_ns > now_ns:
            self.pending.append(image)
        else:
            self.latest = image

    def read(self, now_ns, now_s):
        for _ in range(len(self.pending)):
            image = self.pending.popleft()
            if now_s - image[1] < OBSERVATION_LIFETIME_S:
                self.offer(image, now_ns)
        return self.latest


class FrameOrder:
    def __init__(self, run_id):
        self.run_id = run_id
        self.epoch = None
        self.last_id = 0
        self.last_capture_ns = 0

    def accept(self, frame, now_ns, epoch):
        if epoch != self.epoch:
            self.epoch = epoch
            self.last_id = 0
            self.last_capture_ns = 0
        rejection = frame_rejection(
            frame, now_ns, 0, run_id=self.run_id, epoch=epoch,
        )
        if rejection is not None:
            return rejection
        if (frame.frame_id == self.last_id
                and frame.captured_ns == self.last_capture_ns):
            return "reused_image"
        if frame.captured_ns <= self.last_capture_ns:
            return "non_monotonic_image_capture"
        if frame.frame_id <= self.last_id:
            return "non_monotonic_image_id"
        self.last_id = frame.frame_id
        self.last_capture_ns = frame.captured_ns
        return None


class DistinctAlignment:
    def __init__(self):
        self.last_frame = None
        self.invalidate()

    def invalidate(self):
        self.aligned_frames = 0

    def gate(self, decision, frame, center_m):
        state, descend, reason = decision
        if frame is None or state == "Hold":
            if frame is not None:
                self.last_frame = frame
            self.invalidate()
            return decision
        if self.last_frame is not None and frame[0] != self.last_frame[0]:
            self.invalidate()
        if self.last_frame is None or frame > self.last_frame:
            self.last_frame = frame
            aligned = descend == "1" or (
                reason == "observation_recovered"
                and isfinite(center_m) and 0 <= center_m <= MAX_CENTER_ERROR_M
            )
            self.aligned_frames = min(2, self.aligned_frames + 1) if aligned else 0
        if descend == "1" and self.aligned_frames < 2:
            return "Align", "0", "awaiting_distinct_aligned_frame"
        return decision
