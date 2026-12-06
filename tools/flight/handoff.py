"""Qualify telemetry and camera samples for mission phase transitions."""

from math import hypot

LAND_MODE_WAIT_S = 0.75


def retry_land_due(now_s, requested_s, offboard_heartbeat_s):
    return (now_s - requested_s > LAND_MODE_WAIT_S
            and offboard_heartbeat_s > requested_s)


class LandingDwell:
    def __init__(self, duration_ns, minimum_frames, max_frame_gap_ns):
        self.duration_ns = duration_ns
        self.minimum_frames = minimum_frames
        self.max_frame_gap_ns = max_frame_gap_ns
        self.last_capture_ns = -1
        self.first_capture_ns = None
        self.frame_count = 0

    def observe(self, capture_ns, *, stable):
        if not stable:
            if capture_ns is not None:
                self.last_capture_ns = max(self.last_capture_ns, capture_ns)
            self.first_capture_ns = None
            self.frame_count = 0
            return False
        if capture_ns is None or capture_ns <= self.last_capture_ns:
            return False
        if (self.first_capture_ns is None
                or capture_ns - self.last_capture_ns > self.max_frame_gap_ns):
            self.first_capture_ns = capture_ns
            self.frame_count = 0
        self.last_capture_ns = capture_ns
        self.frame_count += 1
        return (self.frame_count >= self.minimum_frames
                and capture_ns - self.first_capture_ns >= self.duration_ns)


TAKEOFF_SETTLE_DWELL_MS = 500
TAKEOFF_POSITION_MAX_GAP_MS = 150
TAKEOFF_MAX_VERTICAL_SPEED_M_S = 0.15
GROUND_MAX_HORIZONTAL_SPEED_M_S = 0.15


class TakeoffSettle:
    """Accumulate fresh position samples observed by the mission loop."""

    def __init__(self, duration_ms=TAKEOFF_SETTLE_DWELL_MS, *, check_horizontal=False):
        self.duration_ms = duration_ms
        self.check_horizontal = check_horizontal
        self.last_stamp_ms = -1
        self.first_stable_ms = None
        self.last_received_s = float("-inf")
        self.last_position = None

    def moved_too_fast(self, position, gap_ms):
        previous = self.last_position
        elapsed_s = gap_ms / 1000
        return (
            abs(position.z - previous.z) >= TAKEOFF_MAX_VERTICAL_SPEED_M_S * elapsed_s
            or (self.check_horizontal and hypot(position.x - previous.x, position.y - previous.y)
                >= GROUND_MAX_HORIZONTAL_SPEED_M_S * elapsed_s)
        )

    def observe(self, position, *, received_s, stable):
        stamp_ms = position.time_boot_ms if position is not None else self.last_stamp_ms
        if not stable or stamp_ms < self.last_stamp_ms:
            self.first_stable_ms = None
            self.last_stamp_ms = max(self.last_stamp_ms, stamp_ms)
            return False
        if stamp_ms == self.last_stamp_ms or received_s <= self.last_received_s:
            return False

        gap_ms = stamp_ms - self.last_stamp_ms
        if (self.first_stable_ms is None or gap_ms > TAKEOFF_POSITION_MAX_GAP_MS
                or self.moved_too_fast(position, gap_ms)):
            self.first_stable_ms = stamp_ms
        self.last_stamp_ms = stamp_ms
        self.last_received_s = received_s
        self.last_position = position
        return stamp_ms - self.first_stable_ms >= self.duration_ms
