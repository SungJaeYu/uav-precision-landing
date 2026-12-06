"""Accumulate continuously qualified, distinct camera frames for LAND handoff."""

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
