import unittest

from handoff import LandingDwell, retry_land_due


class LandRetryTest(unittest.TestCase):
    def test_pre_request_offboard_heartbeat_does_not_authorize_retry(self):
        self.assertFalse(retry_land_due(11.0, 10.0, 9.99))
        self.assertFalse(retry_land_due(11.0, 10.0, 10.0))

    def test_post_request_offboard_heartbeat_authorizes_retry_after_mode_wait(self):
        self.assertFalse(retry_land_due(10.75, 10.0, 10.5))
        self.assertTrue(retry_land_due(10.8, 10.0, 10.5))


class LandingDwellTest(unittest.TestCase):
    def test_repeating_one_frame_never_qualifies(self):
        dwell = LandingDwell(300_000_000, 3, 200_000_000)
        for _ in range(20):
            self.assertFalse(dwell.observe(1_000_000_000, stable=True))

    def test_dwell_requires_distinct_frames_and_capture_duration(self):
        dwell = LandingDwell(300_000_000, 3, 200_000_000)
        self.assertFalse(dwell.observe(1_000_000_000, stable=True))
        self.assertFalse(dwell.observe(1_150_000_000, stable=True))
        self.assertFalse(dwell.observe(1_250_000_000, stable=True))
        self.assertTrue(dwell.observe(1_300_000_000, stable=True))

    def test_unstable_command_restarts_dwell(self):
        dwell = LandingDwell(300_000_000, 3, 200_000_000)
        self.assertFalse(dwell.observe(1_000_000_000, stable=True))
        self.assertFalse(dwell.observe(1_150_000_000, stable=True))
        self.assertFalse(dwell.observe(1_200_000_000, stable=False))
        self.assertFalse(dwell.observe(1_210_000_000, stable=True))
        self.assertFalse(dwell.observe(1_360_000_000, stable=True))
        self.assertTrue(dwell.observe(1_510_000_000, stable=True))

    def test_a_long_gap_between_frames_restarts_dwell(self):
        dwell = LandingDwell(300_000_000, 3, 200_000_000)
        self.assertFalse(dwell.observe(1_000_000_000, stable=True))
        self.assertFalse(dwell.observe(1_100_000_000, stable=True))
        self.assertFalse(dwell.observe(1_400_000_000, stable=True))

    def test_same_capture_stamp_cannot_restart_dwell_after_instability(self):
        dwell = LandingDwell(300_000_000, 3, 200_000_000)
        self.assertFalse(dwell.observe(1_000_000_000, stable=True))
        self.assertFalse(dwell.observe(1_100_000_000, stable=True))
        self.assertFalse(dwell.observe(None, stable=False))
        self.assertFalse(dwell.observe(1_100_000_000, stable=True))
        self.assertFalse(dwell.observe(1_240_000_000, stable=True))
        self.assertFalse(dwell.observe(1_390_000_000, stable=True))
        self.assertFalse(dwell.observe(1_400_000_000, stable=True))


if __name__ == "__main__":
    unittest.main()
