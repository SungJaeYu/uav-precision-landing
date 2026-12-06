from types import SimpleNamespace
import unittest

from handoff import LandingDwell, TakeoffSettle, retry_land_due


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


class TakeoffSettleTest(unittest.TestCase):
    def setUp(self):
        self.dwell = TakeoffSettle()

    def observe(self, stamp_ms, received_s, *, stable=True):
        position = SimpleNamespace(time_boot_ms=stamp_ms, z=-2.8)
        return self.dwell.observe(
            position, received_s=received_s, stable=stable,
        )

    def test_duplicates_and_samples_from_the_same_receive_do_not_complete_dwell(self):
        for step in range(11):
            self.assertFalse(self.observe(1000, 1 + step / 20))
        for step in range(11):
            self.assertFalse(self.observe(1050 + step * 50, 1.5))

    def test_bad_sample_requires_a_new_full_dwell(self):
        for reset in ("unstable", "reordered", "boot_gap"):
            with self.subTest(reset=reset):
                self.dwell = TakeoffSettle()
                for step in range(10):
                    self.assertFalse(self.observe(1000 + step * 50, 1 + step / 20))
                if reset == "unstable":
                    self.assertFalse(self.observe(1500, 1.5, stable=False))
                elif reset == "reordered":
                    self.assertFalse(self.observe(1400, 1.5))
                elif reset == "boot_gap":
                    self.assertFalse(self.observe(1700, 1.5))
                for step in range(1 if reset == "boot_gap" else 0, 10):
                    self.assertFalse(self.observe(1700 + step * 50, 1.7 + step / 20))
                self.assertTrue(self.observe(2200, 2.2))


if __name__ == "__main__":
    unittest.main()
