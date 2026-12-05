import unittest

from px4_modes import decode_px4_mode


class Px4ModesTest(unittest.TestCase):
    def test_offboard_custom_mode_is_available_without_standard_fallback(self):
        self.assertEqual("OFFBOARD", decode_px4_mode(393216, "UNKNOWN"))

    def test_px4_auto_land_submode_reports_land(self):
        self.assertEqual("LAND", decode_px4_mode(0x06040000, "UNKNOWN"))

    def test_unrecognized_custom_mode_preserves_fallback(self):
        self.assertEqual("AUTO_MISSION", decode_px4_mode(0x04040000, "AUTO_MISSION"))


if __name__ == "__main__":
    unittest.main()
