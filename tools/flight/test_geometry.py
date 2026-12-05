import math
import unittest

from geometry import camera_pose_ned, velocity_request


class FlightGeometryTest(unittest.TestCase):
    def assert_vector(self, actual, expected):
        for a, e in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, e)

    def test_east_facing_camera_axes_and_mount(self):
        rotation, origin = camera_pose_ned(0, 0, math.pi / 2)
        self.assert_vector([row[0] for row in rotation], [-1, 0, 0])
        self.assert_vector([row[1] for row in rotation], [0, -1, 0])
        self.assert_vector(origin, [0, 0, 0.13])

    def test_roll_moves_camera_origin_and_los(self):
        rotation, origin = camera_pose_ned(math.pi / 2, 0, 0)
        self.assert_vector([row[2] for row in rotation], [0, -1, 0])
        self.assert_vector(origin, [0, -0.13, 0])

    def test_bounded_velocity_and_hold(self):
        self.assertEqual(velocity_request("Hold", False, [1, 2, 3]), (0, 0, 0))
        self.assertEqual(velocity_request("Align", False, None), (0, 0, 0))
        north, east, down = velocity_request("Align", False, [3, 4, 3])
        self.assertAlmostEqual(math.hypot(north, east), 0.35)
        self.assertEqual(down, 0)
        self.assertGreater(velocity_request("Descend", True, [0, 0, 2])[2], 0)


if __name__ == "__main__":
    unittest.main()
