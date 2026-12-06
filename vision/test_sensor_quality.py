import unittest
from dataclasses import replace

import numpy as np

from recorded_sensor_quality import (
    AltitudeSample,
    AttitudeSample,
    DepthFrame,
    Issue,
    Limits,
    Mode,
    Reason,
    RgbFrame,
    Sensor,
    Timestamp,
    assess,
)


class SensorQualityTest(unittest.TestCase):
    def setUp(self):
        self.timestamp = Timestamp(1_000, "recording-01")
        self.rgb = RgbFrame(self.timestamp, np.zeros((2, 3, 3), dtype=np.uint8))
        self.attitude = AttitudeSample(self.timestamp, 0.1, 0.2, 0.3, "recording axes")
        self.altitude = AltitudeSample(self.timestamp, -0.5, "local zero")
        self.depth = DepthFrame(
            self.timestamp, np.ones((2, 3), dtype=np.float32), registered_to_rgb=True
        )
        self.limits = Limits(10, 20, 30, 0.5)

    def test_valid_inputs_include_altitude_below_datum(self):
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, self.depth)
        self.assertEqual(result.mode, Mode.RGB_DEPTH)
        self.assertEqual(result.issues, ())
        self.assertEqual(result.depth_coverage, 1.0)

    def test_missing_depth_leaves_rgb_only(self):
        result = assess(self.rgb, self.attitude, self.altitude, self.limits)
        self.assertEqual(result.mode, Mode.RGB_ONLY)
        self.assertEqual(result.issues, (Issue(Sensor.DEPTH, Reason.MISSING),))
        self.assertIsNone(result.depth_coverage)

    def test_bad_primary_data_rejects_even_with_good_depth(self):
        attitude = replace(self.attitude, roll_rad=np.nan)
        altitude = replace(self.altitude, datum=" ")
        result = assess(self.rgb, attitude, altitude, self.limits, self.depth)
        self.assertEqual(result.mode, Mode.REJECTED)
        self.assertEqual(
            result.issues,
            (Issue(Sensor.ATTITUDE, Reason.INVALID_VALUE),
             Issue(Sensor.ALTITUDE, Reason.INVALID_REFERENCE)),
        )

    def test_missing_primary_samples_reject(self):
        result = assess(None, None, None, self.limits, self.depth)
        self.assertEqual(result.mode, Mode.REJECTED)
        self.assertEqual(
            result.issues,
            (Issue(Sensor.RGB, Reason.MISSING), Issue(Sensor.ATTITUDE, Reason.MISSING),
             Issue(Sensor.ALTITUDE, Reason.MISSING)),
        )

    def test_invalid_rgb_images(self):
        for pixels in (
            np.zeros((2, 3), dtype=np.uint8),
            np.zeros((2, 3, 4), dtype=np.uint8),
            np.zeros((0, 3, 3), dtype=np.uint8),
            np.zeros((2, 3, 3), dtype=np.float32),
            np.ma.masked_array(self.rgb.pixels, mask=True),
            [[[0, 0, 0]]],
        ):
            with self.subTest(pixels=type(pixels)):
                rgb = replace(self.rgb, pixels=pixels)
                result = assess(rgb, self.attitude, self.altitude, self.limits, self.depth)
                self.assertEqual(result.mode, Mode.REJECTED)
                self.assertIn(Issue(Sensor.RGB, Reason.INVALID_IMAGE), result.issues)

    def test_timestamp_limits_are_inclusive_in_both_directions(self):
        attitude = replace(self.attitude, timestamp=Timestamp(990, "recording-01"))
        altitude = replace(self.altitude, timestamp=Timestamp(1020, "recording-01"))
        depth = replace(self.depth, timestamp=Timestamp(1030, "recording-01"))
        result = assess(self.rgb, attitude, altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_DEPTH)

    def test_timestamps_outside_limits_are_flagged_per_sensor(self):
        attitude = replace(self.attitude, timestamp=Timestamp(989, "recording-01"))
        altitude = replace(self.altitude, timestamp=Timestamp(1021, "recording-01"))
        depth = replace(self.depth, timestamp=Timestamp(1031, "recording-01"))
        result = assess(self.rgb, attitude, altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.REJECTED)
        self.assertEqual(result.issues, tuple(
            Issue(sensor, Reason.TIME_SKEW)
            for sensor in (Sensor.ATTITUDE, Sensor.ALTITUDE, Sensor.DEPTH)
        ))

    def test_stale_depth_with_good_coverage_leaves_rgb_only(self):
        depth = replace(self.depth, timestamp=Timestamp(969, "recording-01"))
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_ONLY)
        self.assertEqual(result.depth_coverage, 1.0)
        self.assertEqual(result.issues, (Issue(Sensor.DEPTH, Reason.TIME_SKEW),))

    def test_unsigned_timestamp_subtraction_does_not_wrap(self):
        attitude = replace(
            self.attitude, timestamp=Timestamp(np.uint64(990), "recording-01")
        )
        rgb = replace(self.rgb, timestamp=Timestamp(np.uint64(1000), "recording-01"))
        result = assess(rgb, attitude, self.altitude, self.limits, self.depth)
        self.assertEqual(result.mode, Mode.RGB_DEPTH)

    def test_invalid_timestamp_and_different_timebase(self):
        attitude = replace(self.attitude, timestamp=Timestamp(True, "recording-01"))
        depth = replace(self.depth, timestamp=Timestamp(1_000, "recording-02"))
        result = assess(self.rgb, attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.REJECTED)
        self.assertEqual(
            result.issues,
            (Issue(Sensor.ATTITUDE, Reason.INVALID_TIMESTAMP),
             Issue(Sensor.DEPTH, Reason.TIMEBASE_MISMATCH)),
        )

    def test_invalid_rgb_timestamp_does_not_create_spurious_skew(self):
        rgb = replace(self.rgb, timestamp=Timestamp(-1, ""))
        result = assess(rgb, self.attitude, self.altitude, self.limits, self.depth)
        self.assertEqual(result.mode, Mode.REJECTED)
        self.assertEqual(result.issues, (Issue(Sensor.RGB, Reason.INVALID_TIMESTAMP),))

    def test_depth_with_incorrect_type_or_shape_leaves_rgb_only(self):
        for pixels, reason in (
            (np.ones((2, 3), dtype=np.uint16), Reason.INVALID_IMAGE),
            (np.ones((2, 3, 1), dtype=np.float32), Reason.INVALID_IMAGE),
            (np.ones((3, 2), dtype=np.float32), Reason.SHAPE_MISMATCH),
        ):
            with self.subTest(reason=reason):
                depth = replace(self.depth, meters=pixels)
                result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
                self.assertEqual(result.mode, Mode.RGB_ONLY)
                self.assertEqual(result.issues, (Issue(Sensor.DEPTH, reason),))
                self.assertIsNone(result.depth_coverage)

    def test_declared_registration_is_required(self):
        depth = replace(self.depth, registered_to_rgb=False)
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_ONLY)
        self.assertEqual(result.issues, (Issue(Sensor.DEPTH, Reason.UNREGISTERED),))

    def test_only_finite_positive_depth_counts_and_threshold_is_inclusive(self):
        meters = np.array([[1, 2, 3], [np.nan, np.inf, 0]], dtype=np.float64)
        depth = replace(self.depth, meters=meters)
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_DEPTH)
        self.assertEqual(result.depth_coverage, 0.5)
        meters[0, 0] = -1
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_ONLY)
        self.assertEqual(result.depth_coverage, 1 / 3)
        self.assertEqual(result.issues, (Issue(Sensor.DEPTH, Reason.LOW_COVERAGE),))

    def test_all_invalid_depth_reports_zero_coverage(self):
        depth = replace(self.depth, meters=np.full((2, 3), np.nan, dtype=np.float32))
        result = assess(self.rgb, self.attitude, self.altitude, self.limits, depth)
        self.assertEqual(result.mode, Mode.RGB_ONLY)
        self.assertEqual(result.depth_coverage, 0.0)
        self.assertEqual(result.issues, (Issue(Sensor.DEPTH, Reason.LOW_COVERAGE),))

    def test_invalid_limit_configuration_raises(self):
        for values in (
            (-1, 20, 30, 0.5),
            (10, 20.0, 30, 0.5),
            (10, 20, True, 0.5),
            (10, 20, 30, np.nan),
            (10, 20, 30, 0),
            (10, 20, 30, 1.01),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Limits(*values)


if __name__ == "__main__":
    unittest.main()
