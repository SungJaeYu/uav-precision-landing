"""Check the quality of recorded RGB frames and accompanying sensor samples."""

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AltitudeSample", "AttitudeSample", "DepthFrame", "Issue", "Limits", "Mode",
    "QualityReport", "Reason", "RgbFrame", "Sensor", "Timestamp", "assess", "capture_time_issue",
]


class Sensor(StrEnum):
    RGB = "rgb"
    ATTITUDE = "attitude"
    ALTITUDE = "altitude"
    DEPTH = "depth"


class Reason(StrEnum):
    MISSING = "missing"
    INVALID_IMAGE = "invalid_image"
    INVALID_TIMESTAMP = "invalid_timestamp"
    TIMEBASE_MISMATCH = "timebase_mismatch"
    TIME_SKEW = "time_skew"
    INVALID_VALUE = "invalid_value"
    INVALID_REFERENCE = "invalid_reference"
    UNREGISTERED = "unregistered"
    SHAPE_MISMATCH = "shape_mismatch"
    LOW_COVERAGE = "low_coverage"


class Mode(StrEnum):
    REJECTED = "rejected"
    RGB_ONLY = "rgb_only"
    RGB_DEPTH = "rgb_depth"


@dataclass(frozen=True)
class Timestamp:
    ns: int
    timebase: str


@dataclass(frozen=True, eq=False)
class RgbFrame:
    timestamp: Timestamp
    pixels: NDArray[np.uint8]


@dataclass(frozen=True)
class AttitudeSample:
    timestamp: Timestamp
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    reference: str


@dataclass(frozen=True)
class AltitudeSample:
    timestamp: Timestamp
    meters: float
    datum: str


@dataclass(frozen=True, eq=False)
class DepthFrame:
    timestamp: Timestamp
    meters: NDArray[np.floating]
    registered_to_rgb: bool


@dataclass(frozen=True)
class Limits:
    attitude_skew_ns: int
    altitude_skew_ns: int
    depth_skew_ns: int
    min_depth_coverage: float

    def __post_init__(self) -> None:
        for limit in (self.attitude_skew_ns, self.altitude_skew_ns, self.depth_skew_ns):
            if not _nonnegative_int(limit):
                raise ValueError("skew limits must be nonnegative integer nanoseconds")
        if not _finite_real(self.min_depth_coverage) or not 0 < self.min_depth_coverage <= 1:
            raise ValueError("min_depth_coverage must be in (0, 1]")


@dataclass(frozen=True)
class Issue:
    sensor: Sensor
    reason: Reason


@dataclass(frozen=True)
class QualityReport:
    mode: Mode
    issues: tuple[Issue, ...]
    depth_coverage: float | None


def _nonnegative_int(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and int(value) >= 0


def _finite_real(value: object) -> bool:
    if isinstance(value, Integral):
        return not isinstance(value, bool)
    return isinstance(value, (float, np.floating)) and bool(np.isfinite(value))


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_timestamp(timestamp: Timestamp) -> bool:
    return (isinstance(timestamp, Timestamp) and _nonnegative_int(timestamp.ns)
            and _label(timestamp.timebase))


def _time_issue(sample: Timestamp, rgb: Timestamp | None, limit_ns: int) -> Reason | None:
    if not _valid_timestamp(sample):
        return Reason.INVALID_TIMESTAMP
    if rgb is None:
        return None
    if sample.timebase != rgb.timebase:
        return Reason.TIMEBASE_MISMATCH
    if abs(int(sample.ns) - int(rgb.ns)) > int(limit_ns):
        return Reason.TIME_SKEW
    return None


def capture_time_issue(
    reference: Timestamp, sample: Timestamp, max_skew_ns: int,
) -> Reason | None:
    """Check a capture pair on one clock with an inclusive absolute skew limit."""
    if not _nonnegative_int(max_skew_ns):
        raise ValueError("max_skew_ns must be a nonnegative integer nanosecond count")
    if not _valid_timestamp(reference):
        return Reason.INVALID_TIMESTAMP
    return _time_issue(sample, reference, max_skew_ns)


def _image_array(pixels: object) -> bool:
    return (isinstance(pixels, np.ndarray) and not np.ma.isMaskedArray(pixels)
            and pixels.size > 0)


def assess(
    rgb: RgbFrame | None,
    attitude: AttitudeSample | None,
    altitude: AltitudeSample | None,
    limits: Limits,
    depth: DepthFrame | None = None,
) -> QualityReport:
    """Check one offline sample set using capture timestamps and declared metadata.

    The caller supplies paired samples on a common timebase. Measurements can
    precede or follow RGB capture within their inclusive skew limit.
    """
    issues: list[Issue] = []
    rgb_timestamp = None
    rgb_shape = None
    if rgb is None:
        issues.append(Issue(Sensor.RGB, Reason.MISSING))
    else:
        if _valid_timestamp(rgb.timestamp):
            rgb_timestamp = rgb.timestamp
        else:
            issues.append(Issue(Sensor.RGB, Reason.INVALID_TIMESTAMP))
        pixels = rgb.pixels
        if not _image_array(pixels) or pixels.dtype != np.uint8 or pixels.shape[2:] != (3,):
            issues.append(Issue(Sensor.RGB, Reason.INVALID_IMAGE))
        else:
            rgb_shape = pixels.shape[:2]

    if attitude is None:
        issues.append(Issue(Sensor.ATTITUDE, Reason.MISSING))
    else:
        timing = _time_issue(attitude.timestamp, rgb_timestamp, limits.attitude_skew_ns)
        if timing is not None:
            issues.append(Issue(Sensor.ATTITUDE, timing))
        if not all(_finite_real(angle) for angle in (
            attitude.roll_rad, attitude.pitch_rad, attitude.yaw_rad
        )):
            issues.append(Issue(Sensor.ATTITUDE, Reason.INVALID_VALUE))
        if not _label(attitude.reference):
            issues.append(Issue(Sensor.ATTITUDE, Reason.INVALID_REFERENCE))

    if altitude is None:
        issues.append(Issue(Sensor.ALTITUDE, Reason.MISSING))
    else:
        timing = _time_issue(altitude.timestamp, rgb_timestamp, limits.altitude_skew_ns)
        if timing is not None:
            issues.append(Issue(Sensor.ALTITUDE, timing))
        if not _finite_real(altitude.meters):
            issues.append(Issue(Sensor.ALTITUDE, Reason.INVALID_VALUE))
        if not _label(altitude.datum):
            issues.append(Issue(Sensor.ALTITUDE, Reason.INVALID_REFERENCE))

    mode = Mode.REJECTED if issues else Mode.RGB_ONLY
    depth_issues, coverage = _depth_quality(depth, rgb_timestamp, rgb_shape, limits)
    if mode == Mode.RGB_ONLY and not depth_issues:
        mode = Mode.RGB_DEPTH
    return QualityReport(mode, tuple(issues + depth_issues), coverage)


def _depth_quality(
    depth: DepthFrame | None,
    rgb_timestamp: Timestamp | None,
    rgb_shape: tuple[int, ...] | None,
    limits: Limits,
) -> tuple[list[Issue], float | None]:
    if depth is None:
        return [Issue(Sensor.DEPTH, Reason.MISSING)], None

    issues: list[Issue] = []
    timing = _time_issue(depth.timestamp, rgb_timestamp, limits.depth_skew_ns)
    if timing is not None:
        issues.append(Issue(Sensor.DEPTH, timing))
    if depth.registered_to_rgb is not True:
        issues.append(Issue(Sensor.DEPTH, Reason.UNREGISTERED))

    meters = depth.meters
    if not _image_array(meters) or meters.ndim != 2 or meters.dtype.kind != "f":
        issues.append(Issue(Sensor.DEPTH, Reason.INVALID_IMAGE))
        return issues, None
    if rgb_shape is not None and meters.shape != rgb_shape:
        issues.append(Issue(Sensor.DEPTH, Reason.SHAPE_MISMATCH))
        return issues, None

    coverage = np.count_nonzero(np.isfinite(meters) & (meters > 0)) / meters.size
    if coverage < limits.min_depth_coverage:
        issues.append(Issue(Sensor.DEPTH, Reason.LOW_COVERAGE))
    return issues, coverage
