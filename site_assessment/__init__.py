"""Measure an operator-selected surface footprint in a calibrated offline recording."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import atan, degrees
from numbers import Integral

import numpy as np

from recorded_sensor_quality import Reason, Timestamp, capture_time_issue

from .depth_witness import observed_depth_witness
from .stereo import reconstruct, repeated_reference_score

__all__ = ["Intrinsics", "Limits", "Report", "assess"]


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Limits:
    footprint_radius_m: float = 0.5
    min_surface_z_m: float = -0.5
    max_surface_z_m: float = 0.5
    max_slope_deg: float = 8.0
    max_relief_m: float = 0.08
    depth_error_m: float = 0.01
    min_coverage: float = 0.96
    max_gap_m: float = 0.06
    min_pixel_footprint_radius: float = 12.0
    stereo_step_m: float = 0.01
    max_horizontal_offset_m: float = 0.001
    max_attitude_offset_rad: float = 0.001
    max_depth_skew_ns: int = 0

    def __post_init__(self) -> None:
        if (not isinstance(self.max_depth_skew_ns, Integral)
                or isinstance(self.max_depth_skew_ns, bool) or self.max_depth_skew_ns < 0):
            raise ValueError("max_depth_skew_ns must be a nonnegative integer nanosecond count")
        positive = (
            self.footprint_radius_m, self.max_slope_deg, self.max_relief_m,
            self.depth_error_m, self.min_coverage, self.max_gap_m,
            self.min_pixel_footprint_radius, self.stereo_step_m,
            self.max_horizontal_offset_m, self.max_attitude_offset_rad,
        )
        if not np.isfinite((*positive, self.min_surface_z_m, self.max_surface_z_m)).all():
            raise ValueError("limits must be finite")
        if min(positive) <= 0 or self.min_coverage > 1 or self.max_slope_deg >= 90:
            raise ValueError("limits must be positive, with coverage <= 1 and slope < 90 degrees")
        span = self.max_surface_z_m - self.min_surface_z_m
        if not 2 <= span / self.stereo_step_m <= 400:
            raise ValueError("surface bounds and stereo step must define 2 to 400 intervals")


@dataclass(frozen=True)
class Report:
    status: str
    mode: str
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def to_dict(self) -> dict:
        report = asdict(self)
        report["reasons"] = list(self.reasons)
        return report


def _inputs(rgb_frames, heights_m, intrinsics, click_xy, limits, depth_m, surface_visible):
    if not isinstance(surface_visible, bool):
        raise TypeError("surface_visible must be a boolean")
    if len(rgb_frames) == 0 or len(rgb_frames) != len(heights_m):
        raise ValueError("provide one height for every RGB frame")
    reference = rgb_frames[0]
    if not isinstance(reference, np.ndarray) or reference.ndim != 3:
        raise ValueError("RGB frames must be H x W x 3 arrays")
    for frame in rgb_frames:
        if (not isinstance(frame, np.ndarray) or frame.shape != reference.shape
                or frame.shape[2] != 3 or frame.dtype != np.uint8):
            raise ValueError("all RGB frames must share an H x W x 3 uint8 shape")
    height, width = reference.shape[:2]
    if not np.isfinite((intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)).all():
        raise ValueError("intrinsics must be finite")
    if (min(intrinsics.fx, intrinsics.fy) <= 0
            or not 0 <= intrinsics.cx < width or not 0 <= intrinsics.cy < height):
        raise ValueError("invalid focal length or principal point")
    heights = np.asarray(heights_m)
    if (heights.shape != (len(rgb_frames),) or heights.dtype.kind not in "fiu"
            or not np.isfinite(heights).all() or min(heights) <= limits.max_surface_z_m):
        raise ValueError("camera heights must be finite and above the surface search range")
    if len(click_xy) != 2 or not np.isfinite(click_xy).all():
        raise ValueError("click must contain finite x and y pixel coordinates")
    if not 0 <= click_xy[0] <= width - 1 or not 0 <= click_xy[1] <= height - 1:
        raise ValueError("click outside reference image")
    x, y = (round(coordinate) for coordinate in click_xy)
    if depth_m is not None and (
        not isinstance(depth_m, np.ndarray) or depth_m.shape != reference.shape[:2]
        or not np.issubdtype(depth_m.dtype, np.floating)
    ):
        raise ValueError("aligned axis depth must be an H x W floating-point array")
    return x, y


def _pixel_bounds(intrinsics, center, radius, depth_bounds):
    cx, cy = center
    near, far = depth_bounds
    u = [intrinsics.cx + intrinsics.fx * x / d
         for x in (cx - radius, cx + radius) for d in (near, far)]
    v = [intrinsics.cy + intrinsics.fy * y / d
         for y in (cy - radius, cy + radius) for d in (near, far)]
    return (int(np.floor(min(u))), int(np.floor(min(v))),
            int(np.ceil(max(u))) + 1, int(np.ceil(max(v))) + 1)


def _geometry_metrics(x, y, z, uncertainty):
    design = np.column_stack((x, y, np.ones_like(x)))
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank < 3:
        return None
    influence = np.linalg.pinv(design)
    gradient = np.linalg.norm(coefficients[:2])
    gradient_error = np.linalg.norm(np.abs(influence[:2]) @ uncertainty)
    residual = np.abs(z - design @ coefficients)
    # Cauchy-Schwarz bounds each prediction change with a 3 x 3 matrix.
    # The triangle bound remains tighter for some pixels and error patterns.
    error_gram = (influence * uncertainty) @ influence.T
    prediction_variance = np.sum((design @ error_gram) * design, axis=1)
    triangle = np.abs(design) @ (np.abs(influence) @ uncertainty)
    fit_error = np.minimum(
        triangle, np.sqrt(np.maximum(0, prediction_variance) * uncertainty.sum())
    )
    leverage = np.sum(design * influence.T, axis=1).clip(0, 1)
    relief_error = fit_error + uncertainty * (1 - 2 * leverage)
    return {
        "slope_deg": degrees(atan(gradient)),
        "slope_lower_deg": degrees(atan(max(0.0, gradient - gradient_error))),
        "slope_upper_deg": degrees(atan(gradient + gradient_error)),
        "relief_m": float(residual.max()),
        "relief_lower_m": float(max(0.0, np.max(residual - relief_error))),
        "relief_upper_m": float(np.max(residual + relief_error)),
    }


def _spatial_support(x, y, valid, radius, max_gap):
    # Bin in physical coordinates so one part of the disk cannot compensate for another.
    intervals = int(np.ceil(2 * radius / max_gap))
    if intervals > 512:
        raise ValueError("max_gap_m requires more than 512 coverage bins per axis")
    edges = np.linspace(-radius, radius, intervals + 1)
    histogram = np.histogram2d(x[valid], y[valid], bins=(edges, edges))[0]
    centers = (edges[1:] + edges[:-1]) / 2
    interior = np.hypot(centers[:, None], centers) <= radius - np.sqrt(2) * radius / intervals
    return bool(interior.any() and np.all(histogram[interior] > 0))


def assess(
    rgb_frames: Sequence[np.ndarray],
    heights_m: Sequence[float],
    intrinsics: Intrinsics,
    click_xy: tuple[float, float],
    *,
    limits: Limits = Limits(),
    depth_m: np.ndarray | None = None,
    surface_visible: bool = False,
    horizontal_offsets_m: np.ndarray | None = None,
    attitude_offsets_rad: np.ndarray | None = None,
    rgb_reference_timestamp: Timestamp | None = None,
    depth_timestamp: Timestamp | None = None,
) -> Report:
    """Assess a manually chosen disk in a stationary scene.

    Frames must be rectified to the same pinhole intrinsics, with parallel nadir
    axes and independent camera height above a common datum. The only camera
    motion allowed is along that vertical axis. Frame zero is the reference.
    Aligned depth, if supplied, is reference-camera axial distance in metres.
    Optional capture timestamps must be supplied together with depth and are
    checked against the caller's maximum skew on the same timebase.
    Optional measured offsets quantify translation from the reference camera's
    horizontal position and rotation from the nominal common rectified nadir
    orientation. Offsets outside the model tolerance produce an unknown result.
    Rig geometry and paired frame/pose alignment must be verified upstream.
    """
    click_x, click_y = _inputs(
        rgb_frames, heights_m, intrinsics, click_xy, limits, depth_m, surface_visible
    )
    reference_height = float(heights_m[0])
    mode = "rgb_depth" if depth_m is not None else "rgb_only"
    metrics = {"footprint_radius_m": float(limits.footprint_radius_m)}
    if rgb_reference_timestamp is not None or depth_timestamp is not None:
        if depth_m is None or rgb_reference_timestamp is None or depth_timestamp is None:
            raise ValueError("depth timing requires depth_m and both capture timestamps")
        timing_issue = capture_time_issue(
            rgb_reference_timestamp, depth_timestamp, limits.max_depth_skew_ns
        )
        if timing_issue == Reason.INVALID_TIMESTAMP:
            raise ValueError("capture timestamps require nonnegative integer nanoseconds and a timebase")
        if timing_issue is not None:
            return Report("unknown", mode, (f"depth_{timing_issue.value}",), metrics)
    pose_issues = []
    for offsets, dimensions, threshold, reason in (
        (horizontal_offsets_m, 2, limits.max_horizontal_offset_m, "nonvertical_camera_translation"),
        (attitude_offsets_rad, 3, limits.max_attitude_offset_rad, "incorrect_camera_attitude"),
    ):
        if offsets is None:
            continue
        values = np.asarray(offsets)
        if values.shape != (len(rgb_frames), dimensions) or values.dtype.kind not in "fiu":
            raise ValueError(f"pose offsets for {reason} must be numeric N x {dimensions} arrays")
        if not np.isfinite(values).all():
            pose_issues.append("missing_camera_pose")
        elif np.any(np.linalg.norm(values, axis=1) > threshold):
            pose_issues.append(reason)
    if pose_issues:
        return Report("unknown", mode, tuple(dict.fromkeys(pose_issues)), metrics)
    if depth_m is None and all(abs(reference_height - height) < 0.1 for height in heights_m[1:]):
        return Report("unknown", mode, ("insufficient_vertical_baseline",), metrics)

    def observe(bounds):
        x0, y0, x1, y1 = bounds
        if depth_m is not None:
            depth = np.asarray(depth_m[y0:y1, x0:x1], dtype=np.float64)
            z = reference_height - depth
            valid = ((z >= limits.min_surface_z_m) & (z <= limits.max_surface_z_m))
            return np.where(valid, z, np.nan), np.full(z.shape, limits.depth_error_m)
        return reconstruct(rgb_frames, heights_m, intrinsics, limits, bounds)

    click_z, click_error = observe((click_x, click_y, click_x + 1, click_y + 1))
    if not np.isfinite(click_z[0, 0]):
        return Report("unknown", mode, ("unresolved_click_geometry",), metrics)

    near = reference_height - limits.max_surface_z_m
    far = reference_height - limits.min_surface_z_m
    radius = limits.footprint_radius_m
    if min(intrinsics.fx, intrinsics.fy) * radius / far < limits.min_pixel_footprint_radius:
        return Report("unknown", mode, ("insufficient_footprint_resolution",), metrics)
    center_depth = reference_height - float(click_z[0, 0])
    click_ray = np.array([(click_x - intrinsics.cx) / intrinsics.fx,
                          (click_y - intrinsics.cy) / intrinsics.fy])
    center = click_ray * center_depth
    center_error = np.linalg.norm(click_ray) * click_error[0, 0]
    radius_with_error = radius + center_error
    x0, y0, x1, y1 = _pixel_bounds(intrinsics, center, radius_with_error, (near, far))
    height, width = rgb_frames[0].shape[:2]
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return Report("unknown", mode, ("footprint_outside_reference",), metrics)

    z, error = observe((x0, y0, x1, y1))
    u, v = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    ray_x = (u - intrinsics.cx) / intrinsics.fx
    ray_y = (v - intrinsics.cy) / intrinsics.fy
    depth = reference_height - z
    x = ray_x * depth - center[0]
    y = ray_y * depth - center[1]

    # Missing depth is potentially inside wherever its ray crosses the swept disk.
    squared_norm = ray_x ** 2 + ray_y ** 2
    closest = np.divide(
        ray_x * center[0] + ray_y * center[1], squared_norm,
        out=np.full_like(ray_x, near), where=squared_norm > 0,
    ).clip(near, far)
    distance = np.hypot(x, y)
    potential = np.where(
        np.isfinite(z),
        distance <= radius_with_error + np.hypot(ray_x, ray_y) * error,
        np.hypot(ray_x * closest - center[0], ray_y * closest - center[1]) <= radius_with_error,
    )
    valid = np.isfinite(z) & (distance <= radius)
    measured = np.isfinite(z) & potential
    spatial_support = _spatial_support(x, y, valid, radius, limits.max_gap_m)
    # Include observations on the uncertain boundary in the surface limits.
    potential_count = np.count_nonzero(potential)
    coverage = float(np.count_nonzero(measured) / potential_count) if potential_count else 0.0
    metrics["coverage"] = coverage
    if coverage < limits.min_coverage or not spatial_support:
        if depth_m is not None:
            witness = observed_depth_witness(
                x, y, z, np.hypot(ray_x, ray_y), float(click_z[0, 0]),
                float(np.linalg.norm(click_ray)), reference_height, limits,
            )
            if witness is not None:
                return Report(
                    "unsuitable", mode, ("observed_depth_plane_violation",),
                    {**metrics, **witness},
                )
        return Report("unknown", mode, ("insufficient_footprint_coverage",), metrics)

    geometry = _geometry_metrics(x[measured], y[measured], z[measured], error[measured])
    if geometry is None:
        return Report("unknown", mode, ("unresolved_surface_geometry",), metrics)
    metrics.update(geometry)
    failures = []
    if geometry["slope_lower_deg"] > limits.max_slope_deg:
        failures.append("slope_exceeds_limit")
    if geometry["relief_lower_m"] > limits.max_relief_m:
        failures.append("relief_exceeds_limit")
    if failures:
        return Report("unsuitable", mode, tuple(failures), metrics)
    unknown = []
    if geometry["slope_upper_deg"] >= limits.max_slope_deg:
        unknown.append("slope_uncertainty_crosses_limit")
    if geometry["relief_upper_m"] >= limits.max_relief_m:
        unknown.append("relief_uncertainty_crosses_limit")
    if not surface_visible:
        unknown.append("contact_surface_unconfirmed")
    if unknown:
        return Report("unknown", mode, tuple(unknown), metrics)
    if depth_m is None:
        repetition_score = repeated_reference_score(
            rgb_frames[0], intrinsics, (click_x, click_y), radius, far
        )
        if repetition_score >= 0.99:
            metrics["reference_repetition_score"] = repetition_score
            return Report("unknown", mode, ("repeating_reference_texture",), metrics)
    return Report("suitable", mode, ("observed_geometry_within_limits",), metrics)
