"""Pairwise negative evidence from aligned depth in a partially observed disk."""

from math import hypot, radians, sqrt, tan

import numpy as np

# Two extrema per cell are enough to search locally and across the disk without
# the all-pairs cost of comparing every depth return. A missed pair abstains.
CELLS_PER_AXIS = 16


def observed_depth_witness(
    x, y, z, ray_radius, click_z, click_ray_radius, reference_height, limits,
):
    """Return bounds for one observed pair that excludes all allowed planes."""
    depth_error = limits.depth_error_m
    radius = limits.footprint_radius_m
    # Depth changes both axial height and horizontal backprojection. A common
    # camera translation cancels. The rotation operator changes a difference
    # vector by at most min(2, theta) times its length; the Euler L1 bound for
    # theta is at most sqrt(3) times the configured roll/pitch/yaw L2 bound.
    rotation_scale = min(2.0, sqrt(3) * limits.max_attitude_offset_rad)
    point_xy_error = ray_radius * depth_error
    point_xyz_error = np.hypot(point_xy_error, depth_error)
    click_xy_error = click_ray_radius * depth_error
    click_xyz_error = hypot(click_xy_error, depth_error)
    radial_distance = np.hypot(x, y)
    center_rotation_error = rotation_scale * (
        np.hypot(radial_distance, z - click_z) + point_xyz_error + click_xyz_error
    )
    radius_upper = radial_distance + point_xy_error + click_xy_error + center_rotation_error
    # Include the world-coordinate scale before subtracting the click location,
    # so a floating-point tie is not promoted to negative evidence.
    relative_rounding = 64 * np.finfo(np.float64).eps
    coordinate_scale = max(
        abs(reference_height), abs(limits.min_surface_z_m), abs(limits.max_surface_z_m),
        click_ray_radius * abs(reference_height - click_z),
    )
    rounding_guard = 1e-9 * max(1.0, radius) + relative_rounding * coordinate_scale
    interior = np.isfinite(z) & (radius_upper + rounding_guard < radius)
    if np.count_nonzero(interior) < 2:
        return None

    x, y, z = x[interior], y[interior], z[interior]
    xy_error, xyz_error = point_xy_error[interior], point_xyz_error[interior]
    cell_width = 2 * radius / CELLS_PER_AXIS
    column = np.floor((x + radius) / cell_width).astype(int).clip(0, CELLS_PER_AXIS - 1)
    row = np.floor((y + radius) / cell_width).astype(int).clip(0, CELLS_PER_AXIS - 1)
    cells = row * CELLS_PER_AXIS + column
    sorted_points = np.lexsort((z, cells))
    cuts = np.flatnonzero(np.diff(cells[sorted_points])) + 1
    lowest = sorted_points[np.r_[0, cuts]]
    highest = sorted_points[np.r_[cuts - 1, len(sorted_points) - 1]]
    slope_limit = tan(radians(limits.max_slope_deg))

    # If two returns were within relief r of a plane with slope <= m, their
    # rise could not exceed m times their separation plus 2r.
    for top in highest:
        distance = np.hypot(x[top] - x[lowest], y[top] - y[lowest])
        rise = z[top] - z[lowest]
        rotation_error = rotation_scale * (
            np.hypot(distance, rise) + xyz_error[top] + xyz_error[lowest]
        )
        horizontal_upper = distance + xy_error[top] + xy_error[lowest] + rotation_error
        rise_lower = rise - 2 * depth_error - rotation_error
        max_allowed = slope_limit * horizontal_upper + 2 * limits.max_relief_m
        margin = rise_lower - max_allowed
        best = int(np.argmax(margin))
        pair_guard = rounding_guard + relative_rounding * max(
            abs(rise_lower[best]), abs(max_allowed[best]),
        )
        if margin[best] > pair_guard:
            return {
                "witness_min_rise_m": float(rise_lower[best]),
                "witness_max_horizontal_separation_m": float(horizontal_upper[best]),
                "witness_max_allowed_rise_m": float(max_allowed[best]),
            }
    return None
