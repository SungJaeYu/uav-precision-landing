"""Axial plane sweep for a vertically translated, rectified nadir camera."""

import numpy as np


def reconstruct(frames, heights, intrinsics, limits, bounds):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("multi-frame geometry requires the assessment OpenCV extra") from error

    x0, y0, x1, y1 = bounds
    radius = 3
    height, width = frames[0].shape[:2]
    xx, yy = np.meshgrid(
        np.arange(x0 - radius, x1 + radius, dtype=np.float32),
        np.arange(y0 - radius, y1 + radius, dtype=np.float32),
    )
    core = np.s_[radius:-radius, radius:-radius]
    inside_reference = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    reference = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
    reference = cv2.remap(reference, xx, yy, cv2.INTER_NEAREST)
    window = (2 * radius + 1, 2 * radius + 1)
    reference_mean = cv2.boxFilter(reference, -1, window)[core]
    variance = cv2.boxFilter(reference ** 2, -1, window)[core] - reference_mean ** 2
    reference_std = np.sqrt(np.maximum(variance, 0))
    full_reference = cv2.boxFilter(inside_reference.astype(np.float32), -1, window)[core] > .999

    count = int(np.ceil((limits.max_surface_z_m - limits.min_surface_z_m) / limits.stereo_step_m))
    planes = np.linspace(limits.min_surface_z_m, limits.max_surface_z_m, count + 1)
    relative_x = xx - np.float32(intrinsics.cx)
    relative_y = yy - np.float32(intrinsics.cy)
    ray_radius_px = np.hypot(relative_x[core], relative_y[core])
    lower = np.full(ray_radius_px.shape, -np.inf)
    upper = np.full_like(lower, np.inf)
    common_support = full_reference & (variance >= 7.0 ** 2)
    reference_height = heights[0]

    for frame, height_m in zip(frames[1:], heights[1:]):
        if abs(height_m - reference_height) < 0.1:
            continue
        target = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        scales = (reference_height - planes) / (height_m - planes)
        observable = ray_radius_px * abs(scales[-1] - scales[0]) >= 2.0
        scores = np.empty((len(scales), *ray_radius_px.shape), dtype=np.float32)
        for index, scale in enumerate(scales):
            map_x = np.float32(intrinsics.cx) + relative_x * np.float32(scale)
            map_y = np.float32(intrinsics.cy) + relative_y * np.float32(scale)
            warped = cv2.remap(target, map_x, map_y, cv2.INTER_LINEAR)
            inside = (map_x >= 0) & (map_x < width - 1) & (map_y >= 0) & (map_y < height - 1)
            complete = cv2.boxFilter(inside.astype(np.float32), -1, window)[core] > .999
            warped_mean = cv2.boxFilter(warped, -1, window)[core]
            warped_variance = cv2.boxFilter(warped ** 2, -1, window)[core] - warped_mean ** 2
            warped_std = np.sqrt(np.maximum(warped_variance, 0))
            covariance = (cv2.boxFilter(reference * warped, -1, window)[core]
                          - reference_mean * warped_mean)
            texture = (warped_std >= 7) & (reference_std >= 7)
            correlation = np.divide(
                covariance, reference_std * warped_std,
                out=np.zeros_like(covariance), where=texture,
            )
            # ZNCC cancels a positive gain and offset between frames. The score
            # is RMS separation after scaling both patches to unit variance.
            score = np.sqrt(2 * np.maximum(0, 1 - correlation))
            scores[index] = np.where(complete & texture, score, np.inf)
        best = scores.min(axis=0)
        candidates = scores <= np.minimum(best + 0.025, 0.45)
        supported = observable & candidates.any(axis=0) & ~candidates[0] & ~candidates[-1]
        first = np.argmax(candidates, axis=0)
        last = count - np.argmax(candidates[::-1], axis=0)
        # Two separated ranges are ambiguous even when their best costs are similar.
        supported &= np.count_nonzero(candidates, axis=0) == last - first + 1
        margin = (planes[1] - planes[0]) / 2
        lower = np.maximum(lower, planes[first] - margin)
        upper = np.minimum(upper, planes[last] + margin)
        common_support &= supported

    common_support &= np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    lower = np.where(common_support, lower, 0)
    upper = np.where(common_support, upper, 0)
    return np.where(common_support, (lower + upper) / 2, np.nan), (upper - lower) / 2



def repeated_reference_score(frame, intrinsics, click, footprint_radius, far_depth):
    """Find a shared displaced match across spatially separated reference patches."""
    import cv2

    x, y = click
    height, width = frame.shape[:2]
    half_x = min(128, x, width - x - 1,
                 int(intrinsics.fx * footprint_radius / (np.sqrt(2) * far_depth)))
    half_y = min(128, y, height - y - 1,
                 int(intrinsics.fy * footprint_radius / (np.sqrt(2) * far_depth)))
    if min(half_x, half_y) < 18:
        return 0.0
    crop = cv2.cvtColor(
        frame[y - half_y:y + half_y + 1, x - half_x:x + half_x + 1],
        cv2.COLOR_RGB2GRAY,
    )
    offset_x, offset_y = round(half_x * 0.42), round(half_y * 0.42)
    patch_x, patch_y = half_x // 6, half_y // 6
    shift_x, shift_y = half_x - offset_x - patch_x, half_y - offset_y - patch_y
    scores = []
    for cy in (half_y - offset_y, half_y + offset_y):
        for cx in (half_x - offset_x, half_x + offset_x):
            patch = crop[cy - patch_y:cy + patch_y + 1, cx - patch_x:cx + patch_x + 1]
            if patch.std() < 7:
                continue
            search = crop[
                cy - patch_y - shift_y:cy + patch_y + shift_y + 1,
                cx - patch_x - shift_x:cx + patch_x + shift_x + 1,
            ]
            scores.append(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
    if len(scores) < 3:
        return 0.0
    shared = np.median(scores, axis=0)
    dy, dx = np.ogrid[-shift_y:shift_y + 1, -shift_x:shift_x + 1]
    independent_lag = np.hypot(dx / half_x, dy / half_y) >= 0.135
    return float(shared[independent_lag].max())
