"""Deterministic synthetic weather for simulated RGB888 camera frames."""

from dataclasses import dataclass
from functools import lru_cache
from math import sin, tau

CAMERA_WEATHER_PROFILES = ("clear", "rain", "fog", "lowlight", "snow")
CAMERA_WEATHER_VERSION = 2
CAMERA_VIBRATION_PROFILES = ("off", "micro")

_VIBRATION_EXPOSURE_S = 0.008
_VIBRATION_SAMPLE_COUNT = 3
# Horizontal pixels at 640 px, vertical pixels at 640 px, and roll degrees.
_VIBRATION_AMPLITUDES = (1.8, 1.2, 0.12)
_VIBRATION_FREQUENCIES_HZ = (31.0, 43.0, 37.0)
_VIBRATION_PHASES_RAD = (0.0, 0.9, 1.4)
_SNOW_COUNT = 1400
_SNOW_SEED = 2410
_SNOW_FALL_M_S = (0.4, 1.4)
_SNOW_RADIUS_M = (0.002, 0.006)

_DEFAULT_RAIN_VIEW = object()
_RAIN_TILE_M = 8.0
_RAIN_GROUND_M = 0.025
_RAIN_COLUMN_M = 12.0
_RAIN_NEAR_M = 0.25
_RAIN_FAR_M = 10.0
_RAIN_EXPOSURE_S = 0.012


@dataclass(frozen=True)
class RainView:
    """Pinhole camera with optical right/down/forward axes in Gazebo ENU.

    The rows of optical_to_enu convert a column vector in optical coordinates
    into ENU. Intrinsics are in pixels and the optional wind uses its east and
    north components in metres per second.
    """

    origin_enu_m: tuple[float, float, float]
    optical_to_enu: tuple[tuple[float, float, float], ...]
    fx: float
    fy: float
    cx: float
    cy: float
    wind_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)



@lru_cache(maxsize=4)
def _rain_droplets(height, width):
    import numpy as np

    # Normalized lens locations stay fixed while the scene and rain streaks move.
    # Cache only the small per-droplet maps, never the camera pixels.
    droplets = []
    for x, y, size in ((0.23, 0.31, 0.072), (0.58, 0.47, 0.051),
                       (0.77, 0.27, 0.060), (0.42, 0.71, 0.064),
                       (0.85, 0.70, 0.084)):
        radius = max(2, round(size * min(height, width)))
        cx, cy = round(x * width), round(y * height)
        left, top = max(0, cx - radius), max(0, cy - radius)
        right, bottom = min(width, cx + radius + 1), min(height, cy + radius + 1)
        dx, dy = np.meshgrid(
            np.arange(left, right, dtype=np.float32) - cx,
            np.arange(top, bottom, dtype=np.float32) - cy,
        )
        distance = np.hypot(dx, dy) / radius
        alpha = np.clip((1.0 - distance) * 8.0, 0.0, 1.0)
        # Compression toward the droplet center shifts the apparent scene detail.
        scale = 1.0 - 0.55 * np.maximum(0.0, 1.0 - distance**2)
        droplets.append((
            (slice(top, bottom), slice(left, right)),
            dx * scale + cx,
            dy * scale + cy,
            (0.80 * alpha)[..., None],
            (22.0 * np.maximum(0.0, 1.0 - distance))[..., None],
        ))
    return droplets


@lru_cache(maxsize=1)
def _rain_particles():
    import numpy as np

    rng = np.random.default_rng(2409)
    count = 2400
    positions = rng.uniform(0.0, (_RAIN_TILE_M, _RAIN_TILE_M, _RAIN_COLUMN_M),
                            size=(count, 3))
    fall_speeds = rng.uniform(5.0, 9.0, size=count)
    return positions, fall_speeds


def _project_rain_segments(top, bottom, view):
    import numpy as np

    # With point arrays stored as rows, multiplying by the optical-to-ENU
    # matrix performs the inverse rotation from ENU into the optical frame.
    rotation = np.asarray(view.optical_to_enu)
    start = (top - view.origin_enu_m) @ rotation
    end = (bottom - view.origin_enu_m) @ rotation
    visible = ((top[:, 2] > _RAIN_GROUND_M) & (bottom[:, 2] > _RAIN_GROUND_M)
               & (start[:, 2] >= _RAIN_NEAR_M) & (start[:, 2] <= _RAIN_FAR_M)
               & (end[:, 2] >= _RAIN_NEAR_M) & (end[:, 2] <= _RAIN_FAR_M))
    start, end = start[visible], end[visible]
    focal = np.array([view.fx, view.fy])
    center = np.array([view.cx, view.cy])
    return (start[:, :2] / start[:, 2:3] * focal + center,
            end[:, :2] / end[:, 2:3] * focal + center,
            (start[:, 2] + end[:, 2]) * 0.5)


def _rain_streaks(rgb, captured_ns, view):
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    positions, fall_speeds = _rain_particles()
    seconds = captured_ns / 1_000_000_000
    wind_east, wind_north, _ = view.wind_enu_m_s
    velocity = np.column_stack((np.full_like(fall_speeds, wind_east),
                                np.full_like(fall_speeds, wind_north), -fall_speeds))

    # Reuse a finite world-aligned pattern in the camera tile and its neighbours.
    center = np.floor(np.asarray(view.origin_enu_m[:2]) / _RAIN_TILE_M)
    tiles = np.array([(east, north) for east in (-1, 0, 1) for north in (-1, 0, 1)])
    top = (positions + seconds * velocity) % (_RAIN_TILE_M, _RAIN_TILE_M, _RAIN_COLUMN_M)
    top[:, :2] += _RAIN_TILE_M * center
    top[:, 2] += _RAIN_GROUND_M
    copies = np.broadcast_to(top, (len(tiles), *top.shape)).copy()
    copies[:, :, :2] += _RAIN_TILE_M * tiles[:, None, :]
    bottom = copies + _RAIN_EXPOSURE_S * velocity
    starts, ends, depths = _project_rain_segments(
        copies.reshape(-1, 3), bottom.reshape(-1, 3), view,
    )
    visible = np.all((np.maximum(starts, ends) >= 0)
                     & (np.minimum(starts, ends) < (width, height)), axis=1)
    streaks = np.zeros((height, width), dtype=np.uint8)
    # Use fractional coordinates so the short axis-adjacent streaks stay short.
    # Draw far drops first so nearby drops retain their strength at crossings.
    order = np.flatnonzero(visible)
    order = order[np.argsort(-depths[order])]
    for index in order:
        start = tuple(np.rint(starts[index] * 16).astype(int))
        end = tuple(np.rint(ends[index] * 16).astype(int))
        strength = round(125 / (1 + 0.35 * depths[index]))
        cv2.line(streaks, start, end, strength, lineType=cv2.LINE_AA, shift=4)
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0.6)
    return cv2.add(rgb, cv2.cvtColor(streaks, cv2.COLOR_GRAY2RGB))


def apply_rain_lens(result):
    """Apply lens-fixed rain droplets to a writable RGB frame in place."""
    import cv2
    import numpy as np

    height, width = result.shape[:2]
    for region, map_x, map_y, alpha, veil in _rain_droplets(height, width):
        distorted = cv2.remap(result, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        blurred = cv2.GaussianBlur(distorted, (7, 7), 1.7)
        result[region] = np.clip(result[region] * (1.0 - alpha)
                                 + (blurred + veil) * alpha, 0, 255).astype(np.uint8)
    return result


def _fog_image(rgb):
    import numpy as np

    # Smoothly vary the amount of veiling light across the image.
    transmission = np.linspace(0.40, 0.65, rgb.shape[0], dtype=np.float32)[:, None, None]
    return np.rint(rgb * transmission + 224.0 * (1.0 - transmission)).astype(np.uint8)


def _lowlight_image(rgb, captured_ns):
    import cv2
    import numpy as np

    rng = np.random.default_rng(captured_ns % (1 << 64))
    dimmed = cv2.convertScaleAbs(rgb, alpha=0.30)
    # A per-pixel luminance term plus per-channel read noise scales to RGB888.
    luminance_noise = rng.normal(0.0, 6.0, rgb.shape[:2]).astype(np.int16)
    read_noise = rng.integers(-3, 4, rgb.shape, dtype=np.int16)
    return np.clip(dimmed + luminance_noise[..., None] + read_noise, 0, 255).astype(np.uint8)


def vibration_metadata(profile):
    return {
        "profile": profile,
        "model": "image-plane mount rotation and displacement",
        "activation": "continuous, including while the vehicle is stationary",
        "exposure_s": _VIBRATION_EXPOSURE_S,
        "exposure_samples": _VIBRATION_SAMPLE_COUNT,
        "translation_amplitude_px_at_width_640": _VIBRATION_AMPLITUDES[:2],
        "roll_amplitude_deg": _VIBRATION_AMPLITUDES[2],
        "frequency_hz": _VIBRATION_FREQUENCIES_HZ,
        "phase_rad": _VIBRATION_PHASES_RAD,
    }


def snow_metadata():
    return {
        "model": "airborne flakes projected from Gazebo ENU",
        "seed": _SNOW_SEED,
        "particles_per_tile": _SNOW_COUNT,
        "tile_size_m": (_RAIN_TILE_M, _RAIN_TILE_M, _RAIN_COLUMN_M),
        "fall_speed_m_s": _SNOW_FALL_M_S,
        "flake_radius_m": _SNOW_RADIUS_M,
    }


def apply_camera_vibration(rgb, profile, captured_ns):
    """Average warped RGB frames at exposure-bin midpoints around the stamp."""
    if profile == "off":
        return rgb
    if profile != "micro":
        raise ValueError(f"unknown camera vibration profile: {profile}")

    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    center = ((width - 1) / 2, (height - 1) / 2)
    scale = width / 640
    seconds = captured_ns / 1_000_000_000
    exposure_sum = np.zeros(rgb.shape, dtype=np.float32)
    for sample in range(_VIBRATION_SAMPLE_COUNT):
        offset = ((sample + 0.5) / _VIBRATION_SAMPLE_COUNT - 0.5) * _VIBRATION_EXPOSURE_S
        dx, dy, roll = (
            amplitude * sin(tau * frequency * (seconds + offset) + phase)
            for amplitude, frequency, phase in zip(
                _VIBRATION_AMPLITUDES, _VIBRATION_FREQUENCIES_HZ, _VIBRATION_PHASES_RAD,
            )
        )
        transform = cv2.getRotationMatrix2D(center, roll, 1.0)
        transform[:, 2] += (scale * dx, scale * dy)
        warped = cv2.warpAffine(rgb, transform, (width, height), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
        cv2.accumulate(warped, exposure_sum)
    return cv2.convertScaleAbs(exposure_sum, alpha=1 / _VIBRATION_SAMPLE_COUNT)


@lru_cache(maxsize=1)
def _snow_particles():
    import numpy as np

    rng = np.random.default_rng(_SNOW_SEED)
    return (
        rng.uniform(0.0, (_RAIN_TILE_M, _RAIN_TILE_M, _RAIN_COLUMN_M),
                    size=(_SNOW_COUNT, 3)),
        rng.uniform(*_SNOW_FALL_M_S, size=_SNOW_COUNT),
        rng.uniform(0.15, 0.65, size=_SNOW_COUNT),
        rng.uniform(0, tau, size=_SNOW_COUNT),
        rng.uniform(*_SNOW_RADIUS_M, size=_SNOW_COUNT),
    )


def _snow_image(rgb, captured_ns, view):
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    seconds = captured_ns / 1_000_000_000
    positions, fall, flutter, phase, sizes = _snow_particles()
    east, north, _ = view.wind_enu_m_s
    drift = np.column_stack((east * seconds + 0.12 * np.sin(tau * flutter * seconds + phase),
                             north * seconds + 0.08 * np.cos(tau * flutter * seconds + phase),
                             -fall * seconds))
    points = (positions + drift) % (_RAIN_TILE_M, _RAIN_TILE_M, _RAIN_COLUMN_M)
    points[:, 2] += _RAIN_GROUND_M
    center = np.floor(np.asarray(view.origin_enu_m[:2]) / _RAIN_TILE_M)
    tiles = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    copies = np.broadcast_to(points, (len(tiles), *points.shape)).copy()
    copies[:, :, :2] += _RAIN_TILE_M * (center + tiles[:, None, :])
    points = copies.reshape(-1, 3)
    optical = (points - view.origin_enu_m) @ np.asarray(view.optical_to_enu)
    depths = optical[:, 2]
    in_depth = ((depths >= _RAIN_NEAR_M) & (depths <= _RAIN_FAR_M)
                & (points[:, 2] > _RAIN_GROUND_M))
    depths = depths[in_depth]
    pixels = optical[in_depth, :2] / depths[:, None] * (view.fx, view.fy) + (view.cx, view.cy)
    radii = np.tile(sizes, len(tiles))[in_depth] * min(view.fx, view.fy) / depths
    visible = np.all((pixels + radii[:, None] >= 0)
                     & (pixels - radii[:, None] < (width, height)), axis=1)
    order = np.flatnonzero(visible)
    order = order[np.argsort(-depths[order])]
    opacity = np.zeros((height, width), dtype=np.uint8)
    for index in order:
        px, py = pixels[index]
        cv2.circle(opacity, (round(px * 16), round(py * 16)),
                   max(1, round(radii[index] * 16)), round(165 / (1 + 0.25 * depths[index])), -1,
                   lineType=cv2.LINE_AA, shift=4)
    alpha = opacity[:, :, None].astype(np.float32) / 255
    return np.rint(rgb + alpha * (242.0 - rgb)).astype(np.uint8)


def apply_camera_weather(rgb, profile, captured_ns, *, rain_view=_DEFAULT_RAIN_VIEW,
                         wet_lens=True):
    """Return weather-affected uint8 RGB pixels at the supplied capture time.

    Offline rain and snow default to a level downward camera at 2.8 m, with square
    pixels and a focal length of 600 px at 640 px image width. Pass a RainView for
    camera-specific projection, or None to omit airborne particles when the live
    camera pose is unavailable.
    Rain assumes a wet lens unless wet_lens=False.

    `rgb` is an H×W×3 RGB888 array. Clear returns the original array unchanged.
    Other profiles return a new array without mutating the source.
    """
    if profile == "clear":
        return rgb
    if profile in ("rain", "snow"):
        if rain_view is _DEFAULT_RAIN_VIEW:
            height, width = rgb.shape[:2]
            focal_px = 600 * width / 640
            rain_view = RainView(
                (0.0, 0.0, 2.8),
                ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
                focal_px, focal_px, width / 2, height / 2,
            )
        if profile == "snow":
            return rgb.copy() if rain_view is None else _snow_image(rgb, captured_ns, rain_view)
        result = rgb.copy() if rain_view is None else _rain_streaks(rgb, captured_ns, rain_view)
        return apply_rain_lens(result) if wet_lens else result
    if profile == "fog":
        return _fog_image(rgb)
    if profile == "lowlight":
        return _lowlight_image(rgb, captured_ns)
    raise ValueError(f"unknown camera weather profile: {profile}")
