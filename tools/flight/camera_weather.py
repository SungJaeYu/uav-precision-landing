"""Deterministic synthetic weather for simulated RGB888 camera frames."""

from dataclasses import dataclass
from functools import lru_cache

CAMERA_WEATHER_PROFILES = ("clear", "rain", "fog", "lowlight")
CAMERA_WEATHER_VERSION = 2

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


def _apply_rain_droplets(result):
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


def apply_camera_weather(rgb, profile, captured_ns, *, rain_view=_DEFAULT_RAIN_VIEW,
                         wet_lens=True):
    """Return weather-affected uint8 RGB pixels at the supplied capture time.

    Offline rain defaults to a level downward camera at 2.8 m, with square
    pixels and a focal length of 600 px at 640 px image width. Pass a RainView for
    camera-specific projection, or None when the live camera pose is unavailable.
    Rain assumes a wet lens unless wet_lens=False.

    `rgb` is an H×W×3 RGB888 array. Clear returns the original array unchanged.
    Other profiles return a new array without mutating the source.
    """
    if profile == "clear":
        return rgb
    if profile == "rain":
        if rain_view is _DEFAULT_RAIN_VIEW:
            height, width = rgb.shape[:2]
            focal_px = 600 * width / 640
            rain_view = RainView(
                (0.0, 0.0, 2.8),
                ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
                focal_px, focal_px, width / 2, height / 2,
            )
        result = rgb.copy() if rain_view is None else _rain_streaks(rgb, captured_ns, rain_view)
        return _apply_rain_droplets(result) if wet_lens else result
    if profile == "fog":
        return _fog_image(rgb)
    if profile == "lowlight":
        return _lowlight_image(rgb, captured_ns)
    raise ValueError(f"unknown camera weather profile: {profile}")
