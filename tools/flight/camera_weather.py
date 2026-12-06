"""Deterministic image-space weather for simulated RGB888 camera frames."""

from functools import lru_cache

CAMERA_WEATHER_PROFILES = ("clear", "rain", "fog", "lowlight")
CAMERA_WEATHER_VERSION = 1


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


def _rain_image(rgb, captured_ns):
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    rng = np.random.default_rng(2409)
    count = 100
    x = rng.integers(width, size=count)
    y = rng.integers(height, size=count)
    lengths = rng.integers(13, 39, size=count) * height / 480
    speeds = rng.integers(370, 810, size=count) * height / 480
    seconds = captured_ns / 1_000_000_000
    x = (x + seconds * speeds * 0.22) % width
    y = (y + seconds * speeds) % height

    streaks = np.zeros((height, width), dtype=np.uint8)
    for start_x, start_y, length in zip(x, y, lengths):
        cv2.line(streaks, (int(start_x), int(start_y)),
                 (int(start_x + 0.22 * length), int(start_y + length)), 112,
                 lineType=cv2.LINE_AA)
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0.6)
    result = cv2.add(rgb, cv2.cvtColor(streaks, cv2.COLOR_GRAY2RGB))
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


def apply_camera_weather(rgb, profile, captured_ns):
    """Return uint8 RGB pixels using only the source image and its capture timestamp.

    `rgb` is an H×W×3 RGB888 array. Clear returns the original array unchanged.
    Other profiles return a new array without mutating the source.
    """
    if profile == "clear":
        return rgb
    if profile == "rain":
        return _rain_image(rgb, captured_ns)
    if profile == "fog":
        return _fog_image(rgb)
    if profile == "lowlight":
        return _lowlight_image(rgb, captured_ns)
    raise ValueError(f"unknown camera weather profile: {profile}")
