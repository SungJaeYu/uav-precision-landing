"""Calibrated pinhole rendering. The oracle never enters a recording."""

import numpy as np

FAMILIES = {
    "plain": ("suitable", "suitable"),
    "gentle": ("suitable", "suitable"),
    "steep": ("unsuitable", "unsuitable"),
    "mixed-flat": ("suitable", "suitable"),
    "mixed-ramp": ("unsuitable", "unsuitable"),
    "ledge": ("unsuitable", "unsuitable"),
    "slope-limit": ("unknown", "unknown"),
    "smooth-flat": ("unknown", "suitable"),
    "smooth-steep": ("unknown", "unsuitable"),
    "no-baseline": ("unknown", "suitable"),
    "cropped": ("unknown", "unknown"),
    "covered": ("unknown", "unknown"),
    "sparse": ("unknown", "unknown"),
    "missing": ("unknown", "unknown"),
}
OPTICS = ("clear", "haze", "dim", "overcast", "smear", "exposure")
INTRINSICS = np.array([260.0, 260.0, 159.5, 109.5])
V, U = np.indices((220, 320), dtype=float)
RX = (U - INTRINSICS[2]) / INTRINSICS[0]
RY = (V - INTRINSICS[3]) / INTRINSICS[1]


def sample(table, x, y):
    """Continuous, tiled, band-limited world texture sampled at ray hits."""
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - i, y - j
    n = len(table)
    return (
        (1 - a) * (1 - b) * table[j % n, i % n]
        + a * (1 - b) * table[j % n, (i + 1) % n]
        + (1 - a) * b * table[(j + 1) % n, i % n]
        + a * b * table[(j + 1) % n, (i + 1) % n]
    )


def render(family, seed, optics):
    rng = np.random.default_rng(seed)
    px = int(rng.integers(227, 238)) if family != "cropped" else 312
    py = int(rng.integers(103, 117))
    base = rng.uniform(-0.05, 0.05)
    heights = np.array([3.0, 4.2, 5.0])
    if family == "no-baseline":
        heights[:] = heights[0]
    # Axis through the chosen point on the horizontal datum.
    angle = rng.uniform(-np.pi, np.pi)
    dx, dy = np.cos(angle), np.sin(angle)
    axis = RX * dx + RY * dy
    center = axis[py, px] * (heights[0] - base)
    degrees = {
        "gentle": 3,
        "steep": 18,
        "smooth-steep": 18,
        "slope-limit": 8,
        "mixed-flat": 18,
        "mixed-ramp": 18,
    }.get(family, 0)
    slope = np.tan(np.radians(degrees))
    join = center + {"mixed-flat": 0.80, "mixed-ramp": -0.80}.get(family, 0.0)
    noise = rng.uniform(-1, 1, (128, 128))
    frames = []
    for k, height in enumerate(heights):
        flat = np.full(axis.shape, height - base)
        depth = (height - base + slope * join) / (1 + slope * axis)
        if family.startswith("mixed"):
            depth = np.where(flat * axis < join, flat, depth)
        if family == "ledge":
            top = flat - 0.22
            # Closest of valid horizontal faces and the intervening vertical riser.
            with np.errstate(divide="ignore", invalid="ignore"):
                wall = join / axis
            depth = np.minimum.reduce(
                [
                    np.where(flat * axis <= join, flat, np.inf),
                    np.where(top * axis >= join, top, np.inf),
                    np.where((wall >= top) & (wall <= flat), wall, np.inf),
                ]
            )
        x, y = RX * depth, RY * depth
        intensity = (
            120 + 85 * sample(noise, x * 28, y * 28) + 28 * sample(noise, x * 7, y * 7)
        )
        if family.startswith("smooth") or family == "sparse":
            intensity.fill(140)
        if family == "covered":
            # Visible top of an opaque cover; no observation of its support.
            intensity = 88 + 20 * sample(noise, x * 32, y * 32)
        rgb = intensity[:, :, None] * np.array([1.05, 0.97, 0.86])
        if optics == "haze":
            rgb = 0.6 * rgb + 70
        elif optics == "dim":
            rgb = 0.55 * rgb
        elif optics == "overcast":
            rgb = rgb * np.array([0.82, 0.91, 1.05])
        elif optics == "smear":
            padded = np.pad(rgb, ((0, 0), (1, 1), (0, 0)), mode="edge")
            rgb = (padded[:, :-2] + 2 * padded[:, 1:-1] + padded[:, 2:]) / 4
        elif optics == "exposure":
            rgb = rgb * (1 + 0.06 * k)
        if family == "missing":
            rgb.fill(0)
        frames.append(np.clip(rgb, 0, 255).astype(np.uint8))
        if k == 0:
            reference = depth.astype(np.float32)
    if family in ("sparse", "missing"):
        reference[(U - px) ** 2 + (V - py) ** 2 < 90**2] = np.nan
    return (
        {
            "rgb_frames": np.stack(frames),
            "heights_m": heights,
            "intrinsics": INTRINSICS.copy(),
            "depth_m": reference,
        },
        (px, py),
    )
