"""Bake a tileable winter albedo from the bundled Poly Haven field photograph."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


MATERIALS = Path(__file__).resolve().parent / "materials"


def tileable_noise(image_size, grid_size, rng):
    samples = rng.integers(0, 256, (grid_size, grid_size), dtype=np.uint8)
    # Wrap the control points so interpolation continues through the UV seams.
    padding = 2
    padded = Image.fromarray(np.pad(samples, padding, mode="wrap"))
    margin = padding * (image_size // grid_size)
    scaled = padded.resize((image_size + 2 * margin,) * 2, Image.Resampling.BICUBIC)
    return np.asarray(scaled, dtype=np.float32)[margin:-margin, margin:-margin] / 255 - 0.5


def main():
    with Image.open(MATERIALS / "aerial_grass_rock_diff_2k.jpg") as source:
        image = source.convert("RGB")
    photo = np.asarray(image, dtype=np.float32)
    rng = np.random.default_rng(736)
    size = image.width
    drifts = tileable_noise(size, 8, rng)
    edges = tileable_noise(size, 32, rng)
    grains = tileable_noise(size, 128, rng)
    terrain_luma = photo @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    local_luma = np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(3)),
                            dtype=np.float32)
    relief = np.clip(terrain_luma - local_luma, -45, 45)

    # Retain the photo's rocks and roots along the ragged snow margins.
    accumulation = drifts + 0.46 * edges + 0.16 * grains - 0.003 * relief
    coverage = np.clip((accumulation + 0.076) * 14, 0, 1)[..., None]
    dormant = 0.70 * photo + 0.30 * terrain_luma[..., None]
    dormant *= np.array([1.08, 1.02, 0.96], dtype=np.float32)
    snow_tone = 17 * drifts + 16 * grains + 0.27 * relief + 0.16 * (local_luma - 108)
    snow = np.array([223, 227, 232], dtype=np.float32) + snow_tone[..., None]
    winter = dormant * (1 - coverage) + snow * coverage
    Image.fromarray(np.uint8(np.clip(np.rint(winter), 0, 255))).save(
        MATERIALS / "aerial_grass_rock_snow_diff_2k.jpg", quality=88, optimize=True,
    )


if __name__ == "__main__":
    main()
