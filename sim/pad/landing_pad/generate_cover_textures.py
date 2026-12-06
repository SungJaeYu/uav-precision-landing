"""Bake pad-cover albedos from aruco.png using NumPy and Pillow."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


MATERIALS = Path(__file__).resolve().parent / "materials"
SIZE = 1100  # 1 pixel per mm over the 1.1 m platform top.
MARKER_SIZE = 480
MARKER_START = (SIZE - MARKER_SIZE) // 2
MARKER_END = MARKER_START + MARKER_SIZE


def noise(size, rng):
    source = Image.fromarray(rng.integers(0, 256, (size, size), dtype=np.uint8))
    return np.asarray(source.resize((SIZE, SIZE), Image.Resampling.BICUBIC)) / 255 - 0.5


def paint(base, color, coverage):
    coverage = np.clip(coverage, 0, 1)[..., None]
    return base * (1 - coverage) + color * coverage


def save(texture, image):
    Image.fromarray(np.uint8(np.clip(np.rint(image), 0, 255))).save(
        MATERIALS / f"cover_{texture}.png", optimize=True
    )


def leaves(base, rng):
    leaf_layer = Image.new("RGBA", (SIZE, SIZE))
    shadow_layer = Image.new("L", (SIZE, SIZE))
    palette = [(146, 88, 41), (169, 104, 46), (124, 61, 30), (179, 125, 53)]
    for index in range(80):
        length = rng.integers(32, 102)
        width = length * rng.uniform(0.20, 0.52)
        angle = rng.uniform(0, 2 * np.pi)
        center = rng.normal((665, 590), (152, 142)) if index < 52 else rng.uniform(0, SIZE, 2)

        def point(along, across):
            x = along * length
            y = across * width
            return (
                center[0] + x * np.cos(angle) - y * np.sin(angle),
                center[1] + x * np.sin(angle) + y * np.cos(angle),
            )

        upper = [point(u, v) for u, v in [
            (-0.5, 0), (-0.36, 0.25), (-0.2, 0.43), (0.02, 0.5),
            (0.19, 0.39), (0.37, 0.22), (0.5, 0),
        ]]
        lower = [point(u, v) for u, v in [
            (0.37, -0.18), (0.19, -0.35), (0.02, -0.46), (-0.2, -0.49),
            (-0.36, -0.32),
        ]]
        ImageDraw.Draw(shadow_layer).polygon([(x + 3, y + 4) for x, y in upper + lower], fill=120)
        draw = ImageDraw.Draw(leaf_layer)
        color = palette[rng.integers(len(palette))]
        draw.polygon(upper, fill=(*color, 255))
        draw.polygon([upper[0], upper[-1], *lower],
                     fill=(*(int(0.83 * channel) for channel in color), 255))
        vein = tuple(min(channel + 14, 255) for channel in color)
        draw.line([point(-0.62, 0), point(0.43, 0)], fill=(*vein, 255), width=1)
        for start in (-0.25, -0.1, 0.05, 0.20):
            for side in (-1, 1):
                draw.line([point(start, 0), point(start + 0.16, side * 0.27)],
                          fill=(*vein, 255), width=1)
    shadow = np.asarray(shadow_layer.filter(ImageFilter.GaussianBlur(2))) / 255
    image = np.asarray(leaf_layer)
    return paint(base * (1 - shadow[..., None]), image[..., :3], image[..., 3] / 255)


def main():
    rng = np.random.default_rng(2814)
    # Feather the clean margin into the platform so puddles do not reveal a
    # second high-contrast square outside the actual ArUco border.
    offset = np.abs(np.arange(SIZE) - (SIZE - 1) / 2)
    edge_distance = np.maximum(offset[:, None], offset[None, :]) - MARKER_SIZE / 2
    margin = 88 * np.clip(1 - edge_distance / 95, 0, 1)
    base = np.repeat((166 + margin)[..., None], 3, axis=2)
    marker = Image.open(MATERIALS / "aruco.png").convert("L").resize(
        (MARKER_SIZE, MARKER_SIZE), Image.Resampling.NEAREST
    )
    base[MARKER_START:MARKER_END, MARKER_START:MARKER_END] = np.asarray(marker)[..., None]
    grain = noise(190, rng)
    broad = noise(9, rng)
    detail = noise(39, rng)
    base += (2 * grain + 2 * detail)[..., None]

    puddles = np.clip((broad + 0.06 * detail - 0.12) * 55, 0, 1)
    wet = base * (0.83 - 0.18 * puddles[..., None])
    wet += (8 * puddles + 10 * detail + 4 * grain)[..., None]
    save("wet", wet)

    x, y = np.meshgrid(np.linspace(-0.55, 0.55, SIZE), np.linspace(-0.55, 0.55, SIZE))
    snow_edge = (0.17 - x + 0.33 * y) - 0.22 * broad - 0.04 * detail
    # Windblown drift across one marker edge, with irregular exposed islands.
    coverage = np.clip((-snow_edge + 0.035 * detail) * 160, 0, 1)
    snow = np.array([229, 235, 240]) + (18 * broad + 16 * detail + 12 * grain)[..., None]
    save("snow", paint(base, snow, coverage))
    # A shallower drift crosses a short length of the marker border.
    light_coverage = np.clip((-snow_edge + 0.035 * detail - 0.105) * 160, 0, 1)
    save("snow-light", paint(base, snow, light_coverage))
    save("snow-full", snow)
    save("leaves", leaves(base, rng))


if __name__ == "__main__":
    main()
