"""Regenerate the original concrete albedo tile without external assets."""

from pathlib import Path
from random import Random

from PIL import Image


SIZE = 512


def main():
    random = Random(42)
    tile = Image.new("L", (SIZE, SIZE), 170)
    for cells, amplitude in ((5, 18), (15, 13), (44, 11), (128, 10)):
        # Wrap the coarse random lattice before interpolation so the tile repeats.
        lattice = Image.new("L", (3 * cells, 3 * cells))
        samples = [random.randint(128 - amplitude, 128 + amplitude)
                   for _ in range(cells * cells)]
        lattice.putdata([samples[(y % cells) * cells + x % cells]
                         for y in range(3 * cells) for x in range(3 * cells)])
        layer = lattice.resize((SIZE, SIZE), Image.Resampling.BICUBIC,
                               box=(cells, cells, 2 * cells, 2 * cells))
        tile.putdata([base + detail - 128 for base, detail in zip(
            tile.getdata(), layer.getdata())])
    tile.putdata([value + random.randint(-8, 8) for value in tile.getdata()])
    tile.convert("RGB").save(Path(__file__).with_name("materials") / "concrete.png")


if __name__ == "__main__":
    main()
