"""Generate a repeatable 2 m field tile with grass, clumps and dry patches."""

from math import cos, pi, sin
from pathlib import Path
from random import Random
from struct import pack
from zlib import compress, crc32


SIZE = 512
BASE = (81, 100, 49)


def noise(random, cells, amplitude):
    lattice = [[random.randint(-amplitude, amplitude) for _ in range(cells)]
               for _ in range(cells)]
    coordinates = []
    for position in range(SIZE):
        cell, remainder = divmod(position * cells, SIZE)
        t = remainder / SIZE
        coordinates.append((cell, (cell + 1) % cells, t * t * (3 - 2 * t)))

    for y, next_y, ty in coordinates:
        for x, next_x, tx in coordinates:
            top = lattice[y][x] * (1 - tx) + lattice[y][next_x] * tx
            bottom = lattice[next_y][x] * (1 - tx) + lattice[next_y][next_x] * tx
            yield top * (1 - ty) + bottom * ty


def paint(tile, x, y, color, opacity):
    offset = ((y % SIZE) * SIZE + x % SIZE) * 3
    for channel, value in enumerate(color, offset):
        tile[channel] = round(tile[channel] * (1 - opacity) + value * opacity)


def dry_patch(tile, random, center_x, center_y, radius, angle):
    # Broken rectangular edges and dark soil make strong corners at camera
    # resolution. These are solid irregular patches with no encoded cells.
    c, s = cos(angle), sin(angle)
    for y in range(-2 * radius, 2 * radius + 1):
        for x in range(-2 * radius, 2 * radius + 1):
            u, v = x * c + y * s, y * c - x * s
            edge = max(abs(u), abs(v) * 1.2)
            if edge > radius + random.uniform(-4, 4):
                continue
            if v < -abs(u) * 0.35 - radius * 0.18:
                color = (45, 42, 27)
            else:
                color = (159, 134, 75)
            paint(tile, center_x + x, center_y + y, color,
                  random.uniform(0.43, 0.85))


def blade(tile, random, x, y, length, colors):
    angle = random.random() * 2 * pi
    dx, dy = cos(angle), sin(angle)
    color = random.choice(colors)
    for step in range(length):
        paint(tile, round(x + step * dx), round(y + step * dy), color,
              0.85 - 0.5 * step / length)


def chunk(kind, data):
    return pack(">I", len(data)) + kind + data + pack(">I", crc32(kind + data))


def main():
    random = Random(561)
    layers = [noise(random, cells, amplitude)
              for cells, amplitude in ((4, 16), (12, 13), (45, 8))]
    tile = bytearray()
    for sample in zip(*layers):
        detail = sum(sample) + random.uniform(-5, 5)
        tile.extend(round(base + detail * weight)
                    for base, weight in zip(BASE, (0.92, 1, 0.65)))

    for x, y, radius, angle in ((96, 113, 39, 0.31), (353, 357, 29, -0.44),
                                (492, 232, 21, 0.60)):
        dry_patch(tile, random, x, y, radius, angle)

    grass = ((46, 65, 30), (69, 93, 43), (113, 131, 61), (147, 149, 70))
    for _ in range(28500):
        x, y = random.randrange(SIZE), random.randrange(SIZE)
        blade(tile, random, x, y, random.randint(2, 6), grass)

    clump = ((42, 59, 27), (72, 99, 45), (125, 137, 63), (161, 151, 83))
    for _ in range(110):
        x, y = random.randrange(SIZE), random.randrange(SIZE)
        spread = random.uniform(3, 11)
        for _ in range(random.randint(30, 75)):
            blade(tile, random, random.gauss(x, spread), random.gauss(y, spread),
                  random.randint(3, 12), clump)

    stride = SIZE * 3
    rows = b"".join(b"\0" + tile[start:start + stride]
                    for start in range(0, len(tile), stride))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", compress(rows, level=9))
    png += chunk(b"IEND", b"")
    output = Path(__file__).with_name("materials") / "grass.png"
    output.parent.mkdir(exist_ok=True)
    output.write_bytes(png)


if __name__ == "__main__":
    main()
