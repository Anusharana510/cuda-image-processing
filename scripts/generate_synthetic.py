#!/usr/bin/env python3
"""Generates a deterministic set of low-contrast synthetic PGM test images.

Uses only the Python standard library so it runs in any lab environment.
Each image mixes a gradient, a sinusoidal texture, random shapes and noise,
then squeezes the result into a narrow intensity band so that histogram
equalization and edge detection have visible work to do.

Example:
    python3 scripts/generate_synthetic.py --out data/input --count 200
"""

import argparse
import math
import os
import random


def make_image(rng, width, height):
    """Returns a bytearray of width*height 8-bit pixels."""
    low = rng.randint(40, 140)
    span = rng.randint(30, 70)  # Narrow band -> low contrast.
    angle = rng.uniform(0, math.pi)
    gx, gy = math.cos(angle), math.sin(angle)
    freq = rng.uniform(0.02, 0.12)
    tex_amp = rng.uniform(0.05, 0.25)
    noise_amp = rng.uniform(0.0, 0.08)

    shapes = []
    for _ in range(rng.randint(3, 9)):
        kind = rng.choice(("circle", "rect"))
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        size = rng.uniform(0.05, 0.3) * min(width, height)
        level = rng.uniform(0.0, 1.0)
        shapes.append((kind, cx, cy, size, level))

    pixels = bytearray(width * height)
    norm = 1.0 / (width * abs(gx) + height * abs(gy) + 1e-9)
    for y in range(height):
        row = y * width
        for x in range(width):
            value = 0.6 * ((x * gx + y * gy) * norm % 1.0)
            value += tex_amp * math.sin(freq * (x + 0.7 * y))
            for kind, cx, cy, size, level in shapes:
                if kind == "circle":
                    inside = (x - cx) ** 2 + (y - cy) ** 2 < size * size
                else:
                    inside = abs(x - cx) < size and abs(y - cy) < size * 0.6
                if inside:
                    value = 0.5 * value + 0.5 * level
            value += noise_amp * (rng.random() - 0.5)
            value = min(max(value, 0.0), 1.0)
            pixels[row + x] = int(low + value * span)
    return pixels


def write_pgm(path, width, height, pixels):
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/input", help="output folder")
    parser.add_argument("--count", type=int, default=200, help="images")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    for i in range(args.count):
        pixels = make_image(rng, args.width, args.height)
        write_pgm(os.path.join(args.out, "synthetic_%04d.pgm" % i),
                  args.width, args.height, pixels)
        if (i + 1) % 25 == 0:
            print("generated %d/%d" % (i + 1, args.count), flush=True)
    print("wrote %d images to %s" % (args.count, args.out))


if __name__ == "__main__":
    main()
