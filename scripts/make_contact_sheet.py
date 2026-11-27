#!/usr/bin/env python3
"""Builds a PNG contact sheet (input | equalized | edges) as proof of execution.

Standard library only: PGM files are parsed by hand and the PNG is encoded
with zlib, so no Pillow/OpenCV is needed in the lab.

Example:
    python3 scripts/make_contact_sheet.py --input data/input \
        --output output --rows 8 --tile 160 --sheet output/contact_sheet.png
"""

import argparse
import os
import struct
import zlib


def read_pgm(path):
    """Returns (width, height, bytes) for a binary P5 PGM with maxval 255."""
    with open(path, "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    if tokens[0] != b"P5" or int(tokens[3]) != 255:
        raise ValueError("%s: only 8-bit P5 PGM is supported" % path)
    width, height = int(tokens[1]), int(tokens[2])
    pos += 1
    return width, height, data[pos:pos + width * height]


def resize_nearest(width, height, pixels, tile):
    """Nearest-neighbour resize to a tile x tile square."""
    out = bytearray(tile * tile)
    for y in range(tile):
        src_row = (y * height // tile) * width
        for x in range(tile):
            out[y * tile + x] = pixels[src_row + x * width // tile]
    return out


def write_png(path, width, height, gray):
    def chunk(tag, payload):
        body = tag + payload
        return (struct.pack(">I", len(payload)) + body +
                struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    raw = b"".join(b"\x00" + bytes(gray[y * width:(y + 1) * width])
                   for y in range(height))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                           8, 0, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/input")
    parser.add_argument("--output", default="output")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--tile", type=int, default=160)
    parser.add_argument("--gap", type=int, default=4)
    parser.add_argument("--sheet", default="output/contact_sheet.png")
    args = parser.parse_args()

    names = sorted(n[:-4] for n in os.listdir(os.path.join(args.output,
                                                           "edges"))
                   if n.endswith(".pgm"))
    if not names:
        raise SystemExit("no results in %s/edges" % args.output)
    # Spread the chosen rows across the whole batch.
    step = max(1, len(names) // args.rows)
    chosen = names[::step][:args.rows]

    tile, gap = args.tile, args.gap
    cols = 3
    sheet_w = cols * tile + (cols + 1) * gap
    sheet_h = len(chosen) * tile + (len(chosen) + 1) * gap
    sheet = bytearray([255]) * (sheet_w * sheet_h)

    for r, name in enumerate(chosen):
        sources = []
        for folder in (args.input, os.path.join(args.output, "equalized"),
                       os.path.join(args.output, "edges")):
            path = os.path.join(folder, name + ".pgm")
            if not os.path.exists(path):
                path = None
            sources.append(path)
        for c, path in enumerate(sources):
            if path is None:
                continue
            w, h, px = read_pgm(path)
            small = resize_nearest(w, h, px, tile)
            ox = gap + c * (tile + gap)
            oy = gap + r * (tile + gap)
            for y in range(tile):
                start = (oy + y) * sheet_w + ox
                sheet[start:start + tile] = small[y * tile:(y + 1) * tile]

    write_png(args.sheet, sheet_w, sheet_h, sheet)
    print("contact sheet (%d rows: input | equalized | edges) -> %s"
          % (len(chosen), args.sheet))


if __name__ == "__main__":
    main()
