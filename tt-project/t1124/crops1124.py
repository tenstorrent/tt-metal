"""t1124: the crops, strips and frame-change numbers RULE.txt asks for, from one exported clip.

  crops1124.py <clip.mp4> <name> <c4|ex4> <out folder> [<look folder>]

Writes <out>/crops/<name>.<region>.png (frames 120-127 of a 256x256 region, cut unscaled from the decoded export, each
enlarged 4x nearest-neighbour, 4 across and 2 down), <out>/strips/<name>.strip.jpg (full frames at 0/25/50/75/100%), and
prints one JSON line with, per region, the mean absolute luma change between consecutive frames and each frame's
Laplacian energy (aids for the reader, never a verdict). With a look folder it also writes half-size sheets
(<name>.<region>.read.png, 2x) and the frame changes x8 (<name>.<region>.diff.png) for the AI's reading.
Regions were placed once (RULE.txt): c4 on frame 120 of main-hf-c4-s42, ex4 on the start frame.
"""
import json
import subprocess
import sys

import numpy as np
from PIL import Image

W, H, N = 1344, 768, 243
REGIONS = {
    "c4": {"spines": (224, 288), "shelf": (160, 0)},
    "ex4": {"spines": (208, 320), "sign": (576, 128)},
}
FIRST, COUNT, SIDE = 120, 8, 256


def frames(clip, picks):
    expr = "+".join(f"eq(n\\,{n})" for n in picks)
    raw = subprocess.run(
        ["/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-i", clip, "-vf", f"select={expr}", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(out) == len(picks), (len(out), len(picks))
    return out


def sheet(tiles, scale, across):
    tiles = [np.kron(t, np.ones((scale, scale, 1), np.uint8)) for t in tiles]
    rows = [np.concatenate(tiles[i : i + across], axis=1) for i in range(0, len(tiles), across)]
    return Image.fromarray(np.concatenate(rows, axis=0))


def luma(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def laplacian_energy(y):
    lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    return float((lap**2).mean())


def main():
    clip, name, case, out = sys.argv[1:5]
    look = sys.argv[5] if len(sys.argv) > 5 else None
    mid = frames(clip, range(FIRST, FIRST + COUNT))
    record = {"name": name, "case": case, "frames": [FIRST, FIRST + COUNT - 1], "regions": {}}
    for region, (x, y) in REGIONS[case].items():
        tiles = [f[y : y + SIDE, x : x + SIDE] for f in mid]
        sheet(tiles, 4, 4).save(f"{out}/crops/{name}.{region}.png")
        ys = [luma(t) for t in tiles]
        record["regions"][region] = {
            "xy": [x, y],
            "change": [round(float(np.abs(b - a).mean()), 3) for a, b in zip(ys, ys[1:])],
            "detail": [round(laplacian_energy(v), 1) for v in ys],
        }
        if look:
            sheet(tiles, 2, 4).save(f"{look}/{name}.{region}.read.png")
            diffs = [np.clip(np.abs(b - a) * 8, 0, 255).astype(np.uint8)[..., None].repeat(3, -1) for a, b in zip(ys, ys[1:])]
            sheet(diffs + [np.zeros_like(diffs[0])], 1, 4).save(f"{look}/{name}.{region}.diff.png")
    picks = [0, N // 4, N // 2, 3 * N // 4, N - 1]
    strip = [np.asarray(Image.fromarray(f).resize((448, 256), Image.LANCZOS)) for f in frames(clip, picks)]
    Image.fromarray(np.concatenate(strip, axis=1)).save(f"{out}/strips/{name}.strip.jpg", quality=92)
    print("CROPS " + json.dumps(record))


if __name__ == "__main__":
    main()
