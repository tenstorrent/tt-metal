#!/usr/bin/env python3
"""Task 1490: the sheets of Addendum 16 of /home/smarton/fasth3/private/head-dip/RULE.txt, opened before a row of
judge1490.py is read: the frame 0-8 head crops (RULE-DIP part 1's window, measure1324's HEAD) and 3x crops of the fur
window at frames 8, 24 and 120.

  look1490.py <out folder> <cell>=<clip.mp4>[=<clip.yuv>] ...

Cells: C-s<seed> (arm C, this job's raw export) and served-s<seed> (as served: task 1485's raw export, job 001).
Writes <out>/look-head-f0-8.jpg (one row a clip, frames 0..8 of the export, the head window drawn where frame 0 has
it, 2x nearest, each control row right under the arm-C row of its seed; nothing sharpened), <out>/look-<cell>.jpg (the
same nine crops at 1x in two rows) and <out>/look-fur-3x.jpg (the fur window 100,330,320,240 at 3x nearest, one row a
seed and frame, seeds 42-44 x frames 8, 24, 120: arm C left, as served right). Labels only; it prints no number:
the sheets are opened before a D or a fur number is read (Addendum 16). judge1490.py imports decode() and read().
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t1324"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t1431"))
import measure1324 as m  # noqa: E402
import measure1431 as m31  # noqa: E402

W, H, N = m.W, m.H, m.KEEP
X0, Y0, BW, BH = m.HEAD
PAD = 56
FUR, FUR_FR, FUR_SEEDS = m31.WIN["fur"], m31.FR, (42, 43, 44)


def decode(mp4, pix):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(N),
           "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", pix, "-"]  # fmt: skip
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def read(raw):
    r = m.reading(m.planes(raw, W, H))["r24"]
    dy = [r["shift"][str(t)][1] for t in range(1, N)]
    return {"D": r["D"], "dy_1_12": dy, "dx_1_12": [r["shift"][str(t)][0] for t in range(1, N)],
            "D12": max(0, max(dy)), "edge": r["edge"]}  # fmt: skip


def seed_of(cell):
    return int(cell.rsplit("-s", 1)[1])


def order(cell):
    return (seed_of(cell), 0 if cell.startswith("C-") else 1, cell)


def crop(frame, text, scale):
    im = Image.fromarray(frame[Y0 - PAD:Y0 + BH + PAD, X0 - PAD:X0 + BW + PAD])  # fmt: skip
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.rectangle([PAD * scale, PAD * scale, (PAD + BW) * scale, (PAD + BH) * scale], outline=(255, 255, 0))
    d.text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def frames_at(mp4, idx):
    sel = "+".join(f"eq(n\\,{f})" for f in idx)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0",
           "-vf", f"select='{sel}',scale=flags={m.ACC}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    a = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.uint8).reshape(-1, H, W, 3)
    assert len(a) == len(idx), (mp4, len(a))
    return dict(zip(idx, a))


def fur(frame, text):
    x, y, w, h = FUR
    im = Image.fromarray(np.ascontiguousarray(frame[y:y + h, x:x + w])).resize((3 * w, 3 * h), Image.NEAREST)  # fmt: skip
    ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cells = {arg.split("=", 2)[0]: arg.split("=", 2)[1] for arg in sys.argv[2:]}
    strips = []
    for cell in sorted(cells, key=order):
        rgb = np.frombuffer(decode(cells[cell], "rgb24"), np.uint8).reshape(-1, H, W, 3)
        strips.append(np.concatenate([crop(rgb[t], f"{cell} f{t}", 2) for t in range(9)], axis=1))
        one = [crop(rgb[t], f"{cell} f{t}", 1) for t in range(9)]
        one.append(np.zeros_like(one[0]))
        Image.fromarray(np.concatenate([np.concatenate(one[:5], axis=1), np.concatenate(one[5:], axis=1)], axis=0)).save(
            out / f"look-{cell}.jpg", quality=92)  # fmt: skip
    Image.fromarray(np.concatenate(strips, axis=0)).save(out / "look-head-f0-8.jpg", quality=92)
    got = {cell: frames_at(mp4, FUR_FR) for cell, mp4 in cells.items() if seed_of(cell) in FUR_SEEDS}
    x, y, w, h = FUR
    gap_v, gap_h = np.full((3 * h, 8, 3), 128, np.uint8), np.full((4, 2 * 3 * w + 8, 3), 128, np.uint8)
    rows = []
    for seed in FUR_SEEDS:
        pair = (f"C-s{seed}", f"served-s{seed}")
        if not any(c in got for c in pair):
            continue
        for f in FUR_FR:
            side = []
            for c in pair:
                if c in got:
                    side.append(fur(got[c][f], f"{c} f{f}"))
                else:
                    im = Image.new("RGB", (3 * w, 3 * h))
                    ImageDraw.Draw(im).text((6, 4), f"{c} f{f}: no clip", fill=(255, 255, 255))
                    side.append(np.asarray(im))
            rows += [np.concatenate([side[0], gap_v, side[1]], axis=1), gap_h]
    if rows:
        Image.fromarray(np.concatenate(rows[:-1], axis=0)).save(out / "look-fur-3x.jpg", quality=95)
    print(f"look1490: {len(cells)} clips, sheets {out / 'look-head-f0-8.jpg'}"
          + (f" and {out / 'look-fur-3x.jpg'}" if rows else " (no clip of seeds 42-44: no fur sheet)"))


if __name__ == "__main__":
    main()
