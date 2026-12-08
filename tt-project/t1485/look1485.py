#!/usr/bin/env python3
"""Task 1485: the head dip D (RULE-DIP part 1 of /home/smarton/fasth3/private/head-dip/RULE.txt, with task 1431's
measure tt-project/t1324/measure1324.py: the same search, window and decode) of the nine clips of Addendum 15, read
on the export and on the lossless frames, and the frame 0-8 head crops.

  look1485.py <out folder> <cell>=<clip.mp4>=<clip.yuv> ...

Writes <out>/rows1485.json (per cell: D and dy of frames 1..12 on the export and on the lossless frames, and the
request's noise record from the clip's json), <out>/look-head-f0-8.jpg (one row a cell, frames 0..8 of the export,
the head window drawn where frame 0 has it, 2x nearest; nothing sharpened) and <out>/look-<cell>.jpg (the same
nine crops at 1x in two rows, for a look at full scale). It prints no number: the crops are opened before a D is
read (Addendum 15); judge1485.py prints the rows.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t1324"))
import measure1324 as m  # noqa: E402

W, H, N = m.W, m.H, m.KEEP
X0, Y0, BW, BH = m.HEAD
PAD = 56


def decode(mp4, pix):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(N),
           "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", pix, "-"]  # fmt: skip
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def read(raw):
    r = m.reading(m.planes(raw, W, H))["r24"]
    dy = [r["shift"][str(t)][1] for t in range(1, N)]
    return {"D": r["D"], "dy_1_12": dy, "dx_1_12": [r["shift"][str(t)][0] for t in range(1, N)],
            "D12": max(0, max(dy)), "edge": r["edge"]}  # fmt: skip


def crop(frame, text, scale):
    im = Image.fromarray(frame[Y0 - PAD:Y0 + BH + PAD, X0 - PAD:X0 + BW + PAD])  # fmt: skip
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.rectangle([PAD * scale, PAD * scale, (PAD + BW) * scale, (PAD + BH) * scale], outline=(255, 255, 0))
    d.text((6, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows, strips = {}, []
    for arg in sys.argv[2:]:
        cell, mp4, yuv = arg.split("=", 2)
        with open(yuv, "rb") as f:
            raw = f.read(N * W * H * 3 // 2)
        rec = json.loads(Path(yuv[:-4] + ".json").read_text())
        rows[cell] = {"clip": mp4, "name": Path(yuv).stem, "export": read(decode(mp4, "yuv420p")), "lossless": read(raw),
                      "seed": rec.get("seed"), "noise_sha256": rec.get("noise_sha256"),
                      "start_noise_change": rec.get("start_noise_change"), "step_noise": rec.get("step_noise"),
                      "redraw": rec.get("redraw"), "small_noise": rec.get("small_noise"),
                      "render_s": rec.get("render_s"), "job": rec.get("job"),
                      "warnings": rec.get("warnings")}  # fmt: skip
        rgb = np.frombuffer(decode(mp4, "rgb24"), np.uint8).reshape(-1, H, W, 3)
        strips.append(np.concatenate([crop(rgb[t], f"{cell} f{t}", 2) for t in range(9)], axis=1))
        one = [crop(rgb[t], f"{cell} f{t}", 1) for t in range(9)]
        one.append(np.zeros_like(one[0]))
        Image.fromarray(np.concatenate([np.concatenate(one[:5], axis=1), np.concatenate(one[5:], axis=1)], axis=0)).save(
            out / f"look-{cell}.jpg", quality=92)  # fmt: skip
    Image.fromarray(np.concatenate(strips, axis=0)).save(out / "look-head-f0-8.jpg", quality=92)
    tmp = out / "rows1485.json.tmp"
    tmp.write_text(json.dumps(rows, indent=1) + "\n")
    tmp.replace(out / "rows1485.json")
    print(f"look1485: {len(rows)} cells, sheet {out / 'look-head-f0-8.jpg'}, rows {out / 'rows1485.json'} (not printed)")


if __name__ == "__main__":
    main()
