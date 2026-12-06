#!/usr/bin/env python3
"""Frame change of old Eros served against an arm, from the raw clips of the 10-seed rows (task 1388, CPU only).

  framechange1388.py rows ARM SEED...   per seed and arm: mean |luma(t) - luma(t-1)| over frames 1-242, whole frame and
                                        head window (perframe.py's MARGIN and BOX), and the same over one second
                                        (frames t and t-24), appended to rows/framechange-ARM.jsonl
  framechange1388.py strip ARM SEED...  stills/framechange-ARM-s<seed>.png: frames 0 60 120 180 242, served on top
  framechange1388.py table ARM          FRAMECHANGE-ARM.txt from the rows

Run as `fasth3-cpu <root>/python_env/bin/python framechange1388.py ...`.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

G = Path("/home/smarton/fasth3/private/blur-olderos/twopass")
W, H, M = 1344, 768, 16
BOX = (100, 330, 320, 240)  # x, y, w, h: the head window of the fur rows
STRIP = (0, 60, 120, 180, 242)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def clip(arm, seed):
    return G / "clips" / f"q7a-ex4fl-10-{arm}-s{seed}-raw.mp4"


def read_y(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-vf", "extractplanes=y", "-f",
                          "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def change(y, lag):
    """Mean |y[t] - y[t - lag]| over t = lag..last: (whole frame inside the margin, head window)."""
    x, yy, w, h = BOX
    whole, head = [], []
    for t in range(lag, len(y)):
        d = np.abs(y[t].astype(np.int16) - y[t - lag].astype(np.int16))
        whole.append(float(d[M:-M, M:-M].mean()))
        head.append(float(d[yy:yy + h, x:x + w].mean()))
    return float(np.mean(whole)), float(np.mean(head))


def cmd_rows(arm, seeds):
    p = G / "rows" / f"framechange-{arm}.jsonl"
    done = {(r["seed"], r["arm"]) for r in map(json.loads, p.read_text().splitlines())} if p.exists() else set()
    for s in map(int, seeds):
        for a in ("sv", arm):
            if (s, a) in done:
                continue
            y = read_y(clip(a, s))
            w1, h1 = change(y, 1)
            w24, h24 = change(y, 24)
            row = {"seed": s, "arm": a, "frames": len(y), "whole": round(w1, 4), "head": round(h1, 4),
                   "whole_1s": round(w24, 4), "head_1s": round(h24, 4)}
            with p.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)


def cmd_strip(arm, seeds):
    for s in map(int, seeds):
        dst = G / "stills" / f"framechange-{arm}-s{s}.png"
        sel = "+".join(f"eq(n\\,{f})" for f in STRIP)
        row = lambda i, name: (f"[{i}:v]select='{sel}',scale=448:256,tile={len(STRIP)}x1,drawtext=fontfile={FONT}:"
                               f"text='{name}  seed {s}  frames {' '.join(map(str, STRIP))}':x=8:y=8:fontsize=16:"
                               "fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(clip("sv", s)), "-i",
                        str(clip(arm, s)), "-filter_complex",
                        f"{row(0, 'served')}[a];{row(1, arm)}[b];[a][b]vstack=inputs=2", "-frames:v", "1",
                        "-update", "1", str(dst)], check=True)
        print("strip", dst, flush=True)


def cmd_table(arm):
    got = {(r["seed"], r["arm"]): r for r in map(json.loads, (G / "rows" / f"framechange-{arm}.jsonl").read_text().splitlines())}
    seeds = sorted({s for s, a in got if (s, "sv") in got and (s, arm) in got})
    out = [f"Frame change, old Eros 10 s first+last 1344x768, raw export, served against {arm}, same noise per seed.",
           f"Mean |luma(t) - luma(t-1)| in grey levels over frames 1-242; whole frame = inside MARGIN={M};",
           f"head window BOX={','.join(map(str, BOX))}. '1 s' columns: the same against the frame 24 earlier (frames 24-242).",
           "seed | whole: served arm ratio | head: served arm ratio | whole 1 s: served arm ratio | head 1 s: served arm ratio"]
    keys = ("whole", "head", "whole_1s", "head_1s")
    for s in seeds:
        a, b = got[(s, "sv")], got[(s, arm)]
        out.append(f"{s}   | " + " | ".join(f"{a[k]:.3f} {b[k]:.3f} {b[k] / a[k]:.2f}" for k in keys))
    ma = {k: float(np.mean([got[(s, 'sv')][k] for s in seeds])) for k in keys}
    mb = {k: float(np.mean([got[(s, arm)][k] for s in seeds])) for k in keys}
    out.append("mean | " + " | ".join(f"{ma[k]:.3f} {mb[k]:.3f} {mb[k] / ma[k]:.2f}" for k in keys))
    out.append("seeds with the arm below served: " + ", ".join(
        f"{k} {sum(got[(s, arm)][k] < got[(s, 'sv')][k] for s in seeds)}/{len(seeds)}" for k in keys))
    text = "\n".join(out) + "\n"
    (G / f"FRAMECHANGE-{arm}.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    {"rows": cmd_rows, "strip": cmd_strip}.get(sys.argv[1], lambda arm, _: cmd_table(arm))(sys.argv[2], sys.argv[3:])
