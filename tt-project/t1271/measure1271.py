#!/usr/bin/env python3
"""measure1271.py head: task #1271, RULE-DIP.txt (1)-(3): the head pulse and the frames 0-12 head luma and detail
curves of saved exports (8 small + 3 full start-picture clips and their one-pass twins, task 1249's splits, task
1260's chain). Reuses measure1260.py's decode, luma, bands, shift. Run with python -I through fasth3-cpu."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1260"))
import measure1260 as m  # noqa: E402

P = Path("/home/smarton/fasth3/private")
PIC = Path("/home/smarton/fasth3/data/t1236/frames")
OUT = P / "stream-split/dip"
FIRST = PIC / "ex4-first.png"
E, R2, S, CH = P / "two-pass-erosmax/clips", P / "two-pass-recipe/clips", P / "stream-split/clips", P / "stream-split/chain/clips"
# name, kind, model, small, full, clip, start picture
CLIPS = [
    ("eros 8+3 s44", "start", "ErosMax v1t", 8, 3, E / "v1t-ex4s-10-f8-2p-s44.mp4", FIRST),
    ("eros 8+3 s44 (job 480 rerun)", "start", "ErosMax v1t", 8, 3, R2 / "v1t-ex4s-10-f8-2p-s44.mp4", FIRST),
    ("eros 1p8 s44", "start", "ErosMax v1t", 0, 8, E / "v1t-ex4s-10-f8-eu-s44.mp4", FIRST),
    ("eros 1p6 s44", "start", "ErosMax v1t", 0, 6, E / "v1t-ex4s-10-f6-eu-s44.mp4", FIRST),
    ("eros 1p4 s44", "start", "ErosMax v1t", 0, 4, E / "v1t-ex4s-10-f4-eu-s44.mp4", FIRST),
    ("mystic 8+3 s44", "start", "Mystic 0.25", 8, 3, E / "v1tm025-ex4s-10-f8-2p-s44.mp4", FIRST),
    ("mystic 8+3 s44 (rerun)", "start", "Mystic 0.25", 8, 3, R2 / "v1tm025-ex4s-10-f8-2p-s44.mp4", FIRST),
    ("mystic 1p8 s44", "start", "Mystic 0.25", 0, 8, E / "v1tm025-ex4s-10-f8-eu-s44.mp4", FIRST),
    ("v1tf 8+3 s42", "start", "v1tf", 8, 3, E / "v1tf-ex4s-10-f8-2p-s42.mp4", FIRST),
    ("v1tf 1p6 s42", "start", "v1tf", 0, 6, E / "v1tf-ex4s-10-f6-eu-s42.mp4", FIRST),
    ("v1tf 8+3 fl s44", "first+last", "v1tf", 8, 3, E / "v1tf-ex4fl-10-f8-2p-s44.mp4", FIRST),
    ("v1tf 1p6 fl s44", "first+last", "v1tf", 0, 6, E / "v1tf-ex4fl-10-f6-eu-s44.mp4", FIRST),
    ("split 4+2 fl", "first+last", "ErosMax v1t", 4, 2, S / "v1ts-ex4fl-10-f4r2-2p-s44.mp4", FIRST),
    ("split 3+3 fl", "first+last", "ErosMax v1t", 3, 3, S / "v1ts-ex4fl-10-f3r3-2p-s44.mp4", FIRST),
    ("split 6+2 fl", "first+last", "ErosMax v1t", 6, 2, S / "v1ts-ex4fl-10-f6r2-2p-s44.mp4", FIRST),
    ("split 1p4 fl", "first+last", "ErosMax v1t", 0, 4, S / "v1ts-ex4fl-10-f4-eu-s44.mp4", FIRST),
]
for k in (1, 2, 3, 4):
    for arm, tok, s, f in (("4+2", "f4r2-2p", 4, 2), ("1p4", "f4-eu", 0, 4)):
        st = FIRST if k == 1 else CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.start.png"
        CLIPS.append((f"chain {arm} c{k}", "chain", "ErosMax v1t", s, f, CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.mp4", st))
NT = 13


def head(path, n=NT):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(-1, m.H * 3 // 2, m.W)[:, :m.H])


def one(path, start):
    y8 = head(path)
    assert len(y8) == NT, (path, len(y8))
    sy, _ = m.picture(start)
    sh, se = m.bands(sy)
    ys = [m.luma(y8[t]) for t in range(NT)]
    a0 = m.win(ys[0], m.HEAD)
    sh_ = [(0, 0)] + [m.shift(a0, ys[t]) for t in range(1, NT)]
    mv = [math.hypot(dx, dy) for dx, dy in sh_]
    tp = max(range(1, 7), key=lambda t: mv[t])
    d = {"shift": sh_, "move": mv, "pulse": max(mv[1:7]) - min(mv[7:13]), "peak": mv[tp], "peak_t": tp,
         "peak_dxdy": sh_[tp], "Lh": [float(m.win(ys[t], m.HEAD).mean() - m.win(sy, m.HEAD).mean()) for t in range(NT)],
         "Lw": [float(ys[t].mean() - sy.mean()) for t in range(NT)], "hair": [], "edge": [],
         "chg": [float(np.abs(m.win(ys[t], m.HEAD) - a0).mean()) for t in range(NT)]}
    for t in range(NT):
        h, e = m.bands(ys[t])
        d["hair"].append(float(m.win(h, m.HEAD).mean() / m.win(sh, m.HEAD).mean()))
        d["edge"].append(float(m.win(e, m.HEAD).mean() / m.win(se, m.HEAD).mean()))
    return d


def main():
    rows = {}
    for nm, kind, model, s, f, path, start in CLIPS:
        if not path.exists():
            rows[nm] = {"missing": str(path)}
            print(f"{nm:30s} MISSING {path}")
            continue
        d = one(path, start)
        d.update(kind=kind, model=model, small=s, full=f, clip=str(path), start=str(start))
        rows[nm] = d
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "rows-head.json", "w"), indent=1)
    f1 = lambda v: " ".join(f"{x:+5.1f}" for x in v)
    f2 = lambda v: " ".join(f"{x:5.2f}" for x in v)
    print("== pulse (px; 3 or more counts as a dip), peak move in frames 1-6, its frame and (dx, dy; dy > 0 is down) ==")
    for nm, d in rows.items():
        if "missing" in d:
            continue
        print(f"{nm:30s} {d['kind']:10s} small {d['small']} full {d['full']}  pulse {d['pulse']:+5.1f}  peak {d['peak']:4.1f} at frame {d['peak_t']} {tuple(d['peak_dxdy'])}")
    for key, title, fmt in (("shift", "shift dy by frame 0..12 (px, down is +)", None), ("move", "move by frame 0..12 (px)", f1),
                            ("Lh", "head luma against the start picture, frames 0..12 (grey levels)", f1),
                            ("Lw", "whole-frame luma against the start picture, frames 0..12 (grey levels)", f1),
                            ("hair", "head hair-band share of the start picture, frames 0..12", f2),
                            ("edge", "head edge-band share of the start picture, frames 0..12", f2),
                            ("chg", "head change mean |Y[t]-Y[0]|, frames 0..12 (grey levels)", f1)):
        print(f"== {title} ==")
        for nm, d in rows.items():
            if "missing" in d:
                continue
            v = d[key]
            print(f"{nm:30s} " + (" ".join(f"{dy:+3d}" for _, dy in v) + "   dx " + " ".join(f"{dx:+3d}" for dx, _ in v) if fmt is None else fmt(v)))


if __name__ == "__main__":
    main()
