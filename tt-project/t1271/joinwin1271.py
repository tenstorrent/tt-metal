#!/usr/bin/env python3
"""joinwin1271.py: task #1271, RULE-DIP.txt (5) on windows. join1271.py splits the whole-frame luma step at each join
of task 1260's chain (job 488); the VAE round trip of the start pictures (V) was run on a 672x384 window only
(vae1271.py with VAE1271_CROP: the whole frame took 33 min a picture), so T and G are read here on the same window
and on the head window, and R = T - G - V per window. The first picture also has a whole-frame decode
(vae/rows-vae-ex4-first.png): it gives the whole-frame V of clip 1 and checks the window run against the whole frame.
Mean luma, grey levels 0..255. Run with python -I through fasth3-cpu."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1260"))
import measure1260 as m  # noqa: E402

PIC = Path("/home/smarton/fasth3/data/t1236/frames")
CH = Path("/home/smarton/fasth3/private/stream-split/chain/clips")
OUT = Path("/home/smarton/fasth3/private/stream-split/dip")
ARMS = [("4+2", "f4r2-2p"), ("1p4", "f4-eu")]
CROP = (96, 240, 672, 384)  # x, y, w, h: the window vae1271.py ran on
WINS = {"whole": (0, 0, m.W, m.H), "window": CROP, "head": m.HEAD}
W601 = np.array([0.299, 0.587, 0.114], np.float32)


def means(y):
    return {nm: float(y[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].mean()) for nm, b in WINS.items()}


def clip(tok, k):
    return CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.mp4"


def start(tok, k):
    return PIC / "ex4-first.png" if k == 1 else CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.start.png"


def main():
    vae = json.load(open(OUT / "vae" / "rows-vaecrop.json"))
    first = PIC / "ex4-first.png"
    full = None  # the whole-frame decode of the first picture, minus the picture, per window
    fp = OUT / "vae" / "rows-vae-ex4-first.png"
    if fp.exists():
        dec = np.asarray(Image.open(fp).convert("RGB"), np.float32) @ W601
        full = means(dec - m.picture(first)[0])
    rows = {}
    for arm, tok in ARMS:
        ends = {}
        for k in (1, 2, 3, 4):
            y = m.decode(clip(tok, k), "yuv420p")
            ends[k] = {"first": means(m.luma(y[0])), "last": means(m.luma(y[-1]))}
            del y
        for k in (1, 2, 3, 4):
            sp = start(tok, k)
            s = means(m.picture(sp)[0])
            v = vae.get(str(sp))
            row = {"start": str(sp)}
            for nm in WINS:
                prev = s[nm] if k == 1 else ends[k - 1]["last"][nm]
                T = ends[k]["first"][nm] - prev
                G = 0.0 if k == 1 else s[nm] - ends[k - 1]["last"][nm]
                V = None
                if v is not None and nm == "window":
                    V = v["sampled"]["dY"]
                elif v is not None and nm == "head":
                    V = v["sampled"]["dY_head"]
                elif nm == "whole" and k == 1 and full is not None:
                    V = full["whole"]
                row[nm] = {"T": T, "G": G, "V": V, "R": None if V is None else T - G - V}
            rows[f"{arm} c{k}"] = row
    out = {"rows": rows, "first_picture_whole_frame_decode": full,
           "first_picture_window_run": vae.get(str(first)), "windows": WINS}
    json.dump(out, open(OUT / "rows-joinwin.json", "w"), indent=1)
    f = lambda x: "  n/a " if x is None else f"{x:+6.2f}"  # noqa: E731
    print("join luma step, grey levels: T total = G grab + V VAE round trip + R rest (sampler and model)")
    print(f"windows (x, y, w, h): window {CROP}, head {m.HEAD}; V of window and head from the VAE run on the window")
    print("clip       | whole: T      G      V      R  | window: T      G      V      R  | head:  T      G      V      R")
    for nm, r in rows.items():
        print(f"{nm:10s} | " + " | ".join("      " + " ".join(f(r[w][key]) for key in "TGVR") for w in WINS))
    for arm, _ in ARMS:
        for w in ("window", "head"):
            js = [rows[f"{arm} c{k}"][w] for k in (2, 3, 4) if rows[f"{arm} c{k}"][w]["V"] is not None]
            if js:
                t, g, v, r = (float(np.mean([x[key] for x in js])) for key in "TGVR")
                print(f"{arm} joins with V ({len(js)} of 3), {w}: T {t:+.2f} = G {g:+.2f} + V {v:+.2f} + R {r:+.2f}")
    if full is not None:
        fr = vae.get(str(first))
        print("first picture, whole-frame decode minus picture: " + ", ".join(f"{k} {v:+.2f}" for k, v in full.items()))
        if fr is not None:
            print(f"first picture, VAE run on the window: window {fr['sampled']['dY']:+.2f}, head {fr['sampled']['dY_head']:+.2f}"
                  + (f"; mode (no sampling): window {fr['mode']['dY']:+.2f}, head {fr['mode']['dY_head']:+.2f}"
                     if "mode" in fr else ""))


if __name__ == "__main__":
    main()
