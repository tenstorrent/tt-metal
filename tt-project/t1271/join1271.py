#!/usr/bin/env python3
"""join1271.py: task #1271, RULE-DIP.txt (5): the luma step at each join of task 1260's chain (job 488), split into
the frame grab (G), the start picture's VAE round trip (V, read from vae1271.py's rows-vae.json when it is there) and
the rest (R = T - G - V). Whole-frame mean luma, grey levels 0..255. Run with python -I through fasth3-cpu."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1260"))
import measure1260 as m  # noqa: E402

PIC = Path("/home/smarton/fasth3/data/t1236/frames")
CH = Path("/home/smarton/fasth3/private/stream-split/chain/clips")
OUT = Path("/home/smarton/fasth3/private/stream-split/dip")
ARMS = [("4+2", "f4r2-2p"), ("1p4", "f4-eu")]
W601 = np.array([0.299, 0.587, 0.114], np.float32)


def clip(tok, k):
    return CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.mp4"


def start(tok, k):
    return PIC / "ex4-first.png" if k == 1 else CH / f"v1tc-ex4fl-10-{tok}-s44-c{k}.start.png"


def main():
    vae = {}
    if (OUT / "vae" / "rows-vae.json").exists():
        vae = json.load(open(OUT / "vae" / "rows-vae.json"))
    rows = {}
    for arm, tok in ARMS:
        ends = {}
        for k in (1, 2, 3, 4):
            y = m.decode(clip(tok, k), "yuv420p")
            n = len(y)
            y0, yl = float(m.luma(y[0]).mean()), float(m.luma(y[-1]).mean())
            del y
            grabs = {}
            for nm, vf in (("plain", None), ("accurate", f"scale=flags={m.ACC}")):
                rgb = m.decode(clip(tok, k), "rgb24", vf=vf)[-1].astype(np.float32)
                grabs[nm] = float((rgb @ W601).mean())
                del rgb
            ends[k] = {"frames": n, "first": y0, "last": yl, "last_rgb": grabs}
        for k in (1, 2, 3, 4):
            sp = start(tok, k)
            sy, _ = m.picture(sp)
            s = float(sy.mean())
            prev = s if k == 1 else ends[k - 1]["last"]
            T = ends[k]["first"] - prev
            G = 0.0 if k == 1 else s - ends[k - 1]["last"]
            v = vae.get(str(sp))
            V = None if v is None else v["sampled"]["dY"]
            row = {"start": str(sp), "start_luma": s, "prev_last": None if k == 1 else ends[k - 1]["last"],
                   "first": ends[k]["first"], "last": ends[k]["last"], "T": T, "G": G, "V": V,
                   "R": None if V is None else T - G - V, "frame0_vs_start": ends[k]["first"] - s}
            if k > 1:
                row["regrab"] = {nm: val - s for nm, val in ends[k - 1]["last_rgb"].items()}  # export grab - saved png
            rows[f"{arm} c{k}"] = row
    json.dump(rows, open(OUT / "rows-join.json", "w"), indent=1)
    f = lambda x: "  n/a " if x is None else f"{x:+6.2f}"  # noqa: E731
    print("join luma step, grey levels: T total = G grab + V VAE round trip + R rest (sampler and model)")
    print("clip           T      G      V      R   | frame 0 - start picture | export grab - saved png: plain, accurate")
    for nm, r in rows.items():
        rg = r.get("regrab")
        print(f"{nm:10s} {f(r['T'])} {f(r['G'])} {f(r['V'])} {f(r['R'])}   | {r['frame0_vs_start']:+6.2f}"
              + ("" if rg is None else f"                 | {rg['plain']:+5.2f} {rg['accurate']:+5.2f}"))
    for arm, _ in ARMS:
        js = [rows[f"{arm} c{k}"] for k in (2, 3, 4)]
        if all(r["V"] is not None for r in js):
            t, g, v, r = (float(np.mean([x[key] for x in js])) for key in "TGVR")
            print(f"{arm} joins 2-4 mean: T {t:+.2f} = G {g:+.2f} + V {v:+.2f} + R {r:+.2f}")
        else:
            t, g = (float(np.mean([x[key] for x in js])) for key in "TG")
            print(f"{arm} joins 2-4 mean: T {t:+.2f}, G {g:+.2f}, V not run (V falls into the rest: {t - g:+.2f})")


if __name__ == "__main__":
    main()
