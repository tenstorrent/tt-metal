# map1546.py <tag> <reference clip> <served clip> <arm clip> <lo> <hi|-> : task #1546, the picture behind a flicker row.
# Per pixel, the time-mean of |frame - previous frame, minus that step's window mean| over frames lo..hi: the mean of this map
# over a window is the row's flick number. Writes decode/pairs/t46-map-<tag>.png, per window (text, leaves), 2x:
#   top: the map x150 of reference | served | arm;  bottom: served - reference | arm - reference | arm - served, x600
#   (red: more flicker than the clip it is set against, blue: less).
# Prints the window means, the share of pixels and of frame steps where the arm flickers less than served.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from post1546 import WINS, P, gray  # noqa: E402


def maps(y, lo, hi):
    out = {}
    for n, x0, y0, S in WINS:
        win = y[lo:hi, y0 : y0 + S, x0 : x0 + S]
        d = win[1:] - win[:-1]
        d = np.abs(d - d.mean((1, 2), keepdims=True))
        out[n] = (d.mean(0), d.mean((1, 2)))
    return out


def grey(m):
    g = np.clip(m * 150, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], -1)


def signed(m):
    v = np.clip(np.abs(m) * 600, 0, 255).astype(np.uint8)
    z = np.zeros_like(v)
    return np.where((m > 0)[..., None], np.stack([v, z, z], -1), np.stack([z, z, v], -1))


def main():
    tag, ref, served, arm, lo, hi = sys.argv[1:7]
    lo, hi = int(lo), (None if hi == "-" else int(hi))
    m = {k: maps(gray(c), lo, hi) for k, c in (("ref", ref), ("served", served), ("arm", arm))}
    rows, res = [], {"tag": tag, "frames": [lo, hi]}
    for n, *_ in WINS:
        r, s, a = (m[k][n][0] for k in ("ref", "served", "arm"))
        top = np.concatenate([grey(r), grey(s), grey(a)], 1)
        bot = np.concatenate([signed(s - r), signed(a - r), signed(a - s)], 1)
        rows.append(np.concatenate([top, bot], 0))
        fs, fa, fr = (m[k][n][1] for k in ("served", "arm", "ref"))
        res[n] = {
            "ref": round(float(r.mean()), 4),
            "served": round(float(s.mean()), 4),
            "arm": round(float(a.mean()), 4),
            "pixels where arm < served": round(float((a < s).mean()), 3),
            "pixels where served > ref": round(float((s > r).mean()), 3),
            "pixels where arm > ref": round(float((a > r).mean()), 3),
            "frame steps where arm < served": f"{int((fa < fs).sum())} of {fa.size}",
            "frame steps where served > ref": f"{int((fs > fr).sum())} of {fs.size}",
            "frame steps where arm > ref": f"{int((fa > fr).sum())} of {fa.size}",
        }
    img = Image.fromarray(np.concatenate(rows, 0))
    img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
    dst = P / "pairs" / f"t46-map-{tag}.png"
    img.save(dst)
    res["png"] = str(dst)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
