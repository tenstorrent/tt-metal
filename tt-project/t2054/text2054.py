#!/usr/bin/env python3
"""Task 2054: the fine-text lines of NOTES.md (lines 65-71) on the fine-text group `x` (hedgehog ex4 start picture).

python3 text2054.py [--names SRV OFF REP] [--seeds 42,43,44] [--noise-seed 44] [job folder ...]
Default: clip-xsrv-, clip-xoff-s<seed>.mp4 on seeds 42-44 and clip-xrep-s44.mp4 (xsrv again) of
/home/smarton/fasth3/data/t2054/out/j1*/ (each from the last folder that holds it).
The measures are task 1546's (post1546.py `gray`, `flick`, `measures`, copied): windows text (1150, 300, 192) and
leaves (0, 270, 192); flicker = mean |frame-to-frame difference of the window, its own mean taken off|; sharpness =
Laplacian variance of the text window; luma = mean of the whole frame. Frames 24-106 are the rule's; 24-242 is printed
beside it and decides nothing. The noise of a measure = |xrep - xsrv| on the noise seed. Per seed, `off` against `srv`:
- text flicker of off <= 1.03 x srv's, or srv + the noise where that is larger;
- leaves flicker of off <= 1.005 x srv's, or srv + the noise where that is larger;
- sharpness of off >= 0.97 x srv's;
- mean luma of off not more than 0.5 grey level under srv's."""
import argparse
import glob
import subprocess
from pathlib import Path

import numpy as np

W, H = 1344, 768
WINS = (("text", 1150, 300, 192), ("leaves", 0, 270, 192))
D = Path("/home/smarton/fasth3/data/t2054")
SPANS = (("24-106", 24, 107), ("24-242", 24, None))  # the rule's frames; the whole clip after its head, beside it


def gray(c):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(c), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)


def flick(y, lo=24, hi=None):  # table1513.py's flick
    out = {}
    for n, x0, y0, S in WINS:
        win = y[lo:hi, y0 : y0 + S, x0 : x0 + S]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[n] = float(np.abs(d).mean())
    return out


def measures(y, lo=24, hi=None):
    m = flick(y, lo, hi)
    _, x0, y0, S = WINS[0]
    w = y[lo:hi, y0 : y0 + S, x0 : x0 + S]
    lap = 4 * w[:, 1:-1, 1:-1] - w[:, :-2, 1:-1] - w[:, 2:, 1:-1] - w[:, 1:-1, :-2] - w[:, 1:-1, 2:]
    m["sharp"] = float(lap.var((1, 2)).mean())
    m["luma"] = float(y[lo:hi].mean(dtype=np.float64))
    m["frames"] = int(y.shape[0])
    return m


ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="*")
ap.add_argument("--names", nargs=3, default=["xsrv", "xoff", "xrep"])
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--noise-seed", type=int, default=44)
a = ap.parse_args()
a.seeds = [int(x) for x in a.seeds.split(",") if x]
dirs = a.dirs or sorted(glob.glob(str(D / "out" / "j1*")), key=lambda p: (len(p), p))
SRV, OFF, REP = a.names


def read(arm, seed):
    """Both spans' measures of one clip (one clip in memory at a time); None when the clip is not there."""
    p = next(
        (
            Path(o) / ("clip-%s-s%d.mp4" % (arm, seed))
            for o in reversed(dirs)
            if (Path(o) / ("clip-%s-s%d.mp4" % (arm, seed))).exists()
        ),
        None,
    )
    if p is None:
        return None
    y = gray(p)
    m = {name: measures(y, lo, hi) for name, lo, hi in SPANS}
    del y
    print(
        "read %s: %d frames" % (p, m[SPANS[0][0]]["frames"])
        + ("" if m[SPANS[0][0]]["frames"] >= 243 else " SHORT: under 243 frames")
    )
    return m


KEYS = ("text", "leaves", "sharp", "luma")
got = {(arm, s): read(arm, s) for s in a.seeds for arm in (SRV, OFF)}
rep = read(REP, a.noise_seed)
ctl = got.get((SRV, a.noise_seed))
noise = {}
for span, _, _ in SPANS:
    noise[span] = {k: abs(rep[span][k] - ctl[span][k]) if rep and ctl else 0.0 for k in KEYS}
    print(
        "noise |%s - %s| on seed %d, frames %s: %s%s"
        % (
            REP,
            SRV,
            a.noise_seed,
            span,
            " ".join("%s %.4f" % (k, noise[span][k]) for k in KEYS),
            "" if rep and ctl else " (NOT READ: a clip is missing; taken as 0)",
        )
    )
seeds = [s for s in a.seeds if got[(SRV, s)] and got[(OFF, s)]]
for s in a.seeds:
    if s not in seeds:
        print("s%d: NOT READ (clip of %s or %s missing)" % (s, SRV, OFF))
for span, _, _ in SPANS:
    print("\nframes %s%s" % (span, " (the rule's frames)" if span == SPANS[0][0] else " (beside it; decides nothing)"))
    for s in seeds:
        l, r = got[(SRV, s)][span], got[(OFF, s)][span]
        print(
            "  s%d %-5s %s | %-5s %s"
            % (
                s,
                SRV,
                " ".join("%s %.4f" % (k, l[k]) for k in KEYS),
                OFF,
                " ".join("%s %.4f" % (k, r[k]) for k in KEYS),
            )
        )

    def judge(title, key, bar, lower_is_miss, how):
        vals, bad = [], []
        for s in seeds:
            l, r = got[(SRV, s)][span][key], got[(OFF, s)][span][key]
            b = bar(l)
            if (r < b - 1e-12) if lower_is_miss else (r > b + 1e-12):
                bad.append(s)
            vals.append("s%d %s %.4f %s %.4f (%s) bar %.4f" % (s, SRV, l, OFF, r, how(l, r), b))
        v = "not read" if not seeds else "hold" if not bad else "MISS s" + ",s".join(map(str, bad))
        print("  %s: %s | %s" % (title, " | ".join(vals), v if span == SPANS[0][0] else "reported: " + v))

    nz = noise[span]
    judge(
        "text flicker of %s <= 1.03 x %s's, or %s + noise %.4f where larger" % (OFF, SRV, SRV, nz["text"]),
        "text",
        lambda l: max(1.03 * l, l + nz["text"]),
        False,
        lambda l, r: "x%.4f" % (r / l if l else float("inf")),
    )
    judge(
        "leaves flicker of %s <= 1.005 x %s's, or %s + noise %.4f where larger" % (OFF, SRV, SRV, nz["leaves"]),
        "leaves",
        lambda l: max(1.005 * l, l + nz["leaves"]),
        False,
        lambda l, r: "x%.4f" % (r / l if l else float("inf")),
    )
    judge(
        "sharpness of %s >= 0.97 x %s's (noise %.2f, not in the bar)" % (OFF, SRV, nz["sharp"]),
        "sharp",
        lambda l: 0.97 * l,
        True,
        lambda l, r: "x%.4f" % (r / l if l else float("inf")),
    )
    judge(
        "mean luma of %s not more than 0.5 under %s's (noise %.3f, not in the bar)" % (OFF, SRV, nz["luma"]),
        "luma",
        lambda l: l - 0.5,
        True,
        lambda l, r: "%+.3f" % (r - l),
    )
