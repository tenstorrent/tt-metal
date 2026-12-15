# Task 1923 step 1, second pass: the form of the shimmer measure (the first pass read twice the agent's
# figures on the wall with d2 = a - 2b + c) and the wall patch. Variants: full size or 672x384 grey;
# d2 as (a + c)/2 - b. Also the agent's unsharp check: fh2p2 + unsharp 0.25 -> 0.093 to 0.130.
import sys, os, json, subprocess
import numpy as np
from scipy.ndimage import uniform_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure1923 import read_gray, flick

D = "/home/smarton/relayer-momo/em"
OUT = sys.argv[1]
TARGET = {"fast": (0.145, 0.158), "fh2p2": (0.093, 0.103), "fh3p2": (0.092, 0.103), "card2pass": (0.071, 0.086), "high": (0.186, 0.186)}
CLIPS = {"fast": [f"{D}/../momo_erosmax_fast_s42.mp4", f"{D}/em_fast_s43.mp4", f"{D}/em_fast_s44.mp4"], "fh2p2": [f"{D}/em_fh2p2_s{s}.mp4" for s in (42, 43, 44)],
         "fh3p2": [f"{D}/em_fh3p2_s{s}.mp4" for s in (42, 43, 44)], "card2pass": [f"{D}/em_card2pass_s{s}.mp4" for s in (42, 43, 44)], "high": [f"{D}/em_high_s42.mp4"]}
print("fast s42 candidate flick", flick(CLIPS["fast"][0]), flush=True)


def smap(path, size):
    f = read_gray(path, size=size, first=215, last=242)
    hp = f - uniform_filter(f, size=(1, 5, 5), mode="nearest")
    return np.abs((hp[2:] + hp[:-2]) / 2 - hp[1:-1]).mean(axis=0)


def integ(m):
    return np.pad(m.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


for label, size, sc in (("full", None, 1), ("half", (672, 384), 2)):
    maps = {p: smap(p, size) for names in CLIPS.values() for p in names}
    I = {p: integ(m) for p, m in maps.items()}
    H, W = next(iter(maps.values())).shape
    best = []
    for (w, h) in ((48, 48), (64, 64), (96, 64), (96, 96), (128, 64), (128, 96), (128, 128), (160, 96), (200, 100), (64, 128)):
        w, h = w // sc, h // sc
        for y in range(0, 416 // sc - h + 1, 8 // sc):
            for x in range(0, W - w + 1, 8 // sc):
                err, vals = 0.0, {}
                for rec, names in CLIPS.items():
                    v = [float((I[n][y + h, x + w] - I[n][y, x + w] - I[n][y + h, x] + I[n][y, x]) / (w * h)) for n in names]
                    lo, hi = TARGET[rec]
                    vals[rec] = (round(min(v), 3), round(max(v), 3))
                    e = abs(np.log(min(v) / lo)) + abs(np.log(max(v) / hi))
                    err += e * (2 if rec in ("fast", "fh2p2") else 1)
                best.append((err, x * sc, y * sc, w * sc, h * sc, vals))
    best.sort(key=lambda t: t[0])
    for b in best[:14]:
        print("BEST", label, round(b[0], 3), "patch x,y,w,h", b[1:5], b[5], flush=True)
    json.dump([list(b) for b in best[:300]], open(f"{OUT}/calib2-{label}.json", "w"))
    if label == "full":
        np.savez_compressed(f"{OUT}/maps2.npz", **{os.path.basename(p)[:-4]: m.astype(np.float16) for p, m in maps.items()})
# the unsharp check on the 2+2 clips: serving's unsharp at 0.25 and its x264 line at crf 17
X = "-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24 -an".split()
for s in (42, 43, 44):
    o = f"{OUT}/fh2p2_s{s}_us25.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", f"{D}/em_fh2p2_s{s}.mp4", "-vf", "unsharp=5:5:0.25:5:5:0"] + X + [o], check=True)
    np.save(f"{OUT}/fh2p2_s{s}_us25.npy", smap(o, None).astype(np.float16))
    print("unsharp copy", o, flush=True)
