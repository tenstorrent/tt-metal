# Task 1923 step 1: find the wall patch and the form of the fine-detail shimmer measure that give the
# owner's agent's figures on its own clips (read only). Saves the per-pixel maps for the page.
import sys, os, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure1923 import shimmer_map, flick

D = "/home/smarton/relayer-momo/em"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
# the agent's rows (message 6127): range per recipe over seeds 42-44
TARGET = {"fast": (0.145, 0.158), "fh2p2": (0.093, 0.103), "fh3p2": (0.092, 0.103), "card2pass": (0.071, 0.086), "high": (0.186, 0.186)}
FLICK = {"fast": (0.083, 0.091), "fh2p2": (0.064, 0.065), "fh3p2": (0.062, 0.066), "card2pass": (0.058, 0.060), "high": (0.119, 0.119)}
FLICK23 = {"fast": (0.032, 0.039), "fh2p2": (0.030, 0.032), "fh3p2": (0.029, 0.033), "card2pass": (0.028, 0.030), "high": (0.058, 0.058)}
CLIPS = {"fast": ["em_s3p_s42", "em_fast_s43", "em_fast_s44"], "fh2p2": [f"em_fh2p2_s{s}" for s in (42, 43, 44)],
         "fh3p2": [f"em_fh3p2_s{s}" for s in (42, 43, 44)], "card2pass": [f"em_card2pass_s{s}" for s in (42, 43, 44)], "high": ["em_high_s42"]}

maps = {}
rows = []
for rec, names in CLIPS.items():
    for n in names:
        a, r, nf = shimmer_map(f"{D}/{n}.mp4")
        maps[n] = (a, r)
        fe = flick(f"{D}/{n}.mp4")["still_quarter"]
        f23 = flick(f"{D}/enc23/{n}.mp4")["still_quarter"]
        rows.append({"clip": n, "recipe": rec, "flick": round(fe, 4), "flick_crf23": round(f23, 4), "flick_target": FLICK[rec], "flick23_target": FLICK23[rec]})
        print(json.dumps(rows[-1]), flush=True)
np.savez_compressed(f"{OUT}/maps.npz", **{n: m[0].astype(np.float16) for n, m in maps.items()})

H, W = next(iter(maps.values()))[0].shape


def integ(m):
    return np.pad(m.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


best = []
for kind in (0, 1):  # 0: mean |d2|, 1: rms d2
    I = {n: integ(m[kind]) for n, m in maps.items()}
    for (w, h) in ((64, 64), (96, 96), (128, 128), (160, 96), (128, 64), (200, 100), (256, 128)):
        for y in range(0, H - h + 1, 16):
            for x in range(0, W - w + 1, 16):
                err = 0.0
                vals = {}
                for rec, names in CLIPS.items():
                    v = [float((I[n][y + h, x + w] - I[n][y, x + w] - I[n][y + h, x] + I[n][y, x]) / (w * h)) for n in names]
                    lo, hi = TARGET[rec]
                    vals[rec] = (round(min(v), 3), round(max(v), 3))
                    err += abs(np.log(min(v) / lo)) + abs(np.log(max(v) / hi))
                best.append((err, kind, x, y, w, h, vals))
best.sort(key=lambda t: t[0])
for b in best[:25]:
    print("BEST", round(b[0], 3), "rms" if b[1] else "abs", "patch x,y,w,h", b[2:6], b[6], flush=True)
json.dump({"rows": rows, "best": [list(b[:6]) + [b[6]] for b in best[:200]]}, open(f"{OUT}/calib.json", "w"))
