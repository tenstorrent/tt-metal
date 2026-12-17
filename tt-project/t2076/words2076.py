"""Task 2076: the word and time reads of the per-forward dumps with the true layout of the sound rows (CPU only).
The 810 target sound rows are channel-major, [left 405 | right 405] (packing_ref2va.py _fill_audio_positions): one row is
25 ms, row k of each half is clip time k * 0.025 s. rows2076.py took them as 810 rows of 12.5 ms: its word rows were wrong
(its rows 504-554 are the right channel at 2.5-3.7 s). This script replaces those rows.
  words2076.py <out/dump1> <saved dir>"""
import json, sys
from pathlib import Path
import numpy as np
O, S = Path(sys.argv[1]), Path(sys.argv[2]); D = O / "dump"
SIG = [1.0, 0.9343, 0.7285, 0.3418, 0.1357, 0.0453]
SIG4 = [1.0, 0.8654, 0.4362, 0.1020]
F = {"control": [f"c0-f0{i}" for i in range(6)], "coarse": ["c0-f00", "c0-f01", "c1-f00", "c1-f01", "c1-f02", "c1-f03"], "audio4": [f"c1-f0{i}" for i in range(4)]}
FIN = {"control": "c0-final-audio.npy", "coarse": "c1-final-audio.npy", "audio4": "c1-final-audio.npy"}
ld = lambda p: np.load(p).astype(np.float64)
X = {a: [ld(D / a / f"{f}-xa.npy")[-810:] for f in F[a]] for a in F}
V = {a: [ld(D / a / f"{f}-va.npy")[-810:] for f in F[a]] for a in F}
FL = {a: ld(D / a / FIN[a])[-810:] for a in F}


def rows(t0, t1):
    a, b = int(round(t0 / 0.025)), int(round(t1 / 0.025))
    return np.r_[a:b, 405 + a:405 + b]


W = {"make 6.30-6.58": rows(6.30, 6.58), "carrots 6.58-6.93": rows(6.58, 6.93), "instantly 7.26-7.94": rows(7.26, 7.94),
     "first line 0-4.0 s": rows(0, 4.0), "rabbit line 4.2-8.65 s": rows(4.2, 8.65), "all": np.r_[0:810]}
rel = lambda a, b, r: float(np.linalg.norm(a[r] - b[r]) / np.linalg.norm(b[r]))
cor = lambda a, b, r: float(np.corrcoef(a[r].ravel(), b[r].ravel())[0, 1])
out = {"layout": "target sound rows = [left 405 | right 405], 25 ms a row", "words": {}, "seconds": {}}
print("left against right channel of the control's final sound latent, corr:", round(cor(FL["control"][:405], FL["control"][405:], np.r_[0:405]), 3))
print("\n== coarse against control per forward, by word (rows of both channels); floor 0 (control equals task 1870's dense dump)")
print("window | per forward 1..6: input rel diff / v rel / x0 corr")
for w, r in W.items():
    cells = []
    for i in range(6):
        x0c, x0k = X["control"][i] + SIG[i] * V["control"][i], X["coarse"][i] + SIG[i] * V["coarse"][i]
        cells.append((rel(X["coarse"][i], X["control"][i], r), rel(V["coarse"][i], V["control"][i], r), cor(x0k, x0c, r)))
    out["words"][w] = cells
    print(f"{w:24s} | " + " | ".join(f"{a:.3f} {b:.2f} {c:5.2f}" for a, b, c in cells) + f" | final corr {cor(FL['coarse'], FL['control'], r):.2f}")
print("\n== coarse against control per forward, v rel per second of the clip (both channels)")
print("fwd | " + " ".join(f"{s:4d}" for s in range(10)))
for i in range(6):
    r = [rel(V["coarse"][i], V["control"][i], rows(s, s + 1)) for s in range(10)]
    out["seconds"][f"v_rel_fwd{i + 1}"] = r
    print(f"{i + 1}   | " + " ".join(f"{x:4.2f}" for x in r))
print("input rel diff per second:")
for i in range(6):
    print(f"{i + 1}   | " + " ".join(f"{rel(X['coarse'][i], X['control'][i], rows(s, s + 1)):4.2f}" for s in range(10)))
for a in ("coarse", "audio4"):
    r = [cor(FL[a], FL["control"], rows(s, s + 1)) for s in range(10)]
    out["seconds"][f"final_corr_{a}"] = r
    print(f"final sound latent corr {a}-control per second: " + " ".join(f"{x:4.2f}" for x in r))
print("\n== when each arm's own words are fixed: corr of the x0 estimate after forward i with the arm's own final")
for a, sg in (("control", SIG), ("coarse", SIG), ("audio4", SIG4)):
    for w in ("make 6.30-6.58", "carrots 6.58-6.93", "instantly 7.26-7.94", "rabbit line 4.2-8.65 s", "first line 0-4.0 s"):
        print(f"{a:8s} {w:24s} " + " ".join(f"{cor(X[a][i] + sg[i] * V[a][i], FL[a], W[w]):.2f}" for i in range(len(sg))))
print("\n== candidate arm audio4 against control and against coarse, final sound latent corr by window")
for w, r in W.items():
    print(f"{w:24s} audio4-control {cor(FL['audio4'], FL['control'], r):.2f} | coarse-control {cor(FL['coarse'], FL['control'], r):.2f} | audio4-coarse {cor(FL['audio4'], FL['coarse'], r):.2f}")
(S / "words2076.json").write_text(json.dumps(out, indent=1))
