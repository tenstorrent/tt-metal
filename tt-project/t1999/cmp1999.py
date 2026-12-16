"""Task 1999: the lane's proof block against its blx04 twin (task 1991, job j1, arm st5-off).

python3 cmp1999.py <lane out dir with rows.jsonl and exports> [<twin out dir>]
Prints one line per clip (kind, shift): video and audio hash equal or not, then for the exported clip the PSNR of
the key-frame luma (ykeys-*.npy) and the largest audio difference when the files differ. Hashes are the drivers'
own (sha256[:16] of the arrays), so equal hashes mean equal frames and equal sound.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARM = "st5-off"
lane = Path(sys.argv[1])
twin = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/t1991/out/j1")


def clips(folder):
    out = {}
    for line in (folder / "rows.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("row") == "clip" and r.get("arm") == ARM:
            out[(r["kind"], r["shift"])] = r  # a later try of the same clip replaces the earlier one
    return out


a, b = clips(lane), clips(twin)
same = 0
for key in sorted(b, key=str):
    if key not in a:
        print(f"clip {key}: not on the lane")
        continue
    x, y = a[key], b[key]
    v, s = x["sha"] == y["sha"], x["audio_sha"] == y["audio_sha"]
    same += v and s
    print(
        f"clip {key}: video {'equal' if v else 'DIFFERS'} ({x['sha']} / {y['sha']}), "
        f"audio {'equal' if s else 'DIFFERS'}; lane wall {x.get('wall_s')} s load1 {x.get('load1')} "
        f"aiclk {x.get('aiclk')}; twin wall {y.get('wall_s')} s"
    )
print(f"equal clips: {same} of {len(b)}")
for name in ("ykeys-st5-off-s42.npy", "audio-st5-off-s42.npy"):
    p, q = lane / name, twin / name
    if not (p.exists() and q.exists()):
        print(f"{name}: missing on {'the lane' if not p.exists() else 'the twin'}")
        continue
    u, w = np.load(p).astype(np.float64), np.load(q).astype(np.float64)
    if u.shape != w.shape:
        print(f"{name}: shapes differ {u.shape} / {w.shape}")
    elif np.array_equal(u, w):
        print(f"{name}: equal {u.shape}")
    elif name.startswith("ykeys"):
        peak = 255.0 if w.max() > 1.5 else 1.0
        mse = ((u - w) ** 2).reshape(u.shape[0], -1).mean(axis=1)
        psnr = 10 * np.log10(peak**2 / np.maximum(mse, 1e-12))
        first = int(np.argmax(mse > 0))
        print(f"{name}: PSNR min {psnr.min():.2f} dB, mean {psnr.mean():.2f} dB, first key frame that differs {first}")
    else:
        print(f"{name}: largest difference {np.abs(u - w).max():.6f} of peak {np.abs(w).max():.6f}")
