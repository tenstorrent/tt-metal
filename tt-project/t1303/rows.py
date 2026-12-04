"""Task 1303: the rows file. One row a clip from steps.jsonl, then the end-of-clip profile from full_steps.jsonl.

Usage: python -I rows.py <steps.jsonl> <full_steps.jsonl> <out.txt>
"""
import json
import sys

import numpy as np

COLS = 8  # mesh columns the learned upscaler pads the latent frames to (latent_upscaler_minimax_h3.py pad_frames)
steps, full, out = sys.argv[1:4]
rows = [json.loads(line) for line in open(steps) if line.strip()]
fs = {r["clip"]: r for r in (json.loads(line) for line in open(full) if line.strip())}


def zone(st, k):
    """Mean step of the 4 pairs inside the 5 frames from frame 17k, over the mean of the 12 pairs before them."""
    return st[17 * k : 17 * k + 4].mean() / st[17 * k - 13 : 17 * k - 1].mean()


L = []
L.append("Task 1303 (2026-12-04): luma step of the last 4 frame pairs of each clip beside the clip's median step.")
L.append("Source: the mp4 exports (h264, yuv420p, 24 frames a second) under private/two-pass-shapes/clips and")
L.append("private/stream-split/euler/web-8plus3/clips. No lossless frames of these clips are kept. Each clip was")
L.append("decoded by ffmpeg to 8-bit luma; a step is the mean absolute luma difference of two frames in a row.")
L.append("Rule (set in the task's spec before any clip was read): 'frozen' = a step between two of the last")
L.append("frames under a tenth of the clip's median step. One seed and one scene a shape, but 10 s 1344x768.")
L.append("Columns: shape | model | seed | arm | frames | pad | the last 4 steps | median | verdict | low | end")
L.append("  pad: latent frames the learned upscaler adds and crops again (two-pass only; (-(5n+2)) mod 8)")
L.append("  low: pairs under the same bar anywhere before the last 4 (a clip with still parts has them too)")
L.append("  end: mean of the last 4 steps over the mean of the 12 steps before the last 5 pairs")
L.append("")
for src, title in (("two-pass-shapes", "private/two-pass-shapes/clips (hedgehog start picture ex4)"),
                   ("web-8plus3", "private/stream-split/euler/web-8plus3/clips (10 s 1344x768; scenes ex2 and ex4)")):
    L.append(title)
    for r in rows:
        if r["src"] != src:
            continue
        n = (r["frames"] - 5) // 17
        pad = str((-(5 * n + 2)) % COLS) if r["arm"].startswith("two-pass") else "-"
        st = np.array(fs[r["clip"]]["steps"])
        L.append(f"{r['shape']:<23} | {r['model']:<11} | {r['seed']} | {r['arm']:<27} | {r['frames']:3d} | {pad:>3} | "
                 + " ".join(f"{x:6.3f}" for x in r["last4"]) + f" | {r['median']:6.3f} | "
                 + ("FROZEN    " if r["frozen"] else "not frozen") + f" | {r['under_bar_elsewhere']:2d} | {zone(st, n):4.2f}")
    L.append("")
L.append("Counts (frozen clips of clips read):")
for arm in sorted({r["arm"] for r in rows}):
    a = [r for r in rows if r["arm"] == arm]
    L.append(f"  {arm:<27} {sum(r['frozen'] for r in a):2d} of {len(a):2d}")
L.append("")
L.append("Profile around a 17-frame decode part's end, median over clips or seams (step over the mean of the 12")
L.append("steps before). Pairs 0..3 lie inside the 5 frames from frame 17k; at a clip's end these are its last 4.")
P = list(range(-3, 4))
L.append("  " + " " * 44 + " ".join(f"{p:5d}" for p in P))
inner, end = {}, {}
for r in rows:
    st = np.array(fs[r["clip"]]["steps"])
    n = (r["frames"] - 5) // 17
    for k in range(1, n + 1):
        local = st[17 * k - 13 : 17 * k - 1].mean()
        (end if k == n else inner).setdefault(r["arm"], []).append([st[17 * k + p] / local for p in P])
for name, d in (("inside the clip", inner), ("clip end", end)):
    for arm in sorted(d):
        a = np.array(d[arm])
        L.append(f"  {name:<15} {arm:<27} " + " ".join(f"{x:5.2f}" for x in np.median(a, axis=0)) + f"   ({len(a)})")
L.append("")
L.append("Read: the last 5 frames of a clip are the last decoded part's overlap, written without a cross-fade")
L.append("(models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py:242-243, as in the authors' decode). No frame")
L.append("is repeated: no step is 0. One pass shows the slow-down too; two-pass with the LCM step shows it more.")
with open(out, "w") as f:
    f.write("\n".join(L) + "\n")
print(len(L), "lines")
