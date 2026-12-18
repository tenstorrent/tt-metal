#!/usr/bin/env python3
"""Task 2083: run a kept raw yuv420p clip through the tree's AnchorFade (as the decode would hand it, in chunks),
write the result and print the before / after rows.  proto2083.py <in.yuv> <out.yuv> [--still A] [--step T]"""
import argparse, json, sys
import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t2080/scratch")
import phase17
from models.tt_dit.pipelines.minimax_h3 import anchor_fade

W, H = 1344, 768
BOXES = {"hedgehog": (150, 560, 330, 700), "rabbit": (800, 1150, 300, 700)}  # x0, x1, y0, y1: the moving characters


def rows(y):
    out = {}
    for name, region in phase17.REGIONS.items():
        s = phase17.series(y, region)
        peaks = np.argsort(s)[::-1][:14]
        p = phase17.plain(y, region)
        x0, x1, y0, y1 = region
        r = y[:, y0:y1, x0:x1].astype(np.float32)
        d1 = np.abs(r[1:] - r[:-1]).mean(axis=(1, 2))  # index t: change from frame t to t + 1
        t = np.arange(d1.size)
        near = ((t % 17) >= 15) | ((t % 17) <= 1)  # the four changes around a mark: 15>16, 16>17, 17>18, 18>19
        near &= t >= 15
        out[name] = {
            "peaks17": int(sum(int(k) % 17 == 0 for k in peaks)),
            "lag17": round(phase17.lagcorr(s, 17), 3),
            "d2_mark": p["d2_17k"],
            "d2_else": p["d2_other"],
            "ratio": p["seam_ratio"],
            "d1_near": round(float(d1[near].mean()), 3),
            "d1_max_near": round(float(d1[near].max()), 3),
            "d1_else": round(float(d1[~near].mean()), 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"), ap.add_argument("dst")
    ap.add_argument("--still", type=float), ap.add_argument("--step", type=int)
    ap.add_argument("--chunk", type=int, default=17)
    a = ap.parse_args()
    if a.still is not None:
        anchor_fade._STILL = a.still
    if a.step is not None:
        anchor_fade._STEP = a.step
    fs = W * H * 3 // 2
    src = np.memmap(a.src, dtype=np.uint8, mode="r")
    n = src.size // fs
    off = np.asarray(src).reshape(n, H * 3 // 2, W)
    on = off.copy()
    got = []
    fade = anchor_fade.AnchorFade(H, lambda frames: got.append(len(frames)))
    at = 0
    for size in [5] + [a.chunk] * (n // a.chunk + 1):  # uneven hand-ins, as a streamed decode gives
        part = on[at : at + size]
        if len(part):
            part.flags.writeable = False
            fade(part)
        at += size
    assert sum(got) == n, (sum(got), n)
    on.tofile(a.dst)
    yo, yn = off[:, :H], on[:, :H]
    changed = [t for t in range(n) if not np.array_equal(off[t], on[t])]
    allowed = {b + d for b in range(17, n - 2, 17) for d in (-1, 0, 1)}
    mse = ((yo[changed].astype(np.float32) - yn[changed]) ** 2).mean(axis=(1, 2))
    psnr = 10 * np.log10(255**2 / np.maximum(mse, 1e-9))
    marks = list(range(17, n - 2, 17))
    edited = np.mean([(yo[b] != yn[b]).mean() for b in marks])
    box = {
        k: round(float(np.mean([(yo[b, y0:y1, x0:x1] != yn[b, y0:y1, x0:x1]).mean() for b in marks])), 3)
        for k, (x0, x1, y0, y1) in BOXES.items()
    }
    cb = {k: [] for k in ("u", "v")}
    q = H // 4
    for name, lo in (("u", H), ("v", H + q)):
        for arr in (off, on):
            c = arr[:, lo : lo + q].reshape(n, H // 2, W // 2)[:, 110:130, 595:663].astype(np.float32)  # the rail
            d = np.abs(c[:-2] - 2 * c[1:-1] + c[2:]).mean(axis=(1, 2))
            t = np.arange(1, 1 + d.size)
            cb[name].append(round(float(d[t % 17 == 0].mean() / d[t % 17 != 0].mean()), 3))
    print(
        json.dumps(
            {
                "clip": a.src.split("/")[-1],
                "still": anchor_fade._STILL,
                "step": anchor_fade._STEP,
                "before": rows(yo),
                "after": rows(yn),
                "frames_changed": len(changed),
                "outside_marks": sorted(set(changed) - allowed),
                "ypsnr_min": round(float(psnr.min()), 2),
                "ypsnr_mean_changed": round(float(psnr.mean()), 2),
                "px_edited_mark_frame": round(float(edited), 3),
                "px_edited_in_box": box,
                "rail_chroma_ratio_before_after": cb,
                "hand_outs": len(got),
            }
        )
    )


main()
