"""Task 2075: the joins of the decoded clips redone on the host from the raw 28-frame clips of one device decode.

  joins2075.py <arm>-clips.npy <arm>.yuv [--ref job432-control.yuv]
Clip j: head = frames 3:20 (output frames 17j .. 17j+16), tail = frames 23:28 (the old clip's version of output frames
17(j+1) .. 17(j+1)+4). As run, the tail cross-fades into the next head with weights 0, 0.2 .. 0.8 for the new clip,
so output frame 17k is the old clip's frame alone.
Prints JSON lines: the checks against the device's own join, the rows of each join variant (luma, both regions), the
frame-to-frame change at each position inside a decoded clip, and old against new at each join.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import phase17 as p17

H, W = 768, 1344


def rows(y):
    out = {}
    for name, reg in p17.REGIONS.items():
        s = p17.series(y, reg)
        order = np.argsort(s)[::-1][:14]
        out[name] = {
            "peaks_on_17": sum(1 for p in order if int(p) % 17 == 0),
            "lag17": round(p17.lagcorr(s, 17), 3),
            **p17.plain(y, reg),
        }
    return out


def box(a, reg):
    x0, x1, y0, y1 = reg
    return a[..., y0:y1, x0:x1].astype(np.float32)


def mad(a, b, reg):
    return round(float(np.abs(box(a, reg) - box(b, reg)).mean()), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("yuv")
    ap.add_argument("--ref")
    args = ap.parse_args()
    clips = np.load(args.clips, mmap_mode="r")
    n = clips.shape[0]
    total = 17 * n + 5
    head = lambda j: clips[j, 3:20, :H]
    tail = lambda j: clips[j, 23:28, :H]
    dev = p17.load_luma(args.yuv, W, H, total)
    chk = {"clips": list(clips.shape), "frames": total}
    chk["head_frames_equal"] = all(np.array_equal(dev[17 * j + 5 : 17 * j + 17], head(j)[5:]) for j in range(n))
    chk["frame_17k_is_old_tail"] = all(np.array_equal(dev[17 * j], tail(j - 1)[0]) for j in range(1, n))
    chk["end_is_last_tail"] = bool(np.array_equal(dev[17 * n :], tail(n - 1)))
    if args.ref:
        ref = p17.load_luma(args.ref, W, H, total)
        chk["luma_equal_ref"] = bool(np.array_equal(dev, ref))
        if not chk["luma_equal_ref"]:
            d = np.abs(dev.astype(np.int16) - ref.astype(np.int16))
            chk["ref_max_abs"] = int(d.max())
            chk["ref_frames_differ"] = int((d.reshape(total, -1).max(axis=1) > 0).sum())
        del ref
    print(json.dumps({"check": chk}), flush=True)
    print(json.dumps({"join": "device (as run)", **rows(dev)}), flush=True)
    wts = (np.arange(5, dtype=np.float32) / 5).reshape(5, 1, 1)
    for mode in ("nearest", "newhead", "oldtail", "half"):
        y = dev.copy()
        for j in range(1, n):
            a, b = tail(j - 1).astype(np.float32), head(j)[:5].astype(np.float32)
            if mode == "nearest":  # the same weights, plain rounding instead of the fixed dither
                y[17 * j : 17 * j + 5] = np.rint(a * (1 - wts) + b * wts)
            elif mode == "newhead":  # no cross-fade: the new clip from frame 17k on
                y[17 * j : 17 * j + 5] = head(j)[:5]
            elif mode == "oldtail":  # no cross-fade: the old clip up to frame 17k+4
                y[17 * j : 17 * j + 5] = tail(j - 1)
            else:  # both clips half and half on all five frames
                y[17 * j : 17 * j + 5] = np.rint((a + b) / 2)
        print(json.dumps({"join": mode, **rows(y)}), flush=True)
        del y
    # frame-to-frame change at each position inside a decoded clip (index i = change from clip frame i to i+1)
    for name, reg in p17.REGIONS.items():
        prof = np.zeros(27)
        for j in range(n):
            c = box(clips[j, :, :H], reg)
            prof += np.abs(c[1:] - c[:-1]).mean(axis=(1, 2))
        print(
            json.dumps({"inside_clip_step": name, "by_clip_frame": [round(float(v), 3) for v in prof / n]}), flush=True
        )
    # old clip against new clip at the joins
    for name, reg in p17.REGIONS.items():
        for k in list(range(1, n)):
            row = {
                "seam": 17 * k,
                "region": name,
                "prev_to_old": mad(tail(k - 1)[0], head(k - 1)[16], reg),
                "prev_to_new": mad(head(k)[0], head(k - 1)[16], reg),
                "old_vs_new": [mad(head(k)[i], tail(k - 1)[i], reg) for i in range(5)],
                "old_next": mad(tail(k - 1)[1], tail(k - 1)[0], reg),
                "new_next": mad(head(k)[1], head(k)[0], reg),
                "ordinary": round(float(np.mean([mad(head(k)[i + 1], head(k)[i], reg) for i in range(5, 16)])), 3),
            }
            if k in (1, 2):
                print(json.dumps(row), flush=True)
            if k == 1:
                acc = {key: [] for key in row if key not in ("seam", "region")}
            for key in acc:
                acc[key].append(row[key])
        mean = {key: np.round(np.mean(np.array(v, dtype=np.float64), axis=0), 3).tolist() for key, v in acc.items()}
        print(json.dumps({"seam": "mean of all", "region": name, **mean}), flush=True)


if __name__ == "__main__":
    main()
