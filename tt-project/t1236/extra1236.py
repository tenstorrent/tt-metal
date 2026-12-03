#!/usr/bin/env python3
"""extra1236.py: three extra reads on the follow-up cells' lossless frames (task #1236), none of them the rule's number.
  1. per pair and window: the sign-text flicker (first.py's formula, frames 24..last) on the lossless Y plane scaled to
     full range (x 255/219, as ffmpeg's gray decode of the export), and its mean at frames 17k and 17k+1 against the
     other frames: says whether the step every 17 frames is in the render or added by the x264 export.
  2. scene2: the flicker and the drift of the sign-text window over frames 160..last, where both clips look still.
  3. sheets/v1tf-seed2-2p-frames.png (two-pass frames 96, 120, 144, 200 beside the one pass, half size) and
     sheets/v1tf-scene2-2p-end.png (frames 200, 230, 242 of both clips, half size)."""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

X = Path("/home/smarton/fasth3/private/two-pass-erosmax")
O = Path("/home/smarton/fasth3/data/t1236/out")
W, H = 1344, 768
FS = W * H * 3 // 2
CELLS = {
    "seed44": ("v1t", "v1t-ex4s-10-f6-eu-s44", "v1t-ex4s-10-f8-2p-s44", {"text": (1150, 300, 192), "leaves": (0, 270, 192)}),
    "seed2": ("v1tf", "v1tf-ex4s-10-f6-eu-s42", "v1tf-ex4s-10-f8-2p-s42", {"text": (1150, 300, 192), "leaves": (0, 270, 192)}),
    "scene2": ("v1tf", "v1tf-ex1s-10-f6-eu-s44", "v1tf-ex1s-10-f8-2p-s44", {"text": (600, 60, 192), "poster": (272, 380, 192)}),
    "fl": ("v1tf", "v1tf-ex4fl-10-f6-eu-s44", "v1tf-ex4fl-10-f8-2p-s44", {"text": (1150, 300, 192), "leaves": (0, 270, 192)}),
}


def frames(lot, name):
    p = O / lot / f"{name}.yuv"
    if not p.exists():
        return None
    return np.memmap(p, np.uint8, "r").reshape(-1, FS)


def y_win(m, box, t0=0, t1=None):
    x0, y0, s = box
    t1 = len(m) if t1 is None else t1
    out = np.empty((t1 - t0, s, s), np.float32)
    for i, t in enumerate(range(t0, t1)):
        out[i] = m[t, : W * H].reshape(H, W)[y0 : y0 + s, x0 : x0 + s]
    return (out - 16.0) * (255.0 / 219.0)


def export_win(name, box):  # the same window from the x264 export, decoded to gray as pair1236.py does
    x0, y0, s = box
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(X / "clips" / f"{name}.mp4"), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)[:, y0 : y0 + s, x0 : x0 + s].astype(np.float32)


def rgb_half(m, t):
    y = m[t, : W * H].reshape(H, W).astype(np.float32)
    u = m[t, W * H : W * H * 5 // 4].reshape(H // 2, W // 2).astype(np.float32) - 128
    v = m[t, W * H * 5 // 4 :].reshape(H // 2, W // 2).astype(np.float32) - 128
    y = (y[0::2, 0::2] + y[1::2, 0::2] + y[0::2, 1::2] + y[1::2, 1::2]) / 4
    y = (y - 16) * (255 / 219)
    k = 255 / 224
    r = y + 1.402 * v * k
    g = y - 0.344136 * u * k - 0.714136 * v * k
    b = y + 1.772 * u * k
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def series(win):
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return np.abs(d).mean((1, 2))


def main():
    rows = {}
    for cell, (lot, one, two, wins) in CELLS.items():
        ms = [frames(lot, one), frames(lot, two)]
        if ms[0] is None or ms[1] is None:
            print(f"EXTRA1236 {cell}: lossless frames not on disk, not read")
            continue
        n = min(len(m) for m in ms)
        for wname, box in wins.items():
            r = {}
            for arm, m, name in zip(("one_pass", "two_pass"), ms, (one, two)):
                s = series(y_win(m, box, 0, n))
                ew = export_win(name, box)
                r_exp = round(float(series(ew)[24:].mean()), 3)
                lw = y_win(m, box, 0, n)
                gap = np.abs(ew[:n] - lw)  # the export against the lossless frame, same window
                r_fit = round(float(gap.mean()), 2)
                at = [s[t - 1] for t in range(25, n) if t % 17 in (0, 1)]
                rest = [s[t - 1] for t in range(25, n) if t % 17 not in (0, 1)]
                r[arm] = {"lossless_static": round(float(s[24:].mean()), 3), "at_17k": round(float(np.mean(at)), 3),
                          "rest": round(float(np.mean(rest)), 3), "export_static_this_script": r_exp,
                          "export_minus_lossless_abs": r_fit}  # fmt: skip
                win = y_win(m, box, 0, n)
                for k in (2, 4, 8):  # the same flicker on k x k block means: grain averages out, moving edges stay
                    sk = series(win.reshape(n, box[2] // k, k, box[2] // k, k).mean((2, 4)))
                    r[arm][f"static_{k}x{k}"] = round(float(sk[24:].mean()), 3)
                if cell == "scene2" and wname == "text":
                    w = y_win(m, box, 160, n)
                    r[arm]["static_160_on"] = round(float(series(w).mean()), 3)
                    r[arm]["drift_160_to_last"] = round(float(np.abs(w[-1] - w[0]).mean()), 2)
            rows[f"{cell}/{wname}"] = r
            a, b = r["one_pass"], r["two_pass"]
            print(f"EXTRA1236 {cell} {wname}: lossless flicker one pass {a['lossless_static']} two-pass {b['lossless_static']} "
                  f"R {b['lossless_static'] / a['lossless_static']:.3f} | frames 17k,17k+1 against the rest: one pass {a['at_17k']} / {a['rest']}, "
                  f"two-pass {b['at_17k']} / {b['rest']}, R of the rest {b['rest'] / a['rest']:.3f}")  # fmt: skip
            print(f"EXTRA1236 {cell} {wname} lossless, block means 2x2 / 4x4 / 8x8: one pass {a['static_2x2']} / {a['static_4x4']} / {a['static_8x8']}, "
                  f"two-pass {b['static_2x2']} / {b['static_4x4']} / {b['static_8x8']}, R {b['static_2x2'] / a['static_2x2']:.3f} / "
                  f"{b['static_4x4'] / a['static_4x4']:.3f} / {b['static_8x8'] / a['static_8x8']:.3f}")  # fmt: skip
            print(f"EXTRA1236 {cell} {wname} check: this script's formula on the export gives one pass {a['export_static_this_script']} "
                  f"two-pass {b['export_static_this_script']} (pair1236.py's rows are in rows/pair-*.json); mean |export - lossless| "
                  f"{a['export_minus_lossless_abs']} / {b['export_minus_lossless_abs']} grey levels")  # fmt: skip
            if "static_160_on" in a:
                print(f"EXTRA1236 {cell} {wname} frames 160..last: one pass {a['static_160_on']} (drift {a['drift_160_to_last']}) "
                      f"two-pass {b['static_160_on']} (drift {b['drift_160_to_last']}) R {b['static_160_on'] / a['static_160_on']:.3f}")  # fmt: skip
        if cell == "seed2":
            fr = [96, 120, 144, 200]
            sheet = np.concatenate([np.concatenate([rgb_half(m, t) for t in fr], 1) for m in ms], 0)
            Image.fromarray(sheet).save(X / "sheets" / "v1tf-seed2-2p-frames.png")
        if cell == "scene2":
            fr = [200, 230, n - 1]
            sheet = np.concatenate([np.concatenate([rgb_half(m, t) for t in fr], 1) for m in ms], 0)
            Image.fromarray(sheet).save(X / "sheets" / "v1tf-scene2-2p-end.png")
    (X / "rows" / "extra-v1tf.json").write_text(json.dumps(rows, indent=1) + "\n")


main()
