#!/usr/bin/env python3
"""Stage (f) helper of task 1136: which arithmetic reproduces the Y bytes the device wrote.

The kernel (ttnn/cpp/ttnn/operations/experimental/rgb_to_yuv/device/kernels/compute/yuv_compute.cpp) works in bf16:
Y = wr*R + wg*G + wb*B + off, each product and sum packed to bf16, clamped to [0, 255], cast to uint8. Here the same
chain runs in numpy on the captured canvas with each rounding choice (inputs, weights, products and sums, final cast),
and each variant is scored by the share of pixels equal to the device's and by the line device Y against it.
    python3 -I -B stage_f_model.py <clips dir> <clip name>
"""
import importlib.util
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("stage_f", os.path.join(HERE, "stage_f.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def bf16(x, mode):
    """float32 values with the low 16 bits dropped: 'near' (ties to even), 'trunc' (toward zero), 'exact' (kept)."""
    x = np.atleast_1d(np.asarray(x, dtype=np.float32))
    if mode == "exact":
        return x
    b = x.view(np.uint32).astype(np.int64)
    if mode == "near":
        b = b + 0x7FFF + ((b >> 16) & 1)
    elif mode == "up":
        b = b + 0x8000
    b = (b & 0xFFFF0000).astype(np.uint32)
    return b.view(np.float32)


def cast(y, mode):
    y = np.clip(y, 0.0, 255.0)
    if mode == "trunc":
        return np.floor(y)
    if mode == "half-up":
        return np.floor(y + 0.5)
    return np.rint(y)


def main():
    root, name = sys.argv[1], sys.argv[2]
    cv, how = S.canvas(root, name)
    rec = json.load(open(os.path.join(root, name + ".json")))
    w, h = 1344, 768
    n = int(rec["raw"]["shape"][0])
    raw = np.memmap(os.path.join(root, name + ".yuv"), dtype=np.uint8, mode="r").reshape(n, h * 3 // 2, w)
    info = json.load(open(os.path.join(root, name + ".stage_f.json")))
    off = int(info["canvas_frame_of_clip_frame_0"])
    dev = raw[0, :h].astype(np.float64)
    rgb = np.clip(cv[:, off], -1.0, 1.0).astype(np.float32)
    exact = S.bt601(cv[:, off])[0]
    a, b = np.polyfit(exact.ravel(), dev.ravel(), 1)
    print("device Y against the float64 conversion: device = %.5f x %+.3f (crosses at %.1f); equal to its rounding on %.3f of pixels"
          % (a, b, -b / (a - 1.0) if a != 1.0 else float("nan"), (dev == np.rint(exact)).mean()))
    coef = (109.5 * 0.299, 109.5 * 0.587, 109.5 * 0.114, 125.5)
    rows = []
    for m_in, m_w, m_op, m_cast in itertools.product(("near", "trunc", "exact"), ("near", "trunc", "exact"), ("near", "trunc", "up", "exact"),
                                                     ("near", "trunc", "half-up")):
        r, g, bl = (bf16(c, m_in) for c in rgb)
        wr, wg, wb, o = (bf16(np.float32(c), m_w) for c in coef)
        p = bf16(r * wr, m_op)
        p = bf16(p + bf16(g * wg, m_op), m_op)
        p = bf16(p + bf16(bl * wb, m_op), m_op)
        y = cast(bf16(p + o, m_op), m_cast).astype(np.float64)
        e = dev - y
        rows.append(((e == 0).mean(), float(e.mean()), m_in, m_w, m_op, m_cast, np.polyfit(y.ravel(), dev.ravel(), 1)))
    rows.sort(key=lambda t: -t[0])
    print("bf16 weights (near): %s; their sum %.4f against 109.5" % (" ".join("%.4f" % float(bf16(np.float32(c), "near")) for c in coef[:3]),
                                                                   sum(float(bf16(np.float32(c), "near")) for c in coef[:3])))
    print("variant (inputs, weights, products and sums, cast): share equal to the device, mean device minus variant, device = a x + b")
    for eq, mean, m_in, m_w, m_op, m_cast, (a, b) in rows[:12]:
        print("  %-6s %-6s %-6s %-8s equal %.4f mean %+.3f line %.5f x %+.3f" % (m_in, m_w, m_op, m_cast, eq, mean, a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
