"""Task 1062 numbers: the file's rope.inv_freq beside the formula, and every sigma list side by side.

Run: python3 -I num1062.py <v1t.safetensors> <hyperflow.safetensors>
ComfyUI's scheduler maths is re-typed here from the lines read at commit 77a66bf3 (comfy/model_sampling.py
time_snr_shift and ModelSamplingDiscreteFlow, comfy/samplers.py simple_scheduler); no ComfyUI code is run.
"""
import json
import struct
import sys

import numpy as np


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def tensor(path, key):
    h, base = header(path)
    e = h[key]
    a, b = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    if e["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(e["shape"])
    return np.frombuffer(raw, dtype={"F32": "<f4", "F16": "<f2", "F64": "<f8"}[e["dtype"]]).reshape(e["shape"])


def shift(s, k):
    return k * s / (1 + (k - 1) * s)


def comfy_simple(steps, k=12.0):
    # ModelSamplingDiscreteFlow: sigmas[i] = time_snr_shift(shift, (i+1)/1000), i = 0..999
    table = shift(np.arange(1, 1001, dtype=np.float64) / 1000.0, k).astype(np.float32)
    ss = len(table) / steps
    return [float(table[-(1 + int(x * ss))]) for x in range(steps)] + [0.0]


def ours(forwards, k=12.0):
    base = np.linspace(1.0, 0.0, forwards + 1, dtype=np.float32)
    return [float(x) for x in shift(base, np.float32(k))]


def unshift(s, k=12.0):
    s = np.asarray(s, dtype=np.float64)
    return s / (k - (k - 1) * s)


def fmt(v):
    return " ".join(f"{x:.4f}" for x in v)


if __name__ == "__main__":
    v1t, hf = sys.argv[1], sys.argv[2]
    inv = tensor(v1t, "rope.inv_freq").astype(np.float64).flatten()
    form = 1.0 / (10000.0 ** (np.arange(16, dtype=np.float64) / 16.0))
    form32 = form.astype(np.float32).astype(np.float64)
    print("rope.inv_freq file:", " ".join(f"{x:.6g}" for x in inv))
    print("rope formula fp32 :", " ".join(f"{x:.6g}" for x in form32))
    rel = (inv - form32) / form32
    print("rope relative diff (file - formula)/formula:", " ".join(f"{x:+.2e}" for x in rel))
    print("rope max |rel diff| %.3e" % np.abs(rel).max())
    # worst angle error over a 10 s 1344x768 clip: positions reach about text_len + 72 frames*5/3... report per unit position
    tab = tensor(v1t, "adaln_t_table")
    print("adaln_t_table shape", tab.shape, "min %.4f max %.4f" % (tab.min(), tab.max()))

    hh, _ = header(hf)
    meta = hh.get("__metadata__", {}) or {}
    print("hyperflow meta:", {k: str(v)[:200] for k, v in meta.items() if k.startswith("hyperflow")})
    hraw = json.loads(meta["hyperflow_sigmas"]) if "hyperflow_sigmas" in meta else None

    for n in (8, 6):
        c = comfy_simple(n)
        o = ours(n)
        print(f"-- {n} forwards, video shift 12")
        print("comfy simple :", fmt(c))
        print("ours         :", fmt(o))
        print("max |diff|   : %.5f" % max(abs(a - b) for a, b in zip(c, o)))
        print("comfy raw t  :", fmt(unshift(c)))
        print("ours raw t   :", fmt(unshift(o)))
    if hraw is not None:
        print("-- HyperFlow raw grid from the file:", fmt(hraw))
        print("HyperFlow shifted 12 :", fmt(shift(np.asarray(hraw, dtype=np.float64), 12.0)))
        print("10Eros 8 fw shifted  :", fmt(ours(8)))
        print("HyperFlow audio sh 3 :", fmt(shift(np.asarray(hraw, dtype=np.float64), 3.0)))
        print("10Eros audio shift 3 :", fmt(ours(8, 3.0)))
    # ComfyUI audio: time_shift_sigma(sigma_v, 12, 3) = shift3(unshift12(sigma_v))
    c = np.asarray(comfy_simple(8), dtype=np.float64)
    print("comfy audio (closed form from video) :", fmt(shift(unshift(c), 3.0)))
    print("ours audio (own shift-3 schedule)    :", fmt(ours(8, 3.0)))
