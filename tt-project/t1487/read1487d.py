#!/usr/bin/env python3
"""read1487d.py D: the byte, frame-1 and seconds lines of the device on/off job (RULE.txt P3 a, b, d and P4).

Head clips are label v1tl (key on: arm 2p, key off: arm 2o), base clips label v1th; HyperFlow hffml against hffmh."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ramp1487 as ref  # noqa: E402

D, (H, W) = Path(sys.argv[1]), (768, 1344)
S, FL, HF = "ex4s-10-f8-{}-s44", "ex4fl-10-f3r1-2e-s44", "mos-n243-S-t-s44"


def path(label, case, ext="yuv", root="out"):
    return D / root / label / f"{label}-{case}.{ext}"


def same(a, b):
    if not (a.exists() and b.exists()):
        return "MISSING " + " ".join(p.name for p in (a, b) if not p.exists())
    x, y = np.fromfile(a, np.uint8), np.fromfile(b, np.uint8)
    if x.size == y.size and np.array_equal(x, y):
        return f"equal ({x.size} bytes)"
    return f"DIFFER (sizes {x.size} {y.size}" + (f", {int((x != y).sum())} bytes differ)" if x.size == y.size else ")")


def secs(label, case):
    p = path(label, case, "json")
    return json.loads(p.read_text()).get("render_s") if p.exists() else None


on, off = path("v1tl", S.format("2p")), path("v1tl", S.format("2o"))
print("P3a key off against the base render:", same(off, path("v1th", S.format("2p"))))
print(
    "P3a key off, second render, against the base render:",
    same(path("v1tl", S.format("2o") + "-w2"), path("v1th", S.format("2p"))),
)
print(
    "P3a sound, key off against base:",
    same(path("v1tl", S.format("2o"), "aud.npy"), path("v1th", S.format("2p"), "aud.npy")),
)
print(
    "same request twice, key on:",
    same(on, path("v1tl", S.format("2p") + "-w2")),
    "| cold against warm:",
    same(on, path("v1tl", S.format("2p") + "-w")),
)
if on.exists() and off.exists():
    a, b = (np.fromfile(p, np.uint8).reshape(-1, H * 3 // 2, W) for p in (on, off))
    r, s, m = ref.curve(b, H, W)
    g8 = 1 / m[-1]
    want = ref.ramp_trim(b, H, W, m) if 0.93 <= g8 < 0.990 else b
    print(
        f"gain at frame 8 measured on the key-off clip: {g8:.4f} (trim {'on' if 0.93 <= g8 < 0.990 else 'left out: dead band'})"
    )
    print(
        "key on against ramp1487.ramp_trim of key off:",
        "equal" if np.array_equal(a, want) else f"DIFFER ({int((a != want).sum())} bytes)",
    )
    print(
        "P3c luma planes, on against off:",
        "identical" if np.array_equal(a[:, :H], b[:, :H]) else "DIFFER",
        "| frame 0 whole:",
        "identical" if np.array_equal(a[0], b[0]) else "DIFFER",
    )
    fr = (1, 2, 4, 8, 24, 48, 120)
    for who, v in (("on", a), ("off", b)):
        m0 = ref.mag(v[0], H, W)
        print(
            f"P3b raw frames, key {who}: chroma / own frame 0 at {fr}: "
            + " ".join(f"{ref.mag(v[k], H, W) / m0:.4f}" for k in fr)
        )
t = {k: secs("v1tl", S.format(k[:2]) + k[2:]) for k in ("2p", "2o", "2p-w2", "2o-w2", "2p-w")}
print("P3d seconds a clip (render_s):", json.dumps(t))
if None not in (t["2p"], t["2o"]):
    print(
        f"P3d on - off: {t['2p'] - t['2o']:+.2f} s"
        + (f"; second pair {t['2p-w2'] - t['2o-w2']:+.2f} s" if None not in (t["2p-w2"], t["2o-w2"]) else "")
    )
print("P4 ErosMax fast stream clip, head against base:", same(path("v1tl", FL), path("v1th", FL)))
print(
    "P4 HyperFlow 8-step clip, head against base:",
    same(path("hffml", HF, root="hf/out"), path("hffmh", HF, root="hf/out")),
)
