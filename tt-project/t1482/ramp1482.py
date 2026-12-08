#!/usr/bin/env python3
"""ramp1482.py: the pixel-ramp cell of the colour rule (RULE.txt, its pixel-ramp lines). CPU only.

  stat MP4 JSON OUT.json            r_k = chroma magnitude(k) / (0) for k = 1..8 (frame minus a 16 px border), the
                                    smoothed s_k and the running maximum m_k, with the CPU seconds of the measure.
  apply MP4 JSON DST NAME TAG CURVE.json [CURVE.json ...]
                                    NAME.TAG.yuv: frames 1..8 get 128 + (P - 128) / m_k on U and V, frames 9 to the
                                    end 1 / m_8, with m_k the mean of the listed curves; frame 0 and luma stay.
The 8-bit write (one fixed 4x4 ordered-dither pattern) is lever A's, from trim1482.py."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trim1482 import CF, M, bayer  # noqa: E402

K = range(1, 9)


def decode(mp4, rec, frames=None):
    n, h32, w = json.loads(Path(rec).read_text())["raw"]["shape"]
    cut = ["-frames:v", str(frames)] if frames else []
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp4, "-vsync", "0", *cut, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    vid = np.frombuffer(raw, np.uint8).reshape(-1, h32, w)
    assert len(vid) == (frames or n), (len(vid), n)
    return vid, raw, h32 * 2 // 3, w


def chroma_planes(f, h, w):
    q = h // 4
    return [f[a : a + q].reshape(h // 2, w // 2).astype(np.float32) for a in (h, h + q)]


def mag(f, h, w):
    u, v = (p[M:-M, M:-M] for p in chroma_planes(f, h, w))
    return float(np.hypot(u - 128, v - 128).mean())


def stat(mp4, rec, out):
    vid, _, h, w = decode(mp4, rec, 9)
    t0 = time.perf_counter()
    m0 = mag(vid[0], h, w)
    r = [mag(vid[k], h, w) / m0 for k in K]
    e = [r[0], *r, r[-1]]
    s = [(e[i - 1] + 2 * e[i] + e[i + 1]) / 4 for i in range(1, 9)]
    m = list(np.maximum.accumulate(s))
    d = {"r": r, "s": s, "m": [float(x) for x in m], "stat_s": round(time.perf_counter() - t0, 3)}
    Path(out).write_text(json.dumps(d, indent=1))
    print(f"stat {Path(out).stem}: r " + " ".join(f"{x:.4f}" for x in r) + " | m " + " ".join(f"{x:.4f}" for x in m)
          + f" | cpu s {d['stat_s']}", flush=True)  # fmt: skip


def apply(mp4, rec, dst, name, tag, curves):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    m = np.mean([json.loads(Path(c).read_text())["m"] for c in curves], 0)
    vid, _, h, w = decode(mp4, rec)
    n, q = len(vid), h // 4
    dither = np.tile(bayer(4), (h // 8 + 1, w // 8 + 1))[: h // 2, : w // 2].astype(np.float32)
    new, t0 = vid.copy(), time.perf_counter()
    for k in range(1, n):
        g = 1 / m[min(k, 8) - 1]
        for p, a in zip(chroma_planes(vid[k], h, w), (h, h + q)):
            new[k, a : a + q] = np.clip(np.floor(128 + g * (p - 128) + dither), 0, 255).astype(np.uint8).reshape(q, w)
    t = time.perf_counter() - t0
    assert (new[:, :h] == vid[:, :h]).all() and (new[0] == vid[0]).all()
    m0 = mag(vid[0], h, w)
    d = {"name": name, "tag": tag, "curves": [str(c) for c in curves], "m": [float(x) for x in m], "apply_s": round(t, 3),
         "chroma_f0": {str(k): round(mag(new[k], h, w) / m0, 4) for k in CF if k < n},
         "a0_chroma_f0": {str(k): round(mag(vid[k], h, w) / m0, 4) for k in CF if k < n}}  # fmt: skip
    shutil.copyfile(rec, dst / f"{name}.json")
    (dst / f"{name}.{tag}.yuv").write_bytes(new.tobytes())
    (dst / f"{name}.{tag}.ramp.json").write_text(json.dumps(d, indent=1))
    print(f"apply {name} {tag}: gain 1..8 " + " ".join(f"{1 / x:.4f}" for x in m) + f" | chroma / frame 0 at {CF}: a0 "
          + " ".join(f"{v:.3f}" for v in d["a0_chroma_f0"].values()) + f" | {tag} "
          + " ".join(f"{v:.3f}" for v in d["chroma_f0"].values()) + f" | cpu s {d['apply_s']}", flush=True)  # fmt: skip


if __name__ == "__main__":
    a = sys.argv[1:]
    stat(*a[1:4]) if a[0] == "stat" else apply(*a[1:6], a[6:])
