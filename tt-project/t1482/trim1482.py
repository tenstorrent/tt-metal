#!/usr/bin/env python3
"""trim1482.py MP4 JSON DST NAME: lever A (constant pixel trim) of the colour rule, RULE.txt. CPU only.

Decodes an as-served raw export (MP4, with the clip's record JSON) and writes into DST the frames rule1449.py's
`post` reads: NAME.a0.yuv (the decoded frames untouched: the base, through the same second export), NAME.ps.yuv
(shift: frames >= 1 get U - d_U and V - d_V, d_P = median over frames 1..8 of mean P(k) - mean P(0)) and NAME.pg.yuv
(gain: frames >= 1 get 128 + g x (P - 128), g = 1 / median over frames 1..8 of chroma magnitude(k) / (0)), each
measured over the frame minus a 16 px border. Frame 0 and all luma stay. The sub-level part is written with one
fixed 4x4 ordered-dither pattern, the same in every frame. NAME.json is the record's copy; NAME.trim.json has the
constants, the chroma magnitude against frame 0 before the second export and the trim's CPU seconds."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

M, WIN, CF = 8, range(1, 9), (1, 2, 4, 8, 24, 48, 120)


def bayer(n):
    b = np.zeros((1, 1))
    while b.shape[0] < n:
        b = np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])
    return (b + 0.5) / b.size


def main():
    mp4, rec, dst, name = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    n, h32, w = json.loads(rec.read_text())["raw"]["shape"]
    h, ch, cw = h32 * 2 // 3, h32 // 3, w // 2
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp4, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    vid = np.frombuffer(raw, np.uint8).reshape(-1, h32, w)
    assert len(vid) == n, (len(vid), n)

    def uv(f):
        return f[h : h + h // 4].reshape(ch, cw).astype(np.float32), f[h + h // 4 :].reshape(ch, cw).astype(np.float32)

    def stat(f):
        u, v = (p[M:-M, M:-M] for p in uv(f))
        return float(u.mean()), float(v.mean()), float(np.hypot(u - 128, v - 128).mean())

    t0 = time.perf_counter()
    s = {k: stat(vid[k]) for k in (0, *WIN)}
    du, dv = (float(np.median([s[k][i] - s[0][i] for k in WIN])) for i in (0, 1))
    g = 1 / float(np.median([s[k][2] / s[0][2] for k in WIN]))
    t_stat = time.perf_counter() - t0
    dither = np.tile(bayer(4), (ch // 4 + 1, cw // 4 + 1))[:ch, :cw].astype(np.float32)
    forms = {"ps": lambda p, d: p - d, "pg": lambda p, d: 128 + g * (p - 128)}
    out = {"name": name, "frames": n, "d_u": du, "d_v": dv, "gain": g, "window": [WIN[0], WIN[-1]],
           "first": {str(k): [round(x, 4) for x in v] for k, v in s.items()}, "stat_s": round(t_stat, 3)}  # fmt: skip
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rec, dst / f"{name}.json")
    (dst / f"{name}.a0.yuv").write_bytes(raw)
    for tag, fn in forms.items():
        new, t0 = vid.copy(), time.perf_counter()
        for k in range(1, n):
            u, v = uv(vid[k])
            for p, d, a in ((u, du, h), (v, dv, h + h // 4)):
                new[k, a : a + h // 4] = (
                    np.clip(np.floor(fn(p, d) + dither), 0, 255).astype(np.uint8).reshape(h // 4, w)
                )
        out[tag] = {"apply_s": round(time.perf_counter() - t0, 3),
                    "chroma_f0": {str(k): round(stat(new[k])[2] / s[0][2], 4) for k in CF if k < n},
                    "u_v_minus_f0": {str(k): [round(stat(new[k])[i] - s[0][i], 3) for i in (0, 1)] for k in CF if k < n}}  # fmt: skip
        (dst / f"{name}.{tag}.yuv").write_bytes(new.tobytes())
    out["a0"] = {"chroma_f0": {str(k): round(stat(vid[k])[2] / s[0][2], 4) for k in CF if k < n},
                 "u_v_minus_f0": {str(k): [round(stat(vid[k])[i] - s[0][i], 3) for i in (0, 1)] for k in CF if k < n}}  # fmt: skip
    (dst / f"{name}.trim.json").write_text(json.dumps(out, indent=1))
    print(f"trim {name}: d_u {du:+.3f} d_v {dv:+.3f} gain {g:.4f} | chroma / frame 0 at {CF}: a0 "
          + " ".join(f"{v:.3f}" for v in out["a0"]["chroma_f0"].values()) + " | ps "
          + " ".join(f"{v:.3f}" for v in out["ps"]["chroma_f0"].values()) + " | pg "
          + " ".join(f"{v:.3f}" for v in out["pg"]["chroma_f0"].values())
          + f" | cpu s: stats {out['stat_s']}, apply ps {out['ps']['apply_s']}, pg {out['pg']['apply_s']}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
