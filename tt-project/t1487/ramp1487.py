#!/usr/bin/env python3
"""ramp1487.py: form prb of RULE.txt (form pr with the bound on the frame-8 gain) on one clip. CPU only.

  guard NAME MP4 REC DST OUT.json   DST/NAME.a0.yuv (the decoded frames untouched), DST/NAME.prb.yuv (form pr, table
                                    form, when the bound allows it) and DST/NAME.json (the record), for rule1449 post
  info NAME MP4 OUT.json            the curve, the bound and chroma / own frame 0 on the decoded frames only
Form pr is task 1482's (ramp1482.py, ramplut1482.py): r_k = chroma magnitude(k) / (0) for k = 1..8 on the chroma
plane minus an 8 px border, smoothed 1-2-1, running maximum m_k; frames 1..8 get 128 + (P - 128) / m_k on U and V,
later frames 1 / m_8; frame 0 and luma stay. The bound (form prc, addendum of 00:2x PST 12-08): trim only for
0.93 <= 1 / m_8 < 0.990; the read of 23:45 PST 12-07 ran with 0.93-1.00 (form prb). File tags stay "prb"."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

M, K, CF, LO, HI = 8, range(1, 9), (1, 2, 4, 8, 24, 48, 120), 0.93, 0.990


def bayer(n):
    b = np.zeros((1, 1))
    while b.shape[0] < n:
        b = np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])
    return (b + 0.5) / b.size


def decode_frames(mp4):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", mp4], capture_output=True, text=True, check=True)  # fmt: skip
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                          "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w), raw, h, w


def mag(f, h, w):
    q = h // 4
    u, v = (f[a : a + q].reshape(h // 2, w // 2).astype(np.float32)[M:-M, M:-M] for a in (h, h + q))
    return float(np.hypot(u - 128, v - 128).mean())


def curve(vid, h, w):
    m0 = mag(vid[0], h, w)
    r = [mag(vid[k], h, w) / m0 for k in K]
    e = [r[0], *r, r[-1]]
    s = [(e[i - 1] + 2 * e[i] + e[i + 1]) / 4 for i in range(1, 9)]
    return r, s, np.maximum.accumulate(s)


def ramp_trim(vid, h, w, m):
    """the table form of ramplut1482.py: one table per gain, indexed by (dither level << 8) + pixel value."""
    q = h // 4
    dither = np.tile(bayer(4), (h // 8 + 1, w // 8 + 1))[: h // 2, : w // 2].astype(np.float32)
    lev = np.unique(dither)
    base = (np.searchsorted(lev, dither).astype(np.intp) << 8).reshape(-1)
    p = np.arange(256, dtype=np.float32)
    tabs = [np.clip(np.floor((128 + (1 / m[i]) * (p - 128))[None, :] + lev[:, None]), 0, 255).astype(np.uint8).reshape(-1)
            for i in range(8)]  # fmt: skip
    new, idx = vid.copy(), np.empty(base.size, np.intp)
    for k in range(1, len(vid)):
        tab = tabs[min(k, 8) - 1]
        for a in (h, h + q):
            pl = new[k, a : a + q].reshape(-1)
            np.add(base, pl, out=idx)
            np.take(tab, idx, out=pl, mode="clip")
    return new


def main(mode, name, mp4, *rest):
    rec, dst, out = (rest[0], Path(rest[1]), rest[2]) if mode == "guard" else (None, None, rest[0])
    vid, raw, h, w = decode_frames(mp4)
    n = len(vid)
    t0 = time.perf_counter()
    r, s, m = curve(vid, h, w)
    t_stat = time.perf_counter() - t0
    g8 = float(1 / m[-1])
    ok = LO <= g8 < HI
    t0 = time.perf_counter()
    new = ramp_trim(vid, h, w, m) if ok else vid
    t_apply = time.perf_counter() - t0
    assert (new[:, :h] == vid[:, :h]).all() and (new[0] == vid[0]).all()
    m0 = mag(vid[0], h, w)
    d = {"name": name, "mp4": str(mp4), "frames": n, "size": [w, h], "r": r, "s": s, "m": [float(x) for x in m],
         "g8": round(g8, 4), "bound": [LO, HI], "trimmed": ok, "stat_s": round(t_stat, 3), "apply_s": round(t_apply, 3),
         "a0_chroma_f0": {str(k): round(mag(vid[k], h, w) / m0, 4) for k in CF if k < n},
         "prb_chroma_f0": {str(k): round(mag(new[k], h, w) / m0, 4) for k in CF if k < n}}  # fmt: skip
    if mode == "guard":
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rec, dst / f"{name}.json")
        (dst / f"{name}.a0.yuv").write_bytes(raw)
        if ok:
            (dst / f"{name}.prb.yuv").write_bytes(new.tobytes())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(d, indent=1))
    print(f"ramp {name} {w}x{h} {n} frames: g_8 {g8:.4f} ({'trim' if ok else 'NO TRIM, outside the bound'}) | r "
          + " ".join(f"{x:.4f}" for x in r) + f" | chroma / frame 0 at {CF}: a0 "
          + " ".join(f"{v:.3f}" for v in d["a0_chroma_f0"].values()) + " | prb "
          + " ".join(f"{v:.3f}" for v in d["prb_chroma_f0"].values()) + f" | cpu s {t_stat:.3f} + {t_apply:.3f}",
          flush=True)  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
