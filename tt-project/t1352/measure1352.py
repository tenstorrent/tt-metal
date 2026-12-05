#!/usr/bin/env python3
"""measure1352.py: the flicker-source clips and views of task 1352 (RULE-MYSTIC-ADD-3.txt). Run with python -I through fasth3-cpu.

  src <outdir> <label> <WxH> <yuv> [--through]
        a raw yuv420p file to <outdir>/<label>.mp4 with the rule's export (x264 veryfast crf 17 mbtree=0, no sharpen), resized
        to 1344x768 with ffmpeg's bicubic when it is smaller (the small pass's 896x512 decode). --through also writes
        <outdir>/<label>-t512.mp4: the same frames scaled to 896x512 and back to 1344x768, bicubic both ways.
  common <out.jsonl> <key> label=clip ...
        perframe.py's still-pixel flicker (mean |frame n+1 - frame n| over frames 24..end, every 4th pair, MARGIN 16) of each
        clip on ONE still set: the pixels that are still (5x5 means of frames 24 and 8 differ by less than 3) in every clip named.
        Appends one row to <out.jsonl>.
  seconds <record.json> ...
        one line per record: render_s and the reconcile parts (small and full forwards steady and set-up, sections, residue).
"""
import json
import os
import statistics
import subprocess
import sys

import numpy as np

W, H, FPS = 1344, 768, 24
SW, SH = 896, 512
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
       "-x264-params mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
M = 16


def ff(*args, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], capture_output=capture, check=True)


def cmd_src(a):
    outdir, label, size, yuv = a[:4]
    w, h = [int(v) for v in size.split("x")]
    n, rest = divmod(os.path.getsize(yuv), w * h * 3 // 2)
    if rest or n < 26:
        raise SystemExit(f"{yuv}: {os.path.getsize(yuv)} bytes is not whole {w}x{h} frames ({n})")
    os.makedirs(outdir, exist_ok=True)
    jobs = [(label, [f"scale={W}:{H}:flags=bicubic"] if (w, h) != (W, H) else [])]
    if "--through" in a:
        jobs.append((label + "-t512", [f"scale={SW}:{SH}:flags=bicubic", f"scale={W}:{H}:flags=bicubic"]))
    for name, vf in jobs:
        out, tmp = os.path.join(outdir, name + ".mp4"), os.path.join(outdir, name + ".tmp.mp4")
        ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", FPS, "-i", yuv, *(["-vf", ",".join(vf)] if vf else []), "-an", *ENC, tmp)
        os.replace(tmp, out)
        print(json.dumps({"out": out, "frames": n, "from": f"{w}x{h}", "vf": ",".join(vf) or None}), flush=True)


def blur(a, k=5):  # perframe.py's 5x5 mean
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def read_y(clip):  # perframe.py's read: the Y plane as stored, the 16-pixel border out
    raw = ff("-i", clip, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-", capture=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    return y[:, M:-M, M:-M]


def still_of(y):
    return np.abs(blur(y[24].astype(np.float32)) - blur(y[8].astype(np.float32))) < 3


def flicker(y, still):
    return float(np.mean([np.abs(y[i + 1].astype(np.int16) - y[i].astype(np.int16))[still].mean() for i in range(24, len(y) - 1, 4)]))


def cmd_common(a):
    out, key, pairs = a[0], a[1], [x.split("=", 1) for x in a[2:]]
    ys = {k: read_y(c) for k, c in pairs}
    own = {k: still_of(y) for k, y in ys.items()}
    common = np.logical_and.reduce(list(own.values()))
    row = {"key": key, "clips": dict(pairs), "common_share": round(float(common.mean()), 4),
           "own_share": {k: round(float(s.mean()), 4) for k, s in own.items()},
           "own": {k: round(flicker(ys[k], own[k]), 4) for k in ys},
           "common": {k: round(flicker(ys[k], common), 4) for k in ys} if common.mean() >= 0.01 else None,
           "all_pixels": {k: round(flicker(ys[k], np.ones_like(common)), 4) for k in ys}}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def cmd_seconds(a):
    for p in a:
        r = json.load(open(p))
        st, n1 = r.get("step_s") or [], r.get("lowres_forwards") or 0
        sec = r.get("sections_s") or {}
        if isinstance(sec, str):
            sec = eval(sec, {"__builtins__": {}})  # the record's own dict, written by the driver
        parts = []
        for tag, part in (("small", st[:n1]), ("full", st[n1:])):
            if len(part) >= 2:
                steady = statistics.median(part[1:])
                parts.append(f"{tag} {len(part)} x {steady:.3f} + set-up {part[0] - steady:.3f}")
        known = sum(v for v in sec.values() if isinstance(v, (int, float)))
        print(f"{r['name']}: render_s {r['render_s']:.3f} | " + "; ".join(parts) + f" | steps sum {sum(st):.2f} | sections "
              + ", ".join(f"{k} {v:.2f}" for k, v in sec.items() if isinstance(v, (int, float)))
              + f" | sections sum {known:.2f}, residue {r['render_s'] - known:.2f}")


if __name__ == "__main__":
    {"src": cmd_src, "common": cmd_common, "seconds": cmd_seconds}[sys.argv[1]](sys.argv[2:])
