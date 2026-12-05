#!/usr/bin/env python3
"""Task #1369: the head rows (RULE-HOLD.txt R1) of the job's clips, read with task 1324's own functions.

  measure1369.py post <out dir> [<arm>,<arm>]   exports, frames 0-16 kept, one rows file a clip

Run with python -I. Everything is written under /home/smarton/fasth3/private/head-dip-rate/hold-A (new files
only): task 1324's and task 1356's rows, clips and tables are neither read nor written. rows1369.py reads the
rows files this writes.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

X = Path(os.environ.get("T1369_X") or "/home/smarton/fasth3/private/head-dip-rate/hold-A")  # T1369_X: a test folder
os.environ["T1324_X"] = str(X)  # measure1324 writes its exports under X
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1324")
import measure1324 as m  # noqa: E402
import pose1324 as pz  # noqa: E402

DATA = "/home/smarton/fasth3/data/t1369/"
NAME = re.compile(r"^v1t-ex4s-10-f8-(2e|2a|2p|2l)-s(\d+)$")
ARMS = {"2e": "off: two-pass 8+3 as served, Euler", "2a": "A: the same, hold in the full-size forwards only, Euler",
        "2p": "off: two-pass 8+3 as served, LCM", "2l": "A: the same, hold in the full-size forwards only, LCM"}  # fmt: skip
SEEDS = list(range(42, 52))
KEEP = 17  # frames 0..16: part 3 reads D16 and the pose jump over frames 8..16


def planes(raw, w, h):
    a = np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:KEEP, :h].astype(np.float32)
    assert len(a) == KEEP, len(a)
    if (w, h) == (m.W, m.H):
        return list(a)
    return [np.asarray(Image.fromarray(f, "F").resize((m.W, m.H), Image.BICUBIC), np.float32) for f in a]


def d16(frames):
    """largest dy (down) of the head window over frames 1..16, 24 px search: RULE-RATE's D on a longer span."""
    x0, y0, w, h = m.HEAD
    a0 = frames[0][y0 : y0 + h, x0 : x0 + w]
    dy = {t: m.search(a0, frames[t])[24][1] for t in range(9, KEEP)}
    return dy


def pose(frames, base):
    """pose1324's X and Q over frames base..base+8 (lossless frames at 1344x768)."""
    fr = [pz.blocks(f) for f in frames]
    far = [pz.dist(fr[base], fr[base + k]) for k in range(9)]
    det = [(far[k] + pz.dist(fr[base + k], fr[base + 8]) - far[8]) / 2 for k in range(1, 6)]
    x = max(det)
    q = x / far[8] if far[8] > 0 else float("inf")
    return {"X": round(x, 2), "Q": round(q, 3), "at": base + 1 + det.index(x), "d": round(far[8], 2),
            "jump": bool(q >= pz.LINE_Q and x >= pz.LINE_X)}  # fmt: skip


def do_post(src, arms=None):
    src = Path(src)
    (X / "rows").mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("v1t-*.json")):
        if arms and not any(f"-f8-{a}-" in p.name for a in arms):
            continue
        name = p.stem
        rec = json.loads(p.read_text())
        dump = src / f"{name}.yuv"
        if not rec.get("timed", True) or rec.get("warmup"):
            if dump.exists() and str(dump.resolve()).startswith(DATA):
                dump.unlink()
                print("trim warm-up", dump.name, flush=True)
            continue
        got = NAME.match(name)
        if not got:
            continue
        arm, seed = got.group(1), int(got.group(2))
        t0 = time.time()
        w, h = rec["size"]
        cut, rows, mp4 = src / f"{name}.f0-16.yuv", X / "rows" / f"{name}.json", X / "clips" / f"{name}.mp4"
        if dump.exists():
            m.export(src, name, rec, dump)  # the raw export (x264 veryfast crf 17 mbtree=0), with the clip's sound
            if not cut.exists():
                with open(dump, "rb") as f:
                    head = f.read(KEEP * w * h * 3 // 2)
                tmp = cut.with_suffix(".tmp")
                tmp.write_bytes(head)
                tmp.replace(cut)
        if not (mp4.exists() and cut.exists()):
            print(f"post: {name} has no lossless frames and no export, left out", flush=True)
            continue
        if not rows.exists():
            raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(KEEP),
                                  "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                 capture_output=True, check=True).stdout  # fmt: skip
            ex, lo = planes(raw, w, h), planes(cut.read_bytes(), w, h)
            d = {"name": name, "arm": arm, "seed": seed, "size": [w, h], "frames": rec["frames"],
                 "export": m.reading(ex[: m.KEEP]), "lossless": m.reading(lo[: m.KEEP]),
                 "dy9_16": {"export": d16(ex), "lossless": d16(lo)},
                 "pose": {"0-8": pose(lo, 0), "8-16": pose(lo, 8)},
                 "seconds": m.seconds(rec), "box": "blx04", "tree": "9c0abb1b68b5 (ltx-rt 5a0f0eada81f + the hold's full value)",
                 "rendered": time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(p.stat().st_mtime - 8 * 3600)),
                 "export_sha256": hashlib.sha256(mp4.read_bytes()).hexdigest(), "crc32": rec.get("crc32"),
                 "record": {k: rec.get(k) for k in ("sampler", "request_env", "noise_sha256", "small_latent", "keyframe_noise",
                                                    "handoff_latent", "arm_renders_before_in_process", "to_denoise_s",
                                                    "latent_shape", "video_sigmas", "refine_video_sigmas", "upscale_log",
                                                    "sampler_log", "weights", "program_cache_misses", "warnings") if k in rec}}  # fmt: skip
            for srcname in ("export", "lossless"):
                d[srcname]["D16"] = max(0, d[srcname]["r24"]["D"], max(d["dy9_16"][srcname].values()))
            tmp = rows.with_suffix(".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            tmp.replace(rows)
            print(f"rows {name}: D {d['export']['r24']['D']}|{d['lossless']['r24']['D']} D16 {d['export']['D16']} "
                  f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1:2] == ["post"]:
        do_post(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    else:
        raise SystemExit(__doc__)
