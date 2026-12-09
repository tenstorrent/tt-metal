#!/usr/bin/env python3
"""mktest1667.py OUT_ROOT [--frames 48] [--size 320x192] [--mode noise|identical|bad] [--pix-fmt yuv420p|rgb24]
   mktest1667.py --check OUT_DIR [--expect pass|open|miss] [--identical]

FastH3 task 1667: test data for measure1667.py, and a check of what it wrote.

Without --check it writes OUT_ROOT/old and OUT_ROOT/new in measure1667.py's input format (arm.json, frames.raw,
audio.f32): a static textured background with per-frame grain, a gradient square that moves across it, and a
stereo sound of three tones over noise. arm.json carries 8 step times (OLD about 1.75 s a step slower), stages,
host loads, the rungs 240640 / 212992 and one packed N.
  --mode identical  NEW's frames and sound are OLD's, byte for byte
  --mode noise      NEW = OLD plus a fixed noise pattern of 3 grey levels (about 38 dB) and a little sound noise
  --mode bad        NEW = OLD plus new noise every frame, 3 levels brighter, one black frame, sound at half level,
                    0.5 s a step faster only: lines gain, 1, 2, 3 and 5 must read miss
With --check it reads OUT_DIR/measure.json, checks its keys and the files beside it, and prints them.
"""
import argparse
import json
import os
import sys

import numpy as np

FPS, SR, CH = 24, 32000, 2
KEYS = ("arms", "gain", "line1_psnr", "line2_flicker", "line3_first_frames", "line4_background", "line5_sound",
        "line6_by_eye", "vbench", "videos", "status", "miss_lines", "open_lines", "verdict", "seconds")  # fmt: skip
LINES = KEYS[:8]


def to_rgb(y, u, v):  # BT.601 TV range, chroma repeated 2x2 (measure1667.py i420_to_rgb)
    c = (y.astype(np.float32) - 16) * (255 / 219)
    u = (u.astype(np.float32) - 128).repeat(2, 0).repeat(2, 1)
    v = (v.astype(np.float32) - 128).repeat(2, 0).repeat(2, 1)
    rgb = np.stack([c + 1.596027 * v, c - 0.391762 * u - 0.812968 * v, c + 2.017232 * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def u8(a):
    return np.clip(a + 0.5, 16, 235).astype(np.uint8)


def make(a):
    w, h = map(int, a.size.lower().split("x"))
    if w % 4 or h % 4:
        raise SystemExit("--size: width and height must be multiples of 4")
    n, mode, rng = a.frames, a.mode, np.random.default_rng(a.seed)
    b = max(4, w // 80)  # texture block, px
    blocks = rng.integers(-40, 41, (h // b + 1, w // b + 1)).astype(np.float32)
    back = 110 + blocks.repeat(b, 0).repeat(b, 1)[:h, :w] + 20 * np.arange(w, dtype=np.float32)[None, :] / w
    s = h // 3 // 4 * 4  # the square
    gy, gx = np.mgrid[0:s, 0:s].astype(np.float32)
    square = 60 + 170 * (gx + gy) / (2 * s) + 12 * (((gx // 8) + (gy // 8)) % 2)
    speed, y0 = max(2, 2 * w // 320 // 2 * 2), (h // 3) // 2 * 2
    u0 = np.broadcast_to(118 + 20 * np.arange(w // 2, dtype=np.float32)[None, :] / (w // 2), (h // 2, w // 2))
    v0 = np.full((h // 2, w // 2), 128, np.float32)
    fixed = rng.normal(0, 3, (h, w)).astype(np.float32)  # noise mode: the same pattern on every frame
    fixed_c = (rng.random((h // 2, w // 2)) < 0.05).astype(np.float32)
    dirs = {k: os.path.join(a.out_root, k) for k in ("old", "new")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    out = {k: open(os.path.join(d, "frames.raw"), "wb") for k, d in dirs.items()}
    for t in range(n):
        span = w - s
        x = (t * speed) % (2 * span) if span else 0
        x = (x if x <= span else 2 * span - x) // 2 * 2
        yf = back + rng.normal(0, 2, (h, w)).astype(np.float32)  # grain: the still pixels flicker a little
        yf[y0 : y0 + s, x : x + s] = square
        uf, vf = u0.copy(), v0.copy()
        vf[y0 // 2 : (y0 + s) // 2, x // 2 : (x + s) // 2] = 160
        planes = {"old": (u8(yf), u8(uf), u8(vf))}
        if mode == "identical":
            planes["new"] = planes["old"]
        elif mode == "noise":
            planes["new"] = (u8(yf + fixed), u8(uf + fixed_c), u8(vf))
        else:
            yb = yf + 3 + rng.normal(0, 3, (h, w)).astype(np.float32)
            if t == min(30, n - 1):
                yb = np.full((h, w), 16, np.float32)
            planes["new"] = (u8(yb), u8(uf), u8(vf))
        for k, (py, pu, pv) in planes.items():
            if a.pix_fmt == "rgb24":
                out[k].write(to_rgb(py, pu, pv).tobytes())
            else:
                out[k].write(py.tobytes() + pu.tobytes() + pv.tobytes())
    for f in out.values():
        f.close()

    ns = int(round(n / FPS * SR))
    tt = np.arange(ns) / SR
    tone = 0.12 * np.sin(2 * np.pi * 220 * tt) + 0.08 * np.sin(2 * np.pi * 880 * tt) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * tt))
    left = tone + 0.05 * np.sin(2 * np.pi * 3000 * tt) + 0.01 * rng.standard_normal(ns)
    right = tone + 0.01 * rng.standard_normal(ns)
    old_a = np.stack([left, right], 1).astype("<f4")
    new_a = {"identical": old_a, "noise": old_a + (0.002 * rng.standard_normal((ns, CH))).astype("<f4"),
             "bad": (0.5 * old_a + 0.01 * rng.standard_normal((ns, CH))).astype("<f4")}[mode]  # fmt: skip
    steps = {"old": [19.31, 16.82, 16.79, 16.85, 16.8, 16.77, 16.84, 16.81],
             "new": [21.4, 15.05, 15.08, 15.02, 15.1, 15.04, 15.07, 15.06]}  # fmt: skip
    if mode == "bad":
        steps["new"] = [x + 1.25 for x in steps["new"]]
    stages = {"old": {"reference_prepare": 6.1, "reference_encode": 9.8, "text_encode": 1.2, "denoise": sum(steps["old"]), "decode": 14.6},
              "new": {"reference_prepare": 6.0, "reference_encode": 9.9, "text_encode": 1.2, "denoise": sum(steps["new"]), "decode": 14.5}}  # fmt: skip
    for k, d in dirs.items():
        (old_a if k == "old" else new_a).astype("<f4").tofile(os.path.join(d, "audio.f32"))
        meta = {"width": w, "height": h, "frames": n, "fps": FPS, "pix_fmt": a.pix_fmt, "audio_sr": SR, "audio_channels": CH,
                "steps": steps[k], "step_mean_2_8": round(sum(steps[k][1:8]) / 7, 4), "stages": {x: round(v, 2) for x, v in stages[k].items()},
                "load1_start": 3.2 if k == "old" else 3.6, "load1_end": 4.1 if k == "old" else 3.9,
                "rung": 240640 if k == "old" else 212992, "packed": 211584}  # fmt: skip
        with open(os.path.join(d, "arm.json"), "w") as f:
            json.dump(meta, f, indent=1)
    print(f"wrote {dirs['old']} and {dirs['new']}: {n} frames {w}x{h} {a.pix_fmt}, mode {mode}, {ns} sound samples x {CH}")


def check(a):
    d, bad = a.check, []
    with open(os.path.join(d, "measure.json")) as f:
        m = json.load(f)
    for k in KEYS:
        if k not in m:
            bad.append(f"measure.json has no key {k}")
    for k in LINES:
        if m.get(k, {}).get("status") not in ("pass", "miss", "not run"):
            bad.append(f"{k}: status {m.get(k, {}).get('status')!r}")
    vid = m.get("videos")
    if isinstance(vid, dict):
        bad += vid.get("notes", [])
        print("  probe:", json.dumps(vid.get("probe")))
        try:
            import cv2
        except ImportError:
            cv2 = None
        for k in ("old", "new", "pair"):
            p = os.path.join(d, k + ".mp4")
            if vid.get(k) != k + ".mp4" or not os.path.isfile(p) or os.path.getsize(p) < 1000:
                bad.append(f"{k}.mp4: {vid.get(k)}")
            elif cv2 is not None:
                cap = cv2.VideoCapture(p)
                got = [int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
                cap.release()
                print(f"  {k}.mp4: {os.path.getsize(p)} bytes, {got[0]} frames {got[1]}x{got[2]}")
                if got[0] != m["frames_compared"]:
                    bad.append(f"{k}.mp4 holds {got[0]} frames, {m['frames_compared']} were compared")
    else:
        print(f"  videos: {vid}")
    crops = m.get("line6_by_eye", {}).get("crops", [])
    for c in crops:
        if not os.path.isfile(os.path.join(d, c)):
            bad.append(f"missing {c}")
    if len(crops) < 6:
        bad.append(f"only {len(crops)} crops")
    if a.identical:
        l1 = m["line1_psnr"]
        if not (l1["identical"] and l1["luma"]["mean"] == l1["cap_db"] and l1["luma"]["min"] == l1["cap_db"]):
            bad.append(f"identical arms: PSNR {l1['luma']} is not at the cap {l1['cap_db']}")
        for k in LINES:
            if m[k]["status"] != "pass":
                bad.append(f"identical arms: {k} reads {m[k]['status']} ({m[k].get('why', '')})")
    if a.expect and m.get("verdict") != a.expect:
        bad.append(f"verdict {m.get('verdict')}, expected {a.expect}")
    print("  keys:", " ".join(m))
    print("  status:", json.dumps(m.get("status")), "verdict", m.get("verdict"))
    print("  seconds:", json.dumps(m.get("seconds")), f"crops {len(crops)}")
    print("CHECK", "FAILED: " + "; ".join(bad) if bad else "OK")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_root", nargs="?")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--size", default="320x192")
    ap.add_argument("--mode", choices=("noise", "identical", "bad"), default="noise")
    ap.add_argument("--pix-fmt", choices=("yuv420p", "rgb24"), default="yuv420p")
    ap.add_argument("--seed", type=int, default=1667)
    ap.add_argument("--check", metavar="OUT_DIR")
    ap.add_argument("--expect", choices=("pass", "open", "miss"))
    ap.add_argument("--identical", action="store_true", help="with --check: PSNR at the cap and every line pass")
    a = ap.parse_args()
    if a.check:
        return check(a)
    if not a.out_root:
        ap.error("give OUT_ROOT or --check OUT_DIR")
    make(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
