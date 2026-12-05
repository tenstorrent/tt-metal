#!/usr/bin/env python3
"""wobble1320.py: task #1320. The numbers of RULE-WOBBLE.txt (/home/smarton/fasth3/private/erosmax-wobble-joins/).

  wobble1320.py export CLIP.yuv OUT.mp4 [sharp] [x264-params]   serving's x264 (veryfast crf 17, bframes=0, mbtree=0), CPU
  wobble1320.py read OUT.json NAME=CLIP ...         CLIP is a lossless .yuv (1344x768 yuv420p) or an .mp4
  wobble1320.py table OUT.json REF [NAME ...]       rows with the excess over clip REF and the join share
  wobble1320.py scale CLIP                          how ffmpeg's grey decode maps the stored Y plane (slope, offset)

Two scales, WOBBLE_SCALE in the environment:
  gray (default): frames turned to grey by ffmpeg exactly as /home/smarton/chat-run/first.py does (-pix_fmt gray), the
                  .yuv files too. That decode stretches Y 16-235 to 0-255, so its grey levels read 255/219 = 1.164 high.
  y             : the Y plane as stored (true units), no conversion.
Run through tt-project/harness/bin/fasth3-cpu with python -I -B.
"""
import json
import os
import subprocess
import sys

import numpy as np

W, H, T0 = 1344, 768, 24
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
STEP, FADE, LATENT = (0, 1), (3,), (5, 9, 13)
JOIN = STEP + FADE
# serving's main aca13af825f1, ltx_server/h3.py X264_ARGS and SHARPEN_VF
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"]
SHARPEN_VF = "unsharp=5:5:0.5:5:5:0"
RAW_IN = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24"]


def export(yuv, out, sharp, params=None):
    vf = ["-vf", SHARPEN_VF] if sharp else []
    x264 = X264 if params is None else X264[:-1] + [params]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", *RAW_IN, "-i", yuv, *vf, *x264,
                    "-threads", "4", "-movflags", "+faststart", out], check=True)


def gray(path, scale=None):
    scale = scale or os.environ.get("WOBBLE_SCALE", "gray")
    if scale == "y":        # the Y plane as stored
        if path.endswith(".yuv"):
            raw = np.fromfile(path, np.uint8)
        else:
            raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo",
                                                "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout, np.uint8)
        return np.ascontiguousarray(raw.reshape(-1, H * W * 3 // 2)[:, :H * W]).reshape(-1, H, W)
    src = RAW_IN if path.endswith(".yuv") else []
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", *src, "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def pool(win, k):
    t, h, w = win.shape
    return win.astype(np.float32).reshape(t, h // k, k, w // k, k).mean((2, 4))


def series(win):
    """s[t] = mean |d - mean d| of the change into frame t (s[0] is nan)."""
    win = win.astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return np.concatenate([[np.nan], np.abs(d).mean((1, 2))])


def level(s, phases, period=17, inside=True):
    t = np.arange(T0 + 1, len(s))
    hit = np.isin(t % period, phases)
    return float(s[t[hit if inside else ~hit]].mean())


def rows(win, pooled=True):
    s = series(win)
    n = len(s) - (T0 + 1)
    t = np.arange(T0 + 1, len(s))
    f = float(s[T0 + 1:].mean())
    if f == 0:      # a window with no change at all (a clip decoded for the other window only): no ratios to take
        return {"frames": int(len(s)), "F": 0.0, "empty": True}
    w32 = win[T0:].astype(np.float32)
    d = w32[1:] - w32[:-1]
    first = float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())     # first.py's own line
    assert abs(first - f) < 1e-4, (first, f)
    rest = level(s, JOIN, inside=False)
    plain = level(s, JOIN + LATENT, inside=False)
    part = lambda ph: float(np.isin(t % 17, ph).sum()) / n * (level(s, ph) - rest)
    d8 = w32[8:] - w32[:-8]
    drift8 = float(np.abs(d8 - d8.mean((1, 2), keepdims=True)).mean())
    out = {
        "frames": int(len(s)), "F": f, "rest": rest, "plain": plain,
        "L_step": level(s, STEP), "L_fade": level(s, FADE), "L_latent": level(s, LATENT), "L_join": level(s, JOIN),
        "R": level(s, JOIN) / rest, "R17": level(s, STEP) / level(s, STEP, inside=False), "R3": level(s, FADE) / plain,
        "A": f - rest, "A_step": part(STEP), "A_fade": part(FADE),
        "wide": f - level(s, tuple(range(6, 17))),
        "controls": {str(p): level(s, STEP, p) / level(s, STEP, p, inside=False) for p in (13, 15, 19)},
        "controls_join": {str(p): level(s, JOIN, p) / level(s, JOIN, p, inside=False) for p in (13, 15, 19)},
        "drift8": drift8 / f,
        "profile17": [level(s, (p,)) for p in range(17)],
        "s": [None] + [round(float(v), 4) for v in s[1:]],
    }
    if pooled:
        out["pool4"] = {k: v for k, v in rows(pool(win, 4), pooled=False).items() if k not in ("s", "controls", "controls_join")}
    return out


def read(out, pairs):
    try:
        store = json.load(open(out))
    except FileNotFoundError:
        store = {}
    for pair in pairs:
        name, path = pair.split("=", 1)
        y = gray(path)
        store[name] = {"path": path}
        for wname, (x0, y0, size) in WINDOWS.items():
            store[name][wname] = rows(y[:, y0:y0 + size, x0:x0 + size])
        r = store[name]
        print(f"{name:14s} {len(y)}f text F {r['text']['F']:.3f} leaves F {r['leaves']['F']:.3f}", flush=True)
        del y
        json.dump(store, open(out, "w"))


def table(out, ref, names):
    store = json.load(open(out))
    names = names or [n for n in store]
    for wname in WINDOWS:
        print(f"== {wname} window {WINDOWS[wname]}, excess over {ref}")
        print(f"{'clip':14s} {'F':>6s} {'rest':>6s} {'step':>6s} {'fade':>6s} {'latent':>6s} {'plain':>6s} {'R':>5s} {'R17':>5s} {'R3':>5s} "
              f"{'A':>6s} {'Astep':>6s} {'Afade':>6s} {'wide':>6s} {'A/F':>5s} {'E':>6s} {'A/E':>6s} {'c13':>5s} {'c15':>5s} {'c19':>5s} {'drift8':>6s}")
        for n in names:
            r = store[n][wname]
            base = n.split(".", 1)
            refname = ref if len(base) == 1 else f"{ref}.{base[1]}"
            e = r["F"] - store[refname][wname]["F"] if refname in store else float("nan")
            share = r["A"] / e if e == e and abs(e) >= 0.03 else float("nan")
            c = r["controls"]
            print(f"{n:14s} {r['F']:6.3f} {r['rest']:6.3f} {r['L_step']:6.3f} {r['L_fade']:6.3f} {r['L_latent']:6.3f} {r['plain']:6.3f} "
                  f"{r['R']:5.2f} {r['R17']:5.2f} {r['R3']:5.2f} {r['A']:6.3f} {r['A_step']:6.3f} {r['A_fade']:6.3f} {r['wide']:6.3f} "
                  f"{r['A'] / r['F']:5.2f} {e:6.3f} {share:6.2f} {c['13']:5.2f} {c['15']:5.2f} {c['19']:5.2f} {r['drift8']:6.2f}")
    print("== 17-phase profile of the sign-text window (mean change into frames 17k+p, grey levels)")
    for n in names:
        print(f"{n:14s} " + " ".join(f"{v:5.2f}" for v in store[n]["text"]["profile17"]))
    if not all("pool4" in store[n]["text"] for n in names):
        return
    for wname in WINDOWS:
        print(f"== {wname} window after a 4x4 mean (48x48 cells): the change that is wider than fine grain")
        print(f"{'clip':14s} {'F':>6s} {'plain':>6s} {'step':>6s} {'fade':>6s} {'latent':>6s} {'R17':>5s} {'R3':>5s} {'A':>6s} {'Afade':>6s} {'wide':>6s} {'E':>6s} {'A/E':>6s}")
        for n in names:
            r = store[n][wname]["pool4"]
            base = n.split(".", 1)
            refname = ref if len(base) == 1 else f"{ref}.{base[1]}"
            e = r["F"] - store[refname][wname]["pool4"]["F"] if refname in store else float("nan")
            share = r["A"] / e if e == e and abs(e) >= 0.01 else float("nan")
            print(f"{n:14s} {r['F']:6.3f} {r['plain']:6.3f} {r['L_step']:6.3f} {r['L_fade']:6.3f} {r['L_latent']:6.3f} {r['R17']:5.2f} {r['R3']:5.2f} "
                  f"{r['A']:6.3f} {r['A_fade']:6.3f} {r['wide']:6.3f} {e:6.3f} {share:6.2f}")
    print("== 17-phase profile of the sign-text window after the 4x4 mean")
    for n in names:
        print(f"{n:14s} " + " ".join(f"{v:5.2f}" for v in store[n]["text"]["pool4"]["profile17"]))


def scale(path):
    a = gray(path, "y")[[0, 60, 121, 242]].astype(np.float64).ravel()
    b = gray(path, "gray")[[0, 60, 121, 242]].astype(np.float64).ravel()
    keep = (b > 0) & (b < 255)
    k, c = np.polyfit(a[keep], b[keep], 1)
    print(f"{path}: grey = {k:.4f} x Y {c:+.2f} (255/219 = {255 / 219:.4f}); stored Y min {a.min():.0f} max {a.max():.0f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        rest = sys.argv[4:]
        export(sys.argv[2], sys.argv[3], "sharp" in rest, next((a for a in rest if a != "sharp"), None))
    elif cmd == "read":
        read(sys.argv[2], sys.argv[3:])
    elif cmd == "table":
        table(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "scale":
        scale(sys.argv[2])
    else:
        sys.exit(__doc__)
