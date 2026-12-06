#!/usr/bin/env python
"""t1399: serving's export steps for a Mystic start-picture job, applied on CPU to lossless frames on disk.

Serving's code is not copied here. It is read at run time, read only (`git show`, no fetch), from the pinned commit
COMMIT of the ltx-server checkout REPO, and only the top-level definitions the export needs are run (found by name,
with everything they refer to). What this file adds of its own: reading the frames, `-threads 4` on ffmpeg (the CPU
cap of harness/bin/fasth3-cpu), and the record line.

The steps, as serving's H3._stream builds them for a mode (ltx_server/h3.py:2059-2087 at COMMIT):
  vf   = video_filter(mode)
  luma = luma_wanted(mode, False)
  tone = ToneHold(picture) if not luma and mode in TONE_HOLD_MODES
  fix  = StartFix(picture, luma=luma, tone=tone, pin=True, undo_sharpen=sharpen_amount(vf))
  frames = fix(frames); ffmpeg -f rawvideo -pix_fmt yuv420p -s WxH -r FPS -i - *x264_args(vf) -an out.mp4
      (ltx_server/h3_stream.py:147-148)

usage: asserved.py show                      the steps for MODE as serving's code gives them (one JSON line)
       asserved.py export PIC OUT.jsonl YUV=OUT.mp4 ...
       asserved.py runs PIC YUV              feeds the clip whole and as runs of 9 frames: the frames must be equal
"""
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import types

import numpy as np
from PIL import Image

REPO = "/home/smarton/sulphur/ltx-server"
COMMIT = "66e8fd30cbd0fce883762c743ebe63f7d36e3e73"
MODE = "h3-10eros-max-mystic"
W, H = 1344, 768
PKG = "t1399_pinned"
WANT = ("FPS", "video_filter", "sharpen_amount", "luma_wanted", "TONE_HOLD_MODES", "ToneHold", "StartFix", "cover_crop",
        "x264_args")


def show(path):
    return subprocess.run(["git", "-C", REPO, "show", f"{COMMIT}:{path}"], check=True, capture_output=True,
                          text=True).stdout


def top_level(src):
    """name -> its top-level statement, for defs, classes and assignments."""
    top = {}
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names = [n.name]
        elif isinstance(n, ast.Assign):
            names = [x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)]
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names = [n.target.id]
        else:
            names = []
        for k in names:
            top[k] = n
    return top


def closure(top, want):
    seen, nodes = set(), {}
    stack = list(want)
    while stack:
        name = stack.pop()
        if name in seen or name not in top:
            continue
        seen.add(name)
        nodes[id(top[name])] = top[name]
        stack.extend(x.id for x in ast.walk(top[name]) if isinstance(x, ast.Name))
    return sorted(nodes.values(), key=lambda n: n.lineno)


def run_nodes(nodes, ns, label):
    for n in nodes:
        exec(compile(ast.Module([n], []), label, "exec"), ns)


def serving():
    """Serving's export definitions at COMMIT, as a namespace."""
    col = types.ModuleType(f"{PKG}.ref_fl_colour")
    col.__dict__["np"] = np
    run_nodes(closure(top_level(show("ltx_server/ref_fl_colour.py")), ("rgb_to_yuv601",)), col.__dict__,
              f"ref_fl_colour.py@{COMMIT[:9]}")
    pkg = types.ModuleType(PKG)
    pkg.__path__ = []
    sys.modules[PKG], sys.modules[col.__name__] = pkg, col
    ns = {"__name__": f"{PKG}.h3", "__package__": PKG, "math": math, "os": os}
    run_nodes(closure(top_level(show("ltx_server/h3.py")), WANT), ns, f"h3.py@{COMMIT[:9]}")
    return ns


def steps(ns):
    vf = ns["video_filter"](MODE)
    luma = ns["luma_wanted"](MODE, False)
    return {"commit": COMMIT, "mode": MODE, "vf": vf, "luma_fit": luma,
            "tone_hold": not luma and MODE in ns["TONE_HOLD_MODES"], "undo_sharpen": ns["sharpen_amount"](vf),
            "pin_handoff_frames": ns["PIN_HANDOFF_FRAMES"], "tone_hold_frames": ns["TONE_HOLD_FRAMES"],
            "tone_hold_cap": ns["TONE_HOLD_CAP"], "fps": ns["FPS"], "x264": list(ns["x264_args"](vf))}


def start_fix(ns, img):
    s = steps(ns)
    tone = ns["ToneHold"](img) if s["tone_hold"] else None
    return ns["StartFix"](img, luma=s["luma_fit"], tone=tone, pin=True, undo_sharpen=s["undo_sharpen"]), tone


def frames_of(yuv):
    return np.fromfile(yuv, np.uint8).reshape(-1, H * 3 // 2, W)


def picture(ns, pic):
    return ns["cover_crop"](Image.open(pic).convert("RGB"), W, H)


def cmd_export(a):
    ns = serving()
    s = steps(ns)
    pic, record = a[0], a[1]
    img = picture(ns, pic)
    for pair in a[2:]:
        yuv, out = pair.split("=", 1)
        if os.path.exists(out):
            continue
        v = frames_of(yuv)
        y0 = float(v[0, :H].mean())
        fix, tone = start_fix(ns, img)
        v = fix(v)
        tmp = out + ".tmp.mp4"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
               "-s", f"{W}x{H}", "-r", str(s["fps"]), "-i", "-", *s["x264"], "-an", tmp]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        p.stdin.write(v.tobytes())
        p.stdin.close()
        if p.wait():
            raise SystemExit(f"ffmpeg failed on {out}")
        os.replace(tmp, out)
        row = {"yuv": yuv, "out": out, "frames": int(v.shape[0]), "picture": pic,
               "frame0_luma_before": round(y0, 3),
               "tone_off": None if tone is None else round(tone._off, 3),
               "tone_drift": None if tone is None else round(tone._drift, 3),
               "tone_lift_held": None if tone is None else int(round(max(-s["tone_hold_cap"], min(
                   s["tone_hold_cap"], tone._off - tone._drift)))),
               "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(), **s}
        with open(record, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("out", "frames", "tone_off", "tone_drift", "tone_lift_held")}),
              flush=True)


def cmd_runs(a):
    ns = serving()
    img = picture(ns, a[0])
    whole, _ = start_fix(ns, img)
    one = whole(frames_of(a[1]))
    fix, _ = start_fix(ns, img)
    src = frames_of(a[1])
    parts = [fix(src[i:i + 9].copy()) for i in range(0, src.shape[0], 9)]
    print(json.dumps({"frames": int(one.shape[0]), "runs_of_9_equal_whole": bool(np.array_equal(one, np.concatenate(parts)))}))


if __name__ == "__main__":
    if sys.argv[1] == "show":
        print(json.dumps(steps(serving())))
    else:
        {"export": cmd_export, "runs": cmd_runs}[sys.argv[1]](sys.argv[2:])
