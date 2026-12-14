"""fine1781a.py OUT.json LABEL=CLIP...   (task 1781; task 1762's fine1762g.py, resumable)
first.py's two fixed windows (sign text right-middle 1150,300,192 and leaves left-middle 0,270,192; mean |f[t+1]-f[t]|
over frames 24..last with each frame's mean brightness step removed), with four decimals in place of first.py's two:
Console's figures of the rule (0.1459 / 0.1386) are this tool's. A label already in OUT.json is skipped.
OUT.json: {label: [sign text, leaves, frames, width, height]}. Run with python -I under fasth3-cpu."""
import json
import os
import subprocess
import sys

import numpy as np

out_path = sys.argv[1]
out = {}
if os.path.exists(out_path):
    try:
        out = json.load(open(out_path))
    except Exception:
        out = {}
bad = 0
for a in sys.argv[2:]:
    lab, c = a.split("=", 1)
    if lab in out:
        print(lab, out[lab][:2], "there before", flush=True)
        continue
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                c,
            ],
            capture_output=True,
            text=True,
        )
        s = json.loads(r.stdout)["streams"][0]
        w, h = int(s["width"]), int(s["height"])
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "4",
                "-i",
                c,
                "-vsync",
                "0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ],
            capture_output=True,
        ).stdout
        y = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
        if len(y) < 26:
            raise RuntimeError("%d frames" % len(y))
        v = []
        sx, sy = w / 1344.0, h / 768.0
        for x0, y0, S in ((1150, 300, 192), (0, 270, 192)):
            p, q, n = int(x0 * sx), int(y0 * sy), int(S * sx)
            win = y[24:, q : q + n, p : p + n]
            d = win[1:] - win[:-1]
            d = d - d.mean((1, 2), keepdims=True)
            v.append(round(float(np.abs(d).mean()), 4))
    except Exception as e:
        print("FAILED", lab, type(e).__name__, e, flush=True)
        bad += 1
        continue
    out[lab] = v + [len(y), w, h]
    print(lab, v, len(y), w, h, flush=True)
    del y, raw
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=0)
    os.replace(out_path + ".tmp", out_path)
sys.exit(1 if bad else 0)
