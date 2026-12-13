"""fine1762g.py OUT.json LABEL=CLIP...: first.py's two fixed windows (sign text right-middle 1150,300,192 and leaves
left-middle 0,270,192; mean |f[t+1]-f[t]| over frames 24..last with each frame's mean brightness step removed), with
four decimals in place of first.py's two, so a ratio near its bar is decided on the figure and not on its rounding."""
import json, subprocess, sys
import numpy as np
out = {}
for a in sys.argv[2:]:
    lab, c = a.split("=", 1)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", c, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    v = []; sx, sy = w / 1344.0, h / 768.0
    for (x0, y0, S) in ((1150, 300, 192), (0, 270, 192)):
        p, q, n = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[24:, q:q + n, p:p + n]; d = win[1:] - win[:-1]; d = d - d.mean((1, 2), keepdims=True)
        v.append(round(float(np.abs(d).mean()), 4))
    out[lab] = v + [len(y), w, h]; print(lab, v, len(y), w, h, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0)
