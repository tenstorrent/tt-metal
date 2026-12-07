# first1447.py: unchanged copy of tt-project/t1420/first1420.py (sign-text and leaves flicker on still pixels).
# first1420.py: copy of /home/smarton/chat-run/first.py (sha256 c743bdcf3acccc86); one change: frame 96 in place of 120 (a 107-frame clip has no frame 120).
#!/usr/bin/env python3
"""first.py CLIP...: three things per clip, read from its frames.
dark: mean luma of frames 0, 1, 2, 4, 8, 12, 24, 48, 120 (first number is frame 0; then change in grey levels vs frame 0).
soft: sharpness (variance of the Laplacian, whole frame) of frames 0,1,2,3,4,6,8,12,16,24 as a share of frame 24's.
static: mean |f[t+1]-f[t]| (grey levels, frames 24..last) in two fixed windows: text right-middle (1150,300,192) and
        leaves left-middle (0,270,192), with each frame's mean brightness step removed."""
import subprocess, sys, json
import numpy as np
for c in sys.argv[1:]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    m = y.mean((1, 2))
    def lap(f):
        return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
    idx = [i for i in (1, 2, 4, 8, 12, 24, 48, 96) if i < len(y)]
    dark = "%.1f | " % m[0] + " ".join("%d:%+.1f" % (i, m[i] - m[0]) for i in idx)
    ref = lap(y[24])
    soft = " ".join("%d:%.2f" % (i, lap(y[i]) / ref) for i in (0, 1, 2, 3, 4, 6, 8, 12, 16))
    out = []
    sx, sy = w / 1344.0, h / 768.0
    for (x0, y0, S) in ((1150, 300, 192), (0, 270, 192)):
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[24:, b:b + q, a:a + q]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out.append("%.2f" % np.abs(d).mean())
    print("%-36s %dx%d %df | dark %s | soft %s | static text %s leaves %s" % (c.split("/")[-1][:36], w, h, len(y), dark, soft, out[0], out[1]))
