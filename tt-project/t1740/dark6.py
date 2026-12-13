# dark6.py: copy of /home/smarton/chat-run/dark.py (sha256 9ad5b7f977439882) by way of dark1740.py; changes: frames 0, 2, 8, 24, 120
# and the clip's last frame (order of message id 5220), the still-pixel mask as dark.py has it (|f24 - f8| < 3 and |f120 - f24| < 6
# in a 5x5 mean), means with 2 decimals. Usage: dark6.py <start picture> <clip>...; rows are read by b1any.py.
import subprocess, sys, json, math
import numpy as np
from PIL import Image
pic, clips = sys.argv[1], sys.argv[2:]
def planes(c, w, h, idx):
    out = {}
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "select='" + "+".join("eq(n\\,%d)" % i for i in idx) + "'", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    fs = w * h * 3 // 2
    for k, i in enumerate(idx):
        b = np.frombuffer(raw[k * fs:(k + 1) * fs], np.uint8)
        if len(b) < fs: break
        out[i] = (b[:w * h].reshape(h, w).astype(np.float32), float(b[w * h:w * h * 5 // 4].mean()), float(b[w * h * 5 // 4:].mean()))
    return out
def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))
def blur(a):
    k = 5; c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
def fit(x, y, m):
    x, y = x[m], y[m]
    a, b = np.polyfit(x, y, 1)
    return a, b
for c in clips:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range,color_space,nb_frames", "-of", "json", c],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; w, h = int(s["width"]), int(s["height"])
    nb = int(s.get("nb_read_frames") or s.get("nb_frames") or 243); L = nb - 1
    P = planes(c, w, h, [0, 2, 8, 24, 120, L])
    y0 = blur(P[0][0]); y2 = blur(P[2][0]); y8 = blur(P[8][0]); y24 = blur(P[24][0]); y120 = blur(P[120][0]); yL = blur(P[L][0])
    still = (np.abs(y24 - y8) < 3) & (np.abs(y120 - y24) < 6)
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    l601 = blur(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    l709 = blur(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
    allm = np.ones_like(still)
    print("%s  tags range=%s space=%s  still pixels %.0f%%" % (c.split("/")[-1][:34], s.get("color_range"), s.get("color_space"), still.mean() * 100))
    print("   mean Y / U / V: " + "  ".join("f%d %.2f/%.1f/%.1f" % (i, P[i][0].mean(), P[i][1], P[i][2]) for i in (0, 2, 8, 24, 120, L)))
    print("   frame 0 vs start picture:  601 full: Y0 = %.3f*pic %+.1f   709 full: Y0 = %.3f*pic %+.1f   (picture mean 601 %.1f, 709 %.1f)" % (
        *fit(l601, y0, allm), *fit(l709, y0, allm), l601.mean(), l709.mean()))
    for n, yn in ((2, y2), (8, y8), (24, y24), (120, y120), (L, yL)):
        a, b = fit(y0, yn, still)
        print("   frame %-3d vs frame 0 on still pixels: Y = %.3f*Y0 %+.1f   (dark end %+.1f at Y0=30, bright end %+.1f at Y0=220)" % (n, a, b, a * 30 + b - 30, a * 220 + b - 220))
