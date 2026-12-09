#!/usr/bin/env python3
"""[t1622 copy of /home/smarton/chat-run/method.py: env WIN_TEXT and WIN_LEAVES = x,y,w,h in the clip's own pixels replace the two 1344x768 windows; with nothing set it computes what the original does]
method.py START_PICTURE OUT.json CLIP...: the accuracy method's numbers for start-frame clips of one still-camera scene.
Per clip (stored yuv420p, as the file has it):
  static: mean |frame n+1 - frame n| (grey levels, frames 24..end, each frame's mean step removed) on the sign text
          (1150,300,192) and the leaves (0,270,192), scaled to the clip's size; and on all still pixels.
  sharp:  variance of the Laplacian of frames 0,1,2,3,4,6,8,12,16,24,120 as a share of the START PICTURE's own
          (the picture cover-cropped to the clip, BT.601 luma, mapped to the clip's range).
  luma:   on still pixels, fit Y[frame n] = a * Ypic + b for n = 0, 8, 24, 120, with Ypic the picture's luma mapped to
          TV range (16 + 0.859 * full) when the file is TV range (the default), so a faithful copy reads a 1.000 b 0.0;
          and what that does at a dark (Ypic 40) and a bright (Ypic 200) pixel; mean luma of those frames minus the picture's.
  chroma: mean U and V of frames 0, 24, 120 minus the picture's."""
import os, subprocess, sys, json, math
import numpy as np
from PIL import Image
pic, outp, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))
def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
M = int(os.environ.get("MARGIN", "16"))  # border left out of the detail figure, as in perframe.py: a service that stretches the picture keeps its edge line, a cover crop drops it
def lap(f):
    f = f[M:-M, M:-M] if M else f
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
res = []
for c in clips:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range", "-of", "json", c],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; w, h = int(s["width"]), int(s["height"]); full = s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    fs = w * h * 3 // 2; n = len(raw) // fs
    buf = np.frombuffer(raw, np.uint8)[:n * fs].reshape(n, fs)
    Y = buf[:, :w * h].reshape(n, h, w).astype(np.float32)
    U = buf[:, w * h:w * h * 5 // 4].astype(np.float32).mean(1); V = buf[:, w * h * 5 // 4:].astype(np.float32).mean(1)
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    up = 128 - 0.168736 * rgb[..., 0] - 0.331264 * rgb[..., 1] + 0.5 * rgb[..., 2]
    vp = 128 + 0.5 * rgb[..., 0] - 0.418688 * rgb[..., 1] - 0.081312 * rgb[..., 2]
    if not full:
        yp = 16 + yp * 219 / 255; up = 128 + (up - 128) * 224 / 255; vp = 128 + (vp - 128) * 224 / 255
    last = min(120, n - 1)
    y8, y24, yl = blur(Y[8]), blur(Y[24]), blur(Y[last])
    still = (np.abs(y24 - y8) < 3) & (np.abs(yl - y24) < 6)
    d = Y[25:] - Y[24:-1]; d = d - d.mean((1, 2), keepdims=True); ad = np.abs(d)
    sx, sy = w / 1344.0, h / 768.0
    def win(x0, y0, S, px=None):
        if px:  # t1622: the window as given, in the clip's own pixels
            a, b, q, qh = [int(v) for v in px.split(",")]; assert 0 <= a and a + q <= w and 0 <= b and b + qh <= h, f"window {px} is outside {w}x{h}"
            return float(ad[:, b:b + qh, a:a + q].mean())
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx); return float(ad[:, b:b + q, a:a + q].mean())
    row = {"clip": c.split("/")[-1], "frames": n, "size": [w, h], "range": "pc" if full else "tv", "still_share": round(float(still.mean()), 3),
           "static_text": round(win(1150, 300, 192, os.environ.get("WIN_TEXT")), 3), "static_leaves": round(win(0, 270, 192, os.environ.get("WIN_LEAVES")), 3),
           "static_still": round(float(ad[:, still].mean()), 3)}
    lp = lap(yp)
    row["sharp"] = {str(i): round(lap(Y[i]) / lp, 3) for i in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, last) if i < n}
    ypb = blur(yp); fits = {}
    for i in (0, 8, 24, last):
        a, b = np.polyfit(ypb[still], blur(Y[i])[still], 1)
        fits[str(i)] = {"a": round(float(a), 3), "b": round(float(b), 1), "dark40": round(float(a * 40 + b - 40), 1), "bright200": round(float(a * 200 + b - 200), 1),
                        "mean": round(float(Y[i].mean() - yp.mean()), 1)}
    row["luma"] = fits
    row["chroma"] = {str(i): [round(float(U[i] - up.mean()), 1), round(float(V[i] - vp.mean()), 1)] for i in (0, 24, last)}
    res.append(row)
    f = row["luma"]; sh = row["sharp"]
    print("%-34s static text %.2f leaves %.2f still %.2f | sharp f0 %.2f f2 %.2f f4 %.2f f8 %.2f f24 %.2f f%d %.2f | luma vs picture: f0 a %.3f b %+.1f; f24 a %.3f b %+.1f (dark %+.1f bright %+.1f mean %+.1f); f%d mean %+.1f | chroma f24 U %+.1f V %+.1f" % (
        row["clip"][:34], row["static_text"], row["static_leaves"], row["static_still"], sh["0"], sh["2"], sh["4"], sh["8"], sh["24"], last, sh[str(last)],
        f["0"]["a"], f["0"]["b"], f["24"]["a"], f["24"]["b"], f["24"]["dark40"], f["24"]["bright200"], f["24"]["mean"], last, f[str(last)]["mean"],
        row["chroma"]["24"][0], row["chroma"]["24"][1]))
json.dump(res, open(outp, "w"), indent=1)
