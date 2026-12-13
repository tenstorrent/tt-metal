# first1757.py: copy of /home/smarton/chat-run/first.py; changed: only the ffprobe call (width, height) and the ffmpeg call
# (every frame as gray) are replaced by PyAV (function gray_frames), for a box without ffmpeg. Print format identical.
"""first.py [PIC] CLIP...: three things per clip, read from its frames (every frame, as ffmpeg -vsync 0 gave them).
dark: mean luma of frames 0, 1, 2, 4, 8, 12, 24, 48, 120 (first number is frame 0; then change in grey levels vs frame 0).
soft: sharpness (variance of the Laplacian, MARGIN px border left out, default 16) of frames 0,1,2,3,4,6,8,12,16,24 as a share
      of the START PICTURE's own (method point 3). PIC = first arg ending .jpg/.jpeg/.png, or env PIC. The picture is
      cover-cropped to the clip size and read as full-range BT.601 luma, the same scale as the clip read through -pix_fmt gray.
      With no picture it falls back to the old share of frame 24's; the printed label says "vs f24" instead of "vs pic".
static: mean |f[t+1]-f[t]| (grey levels, frames 24..last) in two fixed windows: text right-middle (1150,300,192) and
        leaves left-middle (0,270,192), with each frame's mean brightness step removed."""
import os, sys, math
import numpy as np
import av
from PIL import Image
args = sys.argv[1:]
pic = os.environ.get("PIC")
if args and args[0].lower().endswith((".jpg", ".jpeg", ".png")):
    pic, args = args[0], args[1:]
M = int(os.environ.get("MARGIN", "16"))
def cover(img, w, h):
    k = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * k)), max(h, math.ceil(img.height * k))
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x0, y0, x0 + w, y0 + h))
def gray_frames(c):
    """Every frame of the clip as gray (what `ffmpeg -i c -vsync 0 -f rawvideo -pix_fmt gray -` wrote), plus width, height."""
    with av.open(c) as f:
        st = f.streams.video[0]; st.codec_context.thread_count = 4
        w, h = st.codec_context.width, st.codec_context.height
        return w, h, np.array([fr.to_ndarray(format="gray") for fr in f.decode(st)], np.uint8).reshape(-1, h, w)
for c in args:
    w, h, raw = gray_frames(c)
    y = raw.astype(np.float32)
    m = y.mean((1, 2))
    def lap(f):
        if M:
            f = f[M:-M, M:-M]
        return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
    idx = [i for i in (1, 2, 4, 8, 12, 24, 48, 120) if i < len(y)]
    dark = "%.1f | " % m[0] + " ".join("%d:%+.1f" % (i, m[i] - m[0]) for i in idx)
    if pic:
        rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
        ref = lap(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]); tag = "vs pic"
    else:
        ref = lap(y[24]); tag = "vs f24"
    soft = tag + " " + " ".join("%d:%.2f" % (i, lap(y[i]) / ref) for i in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24) if i < len(y))
    out = []
    sx, sy = w / 1344.0, h / 768.0
    for (x0, y0, S) in ((1150, 300, 192), (0, 270, 192)):
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[24:, b:b + q, a:a + q]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out.append("%.2f" % np.abs(d).mean())
    print("%-36s %dx%d %df | dark %s | soft %s | static text %s leaves %s" % (c.split("/")[-1][:36], w, h, len(y), dark, soft, out[0], out[1]))
