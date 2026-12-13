# darkc1757.py: copy of /home/smarton/chat-run/dark.py (frames 0, 8, 24, 120); changed: only the frame read (planes) and the
# ffprobe call (now function probe) are replaced by PyAV, for a box without ffmpeg. Print format identical.
"""dark.py START_PICTURE CLIP...: is the darkening after frame 0 a uniform shift, a range squeeze, or scene change?
For each clip: luma (Y plane as stored) of frames 0, 8, 24, 120. On pixels that stay put (|f24 - f8| < 3 in a 5x5 mean),
fit Y[frame n] = a * Y[frame 0] + b. a near 1 with b under 0: a plain darkening. a near 0.86 with b near 16: frame 0 is
full range and the rest limited range (or the reverse: a 1.16, b -18). Also the same fit of frame 0 against the start picture
(cover-cropped, BT.601 and BT.709 full-range luma), and the mean of U and V per frame."""
import sys, math
import numpy as np
import av
from PIL import Image
pic, clips = sys.argv[1], sys.argv[2:]
RANGE = {1: "tv", 2: "pc"}   # names as ffprobe prints them; untagged = key absent, printed as None
SPACE = {0: "gbr", 1: "bt709", 4: "fcc", 5: "bt470bg", 6: "smpte170m", 7: "smpte240m", 8: "ycgco", 9: "bt2020nc", 10: "bt2020c",
         11: "smpte2085", 12: "chroma-derived-nc", 13: "chroma-derived-c", 14: "ictcp"}
def decode(c):
    with av.open(c) as f:
        st = f.streams.video[0]; st.codec_context.thread_count = 4
        yield from f.decode(st)
def planes(c, w, h, idx):
    out = {}
    want, got = set(idx), []   # as ffmpeg's select filter: the frames whose number is in idx, in clip order
    for n, fr in enumerate(decode(c)):
        if n in want:
            got.append(fr.to_ndarray(format="yuv420p").reshape(-1))
        if n >= max(want): break
    for k, i in enumerate(idx):
        if k >= len(got): break
        b = got[k]
        out[i] = (b[:w * h].reshape(h, w).astype(np.float32), float(b[w * h:w * h * 5 // 4].mean()), float(b[w * h * 5 // 4:].mean()))
    return out
def probe(c):
    with av.open(c) as f:
        st = f.streams.video[0]; cc = st.codec_context
        s = {"width": cc.width, "height": cc.height}
        if int(cc.color_range or 0) in RANGE: s["color_range"] = RANGE[int(cc.color_range)]
        if int(cc.colorspace) in SPACE: s["color_space"] = SPACE[int(cc.colorspace)]
    return s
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
    s = probe(c); w, h = int(s["width"]), int(s["height"])
    P = planes(c, w, h, [0, 8, 24, 120])
    y0 = blur(P[0][0]); y8 = blur(P[8][0]); y24 = blur(P[24][0]); y120 = blur(P[120][0])
    still = (np.abs(y24 - y8) < 3) & (np.abs(y120 - y24) < 6)
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    l601 = blur(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    l709 = blur(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
    allm = np.ones_like(still)
    print("%s  tags range=%s space=%s  still pixels %.0f%%" % (c.split("/")[-1][:34], s.get("color_range"), s.get("color_space"), still.mean() * 100))
    print("   mean Y / U / V: " + "  ".join("f%d %.1f/%.1f/%.1f" % (i, P[i][0].mean(), P[i][1], P[i][2]) for i in (0, 8, 24, 120)))
    print("   frame 0 vs start picture:  601 full: Y0 = %.3f*pic %+.1f   709 full: Y0 = %.3f*pic %+.1f   (picture mean 601 %.1f, 709 %.1f)" % (
        *fit(l601, y0, allm), *fit(l709, y0, allm), l601.mean(), l709.mean()))
    for n, yn in ((8, y8), (24, y24), (120, y120)):
        a, b = fit(y0, yn, still)
        print("   frame %-3d vs frame 0 on still pixels: Y = %.3f*Y0 %+.1f   (dark end %+.1f at Y0=30, bright end %+.1f at Y0=220)" % (n, a, b, a * 30 + b - 30, a * 220 + b - 220))
