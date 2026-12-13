# b31757.py: copy of tt-project/t1712/tmp/b3.py; changed: only the two ffmpeg calls (frame 0 and frame 242 as gray) are
# replaced by one PyAV read (function gray), for a box without ffmpeg. Print format identical.
# Usage: b31757.py <picture> <clip.mp4>...
import math, sys
import numpy as np
import av
from PIL import Image
pic, clips = sys.argv[1], sys.argv[2:]
W, H = 1344, 768
def cover(img):
    k = max(W / img.width, H / img.height)
    nw, nh = max(W, math.ceil(img.width * k)), max(H, math.ceil(img.height * k))
    x, y = (nw - W) // 2, (nh - H) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))
def gray(c, idx):
    """Frames idx of the clip as gray bytes (what `ffmpeg -vf select=eq(n,i) -pix_fmt gray` wrote); a missing frame is empty."""
    out = {i: np.zeros(0, np.uint8) for i in idx}
    with av.open(c) as f:
        st = f.streams.video[0]; st.codec_context.thread_count = 4
        for n, fr in enumerate(f.decode(st)):
            if n in out:
                out[n] = fr.to_ndarray(format="gray").reshape(-1)
            if n >= max(idx): break
    return out
p = np.asarray(cover(Image.open(pic).convert("RGB")), np.float32)
py = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
for c in clips:
    out = {}
    raws = gray(c, (0, 242))
    for name, n in (("first", 0), ("last", 242)):
        raw = raws[n]
        out[name] = round(float(raw[:W * H].astype(np.float32).mean() - py.mean()), 2)
    print(c.rsplit("/", 1)[-1], "frame mean luma minus this picture's (full-range 601):", out)
