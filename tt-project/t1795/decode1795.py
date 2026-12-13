#!/usr/bin/env python
"""t1795 side finding: where a frame read from a video file loses about 1 level (encode, or YUV to RGB rounding)."""
import json

import av
import numpy as np
from PIL import Image

D = "/home/smarton/fasth3/data/ref-colour"
PNG = "/home/smarton/fasth3/data/t1524/lxr-fl/anchor-first.png"
rgb = np.asarray(Image.open(PNG).convert("RGB")).astype(np.float64)
luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def lum(a):
    a = a.astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


res = {}
for name in ("v-ours-export.mp4", "v-bt601-full-tagged.mp4"):
    with av.open(f"{D}/{name}") as c:
        fr = [f for _, f in zip(range(13), c.decode(video=0))][12]
    y = np.frombuffer(fr.planes[0], np.uint8).reshape(fr.height, fr.planes[0].line_size)[:, : fr.width].astype(np.float64)
    full = "j" in fr.format.name
    y_full = y if full else (y - 16) * 255 / 219
    row = {"pix_fmt": fr.format.name,
           "stored_Y_minus_picture_luma": round(float((y_full - luma).mean()), 3),
           "default_rgb24_minus_picture_luma": round(float((lum(fr.to_ndarray(format="rgb24")) - luma).mean()), 3)}  # fmt: skip
    for label, flags in (("bicubic+accurate_rnd+full_chroma_int", 4 | 0x40000 | 0x2000), ("bicubic", 4)):
        try:
            a = fr.reformat(format="rgb24", interpolation=flags).to_ndarray()
            row[f"{label}_minus_picture_luma"] = round(float((lum(a) - luma).mean()), 3)
            row[f"{label}_rgb_mean_diff"] = [round(float(x), 3) for x in (a.astype(np.float64) - rgb).mean(axis=(0, 1))]
        except Exception as e:  # noqa: BLE001
            row[f"{label}_error"] = repr(e)[:120]
    res[name] = row
    print(name, json.dumps(row), flush=True)
json.dump(res, open(f"{D}/decode1795.json", "w"), indent=1)
print("DONE")
