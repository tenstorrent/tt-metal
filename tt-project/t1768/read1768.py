# t1768 reader: the serving project's measure (its driver/dark.py and first.py, share folder t10793) on our raw frames.
# Input: a seed's d2.npz (frames 0, 2, 8, 24, 60, 120, last as planar yuv420) and the start picture. Our frames are
# the decode's own (no pin, no luma fit, no encode), so each figure is given against the clip's raw frame 0 and
# against the start picture after the serving host's cover crop (its pinned frame 0).
# Use: read1768.py <d2.npz> <first.jpg> [label]   or   read1768.py --selftest
import json
import sys

import numpy as np

W, H = 1344, 768
G = 219.0 / 255.0


def box5(a):
    """5x5 box mean, edges replicated."""
    p = np.pad(a.astype(np.float64), 2, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5]) / 25.0


def cover_y(path):
    """The start picture scaled to cover 1344x768 (LANCZOS), centre crop, as limited-range Y codes (BT.601)."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    s = max(W / im.width, H / im.height)
    w, h = max(W, round(im.width * s)), max(H, round(im.height * s))
    im = im.resize((w, h), Image.LANCZOS)
    x, y = (w - W) // 2, (h - H) // 2
    a = np.asarray(im.crop((x, y, x + W, y + H))).astype(np.float64)
    return 16.0 + G * (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])


def measure(ys, pic):
    """ys: {frame index: Y plane (H, W) in limited-range codes}; pic: the picture's Y plane or None."""
    b = {k: box5(v) for k, v in ys.items()}
    still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[120] - b[24]) < 6)
    out = {"still_share": round(float(still.mean()), 3)}
    refs = {"frame0": ys[0]} | ({"picture": pic} if pic is not None else {})
    for name, ref in refs.items():
        rb = box5(ref)
        r = {"mean_full_range": {str(n): round(float((ys[n].mean() - ref.mean()) / G), 2) for n in (0, 8, 24, 120)}}
        for n in (24, 120):
            a, c = np.polyfit(rb[still], b[n][still], 1)
            r[f"fit{n}"] = {"a": round(float(a), 4), "b": round(float(c), 2),
                            "shadows": round(float(a * 30 + c - 30), 2), "highlights": round(float(a * 220 + c - 220), 2)}
        out["against_" + name] = r
    return out


def main():
    if sys.argv[1] == "--selftest":
        rng = np.random.default_rng(0)
        y0 = np.clip(rng.normal(110, 40, (H, W)), 20, 230)
        y0 = box5(box5(y0))
        ys = {0: y0, 8: 1.01 * y0 - 6.0, 24: 1.01 * y0 - 6.0, 120: 1.01 * y0 - 7.0}
        m = measure(ys, None)["against_frame0"]
        assert abs(m["fit24"]["a"] - 1.01) < 1e-3 and abs(m["fit24"]["b"] + 6.0) < 0.05, m
        assert abs(m["fit24"]["shadows"] + 5.7) < 0.05 and abs(m["fit120"]["highlights"] + 4.8) < 0.05, m
        assert abs(m["mean_full_range"]["24"] - float(((1.01 * y0 - 6.0).mean() - y0.mean()) / G)) < 0.01, m
        print("SELFTEST ok", json.dumps(m["fit24"]))
        return
    d = np.load(sys.argv[1])
    idx = [int(i) for i in d["idx"]]
    ys = {i: d["yuv"][k, :H].astype(np.float64) for k, i in enumerate(idx)}
    pic = cover_y(sys.argv[2])
    out = {"label": sys.argv[3] if len(sys.argv) > 3 else "", "picture_mean_full_range": round(float((pic.mean() - 16) / G), 2),
           "frame0_mean_full_range": round(float((ys[0].mean() - 16) / G), 2), **measure(ys, pic)}
    print("T1768 READ " + json.dumps(out))


main()
