#!/usr/bin/env python3
"""Stage (f) of task 1136: the device's RGB to YUV step against a CPU conversion of the same RGB frames.

stage_f.py LABELDIR NAME   (numpy only)
The driver read the decoder's first canvas (fp32 RGB in [-1, 1], one device per mesh row) back before the device
converted it (capture.json, NAME.canvasNN.npy). Here the same frames go through BT.601 limited range in float64 and
are set beside the Y, U and V the device wrote into NAME.yuv: signed mean, mean abs, max abs, by luma range, and the
frame-0 fit against the start picture before and after the step.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fit1136", os.path.join(HERE, "fit1136.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def canvas(root, name):
    """(3, frames, height, width) float64 in [-1, 1] from the per-mesh-row parts, or None with the reason."""
    path = os.path.join(root, "capture.json")
    if not os.path.exists(path):
        return None, "no capture.json"
    info = json.load(open(path))
    if info.get("name") != name or not info.get("parts"):
        return None, "capture of %s, error %s" % (info.get("name"), info.get("error"))
    parts = {p["index"]: np.load(os.path.join(root, p["file"])).astype(np.float64) for p in info["parts"]}
    parts = {i: a.reshape(a.shape[-4:]) for i, a in parts.items()}
    if not info.get("rows_partitioned"):
        return parts[min(parts)], "one copy"
    per_row = info["n_parts"] // info["mesh"][0]
    rows = [parts[r * per_row] for r in range(info["mesh"][0])]
    same = float(np.abs(parts[1] - parts[0]).max()) if 1 in parts else None
    return np.concatenate(rows, axis=-2), "rows of %d devices; device 1 against device 0 max abs %s" % (len(rows), same)


def bt601(cv):
    p = (np.clip(cv, -1.0, 1.0) + 1.0) * 127.5
    r, g, b = p[0], p[1], p[2]
    y = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    u = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0
    v = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0
    return y, u, v, p


def half(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))


def main():
    root, name = sys.argv[1], sys.argv[2]
    cv, how = canvas(root, name)
    if cv is None:
        print("stage f: no canvas (%s)" % how)
        return 1
    rec = json.load(open(os.path.join(root, name + ".json")))
    w, h = 1344, 768
    n = int(rec["raw"]["shape"][0])
    raw = np.memmap(os.path.join(root, name + ".yuv"), dtype=np.uint8, mode="r").reshape(n, h * 3 // 2, w)
    print("canvas %s (%s), min %.3f max %.3f; clip %s" % (list(cv.shape), how, cv.min(), cv.max(), list(raw.shape)))
    pic = F.pic_luma(os.path.join(root, name + ".start.png"), w, h)
    # The canvas starts with the decoder's lead-in frames, which the clip does not keep: clip frame 0 is the canvas
    # frame nearest to it (stage_f_align.py lists every frame; 3 on the 10 s clips of jobs 132 and 133).
    near = [float(np.abs(raw[0, :h:4, ::4] - bt601(cv[:, o, ::4, ::4])[0]).mean()) for o in range(min(6, cv.shape[1]))]
    off = int(np.argmin(near))
    print("clip frame 0 is canvas frame %d (mean abs on every 4th pixel, canvas frames 0-%d: %s)"
          % (off, len(near) - 1, " ".join("%.2f" % t for t in near)))
    out = {"name": name, "canvas": list(cv.shape), "canvas_frame_of_clip_frame_0": off, "frames": []}
    for f in [t for t in (0, 1, 4, 8, 12, 16) if t + off < cv.shape[1]]:
        y, u, v, p = bt601(cv[:, f + off])
        dy = raw[f, :h].astype(np.float64)
        du = raw[f, h : h + h // 4].reshape(h // 2, w // 2).astype(np.float64)
        dv = raw[f, h + h // 4 :].reshape(h // 2, w // 2).astype(np.float64)
        e = dy - y
        er = dy - np.round(y)
        bins = [(0, 64), (64, 128), (128, 192), (192, 256)]
        by = ["%d-%d %+.2f" % (a, b, e[(y >= a) & (y < b)].mean()) for a, b in bins if ((y >= a) & (y < b)).any()]
        hist = {int(k): round(float((er == k).mean()), 4) for k in (-3, -2, -1, 0, 1, 2, 3)}
        row = {"frame": f, "y_mean": round(float(e.mean()), 3), "y_abs": round(float(np.abs(e).mean()), 3), "y_max": round(float(np.abs(e).max()), 2),
               "u_mean": round(float((du - half(u)).mean()), 3), "v_mean": round(float((dv - half(v)).mean()), 3),
               "u_abs": round(float(np.abs(du - half(u)).mean()), 3), "v_abs": round(float(np.abs(dv - half(v)).mean()), 3),
               "by_luma": by, "against_rounded": hist}
        out["frames"].append(row)
        print("f%-3d device Y - CPU Y: mean %+.3f, mean abs %.3f, max abs %.1f | by CPU Y range: %s | U %+.3f V %+.3f (abs %.3f %.3f)"
              % (f, row["y_mean"], row["y_abs"], row["y_max"], "; ".join(by), row["u_mean"], row["v_mean"], row["u_abs"], row["v_abs"]))
        print("     device Y minus rounded CPU Y, share of pixels:", " ".join("%+d:%.3f" % (k, s) for k, s in hist.items() if s))
        if f == 0:
            a, b = F.fits(pic, y), F.fits(pic, dy)
            out["fit_before"], out["fit_after"] = a, b
            print(F.row("f0 CPU conversion of the device RGB", a))
            print(F.row("f0 device Y", b))
            rgb = np.moveaxis(p, 0, -1)
            start = np.asarray(__import__("PIL.Image", fromlist=["x"]).open(os.path.join(root, name + ".start.png")).convert("RGB")).astype(np.float64)
            out["rgb_mean_minus_picture"] = [round(float(t), 2) for t in (rgb.reshape(-1, 3).mean(0) - start.reshape(-1, 3).mean(0))]
            print("     device RGB mean minus the picture's, full range: %+.2f %+.2f %+.2f" % tuple(out["rgb_mean_minus_picture"]))
    json.dump(out, open(os.path.join(root, name + ".stage_f.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
