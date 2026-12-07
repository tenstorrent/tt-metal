#!/usr/bin/env python3
"""grain1460.py: colour, grain and edge-overshoot rows from lossless yuv420p clips (task 1460, part B).

  grain1460.py series OUTDIR FIRST.png ARM:SEED=clip.yuv ...   per-frame series, one npz a clip (kept; reruns skip)
  grain1460.py table OUTDIR BASE_ARM ARM ...                   rows per arm (three-seed means), text and JSON

Measures (the rule file's addendum 1):
  saturation s[f] = mean over the frame less a 16 px border of sqrt((U-128)^2 + (V-128)^2)
  grain e[f]      = RMS over the fur window of luma less its Gaussian blur of sigma 1.0 px
  residue r[f]    = RMS of the fine texture's frame difference / sqrt(2)
  motion m[f]     = mean |frame difference| of the sigma-3 blurred luma in the fur window
  overshoot       = mean of luma above the 7 px max (below the 7 px min) of its sigma-1.5 blur, sign text and eyes
Moving frames = the quarter of frames 1.. with the most motion in the BASE arm's clip of that seed, still = the least.
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

W, H = 1344, 768


def _box(name, default):  # GRAIN_<NAME>=x,y,w,h moves a window (face scene: FUR=cheek, SIGN=mouth, LEAVES=wall)
    v = os.environ.get("GRAIN_" + name)
    return tuple(int(x) for x in v.split(",")) if v else default


FUR = _box("FUR", (100, 330, 320, 240))
SIGN = _box("SIGN", (1150, 300, 192, 192))
LEAVES = _box("LEAVES", (0, 270, 192, 192))
EYES = _box("EYES", (310, 395, 140, 70))
PAD = 12
SAT_FRAMES = (2, 4, 8, 24, 48, 120)
_M = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
_O = np.array([16.0, 128.0, 128.0])


def yuv420p_frame(rgb):
    yuv = np.asarray(rgb, dtype=np.float64) @ _M.T + _O
    y, cb, cr = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    planes = [np.clip(np.rint(c), 0, 255).astype(np.uint8).ravel() for c in (y, sub(cb), sub(cr))]
    return np.concatenate(planes).reshape(h * 3 // 2, w)


def planes(fr):
    y = fr[:H]
    u = fr[H:H + H // 4].reshape(H // 2, W // 2)
    v = fr[H + H // 4:].reshape(H // 2, W // 2)
    return y, u, v


def win(y, box):
    x0, y0, w, h = box
    return y[max(y0 - PAD, 0):y0 + h + PAD, max(x0 - PAD, 0):x0 + w + PAD].astype(np.float32)


def core(a, box):
    x0, y0, w, h = box
    py, px = min(PAD, y0), min(PAD, x0)
    return a[py:py + h, px:px + w]


def hp(y, box):
    a = win(y, box)
    return core(a - ndi.gaussian_filter(a, 1.0), box)


def overshoot(y, box):
    a = win(y, box)
    b = ndi.gaussian_filter(a, 1.5)
    o = np.maximum(a - ndi.maximum_filter(b, 7), 0) + np.maximum(ndi.minimum_filter(b, 7) - a, 0)
    return float(core(o, box).mean())


def colour(fr):
    y, u, v = planes(fr)
    uu, vv = u[8:-8, 8:-8].astype(np.float32) - 128, v[8:-8, 8:-8].astype(np.float32) - 128
    return float(np.sqrt(uu * uu + vv * vv).mean()), float(uu.mean()), float(vv.mean()), float(y[16:-16, 16:-16].mean())


def frame_rows(fr, prev):
    y = planes(fr)[0]
    s, u, v, ym = colour(fr)
    h = {k: hp(y, b) for k, b in (("fur", FUR), ("sign", SIGN), ("leaves", LEAVES))}
    g3 = core(ndi.gaussian_filter(win(y, FUR), 3.0), FUR)
    row = dict(sat=s, u=u, v=v, y=ym, e=float(np.sqrt((h["fur"] ** 2).mean())),
               e_sign=float(np.sqrt((h["sign"] ** 2).mean())), e_leaves=float(np.sqrt((h["leaves"] ** 2).mean())),
               ov_sign=overshoot(y, SIGN), ov_eyes=overshoot(y, EYES), r=0.0, r_sign=0.0, r_leaves=0.0, m=0.0)
    if prev is not None:
        row["r"] = float(np.sqrt(((h["fur"] - prev["fur"]) ** 2).mean() / 2))
        row["r_sign"] = float(np.sqrt(((h["sign"] - prev["sign"]) ** 2).mean() / 2))
        row["r_leaves"] = float(np.sqrt(((h["leaves"] - prev["leaves"]) ** 2).mean() / 2))
        row["m"] = float(np.abs(g3 - prev["g3"]).mean())
    h["g3"] = g3
    return row, h


def series(outdir, first, specs):
    from PIL import Image
    os.makedirs(outdir, exist_ok=True)
    im = Image.open(first).convert("RGB")
    if im.size != (W, H):
        print(f"note: start picture {im.size} resized to {(W, H)} (Lanczos)")
        im = im.resize((W, H), Image.LANCZOS)
    pic, _ = frame_rows(yuv420p_frame(np.asarray(im)), None)
    json.dump(pic, open(os.path.join(outdir, "picture.json"), "w"))
    for spec in specs:
        name, path = spec.split("=", 1)
        out = os.path.join(outdir, name.replace(":", "-s") + ".npz")
        if os.path.exists(out):
            continue
        clip = np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)
        rows, prev = [], None
        for f in range(clip.shape[0]):
            row, prev = frame_rows(np.asarray(clip[f]), prev)
            rows.append(row)
        np.savez(out, **{k: np.array([r[k] for r in rows], np.float64) for k in rows[0]})
        print("series", name, clip.shape[0], "frames", flush=True)


def table(outdir, base, arms):
    pic = json.load(open(os.path.join(outdir, "picture.json")))
    seeds = sorted({f.split("-s")[1][:-4] for f in os.listdir(outdir) if f.startswith(base + "-s") and f.endswith(".npz")})
    if os.environ.get("SEEDS"):  # the rule's seeds only (face lines: 44 and 42)
        seeds = [sd for sd in seeds if sd in os.environ["SEEDS"].split(",")]
    res = {}
    for arm in arms:
        per = []
        for sd in seeds:
            p = os.path.join(outdir, f"{arm}-s{sd}.npz")
            if not os.path.exists(p):
                continue
            d, b = np.load(p), np.load(os.path.join(outdir, f"{base}-s{sd}.npz"))
            n = len(b["m"])
            order = np.argsort(b["m"][1:]) + 1
            q = (n - 1) // 4
            still, mov = np.sort(order[:q]), np.sort(order[-q:])
            still, mov = still[still < len(d["e"])], mov[mov < len(d["e"])]
            de = np.abs(np.diff(d["e"]))
            row = {f"sat{f}_f0": d["sat"][f] / d["sat"][0] for f in SAT_FRAMES}
            row.update({f"sat{f}_pic": d["sat"][f] / pic["sat"] for f in (0,) + SAT_FRAMES})
            row.update({f"sat{f}": d["sat"][f] for f in (0,) + SAT_FRAMES})
            row.update({f"u{f}": d["u"][f] - pic["u"] for f in (0, 8, 24, 120)})
            row.update({f"v{f}": d["v"][f] - pic["v"] for f in (0, 8, 24, 120)})
            row.update(e_mov=d["e"][mov].mean(), e_still=d["e"][still].mean(), e_pic=pic["e"], e0=d["e"][0],
                       e_mov_pic=d["e"][mov].mean() / pic["e"], e_still_pic=d["e"][still].mean() / pic["e"],
                       var_mov=de[mov - 1].mean() / d["e"][mov].mean(), var_still=de[still - 1].mean() / d["e"][still].mean(),
                       e_sd_mov=d["e"][mov].std() / d["e"][mov].mean(), e_sd_all=d["e"][1:].std() / d["e"][1:].mean(),
                       r_mov=d["r"][mov].mean() / d["e"][mov].mean(), r_still=d["r"][still].mean() / d["e"][still].mean(),
                       e_sign=d["e_sign"][8:].mean() / pic["e_sign"], e_leaves=d["e_leaves"][8:].mean() / pic["e_leaves"],
                       r_sign=d["r_sign"][8:].mean() / d["e_sign"][8:].mean(),
                       r_leaves=d["r_leaves"][8:].mean() / d["e_leaves"][8:].mean(),
                       ov_sign=d["ov_sign"][8:].mean() / pic["ov_sign"], ov_eyes=d["ov_eyes"][8:].mean() / pic["ov_eyes"],
                       ov_eyes0=d["ov_eyes"][0] / pic["ov_eyes"], ov_sign0=d["ov_sign"][0] / pic["ov_sign"],
                       m_mov=b["m"][mov].mean(), m_still=b["m"][still].mean(), mov_first=int(mov[0]), mov_last=int(mov[-1]))
            per.append({k: float(v) for k, v in row.items()})
        if per:
            res[arm] = {"n": len(per), "mean": {k: float(np.mean([p[k] for p in per])) for k in per[0]}, "seeds": per}
    bm = res[base]["mean"]
    for arm, r in res.items():
        m = r["mean"]
        m["G_e_mov_vs_base"] = m["e_mov"] / bm["e_mov"]
        m["e_still_vs_base"] = m["e_still"] / bm["e_still"]
        for f in SAT_FRAMES:
            m[f"C_sat{f}_vs_base"] = m[f"sat{f}"] / bm[f"sat{f}"]
    json.dump({"base": base, "seeds": seeds, "picture": pic, "arms": res}, open(os.path.join(outdir, "table.json"), "w"), indent=1)

    def line(title, keys, fmt="{:7.3f}"):
        print(title)
        print("  arm   n " + " ".join(f"{k[-9:]:>9}" for k in keys))
        for arm, r in res.items():
            print(f"  {arm:5} {r['n']} " + " ".join(f"{fmt.format(r['mean'][k]):>9}" for k in keys))
    print(f"base {base}, seeds {','.join(seeds)}; picture: sat {pic['sat']:.3f}, fur grain e {pic['e']:.3f}, "
          f"overshoot sign {pic['ov_sign']:.4f} eyes {pic['ov_eyes']:.4f}")
    line("saturation / frame 0 of the same clip", [f"sat{f}_f0" for f in SAT_FRAMES])
    line("saturation / start picture", [f"sat{f}_pic" for f in (0,) + SAT_FRAMES])
    line(f"saturation / {base} (line C: 0.99-1.01)", [f"C_sat{f}_vs_base" for f in SAT_FRAMES])
    line("chroma mean less the picture's (U then V, levels)", ["u0", "u8", "u24", "u120", "v0", "v8", "v24", "v120"], "{:7.2f}")
    line(f"fur grain: e/picture moving, still; e moving / {base} (line G <= 1.10); still / {base}; frame-to-frame "
         "variation moving, still; e's spread; residue share moving, still",
         ["e_mov_pic", "e_still_pic", "G_e_mov_vs_base", "e_still_vs_base", "var_mov", "var_still", "e_sd_mov", "e_sd_all",
          "r_mov", "r_still"])
    line("still windows: grain/picture sign, leaves; residue share sign, leaves; overshoot/picture sign, eyes (frames 8-)",
         ["e_sign", "e_leaves", "r_sign", "r_leaves", "ov_sign", "ov_eyes"])


if __name__ == "__main__":
    if sys.argv[1] == "series":
        series(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        table(sys.argv[2], sys.argv[3], sys.argv[4:])
