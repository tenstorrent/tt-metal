#!/usr/bin/env python3
"""Task 2056: the seam lines 1-3 of PASSLINE.md for one same-noise pair (srv = overlap 64, ov32 = overlap 32).

    fasth3-cpu python seam2056.py <model> <seed>   -> <read>/seam-s<seed>.json, <priv>/seam-s<seed>-<1..3>.png

Task 1066's step (seam2054.py `steps`): on every 4th frame, the step across the edge x|x+1 = mean of the 4 columns
after it minus the 4 before it, in 64-row pieces, then the mean over time; the same along rows (frames transposed,
64-column pieces). m = |time-mean step| per piece and edge; q = m's mean over the pieces, per edge. A band is read
with 2 px either side.
Line 1 (own): on each arm's OWN luma, at the 32 decode's column borders and at the row borders: the widest m of a
  piece and the bands' mean of q; four numbers a clip (the same at the 64 decode's column borders is a row).
Line 2 (difference): d = luma of ov32 minus srv; the same read at the 32 decode's column borders, the 64 decode's
  column borders and the row borders; the median of q over all edges per axis (the floor); the ratio of the 32
  borders' read to the 64 borders' read (a row).
Line 3 (look): the three widest places of line 2's judged sets (32's column borders and the row borders; not within
  64 px along and 128 px across of one another); a sheet a place: rows = the middle frame and the frame (of those
  measured) with the largest mean |d| at that piece and edge; panes = srv 2x | ov32 2x | srv local contrast | ov32
  local contrast (luma crop minus its own Gaussian blur of sigma 12 px, x 8, + 128: flat ground stays mid grey)."""
import numpy as np

import lib2056 as L

SEG, K, PAD = 64, 4, 2
C32 = ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120))
C64 = ((176, 256), (352, 432), (528, 608), (704, 784), (896, 960), (1088, 1152))
ROWS = ((160, 256), (336, 416), (512, 592))
S = 256  # the crop's side in the clip, shown at 2x


def steps(d):
    c = np.cumsum(d, axis=2, dtype=np.float32)
    st = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K - (c[:, :, K:-K] - c[:, :, : -2 * K]) / K  # index e - K: edge e|e+1
    f, h, w = st.shape
    return st[:, : h // SEG * SEG].reshape(f, h // SEG, SEG, w).mean(2)  # frames x pieces x edges


def edges(bands):
    return sorted({e for s, t in bands for e in range(s - PAD, t + PAD + 1)})


def band_read(m, q, bands):
    es = edges(bands)
    ix = [e - K for e in es]
    p, e = np.unravel_index(m[:, ix].argmax(), m[:, ix].shape)
    return {"widest": L.r(m[p, ix[e]]), "edge": es[e], "piece_from": int(p * SEG), "mean": L.r(q[ix].mean())}


def read_axes(y):
    """y: frames x H x W float32. Per axis: m (pieces x edges) and q; rows are read on the transposed frames."""
    out = {}
    for axis, dd in (("column", y), ("row", y.transpose(0, 2, 1))):
        m = np.abs(steps(dd).mean(0))
        out[axis] = (m, m.mean(0))
    return out


def main():
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter

    model, seed = L.args()
    raw = {arm: L.yuv(L.clip(model, arm, seed)) for arm in L.ARMS}
    ys = {arm: L.luma(raw[arm]) for arm in L.ARMS}
    n = min(len(ys["srv"]), len(ys["ov32"]))
    idx = list(range(0, n, 4))
    res = {"model": model, "seed": seed, "frames": {a: len(ys[a]) for a in L.ARMS}, "measured_frames": len(idx)}
    f32 = {arm: ys[arm][idx].astype(np.float32) for arm in L.ARMS}
    for arm in L.ARMS:  # line 1
        ax = read_axes(f32[arm])
        res[arm] = {
            "c32": band_read(*ax["column"], C32),
            "row": band_read(*ax["row"], ROWS),
            "c64": band_read(*ax["column"], C64),
            "median": {a: L.r(np.median(ax[a][1])) for a in ax},
        }
    d = f32["ov32"] - f32["srv"]  # line 2
    del f32
    ax = read_axes(d)
    diff = {"c32": band_read(*ax["column"], C32), "c64": band_read(*ax["column"], C64), "row": band_read(*ax["row"], ROWS)}
    diff["median"] = {a: L.r(np.median(ax[a][1])) for a in ax}
    diff["widest_anywhere"] = {a: L.r(ax[a][0].max()) for a in ax}
    diff["ratio_32_to_64"] = {k: L.r(diff["c32"][k] / diff["c64"][k], 3) if diff["c64"][k] else None for k in ("widest", "mean")}
    res["diff"] = diff
    cands = []  # line 3
    for axis, bands in (("column", C32), ("row", ROWS)):
        m = ax[axis][0]
        cands += [(float(m[p, e - K]), axis, e, p * SEG) for e in edges(bands) for p in range(m.shape[0])]
    cands.sort(reverse=True)
    picks = []
    for c in cands:
        if all(not (c[1] == x[1] and abs(c[2] - x[2]) < 64 and abs(c[3] - x[3]) < 128) for x in picks):
            picks.append(c)
        if len(picks) == 3:
            break
    mid, places = n // 2, []
    for k, (step, axis, e, p) in enumerate(picks, 1):
        if axis == "column":
            x0, y0 = e - S // 2, p + SEG // 2 - S // 2
            win = np.abs(d[:, p : p + SEG, e + 1 - K : e + 1 + K])
        else:
            x0, y0 = p + SEG // 2 - S // 2, e - S // 2
            win = np.abs(d[:, e + 1 - K : e + 1 + K, p : p + SEG])
        x0, y0 = int(np.clip(x0, 0, L.W - S)), int(np.clip(y0, 0, L.H - S))
        big = idx[int(win.mean((1, 2)).argmax())]
        sheet = Image.new("RGB", (8 * S, 2 * (2 * S + 16)))
        dr = ImageDraw.Draw(sheet)
        here = "x %d" % (2 * (e + 1 - x0)) if axis == "column" else "y %d" % (2 * (e + 1 - y0))
        for row, (fr, why) in enumerate(((mid, "middle frame"), (big, "largest |d| here"))):
            for j, (arm, local) in enumerate((("srv", 0), ("ov32", 0), ("srv", 1), ("ov32", 1))):
                if local:
                    g = ys[arm][fr, y0 : y0 + S, x0 : x0 + S].astype(np.float32)
                    g = np.clip((g - gaussian_filter(g, 12, mode="nearest")) * 8 + 128, 0, 255).astype(np.uint8)
                    im = Image.fromarray(g).convert("RGB")
                else:
                    im = Image.fromarray(L.rgb(raw[arm][fr])[y0 : y0 + S, x0 : x0 + S])
                ox, oy = j * 2 * S, row * (2 * S + 16)
                sheet.paste(im.resize((2 * S, 2 * S), Image.NEAREST), (ox, oy + 16))
                dr.text(
                    (ox + 3, oy + 2),
                    "%s%s s%s f%d (%s) x%d y%d 2x | %s edge %d at %s | d step %.2f"
                    % (L.LABEL[arm], " local contrast x8" if local else "", seed, fr, why, x0, y0, axis, e, here, step),
                    fill=(255, 255, 255),
                )
        png = L.priv_dir(model) / ("seam-s%s-%d.png" % (seed, k))
        sheet.save(png)
        places.append(
            {"step": L.r(step), "axis": axis, "edge": e, "piece_from": p, "frames": [mid, big], "crop": [x0, y0, S, S], "sheet": str(png)}
        )
    res["places"] = places
    L.save(L.read_dir(model) / ("seam-s%s.json" % seed), res)
    print(
        "seam %s s%s: d widest at 32's columns %.3f, rows %.3f, 64's columns %.3f (bar 2.48 on the first two) | own c32 widest srv %.3f ov32 %.3f"
        % (model, seed, diff["c32"]["widest"], diff["row"]["widest"], diff["c64"]["widest"], res["srv"]["c32"]["widest"], res["ov32"]["c32"]["widest"])
    )
    for pl in places:
        print("seam place: %s" % pl)


if __name__ == "__main__":
    main()
