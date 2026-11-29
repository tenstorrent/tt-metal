"""t1022 watch material for one seed: arm T beside dense (CPU only, through fasth3-cpu).
  python -I watch1022.py <seed> <out folder>
Writes <out>/s<seed>.grid.jpg (8 frames a clip, dense rows above the arm's), s<seed>.series.json (bgstab residual
series at 12 and 4 frames apart, each clip in its own mask, the arm in dense's mask too, and the signed residual
per horizontal band of the frame), s<seed>.map<stride>.jpg (mean residual per pixel, dense | arm, each in its own mask)."""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t990")
import bgstab as B

D = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s%d.mp4"
A = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s%d.mp4"
BANDS = ((0.0, 0.14), (0.14, 0.38), (0.38, 0.62), (0.62, 0.86), (0.86, 1.0))


def color(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def signed(an, mask):
    """Per pair: camera shift (px a frame) and the mean signed residual (rx, ry, px a frame) of the textured pixels
    of each horizontal band, camera fitted inside `mask` as bgstab does."""
    stride = an["stride"]
    hh, ww = an["tex"].shape[1:]
    g = B.GRID // 2
    ys, xs = np.mgrid[g // 2:hh:g, g // 2:ww:g]
    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32) * 2, np.arange(hh, dtype=np.float32) * 2)
    last, rows = np.eye(3), []
    for i in range(len(an["flow"])):
        f = an["flow"][i].astype(np.float32)
        ok = an["tex"][i][ys, xs] & mask[ys, xs]
        p = np.stack([xs[ok] * 2, ys[ok] * 2], 1).astype(np.float32)
        H = None
        if len(p) >= 30:
            H, inl = cv2.findHomography(p, p + f[ys[ok], xs[ok]], cv2.RANSAC, B.RANSAC_PX)
            if H is not None and inl.sum() < B.MIN_INL * len(p):
                H = None
        fit = H is not None
        H = H if fit else last
        last = H
        d = H[2, 0] * gx + H[2, 1] * gy + H[2, 2]
        mx = (H[0, 0] * gx + H[0, 1] * gy + H[0, 2]) / d
        my = (H[1, 0] * gx + H[1, 1] * gy + H[1, 2]) / d
        rx, ry = (f[..., 0] - (mx - gx)) / stride, (f[..., 1] - (my - gy)) / stride
        row = {"cam": [round(float((mx - gx).mean()) / stride, 2), round(float((my - gy).mean()) / stride, 2)], "fit": fit,
               "bands": []}
        for a, b in BANDS:
            sl = slice(int(a * hh), int(b * hh))
            t = an["tex"][i][sl]
            row["bands"].append([round(float(rx[sl][t].mean()), 2), round(float(ry[sl][t].mean()), 2)] if t.sum() > 200 else None)
        rows.append(row)
    return rows


def main():
    s, out = int(sys.argv[1]), sys.argv[2]
    cv2.setNumThreads(4)
    cd, ca = color(D % s), color(A % s)
    n = min(len(cd), len(ca))
    idx = [int(round(k * (n - 1) / 7)) for k in range(8)]
    def row(fr, name, ii):
        cells = []
        for t in ii:
            c = cv2.resize(fr[t], (384, 220), interpolation=cv2.INTER_AREA)
            cv2.putText(c, f"{name} f{t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cells.append(c)
        return np.hstack(cells)
    grid = np.vstack([row(cd, "dense", idx[:4]), row(cd, "dense", idx[4:]), row(ca, "T", idx[:4]), row(ca, "T", idx[4:])])
    cv2.imwrite(f"{out}/s{s}.grid.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rec = {"seed": s, "frames": [len(cd), len(ca)]}
    gd = ga = None
    for stride in (12, 4):
        dn = B.analyze(D % s, stride, gd); gd = dn["full"]
        ar = B.analyze(A % s, stride, ga); ga = ar["full"]
        md, ma = B.bg_mask(dn), B.bg_mask(ar)
        sd, so = B.stats(dn, md), B.stats(ar, ma)
        mapd, mapa = dn["map"].copy(), ar["map"].copy()
        sx = B.stats(ar, md)
        rec[f"stride{stride}"] = {"dense": sd, "arm_own": so, "arm_in_dense_mask": sx,
                                  "mask_iou": round(float((md & ma).sum() / max((md | ma).sum(), 1)), 3),
                                  "dense_signed": signed(dn, md), "arm_signed": signed(ar, ma)}
        maps = []
        for name, mp, m in (("dense", mapd, md), ("T", mapa, ma)):
            im = cv2.applyColorMap(np.clip(mp * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            im[~m] = im[~m] // 3
            cv2.putText(im, f"{name} {stride} apart", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            maps.append(im)
        cv2.imwrite(f"{out}/s{s}.map{stride}.jpg", np.hstack(maps))
    json.dump(rec, open(f"{out}/s{s}.series.json", "w"))
    for stride in (12, 4):
        r = rec[f"stride{stride}"]
        print(f"s{s} stride {stride}: dense {r['dense'].get('swim_mean')} (mask {r['dense'].get('mask_frac')}, cam {r['dense'].get('cam_px')}) | "
              f"T own {r['arm_own'].get('swim_mean')} (mask {r['arm_own'].get('mask_frac')}, cam {r['arm_own'].get('cam_px')}, no_fit {r['arm_own'].get('no_fit')}) | "
              f"T in dense mask {r['arm_in_dense_mask'].get('swim_mean')} | iou {r['mask_iou']}")


main()
