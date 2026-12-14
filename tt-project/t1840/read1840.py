#!/usr/bin/env python3
"""read1840.py (task 1840): the model-free reads of the twin (Flash 4-step dense, define 2) against the arm with the
max pass of the dense attention kernel skipped (define 8194), same noise, on a box with no ffmpeg binary.
The flicker, luma and detail measures are task 1815's (read1815.py beside this file, imported unchanged). New here:
  psnr   every frame pair of the lossless yuv420p exports (1344x768): luma PSNR (8 bit, peak 255) and PCC per frame,
         PCC over the whole clip, chroma PSNR beside; and the repeat controls at seed 42 (the cold job's clip against
         the A/B job's clip of the same arm: what a second run of the same maths gives)
  looks  frames 8, 24, 120, 230 from the yuv (BT.601 limited range to rgb): a sheet of the whole frame at half size
         (twin, arm, |arm - twin| x 8) and a sheet of the 480x360 window where the two differ most, shown at 2x;
         the luma PSNR of each of those frames and of that window
  pairs  first 2 s of twin and arm at real speed, centre crop 480x360 at 2x, twin left and arm right; the difference
         video adds |frame n - frame n-1| x 8 under each half and |arm - twin| x 8 and x 32 under that
usage:
  read1840.py psnr OUT.json OUT_ROOT
  read1840.py reads OUT.json OUT_ROOT ENC23_DIR START_PICTURE KIND SEED     (KIND: text or firstlast)
  read1840.py looks OUT_DIR OUT_ROOT
  read1840.py pairs OUT_DIR OUT_ROOT
OUT_ROOT holds t1840p-served (twin), t1840b-served (arm), t1840p0-served and t1840b0-served (cold jobs).
Run with python -I at nice 19."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import av  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import read1815 as R  # noqa: E402

TW, AR, TW0, AR0 = "t1840p-served", "t1840b-served", "t1840p0-served", "t1840b0-served"
W, H = 1344, 768
NY = W * H
FS = NY * 3 // 2
LOOK = (8, 24, 120, 230)


def yuv(root, label, tok):
    p = os.path.join(root, label, "frames", "%s-%s.yuv" % (label, tok))
    n = os.path.getsize(p) // FS
    return np.memmap(p, np.uint8, "r", shape=(n, FS))


def mp4(root, label, tok):
    return os.path.join(root, label, "%s-%s.mp4" % (label, tok))


def psnr_of(mse):
    return round(10 * math.log10(255.0 * 255.0 / mse), 3) if mse > 0 else None


def compare(a, b):
    n = min(len(a), len(b))
    ps, pc, cps, mad, mx = [], [], [], [], 0
    over0 = over2 = 0
    sx = sy = sxx = syy = sxy = 0.0
    for i in range(n):
        ya, yb = a[i, :NY].astype(np.float64), b[i, :NY].astype(np.float64)
        d = ya - yb
        ad = np.abs(d)
        ps.append(psnr_of(float((d * d).mean())))
        mad.append(float(ad.mean()))
        mx = max(mx, int(ad.max()))
        over0 += int((ad > 0).sum())
        over2 += int((ad > 2).sum())
        ma, mb = ya.mean(), yb.mean()
        va, vb = ((ya - ma) ** 2).mean(), ((yb - mb) ** 2).mean()
        pc.append(float(((ya - ma) * (yb - mb)).mean() / math.sqrt(va * vb)) if va > 0 and vb > 0 else 1.0)
        sx += ya.sum(); sy += yb.sum(); sxx += (ya * ya).sum(); syy += (yb * yb).sum(); sxy += (ya * yb).sum()
        dc = a[i, NY:].astype(np.float64) - b[i, NY:].astype(np.float64)
        cps.append(psnr_of(float((dc * dc).mean())))
    m = n * NY
    cov = sxy / m - (sx / m) * (sy / m)
    var = (sxx / m - (sx / m) ** 2) * (syy / m - (sy / m) ** 2)
    fin = [p for p in ps if p is not None]
    cfin = [p for p in cps if p is not None]
    lo = min(fin) if fin else None
    return {
        "frames": n,
        "frames_a": int(len(a)),
        "frames_b": int(len(b)),
        "exact_frames": n - len(fin),
        "psnr_min": lo,
        "psnr_min_frame": ps.index(lo) if fin else None,
        "psnr_mean": round(float(np.mean(fin)), 3) if fin else None,
        "psnr_median": round(float(np.median(fin)), 3) if fin else None,
        "psnr_at": {str(i): ps[i] for i in (0,) + LOOK if i < n},
        "psnr_chroma_min": min(cfin) if cfin else None,
        "pcc_clip": round(cov / math.sqrt(var), 6) if var > 0 else 1.0,
        "pcc_min": round(min(pc), 6),
        "pcc_min_frame": pc.index(min(pc)),
        "mean_abs": round(float(np.mean(mad)), 4),
        "max_abs": mx,
        "share_differ": round(over0 / m, 5),
        "share_over2": round(over2 / m, 5),
        "psnr_frames": ps,
    }


def psnr(out_path, root):
    out = {}
    if os.path.exists(out_path):
        out = json.load(open(out_path))
    jobs = []
    for kind, pat in R.KINDS:
        for s in R.SEEDS:
            jobs.append(("%s s%d" % (kind, s), TW, AR, pat % s))
        jobs.append(("%s s42 twin repeat" % kind, TW0, TW, pat % 42))
        jobs.append(("%s s42 arm repeat" % kind, AR0, AR, pat % 42))
    for key, la, lb, tok in jobs:
        if key in out:
            continue
        try:
            row = compare(yuv(root, la, tok), yuv(root, lb, tok))
        except OSError as e:
            print("PSNR1840 missing", key, e, flush=True)
            continue
        row.update({"a": la, "b": lb, "token": tok})
        out[key] = row
        print("PSNR", key, json.dumps({k: v for k, v in row.items() if k != "psnr_frames"}), flush=True)
        with open(out_path + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(out_path + ".tmp", out_path)
    print("PSNR1840 DONE", len(out), flush=True)


def reads(out_path, root, enc, pic_path, kind_arg, seed):
    s = int(seed)
    kind, pat = [k for k in R.KINDS if k[0].replace("+", "") == kind_arg][0]
    tok = pat % s
    pt, pa = mp4(root, TW, tok), mp4(root, AR, tok)
    et = os.path.join(enc, "%s-%s-crf23.mp4" % (TW, tok))
    ea = os.path.join(enc, "%s-%s-crf23.mp4" % (AR, tok))
    row = {"token": tok, "kind": kind, "seed": s}
    pic = None
    if kind != "text":
        with av.open(pt) as c:
            w, h = c.streams.video[0].width, c.streams.video[0].height
        pic = R.luma601(pic_path, w, h)
        row["picture"] = {
            "mean": round(float(pic.mean()), 3),
            "hair": round(R.hair(pic), 4),
            "edge": round(R.edge(pic), 4),
            "lapvar": round(R.lapvar(pic), 3),
        }
    row["twin_export"], _ = R.clip_rows(pt, pic)
    row["arm_export"], _ = R.clip_rows(pa, pic)
    row["flt_crf23"] = R.flt(et, ea)
    row["flt_export"] = R.flt(pt, pa)
    row["fine_crf23"] = {
        "twin": R.fine(R.frames(et, "gray").astype(np.float32)),
        "arm": R.fine(R.frames(ea, "gray").astype(np.float32)),
    }
    with open(out_path + ".tmp", "w") as f:
        json.dump({"%s s%d" % (kind, s): row}, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    print("READS1840 DONE", kind, s, json.dumps(row)[:300], flush=True)


def rgb_of(fr):
    """one yuv420p frame (BT.601, limited range) as rgb uint8"""
    y = fr[:NY].reshape(H, W).astype(np.float32)
    u = fr[NY : NY + NY // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    v = fr[NY + NY // 4 :].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    y = 1.164 * (y - 16)
    out = np.stack([y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u], -1)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def dif8(a, b, k=8):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * k, 0, 255).astype(np.uint8)


def worst_window(a, b, idx):
    """top-left of the CWxCH window with the largest mean |luma difference| over the look frames (16-pixel grid)"""
    d = np.zeros((H, W), np.float64)
    for i in idx:
        d += np.abs(a[i, :NY].reshape(H, W).astype(np.float64) - b[i, :NY].reshape(H, W).astype(np.float64))
    c = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, at = -1.0, (0, 0)
    for y in range(0, H - R.CH + 1, 16):
        for x in range(0, W - R.CW + 1, 16):
            v = c[y + R.CH, x + R.CW] - c[y, x + R.CW] - c[y + R.CH, x] + c[y, x]
            if v > best:
                best, at = v, (x, y)
    return at


def looks(out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    rows = {}
    for kind, pat in R.KINDS:
        for s in R.SEEDS:
            tok = pat % s
            a, b = yuv(root, TW, tok), yuv(root, AR, tok)
            idx = [i for i in LOOK if i < min(len(a), len(b))]
            x, y = worst_window(a, b, idx)
            name = "%s-s%d" % ("text" if kind == "text" else "firstlast", s)
            full, crop, r = [], [], {"window_xy": [x, y], "frames": {}}
            for i in idx:
                ra, rb = rgb_of(a[i]), rgb_of(b[i])
                head = R.band("%s seed %d, frame %d: twin | arm (max pass skipped) | |arm - twin| x 8" % (kind, s, i), 3 * (W // 2))
                small = [np.asarray(Image.fromarray(z).resize((W // 2, H // 2), Image.BICUBIC)) for z in (ra, rb)]
                small.append(np.asarray(Image.fromarray(dif8(ra, rb)).resize((W // 2, H // 2), Image.BICUBIC)))
                full.append(np.concatenate([head, np.concatenate(small, 1)], 0))
                ca, cb = ra[y : y + R.CH, x : x + R.CW], rb[y : y + R.CH, x : x + R.CW]
                tri = [z.repeat(2, 0).repeat(2, 1) for z in (ca, cb, dif8(ca, cb))]
                head = R.band("%s seed %d, frame %d, window at (%d, %d), 2x: twin | arm | |arm - twin| x 8" % (kind, s, i, x, y), 6 * R.CW)
                crop.append(np.concatenate([head, np.concatenate(tri, 1)], 0))
                ya, yb = a[i, :NY].reshape(H, W).astype(np.float64), b[i, :NY].reshape(H, W).astype(np.float64)
                dw = ya[y : y + R.CH, x : x + R.CW] - yb[y : y + R.CH, x : x + R.CW]
                r["frames"][str(i)] = {
                    "psnr": psnr_of(float(((ya - yb) ** 2).mean())),
                    "psnr_window": psnr_of(float((dw * dw).mean())),
                    "mean_diff": round(float((yb - ya).mean()), 4),
                }
            Image.fromarray(np.concatenate(full, 0)).save(os.path.join(out_dir, "full-%s.jpg" % name), quality=88)
            Image.fromarray(np.concatenate(crop, 0)).save(os.path.join(out_dir, "crop-%s.jpg" % name), quality=90)
            rows["%s s%d" % (kind, s)] = r
            print("LOOK", name, json.dumps(r), flush=True)
    with open(os.path.join(out_dir, "looks.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print("LOOKS1840 DONE", len(rows), flush=True)


def pairs(out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    for kind, pat in R.KINDS:
        tok = pat % 42
        t = R.crop2(R.frames(mp4(root, TW, tok), "rgb", R.N2S))
        a = R.crop2(R.frames(mp4(root, AR, tok), "rgb", R.N2S))
        w = t.shape[2]
        lt = R.band("twin: Flash 4-step dense as is (%s, seed 42, first 2 s, centre crop at 2x)" % kind, w)
        la = R.band("arm: the max pass of the dense attention kernel skipped (off everywhere)", w)
        top = np.concatenate([np.concatenate([lt, la], 1)[None].repeat(len(t), 0), np.concatenate([t, a], 2)], 1)
        name = "pair-%s-s42" % ("text" if kind == "text" else "firstlast")
        R.write(os.path.join(out_dir, name + ".mp4"), top)

        def dif(x):
            d = np.abs(np.diff(x.astype(np.int16), axis=0, prepend=x[:1].astype(np.int16))) * 8
            return np.clip(d, 0, 255).astype(np.uint8)

        ld = R.band("|frame n - frame n-1| x 8, twin", w)
        le = R.band("|frame n - frame n-1| x 8, arm", w)
        mid = np.concatenate([np.concatenate([ld, le], 1)[None].repeat(len(t), 0), np.concatenate([dif(t), dif(a)], 2)], 1)
        l8 = R.band("|arm - twin| x 8", w)
        l32 = R.band("|arm - twin| x 32", w)
        low = np.concatenate(
            [np.concatenate([l8, l32], 1)[None].repeat(len(t), 0), np.concatenate([dif8(t, a), dif8(t, a, 32)], 2)], 1
        )
        R.write(os.path.join(out_dir, name + "-diff.mp4"), np.concatenate([top, mid, low], 1))
    print("PAIRS1840 DONE", flush=True)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "psnr":
        psnr(*sys.argv[2:4])
    elif m == "reads":
        reads(*sys.argv[2:8])
    elif m == "looks":
        looks(*sys.argv[2:4])
    elif m == "pairs":
        pairs(*sys.argv[2:4])
    else:
        sys.exit(2)
