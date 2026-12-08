#!/usr/bin/env python3
"""hostmix1465.py: reads of task 1465's host-mix pair from the lossless frames (luma only, no x264). Arm D = 8-step
HyperFlow as served (two-time mix on the device), arm H = the same pipeline with the mix on the host in float64.
 noise D.json H.json [NOISE.json]      the start-noise sha256 of the two clips, and whether they equal the rows of
                                        task 1420's record (the CPU reference's start noise)
 pair OUT.json D.yuv H.yuv FRAMES      mean luma per arm at FRAMES (whole frame and the head window 100,330,320,240),
                                        luma PSNR of H against D per frame (mean, lowest), mean |D - H|
 verdict PAIR.json D.steps.json H.steps.json   the rule's line for P1 (RULE-add-1465-hostmix.txt)"""
import json, sys
import numpy as np

W, H = 1344, 768
BOX = (100, 330, 320, 240)


def luma(path):
    fs = W * H * 3 // 2
    m = np.memmap(path, dtype=np.uint8, mode="r")
    n = m.size // fs
    return n, lambda i: np.asarray(m[i * fs : i * fs + W * H]).reshape(H, W).astype(np.float64)


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None:
                return r
    return None


def noise(a):
    recs = {n: find(json.load(open(p)), "noise_sha256") for n, p in (("D", a[0]), ("H", a[1]))}
    for n, r in recs.items():
        print(f"NOISE {n} {json.dumps(r)[:200]}")
    print("NOISE D and H from the same start noise:", "yes" if recs["D"] and recs["D"] == recs["H"] else "NO")
    if len(a) > 2:
        t = json.load(open(a[2]))["tensors"]
        d = recs["D"] if isinstance(recs["D"], dict) else {}
        v, au = t["rows-video"]["sha256"], t["rows-audio"]["sha256"]
        print(f"NOISE task 1420 record rows-video {v[:16]} {t['rows-video']['shape']} rows-audio {au[:16]} {t['rows-audio']['shape']}")
        print("NOISE D equals task 1420's record: video", "yes" if d.get("video") == v else "NO", "audio", "yes" if d.get("audio") == au else "NO")


def pair(a):
    out, frames = a[0], [int(f) for f in a[3].split(",")]
    nd, d = luma(a[1])
    nh, h = luma(a[2])
    n = min(nd, nh)
    x, y, w, hh = BOX
    ps, mad = [], []
    for i in range(n):
        e = d(i) - h(i)
        mse = float((e * e).mean())
        ps.append(99.0 if mse == 0 else min(99.0, 10 * np.log10(255.0**2 / mse)))
        mad.append(float(np.abs(e).mean()))
    r = {"frames_D": nd, "frames_H": nh, "psnr_H_vs_D_mean": round(float(np.mean(ps)), 2), "psnr_H_vs_D_min": round(float(np.min(ps)), 2),
         "psnr_H_vs_D_min_at": int(np.argmin(ps)), "mean_abs_diff": round(float(np.mean(mad)), 3), "mean_abs_diff_max": round(float(np.max(mad)), 3),
         "identical_frames": int(sum(m == 0 for m in mad)), "luma": {}, "head_luma": {}, "clip_luma": {}}
    for i in frames:
        if i >= n:
            continue
        fd, fh = d(i), h(i)
        r["luma"][str(i)] = {"D": round(float(fd.mean()), 2), "H": round(float(fh.mean()), 2), "H_minus_D": round(float(fh.mean() - fd.mean()), 2), "psnr": round(ps[i], 2)}
        bd, bh = fd[y : y + hh, x : x + w], fh[y : y + hh, x : x + w]
        r["head_luma"][str(i)] = {"D": round(float(bd.mean()), 2), "H": round(float(bh.mean()), 2), "H_minus_D": round(float(bh.mean() - bd.mean()), 2)}
    md, mh = float(np.mean([d(i).mean() for i in range(0, n, 4)])), float(np.mean([h(i).mean() for i in range(0, n, 4)]))
    r["clip_luma"] = {"D": round(md, 2), "H": round(mh, 2), "H_minus_D": round(mh - md, 2)}
    json.dump(r, open(out, "w"), indent=1)
    print(f"PAIR frames D {nd} H {nh}; luma PSNR of H against D mean {r['psnr_H_vs_D_mean']} dB, lowest {r['psnr_H_vs_D_min']} dB at frame {r['psnr_H_vs_D_min_at']}; "
          f"mean |D-H| {r['mean_abs_diff']} grey levels (largest frame {r['mean_abs_diff_max']}); identical frames {r['identical_frames']}")
    for k in ("luma", "head_luma"):
        print(f"PAIR {k} H minus D: " + ", ".join(f"f{i} {v['H_minus_D']:+.2f} (D {v['D']}, H {v['H']})" for i, v in r[k].items()))
    print(f"PAIR clip mean luma D {r['clip_luma']['D']} H {r['clip_luma']['H']} ({r['clip_luma']['H_minus_D']:+.2f})")


def verdict(a):
    r, sd, sh = (json.load(open(p)) for p in a[:3])
    dl = max(abs(v["H_minus_D"]) for v in r["luma"].values())
    pd, ph = sd.get("psnr_last_vs_last_picture"), sh.get("psnr_last_vs_last_picture")
    dp = abs(ph - pd) if pd is not None and ph is not None else None
    v = "DIFFERS" if dl > 0.5 or (dp is not None and dp > 1.0) else "NOT VISIBLE"
    print(f"VERDICT P1 {v}: largest luma move at the rule's frames {dl:.2f} grey levels (line 0.5); last frame against the last picture D {pd} dB, H {ph} dB"
          + (f" (move {dp:.2f} dB, line 1.0)" if dp is not None else " (not read)"))


if __name__ == "__main__":
    {"noise": noise, "pair": pair, "verdict": verdict}[sys.argv[1]](sys.argv[2:])
