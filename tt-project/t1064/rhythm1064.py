#!/usr/bin/env python3
"""rhythm1064.py: step 1 of task 1064 (chili-rhythm), the measures RULE.txt names, CPU only.

  rhythm1064.py measure OUT.jsonl SERIES_DIR TAG=CLIP[@x:y] ...   one JSON line per clip (a TAG already in OUT is skipped)
  rhythm1064.py table OUT.jsonl                                   the tables CHILI.txt quotes

Every clip is read the same way (ffmpeg -> gray), so our lossless exports and Chili's own files are on one scale.
Bands as the chat agent's bandnoise.py: b1 = f - box3 (1-3 px), b2 = box3 - box7 (3-7 px). A window is 128x128 at x:y.
Phase of a transition t -> t+1 is t mod 3; phase of a frame or of a second difference centred on t is t mod 3.

W3   weakest / strongest phase of the RMS change of b1                      (P3: the same on plain luma)
AM3  RMS of b1 per frame, by phase
B16  d = f[k+1]-f[k], D = f[k+2]-f[k-1]; c = <d,D>/<D,D>; residual |d - cD| / |d|, by k mod 3 (a 16 -> 24 fps
     linear blend gives c = 1/3 and residual 0 on one phase)
B12  |f[k] - (f[k-1]+f[k+1])/2| / |f[k]| in b1, by k mod 2 (a 12 -> 24 fps blend gives 0 on one phase)
DUP  share of transitions whose plain change is under 5% of the clip median, by phase
MV3  picture motion per frame in pixels (Lucas-Kanade on the 7 px box-blurred luma at half size, median of a 6x4
     grid of blocks), by phase
PK3  packet size by phase and the frame types (ffprobe)
F3   fur-window F (sqrt(mean(d2^2)/6) of b1) by the phase of the centre frame
"""
import json
import os
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)

import numpy as np
from scipy import ndimage

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"


def probe(path):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,codec_name,pix_fmt,has_b_frames",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    s = json.loads(p.stdout)["streams"][0]
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pict_type,pkt_size",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    rows = [r.split(",") for r in p.stdout.split()]
    # ffprobe's field order follows its own section order, not the request: take the letter and the number
    types = [next(x for x in r if x in ("I", "P", "B")) for r in rows]
    sizes = [int(next(x for x in r if x.isdigit())) for r in rows]
    return s, types, sizes


def frames(path, w, h):
    raw = subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w)


def box(a, k):
    return ndimage.uniform_filter(a, size=k, mode="nearest")


def ms(a):
    return float(np.mean(a * a, dtype=np.float64))


def dot(a, b):
    return float(np.mean(a * b, dtype=np.float64))


def lk_blocks(l0, l1, blocks):
    """Lucas-Kanade displacement of each block, in pixels of the half-size picture."""
    a = 0.5 * (l0 + l1)
    ix = np.zeros_like(a)
    iy = np.zeros_like(a)
    ix[:, 1:-1] = 0.5 * (a[:, 2:] - a[:, :-2])
    iy[1:-1, :] = 0.5 * (a[2:, :] - a[:-2, :])
    it = l1 - l0
    out = []
    for ys, xs in blocks:
        gx, gy, gt = ix[ys, xs].astype(np.float64), iy[ys, xs].astype(np.float64), it[ys, xs].astype(np.float64)
        m = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
        r = -np.array([np.sum(gx * gt), np.sum(gy * gt)])
        if np.linalg.cond(m) > 1e4:
            out.append((np.nan, np.nan))
            continue
        u, v = np.linalg.solve(m, r)
        out.append((float(u), float(v)))
    return out


def by(x, m, first=0):
    """Mean of the series by index mod m; x[i] belongs to frame first + i."""
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x)) + first
    return [round(float(np.nanmean(x[idx % m == k])), 4) for k in range(m)]


def ratio(v):
    return round(min(v) / max(v), 3) if max(v) > 0 else None


def measure_clip(tag, path, win):
    s, types, sizes = probe(path)
    w, h = int(s["width"]), int(s["height"])
    g = frames(path, w, h)
    n = len(g)
    regions = {"whole": (slice(16, h - 16), slice(16, w - 16))}
    if win:
        regions["fur"] = (slice(win[1], win[1] + 128), slice(win[0], win[0] + 128))
    # motion blocks at half size: a 6x4 grid, and the fur window with 32 px around it
    hh, hw = h // 2, w // 2
    grid = [(slice(r * hh // 4 + 8, (r + 1) * hh // 4 - 8), slice(c * hw // 6 + 8, (c + 1) * hw // 6 - 8)) for r in range(4) for c in range(6)]
    furb = None
    if win:
        furb = (slice(max(0, (win[1] - 32) // 2), (win[1] + 160) // 2), slice(max(0, (win[0] - 32) // 2), (win[0] + 160) // 2))
    ser = {r: {k: [] for k in ("amt1", "amt2", "chg1", "chg2", "chgp", "d2_1", "d2_2", "b16_1", "b16_2", "b16_p")} for r in regions}
    mv, mvu, mvv, mvfur = [], [], [], []
    hist = []  # (f, b1, b2, low) of the last four frames
    for t in range(n):
        f = g[t].astype(np.float32)
        b3 = box(f, 3)
        b7 = box(f, 7)
        hist = (hist + [(f, f - b3, b3 - b7, np.ascontiguousarray(b7[::2, ::2]))])[-4:]
        for r, sl in regions.items():
            q = ser[r]
            q["amt1"].append(ms(hist[-1][1][sl]) ** 0.5)
            q["amt2"].append(ms(hist[-1][2][sl]) ** 0.5)
            if len(hist) >= 2:  # transition t-1 -> t
                q["chg1"].append(ms(hist[-1][1][sl] - hist[-2][1][sl]) ** 0.5)
                q["chg2"].append(ms(hist[-1][2][sl] - hist[-2][2][sl]) ** 0.5)
                q["chgp"].append(ms(hist[-1][0][sl] - hist[-2][0][sl]) ** 0.5)
            if len(hist) >= 3:  # second difference centred on t-1
                q["d2_1"].append(ms(hist[-1][1][sl] - 2 * hist[-2][1][sl] + hist[-3][1][sl]))
                q["d2_2"].append(ms(hist[-1][2][sl] - 2 * hist[-2][2][sl] + hist[-3][2][sl]))
            if len(hist) == 4:  # k = t-2: d = f[k+1]-f[k], D = f[k+2]-f[k-1]
                for name, i in (("b16_1", 1), ("b16_2", 2), ("b16_p", 0)):
                    d = hist[2][i][sl] - hist[1][i][sl]
                    big = hist[3][i][sl] - hist[0][i][sl]
                    dd, dD, DD = ms(d), dot(d, big), ms(big)
                    c = dD / DD if DD > 0 else 0.0
                    res = max(dd - 2 * c * dD + c * c * DD, 0.0)
                    res3 = max(dd - 2 * dD / 3 + DD / 9, 0.0)
                    q[name].append((c, (res / dd) ** 0.5 if dd > 0 else 0.0, (res3 / dd) ** 0.5 if dd > 0 else 0.0))
        if len(hist) >= 2:
            vs = lk_blocks(hist[-2][3], hist[-1][3], grid)
            us = np.array(vs, dtype=np.float64) * 2.0
            mv.append(float(np.nanmedian(np.hypot(us[:, 0], us[:, 1]))))
            mvu.append(float(np.nanmedian(us[:, 0])))
            mvv.append(float(np.nanmedian(us[:, 1])))
            if furb:
                u, v = lk_blocks(hist[-2][3], hist[-1][3], [furb])[0]
                mvfur.append(float(np.hypot(u, v) * 2.0))
    out = {"tag": tag, "clip": path, "win": win, "stream": s, "frames": n,
           "types": {x: types.count(x) for x in sorted(set(types))}, "I_at": [i for i, x in enumerate(types) if x == "I"],
           "PK3_pkt_by_phase": by(sizes, 3), "PK3": ratio(by(sizes[1:], 3, 1)),
           "pkt_by_mod": {str(m): ratio(by(sizes[1:], m, 1)) for m in (2, 3, 4, 5, 6, 17)},
           "MV3_px_by_phase": by(mv, 3), "MV3": ratio(by(mv, 3)), "MV_mean_px": round(float(np.nanmean(mv)), 4),
           "MV_u_by_phase": by(mvu, 3), "MV_v_by_phase": by(mvv, 3)}
    if furb:
        out["MV3_fur_px_by_phase"] = by(mvfur, 3)
    for r in regions:
        q = ser[r]
        chg1 = np.array(q["chg1"])
        o = {"A": round(float(np.sqrt(np.mean(np.square(q["amt1"])))), 3),
             "F": round(float(np.sqrt(np.mean(q["d2_1"]) / 6)), 3),
             "F_b2": round(float(np.sqrt(np.mean(q["d2_2"]) / 6)), 3), "A_b2": round(float(np.sqrt(np.mean(np.square(q["amt2"])))), 3),
             "AM3_by_phase": by(q["amt1"], 3), "AM3": ratio(by(q["amt1"], 3)),
             "W3_by_phase": by(q["chg1"], 3), "W3": ratio(by(q["chg1"], 3)),
             "W3_b2_by_phase": by(q["chg2"], 3), "W3_b2": ratio(by(q["chg2"], 3)),
             "P3_by_phase": by(q["chgp"], 3), "P3": ratio(by(q["chgp"], 3)),
             "W_other_mods": {str(m): ratio(by(q["chg1"], m)) for m in (2, 4, 5, 6, 17)},
             "P_other_mods": {str(m): ratio(by(q["chgp"], m)) for m in (2, 4, 5, 6, 17)},
             "F3_by_phase": [round(float(np.sqrt(np.mean(np.array(q["d2_1"])[(np.arange(len(q["d2_1"])) + 1) % 3 == k]) / 6)), 3) for k in range(3)],
             "B12_by_mod2": by(np.sqrt(np.array(q["d2_1"])) / 2 / np.array(q["amt1"][1:-1]), 2, 1)}
        for name in ("b16_1", "b16_2", "b16_p"):
            a = np.array(q[name])
            idx = np.arange(len(a)) + 1
            o["B16_%s" % name[4:]] = {"c": [round(float(np.median(a[idx % 3 == k, 0])), 3) for k in range(3)],
                                      "res": [round(float(np.median(a[idx % 3 == k, 1])), 3) for k in range(3)],
                                      "res_c13": [round(float(np.median(a[idx % 3 == k, 2])), 3) for k in range(3)]}
        chgp = np.array(q["chgp"])
        low = chgp < 0.05 * np.median(chgp)
        o["DUP_by_phase"] = [round(float(low[np.arange(len(low)) % 3 == k].mean()), 3) for k in range(3)]
        # which phase is the weakest in each run of three transitions, and in each 17-frame decode chunk
        tri = [int(np.argmin(chg1[i:i + 3])) for i in range(0, len(chg1) - 2, 3)]
        o["weakest_of_three"] = [tri.count(k) for k in range(3)]
        ptri = [int(np.argmin(chgp[i:i + 3])) for i in range(0, len(chgp) - 2, 3)]
        o["weakest_of_three_plain"] = [ptri.count(k) for k in range(3)]
        o["weak_phase_per_17"] = [int(np.argmin(by(chgp[i:i + 17], 3, i))) for i in range(0, len(chgp) - 16, 17)]
        # power of the change series at one cycle per 3 frames against the median of the other frequencies
        for nm, x in (("b1", chg1), ("plain", chgp)):
            x = x[: len(x) // 3 * 3]
            sp = np.abs(np.fft.rfft(x - x.mean())) ** 2
            o["peak3_%s" % nm] = round(float(sp[len(x) // 3] / np.median(sp[1:])), 1)
        out[r] = o
    return out, {"tag": tag, "mv": mv, "mvu": mvu, "mvv": mvv, "mvfur": mvfur, "sizes": sizes, "types": "".join(types),
                 **{r: {k: (v if not k.startswith("b16") else [list(x) for x in v]) for k, v in ser[r].items()} for r in regions}}


def measure(out_path, series_dir, specs):
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["tag"] for line in open(out_path) if line.strip()}
    os.makedirs(series_dir, exist_ok=True)
    for spec in specs:
        tag, _, rest = spec.partition("=")
        if tag in done:
            print("skip", tag, flush=True)
            continue
        path, _, win = rest.partition("@")
        win = [int(v) for v in win.split(":")] if win else None
        row, series = measure_clip(tag, path, win)
        tmp = os.path.join(series_dir, tag + ".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(series, fh)
        os.replace(tmp, os.path.join(series_dir, tag + ".json"))
        with open(out_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print("done", tag, json.dumps({k: row["whole"][k] for k in ("W3", "P3", "AM3")}), "MV3", row["MV3"], flush=True)


def table(out_path):
    rows = [json.loads(line) for line in open(out_path) if line.strip()]
    f3 = lambda v: "[" + ", ".join("%.2f" % x for x in v) + "]"
    print("%-22s %-5s %-22s %-5s %-22s %-5s %-5s %-22s %-5s %s" % ("clip", "W3", "b1 change by phase", "P3", "plain change by phase", "AM3", "MV3", "motion px by phase", "PK3", "types"))
    for r in rows:
        w = r["whole"]
        print("%-22s %-5.3f %-22s %-5.3f %-22s %-5.3f %-5.3f %-22s %-5.3f %s" % (
            r["tag"], w["W3"], f3(w["W3_by_phase"]), w["P3"], f3(w["P3_by_phase"]), w["AM3"], r["MV3"], f3(r["MV3_px_by_phase"]), r["PK3"], r["types"]))
    print()
    print("%-22s %-28s %-28s %-28s %-16s %-14s" % ("clip", "B16 b1: c | residual", "B16 b2: c | residual", "B16 plain: c | residual", "B12 by mod 2", "DUP by phase"))
    for r in rows:
        w = r["whole"]
        print("%-22s %-28s %-28s %-28s %-16s %-14s" % (
            r["tag"], *("%s|%s" % (f3(w["B16_" + k]["c"]), f3(w["B16_" + k]["res"])) for k in ("1", "2", "p")), f3(w["B12_by_mod2"]), f3(w["DUP_by_phase"])))
    print()
    print("%-22s %-6s %-6s %-6s %-22s %-5s %-22s %-22s %s" % ("clip (fur window)", "F", "A", "F/A", "F by phase", "W3", "b1 change by phase", "amount by phase", "weakest of three"))
    for r in rows:
        if "fur" not in r:
            continue
        w = r["fur"]
        print("%-22s %-6.2f %-6.2f %-6.3f %-22s %-5.3f %-22s %-22s %s" % (
            r["tag"], w["F"], w["A"], w["F"] / w["A"], f3(w["F3_by_phase"]), w["W3"], f3(w["W3_by_phase"]), f3(w["AM3_by_phase"]), w["weakest_of_three"]))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "table":
        table(sys.argv[2])
    else:
        sys.exit(__doc__)
