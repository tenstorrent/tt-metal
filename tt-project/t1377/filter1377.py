#!/usr/bin/env python3
"""Task 1377: a temporal filter at latent-frame starts on kept lossless clips, read by RULE-FILTER.txt.

The rule is /home/smarton/fasth3/private/erosmax-pulse-filter/RULE-FILTER.txt (written before a clip was made).
  make  MAKE.jsonl             write every arm's filtered clip for seeds 42-44 and time the blend (resumes)
  rows  ROWS.jsonl             read U and every arm: lossless and serving's two exports (resumes by key)
  table ROWS.jsonl MAKE.jsonl  the table by the rule
The measure is seeds1360.py's (task 1360), unchanged. numpy only; run through harness/bin/fasth3-cpu.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1360"))
from seeds1360 import (ESRV, H0, LATENT, NF, SHARPEN, T0, W0, WINDOWS, lap, level, load_y, measure,  # noqa: E402
                       series)

SRC = "/home/smarton/fasth3/data/t1360/out/v1t/v1t-ex4fl-10-f8-2p-s%d.yuv"
OUT = "/home/smarton/fasth3/data/t1377"
SEEDS = (42, 43, 44)
# arm: (form, weight). one: frame t alone; cross: frames t-1 and t (RULE-FILTER.txt)
ARMS = {"A25": ("one", 0.25), "A375": ("one", 0.375), "A50": ("one", 0.5), "C17": ("cross", 1 / 6),
        "C25": ("cross", 0.25)}
EXPORTS = {"lossless": None, "esrv": False, "esrvs": True}
FAR, PREV, NEXT = (2, 7, 11, 15, 16), (4, 8, 12), (6, 10, 14)
FS = W0 * H0 * 3 // 2


def starts():
    return [t for t in range(1, NF) if t % 17 in LATENT]


def changed(arm):
    """The frames after 24 an arm changes."""
    form = ARMS[arm][0]
    return sorted(t for s in starts() for t in ((s,) if form == "one" else (s - 1, s)) if t > T0)


def path(seed, arm, export="lossless"):
    stem = f"{OUT}/v1t-ex4fl-10-f8-2p-s{seed}.{arm}"
    if export == "lossless":
        return SRC % seed if arm == "U" else stem + ".yuv"
    return f"{stem}.{export}.mp4"


def blend(raw, form, w):
    """The filtered clip and the seconds the blend itself took (no file read or write)."""
    out = np.array(raw)
    sec = 0.0
    for t in starts():
        a, b = np.array(raw[t - 1]), np.array(raw[t])
        t0 = time.perf_counter()
        fa, fb = a.astype(np.float32), b.astype(np.float32)
        new_t = np.rint((1 - w) * fb + w * fa).astype(np.uint8)
        new_p = np.rint((1 - w) * fa + w * fb).astype(np.uint8) if form == "cross" else None
        sec += time.perf_counter() - t0
        out[t] = new_t
        if new_p is not None:
            out[t - 1] = new_p
    return out, sec


def make(log):
    os.makedirs(OUT, exist_ok=True)
    done = {json.loads(line)["key"] for line in open(log)} if os.path.exists(log) else set()
    with open(log, "a") as f:
        for seed in SEEDS:
            raw = np.memmap(SRC % seed, np.uint8, "r").reshape(NF, FS)
            for arm, (form, w) in ARMS.items():
                key = f"{seed}:{arm}"
                if key in done and os.path.exists(path(seed, arm)):
                    continue
                out, sec = blend(raw, form, w)
                tmp = path(seed, arm) + ".part"
                out.tofile(tmp)
                os.replace(tmp, path(seed, arm))
                f.write(json.dumps(dict(key=key, seed=seed, arm=arm, form=form, w=w, blend_s=sec,
                                        frames_changed=len(starts()) * (2 if form == "cross" else 1))) + "\n")
                f.flush()
    print("make done")


def export(src, dst, sharp):
    tmp = dst + ".part.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                    f"{W0}x{H0}", "-r", "24", "-i", src, *(["-vf", SHARPEN] if sharp else []), "-an", *ESRV,
                    "-threads", "4", tmp], check=True)
    os.replace(tmp, dst)


def window_row(y, a, b, q):
    r = measure(y, a, b, q)
    win = np.asarray(y[:, b:b + q, a:a + q])
    s = series(win)
    far = level(s, FAR)
    r.update(far=far, R_far=r["L"] / max(far, 0.02), N_prev=level(s, PREV) / max(far, 0.02),
             N_next=level(s, NEXT) / max(far, 0.02), lapf=[round(lap(win[t]), 4) for t in range(NF)])
    return r


def against(y, yu):
    """Per frame, Y plane, whole frame: squared error and Pearson correlation against U."""
    sse, pcc = [], []
    for t in range(NF):
        a, b = y[t].astype(np.float32), yu[t].astype(np.float32)
        sse.append(float(((a - b) ** 2).mean()))
        a, b = a - a.mean(), b - b.mean()
        pcc.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())))
    return [round(v, 5) for v in sse], [round(v, 7) for v in pcc]


def rows(out):
    done = {json.loads(line)["key"] for line in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for seed in SEEDS:
            for ex, sharp in EXPORTS.items():
                yu = None
                for arm in ["U"] + list(ARMS):
                    key = f"{seed}:{arm}:{ex}"
                    if key in done:
                        continue
                    p = path(seed, arm, ex)
                    if not os.path.exists(p):
                        export(path(seed, arm), p, sharp)
                    y = load_y(p, W0, H0)
                    if yu is None:
                        yu = y if arm == "U" else load_y(path(seed, "U", ex), W0, H0)
                    r = dict(key=key, seed=seed, arm=arm, export=ex, path=p, frames=len(y),
                             windows={n: window_row(y, *w) for n, w in WINDOWS.items()})
                    if arm != "U":
                        r["mse"], r["pcc"] = against(y, yu)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
    print("rows done")


def psnr(mse):
    return 99.0 if mse <= 0 else 10 * np.log10(255.0 ** 2 / mse)


def table(rows_path, make_path):
    R = {}
    for line in open(rows_path):
        r = json.loads(line)
        R[(r["seed"], r["arm"], r["export"])] = r
    cost = {}
    for line in open(make_path):
        m = json.loads(line)
        cost.setdefault(m["arm"], []).append(m["blend_s"])
    print("Task 1377: a temporal filter at latent-frame starts, read by RULE-FILTER.txt")
    print("ErosMax stream ex4, 10 s 1344x768, two passes 8+3 LCM; frames after 24; U = the clip unfiltered\n")
    verdict = {}
    for ex in EXPORTS:
        print(f"== {ex} ==")
        print(f"{'arm':5} {'seed':4} {'window':6} {'L':>6} {'plain':>6} {'R':>5} {'far':>6} {'R_far':>5} {'N_prev':>6} "
              f"{'N_next':>6} {'F':>6} {'F/U':>5} {'detail':>6} {'D_chg':>6} {'still':>5}  lines 1 2 3 4")
        for arm in ["U"] + list(ARMS):
            ch = changed(arm) if arm != "U" else []
            agg = {}
            ok_arm = True
            for seed in SEEDS:
                r, u = R.get((seed, arm, ex)), R.get((seed, "U", ex))
                if r is None or u is None:
                    ok_arm = False
                    continue
                ok_seed = []
                for n in WINDOWS:
                    w, wu = r["windows"][n], u["windows"][n]
                    d_chg = (np.mean([w["lapf"][t] for t in ch]) / np.mean([wu["lapf"][t] for t in ch])) if ch else 1.0
                    l1 = w["R"] < 1.3
                    l2 = max(w["R_far"], w["N_prev"], w["N_next"]) < 1.3
                    l3 = n != "text" or (w["detail"] >= 0.9 * wu["detail"] and d_chg >= 0.9)
                    l4 = w["F"] <= wu["F"]
                    ok_seed.append(l1 and l2 and l3 and l4 and w["still"])
                    vals = (w["L"], w["plain"], w["R"], w["far"], w["R_far"], w["N_prev"], w["N_next"], w["F"],
                            w["F"] / wu["F"], w["detail"], d_chg)
                    agg.setdefault(n, []).append(vals)
                    print(f"{arm:5} {seed:4} {n:6} {vals[0]:6.3f} {vals[1]:6.3f} {vals[2]:5.2f} {vals[3]:6.3f} "
                          f"{vals[4]:5.2f} {vals[5]:6.2f} {vals[6]:6.2f} {vals[7]:6.3f} {vals[8]:5.3f} {vals[9]:6.2f} "
                          f"{vals[10]:6.3f} {str(w['still']):>5}  "
                          + " ".join("ok" if x else "NO" for x in (l1, l2, l3, l4)))
                ok_arm = ok_arm and all(ok_seed)
            for n, v in agg.items():
                m = np.mean(v, 0)
                print(f"{arm:5} {'mean':4} {n:6} {m[0]:6.3f} {m[1]:6.3f} {m[2]:5.2f} {m[3]:6.3f} {m[4]:5.2f} "
                      f"{m[5]:6.2f} {m[6]:6.2f} {m[7]:6.3f} {m[8]:5.3f} {m[9]:6.2f} {m[10]:6.3f}")
            if arm != "U":
                verdict[(arm, ex)] = ok_arm
                print(f"{arm:5} lines 1-4 on 3 seeds, {ex}: {'HOLD' if ok_arm else 'MISS'}")
            print()
    print("== first pass against U (Y plane, whole frame; lossless) ==")
    print(f"{'arm':5} {'seed':4} {'PSNR all':>9} {'PSNR chg':>9} {'PCC chg mean':>12} {'PCC chg min':>11}")
    for arm in ARMS:
        ch = [t for s in starts() for t in ((s,) if ARMS[arm][0] == "one" else (s - 1, s))]
        for seed in SEEDS:
            r = R.get((seed, arm, "lossless"))
            if r is None:
                continue
            print(f"{arm:5} {seed:4} {psnr(np.mean(r['mse'])):9.2f} {psnr(np.mean([r['mse'][t] for t in ch])):9.2f} "
                  f"{np.mean([r['pcc'][t] for t in ch]):12.6f} {min(r['pcc'][t] for t in ch):11.6f}")
    print("\n== per-phase mean s (t mod 17), 3-seed mean, lossless, sign text / leaves ==")
    for n in WINDOWS:
        for arm in ["U"] + list(ARMS):
            ph = [R[(s, arm, "lossless")]["windows"][n]["phase"] for s in SEEDS if (s, arm, "lossless") in R]
            if ph:
                print(f"{n:6} {arm:5} " + " ".join(f"{v:5.2f}" for v in np.mean(ph, 0)))
    print("\n== seconds: the blend alone per 10 s clip on this host's CPU (float32, nice 19) ==")
    for arm, v in cost.items():
        print(f"{arm:5} {np.mean(v):.3f} s (max {max(v):.3f}) over {len(v)} clips")
    print("\n== verdict by the rule (lossless decides; esrv says whether it holds as served) ==")
    for arm in ARMS:
        los, srv, srvs = (verdict.get((arm, e)) for e in EXPORTS)
        word = "MISS" if not los else ("lines 1-4 hold lossless and as served" if srv else
                                       "passes lossless, not as served: a proposal")
        print(f"{arm:5} lossless {'hold' if los else 'miss'} | esrv {'hold' if srv else 'miss'} | "
              f"esrvs {'hold' if srvs else 'miss'} -> {word}")


if __name__ == "__main__":
    {"make": make, "rows": rows, "table": table}[sys.argv[1]](*sys.argv[2:])
