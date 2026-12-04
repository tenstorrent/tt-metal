#!/usr/bin/env python3
"""k8p3.py rows|look <label> | table | page: task #1280, web-8plus3/RULE-8P3.txt. The served two-pass start-picture
recipe (8 small + 3 full) with the LCM step (as served, arm 2p) against the Euler step (arm 2e), same noise, on the
cells ex4 seed 44, ex4 seed 42 and ex2 seed 44, for one model per label (v1te = ErosMax v1t, v1tm025 = Mystic 0.25).
rows: per cell and sampler the head shift of frames 1-12, D, sink and pulse; the texture shares at frames 6, 12, 24;
the luma offsets at frames 0, 6, 8, 12, 24, 120 and the mean luma curve; for information the sign-text and leaves
flicker (ex4), a sound row and PSNR/PCC of Euler against LCM; and the verdict by the rule's numbers (the crops are
looked at apart). look: the 2x crops (start picture | LCM | Euler), the head strips, the labelled pairs, the
difference videos and the luma curves. table: TABLE-8P3.txt from the rows of both models. page: index.html.
Measures are on the lossless frames (the export only when they are gone, and then said). No seconds are read here.
Helpers are task 1260's measure1260.py. Run with python -I through fasth3-cpu."""
import html
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1260"))
import measure1260 as m  # noqa: E402

X = Path("/home/smarton/fasth3/private/stream-split/euler/web-8plus3")
RO = Path("/home/smarton/fasth3/data/t1280")
PIC = RO / "frames"
COMMIT = "51a4e808fa4c"
TIP = "68ead95632ea"
HEADLINE = [f"Head: ltx-rt {COMMIT} (both jobs were in the broker's line on it before the order to use tip {TIP} came; not",
            f"resubmitted). The tip adds one commit ({TIP}): the learned upscaler pads frame counts that do not fill the",
            "mesh columns, and a shape it cannot run renders one pass with a log line. The 10 s 1344x768 shape fills the",
            "columns (it ran before that commit), so by the code these clips add no padding frame and take the same path",
            "on both heads; they were not re-rendered on the tip."]
MODELS = {"v1te": ("ErosMax (v1t.safetensors)", "pair-eros", "eros"), "v1tm025": ("Mystic 0.25 (v1tm025.safetensors)", "pair-mystic", "mystic")}
CELLS = [("ex4-s44", "ex4", 44, "hedgehog ex4, seed 44"), ("ex4-s42", "ex4", 42, "hedgehog ex4, seed 42"),
         ("ex2-s44", "ex2", 44, "ex2 (young man at the beach bar), seed 44")]
ARMS = [("LCM", "2p"), ("Euler", "2e")]
HEADS = {"ex4": (240, 328, 224, 208), "ex2": (648, 96, 192, 192)}
TEXW = {"ex4": ("fur", (256, 464, 176, 176), False), "ex2": ("hair", (656, 96, 176, 112), True)}  # name, window, moves with the head
TF = (6, 12, 24)
BF = (0, 6, 8, 12, 24, 120)
W, H = m.W, m.H
FSZ = W * H * 3 // 2


class Clip:
    def __init__(self, L, case, arm, seed):
        self.name = f"{L}-{case}s-10-f8-{arm}-s{seed}"
        self.yuv = RO / "out" / L / f"{self.name}.yuv"
        self.rec = RO / "out" / L / f"{self.name}.json"
        self.aud = RO / "out" / L / f"{self.name}.aud.npy"
        self.mp4 = X / "clips" / f"{self.name}.mp4"
        self.mm = None

    def there(self):
        return self.rec.exists() and (self.yuv.exists() or self.mp4.exists())

    def load(self):
        if self.mm is not None:
            return self
        if self.yuv.exists() and self.yuv.stat().st_size >= FSZ and self.yuv.stat().st_size % FSZ == 0:
            self.mm, self.src = np.memmap(self.yuv, np.uint8, "r").reshape(-1, H * 3 // 2, W), "lossless frames"
        else:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                 capture_output=True, check=True).stdout
            self.mm, self.src = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W), "the export (lossless frames gone)"
        return self

    def y(self, t):  # TV-range Y of frame t, float
        return np.asarray(self.mm[t, :H], np.float32)

    def rgb(self, t):  # BT.601 matrix, TV range: the export's tags
        f = np.asarray(self.mm[t])
        y = f[:H].astype(np.float32) - 16.0
        u = np.repeat(np.repeat(f[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0, 2, 0), 2, 1)
        v = np.repeat(np.repeat(f[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0, 2, 0), 2, 1)
        out = np.stack([1.164 * y + 1.596 * v, 1.164 * y - 0.392 * u - 0.813 * v, 1.164 * y + 2.017 * u], -1)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def flick(c, box):  # measure1260.flicker on the lossless Y, in full-range grey levels like the earlier figures
    x0, y0, s = box
    w = m.luma(np.asarray(c.mm[24:, y0:y0 + s, x0:x0 + s]))
    d = w[1:] - w[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def sound(c):
    if not c.aud.exists():
        return {"missing": True}
    a = np.load(c.aud).astype(np.float32)
    if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
        a = a.T
    a = a.reshape(a.shape[0], -1)
    rate = int(json.load(open(c.rec)).get("sampling_rate") or 0)
    d = {"seconds": float(a.shape[0] / rate) if rate else None, "channels": int(a.shape[1]),
         "rms_dbfs": float(20 * math.log10(max(float(np.sqrt((a ** 2).mean())), 1e-9))),
         "peak_dbfs": float(20 * math.log10(max(float(np.abs(a).max()), 1e-9))),
         "peak": float(np.abs(a).max()), "full_scale_samples": int((np.abs(a) >= 0.999).sum()),
         "clipped_share": float((np.abs(a) >= 0.999).mean())}  # full scale as task 1253 counted it: |x| >= 0.999
    if c.mp4.exists():
        e = subprocess.run(["ffmpeg", "-nostats", "-i", str(c.mp4), "-map", "0:a:0", "-af", "ebur128", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        g = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", e)
        d["lufs"] = float(g[-1]) if g else None
    return d


def one(c, case):
    c.load()
    m.HEAD = HEADS[case]
    py, _ = m.picture(PIC / f"{case}-first.png")
    ptv = 0.859 * py + 16.0  # the picture as the job gets it, TV-range Y
    ph, pe = m.bands(ptv)
    n = len(c.mm)
    a0 = m.win(c.y(0), m.HEAD)
    sh = {0: (0, 0)}
    for t in list(range(1, 13)) + [24]:
        sh[t] = m.shift(a0, c.y(t))
    mv = {t: math.hypot(*sh[t]) for t in sh}
    d = {"frames": n, "source": c.src, "shift": {str(t): list(sh[t]) for t in sh},
         "D": max(0, max(sh[t][1] for t in range(1, 9))), "sink": max(0, max(sh[t][1] for t in range(1, 7))),
         "pulse": max(mv[t] for t in range(1, 7)) - min(mv[t] for t in range(7, 13))}
    nm, (x0, y0, w, h), moves = TEXW[case]
    d["texture"] = {}
    for t in TF:
        hh, ee = m.bands(c.y(t))
        dx, dy = sh[t] if moves else (0, 0)
        box = (x0 + dx, y0 + dy, w, h)
        d["texture"][str(t)] = {"hair": float(m.win(hh, box).mean() / m.win(ph, (x0, y0, w, h)).mean()),
                                "edge": float(m.win(ee, box).mean() / m.win(pe, (x0, y0, w, h)).mean()),
                                "hair_whole": float(hh.mean() / ph.mean()), "edge_whole": float(ee.mean() / pe.mean()), "box": list(box)}
    pm = float(ptv.mean())
    d["curve"] = [float(np.asarray(c.mm[t, :H]).mean() - pm) for t in range(n)]
    d["offset"] = {str(t): d["curve"][t] for t in BF if t < n}
    if case == "ex4":
        d["flicker"] = {"text": flick(c, m.TEXT), "leaves": flick(c, m.LEAVES)}
    d["sound"] = sound(c)
    r = json.load(open(c.rec))
    d["record"] = {k: r.get(k) for k in ("sampler", "request_env", "program_cache_misses", "sampler_log", "upscale_log", "warmup",
                                         "arm_renders_before_in_process", "noise_sha256", "weights", "num_inference_steps",
                                         "lowres_forwards", "refine_forwards")}
    d["rendered"] = time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(c.rec.stat().st_mtime - 8 * 3600))
    return d


def judge(cells):
    """RULE-8P3 (2) and (3) by numbers; the crops' part of line T is looked at apart."""
    v, dips = {"cells": {}}, 0
    for key, r in cells.items():
        if "missing" in r:
            v["cells"][key] = {"missing": True}
            continue
        a, b = r["LCM"], r["Euler"]
        c = {"D": [a["D"], b["D"]], "pulse": [a["pulse"], b["pulse"]], "lcm_dips": a["D"] >= 3}
        if c["lcm_dips"]:
            dips += 1
            if b["D"] < 3 and b["pulse"] < 3:
                c["H"] = "REMOVES"
            elif b["D"] >= 3 and (b["D"] <= a["D"] - 5 or b["D"] <= a["D"] / 2):
                c["H"] = "REDUCED, not removed"
            else:
                c["H"] = "NOT REMOVED"
            c["H_ok"] = c["H"] == "REMOVES"
        else:
            c["H_ok"] = b["D"] <= a["D"] + 1
            c["H"] = "NO WORSE (LCM does not dip)" if c["H_ok"] else "WORSE (LCM does not dip)"
        c["T"] = {}
        for band in ("hair", "edge"):
            q = [b["texture"][str(t)][band] / a["texture"][str(t)][band] for t in TF]
            c["T"][band] = {"ratio": q, "mean": float(np.mean(q)), "min": float(np.min(q))}
        c["T_ok"] = all(x["mean"] >= 0.90 and x["min"] >= 0.80 for x in c["T"].values())
        ea, eb = [abs(a["offset"][str(t)]) for t in BF], [abs(b["offset"][str(t)]) for t in BF]
        c["B"] = {"mean_abs": [float(np.mean(ea)), float(np.mean(eb))], "worst_excess": float(max(y - x for x, y in zip(ea, eb)))}
        c["B_ok"] = c["B"]["mean_abs"][1] <= c["B"]["mean_abs"][0] + 2.0 and c["B"]["worst_excess"] <= 4.0
        v["cells"][key] = c
    got = [c for c in v["cells"].values() if "missing" not in c]
    v["complete"] = len(got) == len(CELLS)
    v["head_void"] = bool(got) and dips == 0
    broken = [f"{k}: {x}" for k, c in v["cells"].items() if "missing" not in c
              for x, ok in (("H " + c["H"], c["H_ok"]), ("T numbers", c["T_ok"]), ("B", c["B_ok"])) if not ok]
    v["broken"] = broken
    if broken:
        v["by_numbers"] = "MISS"
    elif not v["complete"]:
        v["by_numbers"] = "UNDECIDED (a cell is missing)"
    else:
        v["by_numbers"] = "PASS by numbers, if the crops show no smear in Euler's panel that LCM's does not have" + (
            "; head part void: LCM dips in no cell" if v["head_void"] else "")
    return v


def do_rows(L):
    model, chain, _ = MODELS[L]
    cells, ys = {}, {}
    for key, case, seed, _ in CELLS:
        cl = {arm: Clip(L, case, tok, seed) for arm, tok in ARMS}
        if not all(c.there() for c in cl.values()):
            cells[key] = {"missing": [c.name for c in cl.values() if not c.there()]}
            continue
        cells[key] = {arm: one(c, case) for arm, c in cl.items()}
        a, b = cl["LCM"], cl["Euler"]
        ps, pc = [], []
        for t in range(min(len(a.mm), len(b.mm))):
            x, y = a.y(t), b.y(t)
            ps.append(10 * np.log10(219.0 ** 2 / max(float(((x - y) ** 2).mean()), 1e-9)))
            pc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
        cells[key]["pair"] = {"psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)), "psnr_f0": float(ps[0]),
                              "pcc_mean": float(np.mean(pc)), "pcc_min": float(np.min(pc))}
    v = judge(cells)
    st = HERE / f"{chain}.state"
    job = " ".join(re.findall(r"job\s+(\d+)", st.read_text())) if st.exists() else "?"
    (X / "rows").mkdir(parents=True, exist_ok=True)
    json.dump({"label": L, "model": model, "job": job, "commit": COMMIT, "cells": cells, "verdict": v},
              open(X / "rows" / f"rows-{L}.json", "w"), indent=1)
    when = sorted(r[a]["rendered"] for r in cells.values() if "missing" not in r for a, _ in ARMS)
    src = sorted({r[a]["source"] for r in cells.values() if "missing" not in r for a, _ in ARMS})
    print(f"== {model}: served two-pass start-picture recipe 8 small + 3 full, 10 s, 1344x768, 8 forwards; LCM (as served) | Euler, same noise ==")
    print(f"   blx04 job {job}, ltx-rt commit {COMMIT}, rendered {when[0] if when else '?'} to {when[-1][11:] if when else '?'}; measures on {', '.join(src) or '?'}")
    for key, case, seed, words in CELLS:
        r = cells[key]
        if "missing" in r:
            print(f"{key}  MISSING {' '.join(r['missing'])}")
            continue
        c = v["cells"][key]
        print(f"-- {key}: {words} --")
        for arm, _ in ARMS:
            d = r[arm]
            print(f"H {key} {arm:5s} dy f1-8 " + " ".join(f"{d['shift'][str(t)][1]:+d}" for t in range(1, 9))
                  + " | dx f1-8 " + " ".join(f"{d['shift'][str(t)][0]:+d}" for t in range(1, 9))
                  + f" | D {d['D']} px, sink {d['sink']} px, pulse {d['pulse']:+.1f} px | dy f9-12 "
                  + " ".join(f"{d['shift'][str(t)][1]:+d}" for t in range(9, 13)))
        print(f"H {key} line: {c['H']}")
        nm = TEXW[case][0]
        for arm, _ in ARMS:
            d = r[arm]["texture"]
            print(f"T {key} {arm:5s} {nm} window, share of the start picture's, f6 f12 f24: hair "
                  + " ".join(f"{d[str(t)]['hair']:.2f}" for t in TF) + " | edge " + " ".join(f"{d[str(t)]['edge']:.2f}" for t in TF)
                  + " | whole frame hair " + " ".join(f"{d[str(t)]['hair_whole']:.2f}" for t in TF)
                  + " edge " + " ".join(f"{d[str(t)]['edge_whole']:.2f}" for t in TF))
        print(f"T {key} Euler/LCM: hair " + " ".join(f"{x:.2f}" for x in c["T"]["hair"]["ratio"]) + f" (mean {c['T']['hair']['mean']:.2f})"
              + " | edge " + " ".join(f"{x:.2f}" for x in c["T"]["edge"]["ratio"]) + f" (mean {c['T']['edge']['mean']:.2f})"
              + f" | numbers {'hold' if c['T_ok'] else 'BROKEN'} (mean >= 0.90, no frame under 0.80)")
        for arm, _ in ARMS:
            d = r[arm]
            cv = d["curve"]
            lo = int(np.argmin(cv))
            print(f"B {key} {arm:5s} luma offset f0 f6 f8 f12 f24 f120: " + " ".join(f"{d['offset'][str(t)]:+.1f}" for t in BF)
                  + f" | curve: lowest {cv[lo]:+.1f} at frame {lo}, mean of all frames {float(np.mean(cv)):+.1f}, last frame {cv[-1]:+.1f}")
        print(f"B {key} line: mean |offset| LCM {c['B']['mean_abs'][0]:.1f}, Euler {c['B']['mean_abs'][1]:.1f}; worst frame Euler over LCM "
              f"{c['B']['worst_excess']:+.1f} | {'holds' if c['B_ok'] else 'BROKEN'} (mean <= LCM + 2.0, no frame over + 4.0)")
        if case == "ex4":
            print(f"i {key} still-pixel flicker (frames 24 to end): sign text LCM {r['LCM']['flicker']['text']:.3f} Euler {r['Euler']['flicker']['text']:.3f}"
                  f" | leaves LCM {r['LCM']['flicker']['leaves']:.3f} Euler {r['Euler']['flicker']['leaves']:.3f}")
        for arm, _ in ARMS:
            s = r[arm]["sound"]
            if s.get("missing"):
                print(f"i {key} {arm:5s} sound: none kept")
                continue
            lu = "no export yet" if "lufs" not in s else "not read" if s["lufs"] is None else f"{s['lufs']:.1f} LUFS"
            print(f"i {key} {arm:5s} sound: samples at full scale (|x| >= 0.999) {s['full_scale_samples']}, peak {s['peak']:.3f} "
                  f"({s['peak_dbfs']:.1f} dBFS), loudness {lu}, RMS {s['rms_dbfs']:.1f} dBFS, {s['seconds']:.2f} s, {s['channels']} ch")
        sl, se = r["LCM"]["sound"], r["Euler"]["sound"]
        if not sl.get("missing") and not se.get("missing"):
            nl, ne = sl["full_scale_samples"], se["full_scale_samples"]
            say = "Euler does not change it" if nl == ne else "Euler has fewer" if ne < nl else "Euler has more"
            print(f"i {key} sound, samples at full scale: LCM {nl}, Euler {ne} ({say}); peak LCM {sl['peak']:.3f}, Euler {se['peak']:.3f}")
        p = r["pair"]
        print(f"i {key} Euler against LCM, luma: PSNR mean {p['psnr_mean']:.2f} dB, min {p['psnr_min']:.2f}, frame 0 {p['psnr_f0']:.2f}; "
              f"PCC mean {p['pcc_mean']:.4f}, min {p['pcc_min']:.4f} (different samplers: not expected to match)")
        mi = r["Euler"]["record"]["program_cache_misses"]
        print(f"i {key} Euler request: program cache misses {json.dumps(mi)}; renders of this arm before it in the process "
              f"{r['Euler']['record']['arm_renders_before_in_process']}")
    print(f"VERDICT by numbers, {model}: {v['by_numbers']}" + (f" | broken: {'; '.join(v['broken'])}" if v["broken"] else ""))


def cells_of(L):
    out = []
    for key, case, seed, words in CELLS:
        cl = {arm: Clip(L, case, tok, seed) for arm, tok in ARMS}
        if all(c.there() for c in cl.values()):
            out.append((key, case, seed, words, cl))
    return out


def curve_png(rows, key, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=100)
    for arm, colour in (("LCM", "tab:red"), ("Euler", "tab:blue")):
        ax.plot(rows["cells"][key][arm]["curve"], color=colour, label=arm, linewidth=1.2)
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_xlabel("frame")
    ax.set_ylabel("mean Y minus the picture's (grey levels)")
    ax.set_title(f"{rows['model']}, {key}: whole-frame luma against the start picture", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def do_look(L):
    model, _, short = MODELS[L]
    for d in ("pairs", "crops"):
        (X / d).mkdir(parents=True, exist_ok=True)
    rows = json.load(open(X / "rows" / f"rows-{L}.json"))
    acc = f"scale=flags={m.ACC}"
    for key, case, seed, words, cl in cells_of(L):
        for c in cl.values():
            c.load()
        r = rows["cells"][key]
        _, srgb = m.picture(PIC / f"{case}-first.png")
        nm, (fx, fy, fw, fh), moves = TEXW[case]
        # the 2x crops of the fur or hair window: start picture | LCM | Euler, one PNG per frame
        for t in TF:
            tiles = [m.big(srgb[fy:fy + fh, fx:fx + fw], 2)]
            for arm, _ in ARMS:
                bx, by = r[arm]["texture"][str(t)]["box"][:2]
                tiles.append(m.big(cl[arm].rgb(t)[by:by + fh, bx:bx + fw], 2))
            lab = m.band(6 * fw, 22, [(0, "start picture"), (2 * fw, f"LCM (as served) f{t}"), (4 * fw, f"Euler f{t}")])
            cap = m.band(6 * fw, 18, [(0, f"{short} {key} {nm} window 2x, lossless frame {t}")], font=m.SMALL)
            m.save(np.concatenate([lab, np.concatenate(tiles, 1), cap], 0), X / "crops" / f"{short}-{key}-f{t}.png")
        # the head strip: start picture, then frames 0, 2, 4, 6, 8, 12; one row per sampler
        x0, y0, w, hh = HEADS[case]
        bx, by, bw, bh = max(0, x0 - 48), max(0, y0 - 48), w + 96, hh + 96
        fr = (0, 2, 4, 6, 8, 12)
        img = [m.band(bw * (len(fr) + 1), 22, [(0, "start picture")] + [(bw * (i + 1), f"frame {t}") for i, t in enumerate(fr)])]
        for arm, _ in ARMS:
            img.append(m.band(bw * (len(fr) + 1), 22, [(0, f"{short} {key} {arm}" + (" (as served)" if arm == "LCM" else ""))]))
            row = np.concatenate([srgb[by:by + bh, bx:bx + bw]] + [cl[arm].rgb(t)[by:by + bh, bx:bx + bw] for t in fr], 1).copy()
            row[y0 - by, :, :] = (255, 255, 0)  # the head window's top edge in frame 0, as a level line
            img.append(row)
        m.save(np.concatenate(img, 0), X / "crops" / f"{short}-{key}-head.png")
        curve_png(rows, key, X / "crops" / f"{short}-{key}-luma.png")
        # the playable pair and its difference video, from the exports (the served export recipe)
        if not all(c.mp4.exists() for c in cl.values()):
            print(f"{key}: an export is missing, no pair")
            continue
        col = {arm: m.decode(c.mp4, "rgb24", vf=acc) for arm, c in cl.items()}
        n = min(len(col["LCM"]), len(col["Euler"]))
        lab = m.band(1344, 22, [(0, f"{short} {key}: 8+3 LCM (as served)"), (672, f"{short} {key}: 8+3 Euler")])
        m.encode((np.concatenate([lab, np.concatenate([m.half(col["LCM"][t]), m.half(col["Euler"][t])], 1)], 0) for t in range(n)),
                 1344, 406, X / "pairs" / f"{short}-{key}-pair.mp4")
        w601 = np.array([0.299, 0.587, 0.114], np.float32)
        lab = m.band(1344, 22, [(0, f"{short} {key}: LCM, colour"), (672, "|LCM - Euler| x 4, luma")])
        m.encode((np.concatenate([lab, np.concatenate([m.half(col["LCM"][t]), m.half(m.grey3(np.abs(
            col["LCM"][t].astype(np.float32) @ w601 - col["Euler"][t].astype(np.float32) @ w601) * 4))], 1)], 0) for t in range(n)),
            1344, 406, X / "pairs" / f"{short}-{key}-diff.mp4")
        hx, hy, hw, hh2 = bx, by, bw, bh
        lab = m.band(4 * hw, 22, [(0, f"{short} {key} head 2x, first 36 frames at 6 fps: LCM"), (2 * hw, "Euler")])
        m.encode((np.concatenate([lab, np.concatenate([m.big(col["LCM"][t, hy:hy + hh2, hx:hx + hw], 2),
                                                       m.big(col["Euler"][t, hy:hy + hh2, hx:hx + hw], 2)], 1)], 0)
                  for t in range(min(36, n))), 4 * hw, 2 * hh2 + 22, X / "pairs" / f"{short}-{key}-head.mp4", fps=6)
        print(f"{key}: crops, strip, curve, pair, difference and head videos written ({n} frames)")
        del col


def do_vbench():  # the added VBench row (RULE-8P3.txt: for information, a miss is reported, never dropped)
    dims = [("subject_consistency", 0.005), ("background_consistency", 0.005), ("imaging_quality", 0.010),
            ("motion_smoothness", 0.005), ("dynamic_degree", None)]
    out = ["== VBench on the served exports, LCM | Euler (for information: RULE-8P3.txt keeps it out of the verdict) ==",
           "Scored through harness/bin/fasth3-score, five dimensions, one clip per cell and sampler. 'lower' marks an Euler",
           "figure under LCM's by more than arm S's E11 margin (0.005; 0.010 for imaging_quality; set in RULE-EULER.txt, not",
           "measured). dynamic_degree is 0 or 1 per clip (whether the clip moves at all) and carries no margin."]
    low, miss = [], []
    for L in MODELS:
        out.append(f"{MODELS[L][0]}:")
        mean = {d: [[], []] for d, _ in dims}
        for cid, case, seed, label in CELLS:
            v = []
            for _, arm in ARMS:
                f = X / "rows" / "vb" / f"{L}-{case}s-10-f8-{arm}-s{seed}.log"
                ln = [x for x in (f.read_text().splitlines() if f.exists() else []) if x.startswith("VB ")]
                v.append(json.loads(ln[-1][3:]) if ln else None)
            if None in v:
                miss.append(f"{L} {cid}")
                out.append(f"  {label}: not scored")
                continue
            parts = []
            for d, mg in dims:
                a, b = v[0].get(d), v[1].get(d)
                if a is None or b is None:
                    parts.append(f"{d} not scored")
                    continue
                mean[d][0].append(a), mean[d][1].append(b)
                tag = ""
                if mg is not None and b < a - mg:
                    tag = " lower"
                    low.append(f"{MODELS[L][2]} {cid} {d} {b - a:+.4f}")
                parts.append(f"{d} {a:.4f} | {b:.4f} ({b - a:+.4f}{tag})" if mg is not None else f"{d} {a:.0f} | {b:.0f}")
            out.append(f"  {label}: " + "; ".join(parts))
        parts = []
        for d, mg in dims:
            if mean[d][0] and mg is not None:
                a, b = np.mean(mean[d][0]), np.mean(mean[d][1])
                parts.append(f"{d} {a:.4f} | {b:.4f} ({b - a:+.4f}{' lower' if b < a - mg else ''})")
        out.append(f"  mean of {len(mean[dims[0][0]][0])} cells: " + "; ".join(parts))
    out.append("VBench row: " + ("Euler lower than LCM by more than the margin on: " + ", ".join(low) + "." if low else
                                 "no Euler figure is under LCM's by more than the margin.")
               + (" Not scored: " + ", ".join(miss) + "." if miss else ""))
    tmp = X / "rows" / "vbench.tmp"
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(X / "rows" / "vbench.txt")
    print("\n".join(out[4:]))


def do_table():
    out = ["TABLE-8P3: the served two-pass start-picture recipe (8 small + 3 full), LCM step (as served) against the Euler step",
           "Task 1280, order of user message id 2955. Rule: RULE-8P3.txt beside this file (sha256 in RULE-8P3.sha256), written",
           "before any 8+3 Euler clip existed. Box blx04 (g15blx04) through its broker.", *HEADLINE,
           "Arms differ in one request key only: MINIMAX_H3_SAMPLER=lcm | euler; same seed and noise per cell.",
           "Row letters: H head shift (px, dy > 0 is down), T texture, B brightness, i for information (never part of the verdict).",
           "No seconds are reported for this pair. Only start-picture jobs were rendered: text jobs are not tested.",
           "No per-pass sampler switch exists in the tree (only MINIMAX_H3_SAMPLER, policy.py:311-322): the mixed clip",
           "(LCM small pass, Euler full pass) was not rendered; it needs a code change.", ""]
    for L in MODELS:
        f = X / "rows" / f"rows-{L}.txt"
        out += [f.read_text().rstrip() if f.exists() and f.stat().st_size else f"== {MODELS[L][0]}: not read yet ==", ""]
    for f in ("look-eros.txt", "look-mystic.txt", "vbench.txt"):
        if (X / "rows" / f).exists():
            out += [(X / "rows" / f).read_text().rstrip(), ""]
    tmp = X / "TABLE-8P3.tmp"
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(X / "TABLE-8P3.txt")
    print(f"TABLE-8P3.txt: {len(out)} lines")


def do_page():
    e = html.escape
    h = ["<!doctype html><meta charset=utf-8><title>8+3 start-picture recipe: LCM against Euler</title>",
         "<style>body{font:14px sans-serif;margin:16px;max-width:1400px}video,img{max-width:100%;display:block;margin:4px 0}"
         "pre{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:12px}h2{margin-top:32px}</style>",
         "<h1>Served two-pass start-picture recipe (8 small + 3 full): LCM step (as served) against the Euler step</h1>",
         f"<p>Task 1280, order of user message id 2955. Box blx04 (g15blx04) through its broker. {html.escape(' '.join(HEADLINE))} "
         "10 s (243 frames), 1344x768, 8 forwards, same noise per cell; the arms differ only in MINIMAX_H3_SAMPLER. "
         "Rule: <a href=RULE-8P3.txt>RULE-8P3.txt</a>, written before any clip. Table: <a href=TABLE-8P3.txt>TABLE-8P3.txt</a>. "
         "Measures are on the lossless frames; the videos are the served export recipe (x264 veryfast crf 17, no sharpen). "
         "No seconds are reported. Only start-picture jobs were rendered.</p>"]
    for L, (model, _, short) in MODELS.items():
        rf = X / "rows" / f"rows-{L}.json"
        if not rf.exists():
            h.append(f"<h2>{e(model)}</h2><p>Not read yet.</p>")
            continue
        rows = json.load(open(rf))
        when = sorted(r[a]["rendered"] for r in rows["cells"].values() if "missing" not in r for a, _ in ARMS)
        h.append(f"<h2>{e(model)}</h2><p>blx04 job {e(rows['job'])}, rendered {e(when[0]) if when else '?'}, commit {COMMIT}. "
                 f"Verdict by numbers: {e(rows['verdict']['by_numbers'])}.</p>")
        lf = X / "rows" / f"look-{short}.txt"
        if lf.exists():
            h.append(f"<pre>{e(lf.read_text())}</pre>")
        for key, case, seed, words in CELLS:
            if "missing" in rows["cells"].get(key, {"missing": 1}):
                h.append(f"<h3>{e(words)}</h3><p>Missing.</p>")
                continue
            h.append(f"<h3>{e(short)} {e(words)}</h3>")
            p = f"pairs/{short}-{key}"
            if (X / f"{p}-pair.mp4").exists():
                h.append(f"<p>Colour: LCM (as served) left, Euler right.</p><video controls loop muted src={p}-pair.mp4></video>"
                         f"<p>Difference video under it: LCM colour left, |LCM - Euler| x 4 (luma) right.</p><video controls loop muted src={p}-diff.mp4></video>"
                         f"<p>Head at 2x, first 36 frames at 6 fps.</p><video controls loop muted src={p}-head.mp4></video>")
            h.append("<p>Single clips with their sound: " + " ".join(
                f"<a href=clips/{L}-{case}s-10-f8-{tok}-s{seed}.mp4>{arm}</a>" for arm, tok in ARMS) + "</p>")
            c = f"crops/{short}-{key}"
            h.append(f"<p>Head strip (yellow line: top of the head window in frame 0).</p><img src={c}-head.png>")
            for t in TF:
                h.append(f"<p>{TEXW[case][0].capitalize()} window at 2x, frame {t}: start picture | LCM | Euler.</p><img src={c}-f{t}.png>")
            h.append(f"<p>Mean luma curve against the start picture.</p><img src={c}-luma.png>")
        tf = X / "rows" / f"rows-{L}.txt"
        if tf.exists():
            h.append(f"<pre>{e(tf.read_text())}</pre>")
    vf = X / "rows" / "vbench.txt"
    if vf.exists():
        h.append(f"<h2>VBench, LCM | Euler (added row, for information)</h2><pre>{e(vf.read_text())}</pre>")
    tmp = X / "index.tmp"
    tmp.write_text("\n".join(h) + "\n")
    tmp.replace(X / "index.html")
    print("index.html written")


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("rows", "look"):
        assert sys.argv[2] in MODELS, sys.argv[2]
        {"rows": do_rows, "look": do_look}[what](sys.argv[2])
    else:
        {"table": do_table, "page": do_page, "vbench": do_vbench}[what]()
