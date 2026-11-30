#!/usr/bin/env python
"""t1048 QKV confirm (CONFIRM-RULE.txt; the coordinator's update of 11:25 PST 11-30): MINIMAX_H3_QKV_MM_FIDELITY=hifi4
alone against the served-math control from the same noise, in the cells turbo8-sol-qkv (12 clips), mystic025-8-dense-qkv
(16 clips) and the add-on turbo6-sol-qkv (the Turbo jobs' room). The rule is read from CONFIRM-RULE.txt, never from here.
  confirm1048.py score   measure the clips, first pass, write qkv-confirm/{CONFIRM.txt,confirm.json,index.html}, a ROWS: line
  confirm1048.py pairs   side-by-sides (control left, arm right), bg-pairs.txt, vbench.list
  confirm1048.py page    the table again (with background and VBench rows once they exist)
A dry run on the split's clips: T1048_CONFIRM_DEST=<dir> T1048_CONFIRM_FAKE=1."""
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("post1048", HERE / "post1048.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
OUT = P.DATA / "out"
DEST = Path(os.environ.get("T1048_CONFIRM_DEST", P.DEST / "qkv-confirm"))
FAKE = bool(os.environ.get("T1048_CONFIRM_FAKE"))
CASES = "4123"
CELLS = {
    "turbo8-sol-qkv": dict(file="10Eros-Max v1.0 Turbo", forwards=8, seeds=(42, 43, 44), attention="Sol (3 dense forwards, then 5 sparse)",
                           src=("turbo-cq_{}", "turbo-euler-cq{}-sol"), dense="clips/turbo-euler-served-dense-c{}-s{}.mp4",
                           earlier={"base": ("", "turbo-euler-served-sol"), "qkv": ("exact-split", "turbo-euler-split_qkv-sol")}),
    "mystic025-8-dense-qkv": dict(file="Mystic 0.25", forwards=8, seeds=(42, 43, 44, 45), attention="dense (all 8 forwards dense, H3_SOL_DENSE_JOB=1)",
                                  src=("mystic-cq_{}", "mystic-euler-cq{}-dense"), dense=None, earlier={"base": ("", "mystic-euler-served-dense")}),
    "turbo6-sol-qkv": dict(file="10Eros-Max v1.0 Turbo", forwards=6, seeds=(42, 43, 44), attention="Sol (3 dense forwards, then 3 sparse)",
                           src=("turbo-cq_{}", "turbo-euler-cq{}-sol6"), dense="turbo6-sol/clips/turbo6-euler-served-dense-c{}-s{}.mp4",
                           earlier={"base": ("turbo6-sol", "turbo6-euler-served-sol")}, addon=True),
}
if FAKE:  # stand-ins: the switch table's and the split's clips (4 a cell), to try the code before the confirm clips exist
    CELLS["turbo8-sol-qkv"]["fake"] = {"base": ("turbo-served", "turbo-euler-served-sol"), "qkv": ("turbo-split_qkv", "turbo-euler-split_qkv-sol")}
    CELLS["mystic025-8-dense-qkv"]["fake"] = {"base": ("mystic-served", "mystic-euler-served-dense"), "qkv": ("mystic-subset", "mystic-euler-subset-dense")}
    CELLS["turbo6-sol-qkv"]["fake"] = {"base": ("none", "none"), "qkv": ("none", "none")}
PARTS = {"base": "served math (control)", "qkv": "QKV hifi4 alone"}
TKEYS = ("render_s", "export_s", "dense_forward_s", "sparse_forward_s", "forwards_s", "setup_s", "step_jitter_s", "denoise_other_s", "encoder_s",
         "audio_s", "vae_s", "other_sections_s", "residue_s")
RULED = ("shimmer_p90", "spike_height")
DIMS = "subject_consistency,background_consistency,imaging_quality"
FFMPEG, FFPROBE, FONT = "/usr/bin/ffmpeg", "/usr/bin/ffprobe", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def save(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".part")
    t.write_text(text)
    t.rename(p)


def keys(cell):
    return [(c, s) for s in CELLS[cell]["seeds"] for c in CASES]  # the render order


def arm(cell, part):
    """(case, seed) -> the clip of one arm of a cell; 'first' marks the first clip its block rendered (left out of the seconds)."""
    C = CELLS[cell]
    label, prefix = C["fake"][part] if FAKE else (C["src"][0].format(part), C["src"][1].format(part))
    d = OUT / f"{P.SHA}-{label}"
    out, seen = {}, False
    for r in P.rows(d / "results.jsonl"):
        if "error" in r or r.get("warm_up") or not r["name"].startswith(prefix + "-c"):
            continue
        k = (str(r["case"]), int(r["seed"]))
        if k in keys(cell) and (d / f"{r['name']}.mp4").exists():
            out[k] = {"name": r["name"], "path": str(d / f"{r['name']}.mp4"), "t": P.timing(r), "first": not seen, "noise": r.get("noise_sha256"),
                      "env": r.get("math_env"), "job": r.get("job"), "load1": (r.get("host") or {}).get("load1")}
        seen = True
    return out


def chili_clips():
    return {(c, s): {"name": f"chili-c{c}-s{s}", "path": str(P.TOOLS / "ref" / f"chili-slo-ex{c}-t2v-10s_{s}.mp4")} for c in CASES for s in (42, 43)}


def measure(arms):
    have = {}
    for d in (P.DEST, P.DEST / "exact-split", P.DEST / "turbo6-sol", DEST):
        have.update({r["name"]: r for r in P.rows(d / "shimmer.jsonl")})
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    todo = [c for c in chili_clips().values() if c["name"] not in have and Path(c["path"]).exists()]
    for a in arms.values():
        for c in a.values():
            dst = DEST / "clips" / f"{c['name']}.mp4"
            if not dst.exists():
                shutil.copy2(c["path"], dst.with_suffix(".part"))
                dst.with_suffix(".part").rename(dst)
            if c["name"] not in have:
                todo.append(c)
    if todo:
        m1, m2 = P.tool("shimmer.py"), P.tool("shimser.py")

        def one(c):
            a, b = m1.measure(c["path"]), m2.measure(c["path"])
            rec = {"name": c["name"], "clip": c["path"], "group": "t1048-confirm", **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **P.spike(b["sh"]), "encode": P.encode(c["path"]), "measured": P.now()}
            return rec, {"name": c["name"], "sh": b["sh"], "ns": b.get("ns")}

        with ThreadPoolExecutor(4) as pool:
            for rec, series in pool.map(one, todo):
                with (DEST / "shimser.jsonl").open("a") as f:
                    f.write(json.dumps(series) + "\n")
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], P.now(), flush=True)
    return have


def gray(path, w, h):
    p = subprocess.Popen([FFMPEG, "-loglevel", "error", "-threads", "2", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    n = w * h
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).astype(np.float64)
    p.stdout.close()
    p.wait()


def sound(path):
    """The track decoded on its own channels and rate (no -ac, no -ar): samples (s16, interleaved), channels, rate."""
    q = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate", "-of", "json", path], capture_output=True, text=True)
    s = (json.loads(q.stdout or "{}").get("streams") or [None])[0]
    if not s:
        return None, None, None
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", path, "-vn", "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], "<i2"), int(s["channels"]), int(s["sample_rate"])


def first_pass(ctl, armc):
    """Arm against control: PSNR and PCC of the luma frames, cosine of the sound, clipped samples of each track."""
    e = P.encode(ctl["path"])
    w, h = int(e["width"]), int(e["height"])
    sx = sy = sxx = syy = sxy = se = 0.0
    n = frames = 0
    worst = None
    for a, b in zip(gray(ctl["path"], w, h), gray(armc["path"], w, h)):
        d = float(((a - b) ** 2).sum())
        se += d
        sx, sy, sxx, syy, sxy = sx + a.sum(), sy + b.sum(), sxx + (a * a).sum(), syy + (b * b).sum(), sxy + (a * b).sum()
        n += a.size
        frames += 1
        f = 10 * math.log10(255.0 ** 2 / max(d / a.size, 1e-12))
        worst = f if worst is None else min(worst, f)
    out = {"name": armc["name"], "control": ctl["name"], "frames": frames, "psnr_db": None, "psnr_min_frame_db": None, "pcc": None}
    if n:
        cov, vx, vy = sxy / n - sx / n * sy / n, sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        out.update(psnr_db=round(10 * math.log10(255.0 ** 2 / max(se / n, 1e-12)), 2), psnr_min_frame_db=round(worst, 2),
                   pcc=round(cov / math.sqrt(vx * vy), 4) if vx > 0 and vy > 0 else None)
    xa, ca, ra = sound(ctl["path"])
    xb, cb, rb = sound(armc["path"])
    out.update(audio={"control": None if xa is None else {"channels": ca, "rate": ra, "samples": int(xa.size), "clipped": int((np.abs(xa.astype(np.int32)) >= 32767).sum())},
                      "arm": None if xb is None else {"channels": cb, "rate": rb, "samples": int(xb.size), "clipped": int((np.abs(xb.astype(np.int32)) >= 32767).sum())}},
               audio_cosine=None)
    if xa is not None and xb is not None and (ca, ra) == (cb, rb):
        m = min(xa.size, xb.size)
        fa, fb = xa[:m].astype(np.float64), xb[:m].astype(np.float64)
        den = math.sqrt(float((fa * fa).sum()) * float((fb * fb).sum()))
        out["audio_cosine"] = round(float((fa * fb).sum()) / den, 4) if den > 0 else None
    return out


def first_passes(cells):
    have = {r["name"]: r for r in P.rows(DEST / "firstpass.jsonl")}
    todo = [(c["base"][k], c["qkv"][k]) for c in cells.values() for k in c["qkv"] if k in c["base"] and c["qkv"][k]["name"] not in have]
    with ThreadPoolExecutor(2) as pool:
        for rec in pool.map(lambda p: first_pass(*p), todo):
            with (DEST / "firstpass.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            have[rec["name"]] = rec
            print("first pass", rec["name"], rec["psnr_db"], rec["pcc"], rec["audio_cosine"], P.now(), flush=True)
    return have


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def spread(recs, cell, key):
    """CONFIRM-RULE.txt: per case the mean absolute difference over all pairs of seeds, then the mean over the 4 cases."""
    per = []
    for c in CASES:
        xs = [recs[(c, s)][key] for s in CELLS[cell]["seeds"] if (c, s) in recs and recs[(c, s)].get(key) is not None]
        if len(xs) < 2:
            return None
        per.append(float(np.mean([abs(a - b) for a, b in combinations(xs, 2)])))
    return float(np.mean(per))


def judge(ctl, armr, N, key, total):
    pairs = [k for k in ctl if k in armr and ctl[k].get(key) is not None and armr[k].get(key) is not None]
    n = len(pairs)
    if not n:
        return None
    a, b = mean(armr[k][key] for k in pairs), mean(ctl[k][key] for k in pairs)
    lower, higher = sum(armr[k][key] < ctl[k][key] for k in pairs), sum(armr[k][key] > ctl[k][key] for k in pairs)
    out = {"arm": a, "control": b, "gain": b - a, "gain_pct_of_N": 100 * (b - a) / N if N else None, "pct": 100 * (a - b) / b if b else None,
           "lower": lower, "higher": higher, "n": n, "N": N, "need": math.ceil(0.75 * n), "consistent_small": False}
    if n < 12 or N is None:
        out["verdict"] = f"first look ({n} of {total} pairs)"
    elif b - a > N and lower >= out["need"]:
        out["verdict"] = "lowers it beyond the seed spread"
    elif a - b > N and higher >= out["need"]:
        out["verdict"] = "worse"
    else:
        out["verdict"] = "no change (inside the seed spread)"
        out["consistent_small"] = lower >= int(n * 10 / 12 + 0.5)
    return out


def secs(a):
    ts = [c["t"] for c in a.values() if not c["first"]]
    if not ts:
        return None
    t = {k: P.med([x[k] for x in ts]) for k in TKEYS}
    t.update(timed=len(ts), left_out=[c["name"] for c in a.values() if c["first"]], dense_forwards=ts[0]["dense_forwards"], sparse_forwards=ts[0]["sparse_forwards"],
             clip_s=P.med([x["render_s"] + (x["export_s"] or 0.0) for x in ts]), load1=P.med([c["load1"] for c in a.values() if not c["first"]], 1))
    t["over_target_s"] = round(t["clip_s"] - P.TARGET_S, 3)
    parts = sum(t[k] or 0.0 for k in TKEYS if k not in ("render_s", "export_s", "dense_forward_s", "sparse_forward_s"))
    t["medians_gap_s"] = round(t["render_s"] - parts, 3)  # the parts add up per clip; their medians need not
    return t


def background():
    out = {}
    for r in P.rows(DEST / "bg-rows.jsonl"):
        if not r.get("valid", True) or r.get("ratio_own") is None:
            out[r["label"]] = None
        else:
            out[r["label"]] = bool(r["ratio_own"] - 1 > 0.5 or r["arm"]["static_frac"] < 0.7 * r["dense"]["static_frac"])
    return out


def bg_count(bg, labels):
    o = [bg[x] for x in labels if x in bg]
    return {"n": len(o), "of": len(labels), "outside": sum(x is True for x in o), "not_valid": sum(x is None for x in o)} if o else None


def vbench(names):
    got = {}
    for n in names:
        p = DEST / "vb" / f"{n}.log"
        if p.exists():
            for line in p.read_text(errors="replace").splitlines():
                if line.startswith("VB "):
                    got[n] = json.loads(line[3:])
    out = {"n": len(got), "of": len(names)}
    for dim in DIMS.split(","):
        xs = [v[dim] for v in got.values() if isinstance(v.get(dim), (int, float))]
        out[dim] = round(sum(xs) / len(xs), 4) if xs else None
    return out


def dense_ref(cell, k):
    C = CELLS[cell]
    p = P.DEST / C["dense"].format(*k) if C["dense"] else None
    return p if p and p.exists() else None


def bg_plan(cell, base, armc):
    """bg-pairs lines (label, dense, arm) and the label lists the table reads (CONFIRM-RULE.txt, Background)."""
    lines, vs_dense, ctl_vs_dense, vs_own = [], [], [], []
    for k, c in armc.items():
        a = DEST / "clips" / f"{c['name']}.mp4"
        if CELLS[cell]["dense"] is None:  # Mystic: the control is the dense clip
            if k in base:
                lines.append((c["name"], DEST / "clips" / f"{base[k]['name']}.mp4", a))
                vs_dense.append(c["name"])
        elif dense_ref(cell, k):
            lines.append((c["name"], dense_ref(cell, k), a))
            vs_dense.append(c["name"])
            if k in base:
                lines.append(("ctl__" + base[k]["name"], dense_ref(cell, k), DEST / "clips" / f"{base[k]['name']}.mp4"))
                ctl_vs_dense.append("ctl__" + base[k]["name"])
        elif k in base:
            lines.append(("own__" + c["name"], DEST / "clips" / f"{base[k]['name']}.mp4", a))
            vs_own.append("own__" + c["name"])
    return lines, vs_dense, ctl_vs_dense, vs_own


def build(have, fp, arms):
    bg = background()
    chili = {k: have[c["name"]] for k, c in chili_clips().items() if c["name"] in have}
    j = {"made": P.now(), "export": P.EXPORT, "rule": "RULE.txt (CONFIRM-RULE.txt, written 11:34 PST 11-30 before any confirm clip was rendered); RULES.txt and SPLIT-RULE.txt unchanged",
         "chili": {"n": len(chili), **{k: mean(r.get(k) for r in chili.values()) for k in (*RULED, "detail")}}, "cells": {}}
    for cell, C in CELLS.items():
        base, armc = arms[cell]["base"], arms[cell]["qkv"]
        total = len(keys(cell))
        ctl = {k: have[c["name"]] for k, c in base.items() if c["name"] in have}
        ar = {k: have[c["name"]] for k, c in armc.items() if c["name"] in have}
        pairs = [k for k in keys(cell) if k in ctl and k in ar]
        r = {"file": C["file"], "forwards": C["forwards"], "attention": C["attention"], "addon": bool(C.get("addon")), "export": P.EXPORT, "planned": total,
             "control_clips": len(ctl), "arm_clips": len(ar), "pairs": len(pairs), "arm_env": next((c["env"] for c in armc.values() if c.get("env")), None),
             "jobs": {p: sorted({str(c["job"]) for c in arms[cell][p].values() if c.get("job")}) for p in PARTS},
             "missing": [f"{p} c{k[0]} s{k[1]}" for p, a in (("control", base), ("QKV", armc)) for k in keys(cell) if k not in a]}
        if not pairs:
            r["state"] = "not rendered" if not ctl and not ar else "first look (no pair on disk)"
            j["cells"][cell] = r
            continue
        N = {k: spread(ctl, cell, k) for k in (*RULED, "detail")}
        r["N"] = N
        for k in RULED:
            r[f"vs_{k}"] = judge(ctl, ar, N[k], k, total)
        v = r["vs_shimmer_p90"]
        r["state"] = "done" if len(pairs) == total else v["verdict"] if len(pairs) < 12 else f"done on {len(pairs)} of {total} pairs"
        r["verdict"] = v["verdict"]
        r["passes"] = v["verdict"] == "lowers it beyond the seed spread"
        r["control"] = {k: mean(x.get(k) for x in ctl.values()) for k in (*RULED, "shimmer", "detail")}
        r["arm"] = {k: mean(x.get(k) for x in ar.values()) for k in (*RULED, "shimmer", "detail")}
        dc, da = mean(ctl[k]["detail"] for k in pairs), mean(ar[k]["detail"] for k in pairs)
        r["detail_pct"] = 100 * (da - dc) / dc if dc else None
        r["softer"] = bool(dc and da < 0.95 * dc)
        r["at_chili"] = bool(len(chili) == 8 and all(N[k] is not None and r["arm"][k] - j["chili"][k] <= N[k] for k in RULED))
        r["control_at_chili"] = bool(len(chili) == 8 and all(N[k] is not None and r["control"][k] - j["chili"][k] <= N[k] for k in RULED))
        r["times"] = {"control": secs(base), "arm": secs(armc)}
        tc, ta = r["times"]["control"], r["times"]["arm"]
        r["added_s"] = round(ta["clip_s"] - tc["clip_s"], 3) if tc and ta else None
        r["noise_equal"] = sum(base[k]["noise"] == armc[k]["noise"] and base[k]["noise"] is not None for k in pairs)
        f = [fp[armc[k]["name"]] for k in pairs if armc[k]["name"] in fp]
        if f:
            au = [x["audio"] for x in f if x.get("audio") and x["audio"]["control"] and x["audio"]["arm"]]
            r["first_pass"] = {"n": len(f), **{f"{k}_{s}": fn([x[k] for x in f if x.get(k) is not None] or [float("nan")]) for k in ("psnr_db", "pcc", "audio_cosine")
                                                for s, fn in (("mean", lambda xs: round(float(np.mean(xs)), 4)), ("min", lambda xs: round(float(np.min(xs)), 4)))},
                               "audio_tracks": sorted({(a[s]["channels"], a[s]["rate"]) for a in au for s in ("control", "arm")}),
                               "clipped": {s: {"samples": sum(a[s]["clipped"] for a in au), "clips_with_any": sum(a[s]["clipped"] > 0 for a in au), "of": len(au),
                                               "share_ppm": round(1e6 * sum(a[s]["clipped"] for a in au) / max(1, sum(a[s]["samples"] for a in au)), 1)} for s in ("control", "arm")}}
        # run-to-run: the clips rendered before from the same noise
        r["run_to_run"] = {}
        for p, (sub, prefix) in C["earlier"].items():
            now_ = {k: have[c["name"]] for k, c in arms[cell][p].items() if c["name"] in have}
            d = {m: [abs(now_[k][m] - have[f"{prefix}-c{k[0]}-s{k[1]}"][m]) for k in now_ if f"{prefix}-c{k[0]}-s{k[1]}" in have] for m in RULED}
            if d["shimmer_p90"]:
                r["run_to_run"][p] = {"n": len(d["shimmer_p90"]), "earlier": prefix, **{m: round(float(np.mean(d[m])), 4) for m in RULED},
                                      **{m + "_max": round(float(np.max(d[m])), 4) for m in RULED}}
        _, vs_dense, ctl_vs_dense, vs_own = bg_plan(cell, base, armc)
        r["bg"] = {"arm_vs_dense": bg_count(bg, vs_dense), "control_vs_dense": bg_count(bg, ctl_vs_dense), "arm_vs_own_control": bg_count(bg, vs_own)}
        r["bg_outside"] = bool(r["bg"]["arm_vs_dense"] and r["bg"]["arm_vs_dense"]["outside"])
        r["vbench"] = {"control": vbench([c["name"] for c in base.values()]), "arm": vbench([c["name"] for c in armc.values()])}
        r["per_clip"] = [{"case": k[0], "seed": k[1], "control": base[k]["name"], "arm": armc[k]["name"],
                          **{f"{m}_{s}": x[k].get(m) for m in RULED for s, x in (("control", ctl), ("arm", ar))}} for k in pairs]
        j["cells"][cell] = r
    return j


def f4(x):
    return "-" if x is None else f"{x:.4f}"


def recon(t):
    sp = "" if t["sparse_forward_s"] is None else f" + {t['sparse_forwards']} x {t['sparse_forward_s']}"
    return (f"{t['dense_forwards']} x {t['dense_forward_s']}{sp} = {t['forwards_s']} s forwards, set-up {t['setup_s']}, jitter {t['step_jitter_s']}, "
            f"other denoise {t['denoise_other_s']}, encoder {t['encoder_s']}, audio {t['audio_s']}, VAE {t['vae_s']}, other {t['other_sections_s']}, "
            f"residue {t['residue_s']} = render {t['render_s']} (difference of the medians {t['medians_gap_s']}), export {t['export_s']}; host load1 {t['load1']}")


def vtext(v, what):
    if not v:
        return f"{what}: no pair"
    s = f"{what}: {v['verdict']}: control {f4(v['control'])} -> QKV {f4(v['arm'])}, gain {v['gain']:+.4f}"
    if v["N"]:
        s += f" = {v['gain_pct_of_N']:.0f}% of N ({f4(v['N'])})"
    s += f", lower in {v['lower']} of {v['n']} pairs (the rule asks {v['need']})"
    return s + (", consistent but small" if v["consistent_small"] else "")


def cell_text(cell, r, chili):
    head = f"{cell}{' (add-on)' if r['addon'] else ''} | {r['file']}, {r['forwards']} forwards, Euler | attention: {r['attention']} | {r['state']}"
    if "verdict" not in r:
        return [head] + (["  missing: " + ", ".join(r["missing"])] if r["missing"] and r["state"] != "not rendered" else [])
    L = [head]
    for p, lab, who in (("control", "served math (control)", "control"), ("arm", "QKV hifi4 alone     ", "arm")):
        t = r["times"][p]
        s = f"  {lab} | worst tenth {f4(r[who]['shimmer_p90'])} | spike height {f4(r[who]['spike_height'])} | clips {r[p + '_clips']}"
        if t:
            s += f" | {t['clip_s']:.2f} s a clip" + (f" ({r['added_s']:+.2f} s)" if p == "arm" and r["added_s"] is not None else "") + f" | {t['over_target_s']:.1f} s over 3.7 s (median of {t['timed']} clips)"
        L.append(s)
    L.append("  " + vtext(r["vs_shimmer_p90"], "Worst tenth") + ".")
    L.append("  " + vtext(r["vs_spike_height"], "Spike height") + ".")
    L.append(f"  Seed spread N of the control: {f4(r['N']['shimmer_p90'])} / {f4(r['N']['spike_height'])}. Chili ({chili['n']} clips): {f4(chili['shimmer_p90'])} / {f4(chili['spike_height'])}; "
             f"at Chili's level: control {'yes' if r['control_at_chili'] else 'no'}, QKV {'yes' if r['at_chili'] else 'no'}. Detail {r['detail_pct']:+.1f}%{' SOFTER' if r['softer'] else ''}. "
             f"Same starting noise in {r['noise_equal']} of {r['pairs']} pairs. Switch read by the model: {json.dumps(r['arm_env']) if r['arm_env'] else 'not recorded'}. Jobs: control {', '.join(r['jobs']['base']) or '-'}, QKV {', '.join(r['jobs']['qkv']) or '-'}.")
    f = r.get("first_pass")
    if f:
        c = f["clipped"]
        tr = ", ".join(f"{a} channels at {b} Hz" for a, b in f["audio_tracks"])
        L.append(f"  First pass, QKV against control ({f['n']} pairs; different math from step 1 on, so the pictures drift apart): PSNR {f['psnr_db_mean']:.1f} dB (lowest {f['psnr_db_min']:.1f}), "
                 f"PCC {f['pcc_mean']:.3f} (lowest {f['pcc_min']:.3f}), sound cosine {f['audio_cosine_mean']:.3f} (lowest {f['audio_cosine_min']:.3f}). Clipped samples on the track's own channels and rate ({tr}): "
                 f"control {c['control']['samples']} ({c['control']['share_ppm']} per million, in {c['control']['clips_with_any']} of {c['control']['of']} clips), "
                 f"QKV {c['arm']['samples']} ({c['arm']['share_ppm']} per million, in {c['arm']['clips_with_any']} of {c['arm']['of']} clips).")
    for p, x in r["run_to_run"].items():
        L.append(f"  Run to run ({'control' if p == 'base' else 'QKV'}, {x['n']} clips rendered before from the same noise, {x['earlier']}): mean |difference| {f4(x['shimmer_p90'])} / {f4(x['spike_height'])}, largest {f4(x['shimmer_p90_max'])} / {f4(x['spike_height_max'])}.")
    b = r["bg"]
    if any(b.values()):
        s = []
        if b["arm_vs_dense"]:
            x = b["arm_vs_dense"]
            s.append(f"QKV against the dense clip of the same case and seed: outside in {x['outside']} of {x['n']}" + (f" ({x['of']} planned)" if x["n"] < x["of"] else "") + (f", {x['not_valid']} not valid" if x["not_valid"] else ""))
        if b["control_vs_dense"]:
            x = b["control_vs_dense"]
            s.append(f"control against the same dense clips: outside in {x['outside']} of {x['n']}")
        if b["arm_vs_own_control"]:
            x = b["arm_vs_own_control"]
            s.append(f"QKV against its own control (Sol; no dense clip exists for these): outside in {x['outside']} of {x['n']}")
        L.append("  Background (bgstab.py): " + "; ".join(s) + ".")
    else:
        L.append("  Background (bgstab.py): rows not in yet.")
    vc, va = r["vbench"]["control"], r["vbench"]["arm"]
    if va["n"] or vc["n"]:
        L.append("  VBench (control -> QKV): " + ", ".join(f"{d.split('_')[0]} {vc[d]} -> {va[d]}" for d in DIMS.split(",")) + f" ({vc['n']} and {va['n']} clips).")
    else:
        L.append("  VBench: rows not in yet.")
    for p in ("control", "arm"):
        if r["times"][p]:
            L.append(f"  Reconcile {'QKV' if p == 'arm' else p}: {recon(r['times'][p])}. First clip of the block left out: {', '.join(r['times'][p]['left_out']) or 'none'}.")
    if r["missing"]:
        L.append("  Missing: " + ", ".join(r["missing"]) + ".")
    return L


def text(j):
    c = j["chili"]
    L = [f"t1048 QKV confirm, made {j['made']}. Rule: {j['rule']}.",
         f"{j['export']} in every row; Chili's clips keep Chili's own encode. Arm: MINIMAX_H3_QKV_MM_FIDELITY=hifi4 alone on the served math; control: the served math;",
         "both from the same tree (044720054576), prompts, seeds and starting noise, one model load a job. Slow-camera wording s4, cases 4, 1, 2, 3.",
         "Figures in pairs are worst tenth / spike height (shimmer.py / shimser.py). Seconds: median render + export, the first clip of each block left out.", ""]
    for cell, r in j["cells"].items():
        L += cell_text(cell, r, c) + [""]
    L += ["Conclusion:"]
    for cell, r in j["cells"].items():
        if "verdict" not in r:
            L.append(f"- {cell}: {r['state']}.")
            continue
        v, t = r["vs_shimmer_p90"], r["times"]["arm"]
        cost = f"{t['clip_s']:.1f} s a clip ({r['added_s']:+.2f} s against the control), {t['over_target_s']:.1f} s over the 3.7 s target" if t and r["added_s"] is not None else "seconds not timed"
        if r["passes"]:
            say = f"QKV hifi4 alone lowers the slow-camera worst tenth beyond the seed spread ({f4(v['control'])} -> {f4(v['arm'])}, N {f4(v['N'])}, lower in {v['lower']} of {v['n']})"
            say += "; softer, so not proposed" if r["softer"] else "; background outside, so not proposed" if r["bg_outside"] else "; a proposal, no default changes"
        elif v["verdict"].startswith("first look"):
            say = f"{v['verdict']}: {f4(v['control'])} -> {f4(v['arm'])}, lower in {v['lower']} of {v['n']}; no verdict"
        else:
            say = (f"QKV hifi4 alone does not lower the slow-camera worst tenth beyond the seed spread: {v['verdict']} ({f4(v['control'])} -> {f4(v['arm'])}, "
                   f"gain {v['gain_pct_of_N']:.0f}% of N {f4(v['N'])}, lower in {v['lower']} of {v['n']}{', consistent but small' if v['consistent_small'] else ''})")
        L.append(f"- {cell} ({r['attention']}): {say}; {cost}.")
    L += ["Gap: every row's clip seconds are beside it with its distance to the 3.7 s target; QKV hifi4 adds seconds and is no cut. The open cuts are those of SWITCH.txt.", "",
          "Per clip (worst tenth control -> QKV, spike height control -> QKV):"]
    for cell, r in j["cells"].items():
        for x in r.get("per_clip", []):
            L.append(f"  {cell} c{x['case']} s{x['seed']}: {f4(x['shimmer_p90_control'])} -> {f4(x['shimmer_p90_arm'])}{' lower' if x['shimmer_p90_arm'] < x['shimmer_p90_control'] else ''}, "
                     f"{f4(x['spike_height_control'])} -> {f4(x['spike_height_arm'])}")
    return "\n".join(L) + "\n"


def rows_line(j):
    out = []
    for cell, r in j["cells"].items():
        if "verdict" not in r:
            out.append(f"{cell}: {r['state']}")
            continue
        v, s, t = r["vs_shimmer_p90"], r["vs_spike_height"], r["times"]["arm"]
        sec = f", {t['clip_s']:.1f} s a clip ({r['added_s']:+.2f} s)" if t and r["added_s"] is not None else ""
        out.append(f"{cell} [{r['attention']}]: worst tenth {f4(v['control'])} -> {f4(v['arm'])} (N {f4(v['N'])}), lower in {v['lower']} of {v['n']}, {v['verdict']}"
                   f"{', consistent but small' if v['consistent_small'] else ''}; spike height {f4(s['control'])} -> {f4(s['arm'])}, {s['verdict']}{sec}"
                   f"{', SOFTER' if r['softer'] else ''}{', background outside' if r['bg_outside'] else ''}")
    c = j["chili"]
    return f"QKV hifi4 alone against the served-math control, [{j['export']}], Chili {f4(c['shimmer_p90'])}/{f4(c['spike_height'])} on {c['n']} clips: " + "; ".join(out) + "."


def write(j):
    t = text(j)
    save(DEST / "confirm.json", json.dumps(j, indent=1) + "\n")
    save(DEST / "CONFIRM.txt", t)
    if (HERE / "CONFIRM-RULE.txt").exists() and not (DEST / "RULE.txt").exists():
        shutil.copy2(HERE / "CONFIRM-RULE.txt", DEST / "RULE.txt")
    vids = ""
    for cell, r in j["cells"].items():
        vids += f"<h3>{cell}: {r['file']}, {r['forwards']} forwards, {r['attention']}</h3>\n"
        for x in r.get("per_clip", []):
            side = f'<video controls loop muted preload="none" width="1280" src="pairs/{x["arm"]}.mp4"></video><br>' if (DEST / "pairs" / f"{x['arm']}.mp4").exists() else ""
            vids += (f"<h4>case {x['case']}, seed {x['seed']}: worst tenth {f4(x['shimmer_p90_control'])} -> {f4(x['shimmer_p90_arm'])}</h4>{side}"
                     f'each alone, with sound: <a href="clips/{x["control"]}.mp4">control</a> | <a href="clips/{x["arm"]}.mp4">QKV hifi4</a>\n')
    esc = t.replace("&", "&amp;").replace("<", "&lt;")
    save(DEST / "index.html", f"<!doctype html><meta charset=utf-8><title>t1048 QKV confirm</title><pre style='white-space:pre-wrap'>{esc}</pre>\n"
         f"<h2>Side by side: control left, QKV hifi4 right</h2>\n{vids}")


def load():
    return {cell: {p: arm(cell, p) for p in PARTS} for cell in CELLS}


def score():
    arms = load()
    have = measure({f"{c}-{p}": a for c, x in arms.items() for p, a in x.items()})
    j = build(have, first_passes(arms), arms)
    write(j)
    print("ROWS: " + rows_line(j), flush=True)


def pairs():
    (DEST / "pairs").mkdir(parents=True, exist_ok=True)
    arms = load()
    bgl, vbl = [], []
    for cell, x in arms.items():
        C = CELLS[cell]
        tag = f"{C['file'].split()[0]} {C['forwards']} forwards {'dense' if C['dense'] is None else 'Sol'}"
        for p in PARTS:
            for c in x[p].values():
                a = DEST / "clips" / f"{c['name']}.mp4"
                if a.exists():
                    vbl.append(f"{a} {a.stem} {DIMS} {DEST / 'vb' / (a.stem + '.log')}")
        bgl += [f"{lab} {d} {a}" for lab, d, a in bg_plan(cell, x["base"], x["qkv"])[0] if Path(d).exists() and Path(a).exists()]
        for k, c in x["qkv"].items():
            out = DEST / "pairs" / f"{c['name']}.mp4"
            if k not in x["base"] or out.exists():
                continue
            lab = lambda s: f"drawtext=fontfile={FONT}:text='{s}':x=10:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
            graph = f"[0:v]scale=640:-2,{lab(tag + ' served math')}[l];[1:v]scale=640:-2,{lab(tag + ' QKV hifi4')}[r];[l][r]hstack=inputs=2[v]"
            tmp = out.with_suffix(".part.mp4")
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", x["base"][k]["path"], "-i", c["path"], "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv",
                            "-threads", "4", "-filter_complex_threads", "2", "-an", "-movflags", "+faststart", str(tmp)], check=True)
            tmp.rename(out)
    save(DEST / "bg-pairs.txt", "\n".join(bgl) + "\n")
    save(DEST / "vbench.list", "\n".join(vbl) + "\n")
    print(f"pairs: {len(list((DEST / 'pairs').glob('*.mp4')))}; bg-pairs {len(bgl)}; vbench.list {len(vbl)}", flush=True)


def premeasure():
    """The clips on disk so far, while later jobs run: shimmer rows, first passes and side-by-sides, no table (score reads them)."""
    arms = load()
    measure({f"{c}-{p}": a for c, x in arms.items() for p, a in x.items()})
    first_passes(arms)
    pairs()  # the side-by-sides of the pairs on disk; the chain's own pairs call skips them and writes the full lists


if __name__ == "__main__":
    {"score": score, "pairs": pairs, "page": score, "measure": premeasure}[sys.argv[1]]()
