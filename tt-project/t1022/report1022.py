#!/usr/bin/env python3
"""t1020: the per-seed table of dense full-resolution steps (D) against today's default (S: three low-res forwards and
a Sol last forward) on the 10Eros-Max v1.0 Turbo 10 s text cell at 4 steps, the rule's numbers, and the sheet.

  <python> -I report1020.py <out folder>                    the table and the rule's numbers (text)
  <python> -I report1020.py <out folder> --note N           the first N scored pairs as a short text (no verdict)
  <python> -I report1020.py <out folder> --proof            what every clip of the two arms ran, from the job log and
        the clips' records (user msg 1656); exit 5 when a D clip was not dense at full resolution (nothing is scored
        then: D is rendered again), 6 when the arm did not run the path its switches name
  <python> -I report1020.py <out folder> --sheet <folder>   tables.txt, numbers.json and index.html there, with the
        media of the worst, median and best pair by imaging delta (ffmpeg: run it through fasth3-cpu); --no-media
        writes the page without making them again
  --arms BASE,ARM     the two arms (default dense,def); --base-out <folder>: the base arm's clips live elsewhere

Reads <out>/results.jsonl and <out>/batch/run.log (drive_t1020.py, run1020.sh), <out>/vb/<arm>_s<seed>.<pass>.log (fasth3-score), <out>/m/<arm>_s<seed>.json
(measure1020.py), <out>/bg.<arm>.jsonl (t990/bgstab.py, label s<seed>) and cases.json beside this file.
The rule (NOTES.md, fixed before the first score) is in rule() below.
"""
import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fasth3_ab  # noqa: E402

CV = 0.3275  # seed-to-seed SD of dense swim over its mean, the sheet's cell lowres-v1t-10s-4-first3 (t990/table.json)
CAM_MIN, MASK_MIN = 0.5, 0.05  # t990/sheet990.py: the pairs that count (the camera moves, static background exists)
DIFF_MAX = 0.1  # px a frame
HOLD, MISS = -0.005, -0.010  # VBench imaging, mean delta
TARGET = 3.7
ARM_TEXT = {  # what S ran, for the page
    "A": "the default of commit 4dd5215c522 with no switch set (forwards 1-2 at 896x512, forwards 3-4 at 1344x768 dense)",
    "S": "the default of commit 4dd5215c522 with H3_SOL_COUNT_LOWRES=1 only (forwards 1-2 at 896x512, forward 3 at "
         "1344x768 dense, forward 4 at 1344x768 with Sol-Attn)",
    "def": "today's default on ltx-rt (no switch set: forwards 1-3 at 896x512, the last forward at 1344x768 with Sol-Attn)",
    "F": "the low-res default off (MINIMAX_H3_LOWRES_STEPS=0 only: every forward at 1344x768, the last one with Sol-Attn)",
    "L": "the low-res path's Sol default off (H3_SOL_COUNT_LOWRES=0 only: forwards 1-3 at 896x512, the last forward at "
         "1344x768 dense)",
    "T": "the first 2 forwards low-res instead of 3 (MINIMAX_H3_LOWRES_STEPS=2 with MINIMAX_H3_LOWRES_SCALE=2/3 only: "
         "forwards 1-2 at 896x512, forwards 3-4 at 1344x768 dense)",
}
LINE3 = "low-res first stage: 3 of 4 forwards at latent 32x56"
# arm -> (its low-res line, sparse per forward, the switches of its requests): drive_t1020.py's ARMS
LINE2 = LINE3.replace("3 of 4", "2 of 4")
PATHS = {
    "A": (LINE2, [False] * 4, {}),  # t1022: the head's default for this cell, no switch set
    "S": (LINE2, [False, False, False, True], {"H3_SOL_COUNT_LOWRES": "1"}),  # t1022: and the last forward sparse
    "dense": (None, [False] * 4, {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}),
    "def": (LINE3, [False, False, False, True], {}),
    "F": (None, [False, False, False, True], {"MINIMAX_H3_LOWRES_STEPS": "0"}),
    "L": (LINE3, [False] * 4, {"H3_SOL_COUNT_LOWRES": "0"}),
    "T": (LINE3.replace("3 of 4", "2 of 4"), [False] * 4, {"MINIMAX_H3_LOWRES_STEPS": "2", "MINIMAX_H3_LOWRES_SCALE": "2/3"}),
}
FWD_MIN = 1.5  # s: a dense full-resolution forward of this cell takes 1.8-2.0 s, a sparse one 1.25 s (#1006, job 266)
TAU, DENSE_STEPS = 1.13, 3  # the schedule sulphur's v1 Turbo workers set (sulphur note 9b80f1825d7ddec4)
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")


def vb(folder, tag):
    got = {}
    for p in sorted((folder / "vb").glob(f"{tag}.*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                got.update(json.loads(line[3:]))
    return got


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def log_clips(folder):
    """The clips of the job log (<folder>/batch/run.log) in order: (arm, kind, seed, the 'low-res first stage' lines the
    pipeline logged for it). A clip's record line follows its own lines; a new job starts the count again."""
    path = folder / "batch" / "run.log"
    if not path.exists():
        return None
    clips, n = [], 0
    for line in path.read_text(errors="replace").splitlines():
        at = max(line.find(" - t1020 {"), line.find(" - t1022 {"))
        if at >= 0:  # a record line (it quotes the clip's low-res line itself: never counted)
            try:
                rec = json.loads(line[at + 9:])
            except ValueError:
                continue
            if "arm" in rec and "wall_s" in rec:
                clips.append((rec["arm"], rec["kind"], rec["seed"], n))
                n = 0
        elif line.startswith(("[t1020] job=", "[t1022] job=")):
            n = 0
        elif "low-res first stage: " in line:
            n += 1
    return clips


def path(folder, arm):
    """What every clip of `arm` in `folder` ran (the request that warms the job, the untimed clip and the kept ones)
    against what its switches name (PATHS): from the job log (the 'low-res first stage' lines before each clip's
    record) and from each clip's own record (the low-res line it logged, sparse per forward as the last block's
    attention had it, the Sol-Attn schedule in force, its switches, its forwards' seconds). `problems` lists every
    difference; arm dense also fails on a kept clip's forward under FWD_MIN."""
    line, sparse, env = PATHS[arm]
    every = [r for r in jsonl(folder / "results.jsonl") if "arm" in r and "wall_s" in r]
    recs = [r for r in every if r["arm"] == arm]
    logged, bad = log_clips(folder), []
    if not recs:
        bad.append("no clip on record")
    if logged is None:
        bad.append("no job log (batch/run.log)")
    elif [c[:3] for c in logged] != [(r["arm"], r["kind"], r["seed"]) for r in every]:
        bad.append(f"the job log names {len(logged)} clips and results.jsonl {len(every)}: not the same list")
    else:
        bad += [f"{kind} seed {seed}: {n} 'low-res first stage' lines in the job log"
                for a, kind, seed, n in logged if a == arm and n != (line is not None)]
    for r in recs:
        where = f"{r['kind']} seed {r['seed']}"
        sched = str(r.get("sol_schedule"))
        m = re.search(r"tau=([0-9.]+), dense_steps=([0-9]+)", sched)
        if r.get("error"):
            bad.append(f"{where}: {r['error'][:80]}")
        if r.get("lowres_line") != line or (line is None and any("low-res first stage" in x for x in r.get("log") or [])):
            bad.append(f"{where}: low-res line {r.get('lowres_line')!r}")
        if r.get("sparse") != sparse:
            bad.append(f"{where}: sparse per forward {r.get('sparse')}")
        if len(r.get("step_s") or []) != 4:
            bad.append(f"{where}: {len(r.get('step_s') or [])} forwards")
        if sched != "None" if arm == "dense" else not m or (float(m[1]), int(m[2])) != (TAU, DENSE_STEPS):
            bad.append(f"{where}: Sol-Attn schedule {sched[:70]}")
        if r.get("env") != env:
            bad.append(f"{where}: switches {r.get('env')}")
        if arm == "dense" and r["kind"] == "timed" and len(r.get("step_s") or []) == 4 and min(r["step_s"]) < FWD_MIN:
            bad.append(f"{where}: a forward of {min(r['step_s']):.2f} s, under {FWD_MIN} s")
    timed = [r for r in recs if r["kind"] == "timed" and len(r.get("step_s") or []) == 4]
    return {"arm": arm, "clips": len(recs), "kinds": {k: sum(r["kind"] == k for r in recs) for k in ("base", "warm", "timed")},
            "jobs": sorted({str(r.get("job")) for r in recs}), "in_log": None if logged is None else sum(c[0] == arm for c in logged),
            "forward_s": [[min(f), median(f), max(f)] for f in zip(*(r["step_s"] for r in timed))], "problems": bad}


def path_line(side, p, short=False):
    """One line a person can check: what the arm's clips ran, or what differs."""
    arm, k = p["arm"], p["kinds"]
    if p["problems"]:
        more = f" (and {len(p['problems']) - 6} more)" if len(p["problems"]) > 6 else ""
        return f"PATH CHECK FAILS, arm {side} ({arm}): " + "; ".join(p["problems"][:6]) + more
    line, sparse, env = PATHS[arm]
    fw = p["forward_s"]
    lo, hi = (min(f[0] for f in fw), max(f[2] for f in fw)) if fw else (0.0, 0.0)
    sw = " and ".join(f"{a}={b}" for a, b in env.items()) or "no switch set"
    if arm == "dense":
        if short:
            return (f"D is dense at full resolution on all {p['clips']} of its clips by the job log: no low-res stage, no "
                    f"sparse forward, 4 forwards of {lo:.2f}-{hi:.2f} s")
        what = (f"4 forwards each, all dense at full resolution: no 'low-res first stage' line in the job log, no sparse "
                f"forward, no Sol-Attn schedule in force, {sw}; the {4 * k['timed']} forwards of the kept clips took "
                f"{lo:.2f}-{hi:.2f} s (medians by forward {', '.join(f'{f[1]:.2f}' for f in fw)}; a sparse forward of this "
                f"cell takes about 1.25 s, a low-res one under 1 s)")
    else:
        low = line[len("low-res first stage: "):] if line else None
        where = [i + 1 for i, x in enumerate(sparse) if x]
        what = ((f"'{line}' in the job log, the other forwards at full resolution" if line else "4 forwards at full resolution, "
                 "no 'low-res first stage' line in the job log")
                + f"; sparse (Sol-Attn) on {'forward ' + str(where[0]) + ' only' if where else 'no forward'}; schedule tau "
                f"{TAU}, dense steps {DENSE_STEPS}; {sw}; forwards (medians) {', '.join(f'{f[1]:.2f}' for f in fw)} s")
        if arm == "def":
            if short:
                return (f"S ran as sulphur serves it on all {p['clips']} of its clips: low-res on {low}, then the last forward "
                        f"at full resolution sparse, tau {TAU}, dense steps {DENSE_STEPS}")
            what += (f". That is the path of sulphur's v1 Turbo workers (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, "
                     "H3_SOL_COUNT_LOWRES and MINIMAX_H3_LOWRES_STEPS unset; sulphur note 9b80f1825d7ddec4): same tau, same "
                     "dense steps, sparse last forward. Their MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160 only sizes a table (128 "
                     "rows here, the default, which holds the 72 this job needs): no forward changes with it")
    kinds = ", ".join(f"{n} {name}" for name, n in (("warming request", k["base"]), ("untimed", k["warm"]), ("kept", k["timed"])) if n)
    return (f"path proof, arm {side} ({arm}), from the job log and each clip's record (jobs {', '.join(p['jobs'])}): all "
            f"{p['clips']} clips ({kinds}) ran {what}")


def load(out, base_out, base, arm):
    recs = {}
    for folder in dict.fromkeys((base_out, out)):
        for r in jsonl(folder / "results.jsonl"):
            if r.get("kind") == "timed" and "wall_s" in r:
                recs[(r["arm"], r["seed"])] = r
    bg = {r["label"]: r for r in jsonl(out / f"bg.{arm}.jsonl")}
    rows = []
    for c in json.loads((HERE / "cases.json").read_text()):
        seed = c["seed"]
        row = {"seed": seed, "ex": c["ex"], "move": c["move"], "prompt": c["video_prompt"], "bg": bg.get(f"s{seed}")}
        for side, folder, a in (("D", base_out, base), ("S", out, arm)):
            tag = f"{a}_s{seed}"
            m = folder / "m" / f"{tag}.json"
            row[side] = {"vb": vb(folder, tag), "m": json.loads(m.read_text()) if m.exists() else {},
                         "rec": recs.get((a, seed)), "mp4": folder / f"{tag}.mp4"}
        rows.append(row)
    return rows


def val(row, side, key):
    return row[side]["vb"].get(key, row[side]["m"].get(key))


def delta(row, key):
    a, b = val(row, "D", key), val(row, "S", key)
    return None if a is None or b is None else (a, b, b - a, 100 * (b - a) / a if a else 0.0)


def nobg(row):
    """Why a pair has a background row that is not valid (the measure's own reason)."""
    b = row.get("bg") or {}
    return next((x["why"] for x in (b.get("dense") or {}, b.get("arm") or {}) if x.get("why")), b.get("error", "no valid row"))


def bgc(row):
    """The pair's background row as the sheet reads it: the arm in its own mask (it changes the picture's layout)."""
    b = row.get("bg") or {}
    if not b.get("valid"):
        return None
    d, a = b["dense"], b["arm"]
    own = a.get("own") if b.get("ratio_own") is not None else None
    x = own or a
    lo, hi = sorted((d["cam_px"], x["cam_px"]))
    why = ("camera still" if hi < CAM_MIN else "camera still in one of the two" if lo < CAM_MIN
           else "almost no static background" if d["mask_frac"] < MASK_MIN
           else "a different shot (camera speeds over 3x apart)" if hi > 3 * max(lo, 1e-6) else "")
    return {"d": d["swim_mean"], "s": x["swim_mean"], "ratio": b["ratio_own"] if own else b["ratio_mean"],
            "ratio_common": b.get("ratio_mean"), "cam_d": d["cam_px"], "cam_s": x["cam_px"], "mask": d["mask_frac"],
            "p95d": d["swim_p95"], "p95s": x["swim_p95"], "why_not": why, "crop": b.get("crop")}


def stats(rs, key):
    ds = [d for d in (delta(r, key) for r in rs) if d]
    if len(ds) < 2:
        return None
    dv, pc = [d[2] for d in ds], [d[3] for d in ds]
    soft = sorted(p for p in pc if p < -1)
    return {"n": len(ds), "mean_D": mean(d[0] for d in ds), "mean_S": mean(d[1] for d in ds), "mean_delta": mean(dv),
            "se": stdev(dv) / len(dv) ** 0.5, "median_delta": median(dv), "worst": min(dv), "best": max(dv),
            "lower": sum(v < 0 for v in dv), "mean_pct": mean(pc), "median_pct": median(pc), "worst_pct": min(pc),
            "best_pct": max(pc), "lower_over_1pct": len(soft), "lower_over_1pct_mean_pct": mean(soft) if soft else None,
            "lower_over_1pct_median_pct": median(soft) if soft else None,
            "higher_over_1pct": sum(p > 1 for p in pc), "sd_D": stdev(d[0] for d in ds)}


def worse(rows):
    """How many pairs are worse on S and by how much: the background measure (the counted pairs; worse = more movement
    of static background), imaging and sharpness (worse = lower). Per measure the count, the mean and median change of
    the worse pairs and the pair that is worse by most: [seed, D, S, change in %]."""
    bg = [(r["seed"], p["d"], p["s"], 100 * (p["ratio"] - 1)) for r in rows for p in [bgc(r)] if p and not p["why_not"]]
    out = {}
    for name, vals, sign in (("background", bg, 1),
                             ("imaging", [(r["seed"], *d[:2], d[3]) for r in rows for d in [delta(r, "imaging_quality")] if d], -1),
                             ("sharpness", [(r["seed"], *d[:2], d[3]) for r in rows for d in [delta(r, "sharp_mean")] if d], -1)):
        bad = sorted((v for v in vals if sign * v[3] > 0), key=lambda v: -sign * v[3])
        out[name] = {"n": len(vals), "worse": len(bad), "worse_over_1pct": sum(sign * v[3] > 1 for v in bad),
                     "worse_over_5pct": sum(sign * v[3] > 5 for v in bad), "worse_over_10pct": sum(sign * v[3] > 10 for v in bad),
                     "mean_change": mean(v[2] - v[1] for v in bad) if bad else None,
                     "mean_pct": mean(v[3] for v in bad) if bad else None,
                     "median_pct": median(v[3] for v in bad) if bad else None, "most": list(bad[0]) if bad else None}
    return out


def worse_lines(w):
    text = []
    for name, f, unit in (("background", ".3f", " px a frame"), ("imaging", ".4f", ""), ("sharpness", ".0f", "")):
        x = w[name]
        if not x["n"]:
            continue
        of = f"{x['n']} counted pairs" if name == "background" else f"{x['n']}"
        if not x["worse"]:
            text.append(f"worse on S, {name}: 0 of {of}")
            continue
        m = x["most"]
        text.append(f"worse on S, {name}: {x['worse']} of {of}; those by {x['mean_change']:+{f}}{unit} ({x['mean_pct']:+.1f}%) on "
                    f"average, median {x['median_pct']:+.1f}%; by over 1%: {x['worse_over_1pct']}, over 5%: "
                    f"{x['worse_over_5pct']}, over 10%: {x['worse_over_10pct']}; most on seed {m[0]}: {m[1]:{f}} -> {m[2]:{f}} "
                    f"({m[3]:+.1f}%)")
    return text


def pair_text(r):
    """One pair's numbers side by side, D / S."""
    im, sh, p = delta(r, "imaging_quality"), delta(r, "sharp_mean"), bgc(r)
    secs = [(r[s]["rec"] or {}).get("wall_s") for s in "DS"]
    return (f"seed {r['seed']} ({r['move']}): "
            + (f"background {p['d']:.3f} / {p['s']:.3f} px a frame ({p['ratio']:.2f}x{', not counted: ' + p['why_not'] if p['why_not'] else ''})"
               if p else "background: no row" + (f" ({nobg(r)})" if r.get("bg") else " yet"))
            + (f"; imaging {im[0]:.4f} / {im[1]:.4f} ({im[3]:+.1f}%)" if im else "")
            + (f"; sharpness {sh[0]:.0f} / {sh[1]:.0f} ({sh[3]:+.1f}%)" if sh else "")
            + (f"; clip {secs[0]:.2f} / {secs[1]:.2f} s" if None not in secs else ""))


def rule(rows):
    """(i) background: misses when the mean ratio S/D of the counted pairs is over the sheet's line 1 + 2 CV / sqrt(n)
    and their mean difference is over 0.1 px a frame. (ii) imaging: mean delta at or under -0.010 misses when the look
    agrees, at or over -0.005 holds, between the look decides. (iii) the look, written into VERDICT.txt by the worker."""
    scored = [r for r in rows if delta(r, "imaging_quality")]
    pairs = [(r, bgc(r)) for r in rows]
    valid = [(r, p) for r, p in pairs if p]
    ev = [(r, p) for r, p in valid if not p["why_not"]]
    out = {"pairs_scored": len(scored), "bg_rows": len(valid), "bg_counted": len(ev),
           "bg_not_counted": {f"s{r['seed']}": (bgc(r) or {}).get("why_not") or nobg(r) for r in rows
                              if r.get("bg") and not (bgc(r) and not bgc(r)["why_not"])}}
    if len(ev) >= 2:
        n = len(ev)
        ratio, line = mean(p["ratio"] for _, p in ev), 1 + 2 * CV / math.sqrt(n)
        diff = mean(p["s"] - p["d"] for _, p in ev)
        worst = max(ev, key=lambda x: x[1]["ratio"])
        out.update(bg_mean_D=mean(p["d"] for _, p in ev), bg_mean_S=mean(p["s"] for _, p in ev), bg_ratio=ratio,
                   bg_ratio_median=median(p["ratio"] for _, p in ev), bg_line=line, bg_diff=diff,
                   bg_ratio_common_mask=mean(p["ratio_common"] for _, p in ev),
                   bg_move_more=sum(p["ratio"] > 1 for _, p in ev),
                   bg_move_more_over_10pct=sum(p["ratio"] > 1.1 for _, p in ev),
                   bg_outside=[f"s{r['seed']}" for r, p in ev if p["ratio"] - 1 > 2 * CV],
                   bg_worst=[f"s{worst[0]['seed']}", worst[1]["ratio"]],
                   bg_misses=bool(n >= 5 and ratio > line and diff > DIFF_MAX))
        if len(valid) > n:
            out["bg_ratio_all_valid"] = mean(p["ratio"] for _, p in valid)
    for key in ("imaging_quality", "sharp_mean", "sharp_p10", "subject_consistency", "background_consistency",
                "motion_smoothness"):
        out[key] = stats(scored, key)
    im = out["imaging_quality"]
    if im:
        m = im["mean_delta"]
        out["imaging_by_numbers"] = "holds" if m >= HOLD else "misses if the look agrees" if m <= MISS else "the look decides"
        order = sorted(scored, key=lambda r: delta(r, "imaging_quality")[2])
        out["picks"] = {"worst": order[0]["seed"], "median": order[len(order) // 2]["seed"], "best": order[-1]["seed"]}
    out["worse"] = worse(scored)
    return out


def timing(out, base_out, base, arm):
    res = {}
    for folder, a in ((base_out, base), (out, arm)):
        recs = jsonl(folder / "results.jsonl")
        rs = [r for r in fasth3_ab.steady(recs) if r["arm"] == a and "wall_s" in r]
        every = [r for r in recs if r.get("arm") == a and r.get("kind") == "timed"]
        if not rs:
            continue
        sec = {k: mean(r["sections_s"][k] for r in rs) for k in rs[0]["sections_s"]}
        steps = [mean(r["step_s"][i] for r in rs) for i in range(len(rs[0]["step_s"]))]
        clip = mean(r["wall_s"] for r in rs)
        parts = {"prompt encode": mean(r["to_denoise_s"] for r in rs),
                 "%d forwards (each with its stage's set-up)" % len(steps): sum(steps),
                 "denoise after the last forward": sec["denoising"] - mean(r["step_end_s"][-1] for r in rs),
                 "decodes (audio + video)": sum(v for k, v in sec.items() if k not in ("denoising", "encoder"))}
        parts["residue (between stages)"] = clip - sum(parts.values())
        res[a] = {"clips": len(rs), "timed_clips": len(every), "clip_s": round(clip, 3),
                  "clip_s_median": round(median(r["wall_s"] for r in rs), 3),
                  "clip_s_range": [min(r["wall_s"] for r in rs), max(r["wall_s"] for r in rs)],
                  "step_s": [round(s, 3) for s in steps], "sections_s": {k: round(v, 3) for k, v in sec.items()},
                  "reconcile": {k: round(v, 3) for k, v in parts.items()},
                  "export_s": round(mean(r.get("export_s", 0) for r in rs), 3),
                  "sparse": sorted({json.dumps(r.get("sparse")) for r in every}),
                  "sol_schedule": sorted({str(r.get("sol_schedule"))[:60] for r in every}),
                  "sol_steps": sorted({json.dumps(r.get("sol_steps")) for r in every}),
                  "lowres_lines": sorted({str(r.get("lowres_line")) for r in every}),
                  "env": sorted({json.dumps(r.get("env")) for r in every}),
                  "programs_added": sum(r["programs_added"] for r in rs),
                  "capture_calls": sum(r["capture_calls"] for r in rs),
                  "load1": [min(r["load1"] for r in rs), max(r["load1"] for r in rs)],
                  "jobs": sorted({str(r.get("job")) for r in every})}
    if base in res and arm in res:
        res["saved_s"] = round(res[base]["clip_s"] - res[arm]["clip_s"], 3)
        res["gap_to_target_s"] = {base: round(res[base]["clip_s"] - TARGET, 3), arm: round(res[arm]["clip_s"] - TARGET, 3)}
    return res


def fmt(v, f=".4f"):
    return "" if v is None else format(v, f)


def table(rows):
    head = ["seed", "scene", "move", "cam px", "bg D px", "bg S px", "ratio", "counts", "imaging D", "imaging S", "delta",
            "%", "sharp D", "sharp S", "%", "subject d", "backgr. d", "motion d", "LUFS D", "LUFS S", "peak D", "peak S",
            "s D", "s S"]
    body = []
    for r in rows:
        im, sh = delta(r, "imaging_quality"), delta(r, "sharp_mean")
        if not im and not r.get("bg") and not sh:
            continue
        p = bgc(r)
        d3 = [delta(r, k) for k in ("subject_consistency", "background_consistency", "motion_smoothness")]
        md, ms = r["D"]["m"], r["S"]["m"]
        body.append([str(r["seed"]), r["ex"], r["move"],
                     *((fmt(p["cam_d"], ".2f"), fmt(p["d"], ".3f"), fmt(p["s"], ".3f"), fmt(p["ratio"], ".2f"),
                        "yes" if not p["why_not"] else "no: " + p["why_not"]) if p
                       else ("", "", "", "", "no: " + nobg(r) if r.get("bg") else "")),
                     *((fmt(im[0]), fmt(im[1]), fmt(im[2], "+.4f"), fmt(im[3], "+.1f")) if im else ("",) * 4),
                     *((fmt(sh[0], ".0f"), fmt(sh[1], ".0f"), fmt(sh[3], "+.1f")) if sh else ("",) * 3),
                     *(fmt(d and d[2], "+.4f") for d in d3),
                     fmt(md.get("lufs"), ".1f"), fmt(ms.get("lufs"), ".1f"), fmt(md.get("true_peak_db"), ".1f"),
                     fmt(ms.get("true_peak_db"), ".1f"),
                     *(fmt((r[s]["rec"] or {}).get("wall_s"), ".2f") for s in "DS")])
    return head, body


def lines(rows, tm, base, arm, proofs=()):
    ru = rule(rows)
    head, body = table(rows)
    w = [max(len(str(x)) for x in col) for col in zip(head, *body)] if body else [len(h) for h in head]
    text = [f"D = {base} (dense full-resolution steps), S = {arm}; {ru['pairs_scored']} pairs scored, "
            f"{ru['bg_rows']} valid background rows"]
    text += ["  ".join(str(x).ljust(n) for x, n in zip(row, w)) for row in [head, *body]]
    text.append("")
    if "bg_ratio" in ru:
        text.append(
            f"background (px a frame of static background, S in its own mask): {ru['bg_mean_D']:.3f} -> {ru['bg_mean_S']:.3f} "
            f"({ru['bg_diff']:+.3f}), mean ratio {ru['bg_ratio']:.2f} (median {ru['bg_ratio_median']:.2f}) over "
            f"{ru['bg_counted']} counted pairs; line {ru['bg_line']:.3f}; in D's mask {ru['bg_ratio_common_mask']:.2f}; "
            f"S moves more on {ru['bg_move_more']} of {ru['bg_counted']} (over 10% more: {ru['bg_move_more_over_10pct']}); "
            f"pairs over {1 + 2 * CV:.2f}: {ru['bg_outside'] or 'none'}; worst {ru['bg_worst'][0]} {ru['bg_worst'][1]:.2f}; "
            f"not counted: {ru['bg_not_counted'] or 'none'}; rule (i): {'MISSES' if ru['bg_misses'] else 'holds'}")
    for name, key, f in (("imaging", "imaging_quality", ".4f"), ("sharpness (mean)", "sharp_mean", ".0f"),
                         ("sharpness (10th percentile frame)", "sharp_p10", ".0f"),
                         ("subject", "subject_consistency", ".4f"), ("background consistency", "background_consistency", ".4f"),
                         ("motion", "motion_smoothness", ".4f")):
        s = ru.get(key)
        if s:
            soft = (f", those by {s['lower_over_1pct_mean_pct']:.1f}% on average (median {s['lower_over_1pct_median_pct']:.1f}%)"
                    if s["lower_over_1pct"] else "")
            text.append(f"{name}: {s['mean_D']:{f}} -> {s['mean_S']:{f}}, mean delta {s['mean_delta']:+.4g} +- {s['se']:.2g} "
                        f"(SE), {s['mean_pct']:+.1f}%; median {s['median_pct']:+.1f}%, worst {s['worst_pct']:+.1f}%, best "
                        f"{s['best_pct']:+.1f}%; S lower on {s['lower']} of {s['n']}, lower by over 1% on "
                        f"{s['lower_over_1pct']}{soft}; higher by over 1% on {s['higher_over_1pct']}; D's seed-to-seed SD "
                        f"{s['sd_D']:{f}}")
    if "imaging_by_numbers" in ru:
        text.append(f"rule (ii) by numbers: {ru['imaging_by_numbers']}; pairs for the look (worst, median, best by imaging "
                    f"delta): seeds {ru['picks']['worst']}, {ru['picks']['median']}, {ru['picks']['best']}")
    text += worse_lines(ru["worse"])
    by_seed = {r["seed"]: r for r in rows}
    for k, seed in (ru.get("picks") or {}).items():
        text.append(f"{k} pair by imaging, D / S: {pair_text(by_seed[seed])}")
    if "bg_worst" in ru:
        text.append(f"pair with the largest background ratio, D / S: {pair_text(by_seed[int(ru['bg_worst'][0][1:])])}")
    text += list(proofs)
    for side, a in (("D", base), ("S", arm)):
        ms = [r[side]["m"] for r in rows if r[side]["m"]]
        lu = [m["lufs"] for m in ms if m.get("lufs") is not None]
        if lu:
            text.append(f"audio {a}: {len(lu)} clips, {mean(lu):.1f} LUFS ({min(lu):.1f} to {max(lu):.1f}), highest true peak "
                        f"{max(m['true_peak_db'] for m in ms if m.get('true_peak_db') is not None):.1f} dBFS, clips with "
                        f"samples at full scale {sum((m.get('clipped') or 0) > 0 for m in ms)} (largest share "
                        f"{max((m.get('clipped') or 0) for m in ms):.5f}), track {min(m['audio_s'] for m in ms):.2f}-"
                        f"{max(m['audio_s'] for m in ms):.2f} s")
    for a in (base, arm):
        t = tm.get(a)
        if t:
            text.append(f"clip seconds {a}: {t['clip_s']:.2f} s mean of {t['clips']} steady clips (median {t['clip_s_median']:.2f}, "
                        f"{t['clip_s_range'][0]:.2f}-{t['clip_s_range'][1]:.2f}); forwards {t['step_s']}; "
                        f"reconcile {json.dumps(t['reconcile'])}; path of its {t['timed_clips']} kept clips: sparse per forward "
                        f"{t['sparse']}, low-res line {t['lowres_lines']}, env {t['env']}; programs added in steady clips "
                        f"{t['programs_added']}; host load {t['load1'][0]}-{t['load1'][1]}; jobs {t['jobs']}")
    if "saved_s" in tm:
        text.append(f"S saves {tm['saved_s']:.2f} s a clip; gap to the {TARGET} s target: {base} "
                    f"{tm['gap_to_target_s'][base]:+.2f} s, {arm} {tm['gap_to_target_s'][arm]:+.2f} s")
    return ru, text, head, body


def ff(*a):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", *map(str, a)], check=True)


def media(r, name, out):
    """The pair's side-by-side clip (D left, S right), the two clips as made, three stills of the whole frame, of a
    448x448 centre crop and of the background window bgstab picked, and that window as a clip."""
    off, on = r["D"]["mp4"], r["S"]["mp4"]
    n = r["D"]["m"].get("frames") or 243
    f1, f2, f3 = n // 8, n // 2, n * 7 // 8
    for src, side in ((off, "dense"), (on, "default")):
        shutil.copyfile(src, out / f"{name}_{side}.mp4")
    enc = ("-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p")
    ff("-i", off, "-i", on, "-filter_complex", "[0:v]scale=896:512[a];[1:v]scale=896:512[b];[a][b]hstack=inputs=2[o]",
       "-map", "[o]", "-map", "0:a?", *enc, "-c:a", "copy", out / f"sbs_{name}.mp4")
    sel = f"select='eq(n\\,{f1})+eq(n\\,{f2})+eq(n\\,{f3})'"
    ff("-i", off, "-i", on, "-filter_complex", f"[0:v][1:v]hstack=inputs=2,{sel},scale=1792:512,tile=1x3",
       "-vsync", "vfr", "-frames:v", "1", out / f"over_{name}.png")
    ff("-i", off, "-i", on, "-filter_complex",
       f"[0:v]crop=448:448:448:160[a];[1:v]crop=448:448:448:160[b];[a][b]hstack=inputs=2,{sel},tile=1x3",
       "-vsync", "vfr", "-frames:v", "1", out / f"det_{name}.png")
    box = (bgc(r) or {}).get("crop")
    if box:
        x, y, cw, ch = box
        c = f"crop={cw}:{ch}:{max(x, 0)}:{max(y, 0)}"
        ff("-i", off, "-i", on, "-filter_complex", f"[0:v]{c}[a];[1:v]{c}[b];[a][b]hstack=inputs=2,{sel},tile=1x3",
           "-vsync", "vfr", "-frames:v", "1", out / f"bgdet_{name}.png")
        ff("-i", off, "-i", on, "-filter_complex",
           f"[0:v]{c}[a];[1:v]{c}[b];[a][b]hstack=inputs=2,scale=iw*2:ih*2:flags=neighbor[o]", "-map", "[o]", *enc,
           out / f"bg_{name}.mp4")
    return (f1, f2, f3), bool(box)


CSS = ("body{font:14px sans-serif;margin:20px;max-width:1900px}table{border-collapse:collapse}td,th{border:1px solid #999;"
       "padding:2px 6px;text-align:right}td.l{text-align:left}img,video{max-width:100%}pre{white-space:pre-wrap;"
       "background:#f4f4f4;padding:8px}")


def sheet(rows, tm, base, arm, out, make_media, proofs=()):
    out.mkdir(parents=True, exist_ok=True)
    ru, text, head, body = lines(rows, tm, base, arm, proofs)
    (out / "PROOF.txt").write_text("\n".join(proofs) + "\n")
    (out / "numbers.json").write_text(json.dumps({"rule": ru, "timing": tm, "cv": CV, "table": [head, *body]}, indent=1))
    (out / "tables.txt").write_text("\n".join(text) + "\n")
    verdict = (out / "VERDICT.txt").read_text() if (out / "VERDICT.txt").exists() else "(no verdict yet: the look at the three pairs comes first)"
    earlier = (out / "EARLIER.txt").read_text() if (out / "EARLIER.txt").exists() else ""
    page = [f"<!doctype html><meta charset=utf-8><title>Low-res first steps, 10Eros-Max v1.0 Turbo 10 s text: 20 seeds</title>"
            f"<style>{CSS}</style><h1>Low-res first steps against dense full-resolution steps: 10Eros-Max v1.0 Turbo, 10 s text "
            f"at 4 steps, 20 seeds</h1>"
            "<p>D = dense full-resolution steps (H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0). "
            f"S = {html.escape(ARM_TEXT.get(arm, arm))}. Same prompt and seed in "
            "both, one model load, 1344x768, 243 frames. Background px = the background-stability measure "
            "(tt-project/t990/bgstab.py): movement of static background that the camera move does not explain, px a frame; "
            "ratio = S over D, 1 = the same, S in its own mask. Imaging = VBench imaging quality. Sharp = variance of the "
            "Laplacian of the luma at 672x384, mean over the clip's frames. LUFS and peak = loudness and true peak of the "
            "clip's own audio. s = seconds for the clip (text in, frames and audio out).</p>"
            f"<h2>Verdict</h2><pre>{html.escape(verdict)}</pre>"
            "<h2>What each arm ran</h2><p>" + "<br>".join(html.escape(t) for t in proofs) + "</p>"]
    page.append("<h2>Per seed</h2><table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"
                + "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in body)
                + "</table><p>" + "<br>".join(html.escape(t) for t in text[len(body) + 2:]) + "</p>")
    if earlier:
        page.append(f"<h2>The two earlier small samples</h2><pre>{html.escape(earlier)}</pre>")
    by_seed = {r["seed"]: r for r in rows}
    sname = "default" if arm == "def" else f"arm {arm}"
    picks = [(k, seed, f"{k} pair by imaging") for k, seed in (ru.get("picks") or {}).items()]
    if "bg_worst" in ru and int(ru["bg_worst"][0][1:]) not in [seed for _, seed, _ in picks]:
        picks.append(("bgworst", int(ru["bg_worst"][0][1:]), "pair with the largest background ratio"))
    for k, seed, title in picks:
        r = by_seed[seed]
        d, p = delta(r, "imaging_quality"), bgc(r)
        name = f"{k}_s{seed}"
        if make_media:
            frames, has_bg = media(r, name, out)
            (out / f"{name}.media.json").write_text(json.dumps({"frames": frames, "bg": has_bg}))
        info = json.loads((out / f"{name}.media.json").read_text()) if (out / f"{name}.media.json").exists() else None
        if not info:
            continue
        sh = delta(r, "sharp_mean")
        page.append(
            f"<h2>{title}: seed {seed}, {html.escape(r['ex'])} ({html.escape(r['move'])})</h2>"
            f"<p>imaging {d[0]:.4f} -> {d[1]:.4f} ({d[2]:+.4f}, {d[3]:+.1f}%)"
            + (f"; sharpness {sh[0]:.0f} -> {sh[1]:.0f} ({sh[3]:+.1f}%)" if sh else "")
            + (f"; background {p['d']:.3f} -> {p['s']:.3f} px a frame, ratio {p['ratio']:.2f}" if p else "")
            + f"<br>{html.escape(r['prompt'])}<br>left D (dense), right S ({sname}); the sound is D's. The two clips as made: "
            f"<a href='{name}_dense.mp4'>dense</a>, <a href='{name}_default.mp4'>{sname}</a>.</p>"
            f"<video controls loop muted src='sbs_{name}.mp4'></video>"
            f"<p>stills at frames {info['frames']}: whole frame, then a 448x448 centre crop at full size"
            + (", then the static-background window the measure picked (full size), and that window as a clip at 2x" if info["bg"] else "")
            + f"</p><img src='over_{name}.png'><br><img src='det_{name}.png'>"
            + (f"<br><img src='bgdet_{name}.png'><br><video controls loop muted src='bg_{name}.mp4'></video>" if info["bg"] else "")
            + (f"<p>where the measure sees unexplained background movement (left D, right S; brighter = more), and the "
               f"mask and window over D's middle frame</p><img src='bgstab/s{seed}.swim.jpg'><br><img src='bgstab/s{seed}.mask.jpg'>"
               if (out / "bgstab" / f"s{seed}.swim.jpg").exists() else ""))
    page.append("<h2>The 20 prompts</h2><table><tr><th>seed</th><th>scene</th><th>camera move</th><th>prompt</th></tr>"
                + "".join(f"<tr><td>{r['seed']}</td><td>{html.escape(r['ex'])}</td><td class=l>{html.escape(r['move'])}</td>"
                          f"<td class=l>{html.escape(r['prompt'])}</td></tr>" for r in rows) + "</table>")
    (out / "index.html").write_text("".join(page))
    return text


def note(rows, n, base, arm, proofs=()):
    got = [r for r in rows if delta(r, "imaging_quality")][:n]
    sname = "today's default" if arm == "def" else f"arm {arm}"
    parts = [f"t1020, first {len(got)} scored pairs of 20, not a verdict yet: 10Eros-Max v1.0 Turbo 10 s text at 4 steps, D = "
             f"dense full-resolution steps, S = {sname}", *proofs, "per seed, D / S", *(pair_text(r) for r in got),
             *worse_lines(worse(got))]
    if len(got) >= 3:
        order = sorted(got, key=lambda r: delta(r, "imaging_quality")[2])
        parts.append("worst / median / best of these by imaging: seeds "
                     + ", ".join(f"{r['seed']} ({delta(r, 'imaging_quality')[3]:+.1f}%)" for r in (order[0], order[len(order) // 2], order[-1])))
    return " | ".join(parts)


def main():
    args = sys.argv[1:]

    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    out = Path(args[0])
    base, arm = opt("--arms", "dense,def").split(",")
    base_out = Path(opt("--base-out", str(out)))
    pd, ps = path(base_out, base), path(out, arm)
    if "--proof" in args:
        print(path_line("D", pd) + "\n" + path_line("S", ps))
        sys.exit(5 if pd["problems"] else 6 if ps["problems"] else 0)
    rows = load(out, base_out, base, arm)
    if "--note" in args:
        print(note(rows, int(opt("--note")), base, arm, [path_line("D", pd, True), path_line("S", ps, True)]))
        return
    tm = timing(out, base_out, base, arm)
    proofs = [path_line("D", pd), path_line("S", ps)]
    if "--sheet" in args:
        text = sheet(rows, tm, base, arm, Path(opt("--sheet")), "--no-media" not in args, proofs)
    else:
        text = lines(rows, tm, base, arm, proofs)[1]
    print("\n".join(text))


if __name__ == "__main__":
    main()
