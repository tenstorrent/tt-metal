#!/usr/bin/env python3
"""sheet990.py: the background-stability sheet and tables of task 990 (user msg 1532), from bgstab.py's rows.
  sheet990.py            writes /home/smarton/fasth3/private/background-stability/index.html and, in the data
                         folder, table.md (the two tables as text) and table.json (the numbers per cell)
Reads: data/t990/rows/*.jsonl (pair rows; rows.v1/ for groups not yet re-scored), data/t990/look/one.jsonl (single
clips, own mask), eye.json beside this file (what was looked at by eye), clip seconds from the records named in SECS.
Verdict rule (stated on the sheet; the coordinator's 13:50 PST update): noise = dense's seed-to-seed spread of the measure
(SD / mean over the seeds of one scene, CV). The ratio of a pair is the arm in its own static-background mask over dense
in dense's (ratio_own) where the row has it, else both in dense's mask. A pair is flagged when ratio - 1 > 2 CV, or when
a same-layout arm (Sol, step cache) keeps under 0.7 of dense's static share; every flagged pair gets a look (eye.json).
'swims': a look shows background motion a viewer sees that the dense clip of the same seed lacks, or the mean ratio over
5 or more pairs is over 1 + 2 CV / sqrt(pairs) and the cell's look does not contradict it. A flagged pair the look does
not confirm does not fail a cell. Fewer than 2 pairs with camera motion over a static background on comparable shots
(camera speeds within 3x) -> 'needs a render'; a flagged pair nobody looked at yet -> 'needs a look' (not final).
T990_SHEET_TEST=<folder> writes the page and tables there instead (a trial build; pictures are still read from the sheet)."""
import os, time; os.environ['TZ'] = 'America/Los_Angeles'; time.tzset()  # the sheet's times are in the user's zone
import glob
import html
import json
import math
import os
import re
import statistics
import time

D = "/home/smarton/fasth3/data/t990"
S = "/home/smarton/fasth3/private/background-stability"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_S = os.environ.get("T990_SHEET_TEST") or S
OUT_D = os.environ.get("T990_SHEET_TEST") or D
STABLE = ("stable", "same as dense")  # eye.json verdicts that clear a flagged pair or a cell
FUSE = "weights as served: Turbo with the MysticXXX LoRA fused at 0.75"
# a cell with one seed a scene: the groups whose dense clips of one scene with two seeds are shown as its seed spread
STANDIN = {"sol-eros-6s": (("sol-mystic-i2v-8", "t990-i2v-6s-8"), ("sol-mystic-r2v-8", "t990-r2v-6s-8"))}
SERVED_OFF = {"sol": "H3_SOL_ATTN=0", "lowres": "MINIMAX_H3_LOWRES_STEPS=0"}
PIPE = "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py"
POL = "models/tt_dit/pipelines/minimax_h3/policy.py"
CAM_MIN, MASK_MIN = 0.5, 0.05
SHARE_MIN = 0.15  # under it dense has no static background left to lose (the fixture-4 Mystic clips): the share is not compared  # px a frame of camera motion, share of the frame in the static-background mask

# cell -> title, which of sulphur's new defaults (a-g) it belongs to, the job types that count, clip seconds, the entry
CELLS = [
    ("sol-mystic-i2v-8", dict(t="10Eros-Max Mystic, start frame, 6 s and 10 s, 8 steps, Sol (3 dense + 5 sparse); " + FUSE, d="a", types=("i2v",),
        rm=f'{POL}, SOL_DEFAULT_ON, row "10eros-max" (Mystic takes it through EROS_MAX_TURBO_STEMS in {PIPE}: drop "v1tm" there to free Mystic alone)')),
    ("sol-mystic-r2v-8", dict(t="10Eros-Max Mystic, reference, 6 s and 10 s, 8 steps, Sol (3 dense + 5 sparse); " + FUSE, d="a", types=("r2v",),
        rm=f'{POL}, SOL_DEFAULT_ON, row "10eros-max" (or drop "v1tm" from EROS_MAX_TURBO_STEMS in {PIPE})')),
    ("sol-eros-10s", dict(t="10Eros-Max (v1t and Mystic), over 6 s up to 10 s, Sol", d="a", types=("i2v", "r2v", "t2v"),
        rm=f'{POL}, SOL_DEFAULT_ON, row "10eros-max": get_num_frames(10) back to get_num_frames(6)')),
    ("sol-hf-text", dict(t="HyperFlow, text, 6 s and 10 s, 8 steps, Sol (3 dense steps)", d="b", types=("t2v",),
        rm=f'{POL}, SOL_DEFAULT_ON_TEXT, row "hyperflow" (10 s) and SOL_DEFAULT_ON, row "hyperflow" (6 s)')),
    ("sol-hf-image-6s", dict(t="HyperFlow, first and last frame, 6 s, 8 steps, Sol (3 dense steps)", d="b", types=("fl2v",),
        rm=f'{POL}, SOL_DEFAULT_ON, row "hyperflow"')),
    ("sol-lx-text", dict(t="LightX2V, text, 6 s and 10 s, 4 steps, Sol", d="c", types=("t2v",), rm=f'{POL}, SOL_DEFAULT_ON, row "lightx2v"')),
    ("sol-lx-image-d1", dict(t="LightX2V, start frame and first+last frame, 6 s and 10 s, 4 steps, 1 dense + 3 sparse", d="d", types=("i2v", "fl2v"),
        rm=f'{POL}, SOL_ONE_DENSE_STEP_IMAGE, row "lightx2v"')),
    ("sol-lx-ref", dict(t="LightX2V reference adapter, 6 s and 10 s, 4 steps, Sol", d="e", types=("r2v",), rm=f'{POL}, SOL_DEFAULT_ON, row "lightx2v-ref"')),
    ("lowres-v1t-10s-4", dict(t="10Eros-Max v1t, text, 10 s, 4 steps, first 2 steps at 2/3 size", d="f", types=("t2v",),
        rm=f"{PIPE}, LOWRES_DEFAULTS, row (EROS_MAX_V1_TURBO, 72, 48, 84, 4)")),
    ("stepcache-h3-6s-text", dict(t="base H3, text, 6 s, 50 steps, step cache 0.06276", d="g", types=("t2v",),
        rm=f"{PIPE}, MINIMAX_H3_STEP_CACHE_DEFAULTS, row video_latent_num_frames(get_num_frames(6))")),
    ("sol-eros-6s", dict(t="10Eros-Max v1t, up to 6 s, 4 steps, Sol", d="served", types=("i2v", "r2v", "t2v"),
        rm=f'{POL}, SOL_DEFAULT_ON, row "10eros-max"')),
    ("lowres-b7-6s-4", dict(t="10Eros-Max beta7_fix1, text, 6 s, 4 steps, first 2 steps at 2/3 size", d="served", types=("t2v",),
        rm=f"{PIPE}, LOWRES_DEFAULTS, row (EROS_MAX_BETA7_FIX1, 47, 48, 84, 4)")),
    ("lowres-hf-6s-8", dict(t="HyperFlow, text, 6 s, 8 steps, first 2 steps at 2/3 size", d="served", types=("t2v",),
        rm=f"{PIPE}, LOWRES_DEFAULTS, row (HYPERFLOW_V1, 47, 48, 84, 8)")),
    ("lowres-hf-10s-8", dict(t="HyperFlow, text, 10 s, 8 steps, first 2 steps at 2/3 size", d="served", types=("t2v",),
        rm=f"{PIPE}, LOWRES_DEFAULTS, row (HYPERFLOW_V1, 72, 48, 84, 8)")),
    ("lowres-v1t-10s-4-first3", dict(t="10Eros-Max v1t, text, 10 s, 4 steps, first 3 steps at 2/3 size", d="unlanded", types=("t2v",),
        rm="nothing to remove: not a default")),
]
DEFAULTS = [
    ("a", "Sol for 10Eros-Max from 6 s up to 10 s (on the tip Mystic takes it too; on a text/image-task pipeline only: a reference-task pipeline stays dense)", "H3_SOL_ATTN=0 (turns every Sol default off)"),
    ("b", "Sol for HyperFlow (text up to 10 s, image up to 6 s)", "H3_SOL_ATTN=0"),
    ("c", "Sol for LightX2V text up to 10 s", "H3_SOL_ATTN=0"),
    ("d", "LightX2V image jobs with 1 dense + 3 sparse steps (6 s and 10 s)", "H3_SOL_ATTN=0"),
    ("e", "Sol for the LightX2V reference adapter up to 10 s", "H3_SOL_ATTN=0"),
    ("f", "low-res first 2 of 4 steps, 10Eros-Max v1t 10 s (text jobs only: the code skips it on start-frame and reference jobs)", "MINIMAX_H3_LOWRES_STEPS=0"),
    ("g", "base H3 step cache, 6 s text, threshold 0.06276", "MINIMAX_H3_STEP_CACHE=0"),
]
# group -> (dense s, default s, where from). Groups of t979, t990 and sulphur's served rows are read from their records.
SECS = {
    "lowres-v1t-10s-4.t875-t2v-10s": (8.324, 6.635, "#985 landing check, blx04 job 158, one job; #875 job 960 had 9.48 and 6.94"),
    "lowres-v1t-10s-4-first3.t875-t2v-10s": (9.48, 5.70, "#875, blx04 job 960, one job"),
    "lowres-b7-6s-4.t884-t2v-6s": (5.42, 4.86, "#884, blx04 job 955, one job"),
    "lowres-hf-6s-8.t884-t2v-6s": (10.80, 9.44, "#884, blx04 job 959, one job"),
    "lowres-hf-10s-8.t875-t2v-10s": (21.11, 17.02, "#875, blx04 job 968, one job; #884 job 963 had 21.50 and 16.79"),
    "sol-eros-10s.t946-v1t-t2v-10s-8": (15.92, 13.25, "#946, blx04 jobs 945 and 048 (two jobs)"),
    "sol-eros-10s.t933-mystic-t2v-10s-8": (16.06, 13.73, "#933, blx04 job 018, one job"),
    "sol-eros-10s.t933-mystic-i2v-10s-8": (16.54, 14.53, "#933, blx04 job 018, one job"),
    "sol-hf-text.t908-t2v-6s": (9.58, 7.76, "#908, blx04 job 947, one job"),
    "sol-hf-text.t908-t2v-10s": (17.92, 14.80, "#908, blx04 jobs 950 and 956 (two jobs)"),
    "sol-hf-image-6s.t908-fl2v-6s": (10.44, 8.69, "#908, blx04 job 947, one job"),
    "sol-hf-image-6s.t908-fl2v-10s": (22.94, 18.67, "#908, blx04 job 016, one job; 10 s image is not a default"),
    "sol-lx-text.t941-t2v-6s": (6.28, 5.49, "#941, sheet sol-lightx2v-sheet"),
    "sol-lx-text.t941-t2v-10s": (11.59, 9.90, "#941, sheet sol-lightx2v-sheet"),
    "sol-lx-image-d1.t974-fl2v-6s": (6.81, 5.97, "#974, blx04 job 136, one job (3 sparse of 4: 6.23 with 2 sparse)"),
    "sol-lx-image-d1.t974-fl2v-10s": (12.47, 10.12, "#974, blx04 job 136, one job (10.90 with 2 sparse)"),
    "sol-lx-image-d1.t974-i2v-6s": (6.60, 5.62, "#974, blx04 job 153, one job"),
    "sol-lx-image-d1.t974-i2v-10s": (11.31, 8.99, "#974, blx04 job 155, one job"),
    "sol-lx-ref.t972-ref-6s": (7.99, 7.25, "#972, blx04 jobs 085 and 088"),
    "sol-lx-ref.t972-ref-10s": (12.18, 10.81, "#972, blx04 jobs 085 and 088"),
    "stepcache-h3-6s-text.t927-t2v-6s": (60.45, 31.36, "#927, blx04 job 971, one job, seed 1"),
}
MAIN = {  # the group whose clip seconds stand in the cell's row
    "sol-mystic-i2v-8": ("t990-i2v-6s-8", "t979-mystic-i2v-10s-8"), "sol-mystic-r2v-8": ("t990-r2v-6s-8", "t979-mystic-r2v-6s-8"),
    "sol-eros-10s": ("t933-mystic-i2v-10s-8",), "sol-hf-text": ("t908-t2v-10s",), "sol-hf-image-6s": ("t908-fl2v-6s",),
    "sol-lx-text": ("t941-t2v-10s",), "sol-lx-image-d1": ("t974-i2v-10s",), "sol-lx-ref": ("t972-ref-10s",),
    "sol-eros-6s": ("served-i2v-6s-4",),
}
JOB = {"i2v": "start frame", "r2v": "reference", "ref": "reference", "t2v": "text", "fl2v": "first+last frame"}


def esc(x):
    return html.escape(str(x))


def jtype(group):
    m = re.search(r"-(i2v|r2v|ref|t2v|fl2v)(-|$)", group)
    t = m.group(1) if m else "t2v"
    return "r2v" if t == "ref" else t


def rdnote(p):
    return "; %.2f in dense's mask" % p["rd"] if p["own"] else ""


def load_pairs():
    rows = {}
    for d in ("rows.v1", "rows", "own"):  # own/: pairs scored again for the arm's own mask
        for f in sorted(glob.glob(f"{D}/{d}/*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                r["_src"] = d
                rows[r["label"]] = r
    return rows


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def record_secs(cell, group):
    """Clip seconds of a group from its record: (dense, arm, source) or None."""
    key = f"{cell}.{group}"
    if key in SECS:
        return SECS[key]
    m = re.match(r"(t979|t990)-(.+)$", group)
    if m:
        task, d = m.groups()
        d = d if task == "t979" else "mystic-" + d
        rows = [r for r in read_jsonl(f"/home/smarton/fasth3/data/{task}/out/{d}/results.jsonl") if r.get("kind") == "timed"]
        by = {}
        for r in rows:
            by.setdefault(r.get("arm"), []).append(r)
        if by.get("dense"):
            jobs = {a: sorted({str(r.get("job")) for r in by.get(a, []) if r.get("job")}) for a in ("dense", "sol")}
            two = " (two jobs)" if by.get("sol") and jobs["dense"] != jobs["sol"] else ""
            return (statistics.mean(r["wall_s"] for r in by["dense"]), statistics.mean(r["wall_s"] for r in by["sol"]) if by.get("sol") else None,
                    f"#{task[1:]}, blx04 job {' and '.join(sorted(set(jobs['dense'] + jobs['sol']))) or '?'}{two}, steady clips "
                    f"({len(by['dense'])} dense, {len(by.get('sol', []))} Sol{'' if by.get('sol') else ': still rendering'})")
    m = re.match(r"served-(\w+)-(\d+s)-(\d)$", group)
    if m:
        mode, length, steps = m.groups()
        out = []
        for f in ("rows-served.json", "rows-sol.json"):
            try:
                rows = json.load(open("/home/smarton/chili-ours/" + f))
            except (OSError, ValueError):
                return None
            v = [r["timings"]["generate_s"] for r in rows if r.get("mode") == mode and r.get("length") == length
                 and str(r.get("steps")) == steps and r.get("ok") and not r.get("warmup") and r.get("timings", {}).get("generate_s")]
            if not v:
                return None
            out.append(statistics.median(v))
        return (out[0], out[1], "sulphur's served rows on its F3 box (median of fixtures 1-4, generate time; dense and Sol are two runs hours apart)")
    return None


def build():
    pairs = load_pairs()
    eye = json.load(open(f"{HERE}/eye.json")) if os.path.exists(f"{HERE}/eye.json") else {}
    cells = {c: {} for c, _ in CELLS}
    for label, r in pairs.items():
        cell, group, arm, seed = label.split(".", 3)
        if cell in cells:
            cells[cell].setdefault(group, []).append((arm, seed, r))
    listed = {}
    for f in glob.glob(f"{D}/pairs/*.pairs"):
        cell, group = os.path.basename(f)[:-6].split(".", 1)
        listed.setdefault(cell, {})[group] = sum(1 for _ in open(f))

    def scene_cvs(groups):
        """CV of dense swim over the seeds of one scene, per scene with two or more seeds."""
        out = []
        for g, rows in groups.items():
            scenes = {}
            for arm, seed, r in rows:
                if not r.get("valid", True):
                    continue
                ex = re.search(r"(ex|cam)\d", seed)
                scenes.setdefault(ex.group(0) if ex else "", {})[r["dense_clip"]] = r["dense"]["swim_mean"]
            for v in scenes.values():
                if len(v) >= 2:
                    x = list(v.values())
                    out.append((statistics.stdev(x) / statistics.mean(x), min(x), max(x), len(x), g))
        return out

    pooled = statistics.median([c[0] for g in cells.values() for c in scene_cvs(g)] or [0.3])
    table = []
    for cell, meta in CELLS:
        groups = cells[cell]
        ev, side = [], []
        for g, rows in sorted(groups.items()):
            for arm, seed, r in sorted(rows, key=lambda x: (x[0], x[1])):
                if not r.get("valid", True):
                    continue
                d, a = r["dense"], r["arm"]
                own = a.get("own") if r.get("ratio_own") is not None else None
                x = own or a
                p = dict(label=r["label"], group=g, arm=arm, seed=seed, d=d["swim_mean"], a=x["swim_mean"], ratio=r["ratio_own"] if own else r["ratio_mean"],
                         rd=r["ratio_mean"], own=bool(own), iou=a.get("mask_iou"), cam=d["cam_px"], cama=x["cam_px"], mask=d["mask_frac"],
                         sfd=d.get("static_frac"), sfa=a.get("static_frac"), p95d=d["swim_p95"], p95a=x["swim_p95"], stride=d.get("stride"), type=jtype(g))
                lo, hi = sorted((p["cam"], p["cama"]))
                p["shot"] = hi <= 3 * max(lo, 1e-6)  # the same kind of shot: the residual grows with camera speed
                p["moves"] = lo >= CAM_MIN and p["mask"] >= MASK_MIN
                p["drop"] = bool(not cell.startswith("lowres") and p["sfd"] and p["sfd"] >= SHARE_MIN and p["sfa"] is not None and p["sfa"] < 0.7 * p["sfd"])
                p["why_not"] = ("" if p["moves"] and p["shot"] and p["type"] in meta["types"] else "another job type" if p["type"] not in meta["types"]
                                else "camera still" if max(p["cam"], p["cama"]) < CAM_MIN else "camera still in one of the two" if lo < CAM_MIN
                                else "almost no static background" if p["mask"] < MASK_MIN else "a different shot (camera speeds over 3x apart)")
                (side if p["why_not"] else ev).append(p)
        own = scene_cvs({g: r for g, r in groups.items() if jtype(g) in meta["types"]}) or scene_cvs(groups)
        cv = statistics.mean(c[0] for c in own) if own else pooled
        spread = (f"{min(c[1] for c in own):.2f}-{max(c[2] for c in own):.2f} px, SD {100 * cv:.0f}% of the mean ({sum(c[3] for c in own)} dense clips)"
                  if own else f"no two seeds of one scene yet; pooled SD {100 * cv:.0f}%")
        if not own and cell in STANDIN:
            st = scene_cvs({g: cells[c].get(g, []) for c, g in STANDIN[cell]})
            if st:
                spread += (f". Two seeds of one scene exist only in this task's Mystic 8-step 6 s clips (fixtures with seeds 42 and 43): "
                           f"{min(c[1] for c in st):.2f}-{max(c[2] for c in st):.2f} px, SD {100 * statistics.mean(c[0] for c in st):.0f}% of the mean "
                           f"({sum(c[3] for c in st)} dense clips); the rule uses the pooled SD")
        row = dict(cell=cell, title=meta["t"], default=meta["d"], remove=meta["rm"], pairs=len(ev), side=len(side), cv=cv, spread=spread,
                   listed=sum(listed.get(cell, {}).values()), scored=sum(len(r) for r in groups.values()), ev=ev, sidep=side)
        secs = None
        for g in MAIN.get(cell, ()) + tuple(sorted(groups)):
            secs = record_secs(cell, g)
            if secs:
                row["secs_group"] = g
                break
        row["secs"] = secs
        looks = {k: v for k, v in eye.items() if k == cell or k.startswith(cell + ".")}
        row["looks"] = looks
        if side:
            row["side_ratio"] = statistics.mean(p["ratio"] for p in side)
        sf = [(p["sfd"], p["sfa"]) for p in (ev or side) if p["sfd"] is not None and p["sfa"] is not None]
        row["sfd"], row["sfa"] = (statistics.mean(x[0] for x in sf), statistics.mean(x[1] for x in sf)) if sf else (None, None)
        row["sf_beside"] = bool(sf) and not ev
        row["final"] = False
        if len(ev) >= 2 or (ev and any(v.get("verdict") == "swims" for v in looks.values())):
            n = len(ev)
            row["dense"], row["arm"] = statistics.mean(p["d"] for p in ev), statistics.mean(p["a"] for p in ev)
            row["ratio"] = statistics.mean(p["ratio"] for p in ev)
            row["worst"] = max(ev, key=lambda p: p["ratio"])
            flagged = [p for p in ev if p["ratio"] - 1 > 2 * cv or p["drop"]]
            row["outside"] = [p["label"] for p in flagged]
            unseen = [p for p in flagged if looks.get(p["label"], {}).get("verdict") not in STABLE + ("swims",)]
            line = 1 + 2 * cv / math.sqrt(n)
            mean_out = n >= 5 and row["ratio"] > line
            cell_look = looks.get(cell, {})
            sw = [k for k, v in looks.items() if v.get("verdict") == "swims"]
            base = (f"mean ratio {row['ratio']:.2f} over {n} pairs, {row['dense']:.3f} -> {row['arm']:.3f} px a frame ({row['arm'] - row['dense']:+.3f}), "
                    f"worst pair {row['worst']['ratio']:.2f}")

            def names(ps):
                return ", ".join(f"{p['group']} {p['seed']} ({p['ratio']:.2f}{'' if p['own'] else '*'}, static share {f2(p['sfd'])} -> {f2(p['sfa'])})" for p in ps)

            if sw:
                row["verdict"], row["final"] = "swims", True
                row["why"] = "in the look: " + "; ".join(f"{k}: {looks[k].get('note', '')}" for k in sw)
            elif unseen:
                row["verdict"] = "needs a look"
                row["why"] = f"{base}; {len(unseen)} of {len(flagged)} flagged pairs not yet looked at: {names(unseen)}"
            elif mean_out and not cell_look:
                row["verdict"] = "needs a look"
                row["why"] = f"{base}; the mean is over the line for {n} pairs ({line:.2f}) and its worst pairs were not yet looked at"
            elif mean_out and cell_look.get("verdict") not in STABLE:
                row["verdict"], row["final"] = "swims", True
                row["why"] = f"{base}; the mean is over the line for {n} pairs ({line:.2f}) and the look does not contradict it"
            else:
                row["final"] = True
                row["verdict"] = "stable like dense" + (f" ({len(flagged)} pair{'s' if len(flagged) > 1 else ''} flagged, looked at: not visible)" if flagged else "")
                row["why"] = base + (f"; the mean is over the line for {n} pairs ({line:.2f}), but the look at its worst pairs shows no background motion that dense lacks"
                                     if mean_out else ", inside dense's seed spread")
                if flagged:
                    row["why"] += "; flagged on the measure, no swim in the look: " + names(flagged)
        else:
            row["verdict"] = "needs a render"
            if row["scored"] < row["listed"] and not side:
                row["why"] = f"its {row['listed']} existing pairs are still being scored"
            elif side or ev:
                nots = sorted({p["why_not"] for p in side})
                row["why"] = (f"pairs with camera motion over a static background on comparable shots: {len(ev)} of {len(ev) + len(side)} scored, on a "
                              + " or ".join(JOB[t] for t in meta["types"]) + " job"
                              + (f" (its ratio {ev[0]['ratio']:.2f})" if ev else "")
                              + (f"; the {len(side)} beside ({', '.join(nots)}): mean ratio {row['side_ratio']:.2f}, worst {max(p['ratio'] for p in side):.2f}" if side else ""))
            else:
                row["why"] = "no dense and default clips of the same seed exist"
        table.append(row)
    return table, pairs, eye


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def secs_cells(row):
    s = row.get("secs")
    if not s:
        return "-", "-", "-", ""
    if s[1] is None:
        return f"{s[0]:.2f}", "-", "-", f"{row.get('secs_group', '')}: {s[2]}"
    return f"{s[0]:.2f}", f"{s[1]:.2f}", f"{s[0] - s[1]:.2f}", f"{row.get('secs_group', '')}: {s[2]}"


def word(v):
    return "fail" if v.startswith("swims") else "pass" if v.startswith("stable") else "not shown"


def default_table(table):
    """One row per new default (a)-(g) and per default served today: pass, fail or not shown, and for a fail the entry to remove."""
    by = {}
    for r in table:
        by.setdefault(r["default"], []).append(r)
    rows = [(k, n, off, by.get(k, [])) for k, n, off in DEFAULTS]
    rows += [("served", "served today: " + r["title"], SERVED_OFF[r["cell"].split("-")[0]], [r]) for r in by.get("served", [])]
    out = []
    for key, name, off, rs in rows:
        w = [word(r["verdict"]) for r in rs]
        call = "fail" if "fail" in w else "not shown" if "not shown" in w or not w else "pass"
        out.append(dict(key=key, name=name, off=off, call=call, cells=[(r["cell"], r["verdict"], r.get("why", "")) for r in rs],
                        remove=[r["remove"] for r in rs if word(r["verdict"]) == "fail"],
                        open=[f"{r['cell']}: {r['verdict']}" for r in rs if word(r["verdict"]) == "not shown"]))
    return out


def ratio_cell(r):
    return f"{r['ratio']:.2f} ({r['arm'] - r['dense']:+.3f} px; worst {r['worst']['ratio']:.2f})" if r.get("ratio") else "-"


def share_cell(r):
    return "-" if r.get("sfd") is None else f"{r['sfd']:.2f} / {r['sfa']:.2f}{' (pairs beside)' if r.get('sf_beside') else ''}"


def text_tables(table):
    lines = ["default | call | cells | entry to remove (for a fail) | off switch"]
    for d in default_table(table):
        cells = "; ".join(f"{c}: {v}" for c, v, _ in d["cells"])
        lines.append(f"({d['key']}) {d['name']} | {d['call']} | {cells} | {'; '.join(d['remove']) or '-'} | {d['off']}")
    lines += ["", "cell | dense s | default s | saved s | swim dense px a frame | swim default | ratio (difference; worst pair) | static share dense / default | "
              "dense seed spread | pairs | verdict"]
    for r in table:
        a, b, c, _ = secs_cells(r)
        lines.append(f"{r['cell']} ({r['title']}) | {a} | {b} | {c} | {f3(r.get('dense'))} | {f3(r.get('arm'))} | {ratio_cell(r)} | {share_cell(r)} | {r['spread']} | "
                     f"{r['pairs']} (+{r['side']} beside) | {r['verdict']}{'' if r['final'] else ' (not final)'}: {r.get('why', '')}")
    return "\n".join(lines) + "\n"


CSS = """body{font:14px/1.45 system-ui,sans-serif;margin:24px;max-width:1500px;color:#111}
table{border-collapse:collapse;margin:10px 0}td,th{border:1px solid #bbb;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}.swims{background:#f8c9c4}.stable{background:#d6efd0}.needs{background:#f6e7b0}.num{text-align:right;white-space:nowrap}
img{max-width:100%;border:1px solid #999}details{margin:6px 0}summary{cursor:pointer}h2{margin-top:34px}.small{color:#555;font-size:12px}
code{background:#f2f2f2;padding:0 3px}"""


def vclass(v):
    return "swims" if v.startswith(("swims", "fail")) else "stable" if v.startswith(("stable", "pass")) else "needs"


def page(table, eye, status):
    rows1 = read_jsonl(f"{D}/look/one.jsonl")
    one = {r["label"]: r for r in rows1 if "/t990/" not in r.get("clip", "")}
    h = [f"<!doctype html><meta charset=utf-8><title>Background stability: speed defaults against dense</title><style>{CSS}</style>",
         "<h1>Background stability: each low-res and Sol default against dense on the same seeds</h1>",
         f"<p class=small>FastH3 task 990, user message 1532. Updated {time.strftime('%Y-%m-%d %H:%M %Z')}. {esc(status)}</p>"]
    fin = [f"<a href='#{r['cell']}'>{r['cell']}</a> ({word(r['verdict'])})" for r in table if r["final"]]
    nfin = [f"<a href='#{r['cell']}'>{r['cell']}</a> ({esc(r['verdict'])})" for r in table if not r["final"]]
    h.append(f"<p><b>Which verdicts are final.</b> A verdict is the measure plus a look at every flagged pair (section 2). Final: {', '.join(fin) or 'none'}. "
             f"Not final: {', '.join(nfin) or 'none'}.</p>")
    # the clip the user named
    h.append("<h2>1. The clip you named: case 4, start frame, ours 8 steps + Sol</h2>")
    h.append("<p><b>The background is replaced in our dense Mystic clips too, so Sol is not what does it, and low-res first steps never run on "
             "start-frame or reference jobs.</b> In our Mystic 8-step start-frame clips of fixture 4 (dense on the served commit, dense on the ltx-rt tip "
             "with seeds 42 and 43, and Sol) the wall behind the counter scrolls up and out during the clip: the sign leaves the frame and other plant "
             "shelves come in, while counter and animals stay. In Chili's clip, in our full-quality H3 clips and in our 10Eros-Max Turbo 8-step clips "
             "the wall stays put. So this is our Mystic 8-step start-frame render, with or without Sol.</p>")
    h.append("<p><b>Settings against Chili's job record for this clip.</b> The same: prompt text (1215 characters), seed 42, first frame, 6 s (158 frames), 24 fps, "
             "1344x768, 8 model calls. Different: Chili's record has <code>prompt_enhancement: true</code>, ours sends the prompt as written; Chili runs its own model and "
             "recipe (tier \"chili\"), ours is 10Eros-Max Mystic with Euler steps, video shift 12, audio shift 3, no guidance and no negative prompt. Chili's record does "
             "not give its sampler, shifts, guidance or the enhanced prompt text.</p>"
             "<p><b>Cause.</b> By the runs of the user's chat agent (not re-measured here): Chili with prompt enhancement off measures the same as with it on; plain "
             "10Eros-Max Turbo at 8 steps is as steady as Chili; res_multistep on Mystic changes nothing. So the cause points at the Mystic weights: Mystic is Turbo with "
             "the MysticXXX LoRA fused at 0.75, and the chat agent is testing a re-fuse at 0.45. This task starts no root-cause work. The Mystic cells below compare "
             "Sol against dense on the weights as they are (the 0.75 fuse): a low static share in both arms is the weights, not a Sol fail.</p>")
    h.append("<table><tr><th>clip (fixture 4, start frame)<th>seed<th>length<th>static share<th>swim, px a frame<th>camera, px a frame<th>source</tr>")
    anchor = [("ours-m8-ex4-i2v-6s_42", "ours, Mystic 8 steps, dense", 0.104), ("ours-s8-ex4-i2v-6s_42", "ours, Mystic 8 steps + Sol (the clip named)", 0.115),
              ("ex4-i2v-6s_42", "Chili, Mystic 8 steps", 0.608), ("ex4-i2v-10s_42", "Chili, Mystic 8 steps", None),
              ("ours-full-ex4-i2v-10s_42", "ours, full-quality H3 (50 steps)", None), ("ours-full-ex4-i2v-10s_43", "ours, full-quality H3 (50 steps)", None),
              ("ours-full-ex4-i2v-10s_44", "ours, full-quality H3 (50 steps)", None), ("ours-t8-ex4-i2v-10s_42", "ours, 10Eros-Max Turbo 8 steps", None),
              ("ours-t8-ex4-i2v-10s_43", "ours, 10Eros-Max Turbo 8 steps", None), ("ours-t8-ex4-i2v-10s_44", "ours, 10Eros-Max Turbo 8 steps", None)]
    for label, what, sf in anchor:
        r = one.get(label)
        if not r:
            continue
        sf = r.get("static_frac") if r.get("static_frac") is not None else sf
        cls = "swims" if sf is not None and sf < 0.3 else "stable"
        h.append(f"<tr><td>{esc(what)}<td>{label.rsplit('_', 1)[1]}<td>{'10 s' if '10s' in label else '6 s'}<td class='num {cls}'>{f2(sf)}"
                 f"<td class=num>{f3(r['swim_mean'])}<td class=num>{f2(r['cam_px'])}<td class=small>{esc(os.path.dirname(r['clip']))}</tr>")
    def arow(what, seed, length, sf, swim, cam, src):
        h.append(f"<tr><td>{esc(what)}<td>{seed}<td>{length}<td class='num {'swims' if sf is not None and sf < 0.3 else 'stable'}'>{f2(sf)}"
                 f"<td class=num>{f3(swim)}<td class=num>{f2(cam)}<td class=small>{esc(src)}</tr>")
    for g, length, src in (("served-i2v-10s-8", "10 s", "/home/smarton/chili-ours (sulphur's served rows)"),
                           ("t990-i2v-6s-8", "6 s", "this task's render on the ltx-rt tip 1422dcc51df"),
                           ("t990-i2v-10s-8", "10 s", "this task's render on the ltx-rt tip 1422dcc51df")):
        got = [r for r in read_jsonl(f"{D}/rows/sol-mystic-i2v-8.{g}.jsonl") if re.search(r"s\d+ex4$", r["label"]) and r.get("valid", True)]
        for r in got:
            seed = re.search(r"s(\d+)ex4$", r["label"]).group(1)
            for arm, tag in (("dense", "dense"), ("arm", "+ Sol")):
                x = r[arm]
                o = x.get("own", x)
                arow(f"ours, Mystic 8 steps {tag}", seed, length, x.get("static_frac"), o["swim_mean"], o["cam_px"], src)
        if not got and g == "t990-i2v-6s-8":
            for r in sorted(rows1, key=lambda r: r["clip"]):
                m = re.search(r"/t990/out/mystic-i2v-6s-8/dense_ex4_s(\d+)", r.get("clip", ""))
                if m:
                    arow("ours, Mystic 8 steps dense (ltx-rt tip)", m.group(1), length, r.get("static_frac", r.get("mask_frac")), r["swim_mean"], r["cam_px"], src)
    h.append("</table><p class=small>Static share: the part of the frame that holds still against the camera fit over the whole clip (each clip's own mask). "
             "A background that travels behind a fixed foreground drops out of it. Swim: see section 5.</p>")
    for pic, cap in (("t990-ex4-base-6s.frames.jpg", "Frames 0, 52, 105, 157 at 6 s, seed 42: full-quality H3 (50 steps, this task's render), ours Mystic 8 steps dense (ltx-rt tip), Chili."),
                     ("t990-ex4-i2v-6s.frames.jpg", "Frames 0, 52, 105, 157 of four 6 s clips: ours dense on the ltx-rt tip (seeds 42 and 43), ours dense as served (seed 42), Chili."),
                     ("ex4-i2v-6s.frames.jpg", "Frames 0 to 157 of the three served 6 s clips (ours dense, ours Sol, Chili)."),
                     ("ex4-i2v-6s.y300.jpg", "One row of pixels (y = 300, the wall behind the counter) over time, top to bottom: slanted lines are a background that travels.")):
        if os.path.exists(f"{S}/img/{pic}"):
            h.append(f"<details open><summary>{esc(cap)}</summary><img loading=lazy src='img/{pic}'></details>")
    # sulphur's table
    h.append("<h2>2. Pass or fail: the new defaults on the tip 1422dcc51df and the defaults served today</h2>")
    h.append("<p><b>Why the 12:39 and 13:21 PST tables differed, and which stands.</b> The 12:39 PST table scored both clips of a pair inside dense's "
             "static-background mask. Any clip that differs from dense then reads high, because what its subject does outside dense's subject area is counted as "
             "background: HyperFlow text Sol read 2.43 on one pair that way. The 13:21 PST table scores each clip in its own mask and adds a second flag: a Sol or "
             "step-cache clip that keeps under 0.7 of dense's static share. That removed the false highs, but it flags pairs where the camera fit lands on another "
             "plane of the scene or fails on a fast push-in. Neither is a verdict alone. <b>What stands: the own-mask measure of 13:21 PST plus a look at every flagged "
             "pair.</b> A cell is 'swims' only when the look shows background motion a viewer sees that the dense clip of the same seed lacks, or when its mean ratio "
             "over 5 or more pairs is outside dense's seed spread and the look does not contradict it. One flagged pair the look does not confirm does not fail a cell.</p>")
    h.append("<table><tr><th>default<th>call<th>cells<th>entry to remove (for a fail)<th>off switch</tr>")
    for d in default_table(table):
        cells = "<br>".join(f"<a href='#{c}'>{c}</a>: {esc(v)}" for c, v, _ in d["cells"])
        h.append(f"<tr><td>({d['key']}) {esc(d['name'])}<td class={vclass(d['call'])}><b>{d['call']}</b><td>{cells}"
                 f"<td class=small>{'<br>'.join(esc(x) for x in d['remove']) or '-'}<td><code>{esc(d['off'])}</code></tr>")
    h.append("</table><p class=small>pass: stable like dense on the measure and in the look. fail: swims. not shown: too few pairs with camera motion over a static "
             "background yet (a render is queued), so it should not reach serving on this sheet's word.</p>")
    # the cell table
    h.append("<h2>3. Every cell</h2><table><tr><th>cell (model, job type, length, steps, default)<th>dense s<th>default s<th>saved s<th>swim dense, px a frame"
             "<th>swim default<th>ratio (difference; worst pair)<th>static share dense / default<th>dense seed spread<th>pairs<th>verdict<th>looked at</tr>")
    for r in table:
        a, b, c, src = secs_cells(r)
        pics = [v["pics"][0] for k, v in r["looks"].items() if v.get("pics")][:3]
        thumbs = " ".join(f"<a href='img/{esc(p)}'><img loading=lazy src='img/{esc(p)}' width=230></a>" for p in pics) or "<span class=small>no pair flagged</span>"
        h.append(f"<tr><td><a href='#{r['cell']}'>{r['cell']}</a><br><span class=small>{esc(r['title'])}</span><td class=num title='{esc(src)}'>{a}<td class=num>{b}"
                 f"<td class=num>{c}<td class=num>{f3(r.get('dense'))}<td class=num>{f3(r.get('arm'))}<td class=num>{ratio_cell(r)}<td class=num>{share_cell(r)}"
                 f"<td class=small>{esc(r['spread'])}<td class=num>{r['pairs']}<span class=small> (+{r['side']})</span>"
                 f"<td class={vclass(r['verdict'])}><b>{esc(r['verdict'])}</b>{'' if r['final'] else ' (not final)'}<br><span class=small>{esc(r.get('why', ''))}</span><td>{thumbs}</tr>")
    h.append("</table><p class=small>Swim: mean in px a frame over the pairs that count (camera motion of 0.5 px a frame or more over a static background, "
             "on the cell's job types); pairs in brackets were scored but do not count (camera still, almost no static background, or another job type). "
             "Static share: mean over the same pairs, each clip in its own mask. Looked at: frames of the dense and the default clip of up to three flagged pairs "
             "(click for full size; every look is in section 4). "
             "Clip seconds: hover over a number for the task and job; they are quoted from the landing task's record, not re-measured here.</p>")
    # details
    h.append("<h2>4. The pairs of each cell</h2>")
    for r in table:
        a, b, c, src = secs_cells(r)
        h.append(f"<h3 id='{r['cell']}'>{r['cell']}: <span class={vclass(r['verdict'])}>{r['verdict']}</span></h3><p>{esc(r['title'])}. {esc(r.get('why', ''))}."
                 f"<br>Clip seconds {a} dense, {b} default ({esc(src) or 'none on record'}).<br>If it swims, the entry to remove: <code>{esc(r['remove'])}</code>.</p>")
        for k, v in r["looks"].items():
            h.append(f"<p>Looked at {esc(k)}: <b>{esc(v.get('verdict', ''))}</b>. {esc(v.get('note', ''))}"
                     + "".join(f"<br><img loading=lazy src='img/{esc(p)}'>" for p in v.get("pics", [])) + "</p>")
        ps = r["ev"] + r["sidep"]
        if not ps:
            continue
        h.append("<table><tr><th>pair<th>job type<th>counts<th>dense swim<th>default swim<th>ratio<th>ratio in dense's mask<th>mask overlap<th>p95 dense / default"
                 "<th>static share dense / default<th>camera px a frame dense / default<th>clip s dense / default</tr>")
        gsec = {}
        for p in ps:
            if p["group"] not in gsec:
                gsec[p["group"]] = record_secs(r["cell"], p["group"])
            s = gsec[p["group"]]
            out = p["label"] in r.get("outside", [])
            h.append(f"<tr><td>{esc(p['group'])} {esc(p['arm'])} {esc(p['seed'])}<td>{JOB[p['type']]}<td>{esc('no: ' + p['why_not']) if p['why_not'] else 'yes'}<td class=num>{f3(p['d'])}"
                     f"<td class=num>{f3(p['a'])}<td class='num {'swims' if out else ''}'>{p['ratio']:.2f}{'' if p['own'] else ' *'}<td class=num>{p['rd']:.2f}"
                     f"<td class=num>{f2(p['iou'])}<td class=num>{f2(p['p95d'])} / {f2(p['p95a'])}"
                     f"<td class=num>{f2(p['sfd'])} / {f2(p['sfa'])}<td class=num>{f2(p['cam'])} / {f2(p['cama'])}"
                     f"<td class=num title='{esc(s[2]) if s else ''}'>{f'{s[0]:.2f} / {f2(s[1])}' if s else '-'}</tr>")
        h.append("</table><p class=small>Ratio: the default in its own static-background mask over dense in dense's; * = both in dense's mask (the pair was not "
                 "scored again for the default's own mask).</p><details><summary>pictures: the dense clip's static-background mask with the crop box, and the swim map of dense beside default "
                 "(black 0 to white 1 px a frame)</summary>")
        for p in ps:
            if os.path.exists(f"{S}/img/{p['label']}.swim.jpg"):
                h.append(f"<p class=small>{esc(p['label'])}<br><img loading=lazy src='img/{p['label']}.mask.jpg' width=420> "
                         f"<img loading=lazy src='img/{p['label']}.swim.jpg' width=900></p>")
        h.append("</details>")
    # base reference
    h.append("<h2 id='base-h3-reference'>base-h3-reference: full-quality H3 (50 steps) beside them</h2>")
    h.append("<p>Fixture 4, start frame, 10 s: the three clips sulphur rendered are in the table of section 1 (static share 0.58 to 0.66, like Chili's 0.60; our Mystic clips 0.04 to 0.12). "
             "This task rendered one at 6 s: fixture 4, start frame, seed 42, step cache off (blx04 job 194, 89.6 s for the clip, cold). The base model "
             "takes 380 s to load inside a 600 s broker job, so every further clip costs most of a job: the other fixtures and the reference "
             "type were not rendered. Sulphur's three 10 s full-quality clips of fixture 4 are in section 1.</p>")
    base = [r for r in rows1 if "/t990/out/base-" in r.get("clip", "")]
    if base:
        h.append("<table><tr><th>clip<th>static share<th>swim<th>camera</tr>" + "".join(
            f"<tr><td>{esc(r['clip'].split('/t990/out/')[1])}<td class=num>{f2(r.get('static_frac'))}<td class=num>{f3(r['swim_mean'])}<td class=num>{f2(r['cam_px'])}</tr>"
            for r in sorted(base, key=lambda r: r["clip"])) + "</table>")
    # the measure
    h.append("<h2>5. The measure</h2><p><b>Swim</b>: optical flow (DIS) between frames 12 apart, minus the camera's motion (one homography per frame pair, fitted on the "
             "static background), averaged over 32 px boxes, in px a frame, inside the clip's static-background mask (moving subjects grown by 48 px and a 16 px border are left out). "
             "<b>Static share</b>: the part of the frame inside each clip's own such mask. A row is the default against dense on the same seed: "
             "ratio = the default in its own mask over dense in dense's. Where a pair was scored only in dense's mask (marked *), the ratio also holds whatever of the "
             "default's subject moves outside dense's subject area, so it reads high: HyperFlow text Sol read 1.07, 2.43, 1.27, 1.29 that way and 1.01, 1.18, 0.96 "
             "and the fourth pair in section 4 in its own mask, with the static share within 4% of dense's.</p>"
             "<p><b>Check on made-up clips</b> (one dense clip, its background wobbled by hand): re-encode only 1.01; 1 px wobble 1.05; 3 px 1.26; 6 px 1.72. "
             "<b>Check on the clip you named</b>: the pair ratio does not see it (Sol 0.98 of dense, because the dense clip does the same); the static share does "
             "(ours 0.08 to 0.12 against Chili 0.61, full-quality H3 0.58 to 0.66, Turbo 8 steps 0.59 to 0.70). So a pair is also outside when a Sol or step-cache "
             "default keeps under 0.7 of dense's static share.</p>"
             "<p><b>Noise</b>: dense clips of the same scene with another seed differ by the SD in the table (about a third of the mean), so one pair with a ratio under about 1.6 says little; "
             "a pair beyond two seed SDs is flagged and looked at, and a cell fails on the measure alone only when its mean over 5 or more pairs is beyond 2 SD / sqrt(pairs) "
             "and the look does not contradict it. A cell with fewer than 2 pairs that count is 'needs a render'.</p>"
             "<p><b>Motion clause.</b> Serving appends a camera-motion clause to Turbo and Mystic prompts on text and reference jobs (<code>h3.MOTION_CLAUSE</code> in "
             "sulphur's ltx-server; start-frame jobs do not get it). This task's own Mystic renders (start frame and reference, jobs 190, 199 and 203) did not carry it: "
             "the drive script sends the fixture prompt as written. Serving would add it to all six fixture prompts on a reference job, so served reference clips move "
             "the camera more than ours (on fixture 4 our reference clips have a still camera and do not count). Sulphur's served clips went through serving.</p>"
             "<p><b>Low-res first steps change the shot</b>: on a text job the low-res default renders another layout from the same seed (mask overlap in section 4), "
             "so its pair is two different shots of one prompt, like two seeds. It is scored in its own mask and counts only when both cameras move and their speeds are within 3x: "
             "the residual grows with camera speed (HyperFlow 6 s seed 0: dense pans 0.6 px a frame, low-res 5.2, swim 0.07 against 0.17; by eye both backgrounds are rigid).</p>"
             "<p><b>Limits</b>: one homography fits one plane, so in a tracking shot with depth the mask holds only the largest rigid plane; the static share is noisy on text clips with a "
             "fast camera; a background that drifts as one rigid sheet behind a fixed foreground counts as camera motion in the swim number (this is why the static share is beside it).</p>"
             "<p><b>Beside the first look on the fox clips</b> (10Eros-Max 10 s text; p90 of non-camera background motion 0.875 with 2 low-res steps and 0.967 with 3, against dense 1.269): "
             "in its own mask the 2-step low-res default is 0.85, 1.33, 0.81, 0.99 and 0.87 of dense on seeds 0 to 4, mean 0.97. Both say low-res does not add swim; this measure "
             "gives a smaller gain because it is a mean over the static background, not a p90, and because seed 1 is above dense. On seed 3 dense's camera barely moves "
             "(0.4 px a frame against 2.9), so that pair does not count.</p>"
             f"<p>Tool: <code>{esc(open(f'{S}/TOOL').read().strip()) if os.path.exists(f'{S}/TOOL') else ''}</code></p>")
    h.append("<h2>6. What the code does</h2><ul><li>Low-res first steps run on text jobs only: a job with a start frame, a last frame or a reference is denoised at full "
             f"size (<code>{PIPE}</code>, <code>_denoise_lowres</code>).</li><li>On the served commit 372c0cd84cd Mystic has no Sol default. On the tip 1422dcc51df it takes the "
             "10Eros-Max one (3 dense + 5 sparse of 8 steps) up to 10 s, but only on a pipeline built for text and image jobs: <code>_requested_sol_schedule</code> turns a "
             "preset on by default only on the task it was measured on. On a reference-task pipeline the tip's default is dense: in this task's job 190 all 14 clips rendered "
             "with no switch set are the same files (md5) as the dense ones. Which task sulphur's Mystic and Turbo workers build decides whether default (a) reaches their "
             "start-frame and reference jobs at all; this task did not verify that.</li>"
             "<li>Sulphur's \"ours 8 steps\" clips are dense; its \"+ Sol\" clips set <code>H3_SOL_ATTN=1</code>, as this task's Sol clips do.</li></ul>")
    return "\n".join(h) + "\n"


def main():
    table, pairs, eye = build()
    status = open(f"{D}/STATUS").read().strip() if os.path.exists(f"{D}/STATUS") else ""
    tmp = f"{OUT_S}/index.html.new"
    open(tmp, "w").write(page(table, eye, status))
    os.replace(tmp, f"{OUT_S}/index.html")
    open(f"{OUT_D}/table.md", "w").write(text_tables(table))
    keep = [{k: v for k, v in r.items() if k not in ("ev", "sidep")} | {"worst": r["worst"]["label"] if r.get("worst") else None} for r in table]
    json.dump(dict(cells=keep, defaults=default_table(table)), open(f"{OUT_D}/table.json", "w"), indent=1)
    print(text_tables(table))


if __name__ == "__main__":
    main()
