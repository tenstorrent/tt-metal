#!/usr/bin/env python3
"""Task 2019: RULE.md's lines applied to one arm's rows, mechanically (no clip is opened; judge1971.py's line()).

python judge2019.py ARM [--first] [--vbench FILE ...] [--look FILE]
Reads read/ARM/: flk-ARM.jsonl (flk2019.py), bg-ARM.jsonl (bg2019.py), rows-ARM.jsonl (pic2019.py measure),
snd-ARM.jsonl (snd2019.py), flkframes/<tag>.json, and out/<job>/ARM/rows.jsonl for the seconds. Left = arm A of job j1
(the reference, same noise), right = the arm. One table a scene, then the verdict of the arm on that scene.

A per-seed line: the arm's value minus A's, against the bar (A's sample SD over the scene's seeds unless the rule
fixes it), in the direction that is worse. 'x bar' = that difference over the bar (overbar1971.py's value over bar).
The pass sentence of RULE.md: a scene passes when no line misses on more than one seed, no miss is at 1.5 times its bar
or more, the background stays inside its limits and the look passes on each seed. A line that is on the seeds' mean
(VBench) has no one-seed allowance: its miss is a miss of the scene. What is not measured yet (VBench, look, speech by
ear) is 'pending' and holds the verdict back; it never turns into a pass.

--first: only the first stage (flicker on the common mask, background), from flk / bg files alone; writes
read/FIRST-ARM.txt. Without it: read/TABLE-ARM.txt and read/rows-ARM.json.
--vbench: JSON (list or dict of rows), JSON lines, score logs with `VB {json}` lines, or TSV with a header; a row is
matched to its clip by arm / scene / seed fields or by '<arm>-<scene>-s<seed>' in any of its text fields or in the file
name. Default: read/vbench* and score/*.log. --look: TSV 'scene seed look|speech pass|miss note' (default
read/look-ARM.tsv)."""
import argparse
import csv
import glob
import json
import re
import statistics as st
import time
from pathlib import Path

import lay2019 as lay
import secs2019

DIMS = ("subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality")
FR = ("0", "8", "24", "120")
OVER = 1.5  # a miss at this many times its bar or more fails the scene
CHAIN = (
    ("C", "LoFi feed-forward (C against A)"),
    ("C2", "balanced pins (C2 against C)"),
    ("B", "LoFi attention (B against C2)"),
)


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def f(v, n=3):
    return "-" if v is None else ("%." + str(n) + "f") % v


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def get(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def load(arm):
    R = lay.D / "read" / arm
    d = {}
    for r in jl(R / ("rows-%s.jsonl" % arm)):
        d.setdefault(r["tag"], {}).update(pic=r, bg=r.get("bg"))
    for r in jl(R / ("flk-%s.jsonl" % arm)):
        d.setdefault(r["tag"], {})["flk"] = r
    for r in jl(R / ("bg-%s.jsonl" % arm)):
        d.setdefault(r["tag"], {})["bg"] = r["bg"]
    for r in jl(R / ("snd-%s.jsonl" % arm)):
        d.setdefault(r["tag"], {})["snd"] = r
    for p in sorted((R / "flkframes").glob("*.json")):
        j = json.loads(p.read_text())
        d.setdefault(p.stem, {})["frames"] = {
            k: j[k] for k in ("line_left", "line_right", "line_diff", "worst_step_any", "worst_step_of_the_line")
        }
    return d


def keys_pair(arm, scene, seed):
    """Raw luma of frames 0/8/24/120/242 before the encode: PSNR and PCC of the arm against A (first pass)."""
    a, b = lay.f("ykeys", lay.REF_JOB, lay.REF, scene, seed, "npy"), lay.f(
        "ykeys", lay.job_of(arm), arm, scene, seed, "npy"
    )
    if not (a.exists() and b.exists()):
        return None
    import numpy as np

    x, y = np.load(a).astype(np.float32), np.load(b).astype(np.float32)
    if x.shape != y.shape:
        return None
    mse = ((x - y) ** 2).mean((1, 2), dtype=np.float64)
    ps = np.where(mse > 0, 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12)), 99.0)
    return {
        "psnr": [round(float(v), 2) for v in ps],
        "pcc": round(float(np.corrcoef(x.ravel()[::4], y.ravel()[::4])[0, 1]), 5),
        "mean": [[round(float(v), 2) for v in x.mean((1, 2))], [round(float(v), 2) for v in y.mean((1, 2))]],
    }


# ---- VBench rows -------------------------------------------------------------------------------------------------
def vb_records(path):
    p = Path(path)
    text = p.read_text(errors="replace")
    try:
        j = json.loads(text)
        if isinstance(j, dict):
            for k in ("rows", "clips", "results"):
                if isinstance(j.get(k), list):
                    j = j[k]
                    break
        if isinstance(j, dict):
            j = (
                [dict(v, _key=k) for k, v in j.items() if isinstance(v, dict)]
                if all(isinstance(v, dict) for v in j.values())
                else [j]
            )
        return [r for r in j if isinstance(r, dict)]
    except ValueError:
        pass
    head = text.splitlines()[0] if text.strip() else ""
    if any(d in head for d in DIMS) and not head.lstrip().startswith("{"):
        return [dict(r) for r in csv.DictReader(text.splitlines(), delimiter="\t" if "\t" in head else ",")]
    out = []
    for l in text.splitlines():
        l = l[l.index("VB {") + 3 :] if "VB {" in l else l.strip()
        if l.startswith("{"):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def vbench(files, arms):
    """{backend: {(arm, scene, seed): {dim: value}}}, backend 'device' or 'cpu'."""
    pat = re.compile(
        r"(?<![A-Za-z0-9])(%s)-(%s)-s(\d+)" % ("|".join(sorted(arms, key=len, reverse=True)), "|".join(lay.SCENES))
    )
    out = {"device": {}, "cpu": {}}
    for path in files:
        for r in vb_records(path):
            for k in ("scores", "vbench", "dims"):
                if isinstance(r.get(k), dict):
                    r = dict(r, **r[k])
            try:
                vals = {d: float(r[d]) for d in DIMS if r.get(d) not in (None, "")}
            except (TypeError, ValueError):
                continue
            if not vals:
                continue
            key = None
            if r.get("arm") in arms and r.get("scene") in lay.SCENES and r.get("seed") not in (None, ""):
                key = (r["arm"], r["scene"], int(r["seed"]))
            else:
                for s in [v for v in r.values() if isinstance(v, str)] + [Path(path).name]:
                    m = pat.search(s)
                    if m:
                        key = (m.group(1), m.group(2), int(m.group(3)))
                        break
            if key:
                cpu = "cpu" in str(r.get("backend", "")).lower() or Path(path).name.startswith("cpu")
                out["cpu" if cpu else "device"].setdefault(key, {}).update(vals)
    return out


# ---- one scene ---------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, arm, scene, data):
        self.arm, self.scene = arm, scene
        self.seeds = [s for s in lay.SEEDS if lay.tag(arm, scene, s) in data]
        self.c = [data[lay.tag(arm, scene, s)] for s in self.seeds]
        self.rows, self.fails, self.letter, self.pending, self.misses, self.after = [], [], [], [], [], []
        self.state = {}
        if len(self.seeds) < len(lay.SEEDS):
            self.pending.append(
                "only %d of %d seeds read (%s): the bars need arm A's %d seeds"
                % (len(self.seeds), len(lay.SEEDS), " ".join("s%d" % s for s in self.seeds) or "none", len(lay.SEEDS))
            )

    def sec(self, title):
        self.rows.append({"sec": title})

    def row(self, name, a=None, b=None, d=None, bar="", over="", res=""):
        self.rows.append({"line": name, "A": a, "arm": b, "diff": d, "bar": bar, "over": over, "result": res})

    def info(self, name, lv=None, rv=None, n=2, res="row", pair=None):
        """A row that is not judged. pair: one value a seed (of the pair), shown in the diff column."""
        s = lambda v: None if v is None else [x if isinstance(x, str) else f(x, n) for x in v]
        d = pair
        if pair is None and lv and rv and all(isinstance(x, (int, float)) for x in list(lv) + list(rv)):
            d = ["%+.*f" % (n, y - x) for x, y in zip(lv, rv)]
        self.row(name, s(lv), s(rv), s(d), res=res)

    def line(self, name, lv, rv, worse, n=2, bar=None, judged=True, note="", key=None):
        """worse: +1 a higher arm value is worse, -1 a lower one, 0 either way. bar None: A's SD over the seeds."""
        if not lv or any(v is None for v in list(lv) + list(rv)):
            self.row(name, res="not measured")
            if judged:
                self.pending.append(name + ": not measured")
            return None
        b = sd(lv) if bar is None else bar
        d = [y - x for x, y in zip(lv, rv)]
        w = [x * worse if worse else abs(x) for x in d]
        bad = [i for i, x in enumerate(w) if x > b + 1e-9]
        over = [(x / b if b > 0 else float("inf")) if x > 0 else 0.0 for x in w]
        ov = ["%.2f" % o if o != float("inf") else "bar 0" for o in over]
        if not bad:
            res, state = ("pass" if judged else "row"), "holds"
        else:
            res = ("MISS " if judged else "row; over the bar on ") + ",".join("s%d" % self.seeds[i] for i in bad)
            state = "MISS" if len(bad) > 1 or any(over[i] >= OVER for i in bad) else "letter miss"
        if judged:
            for i in bad:
                m = {
                    "line": name,
                    "seed": self.seeds[i],
                    "A": lv[i],
                    "arm": rv[i],
                    "diff": d[i],
                    "bar": b,
                    "over": None if b <= 0 else over[i],
                }
                self.misses.append(m)
                txt = "%s s%d: %s against A's %s, %+.*f, bar %s, %s" % (
                    name,
                    self.seeds[i],
                    f(rv[i], n),
                    f(lv[i], n),
                    n,
                    d[i],
                    f(b, n),
                    "%.2f times its bar" % over[i] if b > 0 else "the bar is 0",
                )
                if over[i] >= OVER:
                    self.fails.append(txt + " (%.1f times or more)" % OVER)
                elif len(bad) == 1:
                    self.letter.append(txt)
            if len(bad) > 1:
                self.fails.append(
                    "%s: misses on %d seeds (%s)"
                    % (name, len(bad), ", ".join("s%d %+.*f = %s x bar" % (self.seeds[i], n, d[i], ov[i]) for i in bad))
                )
            if key:
                self.state[key] = state
        self.row(
            name,
            [f(x, n) for x in lv],
            [f(x, n) for x in rv],
            ["%+.*f" % (n, x) for x in d],
            f(b, n) + note,
            " ".join(ov),
            res,
        )
        return state

    # the lines of the rule
    def flicker(self):
        fk = [c.get("flk") for c in self.c]
        if not fk or any(x is None for x in fk):
            self.row("flicker common mask", res="not measured")
            self.pending.append("flicker on the common mask: not measured")
            return
        self.line(
            "flicker common mask", [x["common"][0] for x in fk], [x["common"][1] for x in fk], +1, 4, key="flicker"
        )
        self.line("flicker own mask", [x["own"][0] for x in fk], [x["own"][1] for x in fk], +1, 4, judged=False)
        self.info(
            "still share of the frame",
            [x["share"]["left"] for x in fk],
            [x["share"]["right"] for x in fk],
            3,
            pair=["both %.3f" % x["share"]["both"] for x in fk],
        )

    def background(self):
        bg = [c.get("bg") for c in self.c]
        if not bg or any(x is None for x in bg):
            self.row("background ratio arm / A", res="not measured")
            self.pending.append("background: not measured")
            return
        ok = [bool(x.get("valid")) and x.get("ratio_mean") is not None for x in bg]
        sw = [get(x, "left", "swim_mean") for x in bg]
        sr = [get(x, "right", "swim_mean") for x in bg]
        ratio = [x.get("ratio_mean") for x in bg]
        swv = [v for v in sw if v is not None]
        spread = sd(swv) / st.mean(swv) if swv and st.mean(swv) else 0.0
        lo, hi = 1 - 2 * spread, min(1 + 2 * spread, 1.25)
        bad = [i for i, (x, k) in enumerate(zip(ratio, ok)) if k and x > hi + 1e-9]
        low = [i for i, (x, k) in enumerate(zip(ratio, ok)) if k and x < lo - 1e-9]
        nv = [i for i, k in enumerate(ok) if not k]
        res = "pass" if not bad else "MISS " + ",".join("s%d" % self.seeds[i] for i in bad)
        if low:
            res += " (below the band, less swim: %s)" % ",".join("s%d" % self.seeds[i] for i in low)
        if nv:
            res += " NOT VALID on " + ",".join("s%d" % self.seeds[i] for i in nv)
            self.pending.append(
                "background not valid on %s (%s): not judged there"
                % (",".join("s%d" % self.seeds[i] for i in nv), "; ".join(str(bg[i].get("why")) for i in nv))
            )
        for i in bad:
            self.fails.append(
                "background swim s%d: ratio %.3f over the limit %.3f (%.2f times the limit; A swim %s, arm swim %s)"
                % (self.seeds[i], ratio[i], hi, ratio[i] / hi, f(sw[i], 4), f(sr[i], 4))
            )
            self.misses.append(
                {
                    "line": "background ratio",
                    "seed": self.seeds[i],
                    "A": sw[i],
                    "arm": sr[i],
                    "diff": ratio[i],
                    "bar": hi,
                    "over": ratio[i] / hi,
                }
            )
        self.state["background"] = "MISS" if bad else ("not valid" if nv else "holds")
        self.row(
            "background ratio arm / A",
            None,
            None,
            [f(x, 3) for x in ratio],
            "%.3f to %.3f" % (lo, hi),
            " ".join("%.2f" % (x / hi) if x is not None else "-" for x in ratio),
            res,
        )
        self.info("background swim (A's SD / mean %.3f)" % spread, sw, sr, 4)

    def picture(self):
        L, R = lay.REF, self.arm
        pic = [c.get("pic") for c in self.c]
        if not pic or any(x is None for x in pic):
            self.row("picture rows", res="not measured")
            self.pending.append("picture and sound rows: not measured")
            return False
        self.line(
            "flick1923 still quarter",
            [get(r, L, "flick1923", "still_quarter") for r in pic],
            [get(r, R, "flick1923", "still_quarter") for r in pic],
            +1,
            4,
            judged=False,
        )
        fr_ = [c.get("frames") for c in self.c]
        if all(fr_):
            self.info(
                "largest flicker step: frame, arm - A",
                pair=["f%s %+.3f" % (x["worst_step_any"]["frame"], x["worst_step_any"]["diff"]) for x in fr_],
            )
        self.sec("picture against the start picture (frames 0 / 8 / 24 / 120)")
        haspic = all(get(r, L, "luma_fit") is not None and get(r, R, "luma_fit") is not None for r in pic)
        for fr in FR:
            self.line(
                "detail (lap) f" + fr, [get(r, L, "lap", fr) for r in pic], [get(r, R, "lap", fr) for r in pic], -1, 1
            )
            if haspic:
                self.line(
                    "hair share f" + fr,
                    [get(r, L, "bands", fr, "hair") for r in pic],
                    [get(r, R, "bands", fr, "hair") for r in pic],
                    -1,
                    3,
                )
                self.line(
                    "|luma - picture| f" + fr,
                    [abs(get(r, L, "luma_fit", fr)) for r in pic],
                    [abs(get(r, R, "luma_fit", fr)) for r in pic],
                    +1,
                    2,
                )
            else:
                self.line(
                    "hair abs f" + fr,
                    [get(r, L, "bands_abs", fr, "hair") for r in pic],
                    [get(r, R, "bands_abs", fr, "hair") for r in pic],
                    -1,
                    2,
                )
        if haspic:
            hs = lambda x: max(abs(x["luma_delta"][k]) for k in ("1", "2", "4", "8"))
            self.line(
                "head shift f1-8",
                [hs(r[L]) for r in pic],
                [hs(r[R]) for r in pic],
                +1,
                2,
                bar=1.0,
                note=" (1.0 grey level)",
            )
            j = lambda r, s, k, n: "/".join(f(get(r, s, k, fr), n) for fr in FR)
            self.info(
                "luma - picture, signed, f0/8/24/120",
                [j(r, L, "luma_fit", 1) for r in pic],
                [j(r, R, "luma_fit", 1) for r in pic],
            )
            sh = lambda r, s: "/".join(
                f(get(r, s, "lap", fr) / r[s]["pic_lap"], 2) if r[s].get("pic_lap") else "-" for fr in FR
            )
            self.info("detail as a share of the picture's", [sh(r, L) for r in pic], [sh(r, R) for r in pic])
        else:
            self.pending.append("no start picture in the pairs file: the lines against the picture are not judged")
        # sound
        self.sec("sound, by its own quality")
        so = [(get(r, L, "sound"), get(r, R, "sound")) for r in pic]
        if all(x and y for x, y in so):
            self.line(
                "loudness LUFS", [x["lufs"] for x, _ in so], [y["lufs"] for _, y in so], 0, 2, bar=1.0, note=" (1 LU)"
            )
            new = [i for i, (x, y) in enumerate(so) if y["clip_share"] > 0 and x["clip_share"] == 0]
            self.row(
                "clipping share",
                ["%.1e" % x["clip_share"] for x, _ in so],
                ["%.1e" % y["clip_share"] for _, y in so],
                None,
                "none new",
                "",
                "pass" if not new else "MISS " + ",".join("s%d" % self.seeds[i] for i in new),
            )
            for i in new:
                self.misses.append(
                    {
                        "line": "new clipping",
                        "seed": self.seeds[i],
                        "A": 0.0,
                        "arm": so[i][1]["clip_share"],
                        "diff": so[i][1]["clip_share"],
                        "bar": 0.0,
                        "over": None,
                    }
                )
            if len(new) > 1:
                self.fails.append(
                    "new clipping on %d seeds (%s)" % (len(new), ", ".join("s%d" % self.seeds[i] for i in new))
                )
            elif new:
                self.letter.append(
                    "new clipping s%d: share %.1e, A has none (no bar)"
                    % (self.seeds[new[0]], so[new[0]][1]["clip_share"])
                )
            self.info("peak", [x["peak"] for x, _ in so], [y["peak"] for _, y in so], 3)
            self.info("noise floor dBFS", [x["floor_dbfs"] for x, _ in so], [y["floor_dbfs"] for _, y in so], 2)
            self.info("RMS dBFS", [x["rms_dbfs"] for x, _ in so], [y["rms_dbfs"] for _, y in so], 2)
        else:
            self.row("loudness LUFS", res="not measured")
            self.pending.append("sound: no raw sound read")
        sn = [c.get("snd") for c in self.c]
        if all(sn) and all(get(x, L, "side_mid_db") is not None and get(x, R, "side_mid_db") is not None for x in sn):
            self.info(
                "side against mid dB (speech frames)",
                [x[L]["side_mid_db"] for x in sn],
                [x[R]["side_mid_db"] for x in sn],
                2,
            )
            self.info(
                "side against mid dB (whole track)",
                [x[L]["side_mid_all_db"] for x in sn],
                [x[R]["side_mid_all_db"] for x in sn],
                2,
            )
            self.info("left / right correlation", [x[L]["lr_corr"] for x in sn], [x[R]["lr_corr"] for x in sn], 4)
            self.info(
                "share of frames with speech energy",
                [x[L]["speech_frames"] for x in sn],
                [x[R]["speech_frames"] for x in sn],
                3,
            )
        else:
            self.row("side against mid", res="not measured (mono track or snd2019.py not run)")
        # first pass
        self.sec("first pass against A (rows, not judged)")
        pr = [r["pair"] for r in pic]
        self.info("PSNR mean dB (mp4)", pair=[f(p["psnr_mean"], 2) for p in pr])
        self.info("PSNR worst dB (frame)", pair=["%s (f%d)" % (f(p["psnr_min"], 2), p["worst_frame"]) for p in pr])
        self.info("PSNR at f0/8/24/120", pair=["/".join(f(get(p, "psnr_at", fr), 1) for fr in FR) for p in pr])
        self.info("PCC", pair=[f(p["pcc"], 4) for p in pr])
        self.info("audio cosine", pair=[f(p.get("audio_cosine"), 4) for p in pr])
        ky = [keys_pair(self.arm, self.scene, s) for s in self.seeds]
        if all(ky):
            self.info("raw luma PSNR f0/8/24/120/242", pair=["/".join(f(v, 1) for v in k["psnr"]) for k in ky])
            self.info("raw luma PCC (5 frames)", pair=[f(k["pcc"], 4) for k in ky])
            for c, k in zip(self.c, ky):
                c["ykeys"] = k
        return True

    def vb(self, rows, given):
        self.sec("VBench (seeds' mean; bar = A's mean - A's seed SD)")
        L, R = lay.REF, self.arm
        dev, cpu = rows["device"], rows["cpu"]
        ka, kb = [(L, self.scene, s) for s in self.seeds], [(R, self.scene, s) for s in self.seeds]
        full = lambda t: len(self.seeds) == len(lay.SEEDS) and all(
            k in t and all(d in t[k] for d in DIMS) for k in ka + kb
        )
        if not full(dev) and full(cpu):
            dev, cpu = cpu, {}
            self.after.append("VBench: CPU rows only")
        if not full(dev):
            have = sum(k in dev for k in ka + kb)
            self.row(
                "VBench",
                res="pending (%d of %d clip rows%s)" % (have, 2 * len(lay.SEEDS), "" if given else "; no file given"),
            )
            self.pending.append("VBench: pending")
            return
        for dim in DIMS:
            t, tag = dev, ""
            x, y = [t[k][dim] for k in ka], [t[k][dim] for k in kb]
            bar = st.mean(x) - sd(x)
            if abs(st.mean(y) - bar) < 0.002 and sd(x) > 0 and cpu is not dev:
                if full(cpu):
                    t, tag = cpu, " [CPU rescore: within 0.002 of its bar on the device]"
                    x, y = [t[k][dim] for k in ka], [t[k][dim] for k in kb]
                    bar = st.mean(x) - sd(x)
                else:
                    self.row(
                        "VB " + dim,
                        [f(v, 4) for v in x],
                        [f(v, 4) for v in y],
                        ["mean %+.4f" % (st.mean(y) - st.mean(x))],
                        f(bar, 4),
                        "",
                        "NEAR: within 0.002 of its bar, CPU rescore pending",
                    )
                    self.pending.append("VBench %s: within 0.002 of its bar, CPU rescore pending" % dim)
                    continue
            mx, my = st.mean(x), st.mean(y)
            under = (mx - my) / sd(x) if sd(x) > 0 else None
            res = "pass" if my >= bar - 1e-12 else "MISS"
            if res == "MISS":
                self.fails.append(
                    "VBench %s: arm mean %.4f under the bar %.4f (A mean %.4f, SD %.4f%s)"
                    % (
                        dim,
                        my,
                        bar,
                        mx,
                        sd(x),
                        "; %.2f SD under A's mean" % under if under is not None else "; A's SD is 0",
                    )
                )
                self.misses.append(
                    {
                        "line": "VBench " + dim,
                        "seed": None,
                        "A": mx,
                        "arm": my,
                        "diff": my - mx,
                        "bar": sd(x),
                        "over": under,
                    }
                )
            self.row(
                "VB " + dim,
                [f(v, 4) for v in x],
                [f(v, 4) for v in y],
                ["mean %+.4f" % (my - mx)],
                "%.4f" % bar,
                "%.2f" % under if under is not None and under > 0 else "",
                res + tag,
            )

    def look(self, rows, path):
        self.sec("look and speech (by eye and ear: read/look-%s.tsv)" % self.arm)
        for what, text in (("look", "look: worst frame and 2x crops"), ("speech", "speech is there (by ear)")):
            got = {s: rows.get((self.scene, s, what)) for s in self.seeds}
            cell = [got[s][0] if got[s] else "pending" for s in self.seeds]
            bad = [s for s in self.seeds if got[s] and got[s][0] == "miss"]
            wait = [s for s in self.seeds if not got[s]]
            self.row(
                text,
                None,
                None,
                cell,
                "",
                "",
                "MISS " + ",".join("s%d" % s for s in bad) if bad else ("pending" if wait else "pass"),
            )
            for s in bad:
                self.fails.append("%s s%d: miss (%s)" % (what, s, got[s][1] or "no note"))
            if wait:
                self.pending.append("%s: pending on %s" % (what, ",".join("s%d" % s for s in wait)))

    def verdict(self, first=False):
        what = "first stage (flicker, background)" if first else "verdict"
        if self.fails:
            v = "MISS"
        elif self.pending:
            v = "NO VERDICT YET (nothing measured fails)"
        else:
            v = "PASS" if not first else "HOLDS"
        L = ["%s, arm %s, scene %s: %s" % (what, self.arm, self.scene, v)]
        L += ["  fails: " + x for x in self.fails]
        L += [
            "  miss by the letter, one seed, under %.1f times its bar (does not fail the scene): %s" % (OVER, x)
            for x in self.letter
        ]
        L += ["  pending: " + x for x in self.pending]
        L += ["  note: " + x for x in self.after]
        self.v = v
        return L

    def table(self):
        cols = ("line", "A", "arm", "diff", "bar", "over", "result")
        head = {
            "line": "line",
            "A": "A " + " ".join("s%d" % s for s in self.seeds),
            "arm": "%s " % self.arm + " ".join("s%d" % s for s in self.seeds),
            "diff": "arm - A",
            "bar": "bar",
            "over": "x bar",
            "result": "result",
        }
        cell = lambda r, k: " ".join(r[k]) if isinstance(r.get(k), list) else (r.get(k) or "")
        wide = (
            lambda r: "line" in r and max(len(cell(r, k)) for k in ("A", "arm", "diff")) > 26
        )  # several values a seed
        body = [r for r in self.rows if "line" in r and not wide(r)]
        w = {k: max([len(head[k])] + [len(cell(r, k)) for r in body]) for k in cols}
        fmt = lambda g: " | ".join(g(k).ljust(w[k]) for k in cols).rstrip()
        L = [fmt(lambda k: head[k]), "-+-".join("-" * w[k] for k in cols)]
        for r in self.rows:
            if not wide(r):
                L.append("-- %s" % r["sec"] if "sec" in r else fmt(lambda k: cell(r, k)))
        more = [r for r in self.rows if wide(r)]
        if more:
            L.append(
                "-- rows with several values a seed (not judged), seeds %s" % " ".join("s%d" % s for s in self.seeds)
            )
            for r in more:
                L.append("%s:" % r["line"])
                L += [
                    "    %-8s %s" % (name, "   ".join(r[k]) if isinstance(r[k], list) else r[k])
                    for k, name in (("A", "A"), ("arm", self.arm), ("diff", "arm - A"))
                    if r.get(k)
                ]
        return L


def naming(arm):
    """Which setting breaks flicker / background, from the first-stage states of the arms read so far."""
    states = {}
    for a, _ in CHAIN:
        p = lay.D / "read" / a / ("first-%s.json" % a)
        if p.exists():
            states[a] = json.loads(p.read_text())
    if not states:
        return []
    L = [
        "Setting that breaks flicker or background (arms read so far: %s; C adds LoFi feed-forward to A, C2 adds balanced pins to C, B adds LoFi attention to C2):"
        % " ".join(states)
    ]
    for scene in lay.SCENES:
        for what in ("flicker", "background"):
            s = {a: get(states, a, scene, what) for a, _ in CHAIN}
            txt = ", ".join("%s %s" % (a, s[a] or "not read") for a, _ in CHAIN)
            first = next((i for i, (a, _) in enumerate(CHAIN) if s[a] == "MISS"), None)
            if first is None:
                why = "nothing breaks it in the arms read"
            else:
                gap = [a for a, _ in CHAIN[:first] if s[a] is None]
                why = (
                    "broken by %s" % CHAIN[first][1]
                    if not gap
                    else "%s misses; the setting is not isolated until %s %s read"
                    % (CHAIN[first][0], " and ".join(gap), "is" if len(gap) == 1 else "are")
                )
            L.append("  %s %s: %s -> %s" % (scene, what, txt, why))
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--vbench", nargs="*")
    ap.add_argument("--look")
    a = ap.parse_args()
    arm, D = a.arm, lay.D
    data = load(arm)
    R = lay.read_dir(arm)
    vfiles = (
        a.vbench
        if a.vbench
        else sorted(glob.glob(str(D / "read" / "vbench*"))) + sorted(glob.glob(str(D / "score" / "*.log")))
    )
    vrows = vbench([p for p in vfiles if Path(p).is_file()], sorted(set(lay.JOB) | {arm}))
    lp = Path(a.look) if a.look else D / "read" / ("look-%s.tsv" % arm)
    looks = {}
    if lp.exists():
        for l in lp.read_text().splitlines():
            c = [x.strip() for x in l.split("\t")]
            if len(c) >= 4 and not l.startswith("#") and c[1].lstrip("s").isdigit():
                looks[(c[0], int(c[1].lstrip("s")), c[2].lower())] = (c[3].lower(), c[4] if len(c) > 4 else "")
    out = [
        "Task 2019: arm %s (%s) against arm A (%s) of job %s, same noise. Rule: RULE.md (final)."
        % (arm, lay.LABEL.get(arm, arm), lay.LABEL["A"], lay.REF_JOB),
        "Read %s on blx04 with task 1971's measure code (pic2019 / flk2019 / h3tools); bars from arm A's seeds of the same scene."
        % time.strftime("%Y-%m-%d %H:%M %Z"),
        "'x bar': the difference in the worse direction over its bar; a miss is over 1.00, %.1f or more fails the scene."
        % OVER,
        "",
    ]
    scenes, first = {}, {}
    for scene in lay.SCENES:
        S = Scene(arm, scene, data)
        scenes[scene] = S
        out.append(
            "== Scene %s, arm %s against A, seeds %s =="
            % (scene, arm, " ".join(str(s) for s in S.seeds) or "none read")
        )
        if not S.seeds:
            S.pending.append("no pair read")
            out += S.verdict(a.first) + [""]
            continue
        S.sec("first: still-pixel flicker and background")
        S.flicker()
        S.background()
        first[scene] = dict(S.state)
        if not a.first:
            if S.picture():
                pass
            S.vb(vrows, bool(vfiles))
            S.look(looks, lp)
        out += S.table() + [""] + S.verdict(a.first) + [""]
    (R / ("first-%s.json" % arm)).write_text(json.dumps(first, indent=1))
    out += naming(arm)
    if not a.first:
        out.append("")
        try:
            b = secs2019.both(arm)
            out.append(secs2019.text(arm, b))
        except Exception as e:  # rows.jsonl not pulled yet
            b = {"error": repr(e)}
            out.append("Seconds: not read (%r)" % e)
        out += ["", "Verdicts (RULE.md's pass sentence):"]
        out += [
            "  arm %s, scene %s: %s%s" % (arm, s, S.v, "" if not S.fails else " (%d fails listed above)" % len(S.fails))
            for s, S in scenes.items()
        ]
        out.append("  Look material: %s/%s/" % (lay.LOOK, arm))
        js = {
            "arm": arm,
            "ref": lay.REF,
            "ref_job": lay.REF_JOB,
            "made": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "over": OVER,
            "scenes": {
                s: {
                    "seeds": S.seeds,
                    "verdict": S.v,
                    "fails": S.fails,
                    "letter_misses": S.letter,
                    "pending": S.pending,
                    "misses": S.misses,
                    "state": S.state,
                    "table": [r for r in S.rows],
                }
                for s, S in scenes.items()
            },
            "seconds": b,
            "clips": data,
            "vbench": {k: {"-".join(map(str, kk)): v for kk, v in t.items()} for k, t in vrows.items()},
        }
        (D / "read" / ("rows-%s.json" % arm)).write_text(json.dumps(js, indent=1))
    text = "\n".join(out) + "\n"
    (D / "read" / (("FIRST-%s.txt" if a.first else "TABLE-%s.txt") % arm)).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
