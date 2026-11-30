#!/usr/bin/env python3
"""post1060.py <hf|lx> | tables | place <clip> <fur x> <fur y> <edge x> <edge y>: the CPU step of t1060 for one model, started by chain1060.sh once that model's main clips are on
disk (as `fasth3-cpu python -I post1060.py <label>`). Rerunnable: what is on disk is kept, so a later run (the ltx-rt
exact arm has arrived, a window was placed by hand) only adds what is new and rewrites the tables.

Per seed (42, 43) and main clip main-<label>-c4-s<seed> (raw yuv420p frames written by drive_t1060.py):
  1. two exports of those same frames by ltx-rt's exporter (ltxrt_video.py, a copy of origin/ltx-rt's
     models/tt_dit/utils/video.py): lossless (LTX_EXPORT_LOSSLESS=1, x264 qp 0) and the /v1 export (ultrafast crf 20,
     no sharpen);
  2. the start noise against row 1's (sha256 of the bytes);
  3. luma PSNR per frame of main against each ltx-rt arm row 1 has rendered (raw frames against raw frames);
  4. the fur and shelf-edge windows (RULE.txt, addendum a), then finenoise.py and bandnoise.py (the chat agent's tools,
     unchanged) on main's lossless clip and, in its own window, on each ltx-rt arm's lossless clip;
  5. a look.py sheet at the fur and one at the shelf edge (Chili and our Mystic 8 dense control first);
  6. the verdict of RULE.txt, table-<label>.json, ROW2.txt, index.html, and lines starting `NOTE: ` that the chain sends
     as notes.
Writes only under /home/smarton/fasth3/data/t1060 and the results folder; reads row 1's folders and the tools.
T1060_R and T1060_OUT move the two folders for a dry run on stand-in clips.
"""
import hashlib
import html
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

P = Path("/home/smarton/fasth3/tt-metal/tt-project")
D = P / "t1060"
R = Path(os.environ.get("T1060_R", "/home/smarton/fasth3/data/t1060"))
OUT = Path(os.environ.get("T1060_OUT", "/home/smarton/fasth3/private/fine-noise/row2-main"))
R1 = Path("/home/smarton/fasth3/data/t1059")
ROW1_TXT = Path("/home/smarton/fasth3/private/fine-noise/row1-ltx-rt/ROW1.txt")
MEAS, MEAS1 = R / "meas", R1 / "meas"
C = Path("/home/smarton/chat-run")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
SHA, SHA1 = "a98a1131f38f", "8f79ff9811f4"
W, H, T = 1344, 768, 243
FUR = 128
SEEDS = (42, 43)
CHILI_T, CHILI_F, CHILI_A, MYSTIC_F = 0.447, 2.13, 3.27, 3.62
CHILI = (C / "ref/chili-slo-ex4-t2v-10s_42.mp4", (300, 480), (150, 20))
MYSTIC = (Path("/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/mysticd-ctl-c4-s42.mp4"), (330, 510), (250, 100))
MODEL = {"hf": "HyperFlow 8 forwards", "lx": "LightX2V 4 forwards"}
CELL = {"hf": "hyperflow-main", "lx": "lightx2v-main"}
ARMS = (("exact", "dense"), ("served", "dense"), ("served", "default"))  # ltx-rt arms, the reference first
ARM = {
    ("exact", "dense"): ("all-dense", "exact (agmm accurate, HiFi4 matmuls, step cache off)", "eager, bucketed length"),
    ("served", "dense"): ("all-dense", "served (the tree's defaults)", "eager, bucketed length"),
    ("served", "default"): ("tree default (low-res first forwards and Sol where the tree turns them on)", "served (the tree's defaults)", "eager, bucketed length"),
}
MAIN_ARM = ("all-dense (main has no other mode)", "main's defaults (agmm balanced)", "eager, dynamic length")
WINDOWS, WINDOWS1 = D / "windows.json", P / "t1059" / "windows.json"
if "T1060_R" in os.environ:
    WINDOWS = R / "windows.json"


def say(text):
    print(text, flush=True)


def now_pst():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def tool(script, *args):
    p = subprocess.run([PY, "-I", str(C / script), *map(str, args)], capture_output=True, text=True, cwd=MEAS)
    if p.returncode != 0:
        raise RuntimeError(f"{script} rc {p.returncode}: {p.stderr[-400:]}")
    return p.stdout


def last_json(text):
    return json.loads([line for line in text.splitlines() if line.startswith("{")][-1])


def cached(path, make):
    if path.exists() and path.stat().st_size > 2:
        return last_json(path.read_text())
    rec = last_json(make())
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec) + "\n")
    os.replace(tmp, path)
    return rec


def pair(rec):
    f, rest = rec["b1"].split("/")
    return float(f), float(rest.split("=")[0])


def tex(clip, key):
    """finenoise.py tex_ratio of a clip; row 1's file of the same clip and export is reused."""
    for m in (MEAS1, MEAS):
        f = m / f"{key}.tex.json"
        if f.exists() and f.stat().st_size > 2:
            return last_json(f.read_text())["tex_ratio"]
    return cached(MEAS / f"{key}.tex.json", lambda: tool("finenoise.py", clip))["tex_ratio"]


def band(clip, key, win=None):
    """bandnoise.py b1 (1-3 px) flicker and amount: the whole frame, or the 128x128 window at `win`."""
    if win is None:
        for m in (MEAS1, MEAS):
            f = m / f"{key}.band-whole.json"
            if f.exists() and f.stat().st_size > 2:
                return pair(last_json(f.read_text()))
        return pair(cached(MEAS / f"{key}.band-whole.json", lambda: tool("bandnoise.py", clip)))
    x, y = win
    return pair(cached(MEAS / f"{key}.band-fur@{x}_{y}.json", lambda: tool("bandnoise.py", f"{clip}@{x}:{y}:{FUR}:{FUR}")))


def luma(yuv, mp4):
    """(frames, H, W) uint8 luma: the raw frames when they are on disk, else the lossless clip decoded."""
    if yuv.exists() and yuv.stat().st_size == T * W * H * 3 // 2:
        return np.memmap(yuv, np.uint8, "r", shape=(T, H * 3 // 2, W))[:, :H]
    if mp4.exists():
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    return None


def psnr(a, b):
    out = []
    for i in range(min(len(a), len(b))):
        mse = float(np.mean((a[i].astype(np.float32) - b[i].astype(np.float32)) ** 2))
        out.append(99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse)))
    return out


def exports(name, frames, rec):
    los, v1 = OUT / "clips" / "lossless" / f"{name}.mp4", OUT / "clips" / f"{name}.mp4"
    if los.exists() and v1.exists():
        return los, v1
    import torch

    spec = importlib.util.spec_from_file_location("ltxrt_video", D / "ltxrt_video.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ltxrt_video"] = mod
    spec.loader.exec_module(mod)
    video = np.fromfile(frames / f"{name}.yuv", np.uint8).reshape(T, H * 3 // 2, W)
    audio = mod.Audio(waveform=torch.from_numpy(np.load(frames / f"{name}.audio.npy")), sampling_rate=int(rec["sampling_rate"]))
    for path, env in ((los, {"LTX_EXPORT_LOSSLESS": "1"}), (v1, {})):
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        for k in [k for k in os.environ if k.startswith("LTX_EXPORT_")]:
            os.environ.pop(k)
        os.environ.update(env)
        tmp = path.with_name(f".{name}.tmp{os.getpid()}.mp4")
        mod.export_video_audio_yuv(video, str(tmp), fps=int(rec["fps"]), audio=audio)
        os.environ.pop("LTX_EXPORT_LOSSLESS", None)
        Path(str(tmp) + ".audio.npy").unlink(missing_ok=True)  # the raw waveform is already in frames/
        os.replace(tmp, path)
    return los, v1


def still(clip, name):
    out = MEAS / "stills" / f"{name}-f100.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([PY, "-I", str(P / "t1059" / "still1059.py"), str(clip), str(out), "100"], capture_output=True, text=True, check=True)
    return out


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def match(ref, own, win, size):
    """Where the ltx-rt window (frame-100 luma `ref` at `win`) lies in main's frame 100: (x, y), score."""
    import cv2

    a, b = (cv2.GaussianBlur(np.ascontiguousarray(f).astype(np.float32), (0, 0), 3) for f in (ref, own))
    x, y = win
    x0, y0, x1, y1 = max(0, x - 96), max(0, y - 96), min(W, x + size + 96), min(H, y + size + 96)
    res = cv2.matchTemplate(b[y0:y1, x0:x1], a[y : y + size, x : x + size], cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return (x0 + loc[0], y0 + loc[1]), float(score)


def windows(name, own, refs):
    """Main's fur and edge windows: its own entry (windows.json), else matched from the first ltx-rt arm that has one."""
    mine = load(WINDOWS)
    if name in mine and "fur" in mine[name]:
        return mine[name]
    theirs, rec = load(WINDOWS1), {}
    for ref_name, ref_luma in refs:
        w = theirs.get(ref_name)
        if not w or ref_luma is None or len(ref_luma) <= 100:
            continue
        for kind, size in (("fur", FUR), ("edge", 96)):
            at, sc = match(ref_luma[100], own[100], w[kind], size)
            if sc > rec.get(f"{kind}_score", -2):
                rec.update({f"{kind}_score": round(sc, 3), f"{kind}_from": ref_name, f"{kind}_from_at": w[kind], f"{kind}_match": list(at)})
    if not rec:
        return mine.get(name, {})
    for kind in ("fur", "edge"):
        if rec[f"{kind}_score"] >= 0.6:
            rec[kind] = rec[f"{kind}_match"]
    rec["placed"] = now_pst()
    mine = load(WINDOWS)
    mine[name] = {**rec, **mine.get(name, {})}  # a window placed by a look stays
    tmp = WINDOWS.with_name(WINDOWS.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(mine, indent=1) + "\n")
    os.replace(tmp, WINDOWS)
    return mine[name]


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def klass(f):
    """Row 1's line on the fur flicker F."""
    if f is None:
        return "-"
    return "absent" if f <= CHILI_F else "weaker" if f < (CHILI_F + MYSTIC_F) / 2 else "yes"


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def fp(p):
    return "-" if not p or p[0] is None else f"{p[0]:.2f} / {p[1]:.2f}"


def score(label):
    """Measures of one model: its main clips and the ltx-rt arms beside them. Returns the table dict."""
    main_dir = R / "out" / f"{SHA}-{label}"
    recs = {}
    if (main_dir / "results.jsonl").exists():
        for line in (main_dir / "results.jsonl").read_text().splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                recs[r["clip"]] = r
    table = {"label": label, "model": MODEL[label], "written": now_pst(), "seeds": {}, "main_sha": SHA, "ltxrt_sha": SHA1}
    MEAS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        name = f"main-{label}-c4-s{seed}"
        yuv = main_dir / "frames" / f"{name}.yuv"
        if name not in recs or not yuv.exists():
            table["seeds"][str(seed)] = {"name": name, "missing": "main clip not rendered"}
            continue
        rec = recs[name]
        if rec.get("frames_shape") != [T, H * 3 // 2, W] or rec.get("frames_dtype") != "uint8":
            raise SystemExit(f"{name}: frames are {rec.get('frames_shape')} {rec.get('frames_dtype')} ({rec.get('video_format')}), not yuv420p {T}x{H}x{W}")
        los, v1 = exports(name, main_dir / "frames", rec)
        own = luma(yuv, los)
        row = {"name": name, "forwards": rec.get("forwards"), "sigmas": rec.get("sigmas"), "call_s": rec.get("call_s"), "step_t": rec.get("step_t"), "marks": rec.get("marks"), "host": rec.get("host")}
        # the start noise against row 1's
        mine = (rec.get("noise_sha256") or {}).get("video")
        theirs = None
        for folder in (R1 / "out" / f"{SHA1}-{label}-default" / "noise", R1 / "out" / f"{SHA1}-{label}-exact" / "noise", Path("/home/smarton/fasth3/private/fine-noise/noise")):
            f = folder / f"{label}-s{seed}.json"
            if f.exists():
                theirs = json.loads(f.read_text())["video"]["sha256_of_bytes"]
                break
        row["noise"] = {"main": mine, "ltxrt": theirs, "same": None if not (mine and theirs) else mine == theirs, "error": rec.get("noise_error")}
        # the ltx-rt arms that exist
        arms, refs = [], []
        for math, arm in ARMS:
            aname = f"{label}-{math}-{arm}-c4-s{seed}"
            adir = R1 / "out" / f"{SHA1}-{label}-{'default' if math == 'served' else 'exact'}"
            alos = adir / "lossless" / f"{aname}.mp4"
            if not alos.exists() or not (adir / f"{aname}.mp4").exists():
                continue
            al = luma(adir / "frames" / f"{aname}.yuv", alos)
            ps = psnr(own, al)
            under = [i for i, v in enumerate(ps) if v < 25]
            arms.append({"name": aname, "math": math, "arm": arm, "dir": str(adir), "psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(min(ps), 2), "psnr_min_frame": int(np.argmin(ps)), "psnr_f0": round(ps[0], 2), "psnr_f100": round(ps[100], 2), "first_under_25": under[0] if under else None, "frames_under_25": len(under)})
            refs.append((aname, al))
        # yardstick for rule 1: how far ltx-rt's own arms are from each other on the same noise
        row["arm_pairs"] = [{"a": refs[i][0], "b": refs[j][0], "psnr_mean": round(float(np.mean(psnr(refs[i][1], refs[j][1]))), 2)} for i in range(len(refs)) for j in range(i + 1, len(refs))]
        # windows before any measure of main's clip is read
        still(los, name)
        win = windows(name, own, refs)
        row["window"] = win
        row["T"] = tex(los, f"{name}.lossless")
        row["whole"] = band(los, f"{name}.lossless")
        row["fur"] = band(los, f"{name}.lossless", win["fur"]) if "fur" in win else None
        row["v1"] = {"T": tex(v1, f"{name}.v1"), "whole": band(v1, f"{name}.v1"), "fur": band(v1, f"{name}.v1", win["fur"]) if "fur" in win else None}
        row["class"] = klass(row["fur"][0]) if row["fur"] else "-"
        theirs_w = load(WINDOWS1)
        for a in arms:
            adir, aname = Path(a["dir"]), a["name"]
            alos = adir / "lossless" / f"{aname}.mp4"
            a["window"] = theirs_w.get(aname) or {}
            a["T"] = tex(alos, f"{aname}.lossless")
            a["whole"] = band(alos, f"{aname}.lossless")
            a["fur"] = band(alos, f"{aname}.lossless", a["window"]["fur"]) if "fur" in a["window"] else None
            a["class"] = klass(a["fur"][0]) if a["fur"] else "-"
            av1 = adir / f"{aname}.mp4"
            a["v1"] = {"T": tex(av1, f"{aname}.v1"), "whole": band(av1, f"{aname}.v1"), "fur": band(av1, f"{aname}.v1", a["window"]["fur"]) if "fur" in a["window"] else None}
            link(alos, OUT / "clips" / "ltx-rt" / "lossless" / f"{aname}.mp4")
            link(adir / f"{aname}.mp4", OUT / "clips" / "ltx-rt" / f"{aname}.mp4")
        row["arms"] = arms
        # sheets: Chili, our Mystic 8 dense control, the ltx-rt arms, main
        (OUT / "sheets").mkdir(parents=True, exist_ok=True)
        for kind, idx in (("fur", 1), ("edge", 2)):
            sheet = OUT / "sheets" / f"{label}-s{seed}-{kind}.png"
            specs = [f"chili s42={CHILI[0]}:{CHILI[idx][0]}:{CHILI[idx][1]}", f"mystic8d s42={MYSTIC[0]}:{MYSTIC[idx][0]}:{MYSTIC[idx][1]}"]
            for a in arms:
                if kind in a["window"]:
                    specs.append(f"ltx-rt {a['math']} {a['arm']}={a['dir']}/lossless/{a['name']}.mp4:{a['window'][kind][0]}:{a['window'][kind][1]}")
            if kind in win:
                specs.append(f"main s{seed}={los}:{win[kind][0]}:{win[kind][1]}")
            stamp = MEAS / f"{sheet.stem}.specs"
            if not sheet.exists() or not stamp.exists() or stamp.read_text() != "\n".join(specs):
                tool("look.py", sheet, *specs)
                stamp.write_text("\n".join(specs))
        link(MEAS / "stills" / f"{name}-f100.png", OUT / "stills" / f"{name}-f100-grid.png")
        plain = MEAS / "stills" / f"{name}-f100.png.plain.png"
        if plain.exists():
            link(plain, OUT / "stills" / f"{name}-f100.png")
        table["seeds"][str(seed)] = row
    table["verdict"] = verdict(table)
    tmp = OUT / f".table-{label}.tmp{os.getpid()}"
    tmp.write_text(json.dumps(table, indent=1) + "\n")
    os.replace(tmp, OUT / f"table-{label}.json")
    return table


def verdict(table):
    """RULE.txt rule 2 with addenda b and c, against the first ltx-rt arm both seeds have."""
    rows = [table["seeds"].get(str(s), {}) for s in SEEDS]
    if any("T" not in r for r in rows):
        return {"word": "open", "why": "a main clip is missing"}
    ref = next(((m, a) for m, a in ARMS if all(any(x["math"] == m and x["arm"] == a for x in r["arms"]) for r in rows)), None)
    if ref is None:
        return {"word": "open", "why": "row 1 has no ltx-rt clip of this model on both seeds yet"}
    v = {"against": f"{ref[0]} {ref[1]}", "provisional": ref != ARMS[0], "per_seed": {}}
    dts, dfs = [], []
    for s, r in zip(SEEDS, rows):
        a = next(x for x in r["arms"] if (x["math"], x["arm"]) == ref)
        dt = r["T"] / a["T"] - 1
        df = r["fur"][0] / a["fur"][0] - 1 if r["fur"] and a["fur"] else None
        dts.append(dt)
        dfs.append(df)
        v["per_seed"][str(s)] = {"T_main": r["T"], "T_ltxrt": a["T"], "dT_pct": round(100 * dt, 1), "F_main": r["fur"][0] if r["fur"] else None, "F_ltxrt": a["fur"][0] if a["fur"] else None, "dF_pct": None if df is None else round(100 * df, 1), "psnr_mean": a["psnr_mean"]}
    t_diff = all(abs(d) > 0.04 for d in dts) and len({d > 0 for d in dts}) == 1
    f_known = all(d is not None for d in dfs)
    f_diff = f_known and all(abs(d) > 0.15 for d in dfs) and len({d > 0 for d in dfs}) == 1
    dirs = set()
    if t_diff:
        dirs.add("stronger" if dts[0] > 0 else "weaker")
    if f_diff:
        dirs.add("stronger" if dfs[0] > 0 else "weaker")
    word = "same" if not dirs else f"{dirs.pop()} on main" if len(dirs) == 1 else "differs, the two measures in opposite directions"
    v["differs_on"] = [n for n, d in (("T", t_diff), ("F", f_diff)) if d]
    # Chili's line, seed 42 (addendum c: a measure counts only where main is at or below and ltx-rt is above)
    p = v["per_seed"]["42"]
    below = {"T": p["T_main"] <= CHILI_T, "F": None if p["F_main"] is None else p["F_main"] <= CHILI_F}
    ref_above = {"T": p["T_ltxrt"] > CHILI_T, "F": None if p["F_ltxrt"] is None else p["F_ltxrt"] > CHILI_F}
    v["chili"] = {"main_at_or_below": below, "ltxrt_above": ref_above}
    crossed = [m for m in ("T", "F") if below[m] and ref_above[m]]
    if below["T"] and below["F"] and crossed:
        word = "ABSENT on main"
    elif crossed:
        word = f"weaker on main ({' and '.join(crossed)} at or below Chili's on main only)"
    elif below["T"] and below["F"] and ref_above["T"] is False and ref_above["F"] is False:
        v["note"] = "both trees are at or below Chili's on both measures: this model does not show the artifact on either tree by the rule's measures"
    if not f_known:
        v["note"] = (v.get("note", "") + " F is open on a seed: its fur window is not placed yet (the match with row 1's window scored under 0.6; it is placed by a look at the still, then this row is rewritten).").strip()
        word = f"not final, fur F open on a seed (by T alone: {word})"
    v["word"] = word
    return v


def note_lines(table):
    label, model, lines = table["label"], table["model"], []
    for s in SEEDS:
        r = table["seeds"].get(str(s), {})
        if "T" not in r:
            continue
        ps = "; ".join(f"against ltx-rt {a['math']} {a['arm']}: mean {a['psnr_mean']} dB, lowest {a['psnr_min']} dB (frame {a['psnr_min_frame']}), first frame {a['psnr_f0']} dB, {a['frames_under_25']} of {T} frames under 25 dB" + (f" from frame {a['first_under_25']}" if a["first_under_25"] is not None else "") for a in r["arms"]) or "row 1 has no ltx-rt clip of this model and seed yet"
        same = {True: "the same", False: "NOT the same", None: "not compared (a side is missing)"}[r["noise"]["same"]]
        lines.append(f"result: psnr-main-vs-ltx-rt | {model}, seed {s}, luma PSNR of main {SHA} against ltx-rt {SHA1}, raw frames (export: lossless) | {ps} | start noise sha256: {same} | {OUT}/ROW2.txt")
    v = table["verdict"]
    per = []
    for s in SEEDS:
        r = table["seeds"].get(str(s), {})
        if "T" not in r:
            per.append(f"seed {s}: not rendered")
            continue
        arms = "; ".join(f"ltx-rt {a['math']} {a['arm']} T {fmt(a['T'])}, fur {fp(a['fur'])}, whole frame {fp(a['whole'])}" for a in r["arms"])
        per.append(f"seed {s}: main T {fmt(r['T'])}, fur F / A {fp(r['fur'])}, whole frame {fp(r['whole'])} (row 1's class by fur F: {r['class']}); {arms or 'no ltx-rt clip yet'}")
    word = v["word"] + (f" (against ltx-rt {v['against']}" + (", provisional: the exact arm is not rendered yet" if v.get("provisional") else "") + ")" if "against" in v else f" ({v.get('why')})")
    lines.append(f"result: {CELL[label]} | {model} from tt-metal main {SHA} (all-dense, main's default math, eager), hedgehog 10 s 1344x768, export: lossless | " + " | ".join(per) + f" | Chili T {CHILI_T}, fur {CHILI_F} / {CHILI_A} | fine noise on main against ltx-rt: {word}" + (f" | {v['note']}" if v.get("note") else "") + f" | {OUT}/index.html")
    if v["word"] == "ABSENT on main":
        p = v["per_seed"]["42"]
        lines.append(f"result: ABSENT on main | {model}: on seed 42 main {SHA} reads T {fmt(p['T_main'])} and fur F {fmt(p['F_main'], 2)}, at or below Chili's {CHILI_T} and {CHILI_F}, while ltx-rt {SHA1} ({v['against']}) reads T {fmt(p['T_ltxrt'])} and fur F {fmt(p['F_ltxrt'], 2)} | export: lossless | {OUT}/ROW2.txt")
    return lines


def table_lines(tables):
    lines = []
    head = f"{'clip':<28} {'tree':<20} {'attention':<12} {'math':<8} {'run mode':<22} {'T':>6} {'fur F / A':>12} {'whole F / A':>12} {'class':>7} {'PSNR vs main: mean / lowest':>28}"
    for t in tables:
        lines += [f"{t['model']}", head]
        for s in SEEDS:
            r = t["seeds"].get(str(s), {})
            if "T" not in r:
                lines.append(f"{r.get('name', '?'):<28} {'main ' + SHA:<20} not rendered")
                continue
            lines.append(f"{r['name']:<28} {'main ' + SHA:<20} {'all-dense':<12} {'default':<8} {'eager, dynamic length':<22} {fmt(r['T']):>6} {fp(r['fur']):>12} {fp(r['whole']):>12} {r['class']:>7} {'':>28}")
            for a in r["arms"]:
                att = "all-dense" if a["arm"] == "dense" else "tree default"
                lines.append(f"{a['name']:<28} {'ltx-rt ' + SHA1:<20} {att:<12} {a['math']:<8} {'eager, bucketed length':<22} {fmt(a['T']):>6} {fp(a['fur']):>12} {fp(a['whole']):>12} {a['class']:>7} {str(a['psnr_mean']) + ' / ' + str(a['psnr_min']) + ' dB':>28}")
        v = t["verdict"]
        lines.append(f"verdict ({t['model']}): {v['word']}" + (f", against ltx-rt {v['against']}" + (" (provisional: the exact arm is not rendered yet)" if v.get("provisional") else "") if "against" in v else f" ({v.get('why')})"))
        for s, p in v.get("per_seed", {}).items():
            lines.append(f"  seed {s}: T main {fmt(p['T_main'])} against {fmt(p['T_ltxrt'])} ({p['dT_pct']:+.1f}%; the line is 4%); fur F main {fmt(p['F_main'], 2)} against {fmt(p['F_ltxrt'], 2)} (" + (f"{p['dF_pct']:+.1f}%" if p["dF_pct"] is not None else "open") + "; the line is 15%)")
        if v.get("note"):
            lines.append(f"  {v['note']}")
        lines.append("")
    return lines


def extra_lines(tables):
    lines = [f"{'clip':<28} {'T':>6} {'fur F / A':>12} {'whole F / A':>12}"]
    for t in tables:
        for s in SEEDS:
            r = t["seeds"].get(str(s), {})
            if "v1" in r:
                lines.append(f"{r['name']:<28} {fmt(r['v1']['T']):>6} {fp(r['v1']['fur']):>12} {fp(r['v1']['whole']):>12}")
                lines += [f"{a['name']:<28} {fmt(a['v1']['T']):>6} {fp(a['v1'].get('fur')):>12} {fp(a['v1'].get('whole')):>12}" for a in r["arms"]]
    lines.append(f"{'Chili (its /v1 clip), s42':<28} {fmt(CHILI_T):>6} {fp((CHILI_F, CHILI_A)):>12} {fp((1.90, 3.47)):>12}")
    return lines


def facts_lines(tables):
    lines = []
    for t in tables:
        for s in SEEDS:
            r = t["seeds"].get(str(s), {})
            if "T" not in r:
                continue
            n = r["noise"]
            lines.append(f"{r['name']}: start noise sha256 main {str(n['main'])[:16]} ltx-rt {str(n['ltxrt'])[:16]}: {'the same' if n['same'] else 'NOT the same' if n['same'] is False else 'not compared'}" + (f" ({n['error']})" if n.get("error") else ""))
            # main's DenoiseStep event carries its timestep t = 1 - sigma (main's scheduler.py:95), not sigma
            sig = [round(1 - x, 5) for x in r["sigmas"] or []]
            ref_sig = re.search(rf"^{re.escape(r['arms'][0]['name'])}: .*?sigmas (\[[^\]]*\])", ROW1_TXT.read_text(), re.M) if r["arms"] and ROW1_TXT.exists() else None
            same_grid = "" if not ref_sig else "; the grid row 1 ran: " + ("the same" if json.loads(ref_sig.group(1))[: len(sig)] == sig else f"NOT the same ({ref_sig.group(1)})")
            lines.append(f"  sigma at each forward on main: {sig} (main reports t = 1 - sigma; read back from its events){same_grid}")
            if r.get("arm_pairs"):
                lines.append("  PSNR between ltx-rt's own arms, same noise (the yardstick for the lines below): " + "; ".join(f"{x['a']} against {x['b']} {x['psnr_mean']} dB" for x in r["arm_pairs"]))
            w = r["window"]
            how = " (placed by a look at the frame-100 still)" if w.get("by") == "look" else ""
            lines.append(f"  windows: fur {w.get('fur', 'not placed')}, edge {w.get('edge', 'not placed')}{how}" + (f"; best match of row 1's fur window ({w['fur_from']} at {w['fur_from_at']}): score {w['fur_score']} at {w['fur_match']}; edge ({w['edge_from']}): score {w['edge_score']}; the line is 0.6" if "fur_from" in w else ""))
            for a in r["arms"]:
                lines.append(f"  PSNR against {a['name']}: mean {a['psnr_mean']} dB, lowest {a['psnr_min']} dB at frame {a['psnr_min_frame']}, frame 0 {a['psnr_f0']} dB, frame 100 {a['psnr_f100']} dB, {a['frames_under_25']} of {T} frames under 25 dB" + (f" (first: frame {a['first_under_25']})" if a["first_under_25"] is not None else ""))
            st, marks = r.get("step_t") or [], r.get("marks") or {}
            secs = {k[:-6]: marks[k[:-6] + ":end"] - marks[k] for k in marks if k.endswith(":start") and k[:-6] + ":end" in marks}
            if secs and r.get("call_s"):
                den = next((k for k in secs if "denois" in k.lower()), None)
                parts = [f"{k} {v:.1f} s" + (f" ({len(st)} forwards x {v / len(st):.2f} s, the first forward's set-up included)" if k == den and st else "") for k, v in secs.items()]
                lines.append(f"  time on main (no speed claim; eager, untuned, first clips of a process): " + " + ".join(parts) + f" + outside the pipeline's sections {r['call_s'] - sum(secs.values()):.1f} s = {r['call_s']:.1f} s for the call; {r['call_s'] - 3.7:+.1f} s from the 3.7 s target of the serving tree (no cut opens from this row)")
            elif len(st) > 1 and r.get("call_s"):
                per = (st[-1] - st[0]) / (len(st) - 1)
                lines.append(f"  time on main (no speed claim; eager, untuned): {len(st)} forwards x {per:.2f} s = {len(st) * per:.1f} s + everything else (text encode, set-up, VAE and audio decode, not split) {r['call_s'] - len(st) * per:.1f} s = {r['call_s']:.1f} s for the call")
    return lines


def write_all():
    tables = [json.loads((OUT / f"table-{m}.json").read_text()) for m in ("hf", "lx") if (OUT / f"table-{m}.json").exists()]
    body = ["MAIN TABLE", "export: lossless (x264 qp 0 of the decoded frames; PSNR on the raw frames themselves). One export only in this table.", "T = finenoise.py tex_ratio, whole frame. F / A = bandnoise.py 1-3 px band, flicker / amount; fur = the 128x128 fur window.", f"class = row 1's line on fur F (absent at or below {CHILI_F}, weaker under {(CHILI_F + MYSTIC_F) / 2:.3f}, yes from there). Chili: T {CHILI_T}, fur {CHILI_F} / {CHILI_A}. Our Mystic 8 dense: T 0.470, fur 3.62 / 5.68.", "", *table_lines(tables), "EXTRA ROWS", "export: /v1 (x264 ultrafast crf 20, no sharpen) of the same frames. Never mixed into the table above.", *extra_lines(tables), "", "FACTS PER CLIP", *facts_lines(tables)]
    (OUT / "tables.txt").write_text("\n".join(body) + "\n")
    head, tail = D / "ROW2-head.txt", D / "ROW2-tail.txt"
    text = (head.read_text().rstrip() + "\n\n" if head.exists() else "") + "\n".join(body) + "\n" + ("\n" + tail.read_text() if tail.exists() else "")
    (OUT / "ROW2.txt").write_text(text)
    if (D / "RULE.txt").exists():
        shutil.copy2(D / "RULE.txt", OUT / "RULE.txt")
    for src in (CHILI[0], MYSTIC[0]):
        if src.exists() and not (OUT / "clips" / "ref" / src.name).exists():
            (OUT / "clips" / "ref").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, OUT / "clips" / "ref" / src.name)
    page = [
        "<!doctype html><meta charset=utf-8><title>Row 2: HyperFlow and LightX2V from tt-metal main</title>",
        "<style>body{font:14px system-ui;margin:20px;background:#111;color:#ddd}a{color:#8cf}video{width:672px;display:block}img{max-width:100%}.c{display:inline-block;margin:0 16px 20px 0;vertical-align:top;max-width:672px}pre{font:12px ui-monospace,monospace;overflow-x:auto}</style>",
        f"<h1>Row 2: HyperFlow 8 forwards and LightX2V 4 forwards from tt-metal main {SHA}, beside ltx-rt {SHA1}</h1>",
        f"<p>Hedgehog slow-camera case, seeds 42 and 43, 10 s (243 frames), 1344x768, the same prompt and start noise in both trees. Each clip plays on its own. The players show the /v1 export (x264 ultrafast crf 20, no sharpen); the lossless file of the same frames is linked under each. Written {now_pst()}.</p>",
        f"<p>export: the numbers under each clip are read at the lossless export (fur window 128x128). Chili reads T {CHILI_T}, fur {CHILI_F} / {CHILI_A}; our Mystic 8 dense reads T 0.470, fur 3.62 / 5.68.</p>",
    ]
    for t in tables:
        v = t["verdict"]
        page.append(f"<h2>{html.escape(t['model'])}: fine noise on main against ltx-rt: {html.escape(v['word'])}" + (f" (against ltx-rt {html.escape(v['against'])}{', provisional' if v.get('provisional') else ''})" if "against" in v else "") + "</h2>")
        for s in SEEDS:
            r = t["seeds"].get(str(s), {})
            if "T" not in r:
                page.append(f"<p>seed {s}: main clip not rendered yet.</p>")
                continue
            n = r["name"]
            page.append(f"<div class=c><h3>main {SHA}, seed {s}</h3><video controls preload=metadata src='clips/{n}.mp4'></video><div>{n}: all-dense, main's default math, eager. T {fmt(r['T'])}, fur {fp(r['fur'])}, whole frame {fp(r['whole'])}: <b>{r['class']}</b></div><div><a href='clips/{n}.mp4'>/v1 export</a> | <a href='clips/lossless/{n}.mp4'>lossless</a> | <a href='stills/{n}-f100.png'>frame 100</a></div></div>")
            for a in r["arms"]:
                an = a["name"]
                att, math, _ = ARM[(a["math"], a["arm"])]
                page.append(f"<div class=c><h3>ltx-rt {SHA1}, {a['math']} math, {a['arm']}, seed {s}</h3><video controls preload=metadata src='clips/ltx-rt/{an}.mp4'></video><div>{an}: {html.escape(att)}; math {html.escape(math)}. T {fmt(a['T'])}, fur {fp(a['fur'])}, whole frame {fp(a['whole'])}: <b>{a['class']}</b>. PSNR of main against it: mean {a['psnr_mean']} dB, lowest {a['psnr_min']} dB.</div><div><a href='clips/ltx-rt/{an}.mp4'>/v1 export</a> | <a href='clips/ltx-rt/lossless/{an}.mp4'>lossless</a></div></div>")
    page.append(f"<h2>References</h2><div class=c><h3>Chili, seed 42 (its /v1 clip)</h3><video controls preload=metadata src='clips/ref/{CHILI[0].name}'></video></div><div class=c><h3>Our 10Eros-Max Mystic 8 dense control, seed 42</h3><video controls preload=metadata src='clips/ref/{MYSTIC[0].name}'></video></div>")
    page.append("<h2>Sheets (frames 100 to 107 of a 96x96 crop at 3x, the frame-to-frame differences x6, an x-t strip)</h2>")
    for sheet in sorted((OUT / "sheets").glob("*.png")):
        page.append(f"<h3>{sheet.stem}</h3><a href='sheets/{sheet.name}'><img loading=lazy src='sheets/{sheet.name}'></a>")
    page.append("<h2>Tables</h2><pre>" + html.escape(text) + "</pre>")
    (OUT / "index.html").write_text("\n".join(page) + "\n")


def main():
    label = sys.argv[1]
    if label == "tables":
        write_all()
        return
    if label == "place":  # place <clip> <fur x> <fur y> <edge x> <edge y>: windows put by a look at the frame-100 still
        name, fx, fy, ex, ey = sys.argv[2], *map(int, sys.argv[3:7])
        mine = load(WINDOWS)
        mine[name] = {**mine.get(name, {}), "fur": [fx, fy], "edge": [ex, ey], "by": "look", "placed": now_pst()}
        WINDOWS.write_text(json.dumps(mine, indent=1) + "\n")
        return
    table = score(label)
    write_all()
    for line in note_lines(table):
        say("NOTE: " + line)
    say(f"post1060 {label} done {now_pst()}: {json.dumps(table['verdict'])}")


if __name__ == "__main__":
    main()
