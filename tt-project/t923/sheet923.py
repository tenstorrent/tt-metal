"""t923: FastH3 Preview v1 at 10 s, dense beside NVIDIA's Sol policy: timing, first pass, audio, frames, sheet.

CPU only (from t916's sheet916.py); reads the clips chain923's jobs wrote under /home/smarton/fasth3/data/t923/out/
<hifi|lofi>/<dense|sol>/<t2v|i2v>_s<seed>.mp4 (+ .npy, the raw waveform) and writes
/home/smarton/fasth3/private/fasth3-preview-sol-sheet/. Arms: dense (hifi/dense), sol (hifi/sol: NVIDIA's policy,
default HiFi2 attention matmuls), lofi (lofi/sol: the same policy with MINIMAX_H3_SDPA_MM_FIDELITY=LoFi; time and
first pass only). Per clip of dense and sol alike (user msg 1179 / 1202):
- the raw track with the Sol sheet's measures (t828/audio828.py measure: loudness, range, true peak, clipped share,
  noise floor, voiced share);
- the same track through sulphur's served H3 export (ltx_server/audio_limit.py lift() to -18 dB then limit(), s16le,
  AAC 192k stereo, as ltx_server/h3.py does), muxed with the clip's own picture, measured again, with the length of
  the sound against the picture's.
Per pair (the first pass, not the verdict): per-frame luma PSNR and PCC, audio cosine; for sol against dense also
the middle frame and the lowest-PSNR frame of both, full size and as a 2x crop of the 448x256 window where the two
differ most, and a grid check: the luma step across every 8/16/32 px boundary against the step elsewhere.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t923/sheet923.py [measure|page]
"""
from __future__ import annotations

import html
import importlib.util
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t828"), str(HERE)]
import fasth3_ab  # noqa: E402
from audio828 import measure  # noqa: E402  (the Sol sheet's measures; reads only)

ROOT = Path("/home/smarton/fasth3/data/t923/out")
VB = Path("/home/smarton/fasth3/data/t923/vb")
WORK = Path("/home/smarton/fasth3/data/t923/sheet")
PUB = Path("/home/smarton/fasth3/private/fasth3-preview-sol-sheet")
if os.environ.get("T923_SHEET_TEST"):  # a dry run on stand-in clips: everything under one test folder
    ROOT, VB, WORK, PUB = (Path(os.environ["T923_SHEET_TEST"]) / d for d in ("out", "vb", "sheet", "pub"))
SULPHUR = "/home/smarton/sulphur/ltx-server"
W, H, RATE = 1344, 768, 32000
LEVEL_DB = -18.0  # audio_limit.LIFT_TARGET_DB: h3.py audio_level_db of every mode but the 10Eros-Max V1 files
LEVEL_LU = 1.0  # t863's rule: level with dense when the served loudness is within 1 LU
ARMS = {"dense": ("hifi", "dense", "dense"), "sol": ("hifi", "sol", "Sol"), "lofi": ("lofi", "sol", "Sol + LoFi matmuls")}
PAIRS = (("dense", "sol"), ("dense", "lofi"), ("sol", "lofi"))  # (base, arm); pictures for the first only
SHOWN = ("dense", "sol")  # the arms with audio measures and players
TASK = {"t2v": "text", "i2v": "image (first frame)"}
SEEDS = (0, 1, 2, 3, 4)
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2"]
KEYS = ("lufs", "lra", "peak", "clipped", "floor", "voiced")
GRID = ("x8", "x16", "x32", "y8", "y16", "y32")
CW, CH = 448, 256  # the crop window, shown at 2x


def stem(arm, task, seed):
    fid, sol, _ = ARMS[arm]
    return ROOT / fid / sol / f"{task}_s{seed}"


def has(arm, task, seed):
    return all(Path(str(stem(arm, task, seed)) + e).exists() for e in (".mp4", ".npy"))


def served_module():
    git = lambda *a: subprocess.run(["git", "-C", SULPHUR, *a], capture_output=True, text=True, check=True).stdout
    copy = WORK / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(git("show", "HEAD:ltx_server/audio_limit.py"))
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, git("rev-parse", "--short=12", "HEAD").strip()


def wave(src):
    x = np.load(str(src) + ".npy").astype(np.float32)
    return x.reshape(-1, x.shape[-1])[:2]


def seconds(path, stream):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.split()
    return float(out[0])


def export(key, src, mod):
    """The clip's raw waveform through sulphur's export, muxed with its own picture; the lift applied, in dB."""
    x = wave(src)
    a = mod.lift(x, RATE, LEVEL_DB)
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    m4a = WORK / "export" / f"{key}.m4a"
    mp4 = PUB / "mp4" / f"{key}.mp4"
    for d in (m4a.parent, mp4.parent):
        d.mkdir(parents=True, exist_ok=True)
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0", "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(m4a)],
                   input=pcm, check=True)
    subprocess.run(FF + ["-i", str(src) + ".mp4", "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(mp4)],
                   check=True)
    crest = lambda v: float(20.0 * np.log10(max(np.abs(v).max(), 1e-12) / max(np.sqrt(np.mean(v.astype(np.float64) ** 2)), 1e-12)))
    return mp4, float(20.0 * np.log10(np.abs(a).max() / max(np.abs(x).max(), 1e-12))), crest(x), crest(b)


def luma(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W)


def rgb(path, index):
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select=eq(n\\,{index})", "-vframes", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(H, W, 3)


def grid(v):
    """v: (frames, H, W) float. Mean luma step across 8/16/32 px boundaries over the mean step elsewhere (1 = no grid)."""
    out = {}
    for axis, name in ((2, "x"), (1, "y")):
        prof = np.abs(np.diff(v, axis=axis)).mean(axis=tuple(i for i in range(3) if i != axis))
        pos = np.arange(1, len(prof) + 1)  # the step between pixel pos-1 and pos
        for p in (8, 16, 32):
            out[f"{name}{p}"] = float(prof[pos % p == 0].mean() / prof[pos % p != 0].mean())
    return out


def window(a, b):
    """Top-left corner of the CW x CH window (on a 32 px lattice) where two RGB frames differ most."""
    d = np.abs(a.astype(np.float32) - b).mean(axis=2)
    c = np.pad(d, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    best = max(((c[y + CH, x + CW] - c[y, x + CW] - c[y + CH, x] + c[y, x], x, y)
                for y in range(0, H - CH + 1, 32) for x in range(0, W - CW + 1, 32)))
    return best[1], best[2]


def look(base, arm, task, seed, lum, pictures):
    a, b = lum[base], lum[arm]
    k = min(len(a), len(b))
    psnr, pcc = [], []
    for i in range(k):
        x, y = a[i].astype(np.float32), b[i].astype(np.float32)
        psnr.append(float(10 * np.log10(255.0**2 / max(float(np.mean((x - y) ** 2)), 1e-9))))
        pcc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    wa, wb = (wave(stem(x, task, seed)).ravel().astype(np.float64) for x in (base, arm))
    m = min(len(wa), len(wb))
    cos = float(wa[:m] @ wb[:m] / max(np.linalg.norm(wa[:m]) * np.linalg.norm(wb[:m]), 1e-12))
    worst, mid = int(np.argmin(psnr)), k // 2
    pick = slice(0, k, 6)
    af, bf = a[pick].astype(np.float32), b[pick].astype(np.float32)
    out = dict(frames=k, psnr_mean=float(np.mean(psnr)), psnr_min=float(np.min(psnr)), pcc_mean=float(np.mean(pcc)), pcc_min=float(np.min(pcc)),
               audio_cos=cos, worst=worst, mid=mid, grid=dict(base=grid(af), arm=grid(bf), diff=grid(bf - af)))
    if pictures:
        cid = f"{task}_s{seed}"
        (PUB / "png").mkdir(parents=True, exist_ok=True)
        out["crops"] = {}
        for tag, idx in (("worst", worst), ("mid", mid)):
            pair = [rgb(str(stem(x, task, seed)) + ".mp4", idx) for x in (base, arm)]
            x0, y0 = window(*pair)
            out["crops"][tag] = [x0, y0]
            for x, im in zip((base, arm), pair):
                Image.fromarray(im).save(PUB / "png" / f"{cid}_{x}_{tag}.png")
                Image.fromarray(im[y0 : y0 + CH, x0 : x0 + CW]).resize((2 * CW, 2 * CH), Image.LANCZOS).save(PUB / "png" / f"{cid}_{x}_{tag}_crop.png")
            # one small picture of the pair for a quick look: full frames at half size over the 2x crops
            top = np.concatenate([np.asarray(Image.fromarray(im).resize((W // 2, H // 2), Image.LANCZOS)) for im in pair], axis=1)
            low = np.concatenate([np.asarray(Image.fromarray(im[y0 : y0 + CH, x0 : x0 + CW]).resize((W // 2, H // 2), Image.LANCZOS)) for im in pair], axis=1)
            Image.fromarray(np.concatenate([top, low], axis=0)).save(WORK / f"pair_{cid}_{tag}.jpg", quality=88)
    return out


def control(task, lum0, lum1):
    """First-pass and grid numbers of two dense clips of different seeds: what any two renders differ by."""
    a, b = lum0[::6].astype(np.float32), lum1[::6].astype(np.float32)
    k = min(len(a), len(b))
    psnr = [float(10 * np.log10(255.0**2 / max(float(np.mean((a[i] - b[i]) ** 2)), 1e-9))) for i in range(k)]
    return dict(grid=grid(a[:k] - b[:k]), psnr_mean=float(np.mean(psnr)))


def save(out):
    tmp = WORK / "sheet.tmp"
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(WORK / "sheet.json")


def do_measure():
    path = WORK / "sheet.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    mod, out["sulphur_head"] = served_module()
    for task in TASK:
        dense0 = None
        for seed in SEEDS:
            cid = f"{task}_s{seed}"
            arms = [a for a in ARMS if has(a, task, seed)]
            if "dense" not in arms:
                continue
            c = out.setdefault(cid, {"audio": {}, "look": {}})
            for arm in (a for a in SHOWN if a in arms and a not in c["audio"]):
                src = stem(arm, task, seed)
                mp4, lift_db, crest_raw, crest_served = export(f"{cid}_{arm}", src, mod)
                c["audio"][arm] = dict(raw=dict(measure(str(src) + ".mp4"), crest=crest_raw),
                                       served=dict(measure(str(mp4)), crest=crest_served, lift_db=lift_db,
                                                   sound_minus_picture_s=seconds(mp4, "a:0") - seconds(mp4, "v:0")))
            todo = [(b, a) for b, a in PAIRS if b in arms and a in arms and f"{b}-{a}" not in c["look"]]
            key = f"control_{task}"
            if todo or (seed in (0, 1) and key not in out):
                lum = {a: luma(str(stem(a, task, seed)) + ".mp4") for a in {x for p in todo for x in p} | {"dense"}}
                for b, a in todo:
                    c["look"][f"{b}-{a}"] = look(b, a, task, seed, lum, pictures=(b, a) == PAIRS[0])
                if seed == 0:
                    dense0 = lum["dense"]
                elif seed == 1 and key not in out:
                    if dense0 is None and has("dense", task, 0):
                        dense0 = luma(str(stem("dense", task, 0)) + ".mp4")
                    if dense0 is not None:
                        out[key] = control(task, dense0, lum["dense"])
                        print(f"[sheet923] {key}: {out[key]}", flush=True)
                del lum
            save(out)
            for name, lk in c["look"].items():
                print(f"[sheet923] {cid} {name}: PSNR mean {lk['psnr_mean']:.2f} min {lk['psnr_min']:.2f} (frame {lk['worst']}), PCC {lk['pcc_mean']:.4f}, "
                      f"audio cos {lk['audio_cos']:.4f}, grid x16 arm/base {lk['grid']['arm']['x16'] / lk['grid']['base']['x16']:.3f}", flush=True)
            if all(a in c["audio"] for a in SHOWN):
                a, b = (c["audio"][x]["served"] for x in SHOWN)
                print(f"[sheet923] {cid} served dense / Sol: LUFS {a['lufs']} / {b['lufs']}, range {a['lra']} / {b['lra']} LU, floor {a['floor']:.1f} / "
                      f"{b['floor']:.1f} dBFS, clipped {a['clipped']:.4f} / {b['clipped']:.4f} %, peak {a['peak']} / {b['peak']} dBTP", flush=True)


def records():
    """All gens in fasth3_ab's shape, the arm name carrying the fidelity: `hifi:243.t2v.dense`."""
    recs = []
    for fid in ("hifi", "lofi"):
        f = ROOT / fid / "results.jsonl"
        for line in f.read_text().splitlines() if f.exists() else []:
            r = json.loads(line)
            recs.append(dict(r, arm=f"{fid}:{r['arm']}"))
    return recs


def arm_of(name):
    fid, block = name.split(":")
    _, task, sol = block.split(".")
    return task, "dense" if sol == "dense" else "sol" if fid == "hifi" else "lofi"


def timing(recs):
    """{task: {arm: means of the steady clips}}: clip, fasth3_ab's parts, each step, host state."""
    out = {}
    for r in fasth3_ab.steady(recs):
        task, arm = arm_of(r["arm"])
        se = r["step_end_s"]
        out.setdefault(task, {}).setdefault(arm, []).append(dict(
            fasth3_ab.split(r), clip=r["wall_s"], steps=[se[i] - (se[i - 1] if i else 0.0) for i in range(len(se))],
            load1=r.get("load1"), mem=r.get("mem_avail_gb"), denoise=r["sections_s"]["denoising"], vae=r["sections_s"]["vae"], job=r.get("job")))
    res = {}
    for task, arms in out.items():
        for arm, ps in arms.items():
            m = {k: st.fmean(p[k] for p in ps) for k in ps[0] if k not in ("steps", "load1", "mem", "job")}
            m.update(n=len(ps), clip_median=st.median(p["clip"] for p in ps), clip_min=min(p["clip"] for p in ps), clip_max=max(p["clip"] for p in ps),
                     step_ms=[1000 * st.fmean(p["steps"][i] for p in ps) for i in range(len(ps[0]["steps"]))],
                     step_ms_median=[1000 * st.median(p["steps"][i] for p in ps) for i in range(len(ps[0]["steps"]))],
                     load1=[min(p["load1"] for p in ps), st.fmean(p["load1"] for p in ps), max(p["load1"] for p in ps)],
                     mem_avail_gb=min(p["mem"] for p in ps), jobs=sorted({str(p["job"]) for p in ps}))
            res.setdefault(task, {})[arm] = m
    return res


def audio_verdict(cs):
    """Sol's served track judged by its own measures beside dense's (not by similarity of the waveforms)."""
    d, s = ([c["audio"][a]["served"] for c in cs] for a in SHOWN)
    sd = lambda k: st.stdev(x[k] for x in d) if len(d) > 1 else 0.0
    gap = lambda k: st.fmean(y[k] - x[k] for x, y in zip(d, s))
    miss = []
    if abs(gap("lufs")) > LEVEL_LU:
        miss.append(f"loudness {gap('lufs'):+.1f} LU against dense")
    if max(y["clipped"] for y in s) > max(0.01, max(x["clipped"] for x in d)):
        miss.append(f"clipped share up to {max(y['clipped'] for y in s):.3f} %")
    if gap("floor") > max(sd("floor"), 1.0):
        miss.append(f"noise floor {gap('floor'):+.1f} dB against dense (dense seed sd {sd('floor'):.1f})")
    if gap("lra") < -max(sd("lra"), 1.0):
        miss.append(f"loudness range {gap('lra'):+.1f} LU against dense (dense seed sd {sd('lra'):.1f})")
    if gap("crest") < -max(sd("crest"), 1.0):
        miss.append(f"crest factor {gap('crest'):+.1f} dB against dense (dense seed sd {sd('crest'):.1f})")
    return dict(ok=not miss, text="level with dense, no clipping, floor and dynamics within the dense seed spread" if not miss else "; ".join(miss),
                gaps={k: gap(k) for k in ("lufs", "lra", "floor", "crest", "peak", "voiced")}, dense_sd={k: sd(k) for k in ("lufs", "lra", "floor", "crest")})


def summary(out):
    recs = records()
    tm = timing(recs)
    res = {"timing": tm, "table": fasth3_ab.table(recs) if recs else "no gens", "cells": {}}
    for task in TASK:
        cs = [out[f"{task}_s{s}"] for s in SEEDS if f"{task}_s{s}" in out]
        both = [c for c in cs if all(a in c["audio"] for a in SHOWN)]
        if not both:
            continue
        aud = {f"{kind}_{k}": {arm: st.fmean(c["audio"][arm][kind][k] for c in both) for arm in SHOWN} for kind in ("raw", "served") for k in KEYS + ("crest",)}
        aud["sound_minus_picture_s"] = {arm: max((c["audio"][arm]["served"]["sound_minus_picture_s"] for c in both), key=abs) for arm in SHOWN}
        looks = {}
        for b, a in PAIRS:
            ls = [c["look"][f"{b}-{a}"] for c in cs if f"{b}-{a}" in c["look"]]
            if ls:
                looks[f"{b}-{a}"] = dict(
                    seeds=len(ls), psnr_mean=st.fmean(x["psnr_mean"] for x in ls), psnr_min=min(x["psnr_min"] for x in ls),
                    pcc_mean=st.fmean(x["pcc_mean"] for x in ls), pcc_min=min(x["pcc_min"] for x in ls), audio_cos=st.fmean(x["audio_cos"] for x in ls),
                    grid_arm_over_base={k: st.fmean(x["grid"]["arm"][k] / x["grid"]["base"][k] for x in ls) for k in GRID},
                    grid_diff={k: st.fmean(x["grid"]["diff"][k] for x in ls) for k in GRID})
        res["cells"][task] = dict(seeds=len(both), audio=aud, audio_verdict=audio_verdict(both), look=looks, control=out.get(f"control_{task}"))
    return res


def page(out):
    res = summary(out)
    (WORK / "summary.json").write_text(json.dumps(res, indent=1))
    e = html.escape
    td = lambda cells, tag="td": "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    ms = lambda v: " / ".join(f"{x:.0f}" for x in v)
    lab = lambda arm: ARMS[arm][2]
    read = lambda p: p.read_text() if p.exists() else ""
    h = ["<!doctype html><meta charset=utf-8><title>FastH3 Preview at 10 s: dense beside NVIDIA's Sol policy</title>",
         "<style>body{font:14px sans-serif;margin:16px;max-width:1900px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #bbb;padding:3px 7px;text-align:right}th{background:#eee}td.l,th.l{text-align:left}"
         "video{width:660px;display:block}img{display:block}pre{background:#f4f4f4;padding:8px;overflow-x:auto}h2{margin-top:28px}"
         ".clip td{border:0;vertical-align:top;text-align:left}</style>",
         "<h1>FastH3 Preview v1 on TT at 10 s (243 frames, 1344x768, 4 forwards): dense beside NVIDIA's Sol policy</h1>",
         "<p>Full MiniMax-H3 with the FastH3 Preview v1 dense-datafree adapter merged, on blx04 (4x8 Blackhole). Sol = NVIDIA's "
         "Sol-H3 policy for text and image jobs (h3_runtime/engine.py:327-334): tau 1.0, the first forward dense, blocks 0-1 dense, "
         "prefix sinks, pooled term on. Dense = every forward dense. Same prompt, seeds 0-4; the image job starts from one first frame. "
         f"Each pair plays the clip's own picture with its sound after sulphur's served export (lift to -18 dB, limit, AAC 192k; sulphur "
         f"{e(out.get('sulphur_head', ''))}). Left: dense. Right: Sol.</p>",
         f"<h2>Verdict</h2><pre>{e(read(WORK / 'verdict.txt')) or 'not written yet'}</pre>",
         "<h2>Speed (steady clips: each block's first clip is left out)</h2><table>",
         td(["job", "arm", "clips", "whole clip (s): mean", "median", "min-max", "text encode (s)", "each forward (ms)", "denoise (s)", "decode device (s)",
             "decode joining (s)", "decode (s)", "host load (min / mean / max)", "memory free, lowest (GB)", "broker jobs"], "th")]
    for task, arms in res["timing"].items():
        for arm in ARMS:
            if arm in arms:
                t = arms[arm]
                enc = sum(v for k, v in t.items() if "encod" in k and isinstance(v, float))
                h.append(td([TASK[task], lab(arm), t["n"], f"{t['clip']:.2f}", f"{t['clip_median']:.2f}", f"{t['clip_min']:.2f}-{t['clip_max']:.2f}", f"{enc:.2f}",
                             ms(t["step_ms"]), f"{t['denoise']:.2f}", f"{t['decode device']:.2f}", f"{t['decode joining']:.2f}", f"{t['vae']:.2f}",
                             " / ".join(f"{x:.1f}" for x in t["load1"]), f"{t['mem_avail_gb']:.0f}", ", ".join(t["jobs"])]))
    h.append("</table><p>NVIDIA's figure for this clip: 3.732 s on 8 B300 GPUs (Sol-H3 README.md:55; it leaves out checkpoint load, warm-up and MP4 encoding, "
             "as these times do).</p>")
    h.append(f"<p>All parts of each clip (they sum to the whole clip):</p><pre>{e(res['table'])}</pre>")
    h.append(f"<pre>{e(read(WORK / 'reconcile.txt'))}</pre>")
    h.append("<h2>VBench, Sol against dense (same seeds)</h2>")
    f = VB / "vbench.txt"
    h.append(f"<pre>{e(f.read_text()) if f.exists() else 'scoring not finished'}</pre>")
    h.append("<h2>Sound, each clip by itself (means over the seeds)</h2><table>")
    h.append(td(["job", "track", "arm", "loudness (LUFS)", "range (LU)", "true peak (dBTP)", "clipped (%)", "noise floor (dBFS)",
                 "voiced (%)", "crest (dB)", "sound minus picture (s)"], "th"))
    for task, r in res["cells"].items():
        a = r["audio"]
        for kind, klab in (("raw", "raw"), ("served", "after export")):
            for arm in SHOWN:
                h.append(td([TASK[task], klab, lab(arm)] + [f"{a[f'{kind}_{k}'][arm]:.{4 if k == 'clipped' else 1}f}" for k in KEYS + ("crest",)]
                            + [f"{a['sound_minus_picture_s'][arm]:+.3f}" if kind == "served" else ""]))
    h.append("</table><p>Voiced: the share of 64 ms frames with a clear pitch at 80-400 Hz. The prompt asks for no speech, so there is no "
             "speech or lip sync to judge.</p><table>")
    h.append(td(["job", "seeds", "Sol's served sound, by its own measures beside dense's"], "th"))
    for task, r in res["cells"].items():
        h.append(td([TASK[task], r["seeds"], e(r["audio_verdict"]["text"])]))
    h.append("</table>")
    h.append("<h2>First pass (not the verdict) and the grid check</h2><table>")
    h.append(td(["job", "pair", "seeds", "PSNR (dB)", "lowest frame (dB)", "PCC", "lowest frame", "audio cosine",
                 "PSNR of two dense seeds (dB)", *[f"grid step arm/base: {k}" if k == "x8" else k for k in GRID]], "th"))
    for task, r in res["cells"].items():
        c = r["control"] or {}
        for name, lk in r["look"].items():
            b, a = name.split("-")
            g = lk["grid_arm_over_base"]
            h.append(td([TASK[task], f"{lab(a)} against {lab(b)}", lk["seeds"], f"{lk['psnr_mean']:.2f}", f"{lk['psnr_min']:.2f}", f"{lk['pcc_mean']:.4f}",
                         f"{lk['pcc_min']:.4f}", f"{lk['audio_cos']:.4f}", f"{c['psnr_mean']:.2f}" if c else "", *[f"{g[k]:.3f}" for k in GRID]]))
    h.append("</table><p>A few-step sampler turns a small change in a forward into another picture of the same scene, so PSNR against dense is low "
             "by nature here; the last PSNR column is what two dense seeds differ by. Grid step: the mean brightness step across every 8, 16 or "
             "32 px boundary over the mean step elsewhere, the arm divided by its base. 1.000 means the arm adds no grid or seam of that pitch.</p>")
    h.append("<table>" + td(["job", "difference picture", *GRID], "th"))
    for task, r in res["cells"].items():
        for name, lk in r["look"].items():
            b, a = name.split("-")
            h.append(td([TASK[task], f"{lab(a)} minus {lab(b)}, same seed", *[f"{lk['grid_diff'][k]:.3f}" for k in GRID]]))
        if r["control"]:
            h.append(td([TASK[task], "dense minus dense, other seed", *[f"{r['control']['grid'][k]:.3f}" for k in GRID]]))
    h.append("</table><p>The same grid step on a difference picture. Two dense renders of different seeds are the yardstick: "
             "a difference between any two renders carries the decoder's 8 px pattern.</p>")
    h.append(f"<h2>Settings: NVIDIA's policy beside ours, the model cards beside what ran</h2><pre>{e(read(HERE / 'POLICY.md'))}</pre>")
    for task in TASK:
        cids = [f"{task}_s{s}" for s in SEEDS if f"{task}_s{s}" in out and "dense-sol" in out[f"{task}_s{s}"]["look"]]
        if not cids:
            continue
        h.append(f"<h2>10 s, {TASK[task]} job</h2><table class=clip>")
        for cid in cids:
            c, seed = out[cid], cid[-1]
            lk = c["look"]["dense-sol"]
            vid = lambda arm: f"<video controls preload=none poster='png/{cid}_{arm}_mid.png' src='mp4/{cid}_{arm}.mp4'></video>"
            cap = lambda arm: (f"{lab(arm)}, seed {seed}: {c['audio'][arm]['served']['lufs']} LUFS, floor {c['audio'][arm]['served']['floor']:.1f} dBFS, "
                               f"clipped {c['audio'][arm]['served']['clipped']:.4f} % &middot; full frames: <a href='png/{cid}_{arm}_mid.png'>middle</a>, "
                               f"<a href='png/{cid}_{arm}_worst.png'>frame {lk['worst']}</a>")
            h.append(f"<tr><td>{vid('dense')}{cap('dense')}</td><td>{vid('sol')}{cap('sol')} "
                     f"(PSNR {lk['psnr_mean']:.1f} dB, lowest {lk['psnr_min']:.1f} dB at frame {lk['worst']})</td></tr>")
            for tag, what in (("mid", f"middle frame {lk['mid']}"), ("worst", f"frame {lk['worst']}, the lowest PSNR")):
                x0, y0 = lk["crops"][tag]
                img = lambda arm: f"<img width={2 * CW} height={2 * CH} loading=lazy src='png/{cid}_{arm}_{tag}_crop.png'>"
                h.append(f"<tr><td>{img('dense')}dense, {what}: 2x crop at x {x0}, y {y0} (where the two differ most)</td>"
                         f"<td>{img('sol')}Sol, same frame and crop</td></tr>")
        h.append("</table>")
    PUB.mkdir(parents=True, exist_ok=True)
    tmp = PUB / "index.tmp"
    tmp.write_text("\n".join(h))
    tmp.replace(PUB / "index.html")
    print(f"[sheet923] page {PUB / 'index.html'}; summary {WORK / 'summary.json'}")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] != ["page"]:
        do_measure()
    page(json.loads((WORK / "sheet.json").read_text()))
