"""t916: LightX2V with HiFi2 (today's default) beside LoFi ring attention matmuls: first pass, audio, frames, sheet.

CPU only (from t821's sheet821.py); reads the clips chain916's jobs wrote under /home/smarton/fasth3/data/t916/out/
<hifi|lofi>/f<frames>/<tip|d2|dense>/ and writes /home/smarton/fasth3/private/lofi-lightx2v-sheet/. Only clip pairs that
both arms have are used. Per clip, both arms alike (user msg 1179 / 1202):
- the raw track with the Sol sheet's measures (t828/audio828.py measure: loudness, range, true peak, clipped share,
  noise floor, voiced share);
- the same track through sulphur's served H3 export (ltx_server/audio_limit.py lift() to -18 dB then limit(), s16le,
  AAC 192k stereo, as ltx_server/h3.py does), muxed with the clip's own picture, measured again, with the length of
  the sound against the picture's.
Per pair, LoFi against HiFi2 (the first pass, not the verdict): per-frame luma PSNR and PCC, audio cosine; the
middle frame and the lowest-PSNR frame of both arms, full size and as a 2x crop of the 448x256 window where the
two differ most; and a grid check: the luma step across every 8/16/32 px boundary against the step elsewhere.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t916/sheet916.py [measure|page]
"""
from __future__ import annotations

import html
import importlib.util
import json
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

ROOT = Path("/home/smarton/fasth3/data/t916/out")
VB = Path("/home/smarton/fasth3/data/t916/vb")
WORK = Path("/home/smarton/fasth3/data/t916/sheet")
PUB = Path("/home/smarton/fasth3/private/lofi-lightx2v-sheet")
SULPHUR = "/home/smarton/sulphur/ltx-server"
W, H, RATE = 1344, 768, 32000
LEVEL_DB = -18.0  # h3.py audio_level_db: every H3 mode but 10Eros-Max V1
ARMS = (("hifi", "HiFi2"), ("lofi", "LoFi"))
SECONDS = {158: "6 s", 243: "10 s"}
TASK = {"t2v": "text", "fl2v": "image"}
# tip: the task's code commit on ltx-rt (Sol by default, both fidelities in one process); d2 and dense: the first
# round on the old tree (one fidelity per process, Sol set by env)
# tip1: the image jobs again on the head rebased over #974 (one dense Sol step on image jobs, as served)
SOLS = {"tip": "Sol default, job 134's head", "tip1": "Sol default, 1 dense step (as served)", "d2": "Sol d2, old tree", "dense": "Sol off, old tree"}
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2"]
KEYS = ("lufs", "lra", "peak", "clipped", "floor", "voiced")
GRID = ("x8", "x16", "x32", "y8", "y16", "y32")
CW, CH = 448, 256  # the crop window, shown at 2x


def stem(arm, n, sol, task, seed):
    return ROOT / arm / f"f{n}" / sol / f"{task}_s{seed}"


def groups():
    for sol in SOLS:
        for n in (243, 158):
            for task in TASK:
                yield sol, n, task


def seeds(sol, n, task):
    return [s for s in (0, 1) if all(Path(str(stem(a, n, sol, task, s)) + e).exists() for a, _ in ARMS for e in (".mp4", ".npy"))]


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
    return mp4, float(20.0 * np.log10(np.abs(a).max() / max(np.abs(x).max(), 1e-12)))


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


def look(sol, n, task, seed):
    a, b = (luma(str(stem(arm, n, sol, task, seed)) + ".mp4") for arm, _ in ARMS)
    k = min(len(a), len(b))
    psnr, pcc = [], []
    for i in range(k):
        x, y = a[i].astype(np.float32), b[i].astype(np.float32)
        psnr.append(float(10 * np.log10(255.0**2 / max(float(np.mean((x - y) ** 2)), 1e-9))))
        pcc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    wa, wb = (wave(stem(arm, n, sol, task, seed)).ravel().astype(np.float64) for arm, _ in ARMS)
    m = min(len(wa), len(wb))
    cos = float(wa[:m] @ wb[:m] / max(np.linalg.norm(wa[:m]) * np.linalg.norm(wb[:m]), 1e-12))
    worst, mid = int(np.argmin(psnr)), k // 2
    pick = slice(0, k, 6)
    af, bf = a[pick].astype(np.float32), b[pick].astype(np.float32)
    cid = f"{sol}_f{n}_{task}_s{seed}"
    (PUB / "png").mkdir(parents=True, exist_ok=True)
    crops = {}
    for tag, idx in (("worst", worst), ("mid", mid)):
        pair = [rgb(str(stem(arm, n, sol, task, seed)) + ".mp4", idx) for arm, _ in ARMS]
        x0, y0 = window(*pair)
        crops[tag] = [x0, y0]
        for (arm, _), im in zip(ARMS, pair):
            Image.fromarray(im).save(PUB / "png" / f"{cid}_{arm}_{tag}.png")
            Image.fromarray(im[y0 : y0 + CH, x0 : x0 + CW]).resize((2 * CW, 2 * CH), Image.LANCZOS).save(PUB / "png" / f"{cid}_{arm}_{tag}_crop.png")
    return dict(frames=k, psnr_mean=float(np.mean(psnr)), psnr_min=float(np.min(psnr)), pcc_mean=float(np.mean(pcc)), pcc_min=float(np.min(pcc)),
                audio_cos=cos, worst=worst, mid=mid, crops=crops, grid=dict(hifi=grid(af), lofi=grid(bf), diff=grid(bf - af)))


def control(sol, n, task):
    """First-pass and grid numbers of two HiFi2 clips of different seeds: what any two renders differ by."""
    a, b = (luma(str(stem("hifi", n, sol, task, s)) + ".mp4")[::6].astype(np.float32) for s in (0, 1))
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
    for sol, n, task in groups():
        have = seeds(sol, n, task)
        for seed in have:
            cid = f"{sol}_f{n}_{task}_s{seed}"
            c = out.setdefault(cid, {})
            for arm, _ in ARMS:
                if arm not in c:
                    src = stem(arm, n, sol, task, seed)
                    mp4, lift_db = export(f"{cid}_{arm}", src, mod)
                    c[arm] = dict(raw=measure(str(src) + ".mp4"),
                                  served=dict(measure(str(mp4)), lift_db=lift_db, sound_minus_picture_s=seconds(mp4, "a:0") - seconds(mp4, "v:0")))
            if "look" not in c:
                c["look"] = look(sol, n, task, seed)
            save(out)
            a, b, lk = c["hifi"]["served"], c["lofi"]["served"], c["look"]
            print(f"[sheet916] {cid}: PSNR mean {lk['psnr_mean']:.2f} min {lk['psnr_min']:.2f} (frame {lk['worst']}), PCC {lk['pcc_mean']:.4f}, "
                  f"audio cos {lk['audio_cos']:.4f}; served LUFS {a['lufs']} / {b['lufs']}, floor {a['floor']:.1f} / {b['floor']:.1f} dBFS, "
                  f"clipped {a['clipped']:.4f} / {b['clipped']:.4f} %, grid lofi/hifi x16 {lk['grid']['lofi']['x16'] / lk['grid']['hifi']['x16']:.3f}", flush=True)
        key = f"control_{sol}_f{n}_{task}"
        if len(have) == 2 and key not in out:
            out[key] = control(sol, n, task)
            save(out)
            print(f"[sheet916] {key}: {out[key]}", flush=True)


def records():
    """Both arms' gens in fasth3_ab's shape, the arm name carrying the fidelity: `hifi:243.t2v.d2`."""
    recs = []
    for arm, _ in ARMS:
        f = ROOT / arm / "results.jsonl"
        for line in f.read_text().splitlines() if f.exists() else []:
            r = json.loads(line)
            recs.append(dict(r, arm=f"{arm}:{r['arm']}", pid=arm))
    for tip in ("tip", "tip1"):  # one process ran both fidelities: a block is `243.t2v.lofi`
        f = ROOT / tip / "results.jsonl"
        for line in f.read_text().splitlines() if f.exists() else []:
            r = json.loads(line)
            recs.append(dict(r, arm=f"{r['fidelity']}:{r['frames']}.{r['task']}.{tip}", pid=f"{tip}.{r['pid']}"))
    return recs


def timing(recs):
    """{block: {arm: means of the steady clips}}: clip, fasth3_ab's parts, ms per forward per stage."""
    out = {}
    for r in fasth3_ab.steady(recs):
        arm, block = r["arm"].split(":")
        fw = [later for _, later in fasth3_ab.stage_forwards(r)]
        first = [f for f, _ in fasth3_ab.stage_forwards(r)]
        out.setdefault(block, {}).setdefault(arm, []).append(dict(fasth3_ab.split(r), clip=r["wall_s"], fwd=fw, first=first, steps=r["step_end_s"]))
    res = {}
    for block, arms in out.items():
        for arm, ps in arms.items():
            m = {k: st.fmean(p[k] for p in ps) for k in ps[0] if k not in ("fwd", "first", "steps")}
            m["n"] = len(ps)
            m["fwd_ms"] = [1000 * st.median(sum((p["fwd"][i] for p in ps), [])) if any(p["fwd"][i] for p in ps) else None for i in range(len(ps[0]["fwd"]))]
            m["first_ms"] = [1000 * st.fmean(p["first"][i] for p in ps) for i in range(len(ps[0]["first"]))]
            m["step_ms"] = [1000 * st.fmean(p["steps"][i] - (p["steps"][i - 1] if i else 0.0) for p in ps) for i in range(len(ps[0]["steps"]))]
            res.setdefault(block, {})[arm] = m
    return res


def summary(out):
    recs = records()
    tm = timing(recs)
    res = {"timing": tm, "table": fasth3_ab.table(recs) if recs else "no gens", "cells": {}}
    for sol, n, task in groups():
        cs = [out[f"{sol}_f{n}_{task}_s{s}"] for s in (0, 1) if f"{sol}_f{n}_{task}_s{s}" in out]
        if not cs:
            continue
        aud = {}
        for kind in ("raw", "served"):
            for k in KEYS:
                aud[f"{kind}_{k}"] = {arm: st.fmean(c[arm][kind][k] for c in cs) for arm, _ in ARMS}
        aud["sound_minus_picture_s"] = {arm: max((c[arm]["served"]["sound_minus_picture_s"] for c in cs), key=abs) for arm, _ in ARMS}
        t = tm.get(f"{n}.{task}.{sol}", {})
        res["cells"][f"{sol}_f{n}_{task}"] = dict(
            seeds=len(cs), audio=aud,
            saved_s=t["hifi"]["clip"] - t["lofi"]["clip"] if len(t) == 2 else None,
            saved_forwards_s=t["hifi"]["forwards"] - t["lofi"]["forwards"] if len(t) == 2 else None,
            psnr_mean=st.fmean(c["look"]["psnr_mean"] for c in cs), psnr_min=min(c["look"]["psnr_min"] for c in cs),
            pcc_mean=st.fmean(c["look"]["pcc_mean"] for c in cs), pcc_min=min(c["look"]["pcc_min"] for c in cs),
            audio_cos=st.fmean(c["look"]["audio_cos"] for c in cs),
            grid_lofi_over_hifi={k: st.fmean(c["look"]["grid"]["lofi"][k] / c["look"]["grid"]["hifi"][k] for c in cs) for k in GRID},
            grid_diff={k: st.fmean(c["look"]["grid"]["diff"][k] for c in cs) for k in GRID},
            control=out.get(f"control_{sol}_f{n}_{task}"),
        )
    return res


def page(out):
    res = summary(out)
    (WORK / "summary.json").write_text(json.dumps(res, indent=1))
    e = html.escape
    td = lambda cells, tag="td": "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    name = lambda key: (lambda sol, n, task: [SECONDS[int(n[1:])], TASK[task], SOLS[sol]])(*key.split("_"))
    ms = lambda v: " / ".join("-" if x is None else f"{x:.0f}" for x in v)
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V: HiFi2 beside LoFi ring attention matmuls</title>",
         "<style>body{font:14px sans-serif;margin:16px;max-width:1900px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #bbb;padding:3px 7px;text-align:right}th{background:#eee}td.l,th.l{text-align:left}"
         "video{width:660px;display:block}img{display:block}pre{background:#f4f4f4;padding:8px;overflow-x:auto}h2{margin-top:28px}"
         ".clip td{border:0;vertical-align:top;text-align:left}</style>",
         "<h1>LightX2V on TT (4 steps, 1344x768): HiFi2 beside LoFi ring attention matmuls</h1>",
         "<p>The ring attention's QK^T and softmax @ V matmuls at HiFi2 (LightX2V's default today) and at LoFi "
         "(MINIMAX_H3_SDPA_MM_FIDELITY). 'Sol default, landing head' = the task's code commit on ltx-rt, where LightX2V runs Sol "
         "by default (2 of 4 steps dense, 2 sparse) and LoFi is the default under test: both fidelities ran as blocks in one "
         "process, HiFi2 through the off switch. 'old tree' = the first round, one fidelity per process, Sol set by env (d2 = "
         "the same 2 dense + 2 sparse steps; off = all 4 dense). Same prompt, key frames and seeds 0 and 1, same box (blx04). Each pair plays the clip's own "
         f"picture with its sound after sulphur's served export (lift to -18 dB, limit, AAC 192k; sulphur {e(out.get('sulphur_head', ''))}). "
         "Left: HiFi2. Right: LoFi.</p>",
         "<h2>Speed (steady clips: each block's first clip is left out)</h2><table>",
         td(["clip", "job", "Sol", "fidelity", "clips", "set-up (s)", "forwards (s)", "ms per forward, per stage", "each step (ms)",
             "decode device (s)", "decode joining (s)", "whole clip (s)", "saved by LoFi: forwards / whole clip (s)"], "th")]
    for block, arms in res["timing"].items():
        n, task, sol = block.split(".")
        for arm, lab in ARMS:
            if arm in arms:
                t = arms[arm]
                saved = [arms["hifi"][k] - arms["lofi"][k] for k in ("forwards", "clip")] if arm == "lofi" and "hifi" in arms else None
                h.append(td([SECONDS[int(n)], TASK[task], SOLS[sol], lab, t["n"], f"{t['set-up']:.2f}", f"{t['forwards']:.2f}", ms(t["fwd_ms"]),
                             ms(t["step_ms"]), f"{t['decode device']:.2f}", f"{t['decode joining']:.2f}", f"{t['clip']:.2f}",
                             "" if saved is None else f"{saved[0]:+.2f} / {saved[1]:+.2f}"]))
    h.append(f"</table><p>All parts of each clip (they sum to the whole clip):</p><pre>{e(res['table'])}</pre>")
    h.append("<h2>VBench, HiFi2 against LoFi (same seeds)</h2>")
    f = VB / "vbench.txt"
    h.append(f"<pre>{e(f.read_text()) if f.exists() else 'scoring not finished'}</pre>")
    h.append("<h2>Sound, each clip by itself (means over the seeds)</h2><table>")
    h.append(td(["clip", "job", "Sol", "track", "fidelity", "loudness (LUFS)", "range (LU)", "true peak (dBTP)", "clipped (%)", "noise floor (dBFS)",
                 "voiced (%)", "sound minus picture (s)"], "th"))
    for key, r in res["cells"].items():
        a = r["audio"]
        for kind, lab in (("raw", "raw"), ("served", "after export")):
            for arm, alab in ARMS:
                h.append(td(name(key) + [lab, alab] + [f"{a[f'{kind}_{k}'][arm]:.{4 if k == 'clipped' else 1}f}" for k in KEYS]
                            + [f"{a['sound_minus_picture_s'][arm]:+.3f}" if kind == "served" else ""]))
    h.append("</table><p>Voiced: the share of 64 ms frames with a clear pitch at 80-400 Hz. The prompt asks for no speech.</p>")
    h.append("<h2>First pass, LoFi against HiFi2 (not the verdict) and the grid check</h2><table>")
    h.append(td(["clip", "job", "Sol", "seeds", "PSNR (dB)", "lowest frame (dB)", "PCC", "lowest frame", "audio cosine",
                 "PSNR of two HiFi2 seeds (dB)", *[f"grid step LoFi/HiFi2: {k}" if k == "x8" else k for k in GRID]], "th"))
    for key, r in res["cells"].items():
        g, c = r["grid_lofi_over_hifi"], r["control"] or {}
        h.append(td(name(key) + [r["seeds"], f"{r['psnr_mean']:.2f}", f"{r['psnr_min']:.2f}", f"{r['pcc_mean']:.4f}", f"{r['pcc_min']:.4f}",
                                 f"{r['audio_cos']:.4f}", f"{c['psnr_mean']:.2f}" if c else "", *[f"{g[k]:.3f}" for k in GRID]]))
    h.append("</table><p>Grid step: the mean brightness step across every 8, 16 or 32 px boundary over the mean step elsewhere, "
             "LoFi divided by HiFi2. 1.000 means LoFi adds no grid or seam of that pitch.</p>")
    h.append("<table>" + td(["clip", "job", "Sol", "difference picture", *GRID], "th"))
    for key, r in res["cells"].items():
        for lab, g in (("LoFi minus HiFi2, same seed", r["grid_diff"]), ("HiFi2 minus HiFi2, other seed", (r["control"] or {}).get("grid"))):
            if g:
                h.append(td(name(key) + [lab, *[f"{g[k]:.3f}" for k in GRID]]))
    h.append("</table><p>The same grid step on a difference picture. Two HiFi2 renders of different seeds are the yardstick: "
             "a difference between any two renders carries the decoder's 8 px pattern.</p>")
    for sol, n, task in groups():
        cids = [f"{sol}_f{n}_{task}_s{s}" for s in (0, 1) if f"{sol}_f{n}_{task}_s{s}" in out]
        if not cids:
            continue
        h.append(f"<h2>{SECONDS[n]}, {TASK[task]} job, {SOLS[sol]}</h2><table class=clip>")
        for cid in cids:
            c, seed = out[cid], cid[-1]
            lk = c["look"]
            vid = lambda arm: f"<video controls preload=none poster='png/{cid}_{arm}_mid.png' src='mp4/{cid}_{arm}.mp4'></video>"
            cap = lambda arm, lab: (f"{lab}, seed {seed}: {c[arm]['served']['lufs']} LUFS, floor {c[arm]['served']['floor']:.1f} dBFS, "
                                    f"clipped {c[arm]['served']['clipped']:.4f} % &middot; full frames: <a href='png/{cid}_{arm}_mid.png'>middle</a>, "
                                    f"<a href='png/{cid}_{arm}_worst.png'>frame {lk['worst']}</a>")
            h.append(f"<tr><td>{vid('hifi')}{cap('hifi', 'HiFi2')}</td><td>{vid('lofi')}{cap('lofi', 'LoFi')} "
                     f"(PSNR {lk['psnr_mean']:.1f} dB, lowest {lk['psnr_min']:.1f} dB at frame {lk['worst']})</td></tr>")
            for tag, what in (("mid", f"middle frame {lk['mid']}"), ("worst", f"frame {lk['worst']}, the lowest PSNR")):
                x0, y0 = lk["crops"][tag]
                img = lambda arm: f"<img width={2 * CW} height={2 * CH} loading=lazy src='png/{cid}_{arm}_{tag}_crop.png'>"
                h.append(f"<tr><td>{img('hifi')}HiFi2, {what}: 2x crop at x {x0}, y {y0} (where the two differ most)</td>"
                         f"<td>{img('lofi')}LoFi, same frame and crop</td></tr>")
        h.append("</table>")
    PUB.mkdir(parents=True, exist_ok=True)
    tmp = PUB / "index.tmp"
    tmp.write_text("\n".join(h))
    tmp.replace(PUB / "index.html")
    print(f"[sheet916] page {PUB / 'index.html'}; summary {WORK / 'summary.json'}")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] != ["page"]:
        do_measure()
    page(json.loads((WORK / "sheet.json").read_text()))
