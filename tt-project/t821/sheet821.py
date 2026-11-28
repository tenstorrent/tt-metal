"""t821: LightX2V dense beside Sol d2, 6 s and 10 s, text and image jobs, seeds 0-4: audio, frames and the sheet.

CPU only; reads the clips task 772's jobs wrote and writes /home/smarton/fasth3/private/sol-lightx2v-sheet/.
Per clip (dense and d2 alike, user msg 1179 / 1202):
- the raw track with the Sol sheet's own measures (tt-project/t828/audio828.py measure: ebur128 integrated loudness
  and range, true peak, clipped share, noise floor, voiced share);
- the same track through sulphur's served H3 export (ltx_server/audio_limit.py lift() to -18 dB then limit(), s16le,
  AAC 192k stereo, as ltx_server/h3.py _pcm does for mode h3-fast), muxed with the clip's own picture, measured again.
Per cell: per-frame PSNR against dense, full-size frames (worst frame and the middle one), and a grid check: the
step in luma across every 8/16/32 px boundary against the step elsewhere, for dense, d2 and their difference.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t821/sheet821.py [measure|page]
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
sys.path.insert(0, str(HERE.parent / "t828"))
from audio828 import measure  # noqa: E402  (the Sol sheet's measures; reads only)

ROOT = Path("/home/smarton/fasth3/data/t772/out")
VB = Path("/home/smarton/fasth3/data/t772/vb")
WORK = Path("/home/smarton/fasth3/data/t821/sheet")
PUB = Path("/home/smarton/fasth3/private/sol-lightx2v-sheet")
SULPHUR = "/home/smarton/sulphur/ltx-server"
EVAL = {158: ROOT / "eval.json", 243: Path("/home/smarton/fasth3/data/t821/view/eval.json")}
W, H, RATE = 1344, 768, 32000
LEVEL_DB = -18.0  # h3.py audio_level_db: every H3 mode but 10Eros-Max V1
SECONDS = {158: "6 s", 243: "10 s"}
TASK = {"t2v": "text", "fl2v": "image"}
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2"]
KEYS = ("lufs", "lra", "peak", "clipped", "floor", "voiced")


def cells():
    for n in (158, 243):
        for task in ("t2v", "fl2v"):
            for seed in range(5):
                yield n, task, seed


def stem(n, arm, task, seed):
    return ROOT / f"lightx2v_f{n}" / arm / f"{task}_s{seed}"


def served_module():
    git = lambda *a: subprocess.run(["git", "-C", SULPHUR, *a], capture_output=True, text=True, check=True).stdout
    copy = WORK / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(git("show", "HEAD:ltx_server/audio_limit.py"))
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, git("rev-parse", "--short=12", "HEAD").strip()


def export(key, src, mod):
    """The clip's raw waveform through sulphur's export, muxed with its own picture; the lift applied, in dB."""
    x = np.load(str(src) + ".npy").astype(np.float32).reshape(-1, np.load(str(src) + ".npy").shape[-1])[:2]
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


def look(n, task, seed):
    d, s = luma(str(stem(n, "dense", task, seed)) + ".mp4"), luma(str(stem(n, "d2", task, seed)) + ".mp4")
    k = min(len(d), len(s))
    psnr = [float(10 * np.log10(255.0**2 / max(float(np.mean((d[i].astype(np.float32) - s[i]) ** 2)), 1e-9))) for i in range(k)]
    worst, mid = int(np.argmin(psnr)), k // 2
    pick = slice(0, k, 6)
    df, sf = d[pick].astype(np.float32), s[pick].astype(np.float32)
    cid = f"f{n}_{task}_s{seed}"
    (PUB / "png").mkdir(parents=True, exist_ok=True)
    (WORK / "look").mkdir(parents=True, exist_ok=True)
    for tag, idx in (("worst", worst), ("mid", mid)):
        pair = [rgb(str(stem(n, arm, task, seed)) + ".mp4", idx) for arm in ("dense", "d2")]
        for arm, im in zip(("dense", "d2"), pair):
            Image.fromarray(im).save(PUB / "png" / f"{cid}_{arm}_{tag}.png")
        Image.fromarray(np.concatenate(pair, axis=0)).save(WORK / "look" / f"{cid}_{tag}.png")  # dense over d2, full size
    return dict(frames=k, psnr_mean=float(np.mean(psnr)), psnr_min=float(np.min(psnr)), worst=worst, mid=mid,
                grid=dict(dense=grid(df), d2=grid(sf), diff=grid(sf - df)))


def control(n, task):
    """Grid numbers of the difference of two dense clips (seed s against s+1): what any two renders differ by."""
    v = [luma(str(stem(n, "dense", task, s)) + ".mp4")[::6].astype(np.float32) for s in range(5)]
    g = [grid(v[s][:k] - v[(s + 1) % 5][:k]) for s in range(5) for k in [min(len(v[s]), len(v[(s + 1) % 5]))]]
    return {k: st.fmean(x[k] for x in g) for k in g[0]}


def do_measure():
    out_path = WORK / "sheet.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    mod, head = served_module()
    out["sulphur_head"] = head
    for n, task, seed in cells():
        cid = f"f{n}_{task}_s{seed}"
        c = out.setdefault(cid, {})
        for arm in ("dense", "d2"):
            if arm not in c:
                src = stem(n, arm, task, seed)
                mp4, lift_db = export(f"{cid}_{arm}", src, mod)
                c[arm] = dict(raw=measure(str(src) + ".mp4"), served=dict(measure(str(mp4)), lift_db=lift_db))
        if "look" not in c:
            c["look"] = look(n, task, seed)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(out_path)
        a, b = c["dense"]["served"], c["d2"]["served"]
        print(f"[sheet821] {cid}: served LUFS dense {a['lufs']} d2 {b['lufs']}, floor {a['floor']:.1f} / {b['floor']:.1f} dBFS, "
              f"clipped {a['clipped']:.4f} / {b['clipped']:.4f} %, PSNR mean {c['look']['psnr_mean']:.2f} min {c['look']['psnr_min']:.2f} "
              f"at frame {c['look']['worst']}, grid d2/dense x16 {c['look']['grid']['d2']['x16'] / c['look']['grid']['dense']['x16']:.3f}", flush=True)
    for n in (158, 243):
        for task in ("t2v", "fl2v"):
            if f"control_f{n}_{task}" not in out:
                out[f"control_f{n}_{task}"] = control(n, task)
                tmp = out_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(out, indent=1))
                tmp.replace(out_path)
                print(f"[sheet821] control f{n}_{task}: {out[f'control_f{n}_{task}']}", flush=True)


def timing(n, arm, task):
    rows = [json.loads(x) for x in (ROOT / f"lightx2v_f{n}" / arm / "results.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("kind") == "timed" and r["task"] == task]
    m = lambda f: st.fmean(f(r) for r in rows)
    return dict(n=len(rows), wall=m(lambda r: r["wall_s"]), to1=m(lambda r: r["to_step1_s"]), step2=m(lambda r: r["step_ms"][0]),
                sparse=m(lambda r: st.fmean(r["step_ms"][1:])), after=m(lambda r: r["after_denoise_s"]),
                steps=m(lambda r: sum(r["step_ms"]) / 1000.0))


def summary(out):
    """Per length and task: timings, first-pass numbers and the audio measures, means over seeds 0-4 (sd of dense seeds)."""
    res = {}
    for n in (158, 243):
        ev = {(e.get("cell"), e.get("arm"), e.get("task")): e for e in json.loads(EVAL[n].read_text())} if EVAL[n].exists() else {}
        for task in ("t2v", "fl2v"):
            cs = [out[f"f{n}_{task}_s{s}"] for s in range(5)]
            aud = {}
            for kind in ("raw", "served"):
                for k in KEYS:
                    d, a = [c["dense"][kind][k] for c in cs], [c["d2"][kind][k] for c in cs]
                    aud[f"{kind}_{k}"] = dict(dense=st.fmean(d), d2=st.fmean(a), gap=st.fmean(a) - st.fmean(d), dense_sd=st.stdev(d),
                                              worst_gap=max((y - x for x, y in zip(d, a)), key=abs))
            g = {k: st.fmean(c["look"]["grid"]["d2"][k] / c["look"]["grid"]["dense"][k] for c in cs) for k in cs[0]["look"]["grid"]["d2"]}
            res[f"f{n}_{task}"] = dict(
                dense=timing(n, "dense", task), d2=timing(n, "d2", task), audio=aud, grid_d2_over_dense=g,
                grid_diff={k: st.fmean(c["look"]["grid"]["diff"][k] for c in cs) for k in g},
                grid_control=out.get(f"control_f{n}_{task}"),
                psnr_frames=st.fmean(c["look"]["psnr_mean"] for c in cs), psnr_min=min(c["look"]["psnr_min"] for c in cs),
                first_pass=ev.get((f"lightx2v_f{n}", "d2", task)),
            )
    return res


def page(out):
    res = summary(out)
    (WORK / "summary.json").write_text(json.dumps(res, indent=1))
    e = html.escape
    td = lambda cells, tag="td": "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V: dense beside Sol d2</title>",
         "<style>body{font:14px sans-serif;margin:16px;max-width:1500px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #bbb;padding:3px 7px;text-align:right}th{background:#eee}td.l,th.l{text-align:left}"
         "video{width:660px;display:block}pre{background:#f4f4f4;padding:8px}h2{margin-top:28px}.clip td{border:0;vertical-align:top;text-align:left}</style>",
         "<h1>LightX2V on TT (4 steps, 1344x768): dense beside Sol d2</h1>",
         "<p>Sol d2 = the first 2 of 4 denoise steps dense, the last 2 sparse; the first 2 blocks dense; sinks on; tau 1. "
         "Same prompts, seeds 0-4, same box (blx04). Each pair plays the clip's own picture with its sound after sulphur's served export "
         f"(lift to -18 dB, limit to -2 dBFS, AAC 192k; sulphur {e(out.get('sulphur_head', ''))}). Left: dense. Right: Sol d2.</p>",
         "<h2>Speed</h2><table>",
         td(["clip", "job", "arm", "gens", "to end of step 1 (s)", "step 2 (ms)", "steps 3-4, each (ms)", "after denoise (s)", "whole clip (s)"], "th")]
    for key, r in res.items():
        n, task = key.split("_")
        for arm, lab in (("dense", "dense"), ("d2", "Sol d2")):
            t = r[arm]
            h.append(td([SECONDS[int(n[1:])], TASK[task], lab, t["n"], f"{t['to1']:.2f}", f"{t['step2']:.0f}", f"{t['sparse']:.0f}", f"{t['after']:.2f}", f"{t['wall']:.2f}"]))
    h.append("</table><p>Steps 3-4 are the ones Sol makes sparse. Whole clip = to end of step 1 + steps 2-4 + after denoise.</p>")
    h.append("<h2>VBench, dense against Sol d2 (same seeds)</h2>")
    for n in (158, 243):
        f = VB / f"vbench_lightx2v_f{n}.d2.txt"
        h.append(f"<h3>{SECONDS[n]}</h3><pre>{e(f.read_text()) if f.exists() else 'scoring not finished'}</pre>")
    h.append("<p>The script lists a second prompt set (ex2) as missing: these runs have one prompt per job type.</p>")
    h.append("<h2>Sound, each clip by itself (means over 5 seeds)</h2><table>")
    h.append(td(["clip", "job", "track", "arm", "loudness (LUFS)", "range (LU)", "true peak (dBTP)", "clipped (%)", "noise floor (dBFS)", "voiced (%)"], "th"))
    for key, r in res.items():
        n, task = key.split("_")
        for kind, lab in (("raw", "raw"), ("served", "after export")):
            for arm, alab in (("dense", "dense"), ("d2", "Sol d2")):
                a = r["audio"]
                h.append(td([SECONDS[int(n[1:])], TASK[task], lab, alab] + [f"{a[f'{kind}_{k}'][arm]:.{4 if k == 'clipped' else 1}f}" for k in KEYS]))
    h.append("</table><h2>First pass (not the verdict) and the grid check</h2><table>")
    h.append(td(["clip", "job", "PSNR vs dense (dB)", "lowest frame, luma (dB)", "audio cosine", "grid step d2/dense: x8", "x16", "x32", "y8", "y16", "y32"], "th"))
    for key, r in res.items():
        n, task = key.split("_")
        fp = r["first_pass"] or {}
        g = r["grid_d2_over_dense"]
        h.append(td([SECONDS[int(n[1:])], TASK[task], fp.get("psnr_mean", ""), f"{r['psnr_min']:.2f}", fp.get("cos_mean", ""),
                     *[f"{g[k]:.3f}" for k in ("x8", "x16", "x32", "y8", "y16", "y32")]]))
    h.append("</table><p>Grid step: the mean brightness step across every 8, 16 or 32 px boundary over the mean step elsewhere, "
             "Sol d2 divided by dense. 1.000 means Sol adds no grid of that pitch.</p>")
    h.append("<table>" + td(["clip", "job", "difference picture", "x8", "x16", "x32", "y8", "y16", "y32"], "th"))
    for key, r in res.items():
        n, task = key.split("_")
        for lab, g in (("Sol d2 minus dense, same seed", r["grid_diff"]), ("dense minus dense, next seed", r.get("grid_control"))):
            if g:
                h.append(td([SECONDS[int(n[1:])], TASK[task], lab, *[f"{g[k]:.3f}" for k in ("x8", "x16", "x32", "y8", "y16", "y32")]]))
    h.append("</table><p>The same grid step taken on a difference picture. Two dense renders of different seeds are the yardstick: "
             "a difference between any two renders carries the decoder's 8 px pattern.</p>")
    for n in (158, 243):
        for task in ("t2v", "fl2v"):
            h.append(f"<h2>{SECONDS[n]}, {TASK[task]} job</h2><table class=clip>")
            for seed in range(5):
                cid = f"f{n}_{task}_s{seed}"
                c = out[cid]
                vid = lambda arm: f"<video controls preload=none poster='png/{cid}_{arm}_mid.png' src='mp4/{cid}_{arm}.mp4'></video>"
                cap = lambda arm, lab: (f"{lab}, seed {seed}: {c[arm]['served']['lufs']} LUFS, floor {c[arm]['served']['floor']:.1f} dBFS, "
                                        f"clipped {c[arm]['served']['clipped']:.4f} % &middot; frames: <a href='png/{cid}_{arm}_mid.png'>middle</a>, "
                                        f"<a href='png/{cid}_{arm}_worst.png'>frame {c['look']['worst']}</a>")
                h.append(f"<tr><td>{vid('dense')}{cap('dense', 'dense')}</td><td>{vid('d2')}{cap('d2', 'Sol d2')} (lowest PSNR {c['look']['psnr_min']:.1f} dB there)</td></tr>")
            h.append("</table>")
    PUB.mkdir(parents=True, exist_ok=True)
    tmp = PUB / "index.tmp"
    tmp.write_text("\n".join(h))
    tmp.replace(PUB / "index.html")
    print(f"[sheet821] page {PUB / 'index.html'}; summary {WORK / 'summary.json'}")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] != ["page"]:
        do_measure()
    page(json.loads((WORK / "sheet.json").read_text()))
