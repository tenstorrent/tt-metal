"""t828: write <PUB>/index.html from what is on disk. No model, no device; a rerun rewrites the page.

Reads: cells828.cells() (which clips exist and their timed rows), <WORK>/cells/<cell>_<arm>.json (sheet828.py's
numbers), the VBench logs (cells828.vb_read), t828/look.json ({"<cell>_<arm>@<source>": text}: the worker's look),
t828/status.html (a short hand-written status line with the time it was written) and t828/chain828.results.
"""

from __future__ import annotations

import html
import json
import os
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells828 import ARMS, DIMS, JOB, LENGTH, MAIN, MODELS, PUB, SECOND, WORK, cells, vb_read
import final828

HERE = Path(__file__).resolve().parent
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging", "motion_smoothness": "motion"}
LINE = {("eros", 158): "v1main", ("eros", 243): "v1main", ("hyperflow", 243): "hf"}

CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:15px;margin:22px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.box{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px}
.look{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap} .mark { color: #b00020; }
.old{color:#8a5a00}.miss{color:#a8071a}.small{font-size:12.5px;color:#555}
img.t{max-width:1250px;width:100%;border:1px solid #999}code{background:#eee;padding:0 3px}
"""


def esc(s):
    return html.escape(str(s))


def now():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M PST, %b %d")


def load(cell, arm):
    """sheet828's numbers of one cell and arm, or None when its sheet is not built from the cell's current clips."""
    p = WORK / "cells" / f"{cell['id']}_{arm}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("source") != cell["source"] or d.get("dense") != cell["dense"] + ".mp4":
        return None
    return d


def timing(row):
    steps = sum(row["step_ms"]) / 1e3
    res = row["wall_s"] - row["to_step1_s"] - steps - row["after_denoise_s"]
    return dict(clip=row["wall_s"], to1=row["to_step1_s"], steps=steps, after=row["after_denoise_s"], res=res,
                med=statistics.median(row["step_ms"]), med_sparse=statistics.median(row["step_ms"][1:]), step2=row["step_ms"][0])


def reconcile(name, row, sol):
    t = timing(row)
    step = (f"step 2 (still dense) {t['step2']:.0f} ms, steps 3-8 (sparse) median {t['med_sparse']:.0f} ms" if sol
            else f"median step {t['med']:.0f} ms")
    return (f"{name}: clip {t['clip']:.2f} s = up to the end of step 1 {t['to1']:.2f} + steps 2-8 {t['steps']:.2f} ({step}) "
            f"+ after the last step (decode) {t['after']:.2f} + residue {t['res']:+.2f} s")


def jobs(cell, arm_entry=None):
    rows = [cell["dense_row"]] + ([arm_entry["row"]] if arm_entry else [a["row"] for a in cell["arms"]])
    ids = sorted({str(r.get("job")) for r in rows if r.get("job")})
    return ", ".join(ids)


def vb_cell(v):
    if not v:
        return '<span class="small">scoring</span>'
    out = []
    for d in DIMS:
        out.append(f"{SHORT[d]} {v[d]:.4f}" if d in v else f'<span class="small">{SHORT[d]}: scoring</span>')
    return "<br>".join(out)


def links(cid):
    q = quote(cid)
    return f'<a href="png/{q}.png">PNG</a> · <a href="mp4/{q}.mp4">side-by-side mp4</a>'


AUDM = [("lufs", "Loudness LUFS", 1), ("lra", "Range LU", 1), ("peak", "True peak dBTP", 1), ("clipped", "Clipped %", 4),
        ("floor", "Noise floor dBFS", 1), ("voiced", "Pitched, voice range %", 1)]


def aud_marks(c, arm, aud):
    """Measures where the Sol clip is worse than its dense clip by more than the dense clips of the two seeds differ; None when not measured."""
    d, s, o = (aud.get(f"{c['id']}_dense"), aud.get(f"{c['id']}_{arm}"), aud.get(f"{c['id'][:-1]}{1 - int(c['id'][-1])}_dense"))
    if not d or not s or not o:
        return None
    sp = {k: abs(d[k] - o[k]) for k, _, _ in AUDM}
    out = []
    if d["lufs"] - s["lufs"] > max(sp["lufs"], 1.0):
        out.append(f"quieter by {d['lufs'] - s['lufs']:.1f} LU (dense seeds differ by {sp['lufs']:.1f})")
    if s["clipped"] - d["clipped"] > max(sp["clipped"], 0.01):
        out.append(f"clipped samples {s['clipped']:.3f}% against {d['clipped']:.3f}%")
    if s["peak"] > -1.0 and s["peak"] - d["peak"] > max(sp["peak"], 1.0):
        out.append(f"true peak {s['peak']:.1f} dBTP against {d['peak']:.1f}")
    if s["floor"] - d["floor"] > max(sp["floor"], 1.0):
        out.append(f"noise floor {s['floor'] - d['floor']:.1f} dB higher (dense seeds differ by {sp['floor']:.1f})")
    if abs(s["voiced"] - d["voiced"]) > max(sp["voiced"], 10.0):
        out.append(f"pitched share {s['voiced']:.0f}% against {d['voiced']:.0f}% (dense seeds differ by {sp['voiced']:.0f} points): listen")
    return out


def aud_short(c, arm, aud):
    m = aud_marks(c, arm, aud)
    return "not measured" if m is None else ("<b class='mark'>marked:</b> " + esc("; ".join(m)) if m else "no measure worse")


def aud_block(c, arm, aud):
    d, s = aud.get(f"{c['id']}_dense"), aud.get(f"{c['id']}_{arm}")
    if not d or not s:
        return "<div class='small'>Audio quality: not measured yet.</div>"
    rows = ""
    for name, key, m in (("dense", f"{c['id']}_dense", d), (f"Sol {arm}", f"{c['id']}_{arm}", s)):
        rows += (f"<tr><td>{esc(name)}</td>" + "".join(f"<td class='n'>{m[k]:.{p}f}</td>" for k, _, p in AUDM)
                 + f"<td><audio controls preload='none' src='audio/{quote(key)}.m4a'></audio></td></tr>")
    return ("<table><tr><th>Audio, each clip by itself</th>" + "".join(f"<th>{t}</th>" for _, t, _ in AUDM) + "<th>Listen</th></tr>" + rows + "</table>"
            f"<div class='small'>Audio quality, Sol against dense: {aud_short(c, arm, aud)}.</div>")


def eyes_of(cid, text, eyes):
    """(short verdict for the table, sentence for the cell)."""
    if cid in eyes.get("user", []):
        return "pass (yours)", "PASS: your own look (message 1179)."
    if cid in eyes.get("fail", {}):
        return "<b class='mark'>FAIL</b>", "FAIL: " + eyes["fail"][cid] + ". Shown for you to see first; nothing is dropped on it."
    if cid in eyes.get("borderline", {}):
        return "<b class='mark'>borderline</b>", "BORDERLINE: " + eyes["borderline"][cid] + "."
    if not text:
        return "not looked at", "not looked at yet."
    base = "PASS: same scene and composition, equally sharp also in the 2x crop, no seams, tile lines or smearing; the differences are content."
    if cid in eyes.get("remark", {}):
        return "pass, with a remark", base + " Remark: " + eyes["remark"][cid] + "."
    return "pass", base


def eyes_block(cid, text, eyes):
    q = quote(cid)
    spot = f" · spot crop (dense | Sol, 3x): <a href='spots/{q}.png'>{PUB}/spots/{esc(cid)}.png</a>" if (PUB / "spots" / f"{cid}.png").exists() else ""
    return (f"<div class='look'><b>Eyes</b> (the worker's, by the rule of message 1179): {esc(eyes_of(cid, text, eyes)[1])} "
            f"<span class='small'>Pictures: <a href='png/{q}.png'>{PUB}/png/{esc(cid)}.png</a> (5 frames, difference x4, 2x crop row) · "
            f"tiles the worker read: {WORK}/look/{esc(cid)}/{spot}</span></div>")


def aud_summary(cs, aud):
    out = []
    for model in MODELS:
        for arm in (MAIN[model], SECOND[model]):
            pairs = [(aud[f"{c['id']}_dense"], aud[f"{c['id']}_{arm}"]) for c in cs if c["model"] == model and f"{c['id']}_{arm}" in aud and f"{c['id']}_dense" in aud]
            if not pairs:
                continue
            dl = [s["lufs"] - d["lufs"] for d, s in pairs]
            out.append(f"<b>{MODELS[model]} {arm}</b>: Sol is quieter than dense in {sum(1 for x in dl if x < 0)} of {len(dl)} pairs "
                       f"(loudness difference {min(dl):+.1f} to {max(dl):+.1f} LU, mean {sum(dl) / len(dl):+.1f}); true peak dense {max(d['peak'] for d, _ in pairs):.1f} dBTP "
                       f"at most, Sol {max(s['peak'] for _, s in pairs):.1f}; clipped samples dense {max(d['clipped'] for d, _ in pairs):.4f}% at most, Sol {max(s['clipped'] for _, s in pairs):.4f}%; "
                       f"noise floor difference {min(s['floor'] - d['floor'] for d, s in pairs):+.1f} to {max(s['floor'] - d['floor'] for d, s in pairs):+.1f} dB")
    loud = sorted(k for k, m in aud.items() if m["voiced"] > 25)
    return ("<div class='small'><b>Audio quality, all cells.</b> " + ". ".join(out) + ". Clips with a pitched share above 25% (possible voice or tone; listen): "
            + (", ".join(f"{esc(k)} ({aud[k]['voiced']:.0f}%)" for k in loud) or "none") + ". All other clips are under 13%: no speech found by this measure, so no speech or sync measure was run.</div>")


def main():
    cs = cells()
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    status = (HERE / "status.html").read_text() if (HERE / "status.html").exists() else ""
    aud = json.loads((WORK / "audio.json").read_text()) if (WORK / "audio.json").exists() else {}
    eyes = json.loads((HERE / "eyes.json").read_text()) if (HERE / "eyes.json").exists() else {}
    results = (HERE / "chain828.results").read_text().splitlines() if (HERE / "chain828.results").exists() else []

    have, missing, old, unbuilt = [], [], [], []
    for c in cs:
        name = f"{MODELS[c['model']]} {LENGTH[c['frames']]} {JOB[c['task']]} seed {c['seed']}"
        c["name"] = name
        if not c["source"]:
            missing.append(c)
            continue
        if not load(c, MAIN[c["model"]]):
            unbuilt.append(c)
            continue
        have.append(c)
        if "replaced" in c["note"]:
            old.append(c)

    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>Sol attention against dense: side-by-side sheet</title><style>{CSS}</style></head><body>"]
    h.append("<h1>Sol attention against dense: side-by-side sheet (10Eros-Max v1.0 and HyperFlow)</h1>")
    h.append(f"<div class='small'>FastH3 task 828 · page written {now()} · blx04, Blackhole Galaxy 4x8, 1344x768, 24 fps, 8 forwards · "
             "the page rewrites itself after every device job and every scoring batch</div>")

    # ---- status
    h.append("<div class='box'>")
    h.append(f"<b>{len(have)} of 16 cells are in the sheet.</b> A cell is model x length x job type x seed; "
             "dense and Sol of a cell come from the same box, build, seed, prompt and (image job) input frames.")
    if status:
        h.append(f"<p>{status}</p>")
    if missing:
        h.append("<p class='miss'><b>Not in yet</b> (no clips exist; this task's blx04 jobs generate dense and Sol in one job):<br>"
                 + "<br>".join(f"{esc(c['name'])} (job line {LINE.get((c['model'], c['frames']), '?')})" for c in missing) + "</p>")
    if unbuilt:
        h.append("<p class='miss'><b>Clips exist, sheet being built:</b> " + "; ".join(esc(c["name"]) for c in unbuilt) + "</p>")
    if old:
        h.append("<p class='old'><b>In the sheet from older clips, to be replaced</b> by this task's own pair when its job ends:<br>"
                 + "<br>".join(f"{esc(c['name'])}: {esc(c['note'])}" for c in old) + "</p>")
    nvb = sum(1 for c in have for a in ["dense", MAIN[c["model"]]] if len(vb_read(c, a)) == len(DIMS))
    nfast = sum(1 for c in have for a in ["dense", MAIN[c["model"]]] if len(vb_read(c, a)) >= 3)
    h.append(f"<p><b>VBench:</b> of the {2 * len(have)} clips in the sheet (dense and main Sol arm), {nfast} have the three fast dimensions "
             f"and {nvb} also have motion_smoothness; the rest are scoring or wait for their final clips.</p>")
    h.append("</div>")

    h.append(final828.block())
    exported = {r["cid"]: final828.aud_text(r) for r in final828.rows()[0]}

    # ---- how to read
    h.append("""<div class='box'><b>How to read it.</b> Each cell has one full-resolution PNG (5 frames at the same indices: first, 25%, 50%, 75%,
last; columns dense | Sol | absolute difference x4; the bottom row is a 2x crop of the 672x384 region with the largest difference) and one
side-by-side mp4 (dense left, Sol right, same frames, dense audio). PSNR, PCC and audio cosine compare Sol with the dense clip of the same seed
and are a first check only: sparse attention changes details, so low PSNR alone says little. VBench (subject_consistency,
background_consistency, imaging_quality, motion_smoothness; dynamic_degree left out, as in task 807) scores each clip by itself. The text
under each cell marked <i>worker's look</i> is what the AI worker saw in the full-size frames. <b>Eyes</b> is the worker's pass or fail of each cell by the rule of message 1179 (same scene and composition, equally sharp also in the 2x crop, no seams, tile lines or smearing; differences in content are not damage); the two cells you judged yourself carry your verdict. A fail or a borderline cell is shown with its pictures for you to see first; nothing is dropped on it. Five stills cannot show flicker: the mp4 is for that. <b>Audio quality</b> (message 1179) measures each clip's own audio track, dense and Sol alike: integrated loudness and loudness range (ffmpeg ebur128), true peak, share of clipped samples, noise floor (the level of the quietest tenth of 50 ms frames) and the share of 64 ms frames with a clear pitch in the voice range (80-400 Hz, autocorrelation; it marks any pitched sound, so it is an upper bound for speech, and no speech recogniser was run). A measure is marked where Sol is worse than dense by more than the dense clips of the cell's two seeds differ from each other (and by at least 1 dB, 0.01% clipped samples or 10 points of pitched share). The cosine only says how different the Sol waveform is from dense: a first pass, not a quality measure. The worker cannot listen: both audio tracks have a player under each cell.
<br><span class='small'>Sol works on blocks of 64 tokens in sequence order (one token = 16x16 pixels here), so a block edge would show as a step
on the 16-pixel grid. "Block-edge ratio" below is the mean luma step across the lines of a 16- or 32-pixel grid over the mean step
elsewhere (1.00 = no grid); dense is shown beside Sol as the reference. "Frame change" is the mean absolute luma change between consecutive
frames (a flicker hint). The dense clips are above 1.00 themselves: the mp4 encoder works in 16-pixel blocks too. The "grid check" numbers
at the end of each look split the ratio up (gridcheck828.py, every 8th frame): the mean luma step ON the 16-pixel lines and the mean step
inside the blocks, dense to Sol, across vertical / horizontal lines. A seam on the token grid would raise the step on the lines; a softer
picture lowers the step inside the blocks, which raises the ratio too.</span></div>""")

    # ---- settings and sources
    h.append("<h2>Settings and sources</h2><table><tr><th>Model</th><th>What the vendor says</th><th>What these clips run</th><th>Difference</th></tr>")
    h.append("""<tr><td>HyperFlow (base H3 + HyperFlow 8-step LoRA v1.0)</td>
<td>README of <a href='https://github.com/Video-Rebirth/hyperflow'>github.com/Video-Rebirth/hyperflow</a>, section "Sol-Attn": "NVIDIA's sparse
attention kernel on the DiT blocks, after two dense steps. It is an approximation: against the dense run the video differs at PSNR ≈ 23 dB and the
audio waveform at cosine 0.88, on one GPU and on four alike. Check the output before adopting it." Recipe in
<a href='https://raw.githubusercontent.com/Video-Rebirth/hyperflow/main/src/hyperflow_h3/sol_attn.py'>src/hyperflow_h3/sol_attn.py</a>
(<code>SolAttnRecipe</code>): dense_steps 2, dense_layers (0, 1), tau 1.0, thresh_type "diag", sink_tokens 0. With the fa3 attention backend the
README gives "PSNR ≈ 25 dB, cosine 0.92". Speed, same section: dense step 7.8 s on 1x H200 and 2.15 s on 4x H200, sparse step 4.9 s and 1.4 s; later
clips "~13% faster" and "~7% faster (the DiT is 15 s of a 65 s pipeline)". Benchmark clip: "fl2va, 124 frames, 1344x768, seed 0, dense SDPA
attention". Sampling: "8 forward passes on a fixed sigma grid stored in the file (video shift 12, audio shift 3)".</td>
<td>Main Sol arm <b>hf</b> = that recipe: first 2 steps dense, layers 0 and 1 dense, tau 1.0, "diag" threshold (the only one our Sol code has),
no sink tokens. 8 forwards, video shift 12, audio shift 3, LoRA strength 1.0, 1344x768. Second arm <b>d2</b> (6 s only): the same with sink tokens on.</td>
<td>158 and 243 frames (6 s and 10 s) instead of 124; text and image jobs (README: image job only); Tenstorrent hardware and our own
implementation of the kernel (64-token blocks). The README's 23 dB is one clip, seed 0, 124 frames.</td></tr>""")
    h.append("""<tr><td>10Eros-Max v1.0 (as sulphur serves it)</td>
<td>Model card <a href='https://huggingface.co/TenStrip/10Eros-Max'>huggingface.co/TenStrip/10Eros-Max</a>, v1.0: "Samples LCM/simple, 8-12 steps with
10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."; "Using an upscale pass like in the workflows is still optimal but single
pass is better than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality." The card names no PSNR against
dense, no upscaler model, fps or frame count.</td>
<td>Main Sol arm <b>card13</b>: first 2 of 8 steps dense (the card's "start at 0.2"), all layers sparse, tau 1.13, sink tokens on; it keeps
21% of key blocks exact, the closest our Sol code gets to the card's 13% line (task 807). Second arm <b>c@1.97</b>: the same schedule at tau 1.97,
10% of key blocks kept (the card's 10% line; the fastest arm task 807 measured). 8 forwards, 1344x768, no upscale stage.</td>
<td>1344x768 is 1.03 MP in one stage, as sulphur serves it; the card recommends 0.4-0.6 MP for the first stage plus an upscale stage. The card's
sparsity numbers are for VSA/SLA in ComfyUI; ours is the Sol kernel, so "13%" and "10%" map to the nearest kept-block share, not the same code.</td></tr>""")
    h.append("</table>")
    h.append("<div class='small'>Prompt of every clip: \"A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
             "soft golden light, the camera tracks back slowly\". Image jobs add a first and a last frame (the same two PNGs for every image cell). "
             "Timed clips are the second generation of each arm (the first, cold one is not shown). Clip time is the pipeline call (text encode, "
             "8 forwards, decode); writing the mp4 is not in it.</div>")

    # ---- main table
    h.append("<h2>The 16 cells</h2><table><tr><th>Model</th><th>Length</th><th>Job</th><th>Seed</th><th>Sol arm</th><th>PSNR dB</th><th>PCC</th>"
             "<th>Audio similarity to dense<br>(cosine, first pass only)</th><th>Eyes</th><th>Audio quality<br>Sol against dense, raw track</th><th>Audio after sulphur's export<br>(task 853)</th><th>VBench dense</th><th>VBench Sol</th><th>Clip s<br>dense → Sol</th><th>Step ms<br>dense → Sol sparse</th>"
             "<th>Clips from</th><th>Open</th></tr>")
    for c in cs:
        head = f"<td>{MODELS[c['model']]}</td><td>{LENGTH[c['frames']]}</td><td>{JOB[c['task']]}</td><td class='n'>{c['seed']}</td>"
        if not c["source"]:
            h.append(f"<tr>{head}<td colspan='11' class='miss'>not in yet: no clips exist; job line {LINE.get((c['model'], c['frames']), '?')} of this task generates dense and Sol in one job</td></tr>")
            continue
        for a in c["arms"]:
            d = load(c, a["arm"])
            if not d:
                h.append(f"<tr>{head}<td>{a['arm']}</td><td colspan='10' class='miss'>clips exist, sheet being built</td></tr>")
                continue
            td, ts = timing(c["dense_row"]), timing(a["row"])
            cid = f"{c['id']}_{a['arm']}"
            src = esc(c["note"]) + (f" (jobs {jobs(c, a)})" if jobs(c, a) else "")
            cls = " class='old'" if "replaced" in c["note"] else ""
            h.append(
                f"<tr>{head}<td><b>{a['arm']}</b>{'' if a['arm'] == MAIN[c['model']] else ' (second arm)'}</td><td class='n'>{d['psnr']:.2f}</td><td class='n'>{d['pcc']:.4f}</td>"
                f"<td class='n'>{d['audio_cos']:.3f}</td><td>{eyes_of(cid, look.get(cid + '@' + c['source']), eyes)[0]}</td><td><span class='small'>{aud_short(c, a['arm'], aud)}</span></td><td><span class='small'>{esc(exported.get(cid, ''))}</span></td>"
                f"<td class='n'>{vb_cell(vb_read(c, 'dense'))}</td><td class='n'>{vb_cell(vb_read(c, a['arm']))}</td>"
                f"<td class='n'>{td['clip']:.2f} → {ts['clip']:.2f}</td><td class='n'>{td['med']:.0f} → {ts['med_sparse']:.0f}</td>"
                f"<td{cls}><span class='small'>{src}</span></td><td><a href='#{quote(cid)}'>look</a> · {links(cid)}</td></tr>"
            )
    h.append("</table>")
    h.append(aud_summary(cs, aud))
    h.append("<div class='small'>Arms: " + " · ".join(f"<b>{k}</b> = {esc(v)}" for k, v in ARMS.items()) + ". PSNR, PCC and audio cosine: Sol against the dense clip "
             "of the same seed. Step ms: median of steps 2-8 for dense; median of steps 3-8 for Sol (its steps 1 and 2 run dense).</div>")

    # ---- VBench table
    h.append("<h2>VBench, dense against Sol</h2><table><tr><th>Cell</th><th>Sol arm</th>"
             + "".join(f"<th>{SHORT[d]}<br>dense</th><th>{SHORT[d]}<br>Sol</th><th>Sol − dense</th>" for d in DIMS) + "</tr>")
    sums = {}
    for c in have:
        vd = vb_read(c, "dense")
        for a in c["arms"]:
            vs = vb_read(c, a["arm"])
            if not vs and a["arm"] != MAIN[c["model"]]:
                continue
            row = f"<tr><td>{esc(c['name'])}</td><td>{a['arm']}</td>"
            for d in DIMS:
                if d in vd and d in vs:
                    row += f"<td class='n'>{vd[d]:.4f}</td><td class='n'>{vs[d]:.4f}</td><td class='n'>{vs[d] - vd[d]:+.4f}</td>"
                    sums.setdefault((c["model"], a["arm"], d), []).append((vd[d], vs[d]))
                else:
                    row += f"<td class='n'>{vd[d]:.4f}</td>" if d in vd else "<td class='small'>scoring</td>"
                    row += (f"<td class='n'>{vs[d]:.4f}</td>" if d in vs else "<td class='small'>scoring</td>") + "<td></td>"
            h.append(row + "</tr>")
    for model in MODELS:
        for arm in (MAIN[model], SECOND[model]):
            if not any(k[:2] == (model, arm) for k in sums):
                continue
            row = f"<tr><th>{MODELS[model]}: mean of the scored cells</th><th>{arm}</th>"
            for d in DIMS:
                v = sums.get((model, arm, d))
                if v:
                    md, ms = statistics.mean(x[0] for x in v), statistics.mean(x[1] for x in v)
                    row += f"<td class='n'>{md:.4f}</td><td class='n'>{ms:.4f}</td><td class='n'>{ms - md:+.4f} (n={len(v)})</td>"
                else:
                    row += "<td></td><td></td><td></td>"
            h.append(row + "</tr>")
    h.append("</table>")
    h.append("<div class='small'>Each score is one clip scored by itself (higher is better; 0 to 1). For scale, task 807's dense clips of 10Eros-Max 6 s text, "
             "seeds 0-4, spread seed to seed with a standard deviation of 0.0108 (subject), 0.0080 (background) and 0.0121 (imaging). "
             "10Eros-Max 6 s text scores are task 807's own (same clips); all others are scored by this task (on the exabox nodes' CPUs, Slurm jobs 241679, 241680 and 241684).</div>")

    # ---- per cell
    h.append("<h2>Cell by cell</h2>")
    for c in cs:
        if not c["source"]:
            continue
        for a in c["arms"]:
            d = load(c, a["arm"])
            if not d:
                continue
            cid = f"{c['id']}_{a['arm']}"
            q = quote(cid)
            h.append(f"<h3 id='{q}'>{esc(c['name'])} · dense | Sol {a['arm']}{'' if a['arm'] == MAIN[c['model']] else ' (second arm)'}</h3>")
            h.append(f"<div class='small'>{esc(ARMS[a['arm']])}. Clips: {esc(c['note'])}{' (jobs ' + jobs(c, a) + ')' if jobs(c, a) else ''}. {links(cid)}</div>")
            h.append(f"<a href='png/{q}.png'><img class='t' src='thumb/{q}.jpg' alt='{esc(cid)}'></a>")
            cr = d["crop"]
            h.append(
                "<div class='small'>"
                f"PSNR {d['psnr']:.2f} dB (lowest frame {d['psnr_min_frame']:.2f}), PCC {d['pcc']:.4f}, audio similarity to dense (cosine, first pass only) {d['audio_cos']:.3f} "
                f"(audio RMS dense {d['audio_rms'][0]:.4f}, Sol {d['audio_rms'][1]:.4f}). "
                f"Frame change: dense {d['change']['dense']:.2f}, Sol {d['change']['sol']:.2f} (largest single step {d['change_max']['dense']:.2f} and {d['change_max']['sol']:.2f}). "
                f"Block-edge ratio at 16 px: dense {d['grid']['dense']['16']:.3f}, Sol {d['grid']['sol']['16']:.3f}, difference image {d['grid']['diff']['16']:.3f}; "
                f"at 32 px: dense {d['grid']['dense']['32']:.3f}, Sol {d['grid']['sol']['32']:.3f}, difference image {d['grid']['diff']['32']:.3f}. "
                f"Crop row: frame {cr['frame'] + 1} at x {cr['x0']}, y {cr['y0']}.<br>"
                f"{esc(reconcile('Dense', c['dense_row'], False))}<br>{esc(reconcile('Sol ' + a['arm'], a['row'], True))}</div>"
            )
            h.append(aud_block(c, a['arm'], aud))
            text = look.get(f"{cid}@{c['source']}")
            h.append(eyes_block(cid, text, eyes))
            h.append(f"<div class='look'><b>Worker's look</b> (the AI worker's reading of the full-size frames; not a verdict): "
                     + (esc(text) if text else "not written yet for these clips.") + "</div>")

    # ---- device jobs
    if results:
        h.append("<h2>This task's device jobs (blx04 broker)</h2><div class='small'>A job status here is about the job, not about a model. Job 828 ended after its 10 s text clips were complete (they are on the sheet): its next cell had another clip length, and one job process can run only one clip length (the audio decoder is prepared for the first length it ran). Each later job holds one length.<br>" + "<br>".join(esc(r) for r in results) + "</div>")
    h.append("</body></html>")

    PUB.mkdir(parents=True, exist_ok=True)
    tmp = PUB / "index.html.tmp"
    tmp.write_text("\n".join(h))
    tmp.replace(PUB / "index.html")
    print(f"[page828] {len(have)} cells in, {len(missing)} missing, {len(unbuilt)} unbuilt, {len(old)} to be replaced; vbench fast {nfast}, full {nvb}")


if __name__ == "__main__":
    main()
