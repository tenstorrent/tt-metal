#!/usr/bin/env python3
"""t807: model-free final hand-off (the wait's on_pass_cmd). Fills report.md's marks from the VBench results, the audio
measures (audio-summary.json) and the look notes (look807.json) at hand and writes the result.json named by $TTP_RESULT.
Safe to run twice. T807_DRY=1 makes no ttp call.
Verdict rule (user msgs 1143 and 1179): PSNR, PCC and audio cosine are a first pass, reported as numbers. Video: VBench not
worse than dense plus the side-by-side look. Audio: its own quality. No arm is dropped on PSNR or cosine."""
import json
import os
import re
import subprocess
from pathlib import Path

P = Path("/home/smarton/fasth3/tt-metal")
D = P / "tt-project/t807"
R = Path("/home/smarton/fasth3/data/t807")
O = R / "vb"
PY = str(P / "python_env/bin/python")
SHEET = "/home/smarton/fasth3/private/card-sparsity-sheet/index.html"
ARMS = {"d1": "d1", "card13": "card13", "card10": "card10", "c168": "c@1.68", "c197": "c@1.97", "wf10": "wf10"}
AB = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging", "motion_smoothness": "motion"}
with open(O / "vbench-final.md", "w") as f:
    subprocess.run([PY, "-I", str(D / "vbsum807.py"), str(O)], stdout=f, check=True)
subprocess.run([PY, "-I", str(D / "sheet807.py"), "--page"], check=False)  # the sheet's VBench column
vb = json.loads((O / "vbench.json").read_text())
aud = json.loads((R / "audio-summary.json").read_text())
look = json.loads((D / "look807.json").read_text())
names = lambda x: ", ".join(x) or "none"


def gap(ck, cell, arm):
    d, a = aud.get(f"{ck}/{cell}/dense") or {}, aud.get(f"{ck}/{cell}/{arm}") or {}
    return (d["lufs"] - a["lufs"], d, a) if "lufs" in d and "lufs" in a else (None, d, a)


def atext(cell, arm):
    g, d, a = gap("v1", cell, arm)
    if g is None:
        return "audio not measured"
    clip = "no clipping" if a["clipped"] <= 0.01 else f"{a['clipped']:.2f}% of samples clipped"
    return f"audio: {clip}, floor {a['floor']:.0f} dBFS (dense {d['floor']:.0f}), {abs(g):.1f} LU {'quieter' if g > 0 else 'louder'} than dense"


MS = sum(1 for p in O.glob("*.ms.log") if any(l.startswith("VB ") for l in p.read_text(errors="replace").splitlines()))


def dec(r):  # motion smoothness sits near 0.992 with a seed sd of 0.0005: 3 decimals would hide its gaps
    return 5 if r["dim"] == "motion_smoothness" else 3


def gp(r):
    return f"{r['gap']:+.{dec(r)}f}"


def lowtxt(r):
    k = dec(r)
    return f"{AB[r['dim']]} {gp(r)} against dense's {r['dense']:.{k}f}, seed sd {r['seed_sd']:.{k}f}"


fill, safe, bad, part, why, short = {}, {8: [], 4: []}, {8: [], 4: []}, {8: [], 4: []}, {8: [], 4: []}, {8: {}, 4: {}}
for n, cell, want in ((8, "eros8_f158", 4), (4, "eros4_f158", 3)):
    for key, arm in ARMS.items():
        rows = [r for r in vb if r["cell"] == cell and r["arm"] == arm and "dim" in r]
        full = [r for r in rows if r["n"] == 5]  # a dimension counts once all 5 seeds are scored
        low = [r for r in full if r["gap"] < 0 and r["verdict"] != "within spread"]
        lk = look["arms"].get(f"v1/{cell}/{arm}") or {}
        fill[f"vb{n}.{key}"] = "; ".join(f"{AB[r['dim']]} {gp(r)} {r['verdict']}" + ("" if r["n"] == 5 else f" ({r['n']} of 5 seeds so far)") for r in rows) or "not scored yet"
        if low:
            v = "not shown safe: VBench lower than dense on " + ", ".join(f"{AB[r['dim']]} ({gp(r)})" for r in low)
            bad[n].append(arm)
            why[n].append(f"{arm} ({'; '.join(lowtxt(r) for r in low)})")
        elif lk.get("clean") is False:
            v = "the look fails"
            bad[n].append(arm)
            why[n].append(f"{arm} (the look)")
        elif len(full) == want and lk.get("clean"):
            v = f"quality-safe on video: VBench not lower than dense on {want} dimensions"
            safe[n].append(arm)
        else:
            v = f"open: {len(full)} of {want} VBench dimensions scored on all 5 seeds, none lower than dense"
            part[n].append(arm)
        short[n][arm] = ("lower on " + ", ".join(AB[r["dim"]] for r in low)) if low else "the look fails" if lk.get("clean") is False else "pass" if len(full) == want and lk.get("clean") else "open"
        seen = ("look clean" if lk.get("clean") else "look: " + lk.get("note", "not looked at")) if "clean" in lk else "not looked at"
        fill[f"v{n}.{key}"] = f"{v}; {seen}; {atext(cell, arm)}"
done_vb = not part[8] and not part[4]


def line(n, want):
    out = []
    if safe[n]:
        out.append(f"quality-safe on video (VBench not lower than dense on {want} dimensions, look clean): {names(safe[n])}")
    if bad[n]:
        out.append("not shown safe, VBench lower than dense: " + "; ".join(why[n]))
    if part[n]:
        out.append(f"not lower than dense on the dimensions scored so far and look clean, motion smoothness still being scored ({MS} of 35 clips): {names(part[n])}")
    return "; ".join(out)


# 8 forwards: how the motion-smoothness gaps of the arms sit against the rule's threshold (every number from vbench.json)
m8 = sorted((r for r in vb if r["cell"] == "eros8_f158" and r.get("dim") == "motion_smoothness" and r["n"] == 5), key=lambda r: -r["gap"])
o8 = [r for r in vb if r["cell"] == "eros8_f158" and "dim" in r and r["dim"] != "motion_smoothness"]
note8 = ""
if len(m8) == len(ARMS) and all(r["gap"] < 0 for r in m8):
    lows = [sum(1 for x in r["per_seed"].values() if x < 0) for r in m8]
    ins, outs = [r for r in m8 if r["verdict"] == "within spread"], [r for r in m8 if r["verdict"] != "within spread"]
    def lst(rr):
        t = [f"{r['arm']} ({gp(r)})" for r in rr]
        return t[0] if len(t) == 1 else ", ".join(t[:-1]) + " and " + t[-1]
    note8 = (f" On motion smoothness every Sol arm scores a little lower than dense: by {-m8[0]['gap']:.5f} ({m8[0]['arm']}) to {-m8[-1]['gap']:.5f} ({m8[-1]['arm']}) "
             f"on dense's {m8[0]['dense']:.5f}, on {min(lows)} or more of the 5 seeds for each arm. The rule's threshold, dense's own seed sd of {m8[0]['seed_sd']:.5f}, falls inside that range")
    if ins and outs:
        note8 += (f": {lst(ins)} {'is' if len(ins) == 1 else 'are'} inside it and {lst(outs)} outside, so the split between {ins[-1]['arm']} and {outs[0]['arm']} rests on {ins[-1]['gap'] - outs[0]['gap']:.5f}")
    note8 += ". The look was of stills, so it does not test motion." + (" Subject, background and imaging are within spread for every arm." if o8 and all(r["verdict"] == "within spread" for r in o8) else "")
dose = (" The sparser c@1.68 and c@1.97 are within spread there, so that gap does not grow with sparsity; it is small, but beyond the rule fixed in advance."
        if {"c@1.68", "c@1.97"} <= set(safe[4]) and set(bad[4]) & {"card13", "card10"} else "")
fill["VBNOTE"] = (
    "VBench: subject consistency, background consistency and imaging quality at both forward counts, motion smoothness at 8 forwards "
    f"({MS} of 35 clips scored{'' if MS == 35 else '; the rest were still being scored when this was written'}); 5 seeds, each arm paired with dense on the same seed; "
    "all on a 0-1 scale, higher is better. Rule, fixed before any figure was seen: \"within spread\" means the gap to dense is no larger than the dense clips' own "
    "seed-to-seed standard deviation; \"lower\" means beyond it and over 2 standard errors of the paired gap. Dynamic degree was not scored. "
    "The scoring host does not move the score: one clip scored on blx04 and on an exabox node gave the same motion smoothness to the last digit (task #849).")

# audio by its own quality: one table, then what it shows, every number computed from audio-summary.json
ACELLS = (("v1", "eros8_f158", "v1.0, 6 s, 8 forwards", list(ARMS.values())), ("v1", "eros4_f158", "v1.0, 6 s, 4 forwards", list(ARMS.values())),
          ("v1", "eros8_f243", "v1.0, 10 s, 8 forwards", ["card13", "card10"]), ("b7", "eros8_f158", "beta7, 6 s, 8 forwards", ["card13", "card10", "wf10"]),
          ("b7", "eros4_f158", "beta7, 6 s, 4 forwards", ["card13", "card10", "wf10"]))
arows, gtxt, fdiff, clips, out5 = [], [], [], [], []
for ck, cell, label, arms in ACELLS:
    gs = []
    for a in ["dense", *arms]:
        s = aud.get(f"{ck}/{cell}/{a}") or {}
        if "lufs" not in s:
            continue
        g, d, _ = gap(ck, cell, a)
        clips.append(s["clipped"])
        if a != "dense":
            gs.append(g)
            fdiff.append(s["floor"] - d["floor"])
            if s["n"] == 5 and s.get("verdict", "").startswith("differs"):
                out5.append(f"{a} at {label.split(', ')[-1]}")
        rng = "" if s["n"] == 1 else f" ({s['lufs_min']:.1f} to {s['lufs_max']:.1f})"
        arows.append(f"| {label} | {a} | {s['n']} | {s['lufs']:.1f}{rng} | {'-' if a == 'dense' else f'{-g:+.1f}'} | {s['peak']:.1f} | {s['clipped']:.3f} | {s['floor']:.0f} | {s['voiced']:.0f} |")
    if gs:
        gtxt.append(f"{min(gs):.1f} to {max(gs):.1f} LU ({label})")
vo = lambda ck, cell, a: (aud.get(f"{ck}/{cell}/{a}") or {}).get("voiced", float("nan"))
fill["AUDIO"] = (
    "**Audio by its own quality.** The same measures for dense and for each arm, from the clips at hand (ffmpeg through `fasth3-cpu`; nobody listened). "
    "Loudness is integrated LUFS, mean of the seeds (lowest to highest); peak is the highest true peak; clipped the highest share of samples at full scale; "
    "floor the 10th percentile of 50 ms frame levels; voiced the share of 64 ms frames with a clear pitch at 80-400 Hz (an upper bound for speech, not a recogniser).\n\n"
    "| cell | arm | clips | loudness LUFS (range) | against dense LU | true peak dBFS | clipped % | floor dBFS | voiced % |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(arows) + "\n\n"
    f"What it shows: the highest clipped share of any clip, dense included, is {max(clips):.3f}%. The arms' floors are {min(fdiff):+.0f} to {max(fdiff):+.0f} dB from dense's. "
    f"Every Sol arm is quieter than dense: by {'; '.join(gtxt)}. Against dense's own seed-to-seed loudness range on the 5-seed cells (widened by 1 LU), outside it: {names(out5)}. "
    f"Speech: beta7's clips have pitched sound (dense {vo('b7', 'eros8_f158', 'dense'):.0f}% voiced at 8 forwards) and card13 and card10 keep it "
    f"({vo('b7', 'eros8_f158', 'card13'):.0f}% and {vo('b7', 'eros8_f158', 'card10'):.0f}%), wf10 has less ({vo('b7', 'eros8_f158', 'wf10'):.0f}%); v1.0's clips have little "
    f"(dense {vo('v1', 'eros8_f158', 'dense'):.0f}% at 8 forwards, the arms {min(vo('v1', 'eros8_f158', a) for a in ARMS.values()):.0f} to {max(vo('v1', 'eros8_f158', a) for a in ARMS.values()):.0f}%). "
    "So by these measures the arms' audio is as free of clipping and noise as dense's, and a little quieter. Quieter raw audio alone is not a fail (user msg #1202: "
    "sulphur's served export levels H3 audio). These clips were not passed through that export; task #853 passed #828's clips of the same model through it and found the gap stays "
    "(card13 3.7 LU quieter raw, 3.2 LU after export; c@1.97 4.1 and 3.6), because the export's lift ran at its +15 dB bound on dense and arm alike, with no clipping or added noise; "
    "its cause is weaker loud moments, a mild loss (sheet `/home/smarton/fasth3/private/audio-export-sheet/index.html`).")
fill["LOOK"] = look["text"]
fill["ANSWER"] = (
    "**Answer.** On the v1.0 file sulphur serves, judged by VBench against dense on the same 5 seeds plus a side-by-side look of stills "
    "(PSNR, PCC and audio cosine are first-pass numbers, not a verdict). "
    f"At 8 forwards, as served: {line(8, 4)}.{note8} At 4 forwards: {line(4, 3)}.{dose} "
    "The user passed the card13 cell (v1.0, 6 s, seed 0) by eye; our own look was of stills, by an AI viewer, and found no artifact or seam in any arm. "
    "First-pass numbers: every Sol arm gives a different take of the clip (mean PSNR 15.5-21.0 dB, mean audio cosine 0.68-0.81 against dense's clip). "
    "Audio by its own quality: no arm clips or raises the noise floor; every Sol arm is a few LU quieter than dense (measured, not listened to), which alone is not a fail. "
    "The card's \"13%\" and \"10%\" are the share kept; our threshold needs tau 1.68 and 1.97 to keep that (arms c@1.68 and c@1.97); "
    "tau 1.13 and 1.28 (arms card13 and card10) keep 21% and 18.5%. "
    "Savings: a sparse step is 1.36x (d1) to 1.50x (10% kept) of dense, under the 1.55x bar. The 6 s clip goes from 9.85 s to 7.66-7.92 s at 8 forwards "
    f"and from 5.83 s to 4.26-4.62 s at 4; the 10 s clip from 16.87 s to 13.8 s (1.22x), still 10.1 s over NVIDIA's 3.7 s. Sheet: `{SHEET}`.")
fill["V10S"] = """**v1.0, 8 forwards, 10 s (243 frames), seed 0, dense and the arms alternating 3 times in one job (blx04 job 809, with #794's fix).**

| arm | share kept | later-step ms | x dense | whole clip s (3 reps) | median s | x dense | PSNR dB | PCC | audio cos |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1889 | 1.00 | 16.81, 16.87, 17.10 | 16.87 | 1.00 | - | - | - |
| card13 | 19.3% | 1382 | 1.37 | 13.82, 13.79, 13.92 | 13.82 | 1.22 | 22.3 | 0.966 | 0.82 |
| card10 | 16.8% | 1357 | 1.39 | 13.87, 14.10, 13.72 | 13.87 | 1.22 | 21.7 | 0.961 | 0.81 |

Each arm's 3 repetitions give the same clip, so Sol repeats at 10 s with the fix and these quality figures are valid. No VBench on this row (one seed); its look and audio are below. Reconcile, card13: 2.19 + 10.17 + 1.46 = 13.82 s. Gap to NVIDIA's 3.7 s: 10.1 s."""
fill["BETA7"] = """**beta7 first read, 6 s, seeds 0-1 (blx04 job 814).** Weights: `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`; identity with the served file unverified. d1 rows: #772's clips, made before #794's fix: speed only.

| forwards | arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | audio cos mean / min |
|---|---|---|---|---|---|---|---|
| 8 | dense | - | 1048 | 1.00 | 10.32 | - | - |
| 8 | d1 | - | 771 | 1.36 | 8.77 | pre-fix | pre-fix |
| 8 | card13 | 20.9% | 752 | 1.39 | 8.36 | 19.4 / 18.4 | 0.71 / 0.50 |
| 8 | card10 | 18.3% | 740 | 1.42 | 7.92 | 18.5 / 17.5 | 0.69 / 0.45 |
| 8 | wf10 | 18.5% | 751 | 1.40 | 8.59 | 13.5 / 13.4 | 0.68 / 0.56 |
| 4 | dense | - | 1045 | 1.00 | 5.91 | - | - |
| 4 | d1 | - | 770 | 1.36 | 5.13 | pre-fix | pre-fix |
| 4 | card13 | 21.1% | 752 | 1.39 | 4.56 | 18.9 / 18.1 | 0.89 / 0.88 |
| 4 | card10 | 18.5% | 742 | 1.41 | 4.54 | 18.6 / 18.0 | 0.89 / 0.89 |
| 4 | wf10 | 18.6% | 751 | 1.39 | 4.63 | 14.5 / 14.4 | 0.85 / 0.84 |

Same picture as v1.0: the tau-to-share mapping agrees within 0.3 points and the arms are different takes of the clip (first-pass PSNR 13.5-19.4 dB). No VBench on beta7 (2 seeds); its look and audio are below."""
fill["JOBS"] = "803 and 805 (v1.0 6 s), 807 (c@1.68, c@1.97), 809 (10 s row), 814 (beta7): 5 jobs, each at most 600 s"
fill["FOLLOWUPS"] = ("**Proposals (not started).** (1) A fixed-share (top-k) mode for Sol, so \"13% kept\" is set directly instead of through a tau "
                     "that depends on the checkpoint. (2) A per-step tau list, so early forwards keep more than late ones.")
tmpl = (D / "report.md").read_text()
text = re.sub(r"\{\{([^}]+)\}\}", lambda m: fill.get(m[1], "n/a"), tmpl)
(D / "report-final.md").write_text(text + "\n")
# verdicts-final.md: the verdict table alone, one row per arm; share kept and speed are read from report.md's own rows
vt = []
for n, cell, dims in ((8, "eros8_f158", list(AB)), (4, "eros4_f158", list(AB)[:3])):
    vt += [f"**v1.0, {n} forwards, 6 s, seeds 0-4: VBench gap to dense (0-1 scale) and verdict**", "",
           "| arm | share kept | sparse step x dense | whole clip s | " + " | ".join(AB[d] for d in dims) + " | look | verdict |", "|---|---|---|---|" + "---|" * (len(dims) + 2)]
    dn = re.search(r"^\| dense \| - \| \d+ \| 1\.00 \| ([\d.]+) \|", tmpl.split(f"**v1.0, {n} forwards, 6 s")[1], re.M)
    vt.append(f"| dense | - | 1.00 | {dn[1]} | " + " | ".join(f"{next(r['dense'] for r in vb if r['cell'] == cell and r.get('dim') == d):.{5 if d == 'motion_smoothness' else 3}f}" for d in dims) + " | - | reference |")
    for key, arm in ARMS.items():
        c = [x.strip() for x in next(l for l in tmpl.splitlines() if "{{vb%d.%s}}" % (n, key) in l).split("|")]
        by = {r["dim"]: r for r in vb if r["cell"] == cell and r["arm"] == arm and "dim" in r}
        cellv = lambda d: "-" if d not in by else gp(by[d]) + ("" if by[d]["verdict"] == "within spread" else f" **{by[d]['verdict']}**") + ("" if by[d]["n"] == 5 else f" ({by[d]['n']} of 5)")
        lk = look["arms"].get(f"v1/{cell}/{arm}") or {}
        vt.append(f"| {arm} | {c[2]} | {c[4]} | {c[5]} | " + " | ".join(cellv(d) for d in dims) + f" | {'clean' if lk.get('clean') else 'fails' if lk.get('clean') is False else 'not looked at'} | {short[n][arm]} |")
    vt.append("")
vt.append("A bare number is within spread (the gap is no larger than dense's seed-to-seed sd); the dense row shows dense's mean score. pass = not lower than dense on every scored dimension, look clean.")
(D / "verdicts-final.md").write_text("\n".join(vt) + "\n")
res = {
    "status": "done", "outcome": "kept", "no_push": "measurement and notes only",
    "summary": f"10Eros-Max card sparsity arms on the public v1.0 file sulphur serves (blx04 jobs 803, 805, 807, 809, 814), judged by VBench against dense plus a side-by-side look of stills; PSNR (15.5-21.0 dB) and audio cosine (0.68-0.81) are first-pass numbers only. At 8 forwards: {line(8, 4)}. At 4 forwards: {line(4, 3)}. Audio by its own quality: no clipping or raised floor in any arm, every Sol arm a few LU quieter than dense. A sparse step is 1.36-1.50x of dense (bar 1.55x); 6 s clip 9.85 -> 7.66-7.92 s, 10 s clip 16.87 -> 13.8 s. Sheet: {SHEET}. Written model-free by final807.py from the results at hand.",
    "message": text,
    "artifacts": ["tt-project/t807/eval-final.md", "tt-project/t807/report-final.md", "tt-project/t807/verdicts-final.md", "tt-project/t807/audio807.md", "tt-project/t807/look807.json", str(O / "vbench-final.md"), SHEET],
    "cells": ["beta7-8f", "beta7-4f", "v1-8f", "v1-4f", "v1-10s"],
    "metrics": {"sparse_step_x_dense": "1.36-1.50", "clip_6s_8f_s": "9.85 -> 7.66-7.92", "clip_10s_s": "16.87 -> 13.82", "vbench_safe_8f": names(safe[8]), "vbench_lower_8f": names(bad[8]), "vbench_open_8f": names(part[8]),
                "vbench_safe_4f": names(safe[4]), "vbench_lower_4f": names(bad[4])},
    "followups": [] if done_vb else [{"title": "continue: finish the VBench motion scores of #807's v1.0 clips and amend the verdicts",
        "spec": "CPU only, no device job. Relaunch `bash tt-project/t807/vb807.sh` with `ttp detach --idle-ok \"waits on scoring\"` (it skips scored clips and scores through harness/bin/fasth3-score, which keeps blx04's 4-place cap and sends lists over 4 clips to exabox); when tt-project/t807/vb807.done is newer than the launch, run `python_env/bin/python -I tt-project/t807/final807.py` with TTP_RESULT set and report the verdict table. Verdict rule (user msgs 1143, 1179): VBench not worse than dense plus the look; PSNR and audio cosine are first-pass numbers. Not finished at hand-off: 8 forwards: " + names(part[8]) + "; 4 forwards: " + names(part[4]) + "."}],
}
Path(os.environ["TTP_RESULT"]).write_text(json.dumps(res, indent=1) + "\n")
if not os.environ.get("T807_DRY"):
    ev = (f"t807 report posted (result.json message): tables, audio807.md, look807.json, sheet {SHEET}; VBench subject, background and imaging scored on all 70 clips, "
          f"motion smoothness on {MS} of 35" + ("" if done_vb else "; the rest is in the hand-off's `continue:` follow-up"))
    subprocess.run([str(P / "tt-project/harness/bin/ttp"), "obligation", "receipt", "o130", ev], check=False)
print(f"final807: wrote the hand-off ({len(text)} characters; VBench {'complete' if done_vb else 'partial'})")
