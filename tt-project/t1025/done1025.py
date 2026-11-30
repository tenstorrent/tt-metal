"""t1025: the sheet's page and the hand-off, built from post/cells.json (first1025.py table) and the look's marks.

done1025.py page              writes <sheet>/index.html: per cell and seed the side-by-side clip and each arm's own clip
                              with sound (clips/), all playable on their own, and the named can crops
done1025.py result <run dir>  writes <run dir>/result.json; exits 1 while a cell's VBench is pending, 2 if imaging
                              quality of a cell that passes the look is lower (that cell needs its own commit first)
Run from the project root: python_env/bin/python -I tt-project/t1025/done1025.py page
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

POST = Path("/home/smarton/fasth3/data/t1025/post")
SHEET = Path("/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can")
SEEDS = (4243, 4249, 4255, 4261)
# cell -> (plain name, reader 1 (d, e), reader 2 (d, e), the look, default before, default now); can-tally.txt
LOOK = {
    "t2va-mystic-i2v-10s-8": ("Start frame, 10 s, 8 steps", (4, 0), (4, 0), "fail", "Sol", "dense (84177bc268e)"),
    "t2va-mystic-i2v-6s-8": ("Start frame, 6 s, 8 steps", (3, 0), (3, 1), "fail (label pairs)", "Sol", "dense (e228d1598d4)"),
    "t2va-mystic-t2v-10s-8": ("Text, 10 s, 8 steps", (1, 0), (1, 1), "pass", "Sol up to 10 s", "unchanged"),
    "t2va-mystic-i2v-10s-4": ("Start frame, 10 s, 4 steps", (2, 1), (2, 1), "pass, narrowly", "Sol up to 15 s", "unchanged"),
    "t2va-mystic-t2v-10s-4": ("Text, 10 s, 4 steps", (2, 0), (3, 0), "fail (label pairs)", "Sol up to 15 s", "Sol up to 6 s only (983cab267a1)"),
}
# cell -> (dense LUFS, Sol LUFS after sulphur's export, clips level with dense of 4, the seeds that are not); audio.txt
AUDIO = {
    "t2va-mystic-i2v-10s-8": (-11.8, -11.7, 3, "s4261: crest 0.3 dB under dense"),
    "t2va-mystic-i2v-6s-8": (-11.6, -11.5, 3, "s4249: crest 0.4 dB under dense"),
    "t2va-mystic-t2v-10s-8": (-11.5, -11.5, 2, "s4243, s4249: loudness range 0.3 and 0.5 LU narrower"),
    "t2va-mystic-i2v-10s-4": (-11.6, -11.6, 4, ""),
    "t2va-mystic-t2v-10s-4": (-11.4, -11.4, 3, "s4255: crest 0.5 dB under dense"),
}
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging"}


def cells():
    return json.loads((POST / "cells.json").read_text())


def vb_text(v):
    return "; ".join(f"{SHORT[d]} {x['dense']:.4f} / {x['default']:.4f} ({x['verdict']})" for d, x in v.items())


def bg_text(b):
    if "fails" in b:
        return f"{b['ratio_own']:.2f} on {b['counted']} of {b['pairs']} pairs, line {b['line']:.2f}: {'FAILS' if b['fails'] else 'holds'}"
    return f"{b['ratio_own_all']:.2f} over all pairs, still cameras, no pair counts: the rule cannot fail"


def verdict(cell, c):
    look = LOOK[cell][3]
    if look.startswith("fail"):
        return "fail"
    return "fail" if c["vbench"]["imaging_quality"]["verdict"] == "lower" or c["background"].get("fails") else "pass"


def page():
    c = cells()
    out = ["<!doctype html><meta charset='utf-8'><title>Mystic Turbo 0.25 on a t2va pipeline: dense against Sol, the drink can</title>",
           "<style>body{font:15px sans-serif;margin:16px;max-width:1900px}video{width:100%;background:#000}td{vertical-align:top;padding:4px}"
           "table{border-collapse:collapse;width:100%}h2{margin-top:28px}.f{color:#b00}.p{color:#060}</style>",
           "<h1>Mystic Turbo 0.25 on a t2va pipeline: dense against Sol, the drink-can request (task 1025)</h1>",
           "<p>4 seeds a cell, 1344x768. Each clip plays on its own: side by side (dense left, Sol right, no sound), then dense and Sol alone with sound."
           " The look was by two AI readers on blind stills; no person has played these clips. Marks are Sol worse / dense worse of 4 pairs.</p>"]
    for cell, (name, r1, r2, look, before, now) in LOOK.items():
        v = verdict(cell, c[cell]) if c[cell]["vbench"]["imaging_quality"]["verdict"] else look
        out.append(f"<h2>{html.escape(name)}: <span class='{'f' if v.startswith('fail') else 'p'}'>{html.escape(look if v == look[:4] else v)}</span></h2>"
                   f"<p>Reader 1: {r1[0]} / {r1[1]}; reader 2: {r2[0]} / {r2[1]}. Default before: {html.escape(before)}; now: {html.escape(now)}.</p><table>")
        for s in SEEDS:
            p = f"{cell}_s{s}"
            out.append(f"<tr><td style='width:44%'>seed {s}, side by side<br><video controls preload='none' src='play/{p}.mp4'></video></td>"
                       f"<td style='width:22%'>dense<br><video controls preload='none' src='clips/{cell}_dense_s{s}.mp4'></video></td>"
                       f"<td style='width:22%'>Sol<br><video controls preload='none' src='clips/{cell}_sol_s{s}.mp4'></video></td>"
                       f"<td>can crops, full size<br><a href='crops/{p}_can1.jpg'>frames 1-2</a><br><a href='crops/{p}_can2.jpg'>frames 3-4</a></td></tr>")
        out.append("</table>")
    (SHEET / "index.html").write_text("\n".join(out) + "\n")
    print(SHEET / "index.html")


def result(run_dir):
    c = cells()
    pending = [k for k in LOOK if not all(x["verdict"] and x["n"] == len(SEEDS) for x in c[k]["vbench"].values())]
    if pending:
        print("VBench pending:", pending)
        sys.exit(1)
    turned = [k for k in LOOK if not LOOK[k][3].startswith("fail") and verdict(k, c[k]) == "fail"]
    if turned:
        print("a cell that passes the look fails beside it (imaging lower or background):", turned)
        sys.exit(2)
    t1 = ["| Cell | Reader 1: Sol worse / dense worse | Reader 2 | Verdict | Default before | Default now |", "|---|---|---|---|---|---|"]
    t2 = ["| Cell | VBench, dense / Sol: subject; background; imaging | Background ratio (Sol over dense) | Audio after export, dense / Sol | Clip time, dense / Sol |", "|---|---|---|---|---|"]
    rec, first = [], []
    for cell, (name, r1, r2, look, before, now) in LOOK.items():
        x, a = c[cell], AUDIO[cell]
        t1.append(f"| {name} | {r1[0]} / {r1[1]} | {r2[0]} / {r2[1]} | **{look}** | {before} | {now} |")
        d, s = x["times"]["dense"], x["times"]["default"]
        t2.append(f"| {name} | {vb_text(x['vbench'])} | {bg_text(x['background'])} | {a[0]} / {a[1]} LUFS; {a[2]} of 4 clips level{' (' + a[3] + ')' if a[3] else ''} | {d['wall']:.2f} / {s['wall']:.2f} s |")
        for arm, t in (("dense", d), ("Sol", s)):
            nd, ns = t["flags"][1:].count("d"), t["flags"][1:].count("s")
            steps = f"{t['first_step_end']:.2f} + {nd} x {t['dense_step']:.3f}" + (f" + {ns} x {t['sparse_step']:.3f}" if ns else "")
            rec.append(f"- {name}, {arm}: first step end {steps} = {t['steps_sum']:.2f} s of steps; encoder {t['encoder']:.2f}, start-frame encode {t['vae_encode']:.2f}, audio {t['audio']:.2f}, decode {t['vae']:.2f}; residue {t['residue']:.2f}; clip {t['wall']:.2f} s")
        f = x["first"].values()
        first.append(f"- {name}: PSNR {min(v['psnr'] for v in f):.1f}-{max(v['psnr'] for v in f):.1f} dB, PCC {min(v['pcc'] for v in f):.3f}-{max(v['pcc'] for v in f):.3f}, audio cosine {min(v['audio_cos'] for v in f):.3f}-{max(v['audio_cos'] for v in f):.3f}")
    parts, name = {}, None
    for line in Path(__file__).with_name("handoff1025.md").read_text().splitlines():
        if line.startswith("=== ") and line.endswith(" ==="):
            name = line[4:-4]
            parts[name] = []
        elif name:
            parts[name].append(line)
    parts = {k: "\n".join(v).strip() for k, v in parts.items()}
    out = [f"{LOOK[k][0]}, {SHORT[d]}: {x['verdict']} (gap {x['gap']:+.4f}, dense's seed spread {x['seed_sd']:.4f})"
           for k in LOOK for d, x in c[k]["vbench"].items() if x["verdict"] != "within spread"]
    failing = [k for k in LOOK if LOOK[k][3].startswith("fail")]
    img = {k: c[k]["vbench"]["imaging_quality"]["verdict"] for k in LOOK}
    vb = "Every gap of every cell is within it: no cell is lower on any of the three scores."
    if out:
        vb = "Outside the spread: " + "; ".join(out) + "." + ("" if any(" lower " in o for o in out) else " No cell is lower on any of the three scores.")
    if not any(img[k] == "lower" for k in failing):
        vb += " So VBench does not see the softer print the readers marked in the three failing cells."
    up = [LOOK[k][0].lower() for k in failing if img[k] == "higher"]
    if up:
        vb += (f" On {' and '.join(up)} its imaging score even rates Sol above dense, against both readers. The cell still fails:"
               " the rule written first fails a cell on smeared-label pairs whatever VBench says, and it was not changed.")
    parts["after_numbers"] = parts["after_numbers"].replace("{vbench}", vb)
    msg = "\n".join([parts["head"], "", *t1, "", parts["after_look"], "", parts["landed"], "", "**Numbers beside the look, Sol against dense**", "", *t2, "", parts["after_numbers"], "",
                     "**First pass, Sol against dense of the same seed (never a verdict)**", *first, "", parts["after_first"], "",
                     "**Where the time goes** (4 timed clips an arm; steps + stages + residue = the clip)", *rec, "", parts["tail"]])
    res = json.loads(Path(__file__).with_name("handoff1025.json").read_text())
    res.update(summary=parts["summary"], self_check=parts["self_check"], message=msg,
               followups=[{"title": k[10:], "spec": v} for k, v in parts.items() if k.startswith("followup: ")])
    for k in LOOK:
        t = c[k]["times"]
        res["metrics"].update({f"{k}_clip_s_dense": round(t["dense"]["wall"], 2), f"{k}_clip_s_sol": round(t["default"]["wall"], 2),
                               f"{k}_imaging_gap": round(c[k]["vbench"]["imaging_quality"]["gap"], 4), f"{k}_verdict": verdict(k, c[k])})
    Path(run_dir, "result.json").write_text(json.dumps(res, indent=1))
    print(msg)
    print("wrote", Path(run_dir, "result.json"), len(msg), "chars")


if __name__ == "__main__":
    page() if sys.argv[1] == "page" else result(sys.argv[2])
