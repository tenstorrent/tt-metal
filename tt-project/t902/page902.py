"""t902: this task's part of the listening page, as two fragments in /home/smarton/fasth3/data/t902/.

Task 863's page863.py puts them into /home/smarton/fasth3/private/sol-audio-cause/index.html: top902.html (the
reading and the table per arm and prompt) between its intro and 863's reading, data902.html (per clip, clip times,
picture checks, clips) at the end of the page. Reads audio902.json (export902.py), time902.json (time902.py), psnr902.json (frames902.py)
and vbsum902.json (vbsum902.py); each is optional but the first. reading902.html beside this file is this task's
written reading of the numbers (optional). The mp4 files (mp4/<arm>_<prompt>_s<seed>.mp4) are export902.py's and the
images (png902/) frames902.py's. CPU only.
Run: python3 -I tt-project/t902/page902.py && python3 -I tt-project/t863/page863.py
"""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells902 as C  # noqa: E402

T863 = Path("/home/smarton/fasth3/data/t863/audio863.json")
DIM = dict(subject_consistency="subject consistency", background_consistency="background consistency", imaging_quality="imaging quality",
           motion_smoothness="motion smoothness", dynamic_degree="dynamic degree")


def row(cells, tag="td", cls=""):
    return f"<tr{' class=' + repr(cls) if cls else ''}>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def main():
    au = C.load("audio902.json")
    if not au:
        print("no audio902.json yet: no fragments")
        return
    tm, ps, vb = C.load("time902.json"), C.load("psnr902.json"), C.load("vbsum902.json")
    prompts = json.loads((HERE / "prompts.json").read_text())
    raw, ex, rows, info, src, spread = au["raw"], au["exp"], au["rows"], au["info"], au["source"], au["spread"]
    old = json.loads(T863.read_text()) if T863.exists() else None
    two = lambda a, b, k, f="%.1f": f"{f % a[k]} / {f % b[k]}"
    star = lambda c: f"{c['lift_db']:.1f}" + ("*" if c["lift_at_bound"] else "")
    cls = lambda v: "l" if v.startswith("level") or v.startswith("louder") else "q"
    jobs = sorted({j for a in (tm or {}).get("arms", {}).values() for j in a["jobs"]})
    same = old and old["source"].get("sha256") == src.get("sha256")
    h = ["<h2 id='t902'>Update (task 902): 3 and 4 dense steps on three more sound-event prompts</h2>",
         f"<p class='n'>FastH3 task 902, 27 Nov 2026 (PST). Same model, size and length as below (10Eros-Max v1.0 Turbo, 8 forwards, 6 s, 1344x768, seeds 0 and 1, blx04"
         + (f" job{'s' if len(jobs) > 1 else ''} {', '.join(jobs)}" if jobs else "") + "), on three new quiet-scene prompts with one loud sound event each ("
         + ", ".join(f"<b>{p}</b>: {html.escape(prompts[p]['event'])}" for p in C.PROMPTS) + "). Arms: dense (Sol off), Sol with 3 dense steps and Sol with 4 dense steps (tau 1.13, sinks on). "
         f"Every clip plays its audio after sulphur's served export (ltx-server {src['head']}, ltx_server/audio_limit.py"
         + ("; the same file as for task 863's clips below" if same else "; this file has changed since task 863's clips below were exported, so 863's rows are a reference, not the same export" if old else "")
         + "). The same measures and the same rule for 'level with dense' as in task 863's tables below.</p>"]
    reading = HERE / "reading902.html"
    if reading.exists():
        h.append(reading.read_text())

    h += ["<h3>After the export, per arm and prompt beside dense</h3>",
          f"<p class='n'>Gaps are arm minus dense of the same prompt and seed, mean over the pairs. 'Level with dense' = loudness within {au['level_lu']:g} LU of dense and neither loudness range "
          f"nor crest factor below dense by more than the dense seed-to-seed spread after export on these three prompts (loudness range {spread['lra']:.1f} LU, crest {spread['crest_db']:.1f} dB; "
          f"for scale: dense seed 0 against seed 1 differs by {spread['lufs']:.1f} LU in loudness and {spread['range_db']:.1f} dB in the loud-to-background range; per prompt: "
          + "; ".join(f"{p} {s['exp']['lufs']:.1f} LU, loud moments {s['top']:.1f} dB" for p, s in au["per_prompt"].items())
          + "). Loud moments = 99th percentile of the 50 ms levels, loudest 50 ms = their maximum, background = 10th percentile; all three before the export. "
          "Waveform cosine is a first pass only.</p><table>",
          row(["arm", "prompt", "pairs", "raw loudness gap (LU)", "gap after export (LU): mean, worst", "level or louder", "still quieter", "loses dynamics",
               "loudness range gap (LU)", "crest gap (dB)", "raw loud-to-background range: dense / arm (dB)", "after export: dense / arm (dB)",
               "raw loud moments gap (dB): mean, worst", "raw loudest 50 ms gap (dB)", "raw background gap (dB)", "sound events gap (count)",
               "lift at its +15 dB bound: dense / arm", "most clipped clip (%)", "raw waveform cosine to dense"], "th")]
    for g in au["groups"]:
        ok = g["level"] + g["louder"]
        h.append(row([C.SHORT[g["arm"]], g["prompt"], g["cells"], "%+.1f" % g["raw_d"], "%+.1f, %+.1f" % (g["exp_d"], g["exp_d_worst"]), ok, g["quieter"], g["flatter"],
                      "%+.1f" % g["lra_d"], "%+.1f" % g["crest_d"], f"{g['dense_raw_range']:.1f} / {g['arm_raw_range']:.1f}", f"{g['dense_exp_range']:.1f} / {g['arm_exp_range']:.1f}",
                      "%+.1f, %+.1f" % (g["raw_top_d"], g["raw_top_d_worst"]), "%+.1f" % g["raw_max_d"], "%+.1f" % g["raw_bed_d"], "%+.1f" % g["events_d"],
                      f"{g['dense_at_bound']} / {g['arm_at_bound']} of {g['cells']}", "%.3f" % (g["clipped_max"] * 100), "%+.2f" % g["cos"]],
                     cls="l" if ok == g["cells"] else "q"))
    for g in (old or {}).get("groups", []):
        if g["arm"] == "d3" and "fox" in g["group"]:
            ok = g["level"] + g["louder"]
            h.append(row(["Sol, 3 dense steps (task 863)", "fox", g["cells"], "%+.1f" % g["raw_d"], "%+.1f" % g["exp_d"], ok, g["quieter"], g["flatter"], "%+.1f" % g["lra_d"],
                          "%+.1f" % g["crest_d"], f"{g['dense_raw_range']:.1f} / {g['arm_raw_range']:.1f}", f"{g['dense_exp_range']:.1f} / {g['arm_exp_range']:.1f}",
                          "%+.1f" % g["raw_top_d"], "-", "%+.1f" % g["raw_bed_d"], "%+.1f" % g["events_d"], f"{g['dense_at_bound']} / {g['arm_at_bound']} of {g['cells']}", "-", "-"]))
    h.append("</table><p class='n'>Per-clip numbers, clip times, the picture checks and this task's clips are <a href='#t902-data'>at the end of the page</a>.</p>")
    top, h = h, ["<h2 id='t902-data'>Task 902: per clip, clip times, picture checks and clips</h2>"]
    h += ["<h3>Per clip (dense / arm)</h3><table>",
          row(["prompt, seed", "arm", "raw loudness (LUFS)", "lift applied (dB, * at bound)", "lift needed (dB)", "loudness after export (LUFS)", "gap after export (LU)",
               "loudness range (LU)", "crest factor (dB)", "loud-to-background range (dB)", "raw loud moments (dB, 99th pct)", "raw loudest 50 ms (dB)", "true peak (dBTP)",
               "clipped (%)", "background level (dB, 10th pct)", "sound events", "spectral flatness", "verdict"], "th")]
    for r in sorted(rows, key=lambda r: (C.PROMPTS.index(r["prompt"]), r["seed"], C.ARMS.index(r["arm"]))):
        a, b, ra, rb = ex[r["base"]], ex[r["clip"]], raw[r["base"]], raw[r["clip"]]
        h.append(row([f"<a href='#{r['prompt']}_s{r['seed']}'>{r['prompt']}, seed {r['seed']}</a>", C.SHORT[r["arm"]], two(ra, rb, "lufs"), f"{star(a)} / {star(b)}", two(a, b, "need_db"),
                      two(a, b, "lufs"), "%+.1f" % r["exp_d"], two(a, b, "lra"), two(a, b, "crest_db"), two(a, b, "range_db"),
                      f"{ra['pct']['99']:.1f} / {rb['pct']['99']:.1f} ({r['raw_top_d']:+.1f})", f"{ra['max50']:.1f} / {rb['max50']:.1f} ({r['raw_max_d']:+.1f})", two(a, b, "peak"),
                      "%.3f / %.3f" % (a["clipped"] * 100, b["clipped"] * 100), f"{a['pct']['10']:.1f} / {b['pct']['10']:.1f}", f"{a['events']} / {b['events']}",
                      two(a, b, "flatness", "%.3f"), r["verdict"]], cls=cls(r["verdict"])))
    h.append("</table>")

    if tm and tm.get("arms"):
        A = tm["arms"]
        h += ["<h3>Clip times at 6 s</h3>",
              "<p class='n'>Means over each arm's timed gens (the untimed first gen of a prompt is left out). Whole clip = to denoise + the 8 steps + tail + decode + hook. "
              "The first step also holds the denoise set-up. A dense step is the median of steps 2 to k of an arm with k dense steps, a sparse step the median of the steps after them.</p><table>",
              row(["arm", "timed gens", "whole clip (s): mean, min-max", "to denoise", "8 steps", "tail", "decode", "hook", "residue", "first step (ms)", "dense step (ms)", "sparse step (ms)",
                   "median by step (ms)", "host load", "free memory (GB)"], "th")]
        for arm, t in A.items():
            p = t["parts"]
            h.append(row([C.SHORT[arm], t["clips"], f"{t['wall']:.2f}, {t['wall_min']:.2f}-{t['wall_max']:.2f}", "%.2f" % p["to_denoise_s"], "%.2f" % p["steps_s"], "%.2f" % p["denoise_tail_s"],
                          "%.2f" % p["decode_s"], "%.2f" % p["hook_s"], "%+.3f" % t["residue_s"], "%.0f" % t["first_step_ms"], "%.0f" % t["dense_step_ms"],
                          "-" if t["sparse_step_ms"] is None else "%.0f" % t["sparse_step_ms"], " ".join("%.0f" % x for x in t["by_step_ms"]),
                          f"{t['load'][0]:.0f}-{t['load'][1]:.0f}", f"{t['mem_free_gb'][0]:.0f}-{t['mem_free_gb'][1]:.0f}"]))
        h.append("</table>")
        f, ten, o = tm.get("fourth_step"), tm["ten_s"], tm["t863"]
        if f:
            sv = tm.get("saving", {})
            h.append(f"<p>The fourth dense step costs <b>{f['step4_ms'] / 1000:+.2f} s per 6 s clip</b> by step 4 alone ({A['d4']['by_step_ms'][3]:.0f} ms dense against {A['d3']['by_step_ms'][3]:.0f} ms sparse), "
                     f"{f['steps_s']:+.2f} s over the 8 steps and {f['wall_s']:+.2f} s whole clip against whole clip (decode {f['decode_s']:+.2f} s of that, its own variation). "
                     f"Task 863 measured {(o['dense_step'] - o['sparse_step']) / 1000:+.2f} s for the third dense step (dense step {o['dense_step']:.0f} ms, sparse {o['sparse_step']:.0f} ms)."
                     + (f" Against dense, 3 dense steps save {sv['d3']['wall_s']:.2f} s a 6 s clip and 4 dense steps {sv['d4']['wall_s']:.2f} s." if "d3" in sv and "d4" in sv else "")
                     + f" For a 10 s clip, by arithmetic from the 10 s job's step times (blx04 job 828: dense step {ten['dense_step']:.0f} ms, sparse {ten['sparse_step']:.0f} ms): "
                     f"<b>{f['ten_s_estimate_s']:+.2f} s</b> for each added dense step. That is an estimate; the 10 s cost of the preset is measured by the task that ships it.</p>")
        if tm.get("buckets"):
            h.append("<p class='n'>Beside task 863's step times: " + "; ".join(
                f"{html.escape(b['name'])}: {b['ms']:.0f} ms against {b['ab_ms']:.0f} ms ({html.escape(b['ab'])}), {'apart by more than 25% and 20 ms' if b['rc'] else 'within 25% or 20 ms'}"
                for b in tm["buckets"]) + ".</p>")

    if ps or vb:
        h.append("<h3>Picture: first pass and VBench</h3>")
    if ps:
        h += ["<p class='n'>PSNR and PCC over every 6th frame at full size, clip against clip of the same prompt and seed. A first pass only: two attention settings make two different videos, "
              "so a low value is no verdict.</p><table>",
              row(["prompt, seed", "pair", "PSNR (dB)", "PSNR of the worst frame (dB)", "PCC", "frames compared"], "th")]
        name = {"d3_vs_dense": "3 dense steps against dense", "d4_vs_dense": "4 dense steps against dense", "d4_vs_d3": "4 against 3 dense steps"}
        for key, g in ps.items():
            for pair, v in g["pairs"].items():
                h.append(row([f"{g['prompt']}, seed {g['seed']}", name.get(pair, pair), "%.2f" % v["psnr"], "%.2f" % v["psnr_min_frame"], "%.4f" % v["pcc"], v["sampled"]]))
        h.append("</table>")
    if vb and any(vb.get(k) for k in ("d3_vs_dense", "d4_vs_dense", "d4_vs_d3")):
        h += ["<p class='n'>VBench, mean over the clips both sides have (same prompt and seed). The spread is the standard deviation of the reference's clips, the scale a gap is read against; "
              "a row is marked when the mean gap is below minus that spread (or -0.01).</p><table>",
              row(["arm", "against", "dimension", "clips", "reference", "arm", "gap", "worst clip", "spread of the reference", "clips below", "per clip (arm)"], "th")]
        for pair in ("d3_vs_dense", "d4_vs_dense", "d4_vs_d3"):
            arm, ref = pair.split("_vs_")
            for dim, r in (vb.get(pair) or {}).items():
                per = ", ".join(f"{c} {vb['clips'][C.key(arm, *c.split('_s'))][dim]:.3f}" for c in r["clips"])
                h.append(row([C.SHORT[arm], C.SHORT[ref], DIM.get(dim, dim), r["n"], "%.4f" % r["ref"], "%.4f" % r["arm"], "%+.4f" % r["gap"], f"{r['worst_clip']} {r['worst']:+.4f}",
                              "%.4f" % r["sd_ref"], f"{r['below']} of {r['n']}", f"<span class='t'>{per}</span>"], cls="q" if r["worse"] else ""))
        h.append("</table>")
    strips = [(p, s) for p in C.PROMPTS for s in C.SEEDS if (C.SHEET / "png902" / f"{p}_s{s}_strip.jpg").exists()]
    if strips:
        h.append("<h3>Side by side: the same four moments of each arm</h3><p class='n'>Rows from the top: "
                 + ", ".join(C.SHORT[a] for a in C.ARMS) + ". Moments at 10, 40, 70 and 95% of the clip, a third of full size; the full-size frames at 40% and 95% are linked.</p>")
        for p, s in strips:
            full = " ".join(f"<a href='png902/{p}_s{s}_{a}_full{j}.jpg'>{C.SHORT[a]} {('40%', '95%')[j]}</a>" for a in C.ARMS for j in (0, 1)
                            if (C.SHEET / "png902" / f"{p}_s{s}_{a}_full{j}.jpg").exists())
            h.append(f"<p class='n'><b>{p}, seed {s}</b>: {full}<br><img src='png902/{p}_s{s}_strip.jpg' style='max-width:100%'></p>")

    h.append("<h3>Clips of task 902 (audio after the export)</h3>")
    for prompt in C.PROMPTS:
        for seed in C.SEEDS:
            keys = [C.key(arm, prompt, seed) for arm in C.ARMS if C.key(arm, prompt, seed) in ex]
            if not keys:
                continue
            h.append(f"<h4 id='{prompt}_s{seed}'>{prompt}, seed {seed} ({html.escape(prompts[prompt]['event'])})</h4>")
            if seed == C.SEEDS[0]:
                h.append(f"<p class='p'>{html.escape(prompts[prompt]['render'])}</p>")
            for key in keys:
                c, r = ex[key], raw[key]
                pair = next((x for x in rows if x["clip"] == key), None)
                tail = f"<br><b>{pair['verdict']}</b> ({pair['exp_d']:+.1f} LU; loud moments before export {pair['raw_top_d']:+.1f} dB)" if pair else ""
                h.append(f"<div class='v'><video controls preload='metadata' src='mp4/{key}.mp4'></video><b>{C.TITLE[info[key]['arm']]}</b><br>{c['lufs']:.1f} LUFS after export "
                         f"(raw {r['lufs']:.1f}, lift {star(c)} dB), loudness range {c['lra']:.1f} LU, crest {c['crest_db']:.1f} dB, loud-to-background {c['range_db']:.1f} dB, "
                         f"clipped {c['clipped'] * 100:.3f}%{tail}</div>")
    for name, part in (("top902.html", top), ("data902.html", h)):
        tmp = C.R / (name + ".tmp")
        tmp.write_text("\n".join(part))
        os.replace(tmp, C.R / name)
    print("fragments", C.R / "top902.html", C.R / "data902.html", len(ex), "clips", len(rows), "pairs", "reading" if reading.exists() else "no reading yet")


if __name__ == "__main__":
    main()
