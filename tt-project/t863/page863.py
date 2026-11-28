"""t863: the listening page, /home/smarton/fasth3/private/sol-audio-cause/index.html. CPU only.

Reads audio863.json (export863.py), latent863.json (latent863.py), speech863.json (speech863.py, optional),
prompts.json and reading.html (this task's written reading of the numbers, optional). The mp4 files beside the page
are export863.py's: each clip's own picture with its audio after sulphur's served export.

Run: python3 -I tt-project/t863/page863.py
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/data/t863")
SHEET = Path("/home/smarton/fasth3/private/sol-audio-cause")
ARMS = ["dense", "card13", "d3", "ns"]
NAME = {
    "dense": "dense",
    "card13": "Sol, card setting (13%, 2 dense steps, sinks on)",
    "d3": "Sol, card setting with 3 dense steps (diagnosis)",
    "ns": "Sol, card setting without sinks (diagnosis)",
}
SHORT = {"dense": "dense", "card13": "Sol card", "d3": "Sol, 3 dense steps", "ns": "Sol, no sinks"}
TEN_S = dict(dense_step=1.875, sparse_step=1.381, dense_wall=16.885, card_wall=13.837)  # t828, blx04 job 828, 10 s text job


def row(cells, tag="td", cls=""):
    return f"<tr{' class=' + repr(cls) if cls else ''}>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def load(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    au, la, sp = load("audio863.json"), load("latent863.json"), load("speech863.json")
    prompts = json.loads((HERE / "prompts.json").read_text())
    raw, ex, rows, info = au["raw"], au["exp"], au["rows"], au["info"]
    src, spread = au["source"], au["spread"]
    two = lambda a, b, k, f="%.1f": f"{f % a[k]} / {f % b[k]}"
    star = lambda c: f"{c['lift_db']:.1f}" + ("*" if c["lift_at_bound"] else "")
    cls = lambda v: "l" if v.startswith("level") or v.startswith("louder") else "q"
    h = ["<!doctype html><meta charset='utf-8'><title>10Eros-Max Sol audio: cause and speech</title>",
         "<style>body{font:14px sans-serif;max-width:1500px;margin:20px auto;padding:0 12px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #ccc;padding:3px 6px;text-align:right;font-size:12px}td:first-child,th:first-child{text-align:left}"
         "h2{margin-top:30px;border-top:2px solid #888;padding-top:10px}.n{color:#555;font-size:12.5px}.q{background:#fde3e3}.l{background:#e3f5e3}"
         ".v{display:inline-block;margin:4px 10px 8px 0;font-size:12.5px;width:350px;vertical-align:top}video{display:block;width:350px;background:#000}"
         ".t{text-align:left}.p{font-size:12.5px;color:#333;max-width:1100px}</style>",
         "<h1>10Eros-Max with Sol attention: why the sound events weaken, and speech and music after sulphur's export</h1>",
         f"<p class='n'>FastH3 task 863, 27 Nov 2026 (PST). 10Eros-Max v1.0 Turbo as sulphur serves it (8 forwards), 6 s text jobs, 1344x768, seeds 0 and 1, made on blx04. "
         f"Every clip below plays its audio after sulphur's served export (ltx-server {src['head']}, ltx_server/audio_limit.py: a lift toward -15 dB of at most +15 dB, "
         "the limiter at -2 dBFS, AAC 192k); the picture is the clip's own. Numbers 'after export' are measured on that decoded AAC. "
         "The card setting is the 10Eros-Max v1.0 card's (13% sparsity on all blocks, start at 0.2 = 2 dense steps); the 3-dense-step and no-sinks arms are diagnosis arms.</p>"]
    t902 = Path(os.environ.get("T902_R", "/home/smarton/fasth3/data/t902"))  # task 902's update (tt-project/t902/page902.py), optional
    if (t902 / "top902.html").exists():
        h.append((t902 / "top902.html").read_text())
        h.append("<h2>Task 863: why the sound events weaken, and speech and music after the export</h2>")
    reading = HERE / "reading.html"
    if reading.exists():
        h.append(reading.read_text())

    h += ["<h2>After the export, per arm beside dense</h2>",
          f"<p class='n'>Gaps are arm minus dense, mean over the pairs (same prompt and seed). 'Level with dense' = loudness within {au['level_lu']:g} LU of dense and neither loudness range "
          f"nor crest factor below dense by more than the dense seed-to-seed spread after export (loudness range {spread['lra']:.1f} LU, crest {spread['crest_db']:.1f} dB; "
          f"for scale: dense seed 0 against seed 1 differs by {spread['lufs']:.1f} LU in loudness and {spread['range_db']:.1f} dB in the loud-to-background range). "
          "Loud moments = 99th percentile of the 50 ms levels, background = 10th percentile.</p><table>",
          row(["arm", "prompts", "pairs", "raw loudness gap (LU)", "gap after export (LU)", "level or louder", "still quieter", "loses dynamics",
               "loudness range gap (LU)", "crest gap (dB)", "raw loud-to-background range: dense / arm (dB)", "after export: dense / arm (dB)",
               "raw loud moments gap (dB)", "raw background gap (dB)", "sound events gap (count)", "lift at its +15 dB bound: dense / arm"], "th")]
    for g in au["groups"]:
        ok = g["level"] + g["louder"]
        h.append(row([SHORT[g["arm"]], g["group"], g["cells"], "%+.1f" % g["raw_d"], "%+.1f" % g["exp_d"], ok, g["quieter"], g["flatter"], "%+.1f" % g["lra_d"],
                      "%+.1f" % g["crest_d"], f"{g['dense_raw_range']:.1f} / {g['arm_raw_range']:.1f}", f"{g['dense_exp_range']:.1f} / {g['arm_exp_range']:.1f}",
                      "%+.1f" % g["raw_top_d"], "%+.1f" % g["raw_bed_d"], "%+.1f" % g["events_d"], f"{g['dense_at_bound']} / {g['arm_at_bound']} of {g['cells']}"],
                     cls="l" if ok == g["cells"] else "q"))
    h += ["</table><h3>Per clip (dense / arm)</h3><table>",
          row(["prompt, seed", "arm", "raw loudness (LUFS)", "lift applied (dB, * at bound)", "lift needed (dB)", "loudness after export (LUFS)", "gap after export (LU)",
               "loudness range (LU)", "crest factor (dB)", "loud-to-background range (dB)", "true peak (dBTP)", "clipped (%)", "background level (dB, 10th pct)",
               "sound events", "spectral flatness", "verdict"], "th")]
    for r in rows:
        a, b, ra, rb = ex[r["base"]], ex[r["clip"]], raw[r["base"]], raw[r["clip"]]
        h.append(row([f"<a href='#{r['prompt']}_s{r['seed']}'>{r['prompt']}, seed {r['seed']}</a>", SHORT[r["arm"]], two(ra, rb, "lufs"), f"{star(a)} / {star(b)}", two(a, b, "need_db"),
                      two(a, b, "lufs"), "%+.1f" % r["exp_d"], two(a, b, "lra"), two(a, b, "crest_db"), two(a, b, "range_db"), two(a, b, "peak"),
                      "%.3f / %.3f" % (a["clipped"] * 100, b["clipped"] * 100), f"{a['pct']['10']:.1f} / {b['pct']['10']:.1f}", f"{a['events']} / {b['events']}",
                      two(a, b, "flatness", "%.3f"), r["verdict"]], cls=cls(r["verdict"])))
    h.append("</table>")

    if sp and sp["clips"]:
        h += ["<h2>Speech: can it be understood (machine check)</h2>",
              "<p class='n'>Whisper (distil-large-v3) on the exported track. The script is the prompt's quoted lines; a 6 s clip rarely fits all of them, so read dense beside arm. "
              "Lip sync was not measured by a machine: judge it on the clips below.</p><table>",
              row(["prompt, seed", "arm", "script words heard in order", "word error rate against the script", "speech from - to (s)", "what Whisper heard"], "th")]
        for key, c in sp["clips"].items():
            span = f"{min(s[0] for s in c['spans']):.1f} - {max(s[1] for s in c['spans']):.1f}" if c["spans"] else "-"
            h.append(row([f"{c['prompt']}, seed {c['seed']}", SHORT[c["arm"]], f"{c.get('hits', 0)} of {c['script_words']}", "%.2f" % c.get("wer", 1.0), span,
                          f"<span class='t'>{html.escape(c['text'])}</span>"]))
        h.append("</table>")
        for p, lines in sp["script"].items():
            h.append(f"<p class='n'><b>{p}</b> script: " + " / ".join(html.escape(x) for x in lines) + "</p>")

    if la:
        steps = range(1, 9)
        f4 = lambda xs: [("%.4f" % x) for x in xs]
        f2 = lambda xs: [("%.2f" % x) for x in xs]
        h += ["<h2>Where the audio latents part from dense</h2>",
              f"<p class='n'>The target audio latent rows after each of the 8 denoise steps, arm against dense of the same prompt and seed (same noise). "
              f"Distance = |arm - dense| / |dense|; parted = above {la['part_threshold']:g}. Velocity = (after - before) / the scheduler's step coefficient. "
              "Row contrast = 99th over 10th percentile of the per-row (time) RMS, in dB: the latent's own loud-against-quiet shape.</p><table>",
              row(["arm", "prompts", "pairs", "first parted step", "number"] + [f"step {i}" for i in steps], "th")]
        for arm, whole in la["summary"].items():
            for group, s in whole["by"].items():
                first = ", ".join("none" if v is None else str(v) for v in s["first_parted_step"])
                for label, vals in (("distance to dense", f4(s["rel"])), ("bit-identical pairs", s["equal_steps"]), ("velocity distance to dense", f4(s["v_rel"])),
                                    ("velocity RMS, arm / dense", f4(s["v_rms_ratio"])), ("latent std, arm / dense (mean)", f4(s["std_ratio"])),
                                    ("latent std, arm / dense (lowest pair)", f4(s["std_min"])), ("row contrast gap (dB)", f2(s["contrast_d"]))):
                    h.append(row([SHORT[arm], group, s["pairs"], first, label] + list(vals)))
        h.append("</table>")
        if la["cold"]:
            h += ["<p class='n'>Check of the latent read: the untraced first gen of a clip against its traced gen (same arm, prompt, seed), distance per step: "
                  + "; ".join(f"{SHORT[c['arm']]} {c['id'].split('_', 1)[1]}: " + " ".join("%.4f" % x for x in c["rel"]) for c in la["cold"]) + ".</p>"]
        if la["probe"]:
            h += ["<h3>What the Sol pre-pass kept exact</h3>",
                  "<p class='n'>Share of (query block, key block, head) triples attended exactly (the rest goes through the pooled 64-token correction), read from the device mask in "
                  "the untraced first gen of each Sol arm. Mean over the layers read at that step, lowest and highest layer in brackets. Rows: who asks. Columns: what is read. "
                  "Only full 64-token key blocks can be exact, so they are the base.</p><table>",
                  row(["arm", "step", "layers read", "audio rows &rarr; all keys", "audio rows &rarr; video keys", "video rows &rarr; audio keys", "video rows &rarr; text keys",
                       "video rows &rarr; video keys", "text rows &rarr; all keys", "all rows &rarr; all keys", "masks reused from the step before"], "th")]
            cell = lambda v, k: f"{v[k]['mean'] * 100:.1f}% [{v[k]['min'] * 100:.1f}-{v[k]['max'] * 100:.1f}]" if k in v else "-"
            for arm, p in la["probe"].items():
                for s, v in p["steps"].items():
                    h.append(row([SHORT[arm], s, v["layers"], cell(v, "audio>all"), cell(v, "audio>video"), cell(v, "video>audio"), cell(v, "video>prefix"), cell(v, "video>video"),
                                  cell(v, "prefix>all"), cell(v, "all>all"), f"{v['reused']} of {v['layers']}"]))
            h.append("</table>")
            p0 = next(iter(la["probe"].values()))
            h.append(f"<p class='n'>Sequence: {p0['tokens']['prefix']:.0f} text tokens, {p0['tokens']['audio']:.0f} audio rows, {p0['tokens']['video']:.0f} video rows; "
                     f"{p0['blocks']['total']} blocks of 64 tokens over 8 shards, {p0['blocks']['full']} full. Pre-pass calls per step in the probed gens: "
                     + "; ".join(f"{SHORT[a]}: {p['calls']}" for a, p in la["probe"].items()) + ".</p>")
        tm = la["timing"]
        if any(t.get("timed") for t in tm.values()):
            h += ["<h3>Clip time (6 s text job, blx04, the fox prompt: the same clip in every arm)</h3>",
                  "<p class='n'>Whole clip = before the denoise loop + the 8 steps + after the last step + decode and export + this task's latent read between steps "
                  "(the read is not part of a served clip; the last column takes it out). Step 1 holds the loop's set-up. Decode and export varies from clip to clip "
                  "(1.0 to 2.3 s here), so the cost of a setting is read from the 8 steps.</p><table>",
                  row(["arm", "timed gens", "whole clip (s)", "before the loop (s)", "8 steps (s)", "after the last step (s)", "decode and export (s)", "latent read (s)",
                       "residue (s)", "whole clip without the read (s)", "step times (ms, median)"], "th")]
            for arm in ARMS:
                t = tm.get(arm)
                if not t or not t.get("timed"):
                    continue
                h.append(row([SHORT[arm], t["timed"], "%.2f" % t["wall_s"], "%.2f" % t["to_denoise_s"], "%.2f" % t["steps_s"], "%.2f" % t["denoise_tail_s"], "%.2f" % t["decode_s"],
                              "%.2f" % t["hook_s"], "%+.3f" % t["residue_s"], "%.2f" % t["without_hook_s"], " ".join("%.0f" % x for x in t["step_ms"])]))
            h.append("</table>")
            if tm.get("d3", {}).get("timed") and tm.get("card13", {}).get("timed"):
                d3, c13 = tm["d3"], tm["card13"]
                step = (d3["step_ms"][2] - c13["step_ms"][2]) / 1e3
                h.append(f"<p>One more dense step costs <b>{d3['steps_s'] - c13['steps_s']:+.2f} s per 6 s clip</b> over the 8 steps "
                         f"({step:+.2f} s by step 3 alone: {d3['step_ms'][2]:.0f} ms dense against {c13['step_ms'][2]:.0f} ms sparse; whole clip against whole clip "
                         f"{d3['without_hook_s'] - c13['without_hook_s']:+.2f} s on {d3['timed']} gens each, the rest being the decode's own variation). "
                         f"For a 10 s clip, by arithmetic from the 10 s job's step times (blx04 job 828: dense step {TEN_S['dense_step'] * 1e3:.0f} ms, sparse {TEN_S['sparse_step'] * 1e3:.0f} ms): "
                         f"<b>{TEN_S['dense_step'] - TEN_S['sparse_step']:+.2f} s</b>, {TEN_S['card_wall']:.2f} s to about {TEN_S['card_wall'] + TEN_S['dense_step'] - TEN_S['sparse_step']:.2f} s "
                         f"(dense {TEN_S['dense_wall']:.2f} s). The 10 s figure was not run here.</p>")
            slow = [(SHORT[a], c) for a, t in la.get("timing_all", {}).items() for c in t.get("slow", [])]
            if slow:
                h.append("<p class='n'>Seen beside the audio question: with Sol on, the first clip at each new prompt length compiled a program inside the clip. "
                         + "; ".join(f"{a}, {c['prompt']} seed {c['seed']}: {c['wall_s']:.1f} s whole clip, {c['over_s']:+.1f} s over the median in steps {', '.join(map(str, c['steps']))}" for a, c in slow)
                         + ". The dense arm showed none on the same prompts. These clips are left out of the table above (it is the fox prompt only). "
                         "This is known: task 822's commit 08faf0b67c09 (Sol-Attn follows the prompt length at run time) removes the compile per prompt length; "
                         "it is not in the tree these clips ran on (57a5048bffc1) and not on ltx-rt yet, and was not tested here.</p>")

    h.append("<h2>Clips (audio after the export)</h2>")
    for prompt, p in prompts.items():
        for seed in (0, 1):
            keys = [f"{arm}_{prompt}_s{seed}" for arm in ARMS if f"{arm}_{prompt}_s{seed}" in ex]
            if not keys:
                continue
            h.append(f"<h3 id='{prompt}_s{seed}'>{prompt}, seed {seed} ({info[keys[0]]['group']})</h3>")
            if seed == 0:
                h.append(f"<p class='p'>{html.escape(p['render'])}</p>")
            for key in keys:
                c, r = ex[key], raw[key]
                pair = next((x for x in rows if x["clip"] == key), None)
                tail = f"<br><b>{pair['verdict']}</b> ({pair['exp_d']:+.1f} LU)" if pair else ""
                heard = f"<br>Whisper: {html.escape(sp['clips'][key]['text'])}" if sp and key in sp["clips"] else ""
                h.append(f"<div class='v'><video controls preload='metadata' src='mp4/{key}.mp4'></video><b>{NAME[info[key]['arm']]}</b><br>{c['lufs']:.1f} LUFS after export "
                         f"(raw {r['lufs']:.1f}, lift {star(c)} dB), loudness range {c['lra']:.1f} LU, crest {c['crest_db']:.1f} dB, loud-to-background {c['range_db']:.1f} dB{tail}{heard}</div>")
    if (t902 / "data902.html").exists():
        h.append((t902 / "data902.html").read_text())
    tmp = SHEET / "index.html.tmp"
    tmp.write_text("\n".join(h))
    os.replace(tmp, SHEET / "index.html")
    print("page", SHEET / "index.html", len(ex), "clips", len(rows), "pairs")


if __name__ == "__main__":
    main()
