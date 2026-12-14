#!/usr/bin/env python3
"""Task 1876: write RESULT.md = result-head.md + the rule's verdict + the rows of one table.
mkresult1876.py NAME [--time "HH:MM PST"]   (NAME: T-blocks-first or T-blocks-all, in the data folder's tables/)"""
import json, sys, os, time
D = "/home/smarton/fasth3/data/lightx2v-block-read/"
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
when = sys.argv[sys.argv.index("--time") + 1] if "--time" in sys.argv else time.strftime("%H:%M %Z")
t = json.load(open(f"{D}tables/{name}.json"))
r = json.load(open(f"{D}tables/{name}.rule.json"))
vc = json.load(open(D + "velocity-ctl.json"))
P = t["points"]
INPUTS = ["proj_in", "audio_proj_in", "context_embedder", "token_refiner"]
blocks = sorted(k for k in P if k.startswith("block"))
rest = sorted(k for k in P if k not in INPUTS and k not in blocks)
order = [k for k in INPUTS if k in P] + blocks + rest


def rel(e, k):
    x = e.get(k)
    return "-" if x is None else f"{x['rel']:.3g}" if isinstance(x, dict) else f"{x:.2f}"


o = [open(os.path.join(HERE, "result-head.md")).read().rstrip(), ""]
v, b, f = vc["ours_same_noise_vs_fp32"], vc["bf16_vs_fp32"], vc["ours_fed_vs_fp32"]
same = {"same as Flash": "yes", "not the same": "no"}.get(r["verdict"], "unclear")
o += [f"## Result (RULE.txt applied to `tables/{name}.json`, {when})", "",
      f"Same as Flash: **{same}** (rule's verdict: {r['verdict']}, final: {r.get('verdict_final')}). Blocks read with all "
      f"three arms: {r['blocks_with_all_three_arms']} (last {r['last_block']}); of blocks 0..29, {r['blocks_0_29_read']} read "
      f"and {r['blocks_0_29_ratio_ge_2']} with ratio >= 2.0; ratio over the blocks {r['ratio_min']:.2f} to {r['ratio_max']:.2f}.", "",
      f"- Block 0, video rows, {r['block0_arm']} (the authors' block 0 inputs fed in): ours {r.get('block0_fed_vs_fp32_pct', r['block0_ours_vs_fp32_pct']):.2f} % "
      f"off the authors' fp32, the authors' bf16 {r['block0_bf16_vs_fp32_pct']:.2f} %, ratio {r['block0_ratio']:.1f} "
      f"(same noise arm: {r['block0_ours_vs_fp32_pct']:.2f} %). Flash (task 1843): 2.75 % against 0.83 %, ratio 3.3.",
      f"- Velocity, video rows, in full, against the kept fp32 forward of task 1740: ours {v['video_rel_pct']:.2f} % (fed arm "
      f"{f['video_rel_pct']:.2f} %), the authors' bf16 {b['video_rel_pct']:.2f} %, ratio {vc['ours_same_noise_over_bf16']['video']:.2f}; "
      f"audio {v['audio_rel_pct']:.2f} % against {b['audio_rel_pct']:.2f} %, ratio {vc['ours_same_noise_over_bf16']['audio']:.2f}. "
      "Flash: 6.83 % against 1.97 %, ratio 3.5. File: `velocity-ctl.json`.",
      "- Not a timing job: no seconds row. No fix is proposed here: project ltx-rt-mac owns the diagnosis.", ""]
for s in ("video", "text", "audio"):
    o += [f"## {s} rows: rel error in %", "",
          "| point | ours vs fp32 | bf16 vs fp32 | ours vs bf16 | ours / bf16 | fed arm vs fp32 | fed arm / bf16 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in order:
        e = P[k].get(s)
        if not e:
            continue
        o.append(f"| {k} | {rel(e,'ours_vs_fp32')} | {rel(e,'bf16_vs_fp32')} | {rel(e,'ours_vs_bf16')} | {rel(e,'ours_over_bf16')} | "
                 f"{rel(e,'fed_vs_fp32')} | {rel(e,'fed_over_bf16')} |")
    o.append("")
o.append("Ours: same noise arm (job 152). Fed arm (job 161): rows of blocks 0-5 only were copied. The fed arm's input "
         "points other than proj_in were written before the authors' rows were put in. A `-`: that arm has no row there.")
G = t.get("video_by_frame_group", {})
gs = ["picture rows", "frame 0", "frames 1-7", "frames 8-15", "frames 16-23", "frames 24-31"]
o += ["", "## video rows by latent frame group: rel error in % against the authors' fp32", "",
      "| point | arm | " + " | ".join(gs) + " |", "| --- | --- | " + " | ".join("---" for _ in gs) + " |"]
for k in order:
    if k not in G:
        continue
    for a, lab in (("ours_vs_fp32", "ours"), ("fed_vs_fp32", "fed arm"), ("bf16_vs_fp32", "bf16")):
        if all(a in G[k].get(g, {}) for g in gs):
            o.append(f"| {k} | {lab} | " + " | ".join(f"{G[k][g][a]:.2f}" for g in gs) + " |")
o += ["", "Velocity by latent frame group (in full): ours " + json.dumps(v["video_rel_pct_by_frame_group"]) + "; bf16 "
      + json.dumps(b["video_rel_pct_by_frame_group"]) + ".", "",
      "## Measured, and what is a guess", "",
      "- Measured: every figure above (one case: hedgehog ex4 start picture, seed 44, 107 frames, 1344x768, forward 1; "
      "block rows on the row subset, velocity in full).",
      "- Measured: feeding the authors' block 0 inputs changes block 0's row and the velocity by under 0.2 points, so the "
      "excess arises inside the blocks, from block 0 on.",
      "- Not measured: which op inside a block makes it; whether other seeds, lengths or later forwards read the same.",
      "- A guess, no more: that the cause is the same one as on Flash. The rule only says the excess is there in the same "
      "place (from block 0 on, well above the authors' bf16); at block 0 the ratio is 10.2 on LightX2V against 3.3 on Flash.", ""]
open(D + "RESULT.md.tmp", "w").write("\n".join(o))
os.replace(D + "RESULT.md.tmp", D + "RESULT.md")
print(f"RESULT.md written from {name}: verdict {r['verdict']}, {r['blocks_with_all_three_arms']} blocks, {len(o)} lines")
