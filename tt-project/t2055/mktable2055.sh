#!/bin/bash
# Task 2055: writes TABLE.md from the records (seconds from read/secs-j1.txt and job j2's rows, missed lines from the
# judge files by misses2055.py, the look from read/look-j1.md). The text between is the worker's. Safe to rerun.
#   mktable2055.sh [--cpu]     --cpu: take judge-<arm>-cpu.txt (VBench from the CPU rescore) where it exists
set -euo pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t2055; Q=${Q:-/home/smarton/fasth3/data/t2055}
PY=$ROOT/python_env/bin/python; CPU=${1:-}; OUT=$T/TABLE.md.tmp
VBNOTE="VBench rows are from the scorer's device backend; the two lines that pass within 0.002 of their bar (background_consistency on fast 3 + 1, motion_smoothness on all three) are being rescored on CPU, and no verdict here rests on them."
[ "$CPU" = "--cpu" ] && VBNOTE="VBench rows are from the scorer's device backend. The lines that passed within 0.002 of their bar there (background_consistency on fast 3 + 1, motion_smoothness on all three) were scored again on CPU and pass there too, motion_smoothness on 3 + 2 by 0.00001 (0.95 of the seed SD below 8 + 3, the bar being 1.0); see 'VBench on CPU' below."
{
cat <<TXT
luma lines are read on raw clips; the serving host corrects them for users

# ErosMax fast recipes against 8 + 3: speed against quality (task #2055)

Order: message id 7046 (the owner's agent, 21:59 PST 12-16). Target: 8.0 s or less on the device for the 10 s clip (message id 3131).
Measured 22:37-22:52 PST 12-16 on blx04 through its broker (jobs 313 and 315), tree = today's serve line
[0f426385c2fe](https://github.com/tenstorrent/tt-metal/commit/0f426385c2fe2381ed95a535656dd03b070dac67), chip clock 1350 at each job's start.
ErosMax v1t, the request of task #2040 (first + last pictures, home.png as both, the 10-word spoken line), 10 s, 1344x768,
seeds 42-44, the same noise per seed in every arm. Pass lines: \`tt-project/t2055/PASS-LINES.md\`, committed 22:11:14 PST 12-16
(commit 72637aba0cbb on fasth3-opt), before any clip was rendered. Nothing landed, nothing changed on serving.

**Which recipes hold every written line: none.** Fast 3 + 1 is the only one under 8.0 s (6.73 s a clip, 10 at once) and it
loses the most detail (about twice 3 + 2's at frames 0 and 8) and invents background lights; 3 + 2 misses about as
many lines (last-frame PSNR on all seeds and VBench background_consistency among them) and is 0.66 s over 8.0 s.

## The table

| recipe | s a clip, 10 at once: to end of device work / to finished video | single clip | against 8.0 s (10 at once) | written lines against 8 + 3 | the look (a model's read of stills and frame sheets) |
|---|---|---|---|---|---|
| 8 + 3 LCM (web default, the reference) | 14.03 / 14.10 | 13.66 | 6.03 s over | the reference | its own flaws: seed 44 a lamp pops on by the bear in frames 4-8 and the bear is repainted at frame 24; seed 43 two wall lamps that are not in the start picture |
| fast 3 + 1 Euler (the Fast checkbox, as served) | 6.73 / 6.80 | 6.48 | 1.27 s under | MISSED. Detail and hair against the start picture on all 3 seeds at frames 0, 8, 24 and 120 (detail 14 to 22 below a bar of 1.0 at frames 0 and 8); luma at frames 0 and 8 on all seeds, at frame 24 on seeds 43 and 44; last-frame luma all seeds; loudness +1.5 / +1.8 / +2.6 LU (bar 1); still-quarter flicker seed 44 (5.7x); background ratio seed 44 (1.286, limit 1.250); sound floor seed 43 (+2.0 dB, bar 1.96) and seed 44 (+4.8 dB); last-frame PSNR seed 43 (-0.76 dB, bar 0.5) | MISSED. Invents background lights and objects: clear on seed 42 (frames 24, 120) and seed 44 (a new light string from frame 42); fingers streaky and see-through in fast gestures: clear on seed 43 (frame 72), slight on seed 42; hands and sleeves smeared on seed 44 (frame 42, where 8 + 3 is at rest, so not like for like) |
| 3 + 2 Euler (as the tree runs it: first pass's sound, no colour step; not served) | 8.66 / 8.73 | 8.34 | 0.66 s over | MISSED. Detail and hair on all 3 seeds at frames 0, 8, 24 (hair: seeds 42, 43) and 120, about half of 3 + 1's loss at frames 0 and 8; luma at frames 0 and 8 on all seeds, at frame 24 on seeds 43 and 44; last-frame luma all seeds; last-frame PSNR -1.3 dB on all seeds (bar 0.5); VBench background_consistency 0.9711 (bar 0.9741); loudness seed 43 (+1.6 LU) and seed 44 (+3.4 LU); still-quarter flicker seed 44 (3.6x); sound floor seed 44 (+3.05 dB) | MISSED. Hands and sleeves smeared in fast gestures: clear on seed 44 (frame 42), slight on seeds 42 and 43; background comparable to 8 + 3's |
| 3 + 2 Euler with the colour step and the refine pass's sound (extra arm; not servable from request keys alone) | not timed | 8.29 | single clip 0.29 s over | MISSED. Detail and hair on all 3 seeds at frames 0, 8, 24, 120; luma at frame 0 all seeds, frame 8 seed 44; head shift in frames 1-8 on seeds 42 and 43 (+1.2 grey levels, bar 1.0); VBench background_consistency 0.9708 (bar 0.9741); background ratio seed 44 (1.256, limit 1.250); loudness all seeds (+1.7 to +2.0 LU); still-quarter flicker seed 44; sound floor seeds 43 (+3.0 dB) and 44 (+7.1 dB). Last-frame PSNR and last-frame luma pass (better than 8 + 3) | MISSED. Background repaint clear on seed 42; hands clear on seed 44 (frame 42), slight on seeds 42 and 43 |

Words of the spoken line understood: 10 of 10 on every seed in every arm, nothing invented (line holds everywhere).
First-pass numbers against 8 + 3 (PSNR 20.8-23.6 dB, PCC 0.86-0.92, audio cosine about 0) only say the fast clips are
different clips from the same noise; they count for nothing here.
$VBNOTE
The look was read by a model on stills, 2x crops and frame sheets, not by a person watching the clips; the pairs are in
\`/home/smarton/fasth3/private/fast-recipes-table/\` for that.

## Seconds: single clip with the stage split (job 313, mean of seeds 42-44)

TXT
$PY - "$Q" <<'PYX'
import ast, json, sys
Q = sys.argv[1]
names = {"srv": "8 + 3 LCM", "fast31a": "fast 3 + 1", "fast32a": "3 + 2", "fast32r": "3 + 2 + colour step + refine sound"}
print("| recipe | wall (seed SD) | text encoder | picture encode | denoise | sound decode | picture decode | stages' sum, residue to wall | small forwards (first, then steady) | full forwards (first incl. upscale and set-up, then steady) | forwards' sum, residue in denoise | export (host, outside the wall) | 1-minute host load, per seed |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for l in open(Q + "/read/secs-j1.txt"):
    r = json.loads(l); s = r["sections_s"]; s = ast.literal_eval(s) if isinstance(s, str) else s
    st = r["steps_s"]; nf = {"srv": 3, "fast31a": 1}.get(r["arm"], 2); small, full = st[:-nf], st[-nf:]
    tot = sum(s.values())
    print("| %s | %.2f (%.2f) | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f, %.2f | %.2f, then %.2f | %s (upscale %.2f) | %.2f, %.2f | %.2f | %s |" % (
        names[r["arm"]], r["wall_s"], r["wall_sd"], s["encoder"], s["vae_encode"], s["denoising"], s["audio"], s["vae"], tot, r["wall_s"] - tot,
        small[0], r["small_steady_s"], ", then ".join("%.2f" % v for v in ([full[0]] + ([r["full_steady_s"]] if nf > 1 else []))), r["upscale_s"],
        sum(st), s["denoising"] - sum(st), r["export_s"], " / ".join("%.0f" % v for v in r["load1"])))
PYX
cat <<TXT

Reconcile: forwards x their seconds plus the other stages give the wall to within 0.05 s in every arm (the residues above:
a few hundredths of a second of sampler and call overhead). A small forward costs 0.66-0.67 s, a full forward 1.91-1.92 s;
the first full forward carries the learned upscale (0.30-0.34 s) and the stage's set-up. So 3 + 2 is 3 + 1 plus one full
forward (1.91 s), and 8 + 3 is 3 + 2 plus five small forwards (3.3 s) and one full forward (1.9 s).
Earlier records of 3 + 2 on a single clip, 8.32-8.45 s (task #1954, task #1962, task #1965), agree with 8.34 s here.
The host was loaded by other work during both jobs (load 60-140 on 64 threads); the seeds' SD stayed at 0.05-0.10 s.

## Seconds: 10 at once (job 315)

The arm's 10 requests (seeds 42-51) queued at once on one box, one worker calling the pipeline back to back, the video
file written on a host thread behind it. No server in the path: serving's own queue and upload are not in these numbers.

| recipe | 10 requests to end of device work | a clip | to the finished video | a clip | mean clip wall | between calls, a clip | against 8.0 s | 1-minute host load |
|---|---|---|---|---|---|---|---|---|
TXT
$PY $ROOT/tt-project/t2021/read2021.py "$Q/out/j2" | $PY -c '
import sys
n = {"web83x10": "8 + 3 LCM", "fast31x10": "fast 3 + 1", "fast32x10": "3 + 2 (as the tree runs it)"}
for l in sys.stdin:
    w = l.split()
    if w[0] != "batch": continue
    g = lambda k, o=1: float(w[w.index(k) + o])
    dev, vid, walls, load = g("end"), g("video"), g("walls"), g("load1"); per, perv = dev / 10, vid / 10
    d = per - 8.0
    print("| %s | %.2f s | %.2f s | %.2f s | %.2f s | %.2f s | %.2f s | %.2f s %s | %.0f |" % (n[w[1]], dev, per, vid, perv, walls / 10, (dev - walls) / 10, abs(d), "over" if d > 0 else "under", load))
'
cat <<TXT

"Between calls" is the time the driver spends between two pipeline calls, 0.21-0.23 s a clip, not split further; a
serving worker has its own figure for that. Every clip of each batch was complete (242 frames, no error row).

## Gap to 8.0 s and the open cuts

- Fast 3 + 1: 6.73 s a clip, 1.27 s under 8.0 s. No cut needed. Its room is worth one small forward more (4 + 1, about
  7.4 s) and nearly two (5 + 1, about 8.05 s): estimates from the per-forward seconds above, not measured, quality unknown.
- 3 + 2: 8.66 s a clip, 0.66 s over. Open cuts that keep the picture (all estimates from task #2053's sizing, none
  measured on this recipe): decoder matmul fidelity off 0.10 s; the next stage's set-up done ahead up to 0.18 s; to_qkv
  at low fidelity about 0.09 s (0.18 s on 8 + 3, scaled to 3 + 2's forwards). Together about 0.37 s: 3 + 2 would stand
  at about 8.3 s, a gap of about 0.3 s left. Closing that needs a lever that changes the picture (step cache on the full
  pass, 0-0.5 s, estimate; a smaller second pass with a x1.3 pixel upscale, sized at 2.5-3 s on 8 + 3, needs a build) or
  the chip clock, which is not ours. On a single clip 3 + 2 is 0.34 s over.
- 8 + 3: 14.03 s a clip, 6.03 s over; task #2053 found no route to 8.0 s for it.

## Missed lines, with their size per seed

Counting (message id 6722, as written in PASS-LINES.md): a line misses on a seed when over its bar there; a recipe holds
when no line misses on more than one seed and no miss is at 1.5 times its bar or more; background outside its limits on
any seed, or a look miss on any seed, is a miss whatever the other lines say. "lap" is fine detail (Laplacian energy)
against the start picture, "hair share" the hair-scale part of it, "luma distance" the absolute brightness difference to the
picture in grey levels; f0, f8, f24, f120 are frame numbers. Differences are arm minus 8 + 3 from the same noise.

TXT
$PY $T/misses2055.py --data "$Q" ${CPU:+--cpu} "fast31a=fast 3 + 1" "fast32a=3 + 2 (as the tree runs it)" "fast32r=3 + 2 + colour step + refine sound"
cat <<TXT
The fast tracks are louder than 8 + 3's by 0.8 to 3.4 LU, so part of each sound floor rise follows the level.
VBench imaging_quality (a row, not a line of the rule): 8 + 3 0.7359, fast 3 + 1 0.7123, 3 + 2 0.7179, 3 + 2 with the
colour step 0.7137.

## The look, finding by finding

TXT
tail -n +3 "$Q/read/look-j1.md"
[ -s "$Q/read/vb-cpu.md" ] && [ "$CPU" = "--cpu" ] && { echo; cat "$Q/read/vb-cpu.md"; }
cat <<TXT

## The card's settings beside each recipe

The 10Eros-Max card (read through a summarising fetch for task #2053, so quotes may not be exact; the card text is at
\`/home/smarton/fasth3/data/t1030/card/README.md\` line 25, the workflow read in \`tt-project/t2040/NOTES.md\`).

| setting | the card | 8 + 3 | fast 3 + 1 | 3 + 2 |
|---|---|---|---|---|
| first-pass steps | 8-12 (an older list: 6-8) | 8: as the card | 3: under the card's range | 3: under the card's range |
| sampler | LCM/simple; "Euler/Simple for the turbo" | LCM | Euler | Euler |
| first-pass size | 0.4-0.6 MP | 896x512 = 0.459 MP: as the card | same | same |
| upscaler between the passes | an upscale pass "like in the workflows" (learned latent upscaler) | learned: as the card | same | same |
| second-pass steps | 3 at denoise 0.3 (2 only as a "perhaps", with denoise 0.20 and more first-pass steps) | 3 at 0.3: as the card | 1 at 0.3: under the card | 2 at 0.3: the card's "perhaps", but without its denoise 0.20 and its extra first-pass steps |
| sparsity | 10 % (VSA) or 13 % (SLA) on all blocks from step fraction 0.2 | dense (sparse made still background flicker on this file) | dense | dense |
| x1.3 pixel upscale after a smaller second pass | in the workflow | none (needs a build) | none | none |
| passes | two | two | two | two |

So neither fast recipe is a card recipe: both run 3 first-pass steps where the card asks for 8-12, and fast 3 + 1 runs
1 second-pass step where the card runs 3.

## Speed defaults on, per recipe (serve line 0f426385c2fe, keys as serving sends them)

- On in 8 + 3, fast 3 + 1 and 3 + 2 alike, exact or near-exact: prompt reuse, keyframe reuse, short condition rows, AdaLN tables kept on the
  device (128 rows), norm weights folded (bf16 rounding), the picture decode's chunks joined on the host while the device decodes the next ones, yuv420 export from the
  device, dynamic length per mesh preset, the audio time factor, decode tile overlap 32 (in the base since task #2054).
- Only 8 + 3 LCM: the LCM step on the device (latents rounded to bf16 each step).
- 8 + 3 and fast 3 + 1 return the second pass's sound (their rows are in the tree's table); 3 + 2 Euler has no row, so
  the tree returns the first pass's sound for it. Only fast 3 + 1 gets the colour hold of the second pass (a picture
  setting, not a speed item); 3 + 2 has none. The extra arm switched both on in the job's own process.
- Off in 8 + 3, fast 3 + 1 and 3 + 2 alike: Sol sparse attention (H3_SOL_ATTN=0), the pruned low-fidelity matmul defaults (not on for this
  file), the step cache. The text-only prompt default would list fast 3 + 1, but the request's PROMPT_KEYFRAMES=1
  overrides it.

## Jobs and records

| job | box, route | time (PST, 12-16) | tree | chip clock | host load (1 min) | what |
|---|---|---|---|---|---|---|
| 313 | blx04, broker | 22:36:59-22:42:29 | 0f426385c2fe | 1350 | 73-139 | the same-noise job: 4 arms x seeds 42-44, 12 clips with their sound |
| 315 | blx04, broker | 22:44:32-22:51:45 | 0f426385c2fe | 1350 | 63-121 | 10 at once: 8 + 3, fast 3 + 1, 3 + 2 |

Keys (K = MINIMAX_H3_): 8 + 3: K SAMPLER=lcm, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=8, REFINE_STEPS=3,
PROMPT_KEYFRAMES=1, H3_SOL_ATTN=0. Fast 3 + 1: SAMPLER=euler, LOWRES_STEPS=3, REFINE_STEPS=1, the rest the same.
3 + 2: fast 3 + 1's keys with REFINE_STEPS=2. Extra arm: 3 + 2 with K REFINE_COLOR=const and the second pass's sound.
Pairs (8 + 3 left, the arm right, labelled, 1280 px), stills, 2x crops, frame sheets and the per-seed tables:
\`/home/smarton/fasth3/private/fast-recipes-table/\` (\`INDEX.txt\`, \`LOOK.md\`). Judge files: \`/home/smarton/fasth3/data/t2055/read/<arm>/\`.
Scripts: \`tt-project/t2055/\` (this file is written by \`mktable2055.sh\`; its numbers are copied from the records).
TXT
} > "$OUT"
mv "$OUT" "$T/TABLE.md"; wc -l "$T/TABLE.md"
