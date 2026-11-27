# t813: review of #792 (H3 VAE decode and the stages outside the steps)

Reviewed head 663e216688ca50b873f51457030509d4909c2775 (branch ttp/t792-h3-vae-decode-and-the-stages-outside-the,
base f5a3c0431f34). Nothing pushed.

## Verdict so far: changes needed (nothing lands in this run)

- Ponytail lane (opus, verdict in state/runs/3075/ponytail.json): fail, two blocks and one note.
  1. H3_VAE_TILE_OVERLAP / decode_tile_overlap ships although its own gate failed (#792 saw a step at the tile edges
     on 5 of 5 seeds, blx04 job 800). Cut the switch, its assert, the env line and the device test that only it
     reaches. Steer 3077.3 item 3: overlap 32 gets no further quality run.
  2. pack_spare_columns guards a path exabox job 240592 showed byte-identical, and is only switched on as a side
     effect of the overlap. Pack whenever spare columns exist (a default-on gain on served canvases of 960-1152 px,
     which have 2-3 spare columns at overlap 64), or go back to the old single-spare plan.
  3. Note: `entry(stack, index, count=1)` (vae_minimax_h3.py:1200): the default is never used.
- Lean check: H3_VAE_ASSEMBLE_BESIDE_DECODE is a flag for a same-bytes path. Its default is decided by the A/B below
  (steer 3077.3 item 2: on by default if arm B's median whole clip is not more than 0.05 s slower and the frames
  are equal; then one follow-up 'default H3_VAE_ASSEMBLE_BESIDE_DECODE on (env 0 turns it off), tests updated').
- Sound: strip_waves gives the old wave plan at the default; CPU tests 20 passed
  (test_vae_decode_stream_minimax_h3.py) and both new CPU tests fail on the base; no restriction broken.

## Device A/B (steer 3077.3): one two-arm blx04 broker job

- Files here: test_t813_ab.py (the unit), run813.sh (job script), blx04-submit.sh, spec-ab.txt, chain813.sh, probe.sh.
- Arm A: both switches unset. Arm B: `vae.assemble_beside_decode = True` (the attribute the env switch sets; one
  model load holds both arms). Dense 10Eros-Max, 1344x768, 243 frames, 4 forwards, same prompt and seed; one cold
  clip, settle clips A B A B (not counted), then A B A B A B.
- Output: /home/smarton/fasth3/data/t813/out/ab/ (results.jsonl one row per clip, summary.json, run.log).
- Chain state: ab.state, ab.log, ab.results, ab.done (exit code) in this folder. Probe: probe.sh.

## A/B result (blx04 job 812, head 663e216688ca, 05:15-05:17 PST 11-27)

Rows: ab-rows.jsonl (11 rows: 1 cold, 4 settle, 6 measured) and ab-summary.json here; run log in
/home/smarton/fasth3/data/t813/out/ab/run.log. All rows ran on a loaded host (FastH3's own VBench scoring, 24
processes until 05:47 PST), so the arms are judged by paired difference inside the job.

| cell | value |
|---|---|
| wc-off-243 (arm A, switches unset) | 9.345 s median (9.345, 9.319, 9.399) |
| wc-beside-243 (arm B, assemble beside the decode) | 9.241 s median (9.218, 9.241, 9.258) |
| frames-equal | yes: one video md5 (a8315343b999ed6e4dc7c46b758e88f7) and one audio md5 over all 11 clips, 0 bytes differ |

- Paired A minus B, whole clip: 0.127, 0.078, 0.140 s (settle pairs 0.116, 0.072 s): B faster in 5 of 5 pairs.
- VAE stage: 1.382 -> 1.295 s median (paired 0.090, 0.074, 0.084 s); blend 0.11 -> 0.026 s, host_prep 0.13 -> 0.06 s.
- reconcile, arm A row 1: 4 steps 7.646 s (2.011 first + 1.884 + 1.875 + 1.876) + denoise preamble 0.025 + encoder
  0.189 + audio 0.056 + VAE 1.382 = 9.297 s; residue 0.048 s is host time between the timed stages; whole clip 9.345 s.
- reconcile, arm B row 1: 4 steps 7.618 s (1.984 first + 1.880 + 1.875 + 1.878) + preamble 0.025 + encoder 0.184 +
  audio 0.055 + VAE 1.292 = 9.174 s; residue 0.044 s (same); whole clip 9.218 s.

## Final verdict: changes needed (nothing pushed)

Default rule met (arm B 0.104 s faster on the median, frames equal): H3_VAE_ASSEMBLE_BESIDE_DECODE must land on by
default. One fix round on the one branch: default the switch on (env 0 turns it off), tests updated; cut the
H3_VAE_TILE_OVERLAP switch; cut pack_spare_columns (strip_waves back to the base plan). With that, arm B's rows are
the landing head's device path at 1344x768, so the re-review needs no new device job.
