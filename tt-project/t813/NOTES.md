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

## Next step (mechanical)

Once probe.sh exits 0: read out/ab/summary.json and results.jsonl; fill cells wc-off-243 (median of arm A's measured
whole-clip walls), wc-beside-243 (arm B's), frames-equal; write the reconcile line (steps + stages = whole clip,
residue named) from one measured row per arm; apply the default rule; write result.json (status failed,
review_failure substantive, the follow-ups above).
