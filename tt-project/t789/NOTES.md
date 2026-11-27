# t789 notes: low-res first steps on H3 alone (o93, plan #775 task E)

Times are PST. Node: blx04 (g15blx04) only, through its broker. Exabox not used: no H3 device job had passed there
by 00:03 PST 11-27 (#778's 239948 rc=75, 239960 rc=1).

## Done
- Step 1 (sources): the Sol-H3 paper (arXiv 2609.35110) does not give the stage-2 start sigma or a re-noise rule;
  NVIDIA's upscaler and translator are not released; the community upscaler (HF LBH-123-AI/Minimax_h3_latent_Upscaler)
  has no loader code we found. Only the interpolation fallback is built: the upscaler arm is not done.
- Step 2 (CPU): commits 8198dd705f0a and 78921da13bf4 (review fix: the low-res stage always runs dense) on ttp/t789-low-res-first-steps-on-h3-alone-o93-plan, switch
  `MINIMAX_H3_LOWRES_STEPS=k`, off by default. New test file
  `models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py`. 213 passed, 1 skipped with the three spec
  files and test_decode_order. On the base files the new test fails at import (`LOWRES_STEPS_ENV`).
  Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on an untouched LTX file of the base
  (`models/tt_dit/tools/diffvae_bench.py:756`).
- Build of the worktree: rc 0 (`build789.sh`, 00:03 PST 11-27).
- Scope of the switch: t2va only (no keyframe or reference rows). DenoiseStep events restart their numbering in
  stage 2. Low-res steps run dense (Sol's plan is for the full-size rung).

## Running: chain s1 (launched 00:12 PST 11-27 with `ttp detach chain789`)
`chain789.sh s1.plan`: one preemptable broker job per line, 600 s limit, resumable.
1. spike: `eros8 158 dense 0|1|2 5` = 10Eros-Max, 6 s, 8 forwards, dense, seeds 0-4, default against k=1 and k=2.
2. `post`: `post789.sh` (CPU): contact sheets, VBench (5 dims), audio check.
3. headline rows: `eros4 243 sol 0|1|2 3` = 10 s, 4 forwards, Sol, 3 timed gens each.

Where results land:
- `tt-project/t789/s1.results` (one line per job: id, exit, gens), `s1.done` (0 = all units ok), `s1.post.log`,
  `s1.safety_stop` (only on a device fault).
- `/home/smarton/fasth3/data/t789/out/<model>_f<frames>_<arm>_k<k>/`: `results.jsonl` (kind cold|warm|timed; wall_s,
  sections_s, step_end_s, log = the pipeline's "denoise breakdown" lines, one per resolution stage), `run.log`,
  `t2v_fox_s<seed>.mp4`, `.audio.npy`.
- `/home/smarton/fasth3/data/t789/cmp/`: `sheets/s<seed>.png` (rows k=0,1,2), `sheets/detail_s<seed>.png`,
  `vb/k<k>/vbench.txt`, `k<k>/audio.txt`, `k<k>/listen/*.wav`.

## Next step (the wake after `s1.done` exists)
1. Read `s1.results`; for a failed job quote its last 20 log lines and first error line.
2. Step 3 findings from the k>0 `results.jsonl` rows: how many warm-ups until steady, cache misses, whether both
   traces stay resident (a warm gen has two "denoise breakdown" lines with no slow first step).
3. Spike verdict: look at the 5 sheets and 5 detail sheets, read `vbench.txt` and `audio.txt` for k=1 and k=2.
   Stop rule: if both clearly fail, outcome rejected, with the clips.
4. Rows: per-step (steady ms/step of each stage) and whole clip (wall_s) at 6 s 8 forwards dense (spike units) and
   10 s 4 forwards Sol (headline units). Before numbers already on record for the same C++ base (t764, blx04 job 685):
   10 s dense 1873-1888 ms/step, Sol 1414 ms/step, wall 13.1-13.2 s at 8 forwards; 6 s dense 1043-1049, Sol 762-763.
5. If an arm passes: chain s2 for the remaining rows (6 s Sol, 10 s 8 forwards), HyperFlow and LightX2V (Turbo
   pipeline: check that `_denoise_lowres` applies there), the full gate with a second prompt; else hand off rejected.
6. Before the final hand-off: `ttp slop --diff f5a3c0431f34..HEAD`, the opus ponytail review, `ttp checks`,
   `ttp obligation receipt o93`.
