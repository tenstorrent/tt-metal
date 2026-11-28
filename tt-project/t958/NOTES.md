# t958: review of #908 (HyperFlow Sol default, 6 s and 10 s) — state for the next run

Worktree: tt-project/worktrees/t908, branch ttp/t908-sol-default-hyperflow, rebased clean onto ltx-rt 372c0cd84cd.
Commits to land (two, one per length): 8a9730de8da2ea6f448a77512601878442587b78 (6 s, third dense step) and
66e64c7497f761685d98f3e4bc6e0a53cdf030e1 (10 s, head). Diff against ltx-rt: 3 files, +25/-11.

## Done in run 3427 (all on head 66e64c7497f)
- Code review: logic right; no blocking finding. Non-blocking findings below.
- Ponytail lane (opus): pass, 3 notes; verdict unedited in state/runs/3427/ponytail.json (head 66e64c7497f…).
  The run that pushes copies it unedited to its own $TTP_RUN_DIR/ponytail.json first (head must equal the pushed
  head; if `ttp push` rebases onto a moved ltx-rt, rerun the lane on the new head).
- Host tests, #946's build: test_sol_schedule_minimax_h3.py + test_lowres_steps_minimax_h3.py, 64 passed.
- The new test fails without the change: head's test file on ltx-rt's code 3 failed / 34 passed (rows default
  t2va, H3_SOL_ATTN=1 t2va, ref2va =1 ... see below); on the first commit's code 1 failed / 36 passed (the default
  row: max_frames 158 against 243).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on 66e64c7497f7 (state/runs/3427/checks.out).
- E2E: chain958 (tt-project/t958/chain958.sh, detached from run 3427) submits run958.sh to blx04's broker: one
  model load, blocks 158.t2v.on, 158.fl2v.on, 243.t2v.on, 243.fl2v.on, 243.t2v.off, each an opening clip and a
  timed one, seed 0. Results: /home/smarton/fasth3/data/t958/out/e2e/results.jsonl (+ `done` when all 5 blocks
  have a timed clip), mp4s beside it, batch/run.log. Chain record: tt-project/t958/chain958.results, .done (rc).

## Next steps
1. Read chain958.results and results.jsonl. Judge: every "on" block logs "attention: Sol-Attn (tau 1.0, dense
   steps 3, dense layers 2, ... sink 0)"; image blocks switch to it after forward 3; text blocks log "low-res
   first stage: 2 of 8 forwards" and switch after forward 5 (2 low-res + 3 dense + 3 sparse); the off block logs
   only "attention: dense ring". Times: timed clips only (step_s, sections_s.denoising, wall_s).
   A failed job: quote its last 20 log lines and first error line before naming a cause.
2. If it passes: copy ponytail.json, then `ttp push --detach` from the t908 worktree (exit 3 = conflict with
   #960/#941 landing first in policy.py: resolve, commit, rerun; then the lane, tests and checks again on the new head).
3. The minute it is on ltx-rt: `ttp note "landed: 8a9730de8da HyperFlow Sol default up to 6 s"` and
   `ttp note "landed: 66e64c7497f HyperFlow Sol default up to 10 s"` (the shas as pushed), and one reply to
   sulphur's note c810f8902aac4bc8 (`ttp note --reply c810f8902aac4bc8 ...`, ends `[Authored by AI]`): both shas;
   HyperFlow (t2va: text and image jobs) runs Sol by default up to 10 s; ref2va, dynamic-length and longer clips
   stay dense; tau 1.0, dense layers 0-1, no sinks, 3 dense steps; off switch H3_SOL_ATTN=0; forwards: image
   6 s 10.44 -> 8.69 s, 10 s 20.86 -> 16.39 s (#908); text from this e2e, because text jobs keep their 2 low-res
   first forwards and then run 3 dense + 3 sparse (#908's 9.58 -> 7.76 s and 17.92 -> 14.80 s were measured
   without low-res); live only once sulphur deploys.
4. result.json: `why this size:` line on its own line; "no row of the gap table (10 s 10Eros-Max) changes"
   (HyperFlow has no row); metrics.reviewed_head; the findings; followups below.

## Findings (none blocking)
1. Text jobs: `LOWRES_DEFAULTS` gives HyperFlow v1 2 low-res first forwards at these sizes, all dense, and the
   full-res stage counts its dense steps from 0: the served text clip is 2 low-res + 3 dense + 3 sparse (5 of 8
   dense), not the 3 + 5 #908 measured on #880's head (before low-res was HyperFlow's default). More dense than
   the checked arm, so not a quality risk beyond it, but #908's text times do not describe the served route and
   the preset comment ("a third dense forward") is loose for text. Open cut (needs its own look check): count the
   low-res forwards toward the dense steps.
2. The default is keyed on the HyperFlow marker of the adapter, not on the v1 file (`HYPERFLOW_V1` digest): a
   4-forward HyperFlow adapter would run 3 of 4 dense by default, unmeasured. Only v1 is served.
3. Quality evidence is measurement only: nobody listened; VBench trips by the letter kept on (6 s text subject
   consistency, 6 s image imaging quality, 10 s text background consistency); 10 s image VBench open in #963;
   10 s image audio seeds 3 and 4 flatter than dense.
