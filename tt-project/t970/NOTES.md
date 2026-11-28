# t970 notes (fix of review #958: HyperFlow Sol default per job kind)

- Code: branch ttp/t970-sol-on-by-default-for-hyperflow-3-dense- head 86f89000856 (one commit over c33580b7301, replaces
  0d058e4). Text jobs (no keyframe) run Sol by default up to 10 s, image jobs up to 6 s; one schedule holds both limits
  (`max_frames`, `max_frames_text`), `_is_sol_dense_step(..., keyframes=num_cond > 0)` picks. No push by this task:
  re-review #971 lands it.
- Host tests: 70 passed (test_sol_schedule_minimax_h3.py, test_lowres_steps_minimax_h3.py). Ponytail lane (opus): no findings.
- Running at hand-off (run 3442, 05:50 PST 11-28): `ttp checks --target origin/ltx-rt` (state/runs/3442/checks970.log, .rc)
  and the blx04 e2e chain (chain970.sh here; state/runs/3442/chain970.log, .rc; chain970.results/.state here).
- Device e2e: /home/smarton/fasth3/data/t970/out/e2e/results.jsonl, blocks 243.t2v.on, 243.fl2v.on, 243.t2v.off, each an
  opening and a timed clip. Read per record: `log` (attention lines), `sol_request`, `dense_flags` (one per forward),
  `step_s`, `wall_s`.
  Expected: 243.t2v.on  log `attention: Sol-Attn (tau 1.0, dense steps 3, dense layers 2, ... sink 0)`, dense_flags
  5 True (2 low-res + 3 dense) then 3 False; 243.fl2v.on dense_flags all True; 243.t2v.off `attention: dense ring`,
  sol_request false.
  Note: the spec expects only `attention: dense ring` for the 10 s image default. The pipeline's `attention:` line names
  the Sol request in force, which stays set for an over-limit clip so that a length or job-kind change recaptures nothing
  (as on ltx-rt today for a 10 s 10Eros-Max clip). So that block logs the Sol-Attn line; dense_flags and step_s are the proof
  that every forward ran dense.
- Next step: read results.jsonl and checks970.log, judge, write result.json `done` (or fix). Followups to name: the
  default-on change (hf 10 s text; tau 1.0, dense layers 0-1, no sinks, 3 dense steps; off switch H3_SOL_ATTN=0); after
  #971 lands it, the reply to sulphur's note c810f8902aac4bc8 (10 s text on, 10 s image still dense); the 10 s image cell
  in its own later commit only after a by-ear check of seeds 3 and 4 or the user's waiver.

## Run 3447 (2026-11-28, from 05:44 PST)
- Device e2e: blx04 broker job 079 (05:37:22 to 05:41:12 PST, exit 0), code 86f89000856 (pre-rebase head), seed 0,
  1344x768, 243 frames, one timed clip per block:
  - 243.t2v.on (default): Sol-Attn line as expected, dense_flags DDDDDsss, wall 14.54 s, denoising 12.97 s.
  - 243.fl2v.on (default): logs the Sol-Attn request line (see the note above), dense_flags all True, every forward
    2.59 to 2.80 s (dense is 2.61 s; sparse would be about 1.7 s), wall 23.17 s.
  - 243.t2v.off (H3_SOL_ATTN=0): `attention: dense ring`, sol_request false, wall 16.79 s, denoising 15.21 s.
- origin/ltx-rt had moved to 2ce21e3fcac (#941's LightX2V Sol default up to 10 s, prompt-window changes). Rebased: the
  branch is one commit, 28827822426, over 2ce21e3fcac. The rebase's only added edit: the LightX2V default row of
  test_the_lightx2v_adapter_runs_sol_attn_by_default now expects max_frames_text=243 too (LightX2V keeps 10 s for both
  job kinds: it has no SOL_DEFAULT_ON_TEXT entry, so the text limit falls back to its SOL_DEFAULT_ON one).
- On 28827822426: host tests 74 passed (both files); the new test errors on 2ce21e3fcac's policy.py and pipeline
  (TypeError: SolSchedule.__init__() got an unexpected keyword argument 'max_frames_text'); ttp slop no finding;
  ponytail lane (opus) no block, 2 notes (the `keyframes=num_cond > 0` call site has no CPU test; the off-switch row
  passes on the base as the switch did not change).
- The device e2e was not rerun on the rebased head: HyperFlow's Sol path is the same code, the rebase brought in only
  ltx-rt's own landed commits, and blx04 serves users.
- `ttp checks --target origin/ltx-rt` on 28827822426: detached as checks970b (state/runs/3447/checks970b.log, .rc).
- No push by this task: re-review #971 lands it.
