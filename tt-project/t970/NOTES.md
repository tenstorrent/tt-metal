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
