# Task 1661 notes (run 6329)

## Done
- Test env: `scratch/run_test.sh <test ids>` (runs like harness/checks/h3-host-tests.sh).
- 814d743b7820 (local, unpushed): first version of the warm_table test (in test_flash_minimax_h3.py) + helper
  changes in test_trace_release_minimax_h3.py (`stops=`, `prompt=`, `steps=` on `_denoise_until_metadata`).
  Mutation proof: `state.warm_table = True` (pipeline_minimax_h3.py:5196) -> `pass` makes it fail.
- Coordinator update 11:18 EST: the walk must live in the existing gate test of test_trace_release (two off-canvas
  requests through `_denoise`: first untraced, second traced), the two Flash pins tests merged (lean), the
  feedforward.py docstring reflowed, all in one commit. Then cells cold-once-warmup (c) and pins-768x1344 (2).
- Sulphur's answer (note 656c1f82d69b4c04, reply to 5837b7deb57f52ef): Flash 10 s first + last is served at
  768x1344 and 1536x672; 15 s 768x1344 first + last refused at submit. Task 1655: 10 s 768x1344 "offer with the
  known limit".
- Commit hook `check-models-do-not-import-tests` fails on untouched LTX file: commit with
  `SKIP=check-models-do-not-import-tests`.

## In progress (uncommitted in the worktree)
- test_flash_minimax_h3.py: checked out from HEAD~1, the two balanced-pins tests merged into
  `test_flash_s_balanced_pins_run_at_the_10_s_first_last_rung_on_the_measured_canvas_alone` (not yet run).
- feedforward.py docstring reflow.
- Next: rewrite `test_a_request_the_balanced_pins_gate_turns_down_on_a_warm_rung_runs_untraced_once`
  (test_trace_release) with the `_denoise` walk; run both files; mutation proof; commit; land branch
  `<branch>-land` from origin/ltx-rt with ONE squashed code commit; `ttp checks --target origin/ltx-rt`;
  ponytail lane (opus subagent) -> $TTP_RUN_DIR/ponytail.json; `ttp push --detach`; `landed:` note.

## Then
- (c) cold-once warm-up: which canvases reach rung 77824; one more warm-up request in `_warmup_on_init` at a
  canvas the gate turns down, only when `_balanced_pin_rows()` is not empty; CPU test; one device job on a READY
  lane (<= 600 s): 1536x672 fl, 1344x768 fl, 1536x672 fl, text; hashes equal to
  /home/smarton/fasth3/data/t1633/post/PROOF-land2.txt; own commit, own push.
- (2) pins-768x1344: rung is 82688 now (10336 rows a device); check BALANCED pin rows exist; if not:
  `pins-768x1344: not run (<why>)` + follow-up naming the build.
- Freeze: no device job on cs04, f202, f301, f302, blx04's galaxy. READY lanes only (yyz2-d30u08, yyz2-c21u08,
  f201 after broker status read).
- Obligation o569: `ttp obligation progress o569 "<evidence>"`; receipt when the deliverable exists.
