# t913 notes (H3 VAE decode, same-output cuts)

State 2026-11-27 19:58 PST. No code change on this branch yet (head = origin/ltx-rt 006e48b30d3).

Drivers: tt-project/t913/ in the project root (committed there with tp-commit): test_t913_drive.py (sweep + arm tests),
prep913.sh (snapshot of a commit to /home/smarton/fasth3/data/t913/tree), run913.sh (the broker job), chain913.sh
(chainlib chain; one job, resubmits after a preempt), blx04-submit.sh. Data: /home/smarton/fasth3/data/t913
(ledger #6503). Built tree: tt-project/worktrees/t764 (same ttnn/tt_metal as ltx-rt).

Running (detached, both on the base snapshot 006e48b30d3):
1. chain913-sweep: `run913.sh sweep` = cut C, op-level sweep of matmul blockings for the five 1824-row shapes
   (traced, 20 calls x 5 runs each; output of device 0 compared with the default blocking's).
   Results: /home/smarton/fasth3/data/t913/out/sweep/sweep.jsonl (+ run.log); done marker sweep.done.
2. chain913-stitch: `run913.sh arms-stitch off neighbor gather` = cut F, full decodes at 10 s and 6 s, one process
   per arm, reference arm `off` (strips, default blocking). Results: out/arms-stitch/arms.jsonl; planes in planes/.
Chain records: tt-project/t913/chain913-<name>.results (job ids), .state, .done (0 = marker reached).

Next steps:
- Read sweep.jsonl: per op, the fastest blocking with identical output and a real gain over both default runs.
  Add them to grid_11_10_configs in models/tt_dit/utils/matmul.py behind MINIMAX_H3_VAE_MM_BLOCKING (off = "0"),
  with a CPU test (models/tt_dit/tests/unit/test_minimax_h3_vae_mm_blocking.py) that fails on the base. Commit.
- `prep913.sh <new head>`, then job 3: `chain913.sh onoff 0 <out/arms-c/done.on.c9> arms-c off on` (reference off).
- Stitch: a mode other than strips becomes the default only if its planes are identical and it is faster.
- E (head split fold, wider norms) needs C++ kernel work: not built, report with a sized follow-up.
- H (audio beside video): not built; the audio decode already runs before the video decode on the same 32 chips,
  which are busy through all of the video decode; overlap would need a split of the shared LTX-named vocoder.
- Then: ttp slop, opus ponytail review, ttp checks --target origin/ltx-rt, hand-off with the per-cut table;
  after the landing `tt-project/harness/bin/fasth3-gap-row vae-decode <saved s> <commit> 913`.
