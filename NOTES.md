# t913 final state at 23:50 PST 2026-11-27 (run 3372)

blx04 job 004 (chain913-arms, ended 23:40 PST) on the snapshot of 368a2b43173; table: tt-project/t913/arms-table.jsonl
(median of 3 timed decodes, wall ms, 6 s / 10 s; frames compared sample by sample on the saved 8-bit planes):
- off (strips, default blocking): 818 / 1285.
- on (cut C blockings): 772 / 1225 (saves 47 / 60 ms; op sweep predicted 40 / 63). NOT identical: maxdiff 12,
  10.7% of samples differ (nearly all by 1), PSNR 57.8 dB. Rule 2 of the notes below: not landed by this task.
- gather: 1387 / 2138, identical, slower. neighbor: 1234 / 1906, maxdiff 2, PSNR 65.7 dB, slower.
Nothing lands from this task (no_push). 368a2b43173 stays on this branch for a quality verdict (follow-up).
E not built (kernel work, held by msg 1371); H rejected. fasth3-gap-row not run: nothing landed.

# t913 at 23:22 PST 2026-11-27 (run 3361, after the host reboot of 23:10 PST)

- The reboot killed the first `chain913-arms` before any job got in. It is relaunched (detached from run 3361,
  same command); at 23:21 PST it waited at rank 3 behind t821.
- When `tt-project/t913/chain913-arms.done` exists: `python3 tt-project/t913/table913.py
  /home/smarton/fasth3/data/t913/out/arms-all/arms.jsonl` prints the per-arm table (median ms of the timed rows,
  saving against `off`, identical, maxdiff, PSNR). Then apply the decision rule below and write the final hand-off.
- device-lint needs the env file as an absolute path (`--env /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml`).

# t913 state at 23:20 PST 2026-11-27 (run 3354): read this first

Code: commit 368a2b43173 on origin/ltx-rt 006e48b30d3 (cut C: ff1 (6,8,16) sub (2,2), to_qkv (6,8,9) sub (1,3),
proj_out (6,8,9) sub (1,3) registered for the 11x10 grid by decoder_minimax_h3.py; MINIMAX_H3_VAE_MM_BLOCKING=0 off).
CPU test models/tt_dit/tests/unit/test_minimax_h3_vae_mm_blocking.py: 6 passed; on the base 3 fail (ff1, to_qkv,
proj_out). `ttp slop`: no block. Opus ponytail review: no block; one `should`: hold the landing until the frames
check is back. `ttp checks --target origin/ltx-rt`: 5 passed (the unit tests need the venv python and t764's
libs: see the command in result.json self_check).

Sweep (blx04 job 953, /home/smarton/fasth3/data/t913/out/sweep/sweep.jsonl), median ms a call, default -> best:
ff1 0.853 -> 0.788; to_qkv 0.350 -> 0.283; proj_out 0.220 -> 0.151; ff2 0.317 and to_out 0.114 are fastest at the
default. 468 calls a 10 s decode (proj_out 13): about 0.063 s a clip. No other blocking is bit-identical at op
level (max abs diff 0.00003-0.03), so the frames check decides.

Waiting on: chain913-arms (detached from run 3354; `bash tt-project/t913/wait913.sh arms` exits 0 when it ended):
one blx04 job `run913.sh arms-all off on neighbor gather` on the snapshot of 368a2b43173. Reference arm `off`
(strips, default blocking); `on` = the new blockings; neighbor and gather = stitch modes with the blockings off.
Results: /home/smarton/fasth3/data/t913/out/arms-all/arms.jsonl (the last row of each arm and length carries
identical, maxdiff, diffhist = samples at each abs difference); timings: profile fields, 3 timed decodes each.
The old chain913-stitch never got a job in and was stopped (`ttp detach --stop`).

Next step:
1. Table per arm and length: median wall and device part of the 3 timed rows, saving against `off`, identical,
   maxdiff, PSNR from diffhist (mse = sum(d*d*n)/sum(n)).
2. Cut C: frames identical -> stays on by default, hand off done. Not identical but rounding only (maxdiff <= 2
   and PSNR >= 50 dB at both lengths) -> stays on by default under the charter's PSNR first pass; say plainly
   "not bit-identical" with the numbers. Worse than that, or no saving -> drop the commit from the hand-off and
   report it as an open cut for the quality tasks.
3. Cut F: a stitch mode becomes the default only if its frames are identical and it is faster (a follow-up
   change of the `stitch_exchange` default with an off switch); else report its numbers.
4. E (head split, wider LayerNorm): not built, needs C++ kernel work, no landing within a day (msg 1371): open cut.
   H (audio beside video): not built; the audio decode already runs before the video decode on the same chips;
   at most about 0.01 s and it needs a split of the shared LTX-named vocoder (LTX is stopped): rejected.
5. After the landing: tt-project/harness/bin/fasth3-gap-row vae-decode <saved s> <landed commit> 913.

# Earlier notes (19:58 PST)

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
