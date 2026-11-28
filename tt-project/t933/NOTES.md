# Task #933 notes (checkpoint 00:18 PST 11-28)

## Done
- Step 1: answers (a)-(f) sent to sulphur, note 1887fc6c015133ef (text: `tt-project/t933/note1-to-sulphur.txt`).
  Status note f0445e5b55a56fd3 (text: `note2-to-sulphur.txt`): preset tested, not landed; warm-up findings.
- Preset landing e2e on 2ddd6135864: PASS (blx04 job 011), `/home/smarton/fasth3/data/t933/e2e-preset/RESULT.md`.
  `ttp push` of that head was REFUSED by the size rule (681 lines over 400: needs a `why this size:` line and a
  passed ponytail lane). Not worked around; refusal text sent by `ttp note`. Task 929 or re-review 930 lands it.
  origin/ltx-rt was 006e48b30d3 at 00:09 PST (no `SOL_DEFAULT_ON` in its policy.py).
- e192f46cf2d: the 10Eros-Max Sol preset covers the Mystic file (`v1tm`), and ref2va by `H3_SOL_ATTN=1`.
- 6e6a17662e5: (B) the default covers clips up to 10 s. CPU tests 66 passed on the head; 4 rows fail with the base
  policy file. Ponytail lane: pass (`state/runs/3362/ponytail.json`); `ttp checks --target origin/ltx-rt` passed.
  Neither is landed: both stack on the preset, so a push adds 681+28 lines until the preset is on origin/ltx-rt.
- Ledger: #6533 (data folder), #6534 (sheet folder `/home/smarton/fasth3/private/sol-one-worker`).

## Running
- `ttp detach chain933q` (run 3362), launched 23:58 PST: `tt-project/t933/chain933.sh q preset:2ddd6135864f
  t2va:e192f46cf2dc default10:6e6a17662e51 ref2va:e192f46cf2dc`, one broker job per plan (600 s, preemptable).
  preset done (job 011). t2va = job 014 (queued 00:09 PST), then default10, then ref2va.
  - job ids: `tt-project/t933/chain933q.state`; outcome lines: `chain933q.results`; end: `chain933q.done`
  - results: `/home/smarton/fasth3/data/t933/out/<plan>/results.jsonl`, clips (.mp4, .npy) in `clips/`, log
    `batch/run.log`; a plan that ran out of its 570 s writes `stopped`, else `done`
  - wait probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3362/chain933q.rc`

## Next
1. From the project root: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/table933.py
   /home/smarton/fasth3/data/t933/out/<plan>` for t2va, default10, ref2va. A failed job: last 20 log lines and the
   first error line before any cause. A request that compiled, captured or failed after warm-up gets the smallest
   fix with a unit test, in its own commit. A plan that wrote `stopped`: one more job for the rest.
2. Sheets: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/sheet933.py preset t2va
   default10 ref2va` (writes `/home/smarton/fasth3/private/sol-one-worker/index.html`; default10: loudness after
   sulphur's served export, the default beside dense). The default10 path of sheet933.py is untested until then.
3. `git fetch origin ltx-rt`. Once `SOL_DEFAULT_ON` is in its policy.py: `ttp note --reply cecc2efb62755ce4` with
   the landed commit, what sulphur sets, the off switch; then land e192f46cf2d, then 6e6a17662e5 (`ttp push
   --detach` each; a refusal: `ttp note` its text, hand off with the head), a note to sulphur after each with the
   commit and the warm-up and switch recipe; `tt-project/harness/bin/fasth3-gap-row` for (B).
4. `ttp obligation progress o93 "<evidence>"` at least every 2 h (last 00:09 PST).

## Checkpoint 02:08 PST 11-28 (run 3402, ended on the coordinator's 02:04 PST order; nothing edited, no job submitted)

State: origin/ltx-rt has the preset (720e9718b0d, task #929's merge of 2ddd6135864; `SOL_DEFAULT_ON` is in policy.py).
Branch head is still 6e6a17662e5 (10 s default) <- e192f46cf2d (Mystic file, ref2va by H3_SOL_ATTN=1) <- 2ddd6135864.

Job 014 (plan t2va, e192f46cf2d, Mystic, Sol forced; exit 1 at 00:23 PST), log
/home/smarton/fasth3/data/t933/out/t2va/batch/run.last.log. First error line:
`TT_THROW: Statically allocated circular buffers in program 14838 clash with L1 buffers on core range [0-0 - 11-9].
L1 buffer allocated at 1440384 and static circular buffer region ends at 1443776` (audio conv3d, cache hit, in
_capture_audio after the 8 warm gens; w4t and w4i had already failed the same way in denoising: CB end 1452096).
Cause (code reading and arithmetic, not yet confirmed on device): every SolPrepass makes 4 global L1 semaphores of its
own (sol_prepass.py `_gather`: `_ag_sems`, 2 sets x 2), and attention_minimax_h3.py keeps a pre-pass per layer and per
padded length (rows per device). 48 layers x 4 x 64 B = 12288 B of permanent L1 per padded length, handed out
top-down. 1572864 - 1440384 = 132480 = 4 x 12288 + 83328. Three lengths fit (job 020, ref2va, passed with 3; job 014
was fine at 13952, 9600, 6112 rows); the 4th (6592 rows, 6 s image) put the floor under cached programs' CBs. The
t2va pipeline needs 6 padded lengths for 8 shapes. Secondary, small: sparse_ring_sdpa keeps 4 L1 semaphores per cached
balancing workload (256 B).
Fix (Python only, the t772 build stays valid), not yet written:
- models/tt_dit/parallel/manager.py: `self._sol_gather_semaphores = None; self._sol_gather_idx = 0` beside the lazily
  allocated pools in `_init_semaphores`, and `get_sol_gather_semaphores()` that creates
  `[[ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(2)] for _ in range(2)]` once
  and returns the sets alternately.
- sol_prepass.py `_gather`: `sems = ccl.get_sol_gather_semaphores()`; drop `_ag_sems`/`_ag_idx`, move their comment.
- Safe: each pre-pass call does exactly two gathers (K with barrier -> set 0, V -> set 1); a chip cannot reach the next
  layer's K gather before every chip finished this layer's, because the V gather and the sparse op in between need
  every chip (same argument as the manager's shared ping-pong pools).
- Test: a host test with a fake manager/monkeypatched ttnn showing two pre-passes draw from one pool (the existing
  test_sol_prepass_minimax_h3.py tests are all device tests).
- Resubmit plan t2va once on the fixed head; add an L1 line per gen to drive_t933.py
  (`ttnn.device.GetMemoryView(mesh_device, ttnn.BufferType.L1)`) so the floor is on record.

Tables read this run (table933.py):
- preset, job 011, 2ddd6135864, v1t: 6 s render 7.62 / 7.77 s, 10 s 15.89 / 15.94 s, off switch 6 s 8.85 s; served
  requests 0 programs added, 0 misses.
- default10, job 018, 6e6a17662e5, Mystic, 8 forwards: default 10 s text 13.73 / 13.79 s, image 14.53 / 14.28 s;
  H3_SOL_ATTN=0 text 16.06 / 16.07 s, image 16.54 / 16.59 s; 0 programs added, 0 misses, 243/243 frames.
- ref2va, job 020, e192f46cf2d, Mystic, H3_SOL_ATTN=1: 6r8 10.40 s, 6r4 6.79, 6t8 9.91, 10r8 15.43, 6r8b 10.23,
  10r4 10.08, 6t4 6.59, 6i8 10.42, 6r8c 10.24; 0 programs added, 0 misses; a 4/8 switch costs only the AdaLN table
  rewrite.

Next (steps B and C of the 01:05 / 01:40 PST updates):
1. Land e192f46cf2d, then 6e6a17662e5, each as its own piece: land branch from origin/ltx-rt, cherry-pick, the named
   host tests, ponytail lane on the exact head (-> $TTP_RUN_DIR/ponytail.json), `ttp checks --target origin/ltx-rt`,
   `ttp push --detach`; after each a `ttp note "landed: <sha> ..."` and a note to sulphur with the recipe;
   `fasth3-gap-row` for the 10 s default (about 2.3 s saved at 10 s text against dense).
2. Write the semaphore fix and its test as its own code commit, one t2va resubmit on that head, then land it.
3. Sheets: `fasth3-cpu python_env/bin/python -I tt-project/t933/sheet933.py preset t2va default10 ref2va`.
4. Step C: sulphur's 12-shape test on the landed tip (needs the fix: more than 3 padded lengths), results by
   `ttp note --reply 6033d41d5d68cef7`.
