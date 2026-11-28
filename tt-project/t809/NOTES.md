# t809: review of #791 (row-parallel to_out, MINIMAX_H3_TO_OUT_ROW_PARALLEL, default off)

## State (2026-11-27 20:30 PST)

- Landing branch `ttp/t809-land-791-to-out-rp` in worktree `tt-project/worktrees/t791`, head
  e3cdf8f2589caae6483336efd29787887c24ed5a: #791's one product commit picked onto origin/ltx-rt 006e48b30d37.
  Not pushed. Two conflicts were resolved in the pick (the reviewer's one allowed edit):
  - the fused call used `self.out_compute_kernel_config`, which only the unlanded commit 8fc086b52ca adds;
    it now passes `self.mm_compute_kernel_config` (HiFi2, what #791 timed);
  - the unit-test file keeps ltx-rt's tests and adds only `TO_OUT_RP_FLAG` and `test_to_out_row_parallel_flag`.
- CPU: the added test by exact id 5 passed, the whole file 18 passed, `ttp checks --target origin/ltx-rt` exit 0
  (state/runs/3303/checks.log).
- Device chain `chain809` started detached at 20:25 PST (prep809.sh, then chain809.sh): jobs on the blx04 broker,
  each `--preemptable`, 600 s, at most 4 that ran. Its lines: `chain809.jobs`, `chain809.log` here;
  end marker `/home/smarton/fasth3/data/t809/chain.done` (0 = all sets done); a set that failed or was left out
  writes `/home/smarton/fasth3/data/t809/fail-<set>`.

## The jobs (run809.sh <set>)

| set | what | done file under /home/smarton/fasth3/data/t809/out |
|---|---|---|
| smoke | process starts with the flag set: the product builds row-parallel and writes its weight cache (`..._resident_adaln_to_out_rp`); one untimed and one kept clip of seed 0 at 243 and 158 frames; `anchor.json` | smoke/done |
| f243 | flag unset at start; blocks off, on, off, on with seeds 0 and 1 (2 untimed clips at the start, 1 after each switch) | f243/done |
| f158 | the same at 158 frames, plus seeds 2-4 in both arms when a clip is under 40 dB | f158/done-extras |
| f243x | seeds 2-4 in both arms at 243 frames, only when f243 was under 40 dB | f243/done-extras |

Between blocks the driver does on the loaded model what the attention constructor does under the flag (frees each
to_out weight, loads the other layout's from that mode's weight cache, sets the pin, releases the denoise traces).
The on clip of seed 0 is compared with the smoke job's clip (`anchor_match`): equal hashes show the in-process
switch gives the product's own flag-on output.

## Next step (the wake)

1. `bash tt-project/t809/post809.sh`: chain result, per arm per-step ms and clip s, each clip's PSNR, audio cosine,
   bit-identical, repeat and anchor fields, the fasth3_ab table and its reconcile line.
2. A failed job: quote the last 20 lines and the first error line of
   `/home/smarton/fasth3/data/t809/out/batch-<set>/run.last.log` before naming a cause.
3. Reconcile with #791's per-operation numbers: 30 ms a step at 243 frames (0.24 s a clip), 22 ms at 158 (0.18 s):
   `tt-project/harness/bin/fasth3-reconcile bucket "to_out matmul + reduce-scatter + addcmul" 0.59 50 <measured ms a step> "#809 at 10 s"`.
4. Quality: not bit-identical by design. Under 40 dB: VBench on the 5 seeds x 2 arms with
   `tt-project/harness/bin/fasth3-score --list` (clips `out/f*/off_s<seed>.mp4`, `on_s<seed>.mp4`), stills and a
   side-by-side sheet under /home/smarton/fasth3/private/, audio judged on its own.
5. Pass: `ttp push --detach` in the worktree on the landing branch (default off; the off arm of these jobs is the
   H3 e2e on the exact landing head, valid while origin/ltx-rt is still 006e48b30d37), then
   `bin/fasth3-gap-row` if a row applies, and a follow-up naming the default-on change. Fail: changes_needed.

## Review findings so far

- Cuts (ponytail lens; the reviewer does not apply them):
  - attention_minimax_h3.py comment: "Measured 30 ms per step at 243 frames on a 4x8 Blackhole Galaxy." (run evidence);
  - mmrs_config.py `_K_TO_OUT`: "measured with ff2's pinned blocking on Blackhole", and the "untested" wording;
  - test_to_out_row_parallel_flag stubs the linears with a lambda and asserts the constructor's arguments (brittle).
- `_dit_weight_mode` adds `_to_out_rp` whenever the env is set, also where attention keeps the gathered matmul
  (non-Blackhole grid, line topology): a second 38.6 GiB weight cache for the same weights. Not blocking.
- The product commit depended on unlanded commit 8fc086b52ca; resolved as above. The flagged forward on the landing
  head is proven only by the smoke job.
