# Task #791 notes (H3 non-attention step time: zone profile, to_out and FF down)

Times are PST. State at 00:40 PST 2026-11-27.

## Branch
- Base `33409a262e2b` (#769's head). Landing content: commits `8fc086b52ca4` and `c755dbfebd39` only
  (`MINIMAX_H3_TO_OUT_MM_FIDELITY`, `MINIMAX_H3_FF_DOWN_MM_FIDELITY`, off by default, with tests).
- Profile-only, not for landing: `f6a12730df60` and `811a664264bb` (sum zones in the two matmul compute kernels,
  SUM_COUNT 8). Revert both before the review, but only after no p2 job can still run on blx04 (kernels compile
  from this worktree; run791.sh refuses a worktree that differs from the snapshot outside models/tt_dit).
- Opus ponytail review of the landing diff: no block findings; its three notes are in `c755dbfebd39`.
- Tests: `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py`, 17 passed; on the base
  `test_to_out_and_ff_down_flags` fails (4 failed).

## Running
- blx04: detached chain `chain791b` (plan `tt-project/t791/b.plan`, snapshot p2 = `811a664264bb`): the four 10 s
  profiles (to_out, ff2, ff1, to_qkv at 9216 rows). Done marker `tt-project/t791/b.done`; log `b.log`.
  Output: `/home/smarton/fasth3/data/t791/prof_p2/<op>_9216_table/`.
- exabox: run `exa-ops-t791-1127T082411` (build job 240022 on bh-glx-110-a06u08, then up to 12 device jobs of
  10 min): arm timings of to_out and ff2 at 9216 and 6112 rows (table and pins, HiFi2 and LoFi) and the four 6 s
  profiles. Status: `tt-project/exabox/submit.sh status exa-ops-t791-1127T082411`.

## Next step (the wake)
1. `tt-project/t791/wake791.sh` (parses blx04 CSVs off the device, fetches the exabox run, writes
   `/home/smarton/fasth3/data/t791/RESULTS.md`). Read that one file.
2. Record the exabox jobs (`tt-project/exabox/submit.sh jobs`): cluster, job id, node, start, end, purpose.
3. Judge: where each op's time goes (MM-IN0-WAIT = activations from the gather, MM-PARTIALS-WAIT = loop-back,
   MM-ADDEND-WAIT = fused-add operand, MM-MATH-ISSUE = FPU); arms under 20 ms per step at 10 s are dropped.
4. Revert the two profile-only commits, `ttp checks`, `ttp slop --diff 33409a262e2b..HEAD`, `tp-commit --check`.
5. e2e rows (6 s, 10 s; dense and Sol) and the quality gate for a passing arm: a `continue:` follow-up, using
   #769's drive (`tt-project/t769/run769.sh <snap> arm ...`) as the model, on a snapshot without the zones.

## Result so far (blx04 job 740, to_out at 10 s, snapshot p1; I ended the job with `tt-device-mcp kill 740`
## because my parser was slow on the device, not a device fault)
- Per call: op 1.66 ms, FPU issue 0.62 ms (38%), unpack thread waits for input 1.52 ms (93%), weights 0.07 ms,
  output back-pressure nil. 50 calls per step: 83 ms of device span, 31 ms of FPU work.
- p1's zones shared slots 0 and 1 with the CB API's own sums, so the split of the input wait by stream is
  missing there: p2 fixes it.
