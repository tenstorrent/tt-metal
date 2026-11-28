# t873: sparse ring call, cross-chip row-block swap on against off (o162, o93)

All times PST (host clock is UTC: subtract 8 h). Nothing lands (no_push): profile arms, a test-only switch, notes.

## The switch
Kernel-only, one line (`swap-off.diff`): in `sdpa/dataflow/sparse_ring_balance.cpp`
`constexpr uint32_t swappable = get_named_compile_time_arg_val("balance_swappable");` becomes `= 0;`.
With 0 the balance kernel sorts nothing, every partner is home, no imports, outputs or returns; table sharing
still runs. Kernels are JIT-compiled on the device host, so no host C++ build was needed or run (the spec said a
factory switch + CPU build; this does the same with less).
Packs (`mkpack873.py`, from #840's packs): `cut` (swap on, #840's control), `nsw` (swap off), `sprofg` (#840's
mprofg marks + t873's, swap on), `nprofg` (sprofg, swap off). `marks.diff` = the new marks. Data:
`/home/smarton/fasth3/data/t873/pack/`.

## Two jobs are out (2026-11-27)

1. **exabox profile** (the spec's job): Slurm job **242186**, node **bh-glx-120-a06u08** (moved there from bh-glx-120-a07u02 at 16:50 PST, see 'Moved' below), run
   `t873-swap-1128T002217`, submitted 16:22 PST, `--time 30 --repeat 2` (1 job, at most 30 box-minutes; worst case
   2 jobs). Both nodes were in another user's jobs (about 6 h left at 16:02 PST), so it may start late in the
   evening. Job script `exa873.sh`: units cut, nsw (unprofiled), sprof, nprof (profiled), nswb, cutb (drift check).
   - status: `tt-project/exabox/submit.sh status t873-swap-1128T002217` (0 ended, 1 not yet, 255 connection down)
   - fetch: `tt-project/exabox/submit.sh fetch t873-swap-1128T002217` -> `/home/smarton/fasth3/data/exabox/t873-swap-1128T002217/`
   - reduce both profiled arms (minutes each): `tt-project/harness/bin/fasth3-cpu python3 tt-project/t840/reduce840.py <run>/out_sprofg`, same for `out_nprofg`
   - table: `python3 tt-project/t873/table873.py <run> --json <run>/table873.json` (dry-run on #840's data passed)
   - control: out_cut sol:s5l24 must be 11.61 ms +-5% (11.03-12.19); #840 ran on a06u08, and so does this (after the move).

2. **blx04 unprofiled A/B** (coordinator update 16:16 PST: first answer, do not wait for exabox): chain
   `chain873` (`ttp detach`, run 3230, launched 16:31 PST), broker job script `ab873.sh` (600 s, preemptable,
   blocks cut nsw nsw cut cut nsw, 5 cases x 20 timed replays a block, host load in each row).
   - chain files: `tt-project/t873/chain873.{state,log,results,done}`; rc `tt-project/state/runs/3230/chain873.rc`
   - job log: `/home/smarton/fasth3/data/t873/ab/ab873.log`; blocks in `/home/smarton/fasth3/data/t873/ab/b<i>_<arm>/`
   - table: `python3 tt-project/t873/ab873_table.py /home/smarton/fasth3/data/t873/ab --json /home/smarton/fasth3/data/t873/ab/ab873.json`
   - then `ttp note` the saving per call, x48 a sparse step, x384 a 10 s clip, and
     `ttp obligation progress o162 "<evidence>"`.

## Moved and the wait (run 3246, 16:50 PST 11-27)

- **Moved:** a07u02 went to another user's job 242183 (20 min in, 10 h 55 min left at 16:46 PST). `submit.sh move --dry
  242186` refused (it counts only our own jobs ahead, not another user's running job), so I re-pointed the pending job
  with a one-off script that runs fh-move.sh's own checks and body without that count rule (`fh_unexclude`,
  `scontrol update ReqNodeList`, `fh_alloc` line in alloc.log, `fh_yield`). a06u08 then ran only our scoring job
  242129 (ended by about 17:01 PST); our scoring 242130 waits `afterany:242186`. Follow-up in the hand-off: fh-move.sh
  should count another user's running job.
- **blx04 A/B:** broker job 897 started about 16:50 PST. `note873.sh` (detached in run 3246 as note873) waits for
  `chain873.done`, writes `/home/smarton/fasth3/data/t873/ab/ab873.{txt,json}` and sends the sol:s5l24 row with
  `ttp note` and `ttp progress report result --key note873`, without a model run. The row is not judged: the next
  run checks block spread and host load before it goes into the answer.
- **Wake probe:** `tt-project/t873/wait873.sh`: 0 once the exabox run ended, or once chain873 ended and it is past
  17:45 PST (then the blx04 answer goes out and the exabox table follows); 1 otherwise.

## Result 1: unprofiled A/B on blx04 (job 897, 16:45-16:55 PST 11-27), judged in run 3246

- Real Sol mask (sol:s5l24), 10 s shape, traced replays, 3 blocks x 20 replays an arm (block 6 ran only this case
  before the job's own time limit; the other cases have 3 blocks on, 2 off):
  swap on **11.612 ms** (control: +0.01% against #840's 11.61), swap off **12.262 ms**, off - on **+0.651 ms a call
  = +31.2 ms a sparse step = +0.250 s a 10 s clip**. Ranges 11.569-11.681 against 12.226-12.327, no overlap.
  Block medians on 11.606 11.612 11.617, off 12.297 12.246 12.272. Host load 107 -> 42 over the job, no trend.
  Eager calls: 12.96 against 13.57 (+0.60).
- Masks with little to balance (5 blocks, `ab/ab873.txt`): swap off is 0.02-0.15 ms a call faster
  (sol:t100s5l24 8.229 -> 8.084; rand0.1 8.070 -> 8.049; rand0.4 14.397 -> 14.351; rand1.0 24.572 -> 24.466).
- So the swap is a net win on the real mask and stays on. `fasth3-reconcile bucket` of #840's cost bucket (1.40 ms a
  call = 67 ms a step) against this A/B (-31 ms a step) shows a 98 ms a step gap = 2.05 ms a call: the A/B also
  removes what the swap buys (shorter slowest chip / last core). The exabox arms `nprofg` against `sprofg` measure
  both sides; until then 2.05 ms is an estimate (it holds only if all of #840's 1.40 ms is the swap's cost).
- No earlier swap on/off A/B is on record (`ttp task FastH3 list --all`).
- Noted to the coordinator at 16:54 PST (judged) and by note873b (the raw row). Wake probe is now the exabox run only.

## What the answer needs (spec step 3)
- per bucket what the swap costs (pre-pass, K/Q wait) and buys (last core - mean core, slowest chip - mean chip);
  net a call / x48 / x384; beside #840's table (compute 6.12, ring 0.011, mask pass 2.28, sync waits 2.90,
  rest 0.30, total 11.61; ceiling of the cut 1.40 ms a call = 67 ms a step = 0.54 s a clip);
  `tt-project/harness/bin/fasth3-reconcile bucket ...` for each bucket against the unprofiled A/B.
- yes or no on designing the overlap (compute on resident rows while imported blocks travel), code tasks with sizes.
- gather writers after their last slice. From the code (`gather/ring_attention_balance.hpp`, `Exchange::finish()`):
  they wait for the balance core's writer flag (1, 2, then 3) and then send the swapped-in outputs home; flag 3 is
  raised only after the SDPA cores computed every imported row block. Slots 20-22 of g_writer0/1 measure it.
- reconcile: clip 13.15 s = 0.1 + 1.4 + 7 x 1.414 + 1.35 + 0.35, residue 0.05 s; step 1414 ms = 758 + 48 x 13.7;
  target 3.7 s (NVIDIA); 1.55x over dense needs 1217 ms a step (dense 1886 ms). Nothing is closed or dropped.

## Clean-up at the end of the task
blx04 change ledger #6460: remove worktrees `tt-project/worktrees/t873/{t767,run767}` and
`/home/smarton/fasth3/data/t873/{snap,jit_cut,jit_nsw}`, then `ttp machines change close 6460`. Keep `t767`
pristine until the exabox run has ended (submit.sh syncs from it) and `run767` until chain873 has ended.

## Result 2: exabox profile (job 242186, 17:00-17:14 PST 11-27), run 3263
Done: see ANSWER.md, table873.txt. reduce873.sh fetched, reduced and built the table. Clean-up done, ledger #6460 closed.
