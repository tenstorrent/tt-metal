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

1. **exabox profile** (the spec's job): Slurm job **242186**, node **bh-glx-120-a07u02**, run
   `t873-swap-1128T002217`, submitted 16:22 PST, `--time 30 --repeat 2` (1 job, at most 30 box-minutes; worst case
   2 jobs). Both nodes were in another user's jobs (about 6 h left at 16:02 PST), so it may start late in the
   evening. Job script `exa873.sh`: units cut, nsw (unprofiled), sprof, nprof (profiled), nswb, cutb (drift check).
   - status: `tt-project/exabox/submit.sh status t873-swap-1128T002217` (0 ended, 1 not yet, 255 connection down)
   - fetch: `tt-project/exabox/submit.sh fetch t873-swap-1128T002217` -> `/home/smarton/fasth3/data/exabox/t873-swap-1128T002217/`
   - reduce both profiled arms (minutes each): `tt-project/harness/bin/fasth3-cpu python3 tt-project/t840/reduce840.py <run>/out_sprofg`, same for `out_nprofg`
   - table: `python3 tt-project/t873/table873.py <run> --json <run>/table873.json` (dry-run on #840's data passed)
   - control: out_cut sol:s5l24 must be 11.61 ms +-5% (11.03-12.19); #840 ran on a06u08, this on a07u02.

2. **blx04 unprofiled A/B** (coordinator update 16:16 PST: first answer, do not wait for exabox): chain
   `chain873` (`ttp detach`, run 3230, launched 16:31 PST), broker job script `ab873.sh` (600 s, preemptable,
   blocks cut nsw nsw cut cut nsw, 5 cases x 20 timed replays a block, host load in each row).
   - chain files: `tt-project/t873/chain873.{state,log,results,done}`; rc `tt-project/state/runs/3230/chain873.rc`
   - job log: `/home/smarton/fasth3/data/t873/ab/ab873.log`; blocks in `/home/smarton/fasth3/data/t873/ab/b<i>_<arm>/`
   - table: `python3 tt-project/t873/ab873_table.py /home/smarton/fasth3/data/t873/ab --json /home/smarton/fasth3/data/t873/ab/ab873.json`
   - then `ttp note` the saving per call, x48 a sparse step, x384 a 10 s clip, and
     `ttp obligation progress o162 "<evidence>"`.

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
