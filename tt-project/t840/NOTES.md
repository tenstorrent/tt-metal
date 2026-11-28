# t840 notes

## Final state, 15:35 PST 11-27 (run 3206): done, nothing left to run

- Both exabox jobs ended (241681 09:42-10:09 PST, 241760 10:50-11:05 PST, bh-glx-120-a06u08); all units done except the
  gather-marks arm on the ltx-rt tip (`fail.arm.rtprofg`, cold start in job 241681; not rerun: main's gather marks answer it).
- Final call at 21.8% kept, unprofiled: main without the row-max cut (ce7d111b5cdd) 11.782 ms = compute 6.122 + ring
  0.011 + mask pass 2.282 + sync 2.898 + rest 0.469 (corrected 16:25 PST 11-27, review #868: the profiled arm was the
  base, not the cut head, which runs 11.608 ms and was not profiled); ltx-rt tip 13.212 = 7.558 + 0.002 + 2.338 + 2.924 + 0.390. A step has 50 sparse calls (400 a clip), not 48.
- The user's 11.7 ms is main's op. ltx-rt's kernels differ from main's only by #66705 (72f1222b6c4): 1.43 ms a call.
- `MESSAGE.md` is the final chat message (checked by one opus reader against the tables; its 9 findings are fixed).
- Tables: `out_mprofg/table.txt` (main), `out_rtprof/table.txt` (ltx-rt) under
  `/home/smarton/fasth3/data/exabox/t840-prof-1127T171601/`. `finish840.sh` is not needed again; its reduce of the
  110 MB mprofg CSV takes over 2 minutes: run it detached.
- Open: what the gather writers wait on after their last slice in the real-mask case; cuts B to F of MESSAGE.md
  section 4 are bucket sizes, not designs.

## Earlier state (history)

State 10:30 PST 2026-11-27. Hand-off `waiting` on exabox job 241760; the wake finishes the task.

## Done
- Exabox run `t840-prof-1127T171601`, job 241681 (bh-glx-120-a06u08, 09:42:50-10:09:03 PST, exit 75 by design: units
  left). Fetched to /home/smarton/fasth3/data/exabox/t840-prof-1127T171601/.
  - `out_cut/results.jsonl`: unprofiled, main with the row-max cut (d149eaae9a9c): Sol s5l24 11.608, dense 23.297,
    diag 7.187, rand0.1 8.078, rand0.4 14.374, rand1.0 24.175, Sol tau100 8.297 (traced op_ms).
  - `out_rt/results.jsonl`: unprofiled ltx-rt tip f5a3c0431f34, only gather 3.896 and dense 23.168 so far.
  - `out_rtprof/table.txt`: profile of the ltx-rt tip (SDPA marks, no gather marks), all 6 sparse cases; Sol 13.526
    profiled = compute 7.558 + ring 0.002 + mask pass 2.338 + sync 2.924 + rest 0.704. Posted by `ttp note` 10:12 PST.
- Finding: compute slot 21 (S1, first stage of a step) is 3.157 ms on ltx-rt against 1.803 on main (#767's blx04
  profile, /home/smarton/fasth3/data/t840/blx04_p9600/reduced.json), other slots equal within 0.08 ms; rand0.1 2.716
  against 1.332. `git diff origin/ltx-rt ce7d111b5cdd` on the kernels = main's 72f1222b6c4 "Faster pooled-entry bias"
  (#66705), which ltx-rt lacks. Unprofiled confirmation = the `rt` unit of job 241760.
- Sizing: `size840.py` -> /home/smarton/fasth3/data/t840/size/size_tau1.json (10 masks). Written up in MESSAGE.md.
- Draft of the final chat message: `tt-project/t840/MESSAGE.md`, with `@@NAME@@` markers for what job 241760 adds.

## Waiting on
- Repeat job 241760 (2 of 2), submitted 10:09:22 PST, queued on bh-glx-120-a06u08 behind 3 other FastH3 jobs. Units
  `rt` (6 unprofiled ltx-rt sparse rows), `base`, `mprof` (main's base kernels ce7d111b5cdd with the full marks, not the cut head: out_mprofg).
  Probe: `tt-project/exabox/submit.sh status t840-prof-1127T171601` (0 ended, 1 not yet, 255 connection down).
  Queue at 10:24 PST: 241722 runs on that node to about 10:39 PST, then our 241679, 241684, 241745, 241748 (limits
  30, 21, 25, 24 min) come first in submit order: start about 12:20 PST at their limits. `scontrol top` is refused
  (permission denied); a07u02's queue is as long and the rows must come from a06u08 (same node as job 241681).
  The wake also fires at 13:05 PST (epoch 1795813500) whatever the job's state: milestone k1160-sizing is due 13:30 PST.
- Receipts: k1160-breakdown filed 10:27 PST (profiled table; the unprofiled ltx-rt sparse row named as open).
  k1160-sizing: file at the final hand-off.
- Coordinator updates acked 10:27 PST; user order o157 (msg #1202, audio cells) touches no step of #840.

## On wake (in this order)
1. `tt-project/t840/finish840.sh` (fetch, reduce, tables). Read `out_rt` (is Sol on the ltx-rt tip about 11.7 or about
   13.2?), `out_base`, `out_mprofg/table.txt` (gather slots). If the job failed or never ran: quote its last 20 log
   lines and first error line; deliver with the data in hand and say what is missing. If it is still queued at the
   deadline wake, cancel it (`submit.sh cancel t840-prof-1127T171601`: it is ours) and deliver with the data in hand.
2. Fill the `@@...@@` markers in MESSAGE.md (RT_SOL, RT_LINE, RT_UNPROF, SCALE_LINE, MAIN_SPLIT, GATHER_LINE,
   RT_CONFIRM, RECONCILE_CALL, MORE_FILES, JOB2). Without the job's rows: RT_UNPROF "about 13.3 (estimate: the same
   marks cost 0.27 ms on main)"; MAIN_SPLIT from #767's blx04 profile: compute 6.11, ring 0.01, mask pass 2.28, sync
   waits 2.86, rest 0.73 = 11.99 profiled (11.72 unprofiled there, 11.61 here with the cut).
   Scaling rule (table840.py `scale()`): profiler cost = profiled - unprofiled, taken out of "loop code and clock
   reads" first, any remainder in proportion.
3. Receipts: `ttp obligation receipt o93 "<evidence>" --milestone k1160-breakdown` (due 12:30 PST) and
   `--milestone k1160-sizing` (due 13:30 PST). `ttp note` the job record (cluster, job, node, start, end, purpose).
4. One fresh opus subagent checks MESSAGE.md's arithmetic against table.txt and size_tau1.json (the branch itself
   has no code change of this task: `git diff 43c58ec30684..HEAD` is empty, so `ttp checks` has nothing new).
5. Remove my worktrees: `git worktree remove /home/smarton/fasth3/data/t840/wt/t767` and `.../wt/t764tip`.
6. Commit t840 files with tp-commit (explicit paths), `tp-commit --check`, write result.json: status done, `message`
   = MESSAGE.md, `no_push`, cells, followups (land #66705 on ltx-rt; exabox /data inodes; mask pass and waits).
