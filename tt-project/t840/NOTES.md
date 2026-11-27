# Task #840 notes (sparse ring attention call: device profile, then sizing)

State 09:55 PST 2026-11-27.

- Exabox run `t840-prof-1127T171601`: Slurm job 241681 on bh-glx-120-a06u08, started about 09:42 PST, 30 min limit,
  `--repeat 2` (exa840.sh exits 75 while units are pending). Status: `tt-project/exabox/submit.sh status t840-prof-1127T171601`;
  fetch: `tt-project/exabox/submit.sh fetch t840-prof-1127T171601` (to /home/smarton/fasth3/data/exabox/t840-prof-1127T171601).
- Units of exa840.sh: rt (ltx-rt op, unprofiled), prof (ltx-rt op with marks, gather kernels marked too), cut (row-max cut
  43c58ec30684, unprofiled), base, mprof. Out dirs out_<unit>, each with results.jsonl; profile arms also prof_order.jsonl
  and profile_log_device.*.csv.gz.
- Reduce a profile arm: `python3 tt-project/t840/reduce840.py <out dir>` -> reduced.json; look: `peek840.py`; table: `table840.py`.
- First cut from #767's blx04 profile 4 (reduced to /home/smarton/fasth3/data/t840/blx04_p9600/reduced.json): at Sol 21% kept
  the SDPA reader waits 0.011 ms a call for the ring: the ring K/V transfer is not the floor at 21% kept.
- Sizing (size840.py, /home/smarton/fasth3/data/t840/size/size_tau1.json, 10 served-recipe masks): a sparse ring could leave
  out 13.9% of ring link bytes at 64-token blocks, 9.2% at 256-token pieces, 0% at whole shards; the head-parallel exchange
  can leave out nothing (0.09% of a head's K blocks are kept by no query).
- Next: read the exabox results, run reduce840.py + table840.py, post the breakdown by `ttp note`, receipts for o93
  milestones k1160-breakdown and k1160-sizing, result.json.
- My two detached worktrees /home/smarton/fasth3/data/t840/wt/{t767,t764tip}: remove with `git worktree remove` when done.
