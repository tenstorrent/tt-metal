# t912 notes (K/Q wait split; profiling only, no_push)

- Marks: worktree `tt-project/worktrees/t912`, branch `ttp/t912-continue-per-step-marks-for-the-k-q-wait`, head
  c076546c5a2 (on ab241af9c05). Slot 20 = whole K/Q wait (as before). Slots 50-55 = step class x wait: 50 the first
  step of the call's first ring iteration, 52 the first step of a later ring iteration, 54 every other step; +0 K
  wait, +1 Q wait. The scratch reserve is not a part: `reserve_back` runs on the PACK thread only
  (`tt_metal/hw/inc/api/dataflow/circular_buffer.h:31-37`), the marks on UNPACK, so slot 20 never held it.
- Pack: `tt-project/t912/mkpack912.sh` -> `/home/smarton/fasth3/data/t912/kern891.tgz` (t891's pack +
  `marks912.diff` on rtprofb, rtprofb2, mprofb).
- Job: Slurm 242395 on bh-glx-120-a06u08, queued and started 19:14 PST 11-27, 15 min limit, run
  `t912-kqsplit-1128T031348`; `exa891.sh` with `T891_CASES=sparse:sol:s5l24,sparse:rand0.4,kept:diag`, units
  rtprof mprof rt base. Status: `tt-project/exabox/submit.sh status t912-kqsplit-1128T031348` (0 ended, 1 running).
- Running detached since 19:18 PST 11-27 (run folder 3301, `wait912.rc`): `tt-project/t912/wait912.sh
  t912-kqsplit-1128T031348` reads the status once a minute and then runs `finish912.sh` (fetch, `balance.txt`,
  `table.txt`, `kq.txt` per profiled arm under `/home/smarton/fasth3/data/exabox/t912-kqsplit-1128T031348/out_*`).
  If that run folder is gone, rerun it the same way: `ttp detach --step none --idle-ok "waits on an exabox Slurm
  job" wait912 -- tt-project/t912/wait912.sh t912-kqsplit-1128T031348` (safe to rerun).
- Then: read `out_rtprofb/kq.txt`, `out_mprofb/kq.txt`, `out_*/table.txt` and the unprofiled rows it prints, and
  write `tt-project/t912/ANSWER.md` beside t873's and t891's tables (parts per step class and wait, producers and
  consumers; the cut for each part with seconds a clip or none; ab-check, gap and reconcile lines; the job record).
- Checks: `ttp checks --target origin/ltx-rt` passed 4 of 4 on c076546c5a2; `ttp slop` rc 0; the review's one
  block finding is fixed (its recheck: ship).
- Before the hand-off: `git worktree remove` of `/home/smarton/fasth3/data/t912/wt/t767` and `.../t764tip`.
- A first submit (detached job submit912) was stopped by me before it queued anything: the review found the
  reserve mark could only read zero. Nothing ran from it.
