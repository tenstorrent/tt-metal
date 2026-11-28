# t871 notes (untracked: never commit this file on the task branch; copy kept in tt-project/t871/NOTES.md)

Task: land main's 72f1222b6c4 (#66705, faster pooled-entry bias) and #840's row-max cut on ltx-rt.

## State at hand-off 1 (16:45 PST 2026-11-27)

Branch `ttp/t871-land-main-s-66705-faster-pooled-entry-bi`, base origin/ltx-rt 98bac7b10f3:
- 3ddf0a0443e = cherry-pick -x of 72f1222b6c4
- ee405fbbaf9 = row-max cut + test_row_max_growth[pooled|kept_only] + CI_SUBSET entry (ref_min 0.995 is a guess
  until the device run shows the real PCC)

Local CPU build: tt-project/t871/build871.sh, detached as build871 (run 3232). Result in
tt-project/t871/build871.done (exit code) and tt-project/state/runs/3232/build871.log.

Exabox (submitted detached from run 3232, logs tt-project/state/runs/3232/sub871a.log and sub871b.log; the run
names are the `t871-op-<stamp>` and `t871-clip-<stamp>` in those logs):
- run A `t871-op-*` on bh-glx-120-a06u08, job script tt-project/t871/exa871.sh, up to 3 jobs x 30 min:
  units t1 (op ms a call, arms rt c1 c2), t2 (the same in the order c2 c1 rt), growth (test_row_max_growth on
  c1, c2 and the mutants nors, nor2, outputs saved), nightly (15 ids of ids871.txt on c2).
  Kernel arms come from /home/smarton/fasth3/data/t871/kern871.tgz (rt = 98bac7b10f3, c1 = 3ddf0a0443e,
  c2 = ee405fbbaf9, nors = c2 with the rescale never firing, nor2 = c2 without the second round).
  rt runs on tree t764tip's build (f5a3c0431f34, the tip's C++), the others on tree t871's build.
- run B `t871-clip-*` on bh-glx-120-a07u02, job script tt-project/t871/exa871clip.sh, up to 3 jobs x 30 min:
  phase warm (one clip an arm, compiles the after arm's kernels), phase timed (blocks before, after, before2 in
  timed.j<job>/, 4 timed clips each, 243 frames 1344x768 9 steps seed 0, H3_SOL_ATTN=1).
- Probe: tt-project/t871/wait871.sh (exit 0 once both ended).

## Next step (on wake)

1. `tt-project/exabox/submit.sh fetch <run>` for both (to /home/smarton/fasth3/data/exabox/<run>); read
   run.log, exa871.log / exa871clip.log, job-*.rc. Note each Slurm job (id, node, start, end PST, purpose).
2. Op rows: median op_ms of `9600/sparse:sol:s5l24` (and the other cases) per arm from out_<arm>_<pass>/results.jsonl,
   beside #840's 13.21 / 11.78 / 11.61 ms (same node). `fasth3-reconcile bucket` for the pair.
3. Growth: growth/growth.jsonl: c1 and c2 md5 equal per id = the cut changes no bit; pcc_ref sets the test's floor
   (change 0.995 if wrong: new commit, rerun growth); nors / nor2 md5 differ = the test reaches the rescale path.
4. Nightly: nightly/status.txt: 15 ids passed on c2.
5. Clip: timed.j*/<block>/batch-rows.jsonl: median ms_per_step and wall_s, before / after / before2; mp4 md5 before
   against after (equal = same clip; else PSNR/PCC through fasth3-cpu, VBench through fasth3-score, side by side).
   Reconcile: (rt - c2 ms a call) x 48 x steady steps against the measured clip change; gap to 1217 ms a sparse
   step and to NVIDIA's 3.7 s.
6. `ttp slop --diff 98bac7b10f3..HEAD`; `ttp checks --target origin/ltx-rt`; opus ponytail review of
   `git diff 98bac7b10f3..HEAD`; `tp-commit --check`; result.json with `message` = the before/after table.
   The review runs one standard e2e on the landing head, lands with `ttp push`, then records
   `ttp task FastH3 superseded 840 <landed sha>`.

Follow-up to file: prune exabox trees of finished tasks (/data inodes: about 469k free at 16:20 PST).
