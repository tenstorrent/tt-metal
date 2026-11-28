# t857: land #769's matmul gains on ltx-rt (notes; never on the push branch)

Times are PST (America/Los_Angeles).

## State (written about 17:00 PST 2026-11-27, run 3239)

- Landing head (code only): **676427bc1ade** = origin/ltx-rt 98bac7b10f3e + 2 commits
  (5db65d764fa stage 1 BALANCED pins, 676427bc1ad stage 2 LoFi default). Tree 2112de08aef2 equals the tree of
  the ten history-order picks that re-review #859 accepted (code head 9946d9659952). fbdc36cd1a9f not taken.
- CPU tests (two files by path): 23 passed on the head; 17 of them fail on the base 98bac7b10f3e.
- `ttp checks` on 676427bc1ade: 4 checks passed (state/runs/3239/checks.out, rc 0). `ttp slop`: no finding.
- Ponytail lane (opus, fresh context): no block findings. Carry into the hand-off: stage 1 acts only on the
  bucketed path (MINIMAX_H3_DYNAMIC_LENGTH=0); both stages are also on for the 4x32 quad, unmeasured there.
- Sheet: /home/smarton/fasth3/private/matmul-sheet/index.html (from #769's renders, with my look box).
  Rebuild with the landing table: write tt-project/t857/landing.json (keys where, head, rows, note, arms), then
  `cd tt-project && harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python t857/sheet857.py`.

## Build

- `ttp detach build857` runs tt-project/t857/build857.sh (CPUs 48-63, nice 19, ccache).
  Log state/runs/3239/build857.log, rc state/runs/3239/build857.rc, marker t857/build857.done, built commit
  t857/COMMIT.build.

## Device check (blx04 broker, one job at a time, preemptable, 600 s)

- Snapshot: `bash tt-project/t857/snap857.sh land 676427bc1ad` -> /home/smarton/fasth3/data/t857/snap/land.
- Chain: `ttp detach chain857 --idle-ok "waits on the blx04 broker" -- bash
  /home/smarton/fasth3/tt-metal/tt-project/t857/chain857.sh land` (state t857/chain857.state, log
  t857/chain857.log, results t857/chain857.results, done marker t857/chain857.done, safety stop
  t857/chain857.safety_stop). Job script t857/run857.sh, driver t857/test_t857_batch.py.
- Own kernel cache /home/smarton/fasth3/data/t857/jit (cold: cached kernels of t769 name t769's tree and 19
  kernel C++ files differ). The first job may only build the pipeline and compile; the chain resubmits and
  the driver resumes.
- Output: /home/smarton/fasth3/data/t857/out_land/ (gen_<arm>_t2v_ex1_s<seed>_f243.json with wall_s, steps,
  sections, cold, load1, mem; arm_<arm>.json; mp4 of seed 0 per arm; run.log; complete).
- Arms: default (nothing set), mid (MINIMAX_H3_AGMM_MODE=accurate), off (accurate + FF up and to_qkv hifi2).
  Order: default s0, off s0 (cold, saved), default s1, off s1 (warm), mid s0 (cold, saved), mid s1, then s2.

## Judging and landing (next run, standard tier)

1. Read out_land/gen_*.json: per arm, ms a step over the steady steps of warm clips (step 1 minus a steady
   step = set-up, apart), whole-clip wall; reconcile step x 8 + set-up + other stages = wall, residue named.
   Check arm_<arm>.json shows the switches took (default: balanced pins + LoFi; off: table + HiFi2).
2. Look at frames of the default seed-0 clip beside off (artifacts or tile seams fail).
3. Stop condition: a gain under 38 ms a step for a stage (under 76 for both when only default and off ran), or
   a visible artifact: do not push; hand off with numbers and frames.
4. Else: `git branch ttp/t857-land 676427bc1ad` style code-only head, `ttp push --detach` (fast-forward only).
   If origin/ltx-rt moved: the result stands when the move touches nothing under models/tt_dit/ and no ttnn C++
   the pipeline uses; else rerun the one job on the new head.
5. After the push: `ttp task FastH3 superseded 769 <landed sha>`; `ttp note --to sulphur` (landed sha, what is
   on by default, the three off switches, stage 1 needs the bucketed path, the measured numbers);
   `ttp obligation receipt o93`; landing.json + sheet rebuild; tp-commit the t857 files.

Expected (#769, exabox, t2v): 10 s 2115 -> 2023 -> 1942 ms a step, 18.79 -> 18.04 -> 17.40 s whole clip.
NVIDIA's 10 s clip: 3.7 s.

## 16:59 PST 11-27

- Build ended rc 0 (COMMIT.build 61b2f7bf804 = the notes commit; code equals 676427bc1ade). Snapshot `land` made
  (SNAP_HEAD 676427bc1ade). chain857 runs detached via tt-project/t857/go857.sh: log
  tt-project/state/runs/3239/chain857.log, rc tt-project/state/runs/3239/chain857.rc. First submit refused
  (another FastH3 job queued); it retries every 30 s.
- Update 16:59 PST: after the push record `ttp task FastH3 superseded 769 <landed sha>`; in the gap line give the
  landed device numbers beside the matmul row of /home/smarton/fasth3/private/gap-table/index.html (1.2-1.4 s a
  10 s clip at 8 forwards).
