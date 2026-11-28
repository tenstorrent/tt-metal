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

## 2026-11-27 17:45 PST (run 3266): ltx-rt moved, head re-picked, rerun and gate launched

- blx04 job 905 (head 676427bc1ade on 98bac7b10f3, submitted 17:04, ended 17:17 PST, exit 0), warm seeds 1 and 2,
  steady = steps 2-8, 10 s 243 frames 8 steps 1344x768 t2v, bucketed:
  | arm | ms a steady step s1 / s2 / mean | denoise s | whole clip s | VAE s |
  | off | 1856.0 / 1859.0 / 1857.5 | 14.927 / 14.960 | 16.515 / 16.549 | 1.302 / 1.302 |
  | mid (LoFi on, pins off) | 1811.3 / 1812.1 / 1811.7 | 14.567 / 14.580 | 16.178 / 16.208 | 1.301 / 1.303 |
  | default | 1723.7 / 1729.8 / 1726.7 | 13.867 / 13.909 | 15.446 / 16.214 | 1.299 / 2.015 |
  Gains: LoFi alone 45.8 ms a step, pins on top 85.0, both 130.8 (1.076x): the stop condition passes. Seed 2's
  default clip has a 2.0 s VAE (host join stall, task #864's subject). Reconcile (default s1): steps 13.854 s in a
  13.867 s denoise; encoder 0.191 + denoise 13.867 + audio 0.056 + VAE 1.299 = 15.413 s of a 15.446 s clip.
  Switches took effect in every arm (arm_*.json, distinct 1). Look at the frames: clean (tt-project/t857/look857.txt).
- origin/ltx-rt moved during the job to d7b4928b5ca (task #865: adaln_schedule, transformer, pipeline and a test,
  Python only). Spec step 7: the move touches models/tt_dit, so the one job is rerun on the new head.
- Re-picked, code only: branch `ttp/t857-land` = d7b4928b5ca + 048cb852138 (stage 1) + 006e48b30d3 (stage 2); the
  same patch-id as 98bac7b10f3..676427bc1ad. THE WORKTREE IS CHECKED OUT ON `ttp/t857-land`. This file is committed
  on the notes branch without a checkout: read it with `git show <notes branch>:NOTES.md`, and do not switch the
  worktree while the gate or a push runs. The build stands (no C++ changed; snap857.sh checks it).
- On 006e48b30d3: the two test files, 23 passed. `ttp checks --detach` runs in run 3266 (the gate reads its result).
- Snapshot `land2` = 006e48b30d3. `chain857b` (detached, run 3266) submits the land2 job; output in
  /home/smarton/fasth3/data/t857/out_land2/. At 17:41 PST the broker had sulphur's job 910 running and three FastH3
  jobs queued (911-913), so the submit is refused until they end.
- `gate857` (detached, run 3266; tt-project/t857/gate857.sh and gate857.py) waits for the chain, then pushes with
  `ttp push --detach` only when: chain 0 and complete; switches and at least 38 ms a step per stage; the default
  seed-0 clip is job 905's (every frame at least 35 dB); checks passed; worktree at the head; ltx-rt still
  d7b4928b5ca. It writes tt-project/t857/gate857.verdict (last line PUSHED, REBASED, NOPUSH or PUSHFAIL),
  gate857.table.json and push.marker, and on PUSHED records `ttp task FastH3 superseded 769 <head>` (superseded.done).

Next wake (reads results, judges):
- PUSHED: confirm with `git ls-remote origin refs/heads/ltx-rt`; arm table from gate857.table.json beside job 905's;
  `ttp note --to sulphur` (landed sha, defaults, three off switches, stage 1 only on the bucketed path, numbers;
  data, not an order; ends `[Authored by AI]`); `ttp obligation receipt o93`; landing.json and the sheet rebuild
  (`cd tt-project && harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python t857/sheet857.py`);
  tp-commit; final result.json with the `message` (answer first, PST, gap to 3.7 s, both stages also on for the
  4x32 quad, unmeasured).
- REBASED: the push landed rebased commits (`git log origin/ltx-rt --grep 'task #769'`); by step 7 judge the
  commits in between: none under models/tt_dit and no ttnn C++ -> the result stands; else rerun the one job on the
  landed head (snap857.sh <name> <sha>, chain857.sh <name>) and report.
- NOPUSH: act on the reason (a look at /home/smarton/fasth3/data/t857/look_land2/ against look905/; ltx-rt moved:
  re-pick, checks, rerun; checks failed: read state/runs/3266/checks.out).
- PUSHFAIL: read tt-project/state/pushes/<marker>.log; push by hand with `ttp push --detach` from the worktree.
