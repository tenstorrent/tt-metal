# task 1388 notes (times PST) - checkpoint of run 5053, 03:35 12-06

Order in force: coordinator update of 03:16 12-06: h3c (3 Euler forwards, nodes 0 8 24 32) on 10 seeds against
RULE-H3C10.txt; decision in advance: all lines but (iii) held -> offered to sulphur with the (iii) numbers; a miss on
(i) (ii) (iv) (v) (vi) -> rows posted, no offer, hand off. Stop: $30 more from 03:20 (run spend was $15 then).

## Done
- Code LANDED 12-05: 8f7435b42188 on origin/ltx-rt. All earlier arms closed; h3t withdrawn (note 47f93e3d271df76e).
- RULE-H3C10.txt (/home/smarton/fasth3/private/blur-olderos/): sha256 755488ea...41b2 at 03:18, db56b4b0...d519 after
  the dated addition of 03:23 (h3c s42-44 of job 245 reused by hash; seconds from different jobs). Both posted.
- Root commit e842bafc36f4: arm h3co in drive_t1388.py and measure1388.py, seam1388.py takes SEAM_A/SEAM_B,
  post1388h3c.sh, vbh3c1388.sh. `tp-commit --check` clean.

## Offer-case commit, prepared and NOT committed (push only if h3c holds all lines but (iii))
Land worktree tt-project/worktrees/t1388-land (branch ...-land, on origin/ltx-rt 4179135b06b9), uncommitted:
- policy.py: `PDD_STEP_NODES = {EROS_MAX_BETA7_FIX1: {3: (0, 8, 24, 32)}}` + `pdd_step_nodes(weights, forwards)`.
  Its comment still holds the word ROWS_PLACEHOLDER: replace it with the 10-seed rows sentence before committing.
- pipeline_minimax_h3.py `_build_schedulers`: `listed = pdd_step_nodes(self._lowres_weights(), n - 1)`; import added.
- test_lowres_steps_minimax_h3.py: test_old_eros_at_three_forwards_keeps_the_first_and_last_step_of_its_trained_four
  (failed 0 10 21 32 != 0 8 24 32 without the lookup: runs/5053/out/clip-2.log; passes with it: clip-4.log).
- CPU tests need the ltx-rt build: B=tt-project/worktrees/t1140-land; env TT_METAL_HOME=$B
  PYTHONPATH=<land>:$B/ttnn:$B/tools, root python_env's python -m pytest -q -p no:cacheprovider <files>.
  Both files (lowres_steps, policy) run detached as cpu1388land (runs/5053/cpu1388land.rc, .log).
- No-offer case: in the land worktree only, `git checkout -- <the three files>`.

## Running (detached; rc files in tt-project/state/runs/5053/)
- chain c1388h3c -> blx04 job 263 (03:24; 600 s preemptable; MAXJOBS 1): h3c s45-51, optional h3co s45-51.
- post1388h3c: waits for tt-project/t1388/c1388h3c.done, keeps the 3-seed h3c files as *-3seeds, runs the h3c pass on
  42-51 and the h3co pass, SEAM-h3co.txt, bgstab h3co against h3c; ends with twopass/log/post-h3c.done.
- vbh3c1388: waits for post-h3c.done, then dynamic_degree of h3c s45-51 (lists of 3; marker log/vb-h3cdd.done).
- vbten1388 (runs/5033): dynamic_degree of sv/h3t s45-51, h3c s42-44.

## Next (on the wake; capped reads only). G=/home/smarton/fasth3/private/blur-olderos/twopass
1. `tail -2 tt-project/t1388/c1388h3c.results`; `tail -30 tt-project/state/runs/5053/post1388h3c.log | cut -c1-250`.
   A failed job: last 20 log lines and first error line before any cause.
2. Hashes: records /home/smarton/fasth3/data/t1388/out/q7a/q7a-ex4fl-10-h3c-s4[5-9],s5[01].json noise and weights
   equal svr's of the same seed; h3co's latent equals h3c's.
3. `grep -n -E '^\(|six|misses|pose' $G/TABLE-h3c.txt | cut -c1-240 | head -60`; per-seed rows from verdict-h3c.json
   (keys six, b, a1, a2, c1, c2, f, d, e1_as8, seconds, i, bgstab). The table's verdict lines are RULE-2P's; compute
   RULE-H3C10's (i) count with a visible step against served's count, (iv) mean <= 1.03 and no seed over 1.05,
   (iii) at most 3 of 10, (ii) each <= 1.03, (v) under 8.0, (vi) fur within 0.3 at 8, 24, 120.
4. Look at the sheets ($G/first/) of every seed over the pose line in either arm plus two others; rewrite
   $G/look-h3c.json; rerun: `T1388_ARM=h3c T1388_SEEDS="42 .. 51" T1388_SEC_SEEDS="45 .. 51" T1388_SVR_SEEDS="45 .. 51"
   T1388_JOB="blx04 job 263" tt-project/harness/bin/fasth3-cpu python -I tt-project/t1388/measure1388.py table`.
5. Post `ROWS olderos-h3c-10seeds`: six lines, as-served beside raw, Console's fur row 2.39 / 2.45 / 2.31, reconcile
   line, gap line against 8.0 s, h3co's seam row and seconds.
6. Motion: `grep -h '^VB ' $G/vb/q7a-ex4fl-10-<arm>-s<seed>-raw.dd*.log | cut -c1-200`; `ROWS olderos-h3t-motion`
   (10 seeds) and `ROWS olderos-h3c-motion` (line: not lower than served's by more than 0.10).
7. Offer case: `ttp note --reply 0621b12c0013ccf3` (per-seed rows, how to request; [Authored by AI]); the tree has no
   per-request node key (check comfy_h3.pdd_plan): one small commit on a branch from origin/ltx-rt making 0 8 24 32
   the grid of old Eros's 3-forward request on the q7a file only, CPU test failing on the base, size check,
   `ttp checks --target origin/ltx-rt`, `ttp push`; overlap cell (10, 1344, 768, 3) in policy.py if the seam row holds.
   Notes `landed: <sha> <link> <what>`, `ROWS sulphur-note olderos-h3c-10seeds`. Worktree back on the task branch.
8. Final hand-off: scratch/MESSAGE-final.md reworked into `message`; cells per scratch/handoff1388.py; receipts.
