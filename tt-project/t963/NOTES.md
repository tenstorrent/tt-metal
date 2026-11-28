# Task 963: HyperFlow 10 s image VBench, read and apply the rule

State at 11:08 PST 11-28 (run 3517):
- Run 3380's vb908 ended rc 0, vb908img rc 1: the scoring environment was deleted under it at 07:08 PST. First error
  line: `taskset: failed to execute /home/smarton/fasth3/data/t707/vbench_env/bin/python.fasth3-score: No such file
  or directory`. Lost rows: f243img_fl2v_s3_hf3, _s4_hf3, _s5_hf3. The other 9 of the cell's 12 rows are in.
- Rerun of only those 3 (coordinator update 08:25 PST): detached job vb963 of run 3517,
  `fasth3-score --exabox --list tt-project/t908/vb908-img.list` (rows with a `VB ` line are skipped). It submitted
  exabox Slurm job 243213 on bh-glx-120-a06u08 at about 11:04 PST, limit 21 min. Log and rc:
  tt-project/state/runs/3517/vb963.log, vb963.rc.
- 3 full seeds so far, hf3 minus dense: imaging quality -0.0009, -0.0042, -0.0066 (dense range over 6 seeds
  0.0079); subject -0.0023, -0.0008, -0.0018 (0.0059); background +0.0053, +0.0007, +0.0008 (0.0062); motion
  -0.0004, -0.0003, -0.0005 (0.0009). No trip so far.
- The sheet's headline now says what landed: c33580b7301 (text and image up to 6 s), c4776d4f357 (text up to 10 s).
  So hf-10s-image is dense by default today and hf-6s-image is on.

Next step, once `ttp detach --check tt-project/state/runs/3517/vb963.rc` stops answering 1:
`python3 tt-project/t963/apply963.py --finish` (the hand-off's on_pass_cmd).
- Exit 0: no trip. Rows are on both pages, the tracked page is committed, sulphur is told once, hand-off written.
- Exit 1: a row is still missing. Quote the last 20 lines and first error line of its log
  (/home/smarton/fasth3/data/t908/vb/<tag>.log), then start the same list again through fasth3-score, detached.
- Exit 2: a score trips (the lines are on stderr). The 10 s image cell is off already, so it needs no commit: put
  the table on both pages with the trip named (apply963.py's block, reworded) and report it with the sheet path.
  Only if the tripped score is imaging_quality does hf-6s-image go off too (the page's rule of 01:10 PST): its own
  commit on this task's branch from origin/ltx-rt (models/tt_dit/pipelines/minimax_h3/policy.py: HyperFlow's image
  limit under 6 s, text limits kept through SOL_DEFAULT_ON_TEXT), host tests by exact id in
  models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py, handed to review, not pushed. Tell sulphur
  which cell goes off and why (`ttp note --to sulphur`, re its note c810f8902aac4bc8).
