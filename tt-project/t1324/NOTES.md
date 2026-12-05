# Task 1324 notes (head dip rate)

Rule: /home/smarton/fasth3/private/head-dip-rate/RULE-RATE.txt (A1-A6). Result folder: the same folder
(`rows/`, `clips/`, `table.txt`, `table.json`, `index.html`). Data: /home/smarton/fasth3/data/t1324 (machine change 7374).

## Run 4823 (12-05)
- Job 1 = chain `a` (label srv, stream pair): `bash t1324/chain1324.sh a srv "$(cat t1324/plan-a.txt)" "$(cat t1324/opt-a.txt)"`,
  detached as `chain1324a` (rc file state/runs/4823/chain1324a.rc). blx04 job 738 submitted 05:46 PST 12-05.
  After the job the chain runs `post1324.sh srv` (export, trim to frames 0-12, rows, table, page) through fasth3-cpu;
  its last line is in `t1324/a.post.log`, the chain's in `t1324/a.log`.
- Measure script checked on task 1316's two seed-44 clips: 3+1 LCM T 21.0 px, served 14.9 px (task 1316's own numbers).
- Jobs 2-4 = chain `b` (label v1t, start-picture arms S-E, S-L, F-E, F-L; plan-b.txt, 44 clips, up to 3 resumable jobs):
  `T1324_NEWG=... bash t1324/chain1324.sh b v1t "$(cat t1324/plan-b.txt)" - 3`. Driver drive_t1324p.py (task 1317's + arms
  lc, me, ml); host checks passed (plan check; collect-only: 1 test collected, /tmp/t1324-collect-p.log).
- Job 5 = M-E (plan-c.txt, 1120x640) only when part 3 reads SMALL DUCKS MORE. Cap: 5 jobs.
- Row (c), code part: `_lowres_stage` at scale 5/6 of latent 48x84 gives 40x70: on the patch grid, and `chip_shapes`
  raises nothing for it (48 rows split over 4 or 8 mesh rows), so a two-pass request at 5/6 would run with the learned
  upscaler by the code; not run on the device.

## Next step
1. When `chain1324a.rc` exists: read `t1324/a.log` tail, `t1324/a.post.log`, then `table.txt`; post the `ROWS:` note
   (stream pair per seed, which arm ducks on more seeds, PASS/MISS, seconds with parts and the gap to 8.0 s).
2. Launch chain `b` (above) detached with `--idle-ok "waits on the blx04 broker"`; LINE note is the chain's.
3. After chain b: `python -I measure1324.py table`; stop condition (ALIKE: no candidate); else chain c with plan-c.txt.
