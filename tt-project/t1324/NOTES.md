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

## Run 4823, later (about 06:00 PST 12-05)

- Chain `b` launched detached (`chain1324b`, rc file `state/runs/4823/chain1324b.rc`): label `v1t`, `plan-b.txt`
  (S-E, S-L, F-E, F-L; a warm-up clip then seeds 42-51 per arm), up to 3 resumable jobs, behind job 738 and
  task 1321's job 739 in the queue. Its log is `t1324/b.log`, the post step's `t1324/b.post.log`.
- `measure1324.py post` now drops a warm-up render's whole frame dump (commit 89a9ca407d94); the record stays.
- The scratch folder `/home/smarton/fasth3/data/t1324/tmp/test1316` (the measure check on task 1316's two
  seed-44 clips, links only) is removed.
- Job count: job 1 (738) + chain b (at most 3) = at most 4; job 5 (`plan-c.txt`, M-E) only on SMALL DUCKS MORE:
  `ttp detach --idle-ok "waits on the blx04 broker" chain1324c -- bash t1324/chain1324.sh c v1t "$(cat t1324/plan-c.txt)" - 1`.
- Next wake: 1. `t1324/a.log` tail, `t1324/a.post.log`, then `/home/smarton/fasth3/private/head-dip-rate/table.txt`:
  post the `ROWS:` note with the stream pair (per seed, which arm ducks on more seeds, PASS or MISS, seconds
  with parts and the gap to 8.0 s). 2. After chain b: `table`, part 3's verdict, then job 5 or the hand-off.

## Run 4830 (12-05, 05:59-06:20 PST)
- Update of 05:40 PST acted on: RULE-RATE.txt lines A7 (detail rows at MARGIN=16 with each tool's sha256; the
  line is TT Console LightX2V's 1.25 / 1.37 / 1.27 at frames 8 / 24 / 120) and A8 (the stream pair's per-seed
  head row first, as a `HEAD10:` note), appended before any clip was rendered or opened; rule sha256 now starts
  `40f108dfa9f415957ef2` (dated line in RULE-RATE.sha256). `post1324.sh` sends the HEAD10 note by itself when
  both stream arms have 10 rows (commit 86997ceaf28c; markers `t1324/head10-note.sent`, `t1324/rows-note.sent`).
- Job 738 (chain a, stream pair) ran 06:01-06:07 PST: exit 0, 389.6 s, log
  `/var/log/tt-device-broker/2026-12-05_134610_738.log`. Kept under label `srv`: SRV `f4-eu` 10 seeds,
  3+1 Euler `f3r1-2e` 10 seeds + warm-up, optional arm `f3r1-2p` 10 seeds.
- Chain a's post step runs through fasth3-cpu at about 69 s a clip, in name order: `f3r1-2e`, `f3r1-2p`, then
  `f4-eu`. At 06:15 PST 7 rows of 3+1 Euler were written; both arms complete at about 06:45 PST. Rows read so
  far by the worker: one (3+1 seed 45: D 10, a duck). No verdict yet.
- Job 740 (chain b) waits in the broker's line behind task 1321's job 739 (ours) and tt-project-dev's 741 is
  behind it. Chain pids: a 1148952, b 1568451.
- Next wake (probe: chain1324a.rc of run 4823): 1. `tail -n 5 t1324/a.post.log`; 2. read only the STREAM PAIR
  and SECONDS PER CLIP sections of `/home/smarton/fasth3/private/head-dip-rate/table.txt`
  (`awk '/^STREAM PAIR/{p=1} /^D PER SEED/{p=0} p' | cut -c1-200 | head -n 60`); judge by RULE-RATE part 4;
  3. check the two markers; send HEAD10 / ROWS by hand if one is missing; `ttp obligation progress o497`;
  4. then wait on `state/runs/4823/chain1324b.rc`; after it: `measure1324.py table`, part 3's verdict, job 5
  only on SMALL DUCKS MORE (command above), else `mid-euler-10` goes in `cells_unrunnable`.
- Cap every read (update of 05:40 PST): `head -n 40`, `cut -c1-200`; never print table.txt or a log whole.
