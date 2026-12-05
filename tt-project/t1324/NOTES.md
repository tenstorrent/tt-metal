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

## Run 4839 (12-05, 06:26-06:35 PST)
- Spec's latest update only retires an earlier text: nothing new to act on (acked by note).
- Chain a done (rc 0): HEAD10 and ROWS notes sent by the post step at 06:24 PST; o497 progress recorded.
- Stream pair, read by RULE-RATE part 4 (export reading; D served | 3+1, T 48 px served | 3+1, reading):
  42: 0 | 0, 38.6 | 33.5 BETTER; 43: 0 | 0, 24.2 | 28.2 WORSE; 44: 2 | 2, 14.9 | 26.4 WORSE;
  45: 14 | 10, 16.3 | 24.1 WORSE; 46: 2 | 4, 24.3 | 23.3 SAME; 47: 4 | 7, 27.0 | 23.0 BETTER;
  48: 3 | 6, 24.3 | 31.4 WORSE; 49: 1 | 0, 30.6 | 25.0 BETTER; 50: 0 | 0, 35.5 | 37.7 WORSE; 51: 6 | 1, 19.1 | 26.2 WORSE.
  Ducks (D >= 3): served 4 of 10 (45, 47, 48, 51), 3+1 4 of 10 (45, 46, 47, 48): not more seeds.
  Head row: MISS, exactly at the line (WORSE 6 - BETTER 3 = 3; one seed the other way would be a narrow pass);
  median T(3+1) - T(SRV) +3.1 px. Optional 3+1 LCM arm: ducks 3 of 10, WORSE 7, BETTER 2: MISS.
- What the paths show (rows/*.json, export r48 shift): in BOTH arms the head rises 20-38 px within frames 1-12 on
  every seed, mostly in frames 5-8, then stays. T measures that rise up to frame 8, so T differences are partly
  timing of the same rise (seed 44: served rises later, 14.9 px at frame 8 and 23 px at frame 12). No person has
  watched the pairs.
- Seconds (job's timers, warm-up left out): served 9.97 s (+1.97 s over 8.0); 3+1 Euler 7.10 s (0.90 s under 8.0;
  forwards 3.78, decode 1.44, upscaler 0.30, set-up 0.35, text 0.37, picture 0.36, sound 0.41, residue 0.08);
  3+1 LCM 8.35 s (range 7.33-10.12, host load 159 during that block: not a clean time).
- Chain b: job 740 started 06:22 PST; S-E and S-L done (small clip 7.4 s Euler, 7.7 s LCM), F-E running at
  16.6 s a clip (steady forward 1.82 s; first full clip timed 17.5 s). Rest of F-L goes to one more job: 3 jobs
  in all without a candidate (738, 740, one more), 4 with job 5.
- Next wake (probe: chain1324b.rc of run 4823): 1. `tail -n 5 t1324/b.post.log`, `tail -n 4 t1324/b.log`;
  2. `awk '/^D PER SEED/{p=1} /^STREAM PAIR/{p=0} p' table.txt | cut -c1-220 | head -n 60` and part 3's verdict line;
  3. ALIKE or FULL DUCKS MORE: `mid-euler-10` in `cells_unrunnable` (stop condition), hand off done with the
  message (stream row first, per seed, from this section); SMALL DUCKS MORE: chain c (command in Run 4823, later).

## Run 4841 (06:32-07:00 PST 12-05): update of 06:25 PST (pose jump, sheets), chain b restarted, wait set up

- Job 740 (b.1) ended exit 7 by plan after 506 s: "T1324 v1t: the test passed but the plan is not all kept
  (v1t-ex4s-10-f8-lc-s42: 36 s needed, 29 s left): resumable"; post-job health gate all OK. It kept S-E, F-E and S-L
  on 10 seeds. The chain then stopped itself falsely ("device fault after our job 740"): its fault grep matched a
  pre-start HELD line (chip 13, a reset that had failed before our script ran). Fixed in `chain1324.sh`:
  `device_fault_after` counts only log lines after "[Started at". The false stop file is kept as
  `b.safety_stop.false-740`. Broker logs: use the `2026-12-05_*_<id>.log` glob (an old job shares id 740).
- Chain b restarted detached (`state/runs/4841/chain1324b.{log,rc}`): b.2 = blx04 job 754 (F-L, 10 seeds),
  submitted 06:35 PST, place 5 at 06:47 PST behind 741 (running), 750, 751-753; expected start about 07:35 PST.
- D per seed 42..51 (export): S-E 18,7,0,0,1,0,0,15,0,2 = 3 of 10 (42,43,49); F-E all 0 = 0 of 10;
  S-L 0,14,12,2,4,0,6,0,0,9 = 5 of 10 (43,44,46,48,51); F-L pending. Euler reads MORE OFTEN exactly at the line (+3).
  With F-L <= 4 ducks: SMALL DUCKS MORE (pooled); F-L = 5: SMALL DUCKS MORE (weak, Euler alone); F-L >= 6: ALIKE.
- Pose jump (update (a)): `pose1324.py` (commands pose, sheets, page, one, frame; run through `fasth3-cpu` with
  `python_env/bin/python -I`). Rule additions A9 (first line, failed its own check) and A10 (detour measure X, Q;
  jump at Q >= 0.40 and X >= 3.0) in RULE-RATE.txt, dated 06:39 and 06:40 PST, before any count. Check passed:
  seed 44 of 3+1 LCM = JUMP (Q 0.73), seed 42 clean. Counts: served 1 of 10 (45, Q 0.55); 3+1 Euler 0 of 10
  (45 near, Q 0.38): CLEAN; 3+1 LCM 1 of 10 (44): NOT CLEAN; F-E 0; S-E 1 (42): NOT CLEAN; S-L 1 (43): NOT CLEAN.
  The chat's twitch clip is the LCM-step 3+1 (task 1316's recipe), not my rule's judged arm (Euler step).
- Sheets (update (b)): `sheets/srv-s42..51.jpg`, `sheets/v1t-s42..51.jpg` in the private folder; AI looks in
  `looks.json` (all 10 stream sheets; v1t seeds 42 and 43), shown on `pose.html` (linked from `index.html`).
- HEAD10 note re-sent 06:50 PST with both counts per seed.
- Wait: `after-b.sh` runs detached (`state/runs/4841/after1324b.{log,rc}`): after chain b's rc it re-makes table,
  pose rows, sheets and pages, sends a `RATE:` note with the rate lines and the verdict, and starts chain c (M-E,
  plan-c.txt, one job) only on SMALL DUCKS MORE with no device stop and under 5 jobs. Logs: `after-b.*.log`.

### Next steps (next run)
1. `tail -n 12 state/runs/4841/after1324b.log`; `grep -n "verdict of part 3" -B2 <private>/table.txt`.
2. ALIKE or FULL DUCKS MORE: `mid-euler-10` goes to `cells_unrunnable` (stop condition); state the rule's sentence.
   SMALL DUCKS MORE: read M-E's rate against S-E's (fix named at 3 seeds or more of 10 lower), its seconds per
   clip and the step 4d rows; chain c state in `c.state`, its job id in `c.ran`.
   OPEN (F-L incomplete): one more chain b job if the cap allows (jobs so far in `*.ran`), else say what is missing.
3. Look at the v1t sheets with F-L (and M-E) for the flagged seeds, add the looks to `looks.json`, `pose1324.py page`.
4. card-settings cell: CARD.txt in the private folder (done in run 4823); table-page: index.html + pose.html.
5. Hand-off: stream pair's per-seed row first (duck and pose jump), then the rates, the verdict, the fix or the
   rule's sentence, seconds and the gap to 8.0 s, what no person has watched; `ttp obligation receipt o497`.

## Run 4854 (07:05-07:50 PST 12-05): the wait for the M-E job set up, the rows (d) script, three more looks
- State: jobs 738, 740 and 754 are done (3 of 5 used). `table.txt` (made 07:25 PST): part 3 verdict SMALL DUCKS MORE
  (Euler 3 of 10 against 0 of 10, LCM 5 against 2, pooled 8 of 20 against 2 of 20). Stream pair: 3+1 Euler ducks on
  4 of 10, served on 4 of 10; pose jump 0 against 1; head-travel row MISS; 7.10 s a clip.
- Chain c (the M-E arm: 1120x640, Euler, 8 forwards, seeds 42-51, one job, the 4th of 5, about 0.5 G of new data)
  is refused at the submit by `harness/bin/fasth3-blx04-disk` since 07:25 PST: /home/smarton/fasth3/data held 1304 G
  at 07:25, 1333 G at 07:36, 1336 G at 07:39 (limit 1300; t1324's own folder holds 14 G). By the 05:12 PST update
  this task frees nothing and waits on the check; the chain retries every 60 s. No clean-up task was in the running
  list at 07:39 PST: the coordinator was told (notify, and a follow-up in the hand-off).
- Detached, model-free: after-b (run 4841, pid 3876935) holds chain c (pid 1874844). `after-c.sh` (this run, started
  with `ttp detach after1324c`, rc file `state/runs/4854/after1324c.rc`, log beside it) waits for after-b to end, then
  re-makes the table, the pose rows, the sheets and both pages, and runs `step4d.py` only when the table's candidate
  line says NAMED AS THE FIX. It writes `after-c.status` (named | not-named | no-clips | no-job) and
  `after-c.summary.txt`. Deadline 13:36 PST 12-05 (epoch 1796506566): with no job submitted by then it stops after-b
  and chain c by pid and writes `no-job`.
- `step4d.py` (rows d: perframe.py and bands.py of the chat with MARGIN=16, the sign-text flicker on the export, the
  background row with t990/bgstab.py against F-E). `step4d.py test` passed on seed 42 (S-E and F-E; 76 s).
- Looks added to `looks.json`: v1t seeds 44, 48, 49 (AI, tiles of frames 0-11; no flash or broken frame in any arm).
  v1t seeds 45, 46, 47, 50, 51 are not looked at. No person has watched any clip.
- Update of 07:38 PST (order o497 sent again, msg 3227): it touches this task at the stream head row, which is
  measured and leads the hand-off; no change of plan.
- The answer so far is in `ANSWER.md` (the hand-off message of run 4854); the last wake adds the M-E lines to it.

## Next step (last wake; about $6 of budget left, so few calls and capped reads)
1. `cat t1324/after-c.status; cut -c1-420 t1324/after-c.summary.txt; tail -n 6 state/runs/4854/after1324c.log | cut -c1-200`
2. `named`: `head -n 40 /home/smarton/fasth3/private/head-dip-rate/rows/step4d.txt | cut -c1-300`, then name the fix
   (the small pass at 1120x640) with M-E's D per seed, its seconds per forward and per clip from the table, the rows
   (d) against the line 1.25 / 1.37 / 1.27, and the follow-up code task (stream 3+1 with the 5/6 small pass on the
   device; the default-on change entry). `not-named`: say "no finding on 10 seeds" in the rule's words, with M-E's
   D per seed and seconds. `no-clips`: quote the job log's last 20 lines and first error line. `no-job`: check the
   broker's recent jobs for a job of this task, then hand off done with a follow-up for the M-E arm.
3. `ttp obligation receipt o497 "<evidence>"`, `tp-commit` of what changed, result.json `done` with ANSWER.md plus
   the M-E lines as `message`.

## Run 4868 (07:55-08:06 PST 12-05): the M-E job ran; hand-off waiting on after1324c (no foreground wait)
- The disk check passed at 07:51 PST; chain c submitted blx04 job 795 (M-E: 1120x640, Euler, 8 forwards, seeds 42-51
  plus the warm-up clip): 07:51-07:56 PST, status completed, exit 0, 296.9 s, log
  /var/log/tt-device-broker/2026-12-05_155138_795.log. 4 of 5 jobs used (738, 740, 754, 795).
- At 08:02 PST post1324.sh was exporting (seed 50 of 42-51); then after-b ends and after1324c (pid 2358220) re-makes
  the table, pose rows, sheets and pages and runs step4d.py only if the table names M-E AS THE FIX.
- Updates acked: 07:45 PST (tp-commit: none of ours was uncommitted at 07:56 PST; this file committed at hand-off),
  08:00 PST (no foreground wait: handed off waiting on `ttp detach --check state/runs/4854/after1324c.rc`).
- `ttp obligation progress o497` recorded at 07:57 PST (job 795). The receipt is still owed: next wake.

## Next step (the wake after after1324c ends; about $5 of budget left: few calls, capped reads)
1. `cat t1324/after-c.status; cut -c1-420 t1324/after-c.summary.txt; tail -n 6 state/runs/4854/after1324c.log | cut -c1-200`
2. `grep -n "M-E" /home/smarton/fasth3/private/head-dip-rate/table.txt | head -n 14 | cut -c1-300` for D per seed,
   seconds per forward and per clip. `named`: also `head -n 40 /home/smarton/fasth3/private/head-dip-rate/rows/step4d.txt`.
3. Write the answer: ANSWER.md with sections 3 and 5 replaced by the M-E result (see the earlier 'Next step' block
   above for the wording per status), `ttp obligation receipt o497`, tp-commit, result.json done with all 9 cells.

## Run 4873 (08:08-08:25 PST 12-05): the M-E result read, the final answer written, hand-off done
- after1324c ended rc 0, status `not-named`. M-E (1120x640, Euler, 8 forwards, job 795): D per seed 42-51 =
  1, 3, 0, 0, 0, 0, 1, 4, 0, 4 px; ducks on 3 of 10 (43, 49, 51) against S-E 3 of 10 (42, 43, 49: 18, 7, 15 px):
  by RULE-RATE part 3 "no finding on 10 seeds", M-E is not named as the fix. Pose jump 0 of 10 (CLEAN; S-E 1, seed 42).
  11.24 s a clip (11.00-12.18), 1.128 s a forward (S-E 0.613, F-E 1.837); host load 104.8 during the job.
- Estimate, not measured: 3+1 stream with the 5/6 small pass = 7.10 + 3 x (1.128 - 0.633) = about 8.6 s (> 8.0 s).
- Rows (d) (step4d.py) not run: no arm named. 4 of 5 jobs used (738, 740, 754, 795). No second start picture.
- Look added: v1t seed 49 M-E row (AI, tiles; smooth, no flash); pose.html re-made 08:16 PST.
- ANSWER.md is the final hand-off message. Follow-ups in result.json: the code task (small pass's start-picture
  input the card's way, behind a switch, one 10-seed job) and the note for the two-pass stream task (Euler, not LCM).
- Nothing of this task runs any more (chain c, after-b, after1324c all ended). Data: /home/smarton/fasth3/data/t1324
  (14 G, ledger #7374) and the private folder (ledger #7363) are kept for the follow-up's same-noise comparison.
