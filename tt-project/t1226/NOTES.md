# Task 1226 notes (times PST)

Goal: does the pick (arm `mlev085`: tone match, then detail levelled to 0.85, on the fed-back picture only) keep a chained
LightX2V stream level over 16 clips on the hedgehog picture (ex4) and over 8 clips on a second picture (ex6)?
Rule written before any clip: `RULE-EXT.txt` (04:33 PST 12-03, sha256 3a00bdcc8206...). Never rewrite it.

## Set-up (done 04:38-04:50 PST 12-03)
- Copies of task 1205's driver and scripts, renamed: `drive_t1226.py`, `run1226.sh`, `chain1226.sh`, `blx04-submit.sh`.
  What differs is in each file's header: a plan token may carry its case (`ex6_<arm>-k<clip>`), clips go to 16, arm `mlev080`.
- Own data folder `/home/smarton/fasth3/data/t1226` (blx04 change ledger #7162), built by `prep1226.sh` from task 1205's
  folder, read only: tree at ltx-rt 51a4e808fa4c, the same weight-cache leaf links, jit copy, kept clips `lxhc-a-k1` and
  `lxhc-mlev085-k8`, frames ex4/ex6, cases.json. Nothing is written in task 1205's folders.
- Second picture: ex6 (live action, outdoor daylight, a woman on a rock beside a white yak; the hedgehog is a bright 3D
  indoor render). The inputs folder has ex1..ex6 only.
- CPU checks passed: `check1226.py` (plan tokens; the patched tone match + levelling reproduce task 1205's kept start
  picture of clip 8 pixel for pixel), `run1226.sh ... check`, the collect-only run.

## Jobs
- Chain `chain1226a` (label lxhc, plan `plan-abc.txt`: ex4 pick clips 9-16 first, then ex6 as served 1-8, then ex6 pick
  2-8; up to 3 jobs, exit 7 = the next job renders the rest). State: `chain1226a.state/.log/.results/.ran/.done`.
- (d) target 0.80 on ex4 (`mlev080-k2..k16`) only if the pick passes 1.6 in clips 9-16.

## Added 05:00-05:10 PST (coordinator update 05:00 PST: arm E, cap 6 jobs and 50 box-minutes)
- Arm E: the pick on ex4 with a second seed list (plan `plan-e.txt`, tokens `s2_<arm>-k<clip>`, seeds 144-151, 8 clips, one
  job), after (a)-(c) and only if (a) holds. Its rule `RULE-EXT-E.txt` (05:03 PST, before any clip of my own jobs). Fold
  chain name `ex4-s2-mlev085`. Launch:
  `ttp detach chain1226e --idle-ok "waits on the blx04 broker" -- bash tt-project/t1226/chain1226.sh chain1226e lxhc "$(cat tt-project/t1226/plan-e.txt)" - 1`
- Watchers (detached, they send nothing but what is named): `aftera` (`after-a.sh`: once clip 16 is kept, the export, the
  (a) rows into `<report>/t1226/rows-a.txt`, the rows note, the ONE notify 'pick over 16 clips:', the o473 progress line,
  the sheets) and `afterbc` (`after-bc.sh`: once `chain1226a.done` exists, the ex6 exports, all rows into
  `<report>/t1226/rows-all.txt`, the ex6 sheets, the pairs, task 1220's refold through `refold1226.sh`).
  Logs and rc files: `tt-project/state/runs/4472/aftera.{log,rc}`, `afterbc.{log,rc}`.
- Pairs are in task 1205's layout (1280x732: as served left, the pick right, the change from the frame before x 8 below):
  `<report>/pairs/t1226-ex6-chainpair-as-served-vs-pick-join78-clip8.mp4` (last 2 s of clip 7, then clip 8) and
  `t1226-ex6-chainpair-as-served-vs-pick.mp4` (all 8 clips), plus `t1226-ex6-c8-as-served_vs_pick-crop.mp4` (clip 8, the
  middle 672x768 of each side at 1:1).
- <report> = `/home/smarton/fasth3/private/lx-chain-runaway` (result files under `t1226/`, `sheets/t1226-*`,
  `pairs/t1226-*`: blx04 change ledger #7166).
- Task 1205's notes to sulphur went out (0518899e14029d27, f3feedce75cff822): mine is the second, with only the new rows,
  the pair and the proposal (or what fails).

## State at 05:26 PST 12-03 (run 4472)
- Jobs: 418 (chain1226a.1, exit 7 = resumable, 474.2 s = 7.9 box-minutes, 19 clips kept: A 9-16, B 1-8, C 2);
  423 (chain1226a.2, queued 05:14 PST behind jobs of tasks 1200 and the quad run: renders C 3-8). Used 2 of 6 jobs.
- (a) DONE and judged: A holds. Rows in `<report>/t1226/rows-a.txt`. D 1.45 1.28 1.18 1.34 1.35 1.38 1.39 1.47 1.41 1.42
  1.26 1.57 1.57 1.40 1.40 1.36; RULE-EXT 1 yes (last/first 0.94, top 1.57), 2 yes (luma 122.7 -> 124.3, spread 53.9 ->
  54.0, saturation 99.6 -> 99.5, raw = net), 4 yes (joins 1.29-1.35 against 2.01), 3 by my look (stills of clips 8, 12,
  16, whole frame, 1:1 crops, frame 12 and frame 121; both sides of joins 9-16): no soft clip, no step at a join.
  Also seen, to report: fine speckle on the wall and the sign from clip 8 on, about the same at 12 and 16; the green hose
  reel gets a mottled texture by clips 12-16; the sign's text drifts; clips 2 and 12 end brighter (spread 56.7 / 57.4,
  over-232 5.3% / 4.5%, flicker on the sign 2.38 / 1.67) and come back at the next clip; frame 12 after joins reads
  0.71 at clips 13 and 16 (back above 0.85 by frame 24, not soft by the look).
  The note, the ONE notify 'pick over 16 clips:' and the o473 line went out by `aftera` at 05:14 PST (never again).
- Clip 8 provenance: clips 1-7 of A are task 1205's files; clip 8's client export is this task's in-job one (x264
  threads=24 against 1205's threads=12: coding noise only, 40.24 dB, no mean offset, D 1.474 against 1.475).
- (d) NOT run: A does not pass 1.6.
- (b) DONE: B rows in `<report>/t1226/rows-b.txt` (block from line 42). D 0.42 0.92 0.40 1.06 0.56 1.11 1.14 1.29, middle
  frame 0.64 0.78 1.11 1.08 0.98 1.00 1.32 1.45, saturation 119.0 -> 137.7 (first picture 113.4), under-24 9.2 -> 17.6%,
  over-232 9.6 -> 1.5%, joins 1.21-1.33 (median 1.26 -> limit for C 1.89). RULE-EXT 5: as served runs away on ex6 by the
  rule, BUT the camera swings between the mountains (clips 1, 3, 5, 7) and the stone building (2, 4, 6, 8), so D against
  the first picture mixes content with detail level, and the flicker windows are not static. Tone columns and the look
  carry more weight there. Sheets `sheets/t1226-ex6-a-*.jpg` and `t1226-ex6-a-all8.jpg`.
- (c) waits on job 423. `afterbc` (detached) then exports, measures all chains into `rows-all.txt`, makes C's sheets,
  the pairs and 1220's refold. To check on C: the match gains in each clip json (`luma_gain`, `luma_offset`,
  `colour_gain`): on a scene change the tone match pulls the fed-back picture to the first picture's numbers (REPORT.md
  line 167's untested risk); `level_detail` only lowers detail (gain <= 1).
- (e) launcher `run-e.sh` detached as `chain1226e` at 05:25 PST: waits for `chain1226a.done` = 0 with B's and C's clip 8
  kept, then `chain1226.sh chain1226e` (plan-e, at most 2 jobs), then export of clip 8, `rows-e.txt`, sheets
  `sheets/t1226-ex4-s2-mlev085-*`. Log and rc: `tt-project/state/runs/4472/chain1226e.{log,rc}`. plan-e passed the
  driver's input check at 05:23 PST. Judge by `RULE-EXT-E.txt`.

- REPORT.md: section N (between P and T) holds A's and B's rows, readings and the look. Still to do there: replace the two
  lines 'C. ...: not rendered yet' and 'E. ...: not rendered yet' with their rows, update line P's 'Limits of this evidence'
  paragraph, the 'shown nowhere' line and STATE.txt ('not run by anyone', 'Limits'). Dated copies exist
  (REPORT-1220-0408.md, STATE-1220-0408.txt).
- Commits f77ba8cfcb08 and 09044cebacb6 lack the Co-Authored-By trailer (not amended: the root's branch is shared).

## Next step (the wake reads and judges)
1. `afterbc.rc` exists: read `<report>/t1226/rows-all.txt` (C) and `refold1226.log`; look at
   `sheets/t1226-ex6-mlev085-*` beside B's; read C's match gains; check the three pair files and a frame of the pair.
2. `chain1226e.rc` exists: read `rows-e.txt`, look at clips 1 and 8 and the joins; judge by RULE-EXT-E.txt.
3. Fold: REPORT.md (line P's limits, a task 1226 section) and STATE.txt (limits, 'not run by anyone').
4. The second note to sulphur (`ttp note --reply fd77ed7fa3f37dac`, else `--to sulphur`): only the new rows, the pair and
   the proposal if A and C hold (and E, where rendered, passes); else the rows and what fails. Demo 11:00 PST: do not
   hold the note long for E; if E is not rendered, say the second seed list is not run.
5. `ttp obligation receipt o473`, commit chain files with tp-commit, result.json (first lines P, Q, T, L, S, X).

## State at 06:25 PST 12-03 (run 4501)
- VERDICT by RULE-EXT.txt: HOLDS is false. A (ex4, 16 clips) passes clauses 1-4. C (the pick on ex6) misses 1 (last/first
  1.52), 2 (spread -12.2%, under 24 -8.7 points, over 232 -6.0 points) and 3 (clips 4 and 8 pale and soft by the look;
  first pass: frames 0-24 under 0.8 at clips 2, 4, 5, 6, 8, middle frame at 1, 2, 4, 5, 8), passes 4 (joins 1.22-1.38
  against 1.89). B (as served on ex6) runs away in tone (saturation 119 -> 138, under 24 9.2 -> 17.6%), stays sharp.
  Rows: `<report>/t1226/rows-all.txt` (sha256 dcbc5a5b976c2e06...; rule lines 38-43 A, 69-75 B, 101-106 C).
- Why C fails (from each clip json's `start_picture.match` / `.level`, no arm isolates it): the ex6 stream changes scene
  every clip (mountains at the end of clips 1, 3, 5, 7; the stone building at 2, 4, 6, 8). The match pulls each fed-back
  picture to the first picture's tone: mean moved by up to +25.6 levels, colour gain 0.73-1.41 (ex4 clips 9-16: at most
  3.7 levels, 0.94-0.99). The soft clips 4 and 8 are the two with the largest lift (+25.6, +20.3 levels) and neither was
  levelled (detail gain 1.00): on this picture the tone match, not the levelling, makes the soft clips.
- Jobs: 418, 423 (chain1226a, 2 of 6 jobs, 12.1 of 50 box-minutes). Job 429 (arm E) was queued 05:52 PST and cancelled in
  the queue by me at 06:13 PST for the coordinator's update of 06:10 PST (the LCM order, message id 2779, goes first: no
  new blx04 job while `/home/smarton/fasth3/private/urgent-2779-rows-out` is absent). A cancelled-in-queue job is no try.
- Arm E waiter: `run-e-wait.sh`, detached as `chain1226e2` (run 4501): waits for that file (60 s loop, bound 8 h, exit 8
  if the bound is reached), then `run-e.sh 14400` (chain1226.sh adopts job 429 as cancelled, submits `chain1226e.2`,
  export, rows to `<report>/t1226/rows-e.txt`, sheets `sheets/t1226-ex4-s2-mlev085-*`). Exit 0 = rows and sheets made;
  3-7 = run-e.sh's failure cases; 8 = the file never came.
  Log and rc: `tt-project/state/runs/4501/chain1226e2.{log,rc}`.
- Fold DONE at 06:20 PST: REPORT.md (line 3, line P's pick statement and 'Limits of this evidence', 'shown nowhere',
  section N with C's block and the E line) and STATE.txt. Dated copies from before: `REPORT-1226-0527.md`,
  `STATE-1226-0527.txt`. Fold script: `/home/smarton/fasth3/data/t1226/tmp/fold_c.py`.
- Note to sulphur DONE: 1162c6873c651d75 (reply to fd77ed7fa3f37dac), text in `note-sulphur-2.txt`: no proposal, the rows
  and what fails, the pair paths, 'second seed list not run yet'.
- o473: receipt filed at 06:23 PST. The ONE notify went out at 05:14 PST (run 4472); none since, none to send.
- Commits: c8816ed9eba1 (chain a's records, job 429, the waiter), then this file and the note text.

## State at 07:10 PST 12-03 (run 4515)
- The hold is lifted (coordinator's update, message id 2802; the file `urgent-2779-rows-out` made at 06:46 PST). The waiter
  `chain1226e2` (pid 4073475, run 4501's folder) saw it, was refused 3 times by the broker's health gate after a job
  (07:01-07:03 PST, `blx04-broker-gate`, not an outage) and submitted arm E as **blx04 job 438 at 07:05 PST**
  (`chain1226e.2`, 600 s, preemptable), third in the queue behind FastH3 jobs 434, 435, 436. Job 438 is the 3rd of 6 jobs;
  box-minutes so far 12.1 of 50 (jobs 418, 423).
- `commit-e.sh` run at 07:06 PST: 1c6c0278286c. The live driver dirties `chain1226e.*` again: run it again at the wake.
- The update's order: no switch-on proposal to sulphur as things stand; the hand-off says which measure misses on ex6, by
  how much, what the pick would need there and whether arm E changes the read (it cannot: C fails either way).
- Lines arm E's rows replace: REPORT.md lines 2 (no change needed), 45, 57, 98, 209; STATE.txt line 41 and its 'Limits'.

## Next step (the wake after `chain1226e2.rc` exists)
1. rc 0: read `<report>/t1226/rows-e.txt`; look at `sheets/t1226-ex4-s2-mlev085-*` (clips 1 and 8, the joins); judge by
   `RULE-EXT-E.txt` (clauses 1-4, N = 8, join limit 2.01).
2. Replace in REPORT.md section N the E line, in line P's limits 'A second seed list on ex4 is not rendered yet', in
   'shown nowhere' the 'a second seed list (waits on blx04)' item, and in STATE.txt the 'not run by anyone' item and
   'Limits' (dated copies first). The verdict on the proposal does not change with E: C fails.
3. One short line to sulphur (`ttp note --reply 1162c6873c651d75`) with E's row, since the note said it was not run.
4. Commit `chain1226e.*` with tp-commit, `tp-commit --check`, result.json done (first lines P, Q, T, L, S, X).
5. rc 8 (the file never came) or 3-7: say so; arm E goes to a follow-up, the answer stands without it.
6. Keep in the final result.json the follow-up filed in run 4501's hand-off: a remedy that survives a change of scene
   (a cap on the match: mean within about 5 levels, gains within 0.9-1.1, the ex4 range; or a reference that follows the
   scene), ex6 re-rendered from the same noise and ex4 re-checked. FIRST step of the wake: `bash tt-project/t1226/commit-e.sh`
   (commits `chain1226e.*`; run 4501's hand-off was refused for naming it as on_pass_cmd, which must write the hand-off
   itself; the wake has to look at stills, so there is no on_pass_cmd).

## State at 07:32 PST 12-03 (run 4525): arm E read and folded, task finished
- Arm E (the pick on ex4, seeds 144-151, 8 clips): blx04 job 438, 07:05-07:19 PST, 276 s on the box. Jobs used: 418, 423, 438
  (3 of 6); 16.7 box-minutes of 50. Job 429 was cancelled in the queue and never ran. (d) not run: A never passed 1.6.
- E by `RULE-EXT-E.txt`: 1 level yes (D 1.57 1.20 1.15 1.24 1.52 1.28 1.46 1.35; last/first 0.86); 2 tone yes (luma 123.4 ->
  122.7, spread -2.5%, saturation -1.4%); 4 joins yes (1.29-1.34 against 2.01); 3: first pass flags clip 8's middle frame
  (0.78 under 0.8; RULE.txt d NO); by the stills not soft (characters sharp, the sign behind softer as the camera is closer).
  Frame 12 dips to 0.72, 0.51, 0.66 in clips 6-8: the hedgehog turning quickly (look: `tmp/look/e-c7-c6-f0-12-24.jpg`).
  Clip 5 brightens 123 -> 131 over its 10 s, no flash (largest frame step 1.2 levels); the next clips come back.
- Verdict unchanged: A holds, E holds, C (the pick on ex6) misses clauses 1, 2, 3. No proposal to sulphur.
- Folded 07:28 PST: REPORT.md section N (E block, state line, reading, line P's limits, 'shown nowhere') and STATE.txt
  (copies REPORT-1226-0728.md, STATE-1226-0728.txt; script `tmp/fold_e.py` in the data folder).
- Note to sulphur 9942cf82ded02725 (text: `note-sulphur-3.txt`): E's row, no change to the answer. `--reply 1162c6873c651d75`
  was refused (it is our own note), so it went with `--to sulphur`.
- Obligation o473: progress filed 07:31 PST. Chain records committed in aa8a063c8f07.
- Left for a follow-up (in result.json): a remedy that survives a change of scene (a cap on the match, or a reference that
  follows the scene), ex6 re-rendered from the same noise, ex4 re-checked. Open as well: a person's look at playback speed.
