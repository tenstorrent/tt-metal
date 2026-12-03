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
