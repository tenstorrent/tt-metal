# Task 1919: Flash start + voice on ex1, the voice split (notes)

no_push: one measuring job and notes only. Nothing lands on ltx-rt. No verdict, no fix (ltx-rt-mac owns the diagnosis).

## State (14:53 PST 12-14)
- RULE.txt: the reading rule, committed 6ebf1c5d07f9 at 14:43 PST, before the job was sent. Not to be rewritten.
- Kit (commits fe6bcc22860a, ff0e4307bbfd): drive1919.py (from tt-project/t1918/drive1918.py), box/job1919.sh,
  stage1919.sh, chain1919.sh, job1919.sha256; rows1919.py (the table and the look sheets, tried on served-job).
- Staged on yyz2-d30u08 at 14:50 PST (SUMS-OK-ON-THE-BOX). other6.wav sha256 08363ff952e9b379...
- The chain runs detached since 14:50:45 PST (run 7528, pid 3270090):
  log tt-project/state/runs/7528/t1919-chain.log, rc file t1919-chain.rc beside it.
  It waits while a job of tasks 1916, 1891, 1917 waits in the broker's queue, and sends at 15:18 PST at the latest.
  Launched again it adopts a sent job (tt-project/t1919/broker/vs-f6-x483329.job).
- Clips of the one job, tag vs-f6-x483329, 6 dense forwards, 243 frames 1344x768, same keys, tree (c1386094baad over
  build a29b7b89691c), device set and noise rule as task 1918:
  1. no-voice: ex1 start picture + prompt, seed 42, the anchored picture is the only reference (task ref2va).
  2. other-voice: seed 42, the first 6 s of task 1749's voiceB-ref.wav (another speaker) as other6.wav.
  3. seed-43: the served job (ex1 start + voice6.wav) at seed 43.
  4. t1808-voice-full (extra): seed 42, task 1808's whole voice.wav (6.375 s). voice6.wav IS the first 6 s of that
     file, so the spec's cell (b) as worded is the same speaker; it is run as an extra and not counted as another voice.
- Box: yyz2-d30u08, files in task 1918's folder /mnt/raid/smarton/fasth3-d30u08/t1918 (bin/drive1919.py,
  bin/job1919.sh, in/other6.wav, job1919.sha256 added; task 1918's files unchanged). Broker state: tt-project/t1919/broker.
- Clips come back to /home/smarton/fasth3/data/t1918/out/vs-f6-x483329/; dense read to /home/smarton/fasth3/data/t1918/t1919/.
- The look of task 1918's served-job clip (seen 14:52 PST, the reference for the classes): wide shot of the market
  front with the small mascot beside a car at frames 0 and 16; the camera moves in with no cut over frames 16-80 to a
  close shot of the mascot (frames 80 and 120).

## Next step: NONE, finished (see Results). The old steps, for the record (when the chain's rc file is there: `ttp detach --check tt-project/state/runs/7528/t1919-chain.rc`)
1. `tail -30 tt-project/state/runs/7528/t1919-chain.log`: `CHAIN DONE rc=0` wanted. rc 75 / no end: launch the chain
   again with the same `ttp detach` line (it adopts the job). rc 6: read the job log's last 20 lines and first error
   line in /home/smarton/fasth3/data/t1918/out/vs-f6-x483329/ (job-*.log, run-*.log, error-*.txt) before any cause.
2. `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1919/rows1919.py` -> rows.md, look-*.png in
   /home/smarton/fasth3/data/t1918/t1919/. Check like-for-like noise (seed-42 clips: video 86f4a49fd5b0211e).
3. Look at look-all.png, look-<clip>.png and dense-<clip>-f6.png beside served-job's; apply RULE.txt as written.
4. Notes (each under 900 chars): `ttp note "FIRST: ..."`, `ttp note "ROWS flash voice split: ..."`, replies to
   ltx-rt-mac (`ttp note --reply e507442db34a726d`) and serving (`--reply 3c9a6a880bf53886`, else a2459e60c403ebbc):
   FastH3's rows, no verdict, Quad cleared the rows of job 353, `[Authored by AI]`.
5. Results into this file, tp-commit, `tp-commit --check`, result.json with message, cells, no_push.

## Results
Run 7541, 15:41-16:00 PST 12-14. The task is finished; nothing is left to run.
- Job: broker job 368 on yyz2-d30u08, sent 15:18 PST, ended 15:39:51 PST, rc 0, 122 s (job log: 120 s, load1 7.95,
  4 clips, JIT cache 2260/2260 hits). Box-hours row booked (15:40:29 PST, 122 s). Ledger entry 10689 covers the files
  added on the box (ends 13:56 PST 12-17, with task 1918's entry 10658).
- Rows (rows1919.py -> /home/smarton/fasth3/data/t1918/t1919/rows.md, rows.json; peaks1919.py -> peaks.png):
  clip              seed  d0-22 / 40 / 80 / 120      step >= 4   peak (frame)  packed          class by the look
  served-job (1918)  42   25.1 / 45.9 / 65.3 / 66.4   17-87       16.8 (58)     76168 -> 76800  PUSH-IN
  no-voice           42   25.4 / 49.8 / 67.6 / 67.5   17-72       20.4 (50)     75683 -> 75776  PUSH-IN
  other-voice        42   29.6 / 47.6 / 63.4 / 64.2   14-80       21.2 (52)     76168 -> 76800  PUSH-IN
  seed-43            43    5.7 /  8.1 / 65.0 / 64.4   49 only     64.8 (49)     76168 -> 76800  CUT at frame 49
  t1808-voice-full   42   10.2 / 57.1 / 64.0 / 64.6   33-71       53.0 (39)     76198 -> 76800  CUT at 39 inside a push-in
  All rows: "ends as far from the start as served-job" (d0-120 >= 46.5). The four seed-42 clips: hooked, video noise
  86f4a49fd5b0211e and cond_first ccf474aaa6d04b64 as served-job (like for like). seed-43: hooked, its own noise.
- Steps around the peaks (peaks1919.py): no-voice 19.7 / 19.6 / 20.0 / 20.4 / 20.1 / 18.8 on frames 47-52 (even
  motion); other-voice 15.0 / 14.8 / 14.9 / 21.2 / 14.8 / 14.4 on 49-54 (one larger step inside the move, same shot);
  seed-43 0.1 / 0.8 / 0.5 / 64.8 / 0.4 / 1.1 on 46-51 (another shot from one frame to the next, another angle);
  t1808-voice-full 4.5 / 4.2 / 4.8 / 53.0 / 12.0 / 13.1 on 36-41 (a one-frame jump to a closer framing of the same
  view, the push-in goes on after it).
- RULE.txt applied as written. 3a: no-voice is PUSH-IN, so the push-in does not need the voice reference; it comes
  with the scene and prompt alone (3b and 3c do not apply). 3d does not apply as worded (seed-43 is CUT, neither
  PUSH-IN nor HOLDS), so 3e: at seed 43 the start shot holds to frame 48 and is then left by a hard cut; leaving the
  start shot is seen at both seeds, the way it is left (push-in or a one-frame cut) differs with the seed and, on the
  extra clip, with a voice 0.375 s longer. Look and rows agree on every clip. Limits: one seed a cell, not a rate.
- no-voice ran as the reference kind (task ref2va) with the anchored start picture as its only reference; the plain
  start-picture kind was not run.
- Notes sent 15:55 PST: FIRST and ROWS (project notes); ltx-rt-mac 6c5cb5876acb30a1 (reply to e507442db34a726d);
  the serving project e2dfa864b72c73a8 (reply to 3c9a6a880bf53886), its first line asks again what task 1918 asked
  (one frame or many, the end shot, the seed).
- Open: the plain start-picture kind on the same weights; which part of the scene and prompt pulls the camera in;
  a rate over more seeds; why the serving project's change is earlier (41.3 at frame 22) - its answer is not in yet.
