# Task 1927 notes (ErosMax fast export sharpen: first-generation check of the rounding kernel; measure only, no_push)

Run 7579, from 18:36 PST 12-14.

- 18:41 PST: `RULE.txt` written before the job (never rewritten).
- Reuse: `tt-project/t1923/box/drive1923.py` (driver, unchanged, T1923_ARMS=a,b), `job1923.sh` with the folder
  changed to t1927 (`box/job1927.sh`), `export1923.py` extended by the kernel variants (`box/export1927.py`).
- Box: yyz2-d30u08, tree `/mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779`, build `build-91b739f8f40b`,
  kernels `t1908/tree-c1386094baad`, caches `cache/jit`, `cache/dit` (job 410's settings; its folder t1923 on the box
  was removed, ledger 10700 closed).

## 18:50 PST 12-14: before the job
- Box check 18:44 PST (one read-only ssh): tree t1916/tree-03e000630779, build-91b739f8f40b, kernel path
  t1908/tree-c1386094baad, cache/jit, cache/dit, t1912/in, models: all there (job 410's). t1923's box folder is
  gone, so the driver is staged again, unchanged, to /mnt/raid/smarton/fasth3-d30u08/t1927/bin.
- box/job1927.sh = job1923.sh with Q=t1927 and default arms a,b (sed; nothing else changed). Driver: t1923's
  drive1923.py unchanged (test id test_t1923, env T1923_*).
- box/export1927.py: export1923.py's hqdn3d + x264 line; variants u00 (none), u25 (unsharp 0.25), k25, k15, k10
  (ffmpeg convolution through PyAV, the same string serving would give ffmpeg). Kernel of amount num/den:
  off-centre -num x B, centre 256 (den + num) - 36 num, rdiv 1/(256 den), B = (1 4 6 4 1) x (1 4 6 4 1):
  k25 centre 1244 rdiv 1/1024; k15 weights -3B centre 5780 rdiv 1/5120; k10 centre 2780 rdiv 1/2560.
  Prints T1927 KCHECK (frame 100 of the first clip: each kernel against exact rounding, u25 minus k25 shares,
  fitted strength, chroma changed).
- box/export1927.sh: runs it per clip at nice 19 on the box, waits for a gap between broker jobs.
- Job 410 kept no noise hash (the driver records the frames hash only): same noise is shown by the frames hash of
  each clip against job 410's rows (/home/smarton/fasth3/data/t1923/job/rows.jsonl): a-42 2b95fd6e88b0892c,
  b-42 cef29a1c36ded426, a-43 2a02fc31d753a30e, b-43 a18b559b2bc9c368, a-44 c61d96a189b42f36, b-44 bf3d726defdc2f7e.
- Next: stage, ledger entry, send (send.sh run yyz2-d30u08 1927 main 570, QUIET=1, under ttp detach t1927-j1).

## 18:53 PST 12-14: job 442 sent

- Staged on the box (ttp copy, sha256 all OK): /mnt/raid/smarton/fasth3-d30u08/t1927/{bin/drive1923.py,bin/export1923.py,
  bin/export1927.py,job1927.sh,export1927.sh,job.env,SHA256SUMS}. Change ledger entry 10719 (expires 12-16; undo: remove
  that folder). Close it once the folder is removed.
- Broker job 442 on yyz2-d30u08 (tag main, budget 570, quiet timing on), sent 18:49:02 PST with the kit's send.sh under
  `ttp detach t1927-j1`. Its log and rc: tt-project/state/runs/7579/t1927-j1.{log,rc} (last line `RC <code> SECONDS <s>`).
  State files: tt-project/t1927/broker/main.*. Task 1925's job 441 ran ahead of it.
- export1927.sh rewritten: one wait for a gap between broker jobs (at most 7 min), then one python call for the six clips.
- Next: when the rc file exists and the log says RC 0: one ssh call
  `cd /mnt/raid/smarton/fasth3-d30u08/t1927 && nohup bash export1927.sh > export.log 2>&1 &`; fetch out/main/{job.log,rows.jsonl}
  to /home/smarton/fasth3/data/t1927/job/; compare the six frames hashes with job 410's (section above); first ROWS note.
  RC 7: send again with the same tag. RC 6: quote the last 20 log lines and the first error line.
- Then on the project host under fasth3-cpu: fetch the 30 exports to /home/smarton/fasth3/data/t1927/clips, rows1927.py
  (S wall, knit, mouth, F, F23, luma), detail by h3_clip_measures.py first_frames, table by RULE.txt, teeth picks and crops,
  page section, note to the serving project (`ttp note --reply 29b59f3e15810926`), box folder removed, result.json.

## 18:59 PST 12-14: job 442 ended, export started

- Head window for the head-shift rows, picked from the start picture alone (home.png with task 1923's boxes drawn,
  `/home/smarton/fasth3/data/t1927/in/home-boxes.png`) before any clip of this task was read:
  HEAD = (576, 136, 224, 208) (x y w h; bangs to mouth, task 1317's window size). Measure: task 1260's block match.
- Job 442: `RC 0 SECONDS 148`, ended by itself (python total 127.5 s, model load 25.8 s). Rows and log copied to
  `/home/smarton/fasth3/data/t1927/job/{rows.jsonl,job.log}`.
- Same noise as job 410: the six raw-frames hashes equal job 410's records bit for bit:
  a 42 2b95fd6e88b0892c, b 42 cef29a1c36ded426, a 43 2a02fc31d753a30e, b 43 a18b559b2bc9c368,
  a 44 c61d96a189b42f36, b 44 bf3d726defdc2f7e; prompt ec9cec8320ee02db, picture fa510436a66e3eed.
  So task 1923's background rows for a and b hold for these frames.
- Seconds (secs1923.py on this job's rows; not clean, 1-minute load 7.3-9.5; timed clips are seeds 43 and 44):
  a 6.17 s = small 2.41 + upscaler 0.33 + full 2.16 + decode 1.27 (6.155, 6.181)
  b 6.45 s = small 2.67 + upscaler 0.34 + full 2.19 + decode 1.25 (6.459, 6.446)
  No QUIET row came back in the logs I hold: the rows are given as not clean.
- Export started on the box at 18:58 PST: `nohup bash export1927.sh > export.log` in the box folder (30 clips to
  `out/export/`, with SHA256SUMS). Done marker: `export1927 ends at` in export.log.
- rows1927.py written (measures per export: S wall, S knit, S mouth, F, F23, luma of the none export).
- Data folder: `/home/smarton/fasth3/data/t1927/` (job/, clips/, crops/, in/).
- Next: fetch1927.sh (30 clips, seed 42 first, sha256) -> rows1927.py -> detail (h3_clip_measures first_frames) ->
  teeth1927.py (picks before crops; head shift and brightness of frames 1-8) -> table1927.py -> difference videos ->
  page section -> note to the serving project (`ttp note --reply 29b59f3e15810926`) -> remove the box folder,
  close ledger 10719 -> result.json.

## 19:05 PST 12-14: scripts for the rest written (6th compaction of the run)
- fetch1927.sh, teeth1927.py, table1927.py, diff1927.sh, page1927.py are in the task folder. The export on the box
  waits for a gap between broker jobs (at most 7 min from 18:58 PST), its log was empty at 19:04:43 PST.
- Exact next steps: (1) one ssh read of export.log; on `export1927 ends at`:
  `ttp detach t1927-fetch --step none -- bash tt-project/t1927/fetch1927.sh`; (2) `fasth3-cpu python teeth1927.py
  <clips> <crops> <in/home.png>`; (3) `python table1927.py <clips>`; (4) `fasth3-cpu bash diff1927.sh <clips>
  <page>/t1927/diff` detached; (5) look at the three teeth sheets, write answer1927.html, `page1927.py <data> <page>`;
  (6) ROWS notes, the note to the serving project, box folder removed, ledger 10719 closed, result.json.

## 19:12 PST 12-14: export done, fetch running (7th compaction of the run)

- Export on the box's CPU at nice 19: 19:04:44-19:06:13 PST, 30 files. Its gap wait ran out (420 s) and it ran
  beside broker job 444 of task 1925 (tag mem15): said in a note; say it in the hand-off.
- Fetch chain detached: `t1927-fetch` (rc file `tt-project/state/runs/7579/t1927-fetch.rc`), seeds 42 and 43
  measured at 19:12 PST, seed 44 and the detail rows left. Rows: `/home/smarton/fasth3/data/t1927/clips/measures.jsonl`.
- Box-hours row of job 442: booked (report shows it).
- Seed 42 rows (first generation; S wall, F, F23, S knit, S mouth):
  a none 0.0900 0.0612 0.0311 1.0003 0.4016 | a unsharp 0.25 0.1327 0.0777 0.0319 1.1880 0.4483
  a k25 0.0910 0.0617 0.0310 1.1805 0.4360 | a k15 0.0893 0.0611 0.0307 1.1082 0.4183 | a k10 0.0935 0.0609 0.0307 1.0679 0.4165
  b none 0.0951 0.0676 0.0343 1.0751 0.4273 | b unsharp 0.25 0.1408 0.0841 0.0353 1.2810 0.4872
  b k25 0.1002 0.0682 0.0339 1.2719 0.4633 | b k15 0.0962 0.0679 0.0344 1.1865 0.4487 | b k10 0.0998 0.0678 0.0347 1.1416 0.4437
- My u00 and u25 exports of seed 42 have task 1923's byte sizes and S/F/F23: the chain reproduces its clips.
- Background (task 1923's bg.jsonl, none export, against arm d of the same seed; frames are bit-identical to mine),
  swim_mean 42/43/44: a 0.1049/0.1157/0.1321, b 0.1098/0.1228/0.1295, d 0.113/0.1178/0.1325;
  swim_p95: a 0.5355/0.5902/0.6949, b 0.5814/0.648/0.6609; warp_err a 2.984/2.983/3.597, b 3.147/2.937/3.6.
- Next, in order: (1) fetch ends (`fetch1927 done at`); (2) teeth1927.py under fasth3-cpu; (3) diff1927.sh detached
  (`ttp detach t1927-diff --step none -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1927/diff1927.sh
  /home/smarton/fasth3/data/t1927/clips /home/smarton/fasth3/private/erosmax-fast-aliasing/t1927/diff`);
  (4) table1927.py; (5) look at the three teeth sheets, write answer1927.html; (6) page1927.py once the diff videos
  exist; (7) ROWS notes, the note to the serving project (`ttp note --reply 29b59f3e15810926`); (8) remove the box
  folder, close ledger 10719, tp-commit --check, result.json.

## 19:20 PST 12-14: results in, page written (8th compaction: hand off now)
- fetch ended 19:13:48 PST rc 0 (30 files, sha256 equal the box's). table1927.py ran: the control holds in both arms
  (unsharp 0.25 wall S 1.41-1.56 x none); kernels 0.25 / 0.15 / 0.10 confirm on every seed in both arms (wall S
  0.96-1.09 x none, detail above none, F within 1.2 % of none). Rows: /home/smarton/fasth3/data/t1927/clips/table.json.
- teeth1927.py ran: picks.json, teeth.jsonl, 36 crops, 3 sheets in /home/smarton/fasth3/data/t1927/crops. By look:
  LCM more even on 2/6, 0/6, 1/6 frames (seeds 42, 43, 44): mixed by the rule. Teeth-pixel shimmer a 6.30 / 8.82 / 7.69,
  b 4.69 / 6.38 / 4.76; mouth S a 0.402 / 0.244 / 0.269, b 0.427 / 0.343 / 0.290. Head shift 0 px in both arms.
- diff videos: 30, done 19:17:05 PST. answer1927.html written; page1927.py: section written, 63 sources
  (/home/smarton/fasth3/private/erosmax-fast-aliasing/index.html, files under its t1927/).
- note to the serving project: 22615bfb835afc6d (reply to 29b59f3e15810926), 878 characters.
- left: remove the box folder, close ledger 10719, tp-commit --check, result.json.
