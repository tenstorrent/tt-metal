# Task 1868: quiet kit, then re-times R1-R4 (notes of run 7310, times PST 12-14)

## Done
- Part 1, the quiet kit: harness commit 5e44b198fe8a (templates/broker-box/quiet.sh, send.sh BROKER_BOX_QUIET=1;
  test-quiet.sh 24 checks, test-quiet-send.sh 9 checks).
- `DUE clean timing:` note 02:27. o928 (message 5771) is task 1843's job on the same broker: nothing changed here.
- R1 in: broker job 132 on yyz2-d30u08 (send tag r1a, job name t1868r1a, label t1868r1-served), 02:38:47-02:44.
  Rows: /home/smarton/fasth3/data/t1868/r1a/results.jsonl (+ t1868r1a.clips: epoch, load, clock per clip).
  text 4f 9.903 / 9.708 / 9.787 (median 9.79, load 26-29); text 6f 13.952 / 13.951 / 13.896 (13.95, load 21-22);
  first + last 4f 10.671 / 10.265 / 10.254 (10.27, load 16-20); first + last 6f 14.718 / 14.697 / 14.662 (14.70,
  load 71-127). Padded 73728 text, 77824 first + last. Per forward 2.03 / 2.06 / 2.15 / 2.16 s; video decode 1.38-1.42.
  QUIET row: paused=2 pids=2060876,2113660 window=02:38:48-02:43:44 clean: no (load_start=na: my watcher's gate
  token `wst1s-n243-f4-t-s43-d3` never ran, the driver runs one warm clip per case; load_end=134).
  `ROWS clean timing R1:` note posted 02:50; obligation o926 progress recorded.
- Finding: the kit pauses FastH3's renders (load 73 -> 14-28) but the host never gets under 8: other projects' CPU
  work (Quad's quad-suite-pool tests, ttb-spill checks, wekanode) and the driver's own threads. Seconds agree with
  the rows on record within 0.1 s at load 14-28 and at 71-127, except first + last 4f (10.27 against 10.51).

## On the box (T=/mnt/raid/smarton/fasth3-d30u08), ledger #10310 and #10311
- $T/t1868/{job.env,watch.sh,r1.sh,jobs/}; $T/t1847/tree-bd5ff4ccf50e (hard links), its tasks/served-sol5d1-bd5ff4ccf50e-a29b7b89691c.env,
  out/t1868r1-served, jobs/t1868r1a. Trees: $T/tree-bd5ff4ccf50e (tip), build $T/build-a29b7b89691c.


## Running since 02:54 PST 12-14 (run 7310): chain234 (R2a -> R2b -> R3 if staged -> R4)
- `tt-project/t1868/chain-r234.sh`, detached as `chain234`: log `tt-project/state/runs/7310/chain234.log`, rc file
  `tt-project/state/runs/7310/chain234.rc`. retry_when:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7310/chain234.rc`
- Tags (send.sh state in /home/smarton/fasth3/data/t1868/broker; a tag already sent is adopted, never sent twice):
  r2a = `r2.sh t1868r2a tree-bd5ff4ccf50e a c` (Flash 6 forwards, twin then voice), broker job 137;
  r2b = `... t1868r2b ... a4 c4` (4 forwards); r3a = `r3.sh r3a r3.procs` (only if
  /home/smarton/fasth3/data/t1868/r3.staged exists when r2b ends); r4a = `box1868r4.sh A-fl` (arms tw s7).
- R3 staging: `tt-project/t1868/stage-r3.sh`, detached as `stage3` (log and rc in the run folder); it touches the
  marker only after both sha256 checks pass. If the chain passed R3 unstaged: send it by hand after the chain,
  `BROKER_BOX_QUIET=1 BROKER_BOX_STATE=/home/smarton/fasth3/data/t1868/broker templates/broker-box/send.sh run
  yyz2-d30u08 1868 r3a 570 "R3 ..." -- bash /mnt/raid/smarton/fasth3-d30u08/t1868/r3.sh r3a r3.procs`.
- An R2 or R4 job that ends 7 (stopped on time; done arms are kept): send it again with a new tag (r2c, r4b).

## Reading the rows (K=$T/t1868 on the box; local /home/smarton/fasth3/data/t1868/)
- Every job: `$K/jobs/<name>.rc`, `<name>.clips` (gate and per-clip load and chip clock; R4: `$K/r4/out/A-fl/marks-<arm>.txt`),
  QUIET row in `$T/quiet/rows.log` (paused pids, window, loads, clean yes or no).
- R2: `rsync -a --exclude frames.yuv yyz2-d30u08:$K/r2/out/tree-bd5ff4ccf50e/ /home/smarton/fasth3/data/t1868/r2/`;
  `<arm>/results.jsonl` kind=timed: wall_s, sections_s, step_end_s, seq [real, padded], load1, aiclk. Arms a (twin 6f),
  c (voice 6f), a4, c4. Split: `python_env/bin/python -I tt-project/harness/bin/fasth3_ab.py table <results.jsonl>`.
  On record: 6f twin 14.66, voice 15.98 (+1.33); 4f twin 10.35, voice 11.21 (+0.86).
- R3: `$T/t1856/out/r3a/results.jsonl` and `$T/jobs/r3a/run-card.log` to /home/smarton/fasth3/data/t1868/r3a/;
  `git show a9c689457069:tt-project/t1856/rows1856.py | python3 -I - <dir>/results.jsonl` (its `tip` = today's parent
  dc803793, its `head` = today's tip bd5ff4cc). On record: changed 9.87 against 9.94; table calls 0.070 against 0.132;
  steady 9.756 / 9.662; between forwards 0.809 / 0.882. Under 0.03 s table saving: say so plainly.
  Then on the box: `rm -rf $T/t1856/out/r3a/frames; rm -f $T/t1856/out/r3a/*.mp4 $T/t1856/out/r3a/*.wav`.
- R4: `rsync -a --exclude frames.yuv yyz2-d30u08:$K/r4/out/A-fl/ /home/smarton/fasth3/data/t1868/r4/out/A-fl/`;
  `python_env/bin/python tt-project/t1857/read1857.py /home/smarton/fasth3/data/t1868/r4/out A-fl tw,s7`.
  Check `run-<arm>-*.log` for `Cache does not exist` (an adapter weight build of about 503 s would not fit).
  On record at load 63-66: s7 23.89 / 23.18 / 23.06, tw 13.38 / 12.55 / 12.89.

## Left after the rows
- `ROWS clean timing R2:` / `R3:` / `R4:` notes (seconds, forwards, padded, box, chip clock, both loads, clean yes or
  no, paused pids and window, gap to 8.0 s); `ttp obligation progress o926`, at the end `receipt o926`.
- Rows into /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md (R1, R2) and
  /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md (R2-R4), marked not clean where the load says so.
- Ledger entries for $K/{r2.sh,r3.sh,box1868r4.sh,r2/,r4/,cwd/} and R3's $T/t1856, $T/in/t1856, $T/bin/job1856.sh, $T/jobs/r3a.
- Finding so far: the kit pauses our 2 renders (load 73 -> 14-28) but other projects' CPU work keeps yyz2-d30u08
  over 8, so rows read `clean: no`; the seconds still match the record within 0.1 s (device-bound).
- result.json: `message` = the rows table for the chat; no_push; nothing changed for orders o928 and o929.

## State 03:13 PST 12-14
- R2 in, notes posted (`ROWS clean timing R2 (6 forwards...)` 03:05, `ROWS clean timing R2:` 03:12), rows in both docs:
  6f (job 137, window 02:58:01-03:02:26, load 11-15, clean: no): twin 14.584 / 14.644 / 14.632 = 14.63 s (2.156 a forward),
  voice 16.039 / 15.896 / 15.821 = 15.90 s (2.369), +1.26 s.
  4f (job 143, window 03:07:52-03:11:27, QUIET row clean: yes, load_start 7.82 load_end 7.48; the twin clips ran before the
  gate passed, at load 14-18): twin 10.219 / 10.288 / 10.286 = 10.29 s (2.153), voice 11.186 / 11.199 / 11.130 = 11.19 s
  (2.373), +0.90 s. Padded twin 77824, voice 79872 (real 78025). Chip clock 1350 MHz x32.
- R3 staged (stage3 rc 0, 03:04:51); r3a is broker job 150, queued behind another project's job 146 and task 1876's 147.
  r4a follows in the chain. Read both with `bash tt-project/t1868/collect.sh r3` and `... r4` (compact rows + QUIET row).
- Ledger: #10319 covers the R2-R4 files on the box.
- Left: notes R3 and R4, their rows into STAGE-TABLE-1707.md (section "Re-times with the quiet kit"), R3 clips removed on
  the box, `ttp obligation receipt o926`, result.json with the `message` table.

## State 03:16 PST (after the 5th compaction)
- r3a = broker job 150, on the device since 03:13:22 PST; r4a is sent by chain234 when it ends (queues behind jobs 146 and 151).
- Hand-off builder: `python3 -I /home/smarton/fasth3/data/t1868/mkresult.py <status> <r3 text file or -> <r4 text file or ->` writes
  `$TTP_RUN_DIR/result.json` with the rows table of R1 and R2 as the chat message (RES_EXTRA=<json file> adds fields: waiting_for,
  retry_when, wake_tier, next_step, followups, cells, metrics).
- Next: `bash tt-project/t1868/collect.sh r3` -> note `ROWS clean timing R3:` -> "### R3" in STAGE-TABLE-1707.md -> remove R3 clips on
  the box -> obligation progress o926 -> the same for r4 -> receipt o926 -> result.json.

## State 03:25 PST
- R3 is in (broker job 150, rc 0, 316 s): note `ROWS clean timing R3:` posted 03:21 PST, "### R3" appended to
  /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, clips removed on the box, obligation progress recorded 03:24 PST.
  Steady 8.13 s parent / 8.48 s tip; changed 8.24 / 8.69 s; table calls 0.082 -> 0.050 s (saved 0.032 s); clean: no (load 36-42).
  Chat text of R3: /home/smarton/fasth3/data/t1868/r3-msg.txt; note text: r3-note.txt beside it.
- r4a = broker job 153, on the device since 03:23:16 PST at load 7.25 (the render of task 1843, pid 2113660, has ended by itself:
  nothing to pause). Ends by 03:33 PST. Then `bash tt-project/t1868/collect.sh r4`.
- Left: R4 note and "### R4" in STAGE-TABLE-1707.md, `ttp obligation receipt o926`, result.json
  (`RES_EXTRA=<json> python3 -I /home/smarton/fasth3/data/t1868/mkresult.py done /home/smarton/fasth3/data/t1868/r3-msg.txt <r4 text>`).

## State 03:42 PST 12-14: all four row groups are in (final)

- R4 (broker job 153, r4a, rc 0, 281 s, on the device 03:23:16-03:27:56 PST): LightX2V sheet + first + last, scene A, dense,
  padded 79872. Twin 4 forwards 12.76 / 12.26 / 12.35 s (median 12.35, load 7.0-10.7); s7 8 forwards 23.39 / 22.87 / 22.82 s
  (median 22.87, load 9.6-18.6). +10.52 s for 8 forwards over 4. Kit row: load_start 7.04, load_end 18.82, paused 0 (the
  render of task 1843 had ended), clean: no. Gap to 8.0 s: 4.35 / 14.87 s.
- Notes posted for R1, R2, R3, R4 (`ROWS clean timing R<n>:`). Docs: /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md
  section 8.11 (R1, R2) and /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md last section (R2, R3, R4).
- Chain chain234 ended rc 0; nothing of this task runs on yyz2-d30u08. Raw clips of R4 (18 .yuv, 2.2 G) stay under
  /mnt/raid/smarton/fasth3-d30u08/t1868/r4/out.
- Kit, second commit: send.sh's continue over ssh (the backstop after collect) gets a second try; at r4a the first try
  failed once (a dropped connection; the job's own trap had already run). Test case 4 in test-quiet-send.sh.
- Conclusion: the kit pauses and continues FastH3's own renders every time; yyz2-d30u08 stayed under load 8 for one job of
  five (job 143), other projects' checks hold it at 7-42. Flash and LightX2V rows match the record within 0.1-0.5 s at any
  load; the ErosMax split recipe reads 1.2-1.6 s lower with our render paused.
- Open (follow-up, not done here): the load gate should hold the driver before its first timed clip and `clean` should be
  written per clip.
- Order o930 (message 5809) reached this task as an update at 03:33 PST: not this task's work, nothing changed.
- Hand-off: `RES_EXTRA=/home/smarton/fasth3/data/t1868/extra-done.json python3 -I /home/smarton/fasth3/data/t1868/mkresult.py done
  /home/smarton/fasth3/data/t1868/r3-msg.txt /home/smarton/fasth3/data/t1868/r4-msg.txt`.
- Order o931 (message 5815, a flicker figure) reached this task as an update at 03:38 PST: not this task's work, nothing changed.
- Kit commit of the second try: harness afe60f770f70 (test-quiet 24 of 24, test-quiet-send 11 of 11, test-collect passed).
