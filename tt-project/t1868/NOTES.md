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

## Next (order R2, R3, R4; each `send.sh run yyz2-d30u08 1868 <new tag> 570 ...` with BROKER_BOX_QUIET=1
## BROKER_BOX_STATE=/home/smarton/fasth3/data/t1868/broker under `ttp detach --step none --idle-ok ...`)
- R2: own copy of task 1842's job script with Q=$T/t1868/r2 (so task 1842/1862 do not see our arms as done):
  r2.sh <name> tree-bd5ff4ccf50e a c (6 forwards), then a4 c4 (4 forwards); rows $T/t1868/r2/out/<tree>/<arm>/results.jsonl
  (wall_s, sections_s, seq, load1, aiclk). On record: 6f twin 14.66 voice 15.98; 4f twin 10.35 voice 11.21.
- R3: stage /home/smarton/fasth3/data/t1856/stage by hand (kit in git a9c689457069:tt-project/t1856/), 20-token plan
  r3.procs, `bash $T/bin/job1856.sh run r3a 560 r3a r3.procs`; read with rows1856.py (-at = parent, -ah = tip).
- R4: copy of tt-project/t1857/box1857.sh as box/box1868r4.sh (tree bd5ff4ccf50e, out $T/t1868/r4/out, watcher), call
  `box1868r4.sh A-fl`; read with tt-project/t1857/read1857.py.
- watch.sh: gate on the FIRST warm clip; take a glob of run logs; start counting after the lines already there.
- Then: rows into /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md and
  /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md (marked not clean, with loads), `ROWS clean timing R<n>:`
  notes, `ttp obligation receipt o926`, result.json (message = the table; no_push).
