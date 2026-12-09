# Task 1612: quiet-box seconds, 8-step start-picture seeds 42/43, Flash at 75776 on the head

State of 02:47 EST 12-09 (run 6090, 3rd compaction).

## Orders
- Spec: one batch on one box for the Sol-against-Flash table of task 1605
  (`/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt`), user msg 4406, obligation o639.
- Coordinator update 02:38 EST: every row on the ltx-rt tip a29b7b89691c; add the arm
  `H3_VAE_DECODER_MM_FIDELITY=off` beside the default on the Flash text clip (decode device part and
  joining apart, first two decodes left out), a `ROWS` note as soon as both decode rows exist; box = first
  READY lane, blx04 last; a seconds row carries the 1-minute load and is retaken when over 16.

## Done
- Tip build started detached 02:40 EST: `ttp detach build1612 --cores 8 -- fasth3-build --tree a29b7b89691c`
  (rc file `tt-project/state/runs/6090/build1612.rc`, build log `/home/smarton/fasth3/data/builds/a29b7b89691c.log`,
  result `/home/smarton/fasth3/data/builds/a29b7b89691c/.fh-build-ok`). 1042/1687 at 02:45 EST.
- Box: yyz2-c21u08 is the only READY lane (READY of 02:38 EST by task 1593; load 32-37 from task 1542's CPU
  render, not ours to stop). d30u08 and d26u08 have no READY. So seconds from c21u08 carry load > 16 and are
  marked "to retake"; the picture twins are valid.
- Facts read from the tip: `H3_VAE_DECODER_MM_FIDELITY` is read per request (`off` valid), so both decode arms
  run in one process. Flash text default on the tip is rung 73728 (`FLASH_TEXT_RUNGS`); 76800 needs the rung
  skipped (driver wraps `_request_ladder`). Start picture at 75776 needs the extra ladder rung
  (`T1488_LADDER=75776`); a start-picture request skips the text rung by itself.
- A stray folder `/home/smarton/fasth3/data/builds/a29b7b89691c ` (trailing space, 02:19 EST) is not ours.

## Next step
1. Write `tt-project/t1612/{drive1612.py,job1612.sh,stage1612.sh,chain1612.sh}` from task 1593's lane files
   (`tt-project/t1593/`): arm suffix per clip (s served, l low-res 2 forwards, a Sol, d decoder fidelity off,
   r text rung off = 76800), build `build-a29b7b89691c`, tree `tree-a29b7b89691c` on c21u08.
2. When the build rc is 0: stage build and tree to c21u08, launch the chain detached, hand off `waiting`.
3. Wake: read `out/<label>/*.json`, measure (`tt-project/t1605/measure1605.py`, `psnr1605.py`), update TABLE.txt,
   `ttp note "ROWS: ..."`, obligation o639 progress/receipt.

## State at 02:51 EST 12-09 (run 6090, after compaction 4)
- Build of tip a29b7b89691c: detached `build1612` (rc file tt-project/state/runs/6090/build1612.rc, log
  /home/smarton/fasth3/data/builds/a29b7b89691c.log, 1204/1687 at 02:48 EST).
- Box: only yyz2-c21u08 is READY (load about 40 from task 1542's CPU render: over 16, seconds rows are "to retake").
  d26u08 and d30u08 are quiet but have no READY file.
- c21u08 has no 8-step transformer leaf: the first 8-step jobs build it (env file with T1588_BUILD=1 and
  T1205_FIRST=hyperflow), as Flash's took 3 jobs.
- Flash at 76800 for a text request in the same process: flipping MINIMAX_H3_AGMM_TABLE_FLOOR per request does not
  work (the ladder is extended at load; `_request_ladder` only skips set(floor+text)-set(own)). The driver wraps
  `pipeline._request_ladder` and drops 73728, 75776 and 109568 for arm r (keeps the last rung).
- Flash start picture at 75776: extra ladder rung via T1488_LADDER=75776 at load; a start-picture request skips the
  text and floor rungs by itself and takes 75776; text requests still take 73728.
- Decoder fidelity: H3_VAE_DECODER_MM_FIDELITY=off is read per request, so arm d sets it around the render in the
  same process. Decode split from the log lines `VAE decode profile`, `device (dispatch)`, `blend` (fasth3_ab.PHASE).
- Arm env (tt-project/t1586/drive1586.py 135-150): s H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0; l LOWRES_STEPS=2
  LOWRES_SCALE=2/3; a H3_SOL_ATTN=1.
- Next: write tt-project/t1612/{drive1612.py,job1612.sh,stage1612.sh,chain1612.sh} from tt-project/t1593's lane files
  (drive_flash1593.py, job1593.sh, stage1593.sh, chain1593.sh); commit; when build rc is 0 stage to c21u08 and launch
  `ttp detach chain1612 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1612/chain1612.sh`; hand off waiting.

## State at 03:30 EST 12-09 (end of run 6090) — read this first

Done in run 6090
- blx04 build of ltx-rt a29b7b89691c: /home/smarton/fasth3/data/builds/a29b7b89691c (fasth3-build, rc 0, .fh-build-ok).
- Scripts, commit 9f53bfdf078d: drive1612.py (lane driver with the arm suffix: -l low-res first 2 forwards, -a Sol,
  -d H3_VAE_DECODER_MM_FIDELITY=off, -r Flash text at 76800 by leaving rungs 73728/75776/109568 out; decode fields
  decode_n, decode_device_s, decode_blend_s, decode_s in each record), job1612.sh (box side), stage1612.sh (tree, build,
  small files, CPU import check -> DONE-stage1612), chain1612.sh (blx04 side; HF1612=0 leaves the 8-step label out),
  decode1612.py (the decode on/off line from the records).
- Chain started 03:26 EST, detached as chain1612 with HF1612=0: Flash clips on yyz2-c21u08 (load about 40, not quiet).
  Plan (label t1612-flash, env t1612-flash.env = T1488_LADDER=75776): text clip default rung seeds 42 44 43 45 with the
  decoder-fidelity-off twin of each (the decode pair), text at 76800 seeds 42 44, start picture at 75776 seeds 42 43 44,
  low-res first 2 forwards on Flash text and start picture seed 44.
  Log: tt-project/state/runs/6090/chain1612.log, rc file chain1612.rc beside it; per job /home/smarton/fasth3/data/t1612/chain/<tag>.log;
  records fetched to /home/smarton/fasth3/data/t1612/out/t1612-flash/ (json, results.jsonl, mp4, frames/*.yuv).
  The chain itself sends `ROWS: <decode line>` when the pair exists (decode1612.py). Nothing had run on a box before this
  chain: stage and chain are untested end to end; read stage.log and the first job log before trusting a row.

Not started: everything on yyz2-d30u08 (coordinator update 03:22 EST: the quiet READY lane for the seconds rows)
- Lane: lock `yyz2-d30u08`, folder T=/mnt/raid/smarton/fasth3-d30u08, host name bh-glx-803-d30u08, load 7.6 at 03:25 EST.
  At 03:15 EST the lock was held by Quad task 15399: queue behind it under `ttp lock yyz2-d30u08`, never preempt, do
  not ask Quad again. Do not build the tip a second time on that box.
- On the box at 03:25 EST: build-a29b7b89691c (no DONE-build-a29b7b89691c marker: task 1588 was copying a tip build at
  03:15-03:18 EST; check task 1588's progress and the folder before use), build-f1d42f712847, tree-4d95a9387816,
  tree-ba296b215de6 (no tree-a29b7b89691c), DONE-{adapters,base,build,check,flash,small,transformer,venv}, READY,
  bin/job1588.sh, weights flash, minimax-h3, lightx2v-h3-turbo (HyperFlow 8-step adapter), Flash cache leaves; no 8-step leaf.
- What the scripts need for it (they hardcode c21u08): job1612.sh lines 13 and 16 (T and the host name: pick by
  `hostname -s`); stage1612.sh line 11 (BOX, T) and its build step (it copies blx04's build by rsync unless
  DONE-build-a29b7b89691c says 'compiled on': on d30u08 first see whether task 1588's copy of that folder is complete
  and not running); chain1612.sh lines 9-10 (BOX, T, D: use another state folder, e.g. /home/smarton/fasth3/data/t1612-d30,
  and another progress key and detach name). job1588.sh differs from job1593.sh (the template of job1612.sh) only in
  the T1593_BUILD line and the 32-chip check.
- Plan for d30u08 (seconds rows, arms as blocks, first clip of each dropped, load beside each row):
  Flash label: wmos-n243-f6-t-s43,wmos-n243-f6-t-s45,mos-n243-f6-t-s42,mos-n243-f6-t-s44,wmos-n243-f6-t-s43-d,mos-n243-f6-t-s42-d,mos-n243-f6-t-s44-d,wmos-n243-f6-t-s43-r,mos-n243-f6-t-s42-r,mos-n243-f6-t-s44-r
  8-step label (env t1612-hfbuild.env, the first jobs write the leaf and stop on time with rc 7): PLAN_HF of chain1612.sh
  as it is (text arms s, l, a seeds 42 44; start picture arms s, l, a seeds 42 43).
  Launch: `ttp detach chain1612d --idle-ok "waits on the yyz2-d30u08 lock" -- <the d30u08 chain>`.

After the chains
- ROWS notes (decode pair first), measures with tt-project/t1605/measure1605.py and psnr1605.py through fasth3-cpu or
  a lane's CPUs, VBench through fasth3-score, pairs with a difference video under each colour video, then
  /home/smarton/fasth3/private/sol-vs-flash/TABLE.txt in place (say what changed), obligation o639 receipt.
- Rows at load over 16 (all of yyz2-c21u08) are picture rows only; their seconds are marked "at load <n>".
- Not mine, left alone: a folder `/home/smarton/fasth3/data/builds/a29b7b89691c ` with a trailing space (made 02:19 EST).

## State at 03:45 EST 12-09 (run 6132)

Two chains run detached, each waits at its lane's lock and takes it itself; no device job of task 1612 has run yet.

- yyz2-c21u08 (loaded box: picture rows and the decode pair): chain1612 of run 6090, pid 680707, `HF1612=0`,
  log `tt-project/state/runs/6090/chain1612.log`, rc file `chain1612.rc` beside it. Stage passed 03:30 EST. Its first
  job 1612f1-083034 waits at the lock (4-5 FastH3 jobs ahead). State folder `/home/smarton/fasth3/data/t1612`
  (chain/<tag>.log, out/t1612-flash/). Plan: PLAN_FLASH of chain1612.sh (Flash text s/d/r arms, start picture at 75776
  seeds 42-44, low-res arms on seed 44).
- yyz2-d30u08 (quiet lane, load 8: the seconds rows): chain1612d of run 6132, pid 2038361, log
  `tt-project/state/runs/6132/chain1612d.log`, rc file `chain1612d.rc` beside it. Started as
  `env BOX1612=yyz2-d30u08 T1612=/mnt/raid/smarton/fasth3-d30u08 D1612=/home/smarton/fasth3/data/t1612-d30
  PLANF1612=<Flash seconds plan: s, d, r arms on text seeds 42 and 44, warm-ups 43 and 45> FRAMESF1612=0 HF1612=1
  tt-project/t1612/chain1612.sh`. Stage passed 03:38 EST: tree-a29b7b89691c sent; the build task 1588 put there
  (build-a29b7b89691c, DONE-build-a29b7b89691c) is kept, its _ttnn.so has blx04's sha256; IMPORT_OK. First job
  1612f1-083830 waits at the lock behind Quad task 15399 (2 ahead). State folder `/home/smarton/fasth3/data/t1612-d30`
  (chain/<tag>.log, out/t1612-flash/ and out/t1612-hf/, frames only for t1612-hf). After the Flash label it posts the
  decode `ROWS` note itself, then sends PLAN_HF with t1612-hfbuild.env (the first jobs write the 8-step leaf and stop
  on time, rc 7, sent again; at most 12 jobs).
- Scripts commit 4fe19bc30350: job1612.sh picks the lane folder by host name; stage1612.sh and chain1612.sh take the
  lane from BOX1612/T1612/D1612 (default yyz2-c21u08); a build already on the box with its marker is kept (sha check).
- Ledger: nothing new; the lane folders are entries of the lane set-up (yyz2-d30u08 entry 8450).

Next step (a wake once a chain log says FLASH_ROWS_READY or a chain ended):
1. Read `chain1612d.log` and each job log before trusting a row (a failed job: its first error line and last 20 lines).
2. Seconds rows from `/home/smarton/fasth3/data/t1612-d30/out/<label>/results.jsonl` (drop warm-ups; load1 with each
   row; retake over 16), `fasth3_ab.py table ... --reconcile`; post them as `ROWS` notes.
3. Pictures: `tt-project/t1612/measure1612.py` (if written, see below) or measure1605.py's steps on the new frames;
   VBench through fasth3-score; pairs with the difference video under each colour video.
4. TABLE.txt in place, say what changed; o639 receipt; the chat message.

measure1612.py is written (03:50 EST): `measure` (task 1605's main on the new clips, rows in
`/home/smarton/fasth3/data/t1612/measure/rows.json`, clips and pairs in
`/home/smarton/fasth3/private/sol-vs-flash/head-a29b7b89691c/`), `psnr` (same-noise arms against their base, psnr.json)
and `cut` (Flash start picture at 75776: largest frame-to-frame luma jump per seed, stills in measure/cut/). Untested
on real frames (none exist yet); names checked against the plans. Run psnr and cut as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1612/measure1612.py <mode>`,
measure as plain python (it starts its own fasth3-cpu children), one at a time.
