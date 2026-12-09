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

## State at 04:12 EST 12-09 (run 6146)

Done in this run (all on tree a29b7b89691c, Flash 10 s 1344x768, warm, first clip of each arm dropped):

- Flash seconds, yyz2-d30u08, job 1612f1-083830 (load 14-28), text seeds 42 / 44: tip default (length 73728)
  14.16 / 14.26 (mean 14.21 = text encode 0.01 + set-up 0.09 + 6 x 2.04 + audio 0.06 + decode 1.75 + other 0.06);
  `H3_VAE_DECODER_MM_FIDELITY=off` 13.69 / 13.84 (13.76, decode 1.27); padded to 76800 14.76 / 14.75 (6 x 2.12,
  decode 1.76). Reconcile residue 0.005 s. Rows: `/home/smarton/fasth3/data/t1612-d30/out/t1612-flash/results.jsonl`.
- Flash seconds, yyz2-c21u08, job 1612f1-083034 (load 28-38; it stopped on time, rc 7, before the low-res clips):
  tip default seeds 42-45 mean 14.20 (decode 1.77); fidelity off 13.73 (decode 1.29); 76800 seeds 42 / 44 14.72;
  start picture at 75776 seeds 42 / 43 / 44 15.40 / 14.98 / 14.92. Rows (fetched early by hand, 18 rows):
  `/home/smarton/fasth3/data/t1612/out/t1612-flash/results.jsonl`. The boxes agree within 0.04 s per arm; the six
  shared text clips have equal `frames_sha256`.
- Decoder: fidelity off saves 0.48 s on both boxes (dispatch 0.70 s and joining 0.01 s the same in both arms). This
  confirms task 1605's 0.5 s as the HiFi4 decoder default's cost. Earlier A/Bs: task 1549 +0.41 s, task 1592 +0.41 s.
- Seed 43 at 75776 on the tip: the clip goes to a close-up again (push-in over frames 124-145, largest luma jump 24.5
  at frame 132 against a median of 1.93). Seeds 42 and 44: no jump. Flicker text / leaves: s42 1.55 / 0.70,
  s43 4.44 / 3.93, s44 0.09 / 0.07 (job 351: 1.55 / 0.70, 4.46 / 3.94, 0.08 / 0.06). Files:
  `/home/smarton/fasth3/data/t1612/measure/cut.json`, `cut/sheet-s43.png`, `rows.json`. The three picture yuv files
  were fetched early by hand to `/home/smarton/fasth3/data/t1612/out/t1612-flash/frames/` (the chain's `frames` step
  will find them there; rsync skips what is whole).
- measure1612.py: `measure` and `cut` ran on real frames (detached as measure1612a of run 6146, rc 0).
- TABLE.txt edited in place twice (backup of the file as this run found it:
  `/home/smarton/fasth3/data/t1612/TABLE.before-run6146.txt`): header lines, the decode cause, new section ONE TREE,
  ONE BOX (both boxes), OPEN CUTS (decoder -0.48 s measured; 75776 is no cut to land as it is), FLASH BY SEED row of
  the tip at 75776, NOT KNOWN (seed 43 answered), JOBS.
- Notes posted: `ROWS` Flash seconds (d30u08), `ROWS` seed-43 close-up, `ROWS` second box; o639 progress at 04:10 EST.

Still in the queues (both chains alive at 04:11 EST, each takes its lock itself):

- yyz2-d30u08, chain1612d (pid 2038361, log `tt-project/state/runs/6132/chain1612d.log`): after FLASH_ROWS_READY it
  sends PLAN_HF. First 8-step job 1612h1-085605 waits at the lock (`/home/smarton/fasth3/data/t1612-d30/chain/`).
  The first jobs build the 8-step leaf and stop on time (rc 7); the chain sends them again, at most 12 jobs. Marker
  at the end: `HF_ROWS_READY`, then `chain1612d.rc`.
- yyz2-c21u08, chain1612 (pid 680707, log `tt-project/state/runs/6090/chain1612.log`): Flash job 2 (1612f2-090013)
  waits at the lock for the four low-res clips (`wmos-...-s43-l`, `mos-...-s44-l`, `wex4s-...-s45-l`,
  `ex4s-...-s44-l`); then fetch and lossless frames of the text clips, `FLASH_ROWS_READY`, `chain1612.rc`.

Next step (a wake once chain1612d.log says HF_ROWS_READY or either chain ended):
1. Each job log first (a failed job: first error line and last 20 lines).
2. 8-step seconds rows from `/home/smarton/fasth3/data/t1612-d30/out/t1612-hf/results.jsonl` (warm-ups dropped, load1
   per row, stage split, `fasth3_ab.py table ... --reconcile served <arm> forwards,set-up`); `ROWS` notes.
3. `python tt-project/t1612/measure1612.py measure` (plain python, detached), then `psnr` through fasth3-cpu; VBench
   only through `fasth3-score --list /home/smarton/fasth3/data/t1612/measure/vb.list`; pairs with the difference video
   under each colour video; each 8-step arm's background against dense on the same seeds.
4. Flash low-res rows from c21u08 job 2 (seed 44 text and start picture).
5. TABLE.txt: main table's seconds and picture columns from the new boxes, NOT KNOWN, FILES, JOBS; say what changed.
6. `ttp obligation progress o639` every 2 h at most apart; `ttp obligation receipt o639` once the table is whole.

## State at 04:42 EST 12-09 (run 6165)

Done in this run:
- Both chains were past their rows (`FLASH_ROWS_READY`, `HF_ROWS_READY`); only the raw rsync of the lossless frames
  was left (1.7 MB/s from yyz2-d30u08, 0.9 MB/s from yyz2-c21u08: about 44 and 94 more minutes). Stopped both with
  `ttp detach --stop chain1612 / chain1612d` and replaced the raw copy by route L: `lane1612.py pack` on the lane host
  (lossless x264 qp 0 through PyAV, 3.7 s and about 100 MB a clip, sha256 of the .yuv beside it), rsync of the .mkv,
  `lane1612.py unpack` on blx04 through fasth3-cpu (writes the .yuv only when its sha256 matches; round trip tested
  byte-equal on `t1612-hf-hmos-n243-f8-t-s42`).
- Seconds, tree a29b7b89691c, warm, warm-ups dropped (`seconds1612.py`, rows in
  `/home/smarton/fasth3/data/t1612/measure/seconds.json`; ROWS note and o639 progress note at about 04:10 EST):
  - 8-step, yyz2-d30u08, text seeds 42/44, load 6-8: as served 20.01 (20.04 / 19.98) = enc 0.10 + set-up 0.05 +
    8 x 2.25 + audio 0.06 + decode 1.76 (device 0.69, joining 0.01) + other 0.07; low-res first 2 17.11 (17.12 / 17.09)
    = set-up 0.18+0.13 + 2 x 0.70 + 6 x 2.25 + decode 1.75 + other 0.06 (-2.90 s); Sol last 5 16.23 (16.23 / 16.24) =
    set-up 0.08+0.03 + 3 x 2.26 + 5 x 1.49 + decode 1.76 + other 0.06 (-3.78 s).
  - 8-step, yyz2-d30u08, start picture seeds 42/43 (noise 8373e3a6, 43ac775f), load 5-8: as served 20.73
    (20.93 / 20.54; 8 x 2.30), low-res 17.77 (17.74 / 17.81; 2 x 0.76 + 6 x 2.30), Sol 16.62 (16.75 / 16.49;
    3 x 2.30 + 5 x 1.49); residue 0.15-0.24 s.
  - Flash, yyz2-d30u08, text seeds 42/44, load 16-28: default 73728 14.21 (14.16 / 14.26; 6 x 2.04, decode 1.75),
    decoder fidelity off 13.76 (decode 1.27), padded to 76800 14.76 (6 x 2.12).
  - Flash, yyz2-c21u08, load 28-38: default 14.20, fidelity off 13.73, 76800 14.72, start picture at 75776 15.10
    (15.40 / 14.97 / 14.92; 6 x 2.13). Flash low-res first 2, seed 44, one clip each, load 33-35: text 11.88
    (2 x 0.65 + 4 x 2.03; -2.35 s against 14.23), start picture 12.81 (2 x 0.71 + 4 x 2.13; -2.11 s against 14.92).
- `measure1612.py measure` now also writes the Flash low-res same-noise pairs of seed 44 and ends with
  `MEASURE1612_DONE`.

Running, detached: `post1612` (`tt-project/t1612/post1612.sh`, started 04:39 EST, pid 325962; log and rc
`tt-project/state/runs/6165/post1612.log`, `.rc`). It packs and fetches the 15 missing clips (8 of the 8-step from
yyz2-d30u08, 7 Flash text from yyz2-c21u08), runs `measure1612.py psnr` on each lane host's CPUs, then on blx04
`measure1612.py measure` (log `/home/smarton/fasth3/data/t1612/measure/measure.log`) and
`fasth3-score --list .../measure/vb.list` (log `score.log`), merges the PSNR files into `measure/psnr.json` and ends with
`POST_DONE` (rc 0) or `POST_FAIL` (rc 1; `MISSING <stem>` lines name what did not arrive). A rerun skips what exists.

Files of ours on the lane hosts (inside our lane folders only; remove after POST_DONE):
`/mnt/raid/smarton/fasth3-d30u08/tmp/m1612`, `/mnt/raid/smarton/fasth3-d30u08/out/t1612-hf/ll` (about 0.8 GB),
`/mnt/raid/smarton/fasth3-c21u08/tmp/m1612`, `/mnt/raid/smarton/fasth3-c21u08/out/t1612-flash/ll` (about 0.7 GB).
On blx04 the packed copies are in `<out>/ll` beside `frames` (remove too once the frames are whole).

Next step (the wake once post1612.rc exists):
1. `tail -30 tt-project/state/runs/6165/post1612.log`. POST_FAIL with MISSING: rerun `bash tt-project/t1612/post1612.sh`
   detached. `SCORE rc=75` (no scoring route): hand off `waiting` with `retry_when`
   `tt-project/harness/bin/fasth3-score-bean up`, then `fasth3-score --list /home/smarton/fasth3/data/t1612/measure/vb.list`.
2. Read `measure/rows.json` (first: flicker static text / leaves, sharp, luma; bg: background against 8-step as served),
   `measure/psnr.json`, the `VB {json}` lines of `measure/vb/*.log`; look at the pairs under
   `/home/smarton/fasth3/private/sol-vs-flash/head-a29b7b89691c/pairs/` (stills of a few frames, side by side).
3. TABLE.txt: picture columns of the main table from these clips (seeds 42, 43 twins for Flash's flicker 1.43/0.67 and
   0.49/0.29; background against dense; PSNR/PCC; VBench), NOT KNOWN, FILES, JOBS; say what changed at the top.
4. `ttp note "ROWS: ..."` for the picture rows; `ttp obligation receipt o639 "<evidence>"` once the table is whole.
5. Remove the lane `ll` and `tmp/m1612` folders and the local `ll` folders.

## 04:47 EST 12-09 (run 6165, after the 4th compaction)

- TABLE.txt: the seconds parts were rewritten at 04:45 EST (header, clips paragraph, THE TABLE's three seconds
  columns, SECONDS WITH THE STAGE SPLIT, ONE TREE ONE BOX tail, OPEN CUTS AND THE GAP, NOT KNOWN, JOBS). Text before
  this run: `/home/smarton/fasth3/data/t1612/TABLE.before-run6165.txt`. `ttp obligation progress o639` sent 04:45 EST
  (next due 06:45 EST).
- Still task 1605's in TABLE.txt (to replace at the wake): the picture columns of THE TABLE, "How to read the columns"
  (VBench note), FLASH BY SEED twins, VBENCH BY SEED, WHAT THE PAIRS SHOW, FILES, header line.
- `tt-project/t1612/table1612.py` prints the picture rows (one line a clip, one MEAN line per arm and kind) from
  `measure/rows.json`, `measure/psnr.json` and the `VB` lines of `measure/vb/*.log`: run it first at the wake
  (`python_env/bin/python -I tt-project/t1612/table1612.py`). Background column = `bg[0].ratio_mean` (line 1.10).
- post1612 (detached, pid 325962) at 04:45 EST: both lanes `PACK_DONE bad=0`, rsync of the packed clips running.
  Wake when `tt-project/state/runs/6165/post1612.rc` exists; then the steps of the 04:42 state block above.

## State after run 6192 (05:50 EST 12-09): the table is whole

- `/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt` (298 lines) holds the tip's picture rows: THE TABLE by three start-picture
  seeds, new PICTURE BY SEED, VBENCH BY SEED (tip clips, seeds 42 and 44), FLASH BY SEED twins, WHAT THE PAIRS SHOW, OPEN CUTS,
  NOT KNOWN, FILES, JOBS. The file before this run: `/home/smarton/fasth3/data/t1612/TABLE.before-run6192.txt`.
- Rows (start-picture clip, seeds 42 / 43 / 44; 8-step as served flicker text 0.14 / 0.13 / 0.14, still camera):
  - Sol: flicker 0.48 / 0.45 / 0.50, background 1.32 / 1.42 / 1.29 (line 1.10): misses on all three; 27.6-28.4 dB, PCC 0.97.
  - low-res on the 8-step: background 2.88 / 10.85 / 1.03, flicker 1.13 / 3.42 / 0.14, PSNR 19.0 / 13.7 / 25.8 dB: holds on 44,
    misses on 42 and 43 (camera pushes in, back wall repainted; `look/sheet-hf8-pic-s43.png`, pair `hf8-served-left-hf8-lowres-right-pic-s43.mp4`).
  - Flash 75776 against its 8-step twin: background 2.44 / 19.33 / 1.09, flicker 1.55 / 4.44 / 0.09: Flash's own on 42 and 43.
  - Flash decoder fidelity off against default: 54.3-54.5 dB, PCC 1.000.
  - Flash + low-res, seed 44 only: flicker 0.11 / 0.10, 22.2 dB / 0.889 against Flash, sharp f8 1.91, luma f120 -6.4; one seed, no verdict.
- New scripts: `look1612.sh` (still sheets, frame-to-frame luma jumps), `pairs43-1612.sh` (seed-43 pairs, Flash low-res sheet).
- Clean-up done: lane folders `tmp/m1612` and `out/t1612-*/ll` removed on yyz2-d30u08 and yyz2-c21u08, the packed `ll` copies on
  blx04 removed (decoded frames and the crf 17 clips stay under `/home/smarton/fasth3/data/t1612*`). No change-ledger entry of
  this task was open on either lane.
- Not done here, handed on as follow-ups: the folded task 1603 row (Flash text 10 s 1536x672 rung 73728 on scene sc1); why low-res
  moves the camera on start-picture seeds 42 and 43; Flash + low-res on seeds 42 and 43.
