# Task 1741 notes (ErosMax and Mystic levers: stream 4+2, two-pass flicker/luma arm, Mystic two passes)

State at 00:35 PST 12-13 (run 6844): cell `records` done. No device job sent, nothing staged, no box touched.
Coordinator update of 00:21 PST (message id 5154, order o705): no device job until
`/home/smarton/fasth3/data/console-lines/DONE` exists. Then read the two Console columns in the as-served table
(/home/smarton/fasth3/private/best-timings/TABLE.md) and run a pair only where the as-served row is worse than Console
on a line (if Console offers no first+last, the ErosMax stream pair runs anyway). Say which pairs are skipped and why.

## Cell `records` (step 1, from records only)

1. Euler against LCM on 8+3 (message id 2955, task 1280; /home/smarton/fasth3/private/stream-split/euler/web-8plus3/TABLE-8P3.txt
   lines 18-64, 115-144): neither sampler removed the head dip. Euler moved it to another seed. Verdict then: MISS for both
   models, no key went to serving. Head dip px LCM|Euler: ErosMax seed 44 13|0, seed 42 0|18, pan 23|14; Mystic 14|0, 0|16, 24|8.
   ErosMax luma mean |offset| 3.9|4.1 and 3.6|4.2 (Euler not better). Only key that differs: MINIMAX_H3_SAMPLER=lcm|euler.
   Task 1431 (/home/smarton/fasth3/private/head-dip/t1431/rows-ErosMax.txt lines 30-43): MINIMAX_H3_FIRST_LATENT_HOLD=1
   removes the dip (15|0|9 to 1|0|0 px) but repeats frames on a pan; off in today's tree.
2. ErosMax colours (message id 3815, task 1487; /home/smarton/fasth3/private/erosmax-colour/): MINIMAX_H3_CHROMA_RAMP_TRIM
   with MINIMAX_H3_CHROMA_PICTURE_REF removed the saturation rise (colour against the start picture 1.049-1.095 to
   0.988-0.994). Luma and flicker unchanged (sign 0.308|0.308, leaves 0.247|0.247). Both are on ltx-rt (15bb9b9ec960,
   e1004b93bcb6), on by default, `=0` turns them off; task 1712's as-served arm sends no chroma key, so it has them on.
3. Stream split (message id 2848, task 1249; /home/smarton/fasth3/private/stream-split/TABLE-SPLIT.txt "THE PICK'S SWITCH
   LINES"): 4 small + 2 full, LCM in both passes. Request keys: MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=4
   MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 (refine denoise default 0.3);
   load key MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>. Then: 9.60 s against 9.93 s one pass 4; fur 0.83 against 0.71;
   luma f0/f8/f24/f120 -6.0 -5.2 -5.5 -7.3 against -8.0 -6.9 -7.9 -9.1; sign flicker 0.309 against 0.430; leaves 0.256
   against 0.323; the head still dips. It later missed at chain joins (task 1260) and on task 1316's rule (9.91 s).
4. Today's tip f262f850d736 (models/tt_dit/pipelines/minimax_h3/policy.py): sampler default Euler (SAMPLER_LCM_DEFAULT = {}),
   chroma ramp trim and picture ref on for the ErosMax 8+3 start-picture cells, REFINE_COLOR off there, FIRST_LATENT_HOLD off,
   REFINE_DENOISE valid above 0 up to 0.5.
5. The arm for pair (b) (ErosMax two-pass start picture, misses A flicker and B1 luma): no recorded arm closes either miss.
   Tried on record: REFINE_DENOISE=0.5 (sign 0.40 against 0.35, luma worse; task 1431), LOWRES_STEPS=12 (sign 0.358, luma
   same, +3 s; 1431), LOWRES_SCALE=1/2 (sign 1.24), bicubic upscale (luma |offset| 2.7 against 3.9 but sign 0.52 against
   0.36; task 1317), Euler (above). Task 1524 traced the frame-0 darkness to the VAE decoder, so no request key is
   likely to fix luma. The one arm with a recorded gain on the missing flicker line at no time cost and not yet read on
   this clip: as served + MINIMAX_H3_REFINE_DENOISE=0.2 (task 1360, /home/smarton/fasth3/private/erosmax-wobble-seeds/ANSWER.txt:
   one seed, first+last clip, sign flicker -4.7%, leaves -8.9%, same 14.91 s; luma not recorded). PICK for pair (b):
   that arm. Expect a smaller miss, not a pass (bar 0.15, as served 0.26).

## Step 2 plan (after the Console gate)

Tree: ltx-rt tip f262f850d736 (build key 7521c0d87053, the build on both lanes). The 7 commits since task 1712's tree
2714361fe8e8 touch only warm-up, residency and ref2va code in pipeline_minimax_h3.py and references.py, so task 1712's
as-served clips (records /home/smarton/fasth3/data/t1712/outA/<label>/results.jsonl) are the byte twins for the first clip.
Boxes: yyz2-d30u08 (lock yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08; has no v1t or v1tm025 weight leaf yet: the first
jobs build them, several sends of at most 570 s) or yyz2-d35u02 (lock yyz2-d35u02, gate tt-project/t1731/gate1731.sh,
/mnt/raid/smarton/fasth3-d35u02; has the v1t leaf, tree a03c58046a92). At 00:22 PST d30u08 was held by task 1725's chain
and d35u02 by task 1736; ssh from blx04 to the Beanfield hosts failed at 00:18 PST (coordinator).
Plans (tokens of tt-project/t1712/driveA1712.py, `-w` = untimed warm-up clip, arms as blocks, same noise as task 1712):
- pair a (label em-b...): ex4fl-10-f4-eu-s44-w, ex4fl-10-f4-eu-s{44,42,43}, then 4 small + 2 full: ex4fl-10-f4r2-2p-s44-w,
  ex4fl-10-f4r2-2p-s{44,42,43} (needs the grammar extended to r2 and fl with 2p).
- pair b (label em-a...): ex4s-10-f8r3-2p-s44-w, ex4s-10-f8r3-2p-s{44,42,43}, then the same with MINIMAX_H3_REFINE_DENOISE=0.2.
- pair c (label mys...): ex4s-10-f8-eu-s44-w, ex4s-10-f8-eu-s{44,42,43}, then ex4s-10-f8r3-2p-s44-w, ex4s-10-f8r3-2p-s{44,42,43}
  on v1tm025 (needs a name for Mystic 2p).
Templates: box job tt-project/t1738/job1738.sh (d30u08) and tt-project/t1735/job1735d.sh (d35u02, ErosMax), staging
tt-project/t1738/stage1738.sh, chain tt-project/t1738/chain1738.sh, load keys and driver tt-project/t1712/jobA1712.sh and
driveA1712.py. Measures: tt-project/t1712 (measureA1712.sh, lines1712.py, tmp/b3.py, pairs1712.sh (never under fasth3-cpu),
lineD1712.py, stillsA1712.py), bgstab tt-project/t990/bgstab.py, seconds tt-project/harness/bin/fasth3_ab.py table.
Outputs: data /home/smarton/fasth3/data/t1741, pairs /home/smarton/fasth3/private/eros-mystic-levers/.
Per job: ttp occupancy, ttp lock, body at most 570 s, box-hours row, one line to Quad at the first job on a box, ledger entry
for what is staged. One ROWS note per pair ("ROWS eros-mystic levers: ...").

## State at 01:00 PST 12-13 (run 6844): scripts prepared, nothing sent

No device job, no ssh to a box, nothing staged, no lock taken, no ledger entry, no note to Quad.
Gate still closed: `/home/smarton/fasth3/data/console-lines/DONE` absent (the folder has clips, enc, measures, stills).

Prepared here (CPU checks only: bash -n, py_compile, killscan, plan parse on a tip tree; never run on a box):
- `drive1741.py` (from t1712/driveA1712.py): tokens `r(2|3)`, fl with 2p, `-xrd02` (MINIMAX_H3_REFINE_DENOISE=0.2),
  Mystic 2p; `A1741_BUILD=1` builds a missing weight leaf across sends (build key variable is `A1741_BUILD_KEY`);
  rows carry `tree`, `load1`, `latent_sha256`, `frames_sha256`. The 18 clip tokens of 1712's records give the same
  clip name and request keys as driveA1712.py.
- `job1741.sh` (box side; lane folder by hostname; budget 150..570 s; modes run, stop, holders).
- `stage1741.sh <box> <base tree on the box>` (hard links; inputs `/home/smarton/fasth3/data/t1431/cases.json` and
  frames/ex4-{first,last}.png go to `<lane>/in/t1741/`).
- `chain1741.sh <box> <label> <plan> [build]` (occupancy, gate1731.sh on d35u02, `ttp lock`, job, pull, box-hours,
  twin check against /home/smarton/fasth3/data/t1712/outA/{em-a,em-b,mys}/results.jsonl; mismatch: TWIN-MISMATCH,
  CHAIN_END rc=8). Lossless frames (376 MB a clip) are pulled only by `chain1741.sh frames <box> <label>` with
  `T1741_FRAMES_OK=1` (the 200 MB copy limit is for guest boxes; check the lane rule before use).
- `plans1741.txt`: labels em-b1741 (pair a), em-a1741 (pair b), mys1741 (pair c).

Request keys per arm (as the driver prints them):
- ErosMax fl one pass 4: MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_PROMPT_KEYFRAMES=0
- ErosMax fl 4+2: MINIMAX_H3_PROMPT_KEYFRAMES=0 MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3
  MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=4
- ErosMax s 8+3: the same with REFINE_STEPS=3 LOWRES_STEPS=8; arm: plus MINIMAX_H3_REFINE_DENOISE=0.2
- Mystic s one pass 8: MINIMAX_H3_PROMPT_KEYFRAMES=0 H3_SOL_DENSE_JOB=1; arm: those plus the 8+3 two-pass keys

Sends: 1 per pair with warm kernels, 2 cold. Leaf builds first: d30u08 lacks v1t and v1tm025 leaves, d35u02 lacks
v1tm025 (sends per leaf not on record).

To do at the wake (exact next step):
1. `test -e /home/smarton/fasth3/data/console-lines/DONE`; read the two Console columns in
   /home/smarton/fasth3/private/best-timings/TABLE.md. Run a pair only where the as-served row is worse than Console
   on a line (the stream pair anyway if Console has no first+last). Write which pairs are skipped and why.
2. ltx-rt tip moved to b81e9c0ca24f at 00:55 PST (Flash 79872; build key still 7521c0d87053). Use the tip of that
   moment: change the pin in stage1741.sh (line 20) and name the tree in the tasks file line `T1588_TREE=tree-<12hex>`.
   d30u08 already has tree-94b7a8b198b3 (one comments-only commit before b81e9c0ca24f) as a link base.
3. Pre-checks, read-only: `ttp occupancy <box> --step test`, `ttp lock --probe <box>`, `ttp machines change list <box>`,
   gate1731.sh for d35u02. Then stage, ledger entry (`ttp machines change add`), one line to Quad at the first job on
   a box, build sends, then the pairs. First send checks: v1tm025.safetensors present; build rows `had`/`wrote` grow;
   the tip accepts fl with 4+2 and Mystic with 2p (warnings in the row); the twin is byte-equal; venv has pytest-timeout.
4. Measures, VBench, pairs, ROWS notes as the spec says (step 3 and 4), with gap:, reconcile:, verdict:, background:.

Order o706 (message id 5171, 00:50 PST): its text reached this run cut after part (2) (Flash 79872 landing stands;
voice verdict at 02:30 PST). Neither part is on this task; nothing changed for it. Read the rest at the wake.

## Run 6919 (03:04 to 03:20 PST 12-13): step 2 started

Console gate (coordinator update 03:07 PST, message id 5154 before it): Console rows are in
(`/home/smarton/fasth3/private/best-timings/TABLE.md`, section "Against TT Console LightX2V"). No pair is skipped:
pair a for row 1 (worse than Console on A, B1, B2, B3); pair b for row 3 (worse on B1 only: say in the report that its
flicker line is level with or better than Console and that `MINIMAX_H3_REFINE_DENOISE=0.2` was picked for flicker with
no luma record, task 1360); pair c for row 11 (worse on A, B1, B2, D, E).

Tree and build: Python tree = ltx-rt tip 3dba04a274bc (checked with `git ls-remote` at 03:10 PST). yyz2-d30u08 has no
build-7521c0d87053: its lane build is a29b7b89691c, the build of all of task 1712's records. The two differ in
ttnn/tt_metal/runtime only by the dispatch kernel fix (`tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp`).
stage1741.sh and job1741.sh pick the build per box (a29b7b89691c on d30u08, 7521c0d87053 elsewhere); commit 054fb40fdd9b.
The report says: tree 3dba04a274bc on build a29b7b89691c, one dispatch kernel fix apart from the tip's build.

Box: yyz2-d30u08 (yyz2-d35u02 was busy with Quad's soak since 02:55 PST). Staged under the lock (rc 0, log
`/home/smarton/fasth3/data/t1741/stage-d30u08.log`): tree-3dba04a274bc (BUILD a29b7b89691c), in/t1741, bin/job1741.sh,
tasks/t1741.env. v1t leaf present, no v1tm025 leaf (pair c is sent with `build`). Ledger entry #9898 (expires 3d; undo:
`ssh yyz2-d30u08 'cd /mnt/raid/smarton/fasth3-d30u08 && rm -rf tree-3dba04a274bc in/t1741 bin/job1741.sh tasks/t1741.env t1741 jobs/t1741-*'`).
Line to Quad sent (note id 58199197e57fbcb2).

Chain: `run1741.sh yyz2-d30u08` (commit e29a2d23de48) started detached at 03:14 PST, pid 2730563:
log `tt-project/state/runs/6919/run1741.log`, rc `tt-project/state/runs/6919/run1741.rc`. It runs pairs a, b, c in
order by chain1741.sh (570 s a job, lock free between jobs, up to 5 chain calls a pair). First job
t1741-em-b1741-1-111407 took the lock at 03:14 PST. Per pair one line in `/home/smarton/fasth3/data/t1741/chain/pairs.rc`
(`<pair> <label> <rc> <calls> <time>`; rc 0 done and twin equal, 6 job failed, 7 not done, 8 twin differs, 75 busy).
retry_when: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6919/run1741.rc`

Next step at the wake:
1. `cat /home/smarton/fasth3/data/t1741/chain/pairs.rc`; per label `chain/<label>.twin` and `<label>.TWIN-OK`;
   rows in `/home/smarton/fasth3/data/t1741/out/<label>/results.jsonl` (tree, load1). A failed job: quote its last 20
   log lines and first error line. A hung or killed job or chip trouble: one urgent note to Quad, take the other box.
   A pair not done (rc 7 or 75): `run1741.sh yyz2-d30u08 "<pairs left>"` detached again.
2. Measures per pair (step 3 above), VBench with `fasth3-score --list` detached, pairs to
   `/home/smarton/fasth3/private/eros-mystic-levers/`, ROWS notes, hand-off with `message` (the chat answer).
3. At the end: undo and close ledger #9898 once the clips are pulled (or leave it open with its 3d expiry and say so).

## Run 6927 (03:35 PST 12-13 on): device jobs all done, the finisher runs detached

Done:
- All three device jobs ended rc 0 on yyz2-d30u08, tree ltx-rt 3dba04a274bc (Python) on build a29b7b89691c.
  `/home/smarton/fasth3/data/t1741/chain/pairs.rc` has the three lines; pair c's first pull timed out (rc 124, chain rc 8),
  pulled again by hand under `ttp lock --cpu` (rc 0, 22 s).
- Twins against task 1712's records: all three equal by bytes (latent and frames sha256). `chain/<label>.TWIN-OK` exist
  (mys1741's written by hand: latent e3249b7f7a08aaf5, frames 1454362db6b69324, job t1741-mys1741-2-112750 against
  task 1712's job 706 on tree 2714361fe8e8).
- Box hours: the chain added 4 rows for task 1741 (`/home/smarton/fasth3/data/box-hours/2026-12-13.tsv`): none to add.
- Update of 03:40 PST (order 5224, audio-reference cuts): not for this task, acked, nothing changed for it.
- Seconds a clip (whole call; seeds 42 / 43 / 44): `python3 tt-project/t1741/secs1741.py` wrote
  `/home/smarton/fasth3/data/t1741/measures/SECONDS.md` (per-step x steps + stages = whole call, residue 0.000 on
  every row; `rest` 0.06 to 0.10 s).
  - pair a (stream, first+last): one pass 4 as served 9.26 / 9.26 / 9.21, mean 9.24 (box load 11 to 13); 4 small + 2 full
    9.13 / 9.14 / 9.12, mean 9.13 (load 8 to 9). Arm minus as served -0.11 s. Target 8.0 s: gap 1.13 s (arm), 1.24 s.
  - pair b (start picture two passes 8+3): as served 14.72 / 14.73 / 14.82, mean 14.76 (load 71 / 108 / 15); with
    REFINE_DENOISE=0.2 14.92 / 14.66 / 14.79, mean 14.79 (load 126 / 139 / 129). +0.03 s. Box load high: say it.
  - pair c (Mystic start picture): one pass 8 Euler 16.36 / 16.35 / 16.26, mean 16.33 (load 12 to 17); two passes 8+3
    13.62 / 13.78 / 13.68, mean 13.69 (load 7 to 9). -2.63 s.

Decided:
- The measures are made on the frames kind (RULE.txt lines 11-12: one x264 veryfast crf 17 encode of the job's lossless
  frames; the tree's own mp4 is never measured). The frames (18 timed clips x 376,233,984 bytes, 243 frames) are on the
  box in `/mnt/raid/smarton/fasth3-d30u08/t1741/out/<label>/frames/`; packed there (18 packs, 3246 MB, `fin/pack.done`).
- The route from the box gave 294 to 409 KiB/s (shared with other tasks' copies): 3246 MB would take about 3 h. The box
  has no ffmpeg, so no encode there. So (03:50 PST): the 9 as-served clips are not copied. They equal task 1712's by
  bytes (frames_sha256 and latent_sha256 of the records, 9 of 9), task 1712's frames, encodes and VBench logs of them
  are still in `/home/smarton/fasth3/data/t1712` (`outA/{em-b,em-a,mys}/frames`, `enc/`, `measures/vb-*.list`). The
  finisher's new step `reuse` checks sha256 of each yuv on the box against task 1712's yuv here, then copies (reflink,
  task 1712's files untouched) the frames, the encode (into `measures/<label>/frames/enc/`, so ruleA1712.sh does not
  encode again) and the VBench log (into `measures/<label>/frames/vb/vb-as-s<seed>.log`). Only the 9 arm packs
  (about 1.67 GB, about 80 min at that rate) are fetched, in 120 s calls under the shared lock.
  The report must say: the as-served encodes and VBench rows are task 1712's files of the same frames (sha256 equal);
  the arm encodes are made here from this task's lossless frames with the same ffmpeg line.
- `fin1741.sh` steps: pack, reuse, fetch, unpack, measure (`M1741_SRC=frames measure1741.sh` for the three labels),
  score (`fasth3-score --list measures/vbench.all.list`, then `measure1741.sh --foldD`).
  First start 03:43:57 PST as `ttp detach fin1741` (stopped by me at 03:49 PST for the reuse plan); restarted 03:52:37
  PST as `ttp detach fin1741b`: rc file `tt-project/state/runs/6927/fin1741b.rc`. Log
  `/home/smarton/fasth3/data/t1741/fin/fin.log` (lines `[fin1741] ...`, last line `FIN_END rc=<n>`), state
  `fin/<step>.done`, per-step output `fin/{pack,fetch,unpack,measure,score,fold}.out`, `fin/reuse.rows`.
  A later run restarts it with a new detach name (`ttp detach fin1741c --idle-ok "..." -- bash
  tt-project/t1741/fin1741.sh`; it skips done steps); one step alone: `bash tt-project/t1741/fin1741.sh measure`.
- measure1741.sh's frames path has not run end to end before: if `fin/measure.out` shows a failure, fix measure1741.sh
  and rerun `fin1741.sh measure score`.

Next step at the wake:
1. `tail -n 5 /home/smarton/fasth3/data/t1741/fin/fin.log`. rc 75 at reuse or fetch: the lane's lock was busy; restart
   the detach under a new name. rc 75 at score: no scoring route; `retry_when`
   `tt-project/harness/bin/fasth3-score-bean up`, then `fin1741.sh score`.
2. Read `/home/smarton/fasth3/data/t1741/measures/<label>/TABLE.md` for em-b1741, em-a1741, mys1741; judge each line per
   seed with `tt-project/t1712/RULE.txt` (line A from line 62 on: against Console's figure, `/home/smarton/fasth3/private/
   best-timings/TABLE.md` section 'Against TT Console LightX2V').
3. Seconds: `measures/SECONDS.md` (done). Pairs: `/home/smarton/fasth3/private/eros-mystic-levers/pair-<label>-s<seed>.mp4`.
4. One `ttp note` per pair starting 'ROWS eros-mystic levers:'; the hand-off with `message` (the chat answer), `cells`,
   `no_push`, the gap:, reconcile:, verdict:, background: lines; for pair b the two Console sentences (flicker level with
   or better than Console; REFINE_DENOISE=0.2 picked for flicker with no luma record, task 1360). No person watched.
5. Run 6919's outside-folder effects: `/home/smarton/fasth3/data/t1741` only; `/home/smarton/.$f.new` does not exist
   (checked by exact name in run 6927); under `/home/smarton/fasth3/data/t1712` this task only reads.
6. Remove the packs on the box (`/mnt/raid/smarton/fasth3-d30u08/t1741/pack/`, under `ttp lock --cpu yyz2-d30u08`)
   once the 9 arm frame files are here; ledger #9898: close it then (or leave its 3 d expiry, say so).

### 04:00 PST 12-13 (run 6927, after the 5th compaction): state

- `fin1741b` (detached, `state/runs/6927/fin1741b.rc`): pack done; reuse done 03:53:37 PST: 9 of 9 as-served clips take
  task 1712's frames (sha256 of the yuv equal on the lane and here), each with task 1712's rule encode and VBench log
  (`fin/reuse.rows`). fetch of the 9 arm packs started 03:53:38 PST: 26 MB after 131 s, 100 MB after 254 s (about
  600 KiB/s; 1670 MB in all: about 50 min if the rate holds). Then unpack, measure, score, foldD by themselves.
- `eq1741` (detached, `state/runs/6927/eq1741.rc`; script `eq1741.sh`, log `/home/smarton/fasth3/data/t1741/eq/eq.log`,
  last line `EQ_END rc=<n>`): waits for `fin/measure.done`, then makes line A of the 9 arm clips at equal encode
  (each arm clip's rule encode re-encoded to the video bit rate of Console's clip of the same job kind and seed; the
  ffmpeg line and the measures of task 1745's `eqenc1745.sh` and `eqmeas1745.sh`, unchanged) and writes `eq/EQ.md`
  (as served from task 1745's `console-lines/eq35/m`, arm from here). rc 75: the finisher ended before its measure step;
  after a finisher restart start it again under a new detach name.
- How line A is read (RULE.txt line 62; `tt-project/t1745/RULE-add-console-1213.txt` lines 47-62 and 84-100): the fixed
  threshold (each value at most 0.15, seed 44 first, then the three-seed mean) stays in the table; beside it the reading
  against Console at equal encode: three-seed mean against Console's three-seed mean as delivered, tolerance Console's
  own spread over its seeds between step 0.01 and cap 0.05: within it level, else better or worse; level or better
  passes. Console's figures (`tt-project/t1745/eq1745.md`; seeds in the file's order):
  - first+last, as delivered: text 0.212 (0.232, 0.208, 0.196), leaves 0.206 (0.208, 0.202, 0.208), pulse still 0.008;
    1x crf17: text 0.235, leaves 0.222.
  - start picture, as delivered: text 0.840 (0.190, 1.390, 0.940), leaves 0.473 (0.180, 0.740, 0.500); 1x crf17: text
    0.863, leaves 0.497. (Spread over the cap: tolerance 0.05, name the seed.)
  - our as-served rows at equal encode (task 1745): first+last one pass 4: text 0.354, leaves 0.274, pulse 0.140 (all
    worse); start picture two-pass: text 0.257, leaves 0.237 (better); Mystic start picture: text 1.717, leaves 0.900 (worse).
- Other tolerances against Console (same file): B1 and B3 step 0.1, cap 1.0 grey level; B2 step 0.02, cap 0.20; D
  subject and background step 0.005, cap 0.02; D imaging_quality step 0.005, cap 0.05. The rule's own lines (RULE.txt
  lines 13-40) are what the verdict of an arm is read on, per seed; the Console reading goes beside it.

Next step at the wake (both rc files are there):
1. `tail -n 3 /home/smarton/fasth3/data/t1741/fin/fin.log; tail -n 2 /home/smarton/fasth3/data/t1741/eq/eq.log`.
   Finisher rc 75 at fetch: start `fin1741.sh` again under a new detach name (`fin1741c`) and `eq1741.sh` under
   `eq1741b`. rc 75 at score: `retry_when` `tt-project/harness/bin/fasth3-score-bean up`, then `fin1741.sh score`.
   A failed measure: read `fin/measure.out`, fix `measure1741.sh`, run `fin1741.sh measure score` and `eq1741.sh` again.
2. Read `measures/<label>/TABLE.md` (three labels), `measures/SECONDS.md` and `eq/EQ.md`; judge every line per seed.
3. Check the pairs in `/home/smarton/fasth3/private/eros-mystic-levers/` (three labels x three seeds, as served left).
4. One `ttp note` per pair starting 'ROWS eros-mystic levers:', verdict first; "no person watched".
5. Remove the packs on the lane (`ttp lock --cpu yyz2-d30u08 -- ssh ... rm -r /mnt/raid/smarton/fasth3-d30u08/t1741/pack`)
   and close ledger #9898.
6. result.json: `message` is the whole chat answer; lines `gap:`, `reconcile:`, `verdict:`, `background:`; cells
   records, eros-stream-4+2, eros-2pass-arm, mystic-2pass; `no_push`; nothing changed for order 5224; the as-served
   encodes and VBench rows are task 1712's files of the same frames (sha256 equal), the arm encodes are made here.

## Run 6953 (05:08 PST 12-13 on): the copy lost bytes, finisher restarted as fin1741c

- Update of 05:05 PST taken (route to yyz2-d30u08 dropped 04:44 to 04:55 PST; guard misfire on the shell's name in
  command text: scripts are called by path, `/bin/ba?h -n` for a syntax check, `b[a]sh` in a grep).
- Found: `fin1741b` was alive and logging, but its copy (`rsync --partial` under `timeout 120`) lost fetched bytes at
  cut calls: fin.log 100 to 75 MB, 172 to 98, 338 to 172, 512 to 382 (05:07 to 05:09 PST). After 76 min 2 of 9 packs
  were whole. The lane's lock was also held for minutes by other tasks' device jobs (task 1755 at 05:11 PST).
- Done: stopped `fin1741b` and `eq1741` (`ttp detach --stop`, own jobs). `s_fetch` now copies with `rsync --append`
  (in place, goes on at the byte the file ends at), takes the lane's sha256 and size of the 18 packs once
  (`fin/pack.sha`) and counts a pack only with that sha256 (`fin/ok.<pack>`); a full-size pack with another sha256 is
  removed and fetched again. Commit 933498777a87. The cut call's temp file of s44 (84.7 MB, its first 76.5 MB equal to
  the partial) was kept as the partial.
- Running detached since 05:16 PST: `fin1741c` (rc `tt-project/state/runs/6953/fin1741c.rc`) and `eq1741b`
  (rc `tt-project/state/runs/6953/eq1741b.rc`). About 1260 MB left to fetch at 330 to 580 KiB/s when the lock is free:
  45 to 70 min, then unpack, measure, score.
- The "Next step at the wake" list above still holds, with these two rc files; a new restart would be `fin1741d` and
  `eq1741c`, by script path (`tt-project/t1741/fin1741.sh`, both scripts are executable now).

### 08:45 PST 12-13 (run 6986): finished, verdicts per pair
Both detached jobs ended rc 0 (`fin1741c`, `eq1741b`). Everything is measured; nothing is left to run.
- Tables: `/home/smarton/fasth3/data/t1741/measures/{em-b1741,em-a1741,mys1741}/TABLE.md`, seconds in
  `measures/SECONDS.md` (residue 0.000 on all 18 clips), line A at equal encode in `/home/smarton/fasth3/data/t1741/eq/EQ.md`.
  Arm VBench rows scored on yyz2-c31u02 through fasth3-score (9 clips); as-served rows are task 1712's of the same frames.
- Pair a (ErosMax first+last, 4 small + 2 full against one pass 4): MISS on every seed (A, B1, B3), but better than as
  served on every figure on every seed; B2 now holds; 9.13 s against 9.24 s. Against Console: line A better at equal
  encode, pulse, B1, B2, B3 worse.
- Pair b (ErosMax start picture two passes 8+3, REFINE_DENOISE=0.2): MISS on every seed (A, B1); fit ends worse
  (1.98 / 2.33 / 2.68 against 1.51 / 0.93 / 1.05, seeds 44 / 42 / 43). 14.79 s against 14.76 s under host load 15-139.
  Against Console: worse on B1 only, as as served. Not a recipe to send.
- Pair c (Mystic, two passes 8+3 against one pass 8 Euler): MISS on every seed (A, B1; D background seed 44 0.9397
  under 0.9405; E). B2 now holds, imaging holds, 13.69 s against 16.33 s. Seed 42 flickers more with the arm.
- Line E, read by me from the seed-44 still sheets (`measures/<label>/frames/stills/`; no person watched): Mystic
  repaints its background between frames 24 and 120 on as served and on the arm (the wall with the shop sign becomes
  shelves of plants). The four ErosMax sheets: nothing named.
- No arm holds every line on every seed: no passing recipe goes to serving. The luma offset (3 to 6 grey levels dark at
  every frame) is the miss common to all three rows and no arm closes it.
- Correction to the 04:00 PST section above: its Console figures and our as-served figures are named with the wrong
  encode. The right pairing for line A and pulse is ours re-encoded to Console's bit rate (EQ.md) against Console as
  delivered (`tt-project/t1745/eq1745.md`); every other line is read on 1x crf17 on both sides.
- Pairs: `/home/smarton/fasth3/private/eros-mystic-levers/pair-<label>-s<seed>.mp4`, 9 files, 1280x366, 243 frames,
  labels checked on one frame.
- Box: under `ttp lock --cpu yyz2-d30u08` removed this task's `in/t1741`, `bin/job1741.sh`, `tasks/t1741.env`,
  `t1741`, `jobs/t1741-*` and `tree-3dba04a274bc` (no other task's env or script named it) from
  `/mnt/raid/smarton/fasth3-d30u08`; ledger entry 9898 closed. Local data kept: `/home/smarton/fasth3/data/t1741` (6.9 GB).
- Three notes sent, one per pair, each starting `ROWS eros-mystic levers:`. Task 1712's table not edited.
- Update of 08:13 PST (order o772, voice overhead): for tasks 1740, 1763, 1764; nothing changed here.
