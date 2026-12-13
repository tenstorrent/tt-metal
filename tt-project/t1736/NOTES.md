# t1736 notes (Flash 10 s against the author's SOL numbers)

## Done
- Step 1: the FIRST note went out 22:14 PST 12-12 (text: FIRST.md). LoFi is not his SOL; the same method in our
  tree is the `H3_SOL_ATTN` switch. His 10.44 s SOL / 13.54 s dense; ours 13.86 s stock, 12.55 s LoFi 3-6.
- Read from the tip (a03c58046a92): `H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0` gives 0 dense forwards
  (policy.sol_schedule; Flash has no preset, so SolSchedule() defaults: dense_layers 2, sinks, pooled). There is no
  env key for dense_layers: every block sparse needs a wrap of `set_sol_request` in the driver (dense_layers=0),
  as task 1581's driver did (drive_flash1581.py:86-101). The lane env sets MINIMAX_H3_DYNAMIC_LENGTH=0.

## Step 2 design (device, one job, two at most)
- Box yyz2-d35u02 (/mnt/raid/smarton/fasth3-d35u02, `ttp lock yyz2-d35u02`) once task 1731 marks it usable;
  else yyz2-c21u08 (task 1700's toolkit) or blx04 through its broker.
- Files: drive_flash1736.py = t1588/drive_flash1588.py + `T1736_SOL_ALL=1` wrap; job1736.sh = t1731/job1731.sh
  with names changed; arm env files under the lane's tasks/: stock (none), sol6 (H3_SOL_ATTN=1 H3_SOL_TAU=1.25
  H3_SOL_DENSE_STEPS=0 T1736_SOL_ALL=1), lofi3456 (MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6).
- Plan per arm: wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43; arms one after another
  in one lock hold, sharing 570 s.
- First clip there must equal its twin by bytes (stock mos-n243-f6-t-s44 against task 1700's stock of that request).

## Next step
Write the driver, job script and env files; stage; launch detached; step 3 picture lines by t1700/RULE.md.

## State at 22:33 PST 12-12 (run 6806, after the 4th compaction)
- Obligation o692 (owed to the user for message 5117): progress recorded 22:26 PST; a receipt is owed once the
  answer exists (`ttp obligation receipt o692 "<evidence>"`), progress at least every 2 h until then.
- Order o694 (user msg 5125, ErosMax files on the Beanfield dev boxes): does not touch this task; nothing changed.
- Boxes: yyz2-d35u02 lock free, ssh answers; task 1731's notes (22:22 PST) decide it is usable (proof clip
  repeat-equal and equal to the lanes' tip-era records, latent 4f8fb198efee2097; it differs from blx04 job 343
  only because that tree is older than commit a3bcb6465a02). USABLE/READY and the lanes row were not written yet
  at 22:32 PST. yyz2-c21u08: lock free, ssh hung 4 times. blx04: FastH3 job 704 running, 705 queued (a job waits).
- Choice: yyz2-d35u02 (the spec's first box), job sent once READY/USABLE is on the box. Scripts: job1736.sh
  (box side, three arm blocks in one lock hold: stock, sol6, lofi3456), drive_flash1736.py (= t1588 driver + the
  every-block-sparse wrap under T1736_SOL_ALL=1), env files sol6.env / lofi3456.env.
- Twin of the first clip: the box's proof clip ex4s-n243-f6-e-s44 (latent 4f8fb198efee2097, frames 1130b80f...,
  sound e72f3fe5...) runs first in the stock arm.
- Next step: write the scripts, the dated rule addendum, stage them, launch detached.

## 22:42 PST 12-12: device job a sent to yyz2-d35u02 (run 6806)

- Files of this task (all committed): `drive_flash1736.py` (t1588's driver + `T1736_SOL_ALL=1`: the Sol request goes to
  every block, each request logged to `<out>/sol1736.jsonl`), `job1736.sh` (lane job, a copy of job1731.sh),
  `run1736.sh` (box side: arms as blocks in one lock hold, kernel-cache files written after each arm's warm-up clip),
  `send1736.sh` (host side: gate1731.sh, then `ttp lock --timeout 600 yyz2-d35u02 -- ssh ... run1736.sh`),
  `t1736-sol6.env` (H3_SOL_ATTN=1, H3_SOL_TAU=1.25, H3_SOL_DENSE_STEPS=0, T1736_SOL_ALL=1), `t1736-lofi3456.env`,
  `RULE-ADDENDUM.md` (written before any clip).
- Staged on the box (ledger entry 9810): bin/job1736.sh, bin/run1736.sh, in/drive_flash1736.py, tasks/t1736-*.env.
  READY and USABLE were there at 22:40 PST; lanes row of d35u02 is in fasth3-lanes.txt.
- Job a: `ttp detach job1736a ... send1736.sh a 570 stock=<6 clips> sol6=<6 clips> lofi3456=<4 clips>`;
  rc file `tt-project/state/runs/6806/job1736a.rc`, box log copy `/home/smarton/fasth3/data/flash-sol/jobs/a.log`.
  Labels on the box: `/mnt/raid/smarton/fasth3-d35u02/out/fl1736-{stock,sol6,lofi3456}/`.
  Exit 7 = send again (only missing clips render); a second job is the last one (two at most).
- Twin check: `fl1736-stock-ex4s-n243-f6-e-s44.json` must show latent 4f8fb198efee2097, frames 1130b80f..., sound e72f3fe5...
- After the job: fetch the json files and sol1736.jsonl into `/home/smarton/fasth3/data/flash-sol/out/<label>/`;
  rows per arm from `step_t` and `marks`; then the picture lines (rule of task 1700 unchanged): a copy of
  `tt-project/t1700/rows1700.sh` for the in-place frames route d35u02 -> yyz2-c31u02, `scatter1700.py --allow
  tt-project/t1700/ALLOW-rule.json`, sheet by a copy of `look1700.py` into `/home/smarton/fasth3/private/flash-sol/`.
- Obligation o692: progress recorded 22:26 PST; receipt once the answer exists.

## State 23:03 PST 12-12 (after compaction 7)

Job a (yyz2-d35u02, tree a03c58046a92, tags a-stock / a-sol6, 22:42-22:48 PST), same noise per seed, text 10 s 1344x768 243 frames 6 forwards:

| arm | clip | set-up | 6 fwd | s/fwd | audio dec | video dec | call s | load1 |
|---|---|---|---|---|---|---|---|---|
| stock | s42 | 0.15 | 12.32 | 2.054 | 0.06 | 1.39 | 13.99 | 9.1 |
| stock | s43 | 0.17 | 12.25 | 2.041 | 0.06 | 1.39 | 13.94 | 8.3 |
| stock | s44 | 0.16 | 12.20 | 2.034 | 0.06 | 1.38 | 14.04 (text enc 0.19) | 10.3 |
| stock | first+last s44 | 0.06 | 12.92 | 2.154 | 0.06 | 1.39 | 15.06 | 9.5 |
| sol6 | s42 | 0.10 | 7.73 | 1.288 | 0.06 | 1.39 | 9.35 | 16.5 |
| sol6 | s43 | 0.10 | 7.74 | 1.290 | 0.06 | 1.39 | 9.38 | 17.3 |
| sol6 | s44 | 0.11 | 7.73 | 1.288 | 0.06 | 1.38 | 9.56 (text enc 0.20) | 16.7 |
| sol6 | first+last s44 | 0.19 | 8.94 | 1.490 | 0.06 | 1.41 | 11.21 | 14.6 |

sol6 = H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 + the driver wrap (47 of 47 blocks sparse, sol1736.jsonl).
Twin check passed (stock proof clip hashes equal the box's proof records). Stock: 0 kernel files after warm-up; sol6 count
still to read on the box (files in cache/jit newer than the sol6 warm-up json, not newer than out/fl1736-sol6/done).
Job a's connection dropped at 295 s; send1736.sh now runs the box side detached and polls an rc file.

Job b (second and last device job): sent 22:58:55 PST detached, budget 450: stock -r2 block + lofi3456 arm.
rc file: tt-project/state/runs/6806/job1736b.rc; log /home/smarton/fasth3/data/flash-sol/jobs/b.log.
After it: fetch json (rsync as in a), `python3 -I tt-project/t1736/rows1736.py | cut -c1-210`, ROWS note, o692 progress.

Picture lines (after job b, detached; runs the CPU measures on the lane box under its lock):
  ROWS1700_LANE=yyz2-d35u02 bash tt-project/t1736/rows1736.sh fl1736-sol6 fl1736-stock mos-n243-f6-t
  python3 -I tt-project/t1700/scatter1700.py --allow tt-project/t1700/ALLOW-rule.json <post/QUAL-...txt> > <post/RULE-...txt>
  python3 tt-project/t1736/bgsheet1736.py ; python3 tt-project/t1736/look1736.py   (sheet in /home/smarton/fasth3/private/flash-sol/)
Then result.json (cells table, stock-3seeds, sol-all6-3seeds done; lofi-3to6 and picture-lines as they finish), o692 receipt.

## State 23:10 PST 12-12 (run 6806, after compaction 8): both device jobs done, ROWS note sent, picture lines running

Device rows (yyz2-d35u02, one Galaxy, tree a03c58046a92; Flash text 10 s, 1344x768, 243 frames, 6 forwards, same
noise per seed; call seconds = text encode to decode, export 0.18-0.29 s outside; video decode 1.38-1.41 s and audio
decode 0.06 s in every row). Records: /home/smarton/fasth3/data/flash-sol/out/fl1736-{stock,sol6,lofi3456}/*.json,
jobs/a.log, jobs/b.log, rows1736.json (`python3 -I tt-project/t1736/rows1736.py`).

| job | arm | s42 | s43 | s44 | s a forward | load1 |
|---|---|---|---|---|---|---|
| a (22:42-22:48 PST) | stock | 13.99 | 13.94 | 14.04 | 2.03-2.05 | 8-10 |
| a | sol6 (H3_SOL_ATTN=1, tau 1.25, dense_steps 0, T1736_SOL_ALL=1: 47 of 47 blocks sparse) | 9.35 | 9.38 | 9.56 | 1.29 | 16-17 |
| b (22:59-23:03 PST) | stock (-r2) | 13.84 | 13.89 | 13.93 | 2.02-2.05 | 8-10 |
| b | lofi3456 | 12.58 | 12.64 | 12.71 | 1.72-1.73 | 11-13 |

- First+last 10 s seed 44 (job a): stock 15.06 s, sol6 11.21 s (author 12.87 s).
- Savings per seed 42/43/44: sol6 4.64/4.55/4.48 s against job a's stock; lofi 1.26/1.25/1.22 s against job b's stock.
- Stock of job a and job b: frames and audio hashes equal on all three seeds.
- Kernel builds: 0 in every timed clip of every arm (the 2532 kernel-cache files of sol6 were all written in the
  untimed first+last warm-up clip).
- Stage split, s42: stock 0.00 text + 0.15 set-up + 12.32 forwards + 0.06 audio + 1.39 video = 13.92 against 13.99
  (rest 0.07 s); sol6 0.00 + 0.10 + 7.73 + 0.06 + 1.39 = 9.28 against 9.35 (rest 0.07 s).
- Gap: author 10.44 s; sol6 is 0.9-1.1 s under it; 1.35-1.56 s over 8.0 s. Open cuts: low-res first forward 1.18 s
  (task 1713, measured on stock, not with Sol); LoFi 3-6 1.22-1.26 s (on dense forwards; not additive with Sol as is).
- ab-check: task 1581's Sol A/B (tree defaults) saved 0.63 s a sparse forward; here 0.76 s a forward with every block
  sparse. Consistent. No profiler used.
- ROWS note sent 23:06 PST; o692 progress recorded 23:06 PST (no receipt yet: picture lines not judged).
- Ledger: #9810 (staged job files, out/fl1736-*), #9826 (lane work folder t1736 with the staged ffmpeg).

Picture lines (cell `picture-lines`, NOT finished): chain `pic1736sol2` detached at 23:06 PST
(`bash tt-project/t1736/pic1736.sh sol6`), log `tt-project/state/runs/6806/pic1736sol2.log`, rc file
`tt-project/state/runs/6806/pic1736sol2.rc`. The first chain (`pic1736sol`) ended rc 4: the ffmpeg bundle on
yyz2-c31u02 is 202 MB raw (202 files), over rows1736.sh's 200 MB limit; the lane box has no ffmpeg. Fix: the limit
is `ROWS1736_FF_MAX` (pic1736.sh passes 210; sent zstd-packed, so under 200 MB on the wire).
Markers in the chain log: `PIC1736_ROWS rc=`, `PIC1736_RULE`, `PIC1736_VB rc=`, `PIC1736_END rc=0`.
Rows log: /home/smarton/fasth3/data/flash-sol/rows1700/fl1736-sol6-vs-fl1736-stock.lane/rows.log.

Next steps for the wake (in order):
1. `tail tt-project/state/runs/6806/pic1736sol2.log`; a rows rc other than 0: read the rows log's last lines
   (exit 3 names a missing input: lane python lacking numpy/scipy/PIL/cv2 -> `T1700_PY`; CPUs 56-63 -> `T1700_CPUS`);
   run `tt-project/harness/bin/ttp detach pic1736sol3 --idle-ok "waits on the lane lock and the scoring host" -- bash tt-project/t1736/pic1736.sh sol6`
   again (the tools resume).
2. Read /home/smarton/fasth3/data/flash-sol/post/QUAL-fl1736-sol6-vs-fl1736-stock.txt and
   post/RULE-fl1736-sol6-vs-fl1736-stock.txt per seed against tt-project/t1700/ALLOW-rule.json cell tx10
   (limits in RULE-ADDENDUM.md). First pass: PSNR, PCC, audio cosine from the QUAL table.
3. Fetch the job mp4s for the look sheet (about 41 MB an arm):
   `rsync -a yyz2-d35u02:/mnt/raid/smarton/fasth3-d35u02/out/fl1736-{stock,sol6}/*mos-n243-f6-t-s4?.mp4` into
   /home/smarton/fasth3/private/flash-sol/out/<lab>/ (with the .json beside them), then
   `python3 -I tt-project/t1736/bgsheet1736.py` (maybe `--sheet`) and `python3 -I tt-project/t1736/look1736.py`.
4. VBench: logs post/vb/<lab>-s<seed>-{fast,ms}.log (`VB {json}` lines); a `route none` from fasth3-score (exit 75):
   wait on `tt-project/harness/bin/fasth3-score-bean up`, then
   `tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/flash-sol/post/vb/vb-list-sol6.txt`.
5. By-eye read of the x8 difference videos (post/<pair>/look/*-absdiff.mp4): busier / same / calmer per seed.
6. Sheet in /home/smarton/fasth3/private/flash-sol/, then the final answer (one table, then at most six lines), the
   o692 receipt, result.json `done` with `no_push`.
The LoFi 3-6 pair's picture lines were judged by task 1700 (cite it; no second pair unless time allows).

## Run 6821 (2026-12-12 23:25 PST on): picture lines of sol6, the coordinator's update of 23:22 PST

Picture table of `fl1736-sol6` against `fl1736-stock` (text, cell tx10) is in:
/home/smarton/fasth3/data/flash-sol/post/RULE-fl1736-sol6-vs-fl1736-stock.txt (copy with `-mos-n243-f6-t` suffix).
Verdict by task 1700's rule unchanged: OVER (19 seed reads). The arm is a different clip from the same noise
(PCC frames 0.27 / 0.44 / 0.06 for seeds 44 / 42 / 43). Misses: luma (s42 +6.0 to +7.2 at all four frames, s43 +20.6
to +34.8, s44 +14.4 at frame 120), background ratio_own 1.246 (s44) and 1.113 (s42) against 1.10, n/a on s43 (the arm
has no static area of its own), camera px, swim s44, beside-flicker s44 and s43. Holds on 3 of 3: flicker on the
arm's own still area, pulse, held frames. Blind by-eye read (a model subagent on stills of the pair videos, no person):
a different sample of the same prompt, about as good as stock on 3 of 3 seeds.

From code (policy.py SolSchedule; sol_route_compute.cpp): the smallest change that could hold the lines is the first
forward dense (`H3_SOL_DENSE_STEPS=1`), expected 10.1-10.3 s (one dense forward costs 0.76 s more than a sparse one).
Arms added (addendum lines committed before their clips): `sol5d1` (that arm) and `sol6lofi` (sol6 + LoFi 3-6).
`pic1736.sh <arm> [<case>]` now takes the case; `fetch1736.sh <arm>...` copies an arm's mp4s and records here.

Jobs of this run (yyz2-d35u02, each under `ttp lock yyz2-d35u02`, released between jobs; task 1735 shares the box):
- job c: `send1736.sh c 300 sol5d1=<warm-up + seeds 44, 42, 43 text>`; rc file tt-project/state/runs/6821/job1736c.rc.
- job d (after the picture ROWS note): sol6lofi text 3 seeds; stock and sol6 on first+last seeds 42 and 43.
- picture chains: `pic1736.sh sol5d1`, `pic1736.sh sol6lofi`, `pic1736.sh sol6 ex4s-n243-f6-e` (cell fl10).
VBench of sol6 and stock: chain pic1736sol2 (run 6806) on yyz2-c21u08, logs post/vb/*.log (0 bytes at 23:35 PST).

- 23:37 PST: picture ROWS note of sol6 sent (does not hold: 19 seed reads over; lines per seed, background, pairs path). Look folder rebuilt: 6 clips, 7 pair files, first+last seed 44 side-by-side by pairfl1736.sh. Job c (sol5d1, detached as job1736c, budget 300) waits on the lane lock held by task 1735 since 23:31 PST. Next: when job1736c.rc exists: fetch1736.sh sol5d1, rows1736.py, pic1736.sh sol5d1 detached, ROWS note; then job d (sol6lofi text 3 seeds; stock and sol6 first+last seeds 42, 43).

## 23:47 PST 12-12 (run 6821, after the 4th compaction)
- Sent: ROWS note of sol6's picture lines (23:37), "ROWS flash-sol folder:" note (23:46) with the folder list.
- sol5d1 (first forward dense) seconds, job c: 10.07 / 10.11 / 10.26 s for s42 / s43 / s44 (dense first forward +0.72 s);
  its picture chain `pic1736d1` (run 6821) waits on the lane lock (task 1735's chain holds it since 23:39 PST).
- Job d (`job1736d`, run 6821: same-job stock r3 + sol6t10 + sol6lofi, text seeds 44/42/43) waits on the same lock;
  exit 75 after 10 min = resend the same send1736.sh command when `ttp lock --probe yyz2-d35u02` is free.
- New: `where1736.py <arm> [text|first-last]` writes rows/WHERE-<letter>-vs-A.txt in the look folder (3x3 luma grid and
  grey-frame PCC at frames 0/8/24/120). sol6: seed 43 darker in the top third by 70-114 levels at frames 0-24 (another
  picture), seed 42 right third by 18-36 at frames 8-24, seed 44 brighter until frame 24, darker at 120 (bottom centre -50).
- Next: send the where-in-the-picture ROWS note (sol6; D's PCC says whether the first forward decides the scene);
  then per arm as jobs finish: fetch1736.sh, rows1736.py, pic1736.sh, bgsheet1736.py, look1736.py, one ROWS note;
  job e (first+last s42/s43: stock + sol6, warm-up token `wex4s-n243-f6-e-s44-r3`); VBench rows of sol6 (post/vb/*.log);
  o692 progress/receipt; result.json.

## 00:03 PST 12-13 (run 6821, after the 5th compaction)
- Job d (yyz2-d35u02, tree a03c58046a92, lock from 23:45 PST, 376 s, rc 0), seeds 42 / 43 / 44, call = text encode to decode:
  same-job stock 13.88 / 13.92 / 13.96 s; sol6t10 (tau 1.0) 9.72 / 9.75 / 9.89 s (1.345-1.349 s a forward);
  sol6lofi 9.34 / 9.37 / 9.54 s (1.287-1.291 s a forward). Rows: /home/smarton/fasth3/data/flash-sol/post/after-rows-d.txt.
- sha256: sol6lofi clips = sol6 clips by bytes on seeds 42, 43, 44 (LoFi does nothing under Sol's kernels); same-job stock
  (r3) = earlier stock by bytes. So pic1736.sh now skips arm sol6lofi (prints PIC1736_END rc=0): its lines are sol6's.
- Sent: ROWS note "flash-sol seconds, tau 1.0 and LoFi under his setting" (scratch/note-rows-d.txt), 00:01 PST.
- Running detached: chain after1736 (log tt-project/state/runs/6821/after1736.log; markers AFTER1736_*), waiting for pic1736d1
  (first-forward-dense rule table; log pic1736d1.log in the same run folder; it waits for the lane lock, shared with task 1735's chain).
  Then: tau 1.0 rule table, job e (first+last seeds 42, 43, stock and sol6), its table, look folder, where files, VBench.
- Coordinator's word (23:39 PST): do not stand behind task 1735's chain over about 10 min at a time; second box yyz2-c21u08
  (older tree: stock in the same job, name its commit). Not used yet: nothing of mine was a device job in the queue after job d.
- Next step on wake: grep 'AFTER1736_\|PIC1736_' in both logs; per arm with a table one ROWS note (every line per seed, frames and
  region from rows/WHERE-<letter>-vs-A.txt, same scene or not, gap / reconcile / background lines, "No person watched");
  tables: post/RULE-fl1736-{sol5d1,sol6t10}-vs-fl1736-stock.txt, first+last post/QUAL-fl1736-sol6-vs-fl1736-stock-ex4s-n243-f6-e.txt;
  then scratch/mk_result.py with an updated extra json (scratch/extra-wait.json is the last one), obligation o692 receipt when final.
- Clock fix: the entry above was written at 23:58 PST 12-12 and the job d ROWS note went out at 23:57 PST (not 00:01 / 00:03).
- 23:59 PST: pic1736d1 holds the lane lock since 23:58 PST (rows job about 9.5 min): first-forward-dense rule table likely 00:08 PST,
  tau 1.0 table likely 00:18 PST (conservative 00:35 PST). Hand-off `waiting` wakes on AFTER1736_PIC_sol6t10 so both ROWS notes
  go out before the 00:45 PST note; after that wake wait on AFTER1736_TABLES_END (job e, first+last table), then AFTER1736_END (VBench).

## Run 6841 (from 00:11 PST 12-13): the order of 00:22 PST (message id 5154): arm D first
- Done before it: RULE-ADDENDUM.md 00:14 PST section (7062bbf5ca33); the tau 1.25 all-6 text verdict note sent 00:18 PST;
  detail1736.py (sharpness, hair- and edge-scale, frames 8 / 24 / 120).
- 00:22 PST order: arm D (sol5d1, first forward dense, tau 1.25) is the arm to push. Wanted, D first: the full rule on
  first+last seeds 42-44 against stock from the same noise (plus last frame against the end picture) and on text seeds
  42-44, VBench per seed; notes starting 'ROWS flash-sol first-dense first+last:' and 'ROWS flash-sol first-dense text:'.
  Then the all-6 arm's first+last rows; whether its lower VBench imaging is the picture or the faster camera (a
  still-camera prompt, stock and all-6, seeds 42-44, one job, or frames where both move alike); Console columns once
  /home/smarton/fasth3/data/console-lines/DONE exists (never hold rows for it). 00:25 PST: stay on the Beanfield lanes;
  no lock within about 10 min: yyz2-d30u08 or yyz2-c21u08 with stock in the same job (neither has tree a03c58046a92 or
  the t1736 kit staged; both were held at 00:23 PST).
- 00:26 PST: stopped my chains fl1736, novid1736 and pic1736d1 (run 6821; its text tables were in, its 430 MB video
  fetch stood in the lock queue). Started chain `fd1736` (fd1736.sh; log state/runs/6841/fd1736.log): job f = stock
  (warm + seed 44 again) and sol5d1 first+last seeds 44, 42, 43 in one job; fetch; seconds (post/after-rows-f.txt);
  D first+last table -> marker FD1736_TABLE_D_FL (post/RULE-fl1736-sol5d1-vs-fl1736-stock-ex4s-n243-f6-e.txt);
  all-6 first+last table -> FD1736_TABLE_S_FL (post/RULE-fl1736-sol6-vs-fl1736-stock-ex4s-n243-f6-e.txt); pairs, look,
  where; raw scoring clips only (rawget) and VBench of D first+last, D text, all-6 first+last -> FD1736_VB; FD1736_END.
- A pair's QUAL/RULE file without a case name is rewritten by each rows job of that pair. D's text tables are kept as
  post/QUAL- and RULE-fl1736-sol5d1-vs-fl1736-stock-mos-n243-f6-t.txt (same noise: OVER on 10 seed reads, 6 means:
  first frames up to 4.3 grey levels darker on seeds 44 and 42, swim and camera on seed 44).
- D text by the addendum (addendum1736.py sol5d1 D; arm on its own against stock's range, no allowance): holds pulse,
  held frames, hair-scale sharpness at all three frames, edge-scale at frames 8 and 24; misses flicker on seed 44
  (10.81 against the worst stock seed 10.28), swim on seed 44 (0.824 against 0.642 px a frame) and edge-scale sharpness
  at frame 120 on seed 42 (5.69 against 5.90). VBench of D text: not scored yet (raw clips come with rawget).
- First+last seconds so far (job e, same box and tree): stock 14.93 / 14.63 / 15.06 s (seeds 42 / 43 / 44).
- Not done yet: the still-camera pair (item 3), the tau 1.0 text table (arm sol6t10 rendered, rows job not run),
  Console columns, the README lines for D first+last, result.json.
- 00:31 PST: job f got the lane lock. 00:33 PST: two more detached jobs of run 6841:
  `alike1736` (alike1736.sh + alike1736.py; item 3: frames where stock's and the all-6 arm's text clips move alike,
  camera speed by phase correlation, within 10 %: seed 42 43 frames, seed 44 47 frames, seed 43 only 4 (all-6 moves
  17.2 against 8.4 px a frame: no cut); cuts and all-frame controls at crf 4 in post/alike/, VBench imaging_quality
  logs post/vb/fl1736-<arm>-mos-s<seed>-alike-iq.log and -allfr-iq.log; marker ALIKE1736_VB) and
  `fdvb1736` (fdvb1736.sh: raw scoring clips and VBench of D text now, D first+last after FD1736_TABLE_D_FL, all-6
  first+last after FD1736_TABLE_S_FL; markers FDVB1736_D_TEXT, FDVB1736_D_FL, FDVB1736_S_FL in
  state/runs/6841/fdvb1736.log; VBench logs post/vb/fl1736-<arm>[-ex4s-n243-f6-e]-s<seed>-fast.log / -ms.log).
- First+last seconds, job e: all-6 11.11 / 10.80 / 11.21 s against stock 14.93 / 14.63 / 15.06 s (seeds 42 / 43 / 44).
- Next: read post/after-rows-f.txt (D first+last seconds), the D first+last RULE table, `addendum1736.py sol5d1 D`
  again once D's text VBench is in; send 'ROWS flash-sol first-dense first+last:' and 'ROWS flash-sol first-dense
  text:'; then the all-6 first+last note, the alike reading, Console columns if DONE exists, README lines, result.json.

## State at 00:48 PST 12-13 (run 6841, after the 5th compaction)

Done and sent:
- Item (3) of message id 5154 (all-6 imaging: picture or camera): note sent ~00:40 PST, "it is the picture".
  Imaging on frames moving alike: seed 42 0.5501 vs stock 0.6388 (43 frames), seed 44 0.5932 vs 0.6867 (47 frames),
  seed 43 only 4 frames alike, no reading. Files: post/alike/alike.txt, post/vb/*-alike-iq.log, *-allfr-iq.log.
- 'ROWS flash-sol first-dense text:' sent 00:47 PST; text in /home/smarton/fasth3/private/flash-sol/rows/TEXT-VERDICT-D-first-dense.txt.
  Verdict: D keeps stock's scene 3 of 3 but misses swim (seed 44, +0.182), flicker (seed 44, +0.53), edge-scale f120 (seed 42, -0.21).
  VBench per seed for D text NOT yet in it (fdvb1736 scores it; marker FDVB1736_D_TEXT): owed in the first+last note.
- Where/when reading of the missed text lines: scratch/misswhere.py, scratch/misswhere.sh (log in the run folder, figures in the note).
- 00:40 PST update (move CPU measures off the lane): not done, said why in an `update:` note (the rule's tools read the
  lane's frame packs, ~380 MB a clip; mp4s do not do). Rows job stays on the lane.

Seconds, first+last (yyz2-d35u02, tree a03c58046a92): D 11.39 / 11.42 / 11.75 s; all-6 11.11 / 10.80 / 11.21 s;
stock 14.93 / 14.63 / 15.06 s (stock seed 44 again in D's job f: 14.93 s). Author: 12.87 s.
D first+last reconcile (seed 42): 0.02 + 0.16 + 0.75 + 8.95 + 0.06 + 1.39 = 11.33 s against 11.39 s.

Still running (detached under run 6841): fd1736 (D first+last rows job on the lane since ~00:41 PST, then all-6
first+last rows, pairs, look, where, VB list), fdvb1736 (D text VBench, then D and S first+last VBench).

Next, in order:
1. FD1736_TABLE_D_FL in fd1736.log -> read post/RULE-fl1736-sol5d1-vs-fl1736-stock-ex4s-n243-f6-e.txt (+ QUAL twin)
   -> note 'ROWS flash-sol first-dense first+last:' (verdict first; line 7 LAST FRAME; seconds; gap vs 12.87 s and 8.0 s;
   reconcile; background; D text VBench per seed from `fasth3-cpu python addendum1736.py sol5d1 D`; "No person watched").
2. FD1736_TABLE_S_FL -> note 'ROWS flash-sol first+last:' for the all-6 arm.
3. /home/smarton/fasth3/data/console-lines/DONE -> Console columns for D and S (not there at 00:42 PST).
4. tau 1.0 text table (pic1736.sh sol6t10), lowest priority; else a continue: follow-up.
5. result.json via scratch/mk_result.py; obligations o692, o705 progress/receipt.

## State at 00:58 PST 12-13 (run 6841, after the 6th compaction)
- D (first forward dense) first+last table is in: OVER 31 seed reads, 13 means; D misses flicker, pulse, fur detail f8/f24,
  thin lines at the eyes on 3 of 3 seeds, fur f120 on seeds 42 and 44; holds luma, background, held frames, last frame
  (+0.7-0.9 dB closer to the end picture). No preset from D. Seconds 11.39 / 11.42 / 11.75 s against stock 14.93 / 14.63 / 15.06 s.
  Note text: /home/smarton/fasth3/private/flash-sol/rows/FL-VERDICT-D-first-dense.txt (send with `ttp note "$(cat ...)"`).
- Coordinator updates of 00:55 and 00:58 PST: (a) say in the first+last note whether D's seed-44 text misses (swim, flicker)
  stay on the frames where both clips move alike: scratch/alikefs.py 44 (detached alikefs1736, log in the run folder);
  (b) message id 5171 point 3: with D's first+last rows and VBench give the folder of its pair videos:
  /home/smarton/fasth3/private/flash-sol/pairs/ (text: pair-A-stock-vs-D-sol-first-dense-s4x.mp4; first+last:
  pair-A-stock-vs-D-sol-first-dense-first-last-s4x.mp4, made now by scratch/pairs-d-fl.sh, detached pairsdfl1736).
- Still running: fd1736 (all-6 first+last rows job, then table S, pairs, look, where, VB list), fdvb1736 (D text ms rows,
  then D and S first+last VBench).
- Next: 1 send the D first+last note; 2 VBench note for D (addendum1736.py sol5d1 D) with the pair folder; 3 all-6 first+last
  note after FD1736_TABLE_S_FL; 4 Console columns when /home/smarton/fasth3/data/console-lines/DONE exists; 5 result.json
  via scratch/mk_result.py (override d_fl, s_fl, takes, verdict, arms, d_outcome, d_result); tau 1.0 table as a follow-up.

## 01:24 PST 12-13, end of run 6841 (hand-off waiting on chain sw1736)
- Sent this run: D first+last rows (00:56), all-6 first+last rows (00:59, rows/FL-VERDICT-S-all-6.txt), D text VBench
  (01:02, rows/TEXT-VBENCH-D-first-dense.txt), Console row file + first sweep seconds (01:22).
- Console row file (message ids 5176, 5177): /home/smarton/fasth3/data/flash-sol/post/ROW-first-dense-for-console.md, 141
  lines, three rows (all-6 first+last, first-dense first+last, first-dense text). Its all-6 first+last VBench cells say
  "not scored yet": fill them from post/vb/fl1736-sol6-ex4s-n243-f6-e-s4x-{fast,ms}.log once chain fd1736 prints FD1736_END
  (run 6841's fd1736.log), then say so in a note.
- Forwards sweep (message id 5176): arms sol36, sol46, sol56 (tau 1.25, job g) and sol36t10, sol46t10, sol56t10 (tau 1.0,
  job h), first+last seeds 42-44, stock s42 re-rendered in each job (-r5, -r6). Addendum section written before the clips.
  Chain: tt-project/t1736/sw1736.sh, detached as sw1736 in run 6841 (log state/runs/6841/sw1736.log, markers SW1736_*).
  Job g: rc 0, 500 s, 01:09-01:18 PST. Seconds (call) seeds 42 / 43 / 44: sol36 12.39 / 12.04 / 12.07, sol46 13.05 / 12.75 /
  12.76, sol56 13.71 / 13.44 / 13.41, stock s42-r5 14.88 (load 11.5-16.7). Job h was running at 01:20 PST.
  After the jobs: post/after-rows-sweep.txt (seconds), tables post/RULE-fl1736-<arm>-vs-fl1736-stock-ex4s-n243-f6-e.txt
  (in place on the lane, ~10 min each), pairs private/flash-sol/pairs/pair-A-stock-vs-sweep-sol-forwards-N-6-tau-T-first-last-s4x.mp4,
  look folder (letters P Q R = 3-6, 4-6, 5-6 at tau 1.25; X Y Z at tau 1.0).
- Lane ledger entry 9867 (six env files + run1736.sh arm list), expires 12-20.
- Next run: 1 read sw1736.log; a table that failed: `PIC1736_NOVB=1 bash tt-project/t1736/pic1736.sh <arm> ex4s-n243-f6-e`
  again (detached; it resumes). 2 one note 'ROWS flash-sol forwards sweep:' with the best arm in the first sentence (the
  fastest that holds flicker, pulse and fur, else fewest reads over), per seed: seconds, flicker, pulse, fur and thin
  lines, luma, last frame, background; gap, reconcile, background lines; "No person watched"; README.txt lines; save the
  text under private/flash-sol/rows/. 3 all-6 first+last VBench into the row file. 4 Console columns when
  /home/smarton/fasth3/data/console-lines/DONE exists. 5 tau 1.0 text table (pic1736.sh sol6t10 mos-n243-f6-t), lowest.
  6 result.json via scratch/mk_result.py <run dir> done scratch/extra-6841.json (edit it first).
- Not done as the coordinator asked (01:10 PST point 3): the tables still run in place on the lane, not on yyz2-c31u02
  (frames are 5 G an arm and only on the lane). If the lane's lock holds the tables up, that route is the fix.

## 01:30 PST 12-13, run 6841, after the 01:22 PST update (message id 5185: flicker and pulse on equal encodes)
- Console row file: all-6 first+last VBench cells filled (no open cell), and a line that names the encode of every figure
  (delivered export crf 17; frame-0 / last-frame / correlation lines from lossless frames). Note sent 01:28 PST:
  private/flash-sol/rows/FL-VBENCH-D-and-S.txt (both arms level with stock on first+last, largest gap 0.0036).
- eq1736.sh (commits c44f2ac22cb5, dc7888dd9b33): re-encodes arm and stock raw clips at crf 23 (same x264 line), reads
  method.py static_text / static_leaves and pulse1432.py still amp, writes post/eq23/EQ-<arm>.txt with both encodes.
  Running detached in run 6841: eqa1736 (sol6, sol5d1; log eqa1736.log) and eqsw1736 (the six sweep arms, each after its
  SW1736_TABLE line; log eqsw1736.log, markers EQ1736_GO / EQ1736_ARM / EQ1736_END). The stopped eqs1736 was its first try.
- The sweep note gives flicker and pulse twice per arm and seed: as delivered (crf 17, from the RULE table) and at crf 23
  (from post/eq23/EQ-<arm>.txt), each column named by its encode; detail and sharpness lines only on the delivered clips.
  The best-arm sentence is judged on the delivered clips by the addendum (written before the clips); say beside it
  whether the crf 23 read changes it.
- Order o711 (message id 5191, voice overhead table, owner task 1749): names no Flash work; nothing changed here for it.
- yyz2-c21u08: not to be used until Quad says it is clear.
- Hand-off: retry_when = ttp detach --check on sw1736.rc and eqsw1736.rc (run 6841).

## 02:12 PST 12-13, run 6896 (3rd compaction: state saved here)
- eqsw1736 (run 6841) ended rc=1: the sweep arms' raw clips were only on the lane. eqsw2-1736.sh (commit 5e5aea57835a)
  fetches them, then runs eq1736.sh per arm; started detached 02:03 PST in run 6896 (eqsw2-1736.log / .rc; markers
  EQSW2_FETCH, EQSW2_ARM <arm> rc, EQSW2_END bad=). It queues behind eqa1736 (run 6841, sol5d1). Likely done 03:25 PST.
- Sweep note SENT about 02:10 PST: private/flash-sol/rows/FL-SWEEP-forwards.txt. First sentence: no sweep arm holds
  flicker, pulse and fur on first+last, so no preset; by the 01:04 PST addendum the best arm is SOL on forwards 5-6 at
  tau 1.0 (9 seed reads / 6 means over; 13.90 / 13.57 / 13.59 s against stock 14.96 / 14.63 / 14.93-15.06 s), its
  flicker still over on 3 of 3 seeds. Reads over per arm (seed reads / means): sol36 22/10, sol46 25/11, sol56 13/10,
  sol36t10 16/12, sol46t10 11/9, sol56t10 9/6 (post/SWEEP-compact.txt). Seconds: post/after-rows-sweep.txt.
  Tau moves the flicker more than the count of sparse forwards. All-6 at crf 23 stays 1.7-2.0 times stock.
- eqnote1736.py: `python3 tt-project/t1736/eqnote1736.py <out>` makes the equal-encode table (crf 17 beside crf 23,
  arm / stock per seed) from post/eq23/EQ-<arm>.txt; last line `EQNOTE1736 done=<n> pending=<m>` (8 arms).
- pic6t10-1736 (run 6896, detached): `pic1736.sh sol6t10 mos-n243-f6-t`, the tau 1.0 all-6 text table and VBench
  (seconds known: 9.72 / 9.75 / 9.89 s). Log / rc in run 6896.
- Box hours: jobs g (514 s) and h (517 s) already on record (send1736.sh). Nothing owed.
- Console columns: /home/smarton/fasth3/data/console-lines/DONE absent at 02:04 PST.
- NEXT WAKE: 1 `grep EQSW2_ tt-project/state/runs/6896/eqsw2-1736.log`; then
  `python3 tt-project/t1736/eqnote1736.py /home/smarton/fasth3/private/flash-sol/rows/FL-SWEEP-equal-encode.txt`,
  check `EQNOTE1736 done=8 pending=0`, send as one note 'ROWS flash-sol forwards sweep, equal encodes:' that says
  whether crf 23 changes the best-arm sentence; README.txt line. 2 `grep PIC1736_ .../6896/pic6t10-1736.log`, read
  post/RULE-fl1736-sol6t10-vs-fl1736-stock*.txt and its VBench against stock's range over seeds 42-44; one short note.
  3 Console better / level / worse columns if console-lines/DONE exists, else a follow-up. 4 `ttp obligation receipt`
  o692 and o705. 5 result.json `done`: `python3 tt-project/t1736/scratch/mk_result.py <run dir> done
  tt-project/t1736/scratch/extra-6896.json` (edit the extra file first: takes, arms, tried, followups).

## 02:35 PST 12-13, run 6902

Done this run (no device job):
- Message id 5201: lane pass on yyz2-d35u02 (eqlane1736.sh, 34 s, 21 clips, bad=0), blx04 pass stopped by its own process group, six sweep EQ tables from the lane (eqlane_tab.py), 8-arm note built and sent (FL-SWEEP-equal-encode.txt, done=8 pending=0), ledger entry 9885. Every column: ffmpeg 4.4.2, x264 core 163 r3060; no row mixes hosts.
- Message id 5205: /home/smarton/fasth3/data/flash-sol/post/LINE-seconds.md written (the line, what records do not settle, facts per figure, reconcile, which is served) and its line sent as a ROWS note 02:32 PST. Cause: padded length 77824 (short prompt, my clips) against 79872 (served-length prompt, tasks 1738/1747), steady forward 2.13 against 2.27 s; both clocks are the pipeline call without export. The one check (both trees, one job, one box) is named, not run.
- Tau 1.0 all-6 text table sent as a ROWS note (17 seed reads, 9 means over; 9.72 / 9.75 / 9.89 s). Its VBench (pic6t10-1736, run 6896) had no rc at 02:30 PST.

NEXT WAKE (in order):
1. grep PIC1736_ tt-project/state/runs/6896/pic6t10-1736.log; VB lines in /home/smarton/fasth3/data/flash-sol/post/vb/ for sol6t10 text against stock's range over seeds 42-44; one ROWS note.
2. test -e /home/smarton/fasth3/data/console-lines/DONE: Console columns for our three rows (order o705), else wait on that test.
3. ttp obligation receipt o692 and o705; result.json done via scratch/mk_result.py with scratch/extra-6902.json (edit arms and summary first).

## 02:40 PST 12-13, run 6902, hand-off done

- pic6t10-1736 ended rc 0 at 02:30 PST. Tau 1.0 all-6 text VBench against stock (seeds 42 / 43 / 44): imaging 0.5496 / 0.5725 / 0.5849 against 0.6363 / 0.7395 / 0.6986 (under on every seed); background 0.9334 / 0.9361 / 0.9471 against 0.9130 / 0.9056 / 0.9204; subject 0.8951 / 0.8983 / 0.9050 against 0.8395 / 0.9169 / 0.8515; motion 0.9881 / 0.9884 / 0.9846 against 0.9870 / 0.9918 / 0.9858. Sent as a ROWS note.
- The seconds-line note went out at 02:30 PST (the entry above says 02:32).
- result.json of run 6902: done, built from scratch/extra-6902.json. Left as a follow-up: the two Console columns (order o705) once /home/smarton/fasth3/data/console-lines/DONE exists. Steps 1 and 3 of NEXT WAKE above are done except the o705 receipt.
