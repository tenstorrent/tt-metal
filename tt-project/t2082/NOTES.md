# Task 2082 notes (hedgehog first + last + voice: which request input loses the voice on HyperFlow 8)

State at 16:38 PST 12-17 (run 8494).

## Done
- Kit: driveS2082.py (made by scratch/mkdrive.py from ../t2080/driveA2080.py), jobS2082.sh (scratch/mkjob.py from
  ../t2080/jobA2080.sh), blx04-submit.sh, env2082.yaml, job-s1.spec, chain2082.sh. Copies in /home/smarton/fasth3/data/t2082/kit.
- Inputs in /home/smarton/fasth3/data/t2082/in (ex4-first.png, ex4-last.png, prompt-1785.txt, voiceA.wav, voice-m6p4.wav = voice.wav x 0.47863).
- Arms (driver's ARMS table): J = job 432's request; K = task 1785's; P, L, V, E = job 432's with one input swapped
  (prompt, level -6.4 dB, voice file A, pictures); Kp, Kl, Ke = task 1785's with one input swapped to job 432's.
- Job 1 (spec job-s1.spec, 15 clips, 570 s budget) sent 16:35 PST through `ttp detach chain2082-s1`; the broker's
  users-first check refuses it while another owner's job waits; the chain retries every 90 s (60 tries).
  rc file: tt-project/state/runs/8494/chain2082-s1.rc ; chain log: /home/smarton/fasth3/data/t2082/kit/chain2082.log
  output: /home/smarton/fasth3/data/t2082/out/s1/{rows.jsonl,frames/*.yuv,sound/*-raw.wav}

## Next
1. low-files read (CPU only): task 1785's served HyperFlow 8 file and /home/smarton/chat-run/master-1217/console/hh/s42.mp4
   (read only): crops at frames 15-19 and 32-36 for rail (1190,1326,219,261) and reel (620,681,428,462), ffprobe settings.
2. After job 1: rows.jsonl (K frames sha against task 1785's ada344c9..., J against job 478's e2b5995f97d0), sound rows
   with task 2073's reader on yyz2-c31u02 (as ../t2080/scratch/sound2080.sh), 17-frame rows with ../t2080/scratch/phase17.py,
   then `ttp note "FIRST: ..."`.
3. Job 3: Flash ref2va_bf16 dense with the restoring swap (seeds 42-44) + unchanged control seed 42 (frames sha 3531904d5342147f).
4. ROWS note, obligation o1133 progress + receipt (milestone voice-factor-rows), result.json (message key = chat text, no_push).

## State 16:45 PST 12-17 (after the low-files read; job 1 still not on the device)

Job 1 (`job-s1.spec`, 15 clips) is in the detached chain `chain2082-s1` (rc file
`tt-project/state/runs/8494/chain2082-s1.rc`, log `/home/smarton/fasth3/data/t2082/kit/chain2082.log`).
The users-first check refuses the submit while another owner's job waits in blx04's queue (tries 1-6,
16:35-16:43 PST); the chain retries every 90 s, 60 tries. Never bypass it.

### low-files cell (CPU only; tools `scratch/low2082.sh`, `scratch/low2082.py`, task 2080's phase17.py, task 2075's crops2075.py)

Rows: rail | reel, each: peaks on 17k of 14, lag-17, 2nd difference at 17k / elsewhere.
- Task 1785's served HyperFlow 8 files (voice kept, likeness 0.76 / 0.68 / 0.70),
  `/home/smarton/fasth3/data/ref-cells-base/media/hf-va-ref/clips/va-s4{2,3,4}.mp4`
  (x264 core 165, ultrafast-like, crf 20, Constrained Baseline, 5.15 Mbit/s, 243 frames):
  s42 12, 0.865, 1.493 / 0.497 | 12, 0.852, 2.445 / 0.863
  s43 11, 0.883, 1.554 / 0.500 | 13, 0.843, 2.444 / 0.902
  s44 12, 0.842, 1.554 / 0.483 | 0, 0.217, 2.502 / 1.596 (the reel moves more in s44)
  => NOT low: the 17-frame step is in these files, close to job 478's export-default rows
  (13, 0.878, 1.576 / 0.478 | 11, 0.812, 2.452 / 0.897).
- The low row "rail 0.158 / 0.137, reel 0.814 / 0.470" is task 2075's tag `hf8-serving`: serving's HyperFlow
  clip of this scene, first + last, NO voice, made by serving through its public door
  (`/home/smarton/chat-run/master-1217/hyperflow/hedgehog/s42.mp4`, manifest: "ltx_cases ex4, fl2v 10 s";
  x264 core 163, High, cabac, deblock 1:0:0, crf 17, 4.13 Mbit/s, 244 frames). Read here:
  3, 0.227, 0.175 / 0.135 | 1, 0.316, 0.611 / 0.480. It is not task 1785's file.
- Console `/home/smarton/chat-run/master-1217/console/hh/s42.mp4` (x264 core 163, High, veryfast-like,
  deblock 1:-1:-1, 3 B-frames, crf 23, 1.52 Mbit/s): 0, 0.011, 0.457 / 0.300 | 2, 0.019, 0.929 / 0.411
  (= task 2075's `console-lx-t2058-s42` row; the 0.319 / 0.095 row is its other Console file `console-lx-ttc-s42`).
- Job 478 raw frames: 14, 0.941, 2.246 / 0.972 | 13, 0.872, 3.369 / 1.465 (reproduces the record).
- Looked at the context pictures (`/home/smarton/fasth3/private/t2082-low/<tag>-ctx-{rail,reel}.png`): in task
  1785's file and in the Console file the rail box sits on the bar under the price sign (with its hook) and
  the reel box on the top edge of the reel's dark grip; both are still at frames 16, 120 and 241 (static camera;
  only the ear, the hand move outside the boxes). Edge strength 20.9-21.8 in all files: no blur difference.
- Explains: task 1785's files are not low at all (wrong attribution). For serving's clip and Console: sharp and
  still, but no step in the frames; a like encode keeps the reel step in our clips (9-12 peaks at crf 17-20), so
  the encode alone does not explain it. Why their frames carry no step stays NOT KNOWN without raw frames
  (no second request to Console).

### Next step
1. Check the chain (`tail -2 /home/smarton/fasth3/data/t2082/kit/chain2082.log | cut -c1-200`). When job 1 has
   run: `/home/smarton/fasth3/data/t2082/out/s1/rows.jsonl`; sound rows with task 2073's reader on yyz2-c31u02
   (as `../t2080/scratch/sound2080.sh`), 17-frame rows with `../t2080/scratch/phase17.py --brief` per arm,
   then the `FIRST:` note.
2. Job 3 (Flash) kit: add the restoring-swap arm to a copy of `../t2080/drive2080.py` / `job2080.sh` phase b.

## State at 17:08 PST 12-17 (after the 6th compaction)

- Job 485 (spec job-s1.spec) failed in 0.5 s, exit 1, no device use: `jobS2082.sh: line 52: O: unbound variable`.
  Cause: the apostrophe in `${1:?name of the job's folder}` (line 15) opened a quoted string that ran to line 52.
  Fixed in jobS2082.sh, jobF2082.sh, scratch/mkjob.py, scratch/mkjobF.py; both script heads then ran to the end
  off-device. Jobs used: 1 of 4.
- Coordinator update 16:56 PST: (1) blx04 stays the route (yyz2-c21u08 has no HyperFlow 8 or Flash ref2va weights);
  (2) arm N = HyperFlow 8 on job 432's request with the voice removed (first + last only), raw frames kept,
  17-frame rows on rail and reel: added to driveS2082.py (ARMS "N", voice None; its sound is kept when the
  pipeline returns one, never required) and to jobS2082.sh's completeness check; (3) the low-files finding is
  posted in chat already: carry it as one line in the ROWS note. Voice rows announced as likely 18:30 PST.
- Job s2 = blx04 job 489, submitted 17:01 PST (spec job-s2.spec, 16 clips: K,P,L,E,Kp,Kl,Ke,V,J on seed 42, P,L,E on 43 and 44, N:42 last) is in the
  detached chain `chain2082-s2`: rc tt-project/state/runs/8494/chain2082-s2.rc, chain log
  /home/smarton/fasth3/data/t2082/kit/chain2082.log, output /home/smarton/fasth3/data/t2082/out/s2
  (frames/hf8-swap-<arm>-s<seed>.yuv, sound/...-raw.wav, rows.jsonl, done). Task 2083's job 487 was on the device
  at 17:05 PST, so the chain waits its turn (one FastH3 job at a time).
- Flash kit (driveF2082.py, jobF2082.sh, job-f1.spec, scratch/mkdriveF.py, mkjobF.py, dryF.py) is written and
  dry-run off-device; job-f1.spec's clip list must be set to the restoring swap (seeds 42-44) plus J:42.

Next steps:
1. When s2 ends: rows.jsonl checks (K:42 frames sha256 must be ada344c9..., J:42 must start e2b5995f97d0),
   then `bash scratch/sound2082.sh s2` (sound rows on yyz2-c31u02, folder /mnt/raid/smarton/fasth3-t1735/t2082,
   listening copies hf8-swap-<arm>-s<seed>-raw.wav) and the 17-frame rows
   (`python tt-project/t2080/scratch/phase17.py --brief <yuv>` per clip), a look at the frames, then the FIRST note.
2. Flash job f1 with the restoring swap, its rows, the ROWS note, the obligation receipt, result.json.
- Sound and step rows: `bash tt-project/t2082/scratch/sound2082.sh s2 hf8-swap` (then `f1 flash-swap`): listening
  copies, flac to yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t2082 (change ledger #11636, remove by the
  message-5106 rule at the end), reader rows, signal rows, phase17 rows, table
  /home/smarton/fasth3/data/t2080/sound/t2082/<name>/ROWS.txt (scratch/rows2082.py). The reader's per-line fields
  are against job 432's two lines; for arms with task 1785's one-speaker prompt (K, P, Kl, Ke) the table also
  counts the words of task 1785's line in the recognizer's text.

## State at 17:12 PST

- Job 489 (blx04, spec s2, HyperFlow 8) ended 17:10 PST: completed, exit 0, 16 rows in
  /home/smarton/fasth3/data/t2082/out/s2/rows.jsonl (arm N ran).
- Arm K (task 1785's request, seed 42): frames sha256 ada344c95bac3452... = task 1785's seed-42
  frames byte for byte; likeness 0.7593, pitch 106.0 Hz, -23.3 LUFS, 0 samples at full scale,
  left against right 0.9775. The tree and the route did not change. 17-frame rows of K's raw
  frames: rail 14/14, lag-17 0.949, 2.251 / 0.976; reel 13/14, 0.908, 3.241 / 1.393.
- Sound reads: sound2082-b (9 clips, seed 42) ended 17:11 PST; next: sound2082-c for the other 7
  clips (same command, new detach name), then read
  /home/smarton/fasth3/data/t2080/sound/t2082/s2/ROWS.txt per arm.
- Next: contact sheets (scratch/look2082.py), FIRST note, set job-f1.spec's clip list to the
  restoring swap on seeds 42-44 plus J:42, copy to the kit, chain2082.sh f1, sound2082.sh f1
  flash-swap, ROWS note, receipt of milestone voice-factor-rows, remove the yyz2-c31u02 folder
  (ledger 11636), result.json.
- Jobs used: 485 (failed in 0.5 s, no device use), 489. Left: the Flash job and one spare.

## State at 17:22 PST (8th compaction: finish the ROWS note, then hand off)

- Job 489 (blx04, HyperFlow 8, 16 clips) read in full: `/home/smarton/fasth3/data/t2080/sound/t2082/s2/ROWS.txt`
  (16 clips; `ROWS-b.txt` is the earlier 9-clip table of seed 42). FIRST note posted about 17:14 PST.
- Likeness to job 432's voice.wav, seed 42: K 0.76 (frames byte-equal to task 1785's clip), P 0.75, Kl 0.75,
  Ke 0.78 | J 0.04, L 0.05, E 0.08, V 0.06, Kp 0.07, N (no voice) 0.05.
  Seeds 43 / 44: P 0.73 / 0.70, L 0.04 / 0.07, E 0.03 / 0.04.
  So the prompt is the input that loses the voice (two-speaker prompt 0.03-0.08, one-speaker 0.70-0.78);
  pictures, voice level and voice file change nothing.
- 17-frame rows: the step is in every arm (rail on17 13-14/14, lag17 0.91-0.96), and in arm N without the
  voice (rail 13/14, 0.942). P-s44's reel region reads 4/14, 0.030 while its rail reads 14/14, 0.914: one
  region on one seed, the rabbit moves over the reel with the one-speaker prompt; not a fall of the step.
- Job 491 (blx04, Flash ref2va_bf16 dense, 6 forwards): J:42 (control, frames sha 3531904d5342147f = job 432),
  P:42, P:43, P:44, K:42 rendered; out `/home/smarton/fasth3/data/t2082/out/f1/`. Read started 17:20 PST as
  detach `sound2082-f` -> `/home/smarton/fasth3/data/t2080/sound/t2082/f1/ROWS.txt`.
- Spare job (the 4th of 4) NOT sent: prompt split Q1-Q5 is ready in the repo (driveS2082.py, driveF2082.py,
  jobF2082.sh, prompts in `/home/smarton/fasth3/data/t2082/in/prompt-432-*.txt`, `prompt-1785-*.txt`) but the
  kit copies under `/home/smarton/fasth3/data/t2082/kit/` are not updated and no spec is written.
- Next: read f1/ROWS.txt, contact sheet of the Flash frames, ROWS note, obligation receipt
  (`--milestone voice-factor-rows`), remove `/mnt/raid/smarton/fasth3-t1735/t2082` on yyz2-c31u02 by the
  message-5106 rule, `ttp machines change close 11636`, result.json.

## Final state at 17:27 PST (hand-off)

(The section above was written at 17:19 PST, not 17:22; the Flash read started 17:19 PST.)
- Flash job 491 read: `/home/smarton/fasth3/data/t2080/sound/t2082/f1/ROWS.txt`. Likeness to job 432's voice.wav:
  J:42 control 0.02 (frames sha 3531904d5342147f = job 432; -9.2 LUFS, 1 sample at full scale, 281 Hz),
  P:42 / 43 / 44 = 0.02 / 0.06 / 0.06 (203-246 Hz, -11.4 to -11.7 LUFS, 1 sample at full scale each, line
  9 / 10 / 11 of 11 words with invented words), K:42 (task 1785's whole request on Flash) 0.06.
  So the prompt swap that restores the voice on HyperFlow 8 does not restore it on Flash; no request tested does.
- Flash 17-frame rows: rail 14/14, lag17 0.95-0.96 in all five; reel low in K:42 (2/14) and P:42 (3/14).
- Flash frames looked at: `/home/smarton/fasth3/private/t2082-look/flash-swap-sheet-0.png`.
- ROWS note written 17:25 PST (`scratch/rows-note.txt`); receipts recorded for milestones voice-factor-rows and
  flash-prompt-swap-rows of obligation o1133.
- yyz2-c31u02: my folder `/mnt/raid/smarton/fasth3-t1735/t2082` removed after the message-5106 checks
  (28 entries, all mine, no link, no mount inside, no process using it); change #11636 closed.
- blx04 jobs used: 485 (failed in 0.5 s, script quoting, no device use), 489, 491. The 4th was not sent.
- Left for a follow-up: (1) the prompt split Q1-Q5 on HyperFlow 8, seed 42 (arms in driveS2082.py; copy
  driveS2082.py to the kit by rename, write job-s3.spec from job-s2.spec with clip list
  Q1:42,Q2:42,Q3:42,Q4:42,Q5:42, send with chain2082.sh s3, read with scratch/sound2082.sh s3 hf8-swap; the
  reader folder on yyz2-c31u02 must be set up again); (2) why Flash does not hold the voice with any request.
