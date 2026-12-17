# Task 2062: ErosMax 4 + 1, 5 + 1 and 3 + 1 (colour step + second-pass sound) beside the served 8 + 3

No verdict of ours: ltx-rt-mac owns the criteria, the visual read and the verdict. Every clip is kept.
Luma lines are read on raw clips; the serving host corrects them for users. Against Console: not measured.

## Request keys of each arm (written before any render)

All arms: tree 0f426385c2fe2381ed95a535656dd03b070dac67 (the `serve:` line), build 91b739f8f40b, weights
erosmax-v1/v1t.safetensors with the learned upscaler, first + last picture (home.png as both), 10 s, 1344x768,
seeds 42-44, the prompt of task 2055. Serving's worker env: H3_SOL_ATTN=0 (dense), to_qkv hifi2, SDPA and FF-up
lofi, MINIMAX_H3_AGMM_MODE=balanced, H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1.
Per request: MINIMAX_H3_PROMPT_KEYFRAMES=1, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned,
MINIMAX_H3_LCM_DEVICE_STEP unset.

| arm | small + full | SAMPLER | LOWRES_STEPS | REFINE_STEPS | steps | colour step | second-pass sound |
|---|---|---|---|---|---|---|---|
| srv (8 + 3 as served) | 8 + 3 | lcm | 8 | 3 | 9 | no (not in the tree's table) | on, by the tree's table |
| fast31a / fast31x10 (fast 3 + 1 as served) | 3 + 1 | euler | 3 | 1 | 4 | on, by the tree's table | on, by the tree's table |
| e41 / e41x10 | 4 + 1 | euler | 4 | 1 | 5 | on: MINIMAX_H3_REFINE_COLOR=const | on: answered in the job (T2062_SOUND_ROW=1) |
| e51 / e51x10 | 5 + 1 | euler | 5 | 1 | 6 | on: MINIMAX_H3_REFINE_COLOR=const | on: answered in the job (T2062_SOUND_ROW=1) |
| e31cs / e31csx10 | 3 + 1 | euler | 3 | 1 | 4 | on: MINIMAX_H3_REFINE_COLOR=const | on: T2062_SOUND_ROW=1 |

- On the serve tree fast 3 + 1 already has both: policy.py `REFINE_SOUND_ON` holds (3,3,1,"euler") and
  `REFINE_COLOR_CONST` holds the 1344x768 10 s first + last row of 3 + 1 Euler. So e31cs is fast 3 + 1 as served with
  the two set by key: the same settings; its difference from fast31a is run to run.
- 4 + 1 and 5 + 1 are in neither table. The colour step is a request key. The second pass's sound is not: serving
  them needs a `REFINE_SOUND_ON` row (4,4,1,"euler") / (5,5,1,"euler") on ltx-rt (a follow-up of a landing, not done here).
  In the job the driver answers `refine_sound_listed` with yes for a cell that sends T2062_SOUND_ROW=1.

## Jobs (planned for yyz2-c21u08; sent on blx04 through its broker, each 570 s, preemptable: see State)

- j1: srv, fast31a, e41, e51, e31cs; seeds 42-44 single clips, exported with sound (15 kept clips; about 449 s planned).
- j2: fast31x10, e41x10, e51x10: 10 requests at once each, seeds 42-51 (about 414 s planned).
- j3: fast31x10, e31csx10 (about 280 s planned).
- Cells: e41-s42..44 and e51-s42..44, e31cs-s42..44 from j1; e41-b10, e51-b10 from j2; e31cs-b10 from j3.
- No 8 + 3 at once on this box: task 2055's 14.03 s (blx04) is the only at-once 8 + 3 figure.
- A job that ends with 7 is sent again as <job>-<next try>; done-<cell> files skip what is finished.

## Kit

drive2062.py (cells, single clips), b10_2062.py (10 at once), run2062-box.sh (the job body), stage2062-box.sh
(job files, inputs, tree-0f426385c2fe as hard links of the lane's tree-d6bd9cd803a3 + 4 files), chain2062-box.sh
(j1 -> j2 -> j3, copy back to /home/smarton/fasth3/data/t2062/out/<job>, state file box-chain.state there).

## State (03:25 PST 12-17)
- Box: blx04, through its broker (coordinator update 03:11 PST: the route to yyz2-c21u08 is down, loopback forward
  refused; tests 03:05, 03:10, 03:14 and 03:19 PST, rc 255). Nothing of this task is staged on the lane (two stage
  tries failed at the first ssh, no ledger entry needed). yyz2-c31u02's route is down too.
- blx04 kit (copies in /home/smarton/fasth3/data/t2062/job/): run2062.sh (the job body: `bash run2062.sh <budget s>
  <job>-<try> [check]`, exit 0 done, 7 cut: send again, 6 failed, 3 missing file), blx04-submit.sh (the template,
  names changed, mode +x), chain2062.sh (`bash chain2062.sh <name> j1:3 j2:3 j3:3`), env2062.yaml. Tree
  /home/smarton/fasth3/data/t2055/tree-0f426385c2fe, build 91b739f8f40b. Collect-only check of j1, j2, j3 passed there.
- Chain running: detach name `t2062-blx04c` of run 8367 (`bash chain2062.sh c3 j1:3 j2:3 j3:3`), due 07:15, reason
  line as the coordinator wrote it. Log and rc: tt-project/state/runs/8367/t2062-blx04c.{log,rc}. State:
  /home/smarton/fasth3/data/t2062/{c3.state, chain.log, chain-steps.log, c3.done (the chain's rc)}; rows and clips:
  /home/smarton/fasth3/data/t2062/out/<job>/ (`done` when a job is whole).
- No device job of this task has been sent yet (03:22 PST): each submit is refused while task 2058's chain has a job
  running or waiting on blx04 ("1 other FastH3 job(s) already run or wait there"); the chain retries every 30 s, up
  to 600 times. Equal promised times (07:15): the first to retry between the other chain's steps goes.
- Earlier launches, all ended with nothing sent: `t2062-blx04` (c1: blx04-submit.sh was not executable),
  `t2062-blx04b` (c2: j1 only, stopped by me), `t2062-lane` (lane staging, failed at ssh). Cause of c2 and the lane
  try: the route test line printed the exit code of `date`, not of ssh, so the log said the route was up at 03:16
  and 03:17 PST when it was down (fixed: `; RT=$?`; a correction line is in chain-steps.log).
- First reply to note 66b2e2f9d47efc9b sent 03:21 PST (note id 8faeab0db2c47d56): box change, 3 jobs, about 19
  box-minutes, first pairs between 03:45 and 06:15 PST by estimate, rows by 07:15 PST.
- Read kit (copies of task 2055's, names changed): after2062.sh, gate2062.py, pairs2062.py, judge2062.py, secs2062.py,
  rows2062.py, pic2062.py, misses2062.py, crop2062.py, flk2062.py, flkframes2062.py, stage-pic2062.sh,
  stage-flk2062.sh, words2062.sh; PASS-LINES.md is task 2055's written lines, unchanged.

## State added 03:29 PST 12-17
- Chain c3 still waits at j1.1 (try 14, 03:27 PST): refused while task 2058's chain has a job running or waiting on
  blx04, and at 03:25 PST once because another owner's job waited in the broker. No device job of this task sent yet.
- Guest boxes and both Beanfield routes (yyz2-c21u08, yyz2-c31u02) are unreachable (Mac bridge route down since
  03:14 PST): blx04 is the only box; the remote CPU reads wait for yyz2-c31u02 or go one at a time through fasth3-cpu.
- New: localpairs2062.sh makes the playable pairs on the project host (pairs2062.py with the project python, then
  pic2062.py sheet through fasth3-cpu, one pair at a time, about 15 s a pair). /usr/bin/ffmpeg 4.4 with `-shortest`
  and a copied sound track cut a pair to 195 of 243 frames, so the script calls ffmpeg through a wrapper that leaves
  `-shortest` out. Test on task 2055's srv / fast31a seed 42: 1280x366, 243 frames, sound, labels readable.
  The pair carries the 8 + 3 clip's sound; each raw clip keeps its own.
- gate2062.py and secs2062.py were checked on task 2055's j1 rows ("gate j1 fast31a: ok"; one JSON row per arm).
- Obligation progress for o1128 and o1129 sent about 03:25 PST; next due by about 05:25 PST.
- on_pass_cmd is not used: the daemon may record a hand-off from it without a model wake (not checked).

## State added 03:42 PST 12-17 (run 8367 hands off here)
- j1 DONE: blx04 broker job 376, 03:28:56-03:33:59 PST, exit 0, `gate j1 fast31a e41 e51 e31cs: ok`. 15 clips with
  sound in /home/smarton/fasth3/data/t2062/out/j1 (clip-<arm>-s<seed>.mp4, arms srv fast31a e41 e51 e31cs).
- 12 pairs made (localpairs2062.sh; 1280x366, 243 frames, sound) in /home/smarton/fasth3/private/t2062/pairs/
  t2062-<arm>/<arm>-s<seed>.mp4 with stills; SHA256-raw-clips.txt there (15 lines). One still looked at (e41 s42 f24:
  labels and sides right). `ttp note "FIRST: ..."` sent 03:39 PST.
- Single-clip seconds of j1 (secs2062.py on out/j1/clips.jsonl; saved in /home/smarton/fasth3/data/t2062/read/
  secs-j1.jsonl; blx04, chip clock 1350, no trace misses; pipeline call without the export of 0.24-0.31 s):
  | arm | mean s | each seed | load1 | small fwd | full fwd (first) | denoise | enc / pic enc / sound / decode |
  |---|---|---|---|---|---|---|---|
  | srv 8 + 3 | 13.805 | 14.003 13.642 13.769 | 55.5 58.1 61.3 | 0.667 | 2.402 then 1.918 | 11.729 | 0.44 / 0.315 / 0.068 / 1.23 |
  | fast31a 3 + 1 | 6.494 | 6.46 6.55 6.473 | 56.5 55.0 53.0 | 0.654 | 2.419 | 4.503 | 0.396 / 0.293 / 0.057 / 1.222 |
  | e41 4 + 1 | 7.185 | 7.12 7.371 7.063 | 52.2 50.6 52.9 | 0.656 | 2.399 | 5.149 | 0.419 / 0.313 / 0.058 / 1.218 |
  | e51 5 + 1 | 7.805 | 7.852 7.741 7.822 | 49.0 47.6 46.7 | 0.659 | 2.398 | 5.825 | 0.378 / 0.301 / 0.057 / 1.215 |
  | e31cs 3 + 1 by key | 6.425 | 6.412 6.396 6.466 | 45.1 48.5 49.5 | 0.655 | 2.36 | 4.441 | 0.391 / 0.295 / 0.058 / 1.213 |
  The host was not clean (load1 45-61, not from this task). Run to run on the same settings: fast31a 6.494 against
  e31cs 6.425 (0.07 s). The full forward's first step (2.36-2.42 s) holds the upscale (0.31-0.35 s).
- Interim reply to note 66b2e2f9d47efc9b sent 03:40 PST (note id 48f4afd5986feb70; text in
  /home/smarton/fasth3/data/t2062/read/reply-interim.txt): clip and pair paths, one line per arm with seconds.
  Obligation progress o1128 and o1129 sent 03:40 PST; next due by 05:40 PST.
- j2 and j3 not sent yet: chain c3 (detach `t2062-blx04c`) retries every 30 s; refused at 03:34 PST (task 2058's job
  377), 03:37 PST (another owner's job waited) and 03:38 PST ("blx04 held by a live stream": users first).
- Not read yet on j1: the rows against PASS-LINES.md (after2062.sh), words, flicker, VBench. Scoring: every
  Beanfield host unreachable at 03:30 PST (`fasth3-score-bean up`: usable false), so the VBench device backend is not
  available; `fasth3-exabox-conn up` passed.

- 03:42 PST: the local reads of j1 run detached (`t2062-readj1` of run 8367: `AFTER_PARTS=local after2062.sh j1 fast31a
  e41 e51 e31cs`: pairs files, background stability, crops; log and rc tt-project/state/runs/8367/t2062-readj1.{log,rc};
  outputs /home/smarton/fasth3/data/t2062/read/<arm>/). Started while blx04 was held by a live stream and no job of
  this task ran. After it: `AFTER_PARTS=remote` (clip rows, sheet, flicker on yyz2-c31u02, scoring, judge, seconds)
  when the routes answer; else the clip rows and flicker one at a time through fasth3-cpu, never beside a timed job.

- 03:52 PST (run 8375): j2 DONE: blx04 broker job 380, 03:42:48-03:48:51 PST, exit 0, AICLK 1350, no trace misses,
  10 at once each on seeds 42-51 (driver queue, one worker, back to back; to ready video / 10; device end / 10):
  fast 3 + 1 6.860 s (6.788), 4 + 1 7.475 s (7.411), 5 + 1 8.152 s (8.082); load1 43.4 / 36.9 / 33.2 (host not clean,
  not from this task, but our local reads of j1 ran until 03:44:43 PST inside the fast31x10 block 03:43:49-03:45:34).
  Timed clip walls in the batch: 6.567 / 7.202 / 7.866 s. Read: `python3 tt-project/t2021/read2021.py
  /home/smarton/fasth3/data/t2062/out/j2`. j3 (job 381) submitted 03:48:57 PST.
- 03:52 PST: both Beanfield routes still refuse, so the clip rows and flicker of j1 run on the project host: detach
  `t2062-reads` of run 8375 (`bash tt-project/t2062/localreads2062.sh j1 e41 e51 e31cs fast31a`; one read at a time
  through fasth3-cpu, waits while c3.state ends in a job line; log and rc tt-project/state/runs/8375/t2062-reads.{log,rc});
  outputs read/<arm>/rows-<arm>.jsonl, table-<arm>.md, flk-<arm>.jsonl, judge-<arm>.txt. VBench (device backend on
  yyz2-c21u08) and the words reader (faster-whisper on yyz2-c31u02) have no route: say so on the rows.
- Box-hours: the chain books each job itself; job 376 is booked twice (once by the chain, once by hand in run 8367).

## Next step
0. Reads on j1 now (the local parts): they run 4 threads at nice 19 on cores 16-23 through fasth3-cpu. First look at
   `tail -n 3 /home/smarton/fasth3/data/t2062/chain.log`: if a job of this task runs on the device, wait for its
   `out/<job>/done`. 5 + 1 at once is expected near 8.0 s, so if j2 starts while our reads run, say so on its row;
   j3 times fast 3 + 1 at once again, which shows the effect.
1. When j1 is done (`/home/smarton/fasth3/data/t2062/out/j1/done`): `python3 tt-project/t2062/gate2062.py
   /home/smarton/fasth3/data/t2062/out/j1 fast31a e41 e51 e31cs`; pairs first:
   `bash tt-project/t2062/localpairs2062.sh j1 fast31a e41 e51 e31cs` (12 pairs, 3-4 min: run it detached or two arms a
   call) into /home/smarton/fasth3/private/t2062/pairs/t2062-<arm>/ (raw clips' sha256 in SHA256-raw-clips.txt there);
   look at one still of a pair, then `ttp note "FIRST: ..."`.
2. Reads: `T2062_STAMP="blx04 12-17 0f426385c2fe" AFTER_PARTS=local bash tt-project/t2062/after2062.sh j1 fast31a e41
   e51 e31cs` (the remote parts need yyz2-c31u02's route; if it stays down those CPU reads go one at a time through
   harness/bin/fasth3-cpu here; no CPU job on yyz2-d26u08 03:45-08:15 PST). VBench: `fasth3-score --device --list`
   (exit 75: no scoring route now, say so on the rows). Per seed: does the 8 + 3 clip have the invented background too.
3. After j2 and j3: batch rows with tt-project/t2021/read2021.py (10 at once, e2e/10), secs2062.py, chip clock and
   load1 from each run log, box named on each seconds row; run-to-run figure from the two 3 + 1 blocks with the same
   settings (fast31a, e31cs); reconcile and gap lines (8.0 s target, message id 3131).
4. Second reply to note 66b2e2f9d47efc9b with the rows, the pairs folder and the result paths; receipts for o1128 and
   o1129; result.json with `message`, `cells`, `no_push`.
- A landing of 4 + 1 or 5 + 1 would need REFINE_SOUND_ON rows (4,4,1,"euler") / (5,5,1,"euler") and a colour row or
  the key MINIMAX_H3_REFINE_COLOR=const (a follow-up, not part of this task).
