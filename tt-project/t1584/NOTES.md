# Task 1584: Flash text rung 109568, the other served shapes (notes)

Times are EST (America/Toronto). No code change, nothing goes to ltx-rt (no_push).

## Done
- 2026-12-08 23:55 EST: note to sulphur, id 2b332d860f0aa2d8 (the rung is on ltx-rt tip 632e733c6260, only 15 s 1344x768
  text was measured, rows for the other shapes follow; off switch MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load).
- Shape table on CPU: `tt-project/t1584/SHAPES.txt`, `shapes.json`, script `tokens1584.py` (commit 13158d913619).
  Rerun: `HF_HUB_OFFLINE=1 tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1584/tokens1584.py /home/smarton/fasth3/data/t1526/tree-632e733c6260`
- FIRST line sent (ttp note): six Flash text shapes pack into 103425..109568 tokens and take the rung:
  15 s and 14 s at 1344x768, 768x1344 and 1536x672 (all 1008 rows a frame). 15 s = 109151 tokens with the mo prompt
  (89 tokens), in range for prompts of 1..506 tokens; 14 s = 104055 tokens, in range for every prompt length.
  4-13 s and the ratios 4:3, 1:1, 3:4 are outside at any prompt length. 15 s 1344x768 was measured by task 1560.
  Five shapes are left to render: 15 s 768x1344, 15 s 1536x672, 14 s 1344x768, 14 s 768x1344, 14 s 1536x672.

## Order changes
- 2026-12-09 00:03 EST (coordinator, user msg 4346, order o634): renders moved from blx04 to exabox.
- 2026-12-09 00:13 EST (coordinator, turn 6005.7): VOID again. Exabox has no free node tonight. The five shapes render
  on blx04 through its broker: at most 4 preemptable jobs of at most 600 s, ONE FastH3 job in the broker at a time, a
  waiting job of another owner goes before our next one; we are second in line after task 1577's two jobs. Submit the
  first when no FastH3 job is queued or running in blx04's broker, or once
  `test -x tt-project/harness/bin/fasth3-blx04-turn` passes (then device-lint answers 75 while we must wait; the chain
  retries on 75 no faster than once a minute).
- Order o635 (user msg 4353): serve name is sulphur's to take from /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
  (serve: 14036f3c9c2f; next: tip ba296b215de6 once these five shapes pass). Write `ROWS` the moment the rows are in,
  one line per shape (seconds on and off, the look's verdict).
- What I changed for them: nothing was ever submitted to exabox or blx04 by this task before the plan below. Note to
  sulphur a8e78dfbf7cf6e75 (00:16 EST): which of the five shapes does its server offer; serve name 14036f3c9c2f; the tip
  waits only for these shapes; the ask to keep 632e733c6260 off serving boxes is taken back.

## Plan (blx04)
- Rendered commit: 632e733c6260 (the spec's; tree copy /home/smarton/fasth3/data/t1526/tree-632e733c6260, shared build
  /home/smarton/fasth3/data/builds/f1d42f712847). The tip ba296b215de6 adds one Python-only commit (video decoder at
  HiFi4, off key H3_VAE_DECODER_MM_FIDELITY=off): same rung code, same build key; say so in the rows.
- Driver `tt-project/t1584/drive_flash1584.py` (commit 575403f908a2): task 1526's driver, plan tokens with a size
  (`-z768x1344-`, `-z1536x672-`) and 345 frames. T1584_CONVERT stays unset on blx04.
- Runner `tt-project/t1584/run1584.sh` = `tt-project/t1560/run1560.sh` with the driver path changed:
  `run1584.sh <commit> <label> <budget<=570|check> <plan>`; label flashon* = served keys, flashoff* = plus
  MINIMAX_H3_AGMM_TABLE_FLOOR=0. Output /home/smarton/fasth3/data/t1526/out/<label>/ (results.jsonl, progress.jsonl,
  times.json, noise/, <label>-<token>.mp4, frames/*.yuv).
- Chain `tt-project/t1584/chain1584.sh` (chain_job, one job in the broker at a time, 4 jobs at most):
  job 1 flashon-t1584 and job 2 flashoff-t1584, plan
  `wmos-z768x1344-n362-f6-t-s44,mos-z768x1344-n362-f6-t-s44,wmos-z1536x672-n362-f6-t-s44,mos-z1536x672-n362-f6-t-s44`;
  job 3 on and job 4 off, the three 14 s shapes (n345 at 1344x768, 768x1344, 1536x672), each warm-up then row.
- Timing known from task 1560 job 338 (15 s 1344x768): load 85 s, first clip 228 s (encoder 28, denoise 76, audio 96
  cold, vae 28), warm row 26.1-26.4 s. A job has 530 s of driver time. A later new kind needs the driver's guard
  (170 s for 362, 165 s for 345) still left; clips a job does not reach are named not checked (14 s shapes last).
- After the jobs: rows (forwards x seconds + VAE + other = call_s) per shape and arm, same-noise check (noise/*.json),
  pairs off left / on right with the x8 frame-difference video below (lossless frames, x264 veryfast crf 17), TABLE.txt
  under /home/smarton/fasth3/private/flash/text-rung-shapes/, `ROWS` note, note to sulphur, obligation o569 receipt.

## The Flash look rule, lines 1-9, copied by command before any clip of this task is opened (never rewritten)
RULE flash (FastH3 task #1445). Written 2026-12-07 10:27 PST, before any frame of a HyperFlow Flash clip is opened.
Never rewritten: changes come only as dated addenda below the last line.

What is judged: HyperFlow Flash (VideoRebirthAI/hyperflow-h3-flash, fl2va_bf16) at its default 6 forwards, and at its
4- and 8-forward grids, on three arms:
  A = its author's branch as is (tenstorrent/tt-metal pshah/hyperflow-flash 4bf18ea1f153, python tree over a build of
      tt-metal main 87a83b29395d), at that tree's own defaults;
  S = the ltx-rt port as it would be served (its speed defaults named in every row);
  O = the ltx-rt port with each speed default of ours off.

## State at 00:30 EST 12-09 (chain built, launched)
- Files: `run1584.sh` (t1560's runner with this task's driver), `blx04-submit.sh` (t1560's copy), `chain1584.sh`
  (written by `tmp/mkchain.py` from t1560's chain), `drive_flash1584.py` (written by `tmp/mkdriver.py`; a new kind
  later in a process needs the measured seconds of the last such kind + 25 s once one was measured, else COLD_S).
- Arms and labels (outputs `/home/smarton/fasth3/data/t1526/out/<label>/`), commit 632e733c6260, seed 44, mo:
  on15 `flashon-t1584-15`, off15 `flashoff-t1584-15`: 15 s 768x1344 then 15 s 1536x672 (2 jobs an arm at most);
  on14 `flashon-t1584-14`, off14 `flashoff-t1584-14`: 14 s 1344x768, 768x1344, 1536x672 (1 job an arm; start only
  with 2 jobs left). 4 jobs in all; a job stopped by a preempt or kill with no new row clip does not count (twice).
- `run1584.sh ... check` passed for both plans; the off label shows MINIMAX_H3_AGMM_TABLE_FLOOR=0 in its load keys.
- Broker read about 00:24 EST: nothing running or queued (task 1577's jobs 350 and 357 ended).
- First launch (detach name chain1584) was refused at the submit by `bin/fasth3-blx04-last-resort` (rc 75: blx04 is
  the last resort, set FASTH3_BLX04_REASON). One exabox read at about 00:26 EST (bh_wan_machines: 5 nodes drained,
  2 allocated, 1 idle, 10 jobs pending, 1 running) agreed with the coordinator's 00:13 EST order, so the chain sets
  FASTH3_BLX04_REASON (line 15) and was started again as detach name `chain1584r` (pid 233703); I stopped my own
  first chain by pid (its `chain1584.rc` reads 143).
- blx04 job 359 (arm on15) submitted 00:27 EST. Wait check:
  `ttp detach --check tt-project/state/runs/6003/chain1584r.rc`.
- Chain: `ttp detach chain1584r --idle-ok "waits on the blx04 broker" -- bash tt-project/t1584/chain1584.sh 632e733c6260`;
  log `tt-project/t1584/chain1584.log`, jobs `chain1584.results`, end file
  `/home/smarton/fasth3/data/t1526/RESULT-1584.txt` (last line `CHAIN1584 DONE`).

## Exact next step
1. When the chain has ended: read RESULT-1584.txt and each label's `results.jsonl`, `progress.jsonl`, `noise/*.json`.
2. Rows per shape: seconds on and off as task 1560 counted (forwards x seconds + VAE + other = call_s), tokens, rung,
   job ids, host load; the same-noise check (noise sha256 on = off); the warm-up clip of each kind is not a row.
3. Pairs: off left, on right, labelled, the x8 frame-difference video below; lossless frames, x264 veryfast crf 17, no
   sharpen (adapt `tt-project/t1526/qual1526.sh`; run through `fasth3-cpu`); the look by the rule lines above;
   pairs and TABLE.txt to `/home/smarton/fasth3/private/flash/text-rung-shapes/`.
4. `ttp note "ROWS ..."` one line per shape; note to sulphur (checked shapes with seconds, unchecked ones; its answer
   to a8e78dfbf7cf6e75); `ttp obligation receipt o569`; result.json with `message`, `no_push`.

## State at 00:42 EST 12-09 (on15 rows in, off15 running, after-scripts waiting)
- blx04 job 359 (on15, label `flashon-t1584-15`): 00:27:36 to 00:31:45 EST, completed, exit 0, 237 s. Rows, rung on
  (served keys), commit 632e733c6260, seed 44, mo prompt, packed 109151 tokens, bucket 109568, box blx04:
  - 15 s 1536x672: call 26.359 s = 6 x 3.980 forwards (23.880) + set-up 0.205 + VAE 2.074 + encoder 0.002 +
    audio 0.072 + other 0.126; export 0.372 s; host load1 36.8; noise 0028930e5b34.
  - 15 s 768x1344: call 27.592 s = 6 x 3.984 forwards (23.904) + set-up 0.065 + VAE 3.196 + encoder 0.203 +
    audio 0.074 + other 0.150; export 0.380 s; host load1 43.3; noise 7ec1eb8fb340. Its VAE 3.2 s was read under a
    host load of about 40: say so beside it; the forwards match the 1344x768 twin (3.98 s).
- Still sheets of the two on clips (frames 0, 8, 24, 120, [240,] 361) in
  `/home/smarton/fasth3/private/flash/text-rung-shapes/stills/on15-*-sheet.jpg`, viewed at 00:40 EST: both render a
  sane scene (a man in a leather jacket walking past shop windows; portrait and wide framing fill the frame, no
  darkening, no smear, no garbage frame in the six frames looked at). This is a first look only, not the rule read.
- Job 361 (off15, `flashoff-t1584-15`): submitted 00:32:05 EST, waited 408 s behind ltx-host job 360 (another owner,
  left alone), running since 00:38:52 EST. Then on14 and off14 (1 job each), one in the broker at a time.
- `rows1584.py <on label> <off label>` (run from this folder with `python3 -I`): per token and arm the split
  call_s = 6 x forward + set-up + vae + encoder + audio + other, export, host load, noise sha, then `on - off`.
- `pair1584.sh <on label> <off label> <token> <out dir>`: `pair-<token>.mp4` (off left, on right, labelled; the x8
  frame-step video below each), `pair-<token>.txt` (PSNR, PCC, luma at frames 0, 8, 24, 120, last for on and off, x8
  difference means, start-noise equality). Runs its ffmpeg through fasth3-cpu itself.
- `after1584.sh` (detached twice from run 6003): `after1584a` (AFTER1584_L=15) starts when
  `/home/smarton/fasth3/data/t1526/out/flashoff-t1584-15/done` exists or the chain has ended; `after1584b`
  (AFTER1584_L=14) when the chain has ended. Each writes `rows-<L>.txt`, the pairs, `stills/still-<tok>-N.jpg` and
  `stills/crop-<tok>-f120.jpg` under `/home/smarton/fasth3/private/flash/text-rung-shapes/`, sends one seconds note
  ("look pending") and ends with `AFTER1584 DONE`. rc files: `tt-project/state/runs/6003/after1584a.rc`, `after1584b.rc`.
  The 15 s pair encodes may overlap the 14 s jobs (accepted for the 00:37 EST order: ROWS per shape at once); host
  load is in each row.
- Coordinator update of 00:37 EST (turn 6016.10): post `ROWS` per shape the minute its pair is read; lane
  yyz2-d30u08 once `/mnt/raid/smarton/fasth3-d30u08/READY` exists (run under `ttp lock yyz2-d30u08 -- <cmd>`, both
  arms of a pair in one run, at most 600 s, never a reset). Marker missing at 00:38 and 00:41 EST: pairs stay on blx04.
- First pass on task 1526's 15 s 1344x768 pair (script test): on and off differ strongly frame by frame (luma PSNR
  about 17 dB, PCC 0.67) with equal start noise: the two pad lengths give different pictures of the same scene, so
  the look reads measures, difference videos and crops, not pixel equality.

## Exact next step (replaces the list above)
1. `after1584a.rc` exists: read `rows-15.txt`, `pair-mos-z768x1344-n362-f6-t-s44.txt`,
   `pair-mos-z1536x672-n362-f6-t-s44.txt`, the stills and crops; judge by the rule lines (x8 difference means on
   against off, luma on against off within 1.0 grey level at frames 0, 8, 24, 120, detail in the crops, no darkening,
   smear or shimmer the off arm lacks); `ttp note "ROWS ..."` for each 15 s shape at once (seconds on and off with
   the box, the verdict).
2. `after1584b.rc` exists: the same for the three 14 s shapes (`rows-14.txt`). 14 s arms not run (RESULT-1584.txt says
   `not-run`): report them as not checked, or run them on yyz2-d30u08 if its READY marker exists.
3. `TABLE.txt` there (shape, tokens, rung, seconds on and off with the split, job ids, host load, verdict; task
   1560's 15 s 1344x768 row 26.13 s on, 28.01 s off for reference; rendered on 632e733c6260, tip ba296b215de6 adds
   one Python-only decode commit that does not touch the rung).
4. Note to sulphur (checked shapes with seconds, unchecked ones; its answer to a8e78dfbf7cf6e75:
   `ttp note --status a8e78dfbf7cf6e75`); a miss names the smallest change (key the rung to the shapes that pass);
   `ttp obligation receipt o569 "<evidence>"`; result.json `done` with `message`, `no_push`; `tp-commit --check`.


## Correction to the rule copy (added 2026-12-09 00:52 EST, run 6027)

The section "Rule copy" above holds the first 9 lines of the FILE RULE.txt (its header), not the rule's numbered
lines 1-9. That was my error in run 6003. The numbered lines are copied here, unchanged, from
/home/smarton/fasth3/private/flash/RULE.txt (written 2026-12-07 18:22, read-only), with the paragraphs of
RULE-port-add-1488.txt (12-08 08:29) and RULE-port-add-1526.txt (12-08 16:41) that say how a text cell is judged.
Said plainly: this copy was added AFTER run 6003 had opened 6 frames of each on15 clip (a first look, 00:40 EST,
no verdict taken) and after the first-pass numbers of the two 15 s pairs were read. The rule files themselves were
written before any clip of this task existed and are not changed by this task; nothing in them is rewritten here.

```
1 FLICKER. method.py static_text and static_leaves (still pixels of sign text and leaves), three-seed mean: each not
  more than 3 % higher than served's (1.03 x), and the diff video shows no shimmer served's does not.
2 PULSE. The pulse at latent-frame starts (pulse1432.py read), three-seed mean: not higher than served's.
3 HELD FRAMES. The share of held frame steps (cadence.py, T1419=1), three-seed mean: not higher than served's.
4 FUR DETAIL. perframe.py BOX=100,330,320,240 MARGIN=16 against the start picture's same window, at frames 8, 24 and
  120: not lower than served's by 0.10 or more at any of the three. The number rewards grain, so the 2x crops decide:
  pixel-doubled crops of quills 240,280,240,90, eyes 280,340,180,90 and chest fur 280,480,180,110 at frames 8, 24,
  120, rows served | arm | TT Console. Holds when the thin structures that are separate in served (single quills,
  fur strands) are separate in the arm too: not merged, smeared, doubled or missing, and no haze over a whole window
  that served does not show. TT Console row 2.39 / 2.45 / 2.31 and served 1.53 / 1.57 / 1.94 for scale.
5 THIN LINES AT THE EYES. crisp.py eyes (with quill and head beside it), against served's same-seed row: not lower by
  0.10 or more, and the eye crops show the eye outline and brow lines as separate as in served.
6 LUMA. dark.py (T1419=1) mean luma against the start picture at frames 0, 8, 24, 120: within 1.0 grey level of
  served's at each of the four frames. Darkening or contrast loss served does not show is a miss.
7 LAST FRAME. On the first+last-picture clip, the last frame against the last picture (steps1429.py ends: luma PSNR):
  not more than 1.0 dB under served's; frame 0 against the start picture likewise.
8 PAN (tracking shot). Whole-frame step series: the largest frame step over the median under 1.61 (served 1.29, the
  limit of #1429: 1.25 x served); background kept (bgkept.py kept_min) not lower than served's by more than 0.02; the
  swim against served (bgstab.py) shown beside it. A clip that swims does not hold.
9 NO NEW ARTIFACT BY EYE. On clip, diff video and crops: no seam, banding, colour shift, ghost or double subject,
  near-copy frames, and no cut or push-in the request does not ask for. Each one found is named with its frames.

```

RULE-port-add-1488.txt, lines 31-38 (which lines a text cell is judged by, and its background row):

```
  Lines that need a start or last picture (4-7) apply to the cells that have one; a text cell is judged by lines
  1-3, 8 and 9 and its background row.
  First pass (PSNR, latent PCC and audio cosine of ON against OFF, per seed) is posted and decides nothing alone.
  CROPS AND DIFFERENCE VIDEOS: the 2x fur crops at frames 8 / 24 / 120 and the ON-minus-OFF difference video must
  show the same clip (same scene, same motion, no new artifact); they are read before the numbers of line 4 decide.
  BACKGROUND ROW: a start-picture cell (first keyframe, first + last): bgkept.py background kept share of ON at
  most 0.01 lower than OFF on the three-seed mean. A text cell: bgstab.py ratio (ON over OFF) at most 1.10 on the
  three-seed mean. A cell that swims does not land (msg 1532).
```

RULE-port-add-1526.txt, lines 47-49 (line 9 for a text cell):

```
  LINE 9 for a text cell: the ON-minus-OFF difference video shows two samples of the prompt, so line 9 is read on
  the side-by-side pair (OFF left, ON right) of every seed of both scenes and on each clip's own frame steps:
  no seam, tile seam, banding, colour shift, ghost, flash or pulse in ON that OFF does not have.
```

How this task applies it (no new threshold): ON = rung 109568 (default), OFF = MINIMAX_H3_AGMM_TABLE_FLOOR=0
(bucket 111616) in the place of "served". A text cell: lines 1, 2, 3, 8, 9 and the background row. One seed (44)
per shape here, so every "three-seed mean" of the rule is a one-seed read and is called that. Lines 4-7 need a
start or last picture: not applicable. My earlier next-step words "luma on against off within 1.0 grey level at
frames 0, 8, 24, 120" were line 6, which does not apply to a text cell; a darkening or colour shift is read under
line 9 on the side-by-side pair, and the luma numbers are posted beside it.

## State 2026-12-09 01:25 EST (run 6027)

- Chain ended 00:54 EST: blx04 jobs 359 (on15), 361 (off15), 362 (on14), 363 (off14), all exit 0, 4 of 4, nothing of
  this task queued or running on blx04. Order o634 (stop crowding blx04) arrived 01:04 EST: no further blx04 job.
- Seconds: `/home/smarton/fasth3/private/flash/text-rung-shapes/rows-15.txt` and `rows-14.txt` (written by after1584.sh).
  on / off call seconds: 15 s 1536x672 26.36 / 28.21; 15 s 768x1344 27.59 / 29.70; 14 s 1344x768 25.34 / 27.31;
  14 s 1536x672 25.40 / 27.32; 14 s 768x1344 26.48 / 28.24. Host load1 37-68 during the rows (blx04 busy): forwards
  are device time (3.98 / 4.29 s at 15 s, 3.84 / 4.15 s at 14 s), VAE and other host parts were read under load.
- Rule rows (CPU, one seed): `look-<tok>.txt` beside the pairs, raw outputs under `look/`; driver
  `tt-project/t1584/look1584.sh` + `look1584.py` (a subagent wrote them; steps1429's own code with width and height
  overridden, checked equal to steps1429.py on three 1344x768 clips).
  ON/OFF: line 3 held 0.0/0.0 everywhere; line 8 hitch 1.415/1.335, 1.968/1.942 (15 s wide, tall), 1.881/1.894,
  1.299/1.330, 1.447/1.373 (14 s 1344x768, tall, wide): all within 1.25 x OFF; kept_min 0.212/0.088, 0.296/0.214,
  0.062/0.265 (lower by 0.203), 0.199/0.240 (lower by 0.041), 0.176/0.090; bgstab ratio_own 0.713, 0.929, 1.074,
  0.806, 0.828 (all valid, all under 1.10); line 1 windows outside 1.03 on one window in three shapes
  (15 s wide text 1.078, 15 s tall leaves 1.097, 14 s 1344x768 text 1.046); line 2 n/a (tool: under 2000 still px).
- Next: line 9 by eye on the five pairs (a subagent reads sheets, spike frames and crops into look/eye/), then
  ROWS notes per shape, TABLE.txt, the note to sulphur, obligation o569, result.json.

## State 2026-12-09 01:33 EST (run 6027): rows and look in hand, deliverables being written

(The heading "State 2026-12-09 01:25 EST" above was written at about 01:21 EST.)

Done: seconds for all five shapes (rows-15.txt, rows-14.txt), rule rows (look-<tok>.txt), line 9 by eye
(look/eye/ sheets, all five pairs: no new artifact). All under /home/smarton/fasth3/private/flash/text-rung-shapes/.

Seconds on / off (blx04, 632e733c6260, seed 44, mo prompt, host load1 37-68, so the host parts are not clean):
- 15 s 1536x672 (109151 tok): 26.359 / 28.210 (-1.851); forward 3.980 / 4.293
- 15 s 768x1344 (109151 tok): 27.592 / 29.696 (-2.104); forward 3.984 / 4.297
- 14 s 1344x768 (104055 tok): 25.344 / 27.313 (-1.969); forward 3.844 / 4.149
- 14 s 1536x672 (104055 tok): 25.402 / 27.315 (-1.913); forward 3.845 / 4.148
- 14 s 768x1344 (104055 tok): 26.477 / 28.242 (-1.765); forward 3.838 / 4.145

Look, one seed (the rule's lines 1 and 8 kept_min are three-seed-mean lines; one seed cannot decide them):
- lines 3 (held frames), 8 hitch (<= 1.25 x OFF), background row (bgstab ratio_own 0.713-1.074, all <= 1.10) and 9 (eye): hold in all five.
- line 2 (pulse): tool refuses, under 2000 still pixels (as in task 1526).
- line 1 one window outside 1.03 x OFF: 15 s 1536x672 static_text 1.078; 15 s 768x1344 static_leaves 1.097; 14 s 1344x768 static_text 1.046.
- line 8 kept_min lower than OFF by over 0.02: 14 s 1344x768 (0.062 against 0.265), 14 s 768x1344 (0.199 against 0.240).
- 14 s 1536x672: every computed row holds.
- Both arms of 15 s 768x1344 and 14 s 1344x768 have a one-frame pan hitch every 24 frames (same frames ON and OFF; not from the rung).

Next step (exact): post five `ttp note "ROWS ..."`, write TABLE.txt in the folder, note to sulphur, obligation o569,
tp-commit, result.json (done, no_push, follow-up: seeds 42 and 43 of the four shapes with a one-seed row outside, on a
lane other than blx04, with seconds at a quiet host).
o634: no blx04 job after 00:54 EST; no retake of the seconds on blx04.

## Final state 2026-12-09 01:34 EST (run 6027): deliverables written, hand-off `done`

- Five `ROWS` notes posted at 01:33 EST (one per shape: seconds on and off, the look's rows).
- Table: /home/smarton/fasth3/private/flash/text-rung-shapes/TABLE.txt (shapes, seconds with the split, rule rows,
  verdict per shape, what was not checked). Pairs and look files beside it.
- Note to sulphur queued 01:34 EST as 9fdb3b53a628aac7 (text: tt-project/t1584/NOTE-sulphur-final.txt); earlier notes
  2b332d860f0aa2d8 and a8e78dfbf7cf6e75 (delivered).
- Verdict: nothing new in the picture with the rung on in any shape; 15 s 1344x768 (task 1526, three seeds) and
  14 s 1536x672 (one seed) have every row inside; four shapes have a three-seed-mean row outside on this one seed
  (flicker window or kept_min): not decided. No code change. Smallest change if they are to count as misses: key the
  rung to the decided shapes.
- Follow-up named in result.json: seeds 42 and 43 of the four undecided shapes, on and off, on a box other than blx04,
  with the seconds at a quiet host.
- o634: no blx04 job after 00:54 EST; seconds not retaken on blx04.
