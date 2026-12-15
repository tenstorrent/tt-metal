# Task 1923 notes (ErosMax fast: rough still areas; measure task, no_push)

State at 17:15 PST 12-14 (run 7557, after the 4th compaction). Obligation o944: `ttp obligation progress o944 "<evidence>"`
at each commit, `ttp obligation receipt o944` once table + page exist and are checked.

## Done
- Step 0 records. Step 1 calibration: both measures reproduce the agent's figures on its clips (read only,
  /home/smarton/relayer-momo/em, fast seed 42 = /home/smarton/relayer-momo/momo_erosmax_fast_s42.mp4).
  - flicker (measure1923.flick): all recipes inside the agent's ranges, exported and crf 23.
  - wall shimmer: form |(hp[t-1]+hp[t+1])/2 - hp[t]| (a - 2b + c reads twice as much), full-size grey,
    patch x,y,w,h = 1024,120,128,128: fast 0.142-0.159, 2+2 0.093-0.104, 3+2 0.092-0.102, card 0.072-0.086, high 0.187;
    2+2 + unsharp 0.25: 0.133 / 0.151 / 0.142 (agent 0.130). Maps: /home/smarton/fasth3/data/t1923/calib/.
- RULE.txt written 17:12 PST before any clip of mine (never rewrite).

## Device job design (nothing written or sent yet at 17:15)
Box yyz2-d30u08 via broker kit (templates/broker-box/send.sh, BROKER_BOX_QUIET=1, 570 s), tree t1916/tree-03e000630779,
build-91b739f8f40b, serving mesh (ring, l1_small 32768, trace 640 MiB), ErosMax env of t1916/bin/job1916.sh.
Local copies to adapt: /tmp/t1923-drive1908.py, /tmp/t1923-job1916.sh (from the box, t1916/bin).
Momo inputs on the box: /mnt/raid/smarton/fasth3-d30u08/t1912/in/{prompt.txt,home.png} (first and last picture = home.png).
All arms: MINIMAX_H3_PROMPT_KEYFRAMES=1 (serving sends 1 for a non-stream first+last ErosMax job), LOWRES_SCALE=2/3,
LOWRES_UPSCALE=learned, raw yuv420 frames saved, sharpen applied after.
  a   euler 3+1 n=4, REFINE_COLOR unset (tree table -> const)   fast as served
  a0  euler 3+1 n=4, REFINE_COLOR=off                           isolates the colour keep
  b   lcm   3+1 n=4, REFINE_COLOR=off   (one sampler for all stages: pipeline_minimax_h3.py:5171; no Euler-small + LCM-refine key)
  c   euler 3+2 n=4, REFINE_COLOR=off
  d   lcm   3+2 n=4 (fh3p2 as served)
  e   lcm   2+2 n=3 (fh2p2 as served)
Order (decided 17:20 PST, replaces the per-arm blocks): one job, one process, seed-major: seed 42 for all six arms
(each arm's first clip, saved, untimed), then seed 43 for all, then 44 (timed). Alternating is allowed: the three step
schedules need 36 + 45 + 36 = 117 AdaLN rows <= 128. Checkpoint a clip (row json + frames npy); resend with the same tag
on rc 7 skips saved clips, re-renders each arm's first planned clip as a warm clip (sha against the saved one).
Quiet kit: send with BROKER_BOX_QUIET=1; job script passes QUIET_SH, QUIET_DIR, QUIET_TAG through env -i; driver calls
`bash $QUIET_SH gate --dir $QUIET_DIR --tag $QUIET_TAG` once before the first timed clip and `mark start` / `mark end`
around each timed clip (pattern: tt-project/t1913/drive1891.py:_quiet). Stage job.env (TT_METAL_HOME=build) in the
t1923 folder on the box. Serving's load keys for ErosMax checked equal to job1916.sh's (SOL_ATTN=0, hifi2/balanced/
lofi/lofi, VAE overlap 32, yuv420, task t2va). Not checked: SOL_DENSE_JOB, chroma ramp trim, serving's deployed tree.
Patterns to adapt: /tmp/t1923-drive1908.py (driver), /tmp/t1923-job1916.sh (job script) (copies of our own box files).
Keys an arm leaves unset must be removed from os.environ between arms.
Box has no ffmpeg; its PyAV (17.1.0) has unsharp + libx264 but no hqdn3d -> numpy hqdn3d (temporal only in effect),
validate against ffmpeg on the project host, export on the box at nice 19, fetch mp4s with `ttp copy -- rsync`.
Serving export: -vf hqdn3d=0.0001:0.0001:6:4.5[,unsharp=5:5:0.25:5:5:0], libx264 veryfast crf 17 yuv420p,
x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0, 24 fps.

## Next
1. box/drive1923.py, box/job1923.sh, box/export1923.py; stage to /mnt/raid/smarton/fasth3-d30u08/t1923 (+ ledger entry);
   device-lint; send job 1 detached; hand off waiting on its rc.
2. Export, fetch, measures (raw / 0.25 / 0.10), crf 23 copies, crops, difference videos, table, page
   /home/smarton/fasth3/private/erosmax-fast-aliasing/index.html; FIRST: note; ROWS notes; reply 29b59f3e15810926.
3. Point 3 ROWS note (voice in the small stage) from the code read (facts in the run's summary; lines of
   pipeline_minimax_h3.py at 03e000630779: 3203-3208, 4746-4750, 1378, 5113, 438-440; packing_ref2va 192-207).

## 17:25 PST: job kit written
- `box/drive1923.py` (compiled) and `box/job1923.sh` (bash -n, killscan clean) written. Send form:
  `ttp detach --step none t1923-j1 --idle-ok "waits on the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1
  tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1923 main 570 "<what>" -- bash
  /mnt/raid/smarton/fasth3-d30u08/t1923/job1923.sh /mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779
  03e000630779 /mnt/raid/smarton/fasth3-d30u08/build-91b739f8f40b`; rc 7 = send again with the same tag.
- Out folder on the box: `/mnt/raid/smarton/fasth3-d30u08/t1923/out/main` (rows.jsonl, frames-<arm>-s<seed>.npy,
  done-<arm>-s<seed>.json, job.log, run-*.log).
- Still open: box read-only checks, staging (bin/drive1923.py, job1923.sh, job.env) with a ledger entry,
  device-lint, the send; then export1923.py (numpy hqdn3d checked against ffmpeg on the project host), fetch,
  measures, page, ROWS notes (point 3 from the code read), reply to serving, receipt for o944.

## 17:22 PST: device job sent
- Sent 17:21:38 PST: broker job 410 on yyz2-d30u08, tag `main`, detach `t1923-j1`
  (rc file `tt-project/state/runs/7557/t1923-j1.rc`, log beside it). Ledger #10700 (folder t1923 on the box).
- Read it: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1923 main` (0 ended), then
  `send.sh collect yyz2-d30u08 1923 main`; rows in `/mnt/raid/smarton/fasth3-d30u08/t1923/out/main/rows.jsonl`,
  log `out/main/job.log`. rc 7: send again with the same tag (new detach name). rc 6: first error line + last 20 lines.
- Next: export1923.py on the box (numpy hqdn3d + PyAV unsharp 0/0.25/0.10 + x264 crf 17), fetch mp4s, measures,
  crops, difference videos, page, notes (FIRST:, ROWS per point, reply to serving), o944 receipt, result.json.

## 17:38 PST 12-14: job 410 done, export done, fetch chain running (run 7557 hands off waiting)

- Device job 410 on yyz2-d30u08 ended by itself: RC 0 after 263 s, one model load (28.9 s), all 18 clips saved raw
  (arms a, a0, b, c, d, e x seeds 42-44). Rows and log on the project host: `/home/smarton/fasth3/data/t1923/job/`.
- QUIET row: clean: no (the box's 1-minute load was 11-18 during the timed clips, 27 at the job's start; other
  owners' processes, AICLK 1350 MHz at the start, 1231-1350 during clips). The seconds are posted as not clean with
  both loads. They are steady all the same (each arm's two timed clips within 0.07 s).
- Seconds of the pipeline call, no export (`secs1923.py`, mean of the timed clips of seeds 43 and 44):
  a 6.23 = small 2.42 + upscaler 0.35 + full 2.19 + decode 1.27; a0 6.21; b 6.45 (small 2.65, full 2.21);
  c 8.34 (full 4.30); d 8.74 (small 2.66, full 4.49); e 7.88 (small 1.85, full 4.44).
  A full forward is about 2.1 s, a small one about 0.71 s (Euler) or 0.77 s (LCM). By RULE.txt 'at the fast
  recipe's time' (within 0.3 s of a): a0 and b yes; c, d, e no (+2.1, +2.5, +1.65 s).
- Arm b's limit: one sampler for every stage (pipeline_minimax_h3.py:5171); b ran LCM in both stages.
- Export (cell one-encode): `box/export1923.py` ran on the box's CPU at nice 19 (a raw clip is 376 MB, over the
  copy limit): numpy hqdn3d (bit for bit ffmpeg's, `check_hqdn3d.py`: 0 differing samples of 61,931,520 on 40
  frames), unsharp 0 / 0.25 / 0.10 through PyAV 17.1.0, libx264 veryfast crf 17 with serving's x264-params.
  54 files in `$Q/out/export/` (5.7-6.9 MB each), about 8 s a clip. T1923 EXPORT DONE at about 17:33 PST.
- Fetch chain: `ttp detach t1923-fetch` runs `fetch1923.sh` (seed 42 first, 0.10 copies last; after each batch
  `rows1923.py` writes S, F, F23 per clip to `/home/smarton/fasth3/data/t1923/clips/measures.jsonl` and the crf 23
  copies to `clips/enc23/`). Wait probe: `tt-project/t1923/probe1923.sh` (36 rows of sharpen 0 and 0.25).
- Next wake: read measures.jsonl; table by RULE.txt (parts, shares, the split's look, comparable to the agent's
  rows); FIRST: note with the seed-42 row; 3x crops (teeth, lips, knit at a low-motion frame of seed 42), the
  difference videos (x8) under the colour videos, the page `/home/smarton/fasth3/private/erosmax-fast-aliasing/`;
  ROWS notes for points 1-3; reply to serving (`ttp note --reply 29b59f3e15810926`); `ttp obligation receipt o944`;
  result.json with `message`, `cells`, `no_push`. After the table is final: free the raw frames on the box
  (`$Q/out/main/frames-*.npy`, 6.8 GB) and close ledger #10700 when the folder is removed.
- Order o945 (user msg 6143) is for task 1925: nothing changed here. The 17:25 PST fact on cold kernel caches:
  nothing changed (job 410 ended by itself on the warm build; no further device job planned).

## 17:47 PST 12-14: FIRST note sent, result.json written (waiting)
- `FIRST:` note sent (841 characters) with the seed-42 rows (S / F / F23): a at 0.25 0.133 / 0.078 / 0.032; a at 0
  0.090 / 0.061 / 0.031; a0 0.094 / 0.063 / 0.031; b 0.095 / 0.068 / 0.034; c 0.085 / 0.060 / 0.034;
  d 0.097 / 0.067 / 0.041; e 0.104 / 0.073 / 0.047. At 0.25, seed 42: a0 0.141, b 0.141, c 0.126, d 0.133, e 0.145.
- First reading (seed 42 only, to be checked by RULE.txt on 3 seeds): the export sharpen is the part (a: 0.090 to
  0.133, +47 %); sampler none (a0 vs b); second forward 10 % with Euler (a0 vs c), none with LCM (b vs d).
- Seeds 43, 44 at sharpen 0 so far: a 0.096, 0.103; a0 0.098, 0.100; b 0.092, 0.096; c 0.089, 0.073.
- The ack note for order 6143 (for task 1925, nothing changes here) is sent.
- Next wake: as in the block above (table by RULE.txt from `measures.jsonl`, crops, difference videos, page,
  ROWS notes for points 1 and 2, reply to serving, o944 receipt, final result.json, free the raw frames on the box).

## Run 7573 (12-14, from 17:44 PST): table, part comparisons, sharpen rounding, crops

Scripts new in this run: table1923.py (RULE.txt applied to measures.jsonl -> clips/table.json), sharp1923.py (second-
generation sharpen check -> data/t1923/sharp/sharp.jsonl), pick1923.py (low-motion frames -> crops/pick.json),
crops1923.py (3x crops, sheets, crop videos -> data/t1923/crops/), region1923.py (the shimmer form in the knit and mouth
boxes, luma of frames 0/8/24/120 -> clips/regions.jsonl), diff1923.sh (difference videos -> the page's diff/ folder).

Rows (S wall shimmer / F still-area flicker / F23, mean of seeds 42-44; per seed in clips/table.json):
  a  u25 0.140/0.084/0.036   u10 0.140/0.084/0.037   u00 0.096/0.067/0.036
  a0 u25 0.144/0.085/0.036                            u00 0.097/0.069/0.035
  b  u25 0.143/0.084/0.035                            u00 0.094/0.067/0.034
  c  u25 0.122/0.076/0.035                            u00 0.082/0.061/0.034
  d  u25 0.125/0.077/0.036                            u00 0.086/0.062/0.035
  e  u25 0.137/0.085/0.045                            u00 0.097/0.071/0.044
Parts, by RULE.txt (S drop per seed 42/43/44; share of the gap a u25 -> d u00 = 0.0541):
  export sharpen 0.25 -> 0, arm a: 32/33/29 %  much calmer, 82 % of the gap (d: 27/33/32 %; e: 28/23.5/36 %)
  export sharpen 0.25 -> 0.10: 0.4/1.8/-0.2 %  no difference
  colour keep off (a -> a0): no difference; sampler Euler -> LCM (a0 -> b; c -> d): no difference
  second forward (a0 -> c): 10.0/9.7/27.3 %, 28 % of the gap, 'no difference' by the rule (seed 43 just under 10 %)
  second forward with LCM (b -> d): -1.8/10.8/16.0 %; small forwards 2 -> 3 (e -> d): 6.7/24.5/-2.3 %
Look test, numbers (ratio to the higher of d and e at u00, limit 1.10): a u00 passes seeds 42, 43, fails 44
(1.28/1.10/1.07); a0 u00 and b u00 fail seed 44 (S 1.24, 1.19); c u00 passes all seeds but costs +2.1 s; every arm with
sharpen fails every seed. So no arm at the fast recipe's time passes on every seed.
Comparable to the agent's rows: a u25 yes; d mostly; e no (my F 0.073/0.077/0.062 and F23 0.047/0.051/0.035 against
its 0.064-0.065 and 0.030-0.032): conclusions only inside my own set.

Sharpen rounding (sharp1923.py; ffmpeg 4.4.2 vf_unsharp: res = src + (((src - blur) * amount) >> 16), the shift
floors): in flat still areas 0.10 and 0.25 both push about 15 % of the pixels down by one grey level (+1 on 0-0.5 %),
mean shift -0.15, a pattern that changes every frame. Second generation from the crf 17 u00 export, arm a, S seed 42 /
44: no filter 0.100 / 0.111; 8-bit 0.25 0.134 / 0.155; 8-bit 0.10 0.134 / 0.149; unsharp on 10-bit frames 0.111 /
0.127 (takes about two thirds of the lift). Not tried: 16-bit, another filter.

Low-motion frames (pick1923.py): seed 42 f230, seed 43 f220, seed 44 f230. Mouth is closed there at seed 42, so the
teeth crops use the frame with the most teeth pixels in every arm: seed 42 f165, seed 43 f46, seed 44 f42.
Crops, my look (sheet-mouth-s4?.png, sheet-knit-s4?.png): teeth of the Euler 3+1 arm are ragged on all three seeds
(dark specks and a coloured fringe between and under the teeth), with and without sharpen; 3+2 Euler is a little
ragged at seed 42, even at 43 and 44; the three LCM arms (b 3+1, d 3+2, e 2+2) are even. So for teeth the sampler
is the part, not the sharpen. The LCM arms have another mouth shape at the same frame (other trajectory). Knit stills
differ little: sharpen makes stitches harder; the difference shows in time (difference videos, regions.jsonl).
By the rule's crop clause a u00 fails at seed 42 (ragged edge d does not show); b u00 passes the crop and fails the
numbers at seed 44. Verdict for every arm at the fast recipe's time: not shown.

Next: read regions.jsonl, build the page /home/smarton/fasth3/private/erosmax-fast-aliasing/index.html, the point-2
note, the reply to serving, the o944 receipt, free the raw frames on the box, result.json.

### Run 7573, state at 18:02 PST 12-14 (after the third compaction)
- Detached, one after another through the fasth3-cpu flock (run folder tt-project/state/runs/7573/):
  t1923-diff (39 difference videos in /home/smarton/fasth3/private/erosmax-fast-aliasing/diff/: done; then region1923.py
  -> clips/regions.jsonl), t1923-sharp2 (g2-x25 rows, 16-bit unsharp, -> sharp/sharp.jsonl), t1923-bg (bg1923.sh:
  first_frames.jsonl, then bg.jsonl pairs against arm d; tools copied from origin/ltx-rt to data/t1923/tools/).
- page1923.py <data/t1923> <page folder> builds index.html; it needs answer.html beside it (the answer block, by hand).
- Left: read regions/sharp/first_frames/bg rows; write answer.html; build and check the page; ROWS point-2 note; reply
  to serving (ttp note --reply 29b59f3e15810926); o944 receipt; free out/main/frames-*.npy on the box (one ssh call);
  tp-commit --check; result.json with message (the full chat answer).
- Draft answers: point 1 = the export sharpen (8-bit unsharp floors; 82 % of the S gap), teeth by look = Euler with one
  refine forward; point 2 = not shown by the rule at the fast recipe's time; proposal for stream clips is the fast recipe
  changed (sharpen off or not flooring), not a split recipe.

## Run 7573, state at 18:15 PST 12-14 (after the 4th compaction)

Done since 18:02 PST:
- Region rows (knit, mouth; `clips/regions.jsonl`), detail rows against the start picture
  (`clips/first_frames.jsonl`, `clips/first_frames_sharp.jsonl`), background rows (`clips/bg.jsonl`),
  difference videos (39, page folder `diff/`).
- Sharpen variants, second generation, arm a seeds 42 and 44 (`sharp/sharp.jsonl`, `sharp/regions_g2.jsonl`):
  wall S / F / knit S / detail at frame 0
  - g2-00 no filter: 0.100, 0.111 / 0.061, 0.069 / 0.960, 0.741 / 0.801, 0.819
  - g2-u25 8-bit unsharp 0.25: 0.134, 0.155 / 0.0695, 0.079 / 1.131, 0.885 / 1.049, 1.075
  - g2-u10 8-bit unsharp 0.10: 0.134, 0.149 / 0.069, 0.079 / 1.037, 0.805 / 0.893, 0.915
  - g2-h25 unsharp on 10-bit: 0.111, 0.127 / 0.065, 0.073 / 0.981, 0.755 / 0.822, 0.839
  - g2-x25 unsharp on 16-bit: 0.099, 0.117 / 0.061, 0.070 / 0.959, 0.740 / 0.801, 0.819
  - g2-c25 convolution kernel (rounds to nearest): 0.0975, 0.117 / 0.061, 0.070 / 1.125, 0.882 / 1.012, 1.036
- Reading: ffmpeg's unsharp on 10-bit and 16-bit frames does not sharpen in this build (detail unchanged),
  so it is no fix. The 8-bit unsharp floors (`>> 16`), so about 15 % of flat-wall pixels drop one grey
  level in a pattern that changes each frame, at 0.10 as at 0.25. The same 0.25 sharpen as one 5x5
  kernel through the `convolution` filter rounds to nearest: wall S and F as with no filter (99 % of
  wall pixels unchanged, shift +0.003), detail 1.01-1.04 of the picture, knit S as the 8-bit 0.25.
- Proposal for stream clips: the fast recipe changed (its export sharpen), not a split recipe.

Left, in order:
1. `answer.html`, then `page1923.py <data> <page folder>`; check counts.
2. Notes: `ROWS erosmax fast, point 2:`; reply to serving (`ttp note --reply 29b59f3e15810926`).
3. `ttp obligation receipt o944`.
4. Free `out/main/frames-*.npy` on yyz2-d30u08 (one ssh call).
5. `tp-commit --check`, result.json with the full `message`.

## Run 7573, state at 18:25 PST 12-14: finished

- g2-c10 (rounding kernel at 0.10, centre 2780 over 2560): wall S 0.101, 0.111; F 0.061, 0.069; knit S 1.019, 0.794;
  detail at frame 0 0.844, 0.863. So part of the 8-bit unsharp's 'detail' at 0.10 (0.893, 0.915) is its rounding pattern.
- Page built 18:17 PST: `/home/smarton/fasth3/private/erosmax-fast-aliasing/index.html` (132 sources, none missing).
  Its answer block is `answer.html` here.
- Notes sent: `ROWS erosmax fast, point 2:`; reply to sulphur 5685d0c925d9ace7. Receipt on o944 recorded.
- Box: `/mnt/raid/smarton/fasth3-d30u08/t1923` removed (the 54 exports, job.log and rows.jsonl are under
  `/home/smarton/fasth3/data/t1923/`); ledger entry 10700 closed. The raw frames are gone: a first-generation
  check of a changed sharpen needs a new render.
- Conclusion: wall roughness = the export's 8-bit unsharp rounding down; knit = the sharpening itself, in step with
  its factor; teeth (by look) = Euler with one refine forward. Proposal for stream clips: the fast recipe changed
  (a sharpen that rounds to nearest, or none), not a split recipe; 2+2 only for sweater and teeth together.

- Correction 18:20 PST: job 410 rendered 17:22-17:26 PST 12-14 (job.log 01:22-01:26 UTC), not 17:30-17:36; the page stamp and answer block are fixed.
