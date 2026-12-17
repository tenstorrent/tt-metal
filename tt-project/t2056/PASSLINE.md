# Task 2056: pass lines for decode tile overlap 32 against 64

Written 2026-12-16 23:50 PST, before any clip of this task. Never rewritten after the clips; a later note goes under
"After the clips" at the end, with its time.

luma lines are read on raw clips; the serving host corrects them for users

## What is compared

Per model one broker job, one model load, both arms in that job, from the same noise, same prompt, same pictures:
- `srv` (left): as served today, key `H3_VAE_TILE_OVERLAP` unset: the VAE's own overlap 64 (4 x 7 tiles at 1344x768).
- `ov32` (right): the same request with `H3_VAE_TILE_OVERLAP=32` (4 x 6 tiles).
Seeds 42, 43, 44; arm order alternated per seed; the decode at each overlap warmed (seed 41, untimed) before the timed
clips. Models, in this order: HyperFlow-Flash voice + picture (task ref2va, first + last picture and a voice, 6
forwards, 243 frames, 1344x768, attention as served); LightX2V `h3-fast` (4 forwards, start picture, 10 s, 1344x768);
HyperFlow `h3-hyperflow` (8 forwards, start picture, 10 s, 1344x768).
"64's seed SD" below is the standard deviation of arm `srv` over seeds 42-44 of the same job.

Valid pair first: a pair counts only when both arms' logs show their overlap on the VAE (64 / 32), no denoise trace is
dropped between the clips, and the two arms' latents are the same request (same seed, same step count, same sound:
audio equal or cosine at least 0.999). Luma PSNR of `ov32` against `srv` under 35 dB means a broken decode or a
different picture, not a quality row: the job is fixed and run again.

## Lines (each per model; a line holds only when it holds on every seed unless it says "mean")

1. Seam, the ratio (the same read on each arm's own clip). On each arm's own luma (Y of the decoded clip, every 4th
   frame): step across each edge x|x+1 = mean of the 4 columns after minus the 4 before, in 64-row pieces, time mean
   (task 1066's step, `tt-project/t1066/seamcols.py`); the same along rows. Read at the 32 decode's column borders
   (208-256, 416-464, 640-672, 864-896, 1088-1120, 2 px either side) and at the row borders (160-256, 336-416, 512-592;
   both decodes share the row layout): (a) the widest |time-mean step| of a piece, (b) the bands' mean |step|.
   Columns and rows apart, four numbers a clip: each at `ov32` not above 1.10 x the same number at `srv`.
2. Seam, the difference (content cancels). d = luma of `ov32` minus `srv`; the same step on d is exactly the change
   of each border step between the two decodes. Read: widest time-mean step of a piece at the 32 decode's column
   borders, at the 64 decode's column borders (176-256, 352-432, 528-608, 704-784, 896-960, 1088-1152) and at the row
   borders; each band set's mean; the median over all edges (the floor).
   Line: the widest step at the 32 decode's column borders and at the row borders not above 2.48 grey levels, that is
   1.10 x the widest that the same measure read on the served ErosMax web default, where 32 is in serving (task 2054:
   2.255 / 1.611 / 1.940 on seeds 42-44).
   Reported, not a line: the ratio of the 32 borders' read to the 64 borders' read on d. A 32 px ramp doubles the slope
   of the same tile mismatch (a 4 px step across a linear blend is mismatch / 8 against mismatch / 16), so that ratio
   says how long the blend is, not whether a seam shows; the look below decides that.
3. Seam, the look. At the three widest places of line 2 (not within 64 px along and 128 px across of one another), per
   seed, middle frame and the frame with the largest |d| there: each arm's own crop at 2x, and each arm's own crop at
   8x local contrast that cannot saturate on flat ground (crop minus its own Gaussian blur of sigma 12 px, x 8, + 128),
   beside the same of the other arm. A straight line or block edge at a tile border in `ov32` that `srv` lacks is a
   visible seam: the model fails, whatever the numbers say.
4. Detail (Laplacian) and hair band at frames 0 / 8 / 24 / 120 against the start picture: `ov32` not below `srv` of
   the same seed by more than 64's seed SD of that number.
5. Flicker on still regions: still-pixel flicker on the clip's own mask and still-quarter flicker on the common mask:
   `ov32` not above `srv` of the same seed by more than 64's seed SD.
6. Background (task 990's `bgstab.py`, bg.left.swim_mean): ratio `ov32` / `srv` at most 1.10 on every seed. A miss
   closes the model (a cell that swims does not land).
7. Luma: frame mean luma at frames 0 / 8 / 24 / 120 and the last frame, `ov32` within 1.0 grey level of `srv`.
8. VBench subject consistency, background consistency and motion smoothness (through `fasth3-score` only): the mean of
   `ov32` not below the mean of `srv` by more than 64's seed SD; a line within 0.002 of its bar is scored again on
   CPU. Dynamic degree is not scored (19 min a clip): the motion row is the mean |frame - previous frame| of `ov32`
   within 2 % of `srv` per seed.
9. Sound by its own quality: loudness of `ov32` within 1 LU of `srv`, no new clipped samples. (The key touches only
   the picture decode; equal audio is the expected row.)
10. Side-by-side look (`srv` left, `ov32` right, labelled): worst frame of each pair (lowest frame PSNR) and 2x crops
    of a still background region and of the subject: no tile edge, banding, smear, shimmer or softer texture that
    `srv` lacks.
Reported only: luma PSNR and PCC of `ov32` against `srv` per seed (a first pass, never a drop).

## Verdict per model

Pass = lines 1-10 all hold. A visible seam (3) or a background miss (6) closes the model at once. A numeric miss with
a clean look is still a miss: the model does not pass, no 10-at-once job and no hand-over for it; the row says by how
much and on which seed.

## Seconds (rows, no bar)

Per arm over the timed clips: decode section seconds (device part and host joining apart; the first two decodes of the
process are warm clips), clip seconds (pipeline call), the forwards, saving per clip = `srv` minus `ov32`; host load,
free memory and AICLK with each clip. Reconcile: per-step x steps + stages = whole clip, residue named. Gap: clip
seconds against 8.0 s.
On a pass: 10 requests of the model at once in one job, both arms, e2e / 10, beside the single-clip split.

## After the clips

### 2026-12-17 00:50 PST, Flash voice + picture: the looks that follow the miss of line 4 (coordinator's update of 00:38 PST)

The miss of line 4 stays a miss (hair band at frame 0, seed 42: overlap 32 is 0.0110 under 64, the bar is 0.0077).
The coordinator's three conditions for going ahead under the rule of message id 3135:

- (c) 2x crop pairs of the hair region, frames 0 and 8, seeds 42-44 (overlap 64 left, 32 right, labelled; hair2056.py,
  window x432 y0 336x192 = hairline, forehead and eyes; second window `beard` x432 y192): no visible loss of hair
  detail in any of the six pairs. Fine detail (mean |Laplacian|) of 32 over 64 in the hair window: s42 1.006 / 1.015
  (frame 0 / 8), s43 1.011 / 1.013, s44 1.016 / 0.996; beard window 1.003 / 1.000, 1.016 / 1.040, 1.035 / 0.999.
  The frame-0 loss of the band sits on the jacket and chain (window `loss`: s42 x480 y336 0.968, s43 x624 y288 0.978,
  s44 x528 y384 0.974 at frame 0; 0.993 / 1.018 / 0.994 at frame 8): at 2x the s42 pair shows at most marginally
  softer chain highlights. Holds.
- (b) both looks: line 3 (the three widest seam-difference places per seed at 2x and at 8x local contrast, frame 121
  and the frame of largest difference; nine pictures seam-s<seed>-<n>.png): no visible seam in either arm, 32 looks
  like 64. Line 10 (worst-s<seed>.png, the frame of lowest PSNR per seed, 41.22 / 41.67 / 41.57 dB): no visible
  difference at full frame. Holds.
- (a) VBench on the device backend: sent 00:47 PST (detached `vbflash`), not read yet.

### 01:12 PST 12-17: Flash line 8 on CPU, and the first HyperFlow and LightX2V reads (lines above unchanged)
- Flash line 8, CPU scorer (yyz2-d26u08; the device read had background consistency and motion smoothness within
  0.002 of their bars): subject consistency mean 0.91387 at 64, 0.91290 at 32, bar 0.90960; background consistency
  0.94328, 0.94084, bar 0.94015; motion smoothness 0.99469, 0.99466, bar 0.99451. All hold. Flash's verdict stays
  `miss (4)`; the three checks of the 00:38 PST update hold, so the 10-at-once job is sent and the hand-over file
  will name the miss first.
- HyperFlow (lane job 435): lines 1-7, 9 and 10 hold (line 3: nine seam pictures, no visible seam; line 10: the three
  lowest-PSNR frames side by side, no visible difference); line 8 waits on its VBench rows.
- LightX2V (lane send lx-2): seconds read (decode 1.399 s at 64, 1.193 s at 32); lines not judged yet.
- 01:20 PST 12-17, Flash 10 at once (blx04 broker job 341, exit 0; 10 timed clips an arm after one untimed clip of
  that arm, kept encodes cleared before every timed clip): decode 1.418 s at 64 (1.410-1.423), 1.219 s at 32
  (1.205-1.235), 0.199 s less; device seconds a clip 16.573 / 16.439 (0.134 s less; the 32 arm ran second, denoise
  0.054 s and encode 0.015 s slower at a higher host load); 6 forwards, 0 program cache misses on timed clips.
- 01:30 PST 12-17, LightX2V (lane send lx-2): lines 0, 1, 2, 4, 5, 6, 7 hold (seam own luma x 64: 1.008 1.007 1.003;
  seam d columns 1.59 1.49 1.36, rows 2.04 2.17 2.07 against 2.48; hair band frame 0 +0.027 +0.035 +0.029;
  background swim x 64: 0.996 0.996 1.002; luma within 0.06 grey level). Line 3 look (nine seam pictures): no seam at
  32 that 64 lacks. Line 10 look (worst frames): halves alike. Line 8 device: background holds; subject 0.96674
  against bar 0.96630 and motion smoothness 0.99106 against bar 0.99091 are within 0.002 of their bars: CPU rows asked.
- 01:35 PST 12-17, hair crops of HyperFlow and LightX2V re-aimed at the head (fringe window x512 y48, waves window
  x480 y288; the automatic window sat on the microphone and chair): fine detail at 32 over 64 between 1.013 and 1.057
  on every seed, frame and window; my look at six of the pairs: no hair loss, no seam.
- 01:35 PST 12-17, update of message ids 7079 / 7080 / 7083 taken: no model is ended or called failed here; a miss is
  reported with its numbers and its clips and pictures (both arms' clips are now in each model's private folder);
  lines 5 and 6 read still-area differences: line 6's window is about 60 % of the frame with the subject masked out
  and a still camera on HyperFlow and LightX2V, on Flash the camera moves (1.2 px a frame pair) so its still-area
  rows hold camera motion; no stop rests on them alone. Hand-overs of all three models wait for ltx-rt-mac's look.
  Against Console: not measured in this task (unverified); the matched Console baseline comes from task 2058.
- 01:48 PST 12-17, the 10 at once jobs of LightX2V and HyperFlow move to blx04's broker: the lane yyz2-c21u08 fell
  out before either was sent (01:35 PST its broker held the device, 'device recovery: chip(s) left PCIe bus'; from
  01:36 PST the box gives no ssh banner; listed down by the coordinator since 01:31 PST; nothing of ours resets or
  retries there). Same driver, same arms as blocks, one untimed clip of each arm first, kept encodes cleared before
  every timed clip, judged by decode-stage seconds; each row names the box and its 1-minute host load.
  LightX2V: both arms, 10 timed clips an arm, in one job (blx04 broker job 349, sent 01:43 PST).
  HyperFlow: both arms in one job (coordinator 01:46 PST); 10 timed clips an arm (22 clips of 20.3 s plus load) do
  not fit a job's 600 s on blx04, so both arms take the largest equal count that fits, never under 5
  (`T2056_BATCH_FIT=1`, row `fit`); the count is written beside the row. No line and no bar changes.

01:54 PST 12-17, outcomes read against the lines above (appended; no line and no bar changes)
- Line 8 on the CPU scorer, HyperFlow: holds. Subject 0.96939 at 32 against bar 0.96588 (64: 0.96990, SD 0.00402);
  background 0.95477 against 0.95068 (64: 0.95312, SD 0.00244); motion smoothness 0.99220 against 0.99204
  (64: 0.99230, SD 0.00026); motion row +1.71 % +1.88 % +1.62 %. No missed line on HyperFlow.
- Line 8 on the CPU scorer, LightX2V: holds. Subject 0.96664 against bar 0.96620 (64: 0.96680, SD 0.00060);
  background 0.95243 against 0.94958 (64: 0.95118, SD 0.00160); motion smoothness 0.99106 against 0.99092
  (64: 0.99118, SD 0.00026); motion row +1.52 % +1.63 % +1.55 %. No missed line on LightX2V.
- LightX2V 10 at once (blx04 broker job 349, 10 timed clips an arm, both arms in one job): decode 1.438 s at 64,
  1.232 s at 32, 0.206 s less; device seconds a clip 11.649 against 11.377; 0 program cache misses; host load
  41-47 in the 64 arm, 37-44 in the 32 arm.
- Motion in the windows (user msg 7080): line 6 (background swim) on LightX2V and HyperFlow is scored on a window
  that leaves the moving subject out (camera 0.008 and 0.006 px a frame pair); on Flash the camera moves (1.201 px a
  frame pair), so its line 6 and line 5 rows hold camera motion. Line 5 (still pixels by the clip's own mask) may
  hold slow subject motion on every model. No stop rests on these rows alone.

## 02:05 PST 12-17, outcomes read against the lines above (appended; nothing above is rewritten)

- HyperFlow back to back (blx04 broker job 352, 01:55:32-02:04:09 PST, exit 0): 8 timed clips an arm after one untimed, both arms
  in one 600 s job ("8 at once": the word to keep 10 an arm came after the job was sent, so it ran to its end and no second job
  followed). Decode 1.440 s at 64 (1.426-1.448), 1.241 s at 32 (1.238-1.246): 0.198 s less. Device seconds a clip 20.826 at 64,
  20.791 at 32 (0.035 s less: the 32 arm's encoder read 0.128 s and its denoise 0.041 s slower in this job, which is not the
  change). 1-minute host load 37.1-51.8 at 64, 29.8-39.1 at 32. 0 program cache misses on timed clips, AICLK 1350.
- Flash: the line-4 miss on seed 42 stands as a miss. ltx-rt-mac's look is clean on seeds 42-44; on the coordinator's 01:53 PST word
  the Flash note went to sulphur at 01:54 PST, note id d17e77e39ec8e072, with the miss stated first.
- HyperFlow and LightX2V hold every line; their notes are ready (/home/smarton/fasth3/data/t2056/result/note-hf.txt, note-lx.txt)
  and NOT sent: each waits for the coordinator's word on ltx-rt-mac's look.
