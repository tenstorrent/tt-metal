# Task 1420: HyperFlow with the authors' code at 4 s, beside ours

All times PST (the host clock and the logs are UTC: subtract 8 h).

## The order
- User msg 3552: "We need to make sure our hyperflow is as sharp and flicker-free as nvidia".
- Changed by user msg 3556 (22:25 PST 12-06): "ok CPU is as good as nvidia, but let's compare the same shapes. let's say 4s."
  So: no GPU hunt and no 10 s sizing. The CPU run of the authors' code stands in for NVIDIA. Shape: 4 s = 107 frames,
  1344x768, hedgehog start picture ex4, seed 44, then 42 and 43, 8 forwards. Fur detail read at frames 8 / 24 / 96.
- This task submits no device job. no_push: reads, CPU renders and notes only.

## Run 5234 (08:35 PST 12-07 on, woken by "rows ready: s43"): seed 43 read and posted, yyz2-d35u02 freed

- Seed 43 (yyz2-d35u02, 02:54-08:31 PST 12-07): run log checked, three noise lines "equal", forwards
  29.92/42.14/50.58/49.63/49.93/38.24/30.27/30.35 min (2-6 shared the box with seed 44), decode 15.41 min (925 s),
  pipeline 336.8 min. Posted by the watcher at 08:44 PST with bframes=0 (`post-yyz2-d35u02-s43`, ref-s43.mp4 sha256
  370c474dd35cc7aa...). `ROWS hyperflow-cpu s43` (3 parts) posted 08:54 PST; texts in
  `/home/smarton/fasth3/data/t1420/notes-out/s43-{1,2,3}.txt`; read1420.sh output in `read-s43.out` (its rc=1 was the
  forward-file count while the watcher still fetched; all 8 are on blx04 now).
- Seed 43 rows, encoded clips: ref D 1.67/1.89/3.21, FF 2.40, ST 0.200, LV 0.150; S D 1.84/2.03/2.90, FF 2.14,
  ST 0.230, LV 0.210; O D 1.74/1.87/3.22, FF 2.35, ST 0.210, LV 0.190; M D 1.73/2.03/2.85, FF 2.73; V D 1.83/1.99/2.83,
  FF 2.13. S: P1 1.10x/1.07x/0.90x MISS at frame 96; P2 FF 0.89x pass, ST 1.15x and LV 1.40x miss (1.011x and 1.050x
  before the encode); P3 pass. O: P1 PASS (1.04x/0.99x/1.00x), FF 0.98x, ST 1.05x pass, LV 1.27x miss (1.027x before
  the encode). M: P1 miss at 96 (0.89x), FF 1.14x miss. V: as S (0.88x at 96).
- Frame 96 at seed 43, softer or another pose: `look-s43/f96-ref-s-o.png` (2x crops) shows S's quills as crisp as the
  authors'; the head sits differently. `tt-project/t1420/dcurve1420.py` (new; per-frame window detail from the lossless
  sources, twin / ref; output `more-s43/dcurve.txt`, `more-s42/dcurve.txt`): S mean over frames 80-106 0.886 (38 of 83
  frames under 0.95), whole frame 0.977, fine detail per unit of coarser detail 0.993; O 0.984 / 1.013; M 0.870 /
  0.936; V 0.869 / 0.986. Seed 42: S 1.019, O 1.017, M 1.001, V 1.001. So the P1 line is a MISS by the number and
  the frame-96 picture line reads "not decided" (softer or pose); my read is pose. S, M and V take another motion path
  at this seed (PSNR before the encode against ref: S 26.53 dB, lowest 21.30 at frame 65; O 28.96; M 25.47; V 26.54;
  S against O 27.59, S against V 53.92).
- Sound, its own quality (`tt-project/t1420/audio1420.py`, new; `more-s43/audio.txt`, `more-s42/audio.txt`; ref from
  the authors' export, AAC, twins from the tree's waveform: not like for like in the codec): no clipped sample in any
  clip. Seed 43 ref peak -3.1 dBFS, rms -19.4, floor -32.5, loud -15.5, over 8 kHz 0.73%; S -0.3 / -18.7 / -36.4 /
  -14.5 / 0.80%, loudness-curve cosine to ref 0.819 (O 0.945). Seed 42 ref -3.1 / -18.9 / -38.2 / -14.4 / 1.04%;
  S -3.1 / -18.7 / -39.9 / -14.4 / 0.79%, cosine 0.996.
- VBench seed 43 (job `vb1420-s43` of this run, list `vb/list-s43.txt`), authors | S: subject 0.9796 | 0.9805,
  background 0.9874 | 0.9896, imaging quality 0.7895 | 0.7899; motion smoothness: see `vb/*-s43-ms.log`.
- yyz2-d35u02 freed at 08:58 PST: the 12 files of `ref-s43` compared by sha256 on both sides and 107 frames counted,
  seed 44's first five forwards are in `move-s44/ref-s44/` (and on yyz2-d30u08), no process of ours left, folder
  removed, change entry 7758 closed, Quad told (note a749e515010f40c0; it also says yyz2-d30u08 follows within the hour).
- Seed 44 ended on yyz2-d30u08 at 08:56 PST (DONE, 107 frames, 8 forwards); its watcher (pid 142309) began the fetch
  at 08:58 PST.
- Seed 44 read and posted (`ROWS hyperflow-cpu s44`, 2 parts, 09:12 PST; texts `notes-out/s44-{1,2}.txt`;
  `read-s44.out`; post folder `post-yyz2-d30u08-s44`, done 09:09 PST, bframes=0, ref-s44.mp4 sha256 4920a273dfc43938...).
  Run log: three noise lines "equal"; forwards 1-5 read back (computed on yyz2-d35u02, "its input equals the loop's"),
  6-8 on yyz2-d30u08 39.68/30.10/30.12 min; decode 17.41 min; final latents tensor sha256 1e8b5d965a989eea.
  Rows, encoded: ref D 1.60/1.63/2.73, FF 2.18, ST 0.200, LV 0.130; S 1.75/1.73/2.61, FF 2.35, ST 0.230, LV 0.160;
  O 1.67/1.66/2.87, FF 2.09, ST 0.220, LV 0.150; M 1.79/1.78/2.86, FF 2.43; V 1.75/1.70/2.58, FF 2.32.
  S: P1 1.09x/1.06x/0.96x PASS; P2 FF 1.08x, ST 1.15x, LV 1.23x MISS (text 1.007x, leaves 1.023x before the encode);
  P3 PASS. O: P1 PASS, FF 0.96x pass, ST 1.10x and LV 1.15x miss. PSNR before the encode against ref: S 26.04 dB,
  O 25.92, M 26.02, V 26.06; S against O 28.19, S against V 53.96. `more-s44/{more,dcurve,audio}.txt`: window detail
  over frames 80-106 twin / ref S 0.955, O 1.053, M 1.040, V 0.939; sound: no clipping, ref peak -1.8 dBFS rms -17.8,
  S -1.5 / -17.9, loudness-curve cosine 0.936.
- Three seeds (`ROWS hyperflow-cpu 3-seeds`, 3 parts, 09:13 PST; texts `notes-out/m3-{1,2,3}.txt`;
  `/home/smarton/fasth3/data/t1420/TABLE-3seeds.txt` from rows1420.py over the three post folders). Means, encoded:
  ref D 1.59/1.79/2.74, FF 2.51, ST 0.193, LV 0.160; S 1.71/1.89/2.62, FF 2.42, ST 0.227, LV 0.207; O 1.64/1.80/2.80,
  FF 2.56, ST 0.210, LV 0.190; M 1.70/1.91/2.68, FF 2.82; V 1.71/1.86/2.57, FF 2.40.
  S against ref: P1 1.08x/1.06x/0.96x PASS; P2 FF 0.96x pass, ST 1.17x and LV 1.29x MISS (gaps 0.033 and 0.047 grey
  levels; 1.013x and 1.033x before the encode; not visible in the difference videos); P3 PASS (within 0.2).
  O: P1 1.03x/1.01x/1.02x PASS; FF 1.02x pass; ST 1.09x, LV 1.19x MISS. M: P1 pass (0.98x at 96), FF 1.12x MISS.
  V: P1 0.94x at 96 MISS, FF 0.96x pass.
  Verdict by RULE-1420.txt: the authors' render is not sharper than ours as served on the mean (seed 43's frame 96,
  0.90x, reads "not decided": pose or softer) and its fur is not steadier; it is steadier on the still background of
  the encoded clips, by a margin that is 1-3% before the encode and not visible. "As flicker-free" is therefore not
  said without that line.
  Open ("not decided" on three seeds): fur-window detail before the encode over frames 80-106, twin / ref, seeds
  42/43/44: S 1.02/0.89/0.96, O 1.02/0.98/1.05, M 1.00/0.87/1.04, V 1.00/0.87/0.94. As served holds about 5% less
  than the authors' late in the clip on two of three seeds, all speed defaults off does not. Settling it needs device
  twins with one default off at a time (a follow-up in this run's hand-off; this task submits no device job).
- VBench (`ROWS hyperflow-cpu vbench`, 09:21 PST; `tt-project/t1420/vbtable1420.py` -> `TABLE-vbench.txt`), authors | S:
  subject 0.9810 | 0.9813, 0.9796 | 0.9805, 0.9784 | 0.9798; background 0.9887 | 0.9861, 0.9874 | 0.9896,
  0.9873 | 0.9872; imaging quality 0.7891 | 0.7904, 0.7895 | 0.7899, 0.7912 | 0.7907; motion smoothness
  0.9953 | 0.9952, 0.9955 | 0.9955, seed 44 still scoring at the hand-off (job `vb1420-s44` of run 5234, started
  09:10 PST; rows `vb/ref-s44-ms.log` and `vb/hfs-s44-ms.log`).
- yyz2-d30u08 freed at 09:17 PST: seed 42's 12 files and 107 frames and seed 44's 8 forwards, latents, run log,
  export and 107 frames compared by sha256 on both sides (`box-d30u08.sums`), no process of ours left, folder removed,
  change entry 7757 closed, Quad told (note ad07f6af2afb6465).
- Exabox staging `/data/smarton/fasth3/t1420` removed at 09:22 PST (never used for a render; no batch of this task
  pending there), change entry 7730 closed. The first try timed out in the tool call and the second met "Stale file
  handle" on a few venv files (two removals at once on the shared disk); a third removed the rest, folder gone.
- `ttp obligation receipt o569` filed 09:23 PST.

## Run 5234, second part (09:21-09:50 PST 12-07): the coordinator's pose-matched row and the four-way table

Coordinator update of 09:15 PST 12-07 (three items), all done:
- (3) `pieces.seen` committed (19841a345aa2).
- (1) Pose-matched row, posted as `ROWS hyperflow-cpu pose-matched` (1/2, 2/2, then 3/3); texts in
  `/home/smarton/fasth3/data/t1420/notes-out/pose-{1,2,3}.txt`. Scripts: `pose1420.py` (head tracking, windows that
  follow the head, pairing by frame number / head position / pose), `tiles1420.py` (where in the fixed window the gap
  sits), `edge1420.py` (three band energies: blur drops the finest band first, content drops them alike). Outputs under
  `/home/smarton/fasth3/data/t1420/pose/`: `s42|s43|s44/pose.txt`, `edge.txt`, `tiles.txt` (43, 44), crop sheets
  `pose-crops-f*.png`, `tiles-f96.png`, `view-*.png`; `so.txt` and `so-end.txt` (S against O directly).
  - Seed 43 frame 96 (0.90x): pose and content, not blur. In frames 80-105 every clip stands still in its own pose
    (head 10-14 px from the authors'), so no pose-matched frame pair exists. On the head itself S reads 1.11x (quills)
    and 1.12x (thin lines) of the authors'; the fixed window's gap sits in the body's back quills (tile column x 180-260:
    -9.3 of -11.2 points), where both fine bands fall alike (0.82 | 0.81) and the crops show crisp edges, fewer and
    thicker quills. Main reads the same 0.89 in the fixed window, O 0.98, A 0.97.
  - Seed 44: S's back quills read slightly soft against the authors' (finest band 0.93, fine per coarser 0.935; seen
    at 3x), O and A do not. Not a steady effect: S against O directly on six draws (late fine detail in the fixed
    window, seeds 42/43/44) 1.01/0.90/0.91 at 4 s, 1.01/1.03/1.06 at 10 s, last 27 frames of 10 s 1.03/1.05/1.07.
  - Seed 42: S 1.02 fixed, 1.01 head-following, 1.09 quills, 1.10 thin lines; the authors' head still moves in 80-105.
- (2) Four-way table, posted as `ROWS hyperflow-cpu four-way` (3 parts; `notes-out/four-{1,2,3}.txt`). Script
  `four1420.sh` (main's 4 s clips of task 1419 through post1420.sh into `four-s<seed>`, then more1420.py, dcurve1420.py,
  rows1420.py, which now knows the arm `main`). Table `/home/smarton/fasth3/data/t1420/TABLE-fourway.txt`.
  Mean over seeds, encoded clips (D8/D24/D96 | FF | ST | LV): authors' 1.59/1.79/2.74 | 2.51 | 0.193 | 0.160; main
  1.65/1.86/2.68 | 2.91 | 0.220 | 0.207; O 1.64/1.80/2.80 | 2.56 | 0.210 | 0.190; S 1.71/1.89/2.62 | 2.42 | 0.227 | 0.207.
  P1 PASS for all three (main 1.04x/1.04x/0.98x, O 1.03x/1.01x/1.02x, S 1.08x/1.06x/0.96x); P3 PASS for all three;
  FF: O 1.02x and S 0.96x pass, main 1.16x MISS from seed 43 alone (3.40 against 2.40), which is motion through its
  larger still mask (54% against 45%; with every head still, frames 80-106: 0.60 / 0.63 / 0.59 / 0.59;
  `four-look/ffmap-s43.png`, `ffmap-s43.txt`, script `ffmap1420.py`); ST and LV MISS for all three on the encoded clips (1.09-1.17x,
  1.19-1.29x), 1.00-1.03x before the encode. Fur before the encode, frames 80-106, seeds 42/43/44: main
  0.96/0.89/1.05, O 1.02/0.98/1.05, S 1.02/0.89/0.96, A 0.99/0.97/1.04. PSNR against the authors': main 28.4/25.6/26.1,
  O 28.6/29.0/25.9, S 29.3/26.5/26.0, A 29.3/29.0/26.6 dB; main against S 30.0/29.6/30.0, main against O 33.2/26.4/29.2.
  What is on in each clip is in `notes-out/four-3.txt`.
- VBench finished (`TABLE-vbench.txt`, no row pending): authors' | S means 0.9797 | 0.9805 subject, 0.9878 | 0.9877
  background, 0.7899 | 0.7903 imaging quality, 0.9953 | 0.9953 motion smoothness.
- Slips: pose note 2/2 (1,174 characters) and 3/3 (1,121) ran over the 1,100-character line.

## Run 5216 (07:30-08:00 PST 12-07, woken by "rows ready: s42"): seed 42 read and posted; export corrected

- Export correction. The first post (`post-yyz2-d30u08-s42`, made by the watcher) encoded the reference with x264's
  default B-frames (bframes=3, 2.94 Mb/s) while the twins of task 1419 have bframes=0 (3.9 Mb/s): not "encoded once,
  the same way". `ADDENDUM-1420-export.txt` (sha256 de551e91..., file time 07:38:52 PST; its own "about 07:50 PST" is
  wrong, the clock was not read) was written after the first post was read and before the re-export existed.
  `post1420.sh` now carries task 1419's x264 line word for word (commit ca98b47b0343), so the watchers of seeds 43
  and 44 export right the first time. Seed 42 re-posted into `post2-yyz2-d30u08-s42` (DONE 07:41:01 PST; ref clip
  bframes=0, 3.73 Mb/s). Pass lines are read only there; the first post is context.
- Seed 42 run log checked: the three noise lines "equal" (condition a447b82385f26b6c, video 3ebc9959f0f2367c, audio
  bb0049736757635b: tensor-form sha256), 8 forwards of 30.06-30.35 min, none read back, video decode 28.15 min
  (1689 s), pipeline call 270.0 min, 107 frames, 8 forward files and the final latents on blx04 (run-log sha256 of
  the final latents tensor 0a02554d336a1f08; the .pt file's own sha256 starts c0e4c1a21d4c2130).
- Rows (one seed; `post2-yyz2-d30u08-s42/TABLE-s42.txt` has the whole table; `python3 -I tt-project/t1420/rows1420.py
  <post folder> [...]` prints it and the pass lines, and the mean over seeds when given several folders):
  ref D 1.50/1.84/2.29, FF 2.95, ST 0.18, LV 0.20, mean Y 123.7/123.0/120.9;
  S (as served) D 1.54/1.91/2.35, FF 2.76, ST 0.22, LV 0.25, mean Y 123.6/123.0/120.8;
  O FF 3.25, M FF 3.30, V FF 2.76 (D within 1.01x-1.05x of ref on all arms).
  P1 PASS on all four arms. P2: fur flicker S and V 0.94x pass, O 1.10x and M 1.12x miss; sign text and leaves miss
  on all arms (S 1.22x and 1.25x), by 0.02-0.05 grey levels. P3 (mean Y, dark.py) PASS, all within 0.3; on the
  head-window luma of perframe.py (a note) O and M sit 2.8 and 2.6 above ref at frames 8 and 24, S and V 1.2.
  P4: 2x crops (frames 8/24/96) and difference frames (30/60/96) of ref, S, O, M, V opened
  (`look-s42/crops-sheet-post2-ref-s-o-m-v.png`, `look-s42/diff-sheet-post2-ref-s-o-m-v.png`): same picture, pose and
  motion; still background equally dark in all five. The pictures do not show the ST/LV gap.
- Where the ST/LV gap comes from (`tt-project/t1420/more1420.py`, `more-s42/more.txt`): on the frames before the
  encode (ref PNG frames, twins' .yuv, luma, frames 24..106) sign text reads ref 0.6578, S 0.6718 (1.021x), O 0.6563;
  leaves ref 0.5739, S 0.5893 (1.027x), O 0.5838: inside the 1.05 line. A luma-only encode gives the same 0.18 / 0.22
  / 0.20 (`more-s42/lumaonly-first.txt`), so the encode's luma step widens a 2-3 % gap to 22-25 %; the colour planes
  are not the cause (`chroma1420.py`, `more-s42/chroma.txt`: U text 0.384 / 0.416, V text 0.421 / 0.482, ref / S, not
  like for like: ref's planes come from RGB PNG through swscale).
- First pass, luma PSNR per frame before the encode: ref vs S mean 29.27 dB (lowest 23.25 at frame 78; f0 45.84, f8
  35.82, f24 30.65, f96 28.04); ref vs O 28.59; ref vs M 29.06; ref vs V 29.28; S vs O 30.84; S vs M 31.60; S vs V
  53.97. The card's own figures: 43-50 dB same setup, about 34 and 27 dB across attention backends or GPU counts. The
  HiFi4 arms (O, M) are not closer to the reference than S.
- Posted: `ROWS hyperflow-cpu s42` in 3 parts at 07:47 PST (the obligation progress note says 07:58 PST: wrong by
  11 min, same cause). `pieces.seen` has `post-yyz2-d30u08-s42` (commit 7b3471e754d3).
- VBench for ref and S of seed 42 started 07:50 PST: `ttp detach vb1420-s42` (run 5216, pid 3118491),
  `fasth3-score --local --list /home/smarton/fasth3/data/t1420/vb/list-s42.txt` (rows: three fast dimensions, then
  motion_smoothness, per clip); logs `/home/smarton/fasth3/data/t1420/vb/{ref,hfs}-s42-{fast,ms}.log` (`VB {json}`).
- New: `tt-project/t1420/read1420.sh SEED BOX [POSTDIR]` does the mechanical read of a finished seed (run-log lines,
  rows and pass lines, more1420.py, the two look sheets, the VBench list); it judges nothing.
- State at 07:51 PST: seed 43 on yyz2-d35u02 has 7 forwards kept, seed 44 on yyz2-d30u08 has 6. Estimates: seed 43
  rows about 08:55 PST, seed 44 rows about 09:00-09:30 PST. yyz2-d30u08 still renders seed 44: no clean-up yet.
- Not done: audio not compared (the reference's sound is in `ref-yyz2-d30u08-s42/authors-export.mp4`, the twins'
  audio in `t1419/out/<arm>/*.aud.npy`); seeds 43 and 44; the three-seed verdict; box clean-up and the note to Quad.

## Run 5195 (06:02-06:15 PST 12-07, deep wake by a task update with no new text): state check only
- No new update text reached this run (the three newest are 03:30, 03:50 and 04:30 PST, all handled by runs 5165-5180).
- Read at 06:04 PST (one capped ssh per box): seed 42 on yyz2-d30u08 6 kept, forward 7 at block 12/50 (36 s a block
  alone), last forward due about 06:56 PST; seed 43 on yyz2-d35u02 4 kept, forward 5 at block 16/50 (60 s a block
  paired); seed 44 on yyz2-d35u02 3 kept, forward 4 at block 48/50, forward 5 due about 06:55 PST, so the mover
  should take it over with 5 kept. Mover (pid 142286) and the three watchers alive (state files written 05:59-06:03 PST);
  memory available 372 GB on yyz2-d30u08, 238 GB on yyz2-d35u02.
- Estimates unchanged: rows of seed 42 about 07:20 PST, seed 43 about 08:40-09:05 PST, seed 44 about 09:00-09:25 PST.
- Nothing judged: no clip has ended. Next step unchanged (section below).

## Run 5180 (05:07-05:35 PST 12-07, deep wake): the move of seed 44 is automated, the probe follows it
Coordinator's decision of 04:30 PST: one render per host. When seed 42's last forward is kept on yyz2-d30u08
(about 06:55 PST, estimate), seed 44 leaves yyz2-d35u02 for yyz2-d30u08 and seed 43 runs alone on yyz2-d35u02.
- State read at 05:08 PST: seed 42 on yyz2-d30u08 in forward 5 of 8 (4 kept, 30.14 min a forward alone); seed 43 on
  yyz2-d35u02 in forward 4 (3 kept); seed 44 on yyz2-d35u02 in forward 3 (2 kept; 48.8 min a forward paired).
- Mover: `tt-project/t1420/bean/move1420.sh`, detached job `move-s44` of run 5180 (local pid 142286, resumable), log
  `/home/smarton/fasth3/data/t1420/move-s44.log`, state folder `/home/smarton/fasth3/data/t1420/move-s44/`
  (`deadline`, `prestage.ok`, `ok-forwardNN.pt`, `forwards.sha256`, `trigger`, `moved`, mirror `ref-s44/`).
  It (1) put seed 44's start noise and `text-state.pt` on yyz2-d30u08 (sha256 equal blx04's; done 05:16 PST);
  (2) copies each kept forward of seed 44 yyz2-d35u02 -> blx04 -> yyz2-d30u08 with sha256 equal on the three
  (forward00 05:18 PST, forward01 after it; about 2 min a file); (3) when seed 42's progress has forward index 8 or
  DONE: waits for seed 44's forward in progress if it is within 10 min of kept, stops watcher `beanw3-s44` (run 5165)
  and seed 44's render on yyz2-d35u02 by its process group (pid checked against the pid file), syncs the last kept
  forward, starts `bean-s44` on yyz2-d30u08 with `CPUS=36-63 THREADS=28`, checks the "read back from" lines, posts
  a note, the o569 progress, one line to Quad, edits changes 7757 and 7758; (4) becomes seed 44's watcher on
  yyz2-d30u08 (frames to `ref-yyz2-d30u08-s44/`, rows in `post-yyz2-d30u08-s44/`).
- CPUs 36-63, not 4-31 as the update worded it: they are the SMT siblings of 4-31, so the same 28 cores, and seed 42's
  decode (still pinned to 4-31 with its threads) shares no logical CPU with seed 44's forwards. After seed 42's
  decode ends seed 44 has the 28 cores alone. Said in the ack note of 05:15 PST.
- Hold: `touch /home/smarton/fasth3/data/t1420/move-s44.hold` keeps seed 44 paired on yyz2-d35u02 (if Quad asks for
  yyz2-d30u08 back before the move). Mover exit codes: the watcher's after the move; 3 seed 42 ended without its
  last forward; 4 held, no move by its 4 h deadline, or the stop was refused; 5 a step failed after seed 44 was
  stopped (then: read the log's last 20 lines; seed 44's forwards are all in `move-s44/ref-s44/` on blx04, start
  `bean-s44` again on a free box with them).
- Probe `probe1420.sh` rewritten: seed 44 follows `5180/move-s44` (or `5165/beanw3-s44` once `fail-move-s44` is in
  `pieces.seen`); it wakes on a finished clip (`post-<box>-s<seed>/DONE`, either box), on a job that ended without
  rows, and on a move triggered over 30 min ago and not done (`stuck-move-s44`). Not on single forwards.
- Estimates (05:30 PST): seed 42's last forward 06:55 PST, its rows about 07:20 PST; seed 44 on yyz2-d30u08 from
  about 07:00 PST with 5 forwards kept (4 if forward 5 is over 10 min away), ends 08:30-09:00 PST, rows about
  09:00-09:25 PST; seed 43 alone from about 07:00 PST, ends about 08:15-08:40 PST, rows about 08:40-09:05 PST.
- Nothing judged in this run: no clip ended.

## Run 5165 (03:28 PST 12-07 on, deep wake): yyz2-d26u08 left, seed 44 continues on yyz2-d35u02
Order: coordinator update of 03:30 PST 12-07 (Quad's note 468e5de2f575d87b: yyz2-d26u08 is with Mithu Nair's team).
- Measured first forwards (watcher logs): yyz2-d26u08 seed 44 30.44 min (1,826 s), yyz2-d35u02 seed 43 29.92 min,
  yyz2-d30u08 seed 42 30.06 min; each 28 threads on CPUs 4-31. The watchers posted the three rate notes at 03:25-03:27 PST.
- yyz2-d26u08 left at 03:34 PST: watcher `beanw2-s44` stopped (`ttp detach --stop`); forward00.pt (sha256 b07315d7...,
  equal on both sides), run.log, progress.jsonl and the detach log copied to
  `/home/smarton/fasth3/data/t1420/ref-yyz2-d26u08-s44/`; render stopped by its process group (`kill -- -877559`: driver
  877559 and render 877566, both ours, checked gone); `/home/smarton/fasth3-ref1420` removed and checked gone; machine
  change 7756 closed; Quad told (reply eb8d09d129f520d2). Lost: about 9 min of forward 2.
- Seed 44 on yyz2-d35u02 since 03:35:41 PST: `ttp detach --remote yyz2-d35u02 --dir /home/smarton/fasth3-ref1420/detach
  bean-s44 -- env CPUS=36-63 THREADS=28 bash /home/smarton/fasth3-ref1420/bin/job1420.sh 44` (driver pid 1445341, render
  pid 1445348). Staged from blx04: `noise-s44/` and d26u08's forward00.pt (`stage-bean/yyz2-d35u02-s44.sha256`, equal on
  the box); text-state.pt copied on the box from ref-s43 (sha256 eb3dd7ee..., blx04's). run.log 03:36:29 PST: the three
  noise lines "equal" and "forward 1: read back from forward00.pt (its input equals the loop's)": the two Beanfield boxes
  make bit-equal inputs, so the state is portable between them. Seed 44: forward 1 computed on yyz2-d26u08, forwards
  2-8 on yyz2-d35u02.
- Core sets on yyz2-d35u02 (32 cores, 64 threads, weka on CPUs 1-2): seed 43 keeps CPUs 4-31; seed 44 has 36-63, their
  SMT siblings (no logical CPU shared; the box has no second set of free physical cores).
- Watcher of seed 44: `beanw3-s44` (run 5165; `env PROG=1 CPUS=36-63 bash bean/watch1420.sh yyz2-d35u02 44`); it fetches to
  `ref-yyz2-d35u02-s44` and posts into `post-yyz2-d35u02-s44`. probe1420.sh's table names it.
- Cross-host check of forward 1, seed 44, blx04 (12 threads, Intel) against yyz2-d26u08 (28 threads, AMD), file
  `ref-yyz2-d26u08-s44/cmp-forward1-blx04-vs-d26u08.json` (`scratch-tmp/cmpfwd.py`): input x max abs difference 1.0e-3,
  rms 1.2e-6 (std 1.0; audio input equal); output v PCC 0.99999999992, rms 1.8e-5 against std 1.41 (max abs 7.2e-3);
  audio output rms 6.2e-6. The two hosts agree on forward 1 to rounding. 9,248 s on blx04 against 1,826 s (5.06 times).
- Part B of the update: nothing to stop on blx04, its render had ended itself at 03:16 PST (run 5163 below).
- Paired rate on yyz2-d35u02 (read 03:48 PST, progress.jsonl block rows): seed 44 forward 2 (started 03:36:30 PST) block
  4 at 236.8 s, 8 at 470.0 s, 12 at 701.7 s = 58.5 s a block; seed 43 forward 2 (started 03:24:40 PST) block 20 to 24
  237.3 s, 24 to 28 236.1 s = 59.2 s a block; alone 35.85 s a block (143.4 s per 4). Pairing costs each render 39% of
  its speed (factor 1.63; the pair does 1.22 times the work of one alone). The update's limit is half, so both stay
  paired. A paired forward: 48.8 min. Estimates (not measured): seed 43's forwards end about 09:00 PST, seed 44's about
  09:15 PST (alone for its last part), rows about 09:45 PST; seed 42 alone on yyz2-d30u08 about 06:57 PST, rows about
  07:20 PST. Not taken: seed 44 alone first (about 07:10 PST) and seed 43 after it (about 10:25 PST). If the
  coordinator orders it: `ssh yyz2-d35u02 kill -STOP 1368676` (seed 43's render, ours, pid in `ref-s43/pid`) and
  `kill -CONT 1368676` when seed 44 has ended; nothing is lost, the process keeps its memory.
  Note posted 03:50 PST (`ROWS hyperflow-cpu yyz2-d35u02-rate (paired, measured)`).

## Run 5163 (03:23-03:35 PST 12-07, a standard wake): the blx04 render ended itself; nothing judged
- Woken by the probe line "the blx04 chain chain1420c ended (rc 4) without DONE". Cause, from the log's last line
  (`/home/smarton/fasth3/data/t1420/ref-s44.log`, also `MEMORY-STOP.txt`): "refrun1420 03:16:19 PST: 52 GB of host memory
  available, under 60 GB: this run ends itself, its forwards on disk are kept". That is refrun1420.sh's own floor rule
  (FLOOR_GB 60), not a crash and not a stop of ours. Nothing was stopped by hand.
- What took the memory: the render held 129-149 GB, and task 1417's old Eros reference (ref1412.py, pid 3321083,
  started about 02:58 PST) had grown to 80 GB by 03:24 PST. At 03:24 PST `free -g` reads 278 GB available again.
- blx04 kept forward 1 only: `/home/smarton/fasth3/data/t1420/ref-s44/forward00.pt` (ended 02:04 PST, 9,248 s). It was
  about 72 min into forward 2. Not restarted on blx04: user msg 3618 asks to move the renders off blx04, the host has no
  room for it beside task 1417's render, and yyz2-d26u08 is about 5 times faster.
- Marker `/home/smarton/fasth3/data/t1420/blx04-s44-ended` written by this run with that reason, so the seed-44
  watcher skips its stop step (it would have posted "ended as the update orders", which would be false) and the probe
  no longer wakes on the chain. `blx04-s44` added to `pieces.seen`.
- Beanfield renders at 03:19 PST (mirrored logs `tt-project/state/runs/5153/bean-s<seed>.remote.log`): seed 44 on
  yyz2-d26u08 at block 40 of 50 of forward 1 after 1,460 s, seed 43 on yyz2-d35u02 at block 40 after 1,435 s, seed 42 on
  yyz2-d30u08 at block 32 after 1,153 s at 03:14 PST (one ssh read failed at 03:19 PST, inside the watcher's retries).
  About 30.4 min a forward from the blocks (projected, not a measured forward): 8 forwards end about 06:57 PST, then the
  decode, the fetch and post1420.sh (estimate about 08:30 PST, conservative 10:30 PST). All three watchers still run.
- For the deep run that reads seed 44: compare yyz2-d26u08's forward00.pt with blx04's (same noise, same code, fp32):
  a cross-host check of forward 1 (next step 5).

## Run 5153 (02:31-03:10 PST 12-07): the renders moved to three Beanfield boxes
Orders: coordinator updates of 02:10 and 02:50 PST 12-07 (user msg #3618, verbatim: "can you move them elsewhere?").
- Renders started 02:47 PST 12-07 with `ttp detach --remote <alias> --dir /home/smarton/fasth3-ref1420/detach bean-s<seed>
  -- bash /home/smarton/fasth3-ref1420/bin/job1420.sh <seed>`:
  yyz2-d26u08 (bh-glx-803-d26u08) seed 44; yyz2-d30u08 (bh-glx-803-d30u08) seed 42; yyz2-d35u02 (bh-glx-803-d35u02) seed 43.
  Same request and switches as blx04: authors' code at 1dd2f342, fp32, dense, 107 frames 1344x768, 8 forwards, the start
  noise of `noise-s<seed>` (the ltx-rt tree's own noise call), text conditioning `ref-s44/text-state.pt` from blx04.
  Seed 44 has blx04's `forward00.pt` staged: ref1420.py reads it back only if its input equals the loop's bit for bit
  (run.log line "forward 1: read back from forward00.pt"), else it computes forward 1 again.
- Each box: AMD EPYC 9354P, 32 cores / 64 threads, 566 GB memory. Weka client pinned to CPUs 1 and 2. The render runs
  `taskset -c 4-31` with 28 threads: one per physical core, cores 0-3 left free, SMT siblings (32-63) unused.
  Host CPU only; nothing done to the chips. Everything is under `/home/smarton/fasth3-ref1420` (venv, uv cache, HF home,
  model files, outputs); nothing installed outside it; no token or key on a box.
- A departure from the update's "copied from blx04 over ssh", kept and reported: the ssh route from blx04 carries about
  0.5 MB/s up (20 MB took 40.7 s) and 0.7 MB/s down, so 75 GB of weights would take about two days. Each box fetched the
  public files itself without a token (`hf download MiniMaxAI/MiniMax-H3` parts + `VideoRebirthAI/hyperflow`
  `minimax_h3_hyperflow_8step_v1.0.safetensors`, 73 GB + 2.7 GB in 3 min) and the packages of
  `exabox/requirements-ref.txt` from PyPI and download.pytorch.org (torch 2.14.0+cpu, uv, Python 3.10). job1420.sh
  starts the render only if every file's sha256 equals blx04's lists (`bean/SHA256SUMS.h3-parts`, 37 files, from
  `/home/smarton/models/minimax-h3/SHA256SUMS`; `bean/SHA256SUMS.lora`). Code, runner, noise, prompt, start picture and
  text conditioning went from blx04 by rsync (`bean/stage1420.sh ALIAS SEED`, 48-49 files, manifest checked on the box).
- Quad told first: note 97d3dcd02bb9ec65 (boxes held from about 03:00 PST, released by 15:00 PST 12-07).
  Ledger: `ttp machines change` 7756 (yyz2-d26u08), 7757 (yyz2-d30u08), 7758 (yyz2-d35u02), undo
  `ssh <alias> rm -rf /home/smarton/fasth3-ref1420`, expire in 3 days.
- Watchers on blx04 (`bean/watch1420.sh ALIAS SEED`, `ttp detach ... --resumable --idle-ok`): `beanw2-s44`
  (`STOP_BLX=1 PROG=1`), `beanw-s42`, `beanw-s43`; rc and log in `tt-project/state/runs/5153/`; their own logs and state
  in `/home/smarton/fasth3/data/t1420/bean-<alias>-s<seed>.{log,state}`. Every 4 min one ssh reads
  `bin/status1420.sh <seed>` on the box. They post `ROWS hyperflow-cpu <alias>-rate` (projected from the block rows,
  then measured after the first forward computed there), a result row per forward, and at DONE fetch
  `ref-s<seed>/` (frames first, forward files after) to `/home/smarton/fasth3/data/t1420/ref-<alias>-s<seed>` and run
  `post1420.sh` into `/home/smarton/fasth3/data/t1420/post-<alias>-s<seed>` beside the twins that exist of
  `/home/smarton/fasth3/data/t1419/post/clips/{hfs,hfo,hfm,hfv}-ex4s-n107-f8-a-s<seed>-raw.mp4`.
  (`beanw-s44` was stopped by me at 02:52 PST and restarted as `beanw2-s44` with one more sentence in its note.)
- Hand-over of the blx04 render (update 02:10 PST, rule 3) is in the seed-44 watcher: once yyz2-d26u08 has more forward
  files than blx04, has computed one itself in under 154 min, is alive and has block rows in the next forward, it runs
  `ttp detach --stop tt-project/state/runs/5119/chain1420c.rc`, writes `/home/smarton/fasth3/data/t1420/blx04-s44-ended`
  and posts a note. blx04's forward files stay in `ref-s44/`.
- First reads, 02:54-02:58 PST 12-07 (all three boxes): setup ok ("37 model files and the adapter equal blx04's sha256"),
  render started 02:54 PST with 507-513 GB available, components loaded in 7 s, the three noise lines read "equal",
  render process on CPUs 4-31 at about 2,820% CPU, 141 GB held. yyz2-d26u08: "forward00.pt is on disk but its input
  differs from the loop's: computed again", so blx04's forward 1 is not reused and that box computes all 8 forwards
  of seed 44 (the noise and the text conditioning are the same files; what differs between the hosts was not searched:
  the start picture's VAE encode runs on each host). Block 4 of 50 after 144-147 s on each box: about 30 min a forward
  from the blocks (an estimate until a forward ends), about 4.1 h for 8, last forward about 07:00 PST, decode after
  (not measured on these hosts). blx04's forward 2 ends about 04:39 PST, so the hand-over should fall near 03:56 PST.
- blx04 rate: forward 1 of 8 took 9,248.4 s (154.14 min), ended 02:05 PST 12-07 (12 threads on shared CPUs 48-63).
  Note `ROWS hyperflow-cpu blx04-rate` posted 02:36 PST.
- Exabox in this run: `start1420.sh 44` at 02:32 PST picked bh-glx-120-b04u02; its CPU-only pre-check (Slurm job 260819,
  02:32-02:35 PST, ended by itself) did not pass: HugePages_Free 0 and 168.8 GB available. The node stays out by the
  charter's rule; the chain `exa1420` ended rc 1 having submitted nothing else; no batch of this task is pending there.
  `exabox-state/chain.state` exists now, so the probe no longer looks for an exabox node.


## The blx04 render (what ran before run 5153, and still runs until the hand-over)
- `ttp detach chain1420c` (started 23:24 PST 12-06; chain pid 1214517): `tt-project/t1420/chain1420.sh`, seeds 44, 42, 43
  one after another. Log `tt-project/state/runs/5119/chain1420c.log`, rc `tt-project/state/runs/5119/chain1420c.rc`.
  (`chain1420` and `chain1420b` were stopped by me, rc 137: not failures.)
- Seed 44 render: python pid in `/home/smarton/fasth3/data/t1420/ref-s44/pid`; log `/home/smarton/fasth3/data/t1420/ref-s44.log`
  and `ref-s44/run.log`; rows in `ref-s44/progress.jsonl`; `ref-s44/DONE` when it ends.
- 12 threads on CPUs 48-63 through fasth3-cpu (`FASTH3_CPU_THREAD_CAP=12 FASTH3_CPU_LIST=48-63`, set in `refrun1420.sh`;
  `REF_THREADS`, `REF_CPUS` change them), fp32, dense attention in query-row chunks (ADDENDUM).
- Why the relaunch: `chain1420b` ran 8 threads on CPUs 16-23 (the wrapper's default). Task 1412's ComfyUI render is pinned to
  the same 8 CPUs and every task's fasth3-cpu batch lands there. Measured 23:17 and 23:21 PST 12-06 (10 s and 8 s samples of
  /proc): my render got 1.8 to 2.0 cores of 8 (each thread 22-25%), task 1412's 1.95; all 32 of our CPUs under 3% idle
  (load average about 107: other projects' builds and tests at nice 19, daemons at nice 0). At that share a forward
  would have taken about 9 h or more. The first forward of `chain1420b` had run 9 min when I stopped it; the text stage
  (773 s; 446 s on 12-02) is kept in `ref-s44/text-state.pt` and is not run again.
- Relaunch checked 23:27-23:28 PST 12-06: `run.log` says "conditioning read from text-state.pt", components loaded in 64 s,
  the pipeline call began 23:26:49 PST; render pid 1301453, `Cpus_allowed_list` 48-63, 141 GB held. A 10 s sample of
  /proc: the render got 4.61 cores (12 threads at 0.36-0.42 each), against 2.0 before; all four of our CPU groups still
  under 1 core idle of 8 (load average 142). CPUs 48-63 are the hyperthreads of 16-31, so 4.6 is not 4.6 free cores.
- Projection before forward 1 ends (an estimate, not a measurement): 2.3 h a forward was the figure for 8 free cores;
  at 4.6 shared cores that is 4 to 6 h a forward, 32 to 48 h for the 8 forwards of seed 44, less if the other
  projects' builds end. The chain posts the measured projection after forward 1 (`ROWS ref-s44 projected: ...`).
  The first run's noise lines (23:18 PST) read "equal" for all three draws; the relaunch prints them again when its
  first forward starts.
- Seeds 42 and 43 at this rate: two more days each. They stay in the chain, but they do not fit the user's hours.
- The faster route (ordered by the coordinator 23:35 PST 12-06, tightened 00:02 PST 12-07): see "Exabox arm" below.
- Memory: the render holds about 140 GB; the runner ends itself (exit 75) under 60 GB available; forwards on disk
  (`forwardNN.pt`) are replayed on a relaunch of the same chain under a new detach name (`chain1420d`).

## Exabox arm (run 5130, 12-07)
- Order: the exabox render is the one that counts; only nodes bh-glx-120-a07u02 and bh-glx-120-a07u08; plain sbatch through
  the toolkit; never preempt; seed 44 first, 42 and 43 only after seed 44's rate is known; post `ROWS hyperflow-cpu timing`
  after forward 1. The blx04 render is never stopped.
- State at 00:17 PST 12-07 (sinfo): both named nodes are DOWN+DRAIN ("dc-team-assignment-keep-drained : Not responding",
  since 12-03 02:29) and sit in partition bh_rev_c_sp4_A2A9. Nothing can be submitted to them. I asked the coordinator
  (high notify, 00:1x PST) which node to use; my pick: bh-glx-110-a08u14 (partition bh_110a_sc16, limit 6 h, idle, on our
  CPU-scoring list FH_SCORE_OK). No answer yet when this was written. The order says "No other node or partition", so
  nothing was submitted elsewhere.
- State at 00:30 PST 12-07: staging ended 00:26 PST with rc 0 (manifest ok, 50 files; `venv.rc` 0; the adapter file is in
  /data/smarton/fasth3/models/lightx2v-h3-turbo/; the login node's fh-submit.sh is the `--ref-render` one, sha256
  1a4b41124adf8643; 1.2 G; exabox ledger #7730). Both named nodes still drained; bh-glx-110-a08u14 idle. No Slurm job of
  this task was ever submitted. Run 5130 handed off `blocked` with the node question (pick: bh-glx-110-a08u14).
  For bh-glx-110-a08u14: `exabox/part` = bh_110a_sc16, `exabox/minutes` = 330 (the partition's limit is 6 h).
  Seeds 42 and 43 are not staged yet: `exabox/stage1420.sh 42` (it copies `noise-s42/`; the text state is the same
  request's, so copy `ref-s44/text-state.pt` to `ref-s42/` on exabox first or let the job run the text encoder there:
  the text encoder files are not linked into `model/`, so the copy is the way).
- Toolkit: `fh-submit.sh --ref-render` (cpu jobs up to 480 min, name ref-*, at most 2 nodes; commit 6e2387f6a877, test
  `tt-project/exabox/test_refrender_time.sh`). Without it the toolkit refuses cpu jobs over 30 min.
- Staged on the login node by `exabox/stage1420.sh 44` (log `tt-project/state/runs/5130/stage1420.log`): under
  /data/smarton/fasth3/t1420: `src-hyperflow/repo` (commit in `src-hyperflow.commit`), `bin/` (runner, job scripts,
  package list, blx04's SHA256SUMS of the H3 model), `in/` (prompt, start picture), `noise-s44/`, `ref-s44/text-state.pt`
  (the text conditioning made on blx04: no text encoder run there), `model/` (links to the shared
  /data/smarton/fasth3/models/minimax-h3 plus modular_model_index.json), `venv/` (uv, python 3.10, the 51 packages of
  blx04's venv-ref; `venv.rc` 0 when built). MANIFEST.sha256 is checked on arrival. The link is slow (about 0.1 MB/s seen).
- Jobs: `exabox/precheck-job.sh` (CPUs, memory, python, HF route, sha256 of every H3 file the render reads and of the
  adapter, a --dry of the runner; prints PRECHECK PASS), `exabox/render-job.sh` (threads = physical cores, refuses under
  170 GB available, `--block-progress 4`), submitted by `exabox/sub1420.sh precheck | render SEED` (node from `exabox/node`,
  which must be a line of `exabox/nodes-allowed`; minutes from `exabox/minutes`, default 300; partition from `exabox/part`
  if set). State on exabox: `bash /data/smarton/fasth3/t1420/bin/status1420.sh 44 [JOBID]`.
- Chain: `ttp detach exa1420 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1420/exa1420.sh 44`. It syncs the
  small files, checks the venv, runs the pre-check once per node, then render pieces until DONE, posts the timing notes
  (projected from block rows, measured after forward 1), fetches the frames to
  `/home/smarton/fasth3/data/t1420/ref-exabox-s44/` and runs post1420.sh beside the device twins into
  `/home/smarton/fasth3/data/t1420/post-exabox-s44/`. Runtime state: `/home/smarton/fasth3/data/t1420/exabox-state/`
  (chain.state, JOBS.txt, precheck-<node>.pass); logs `/home/smarton/fasth3/data/t1420/exa1420.log`, `exa1420-chain.log`.
- To start once a node is named: put its name in `exabox/nodes-allowed` and `exabox/node` (and `exabox/part`,
  `exabox/minutes` if the partition's limit is under 300 min), commit them with tp-commit, launch the chain.

## Exabox arm, run 5139 (00:55-01:15 PST 12-07): no listed node is usable, nothing submitted
Order (coordinator update 00:50 PST 12-07): one idle, undrained node of partition bh_wan_machines from
bh-glx-120-{a06,a08,a09,b02,b03,b04,b05}u{02,08}; not a07u02/a07u08, not b03u02; b04u08 is task 1417's. Before the first
sbatch read `ttp said exabox nodes --all-projects`; pre-check, staging batch, render with `--ref-render`; step aside for a
waiting job before each forward.
- `ttp said exabox nodes --all-projects` (00:5x PST): five user messages (ids 1108, 1050, 1042, 1027, 1014); none names
  nodes or partitions that leave a listed node out.
- Node read 00:56-00:57 PST and again 01:10 PST (sinfo, squeue over the shared connection): bh_wan_machines holds 8
  nodes, all drained: b03u02, b04u02, b04u08, b05u08 (reason "slurm 25.05 upgrade"), b02u02 (diim-913-bus-bar), b02u08
  (diim-963-bus-bar), b05u02 (diim-1207-smarton-bus-bar), b03u08 (system-lid-closing-hritwik). a06u02, a06u08, a07u02,
  a07u08, a08u02, a08u08, a09u02, a09u08 are in partition bh_rev_c_sp4_A2A9 now, all drained
  (dc-team-assignment-keep-drained, firmware update). The partition's time limit is `infinite` (a render piece gets 480 min).
- So no Slurm job of this task was submitted in this run (none to record). Note posted 00:58 PST and a high notify to the
  coordinator: wait for a listed node, or name one outside the list. Idle outside the list at 00:57 PST:
  bh-glx-110-a09u20 and bh-glx-110-a08u20 (partition bh_110a_sc16, 6 h limit; the toolkit has a09u20 as a fallback node).
  The cpu_only nodes have about 32 GB (the render holds about 141 GB). No answer by 01:14 PST.
- Read 01:12 PST (the toolkit's own read-only `fh-submit.sh --check --mode cpu --ref-render`): neither of the two can
  carry the render. bh-glx-110-a09u20: "only 60 G of free host memory (need 64 G)", and the render needs 170 GB
  available. bh-glx-110-a08u20: allocated to another job now, and not cleared by a stage job of ours. So the pick of
  the 00:58 PST notify (bh-glx-110-a09u20) is withdrawn: the exabox arm waits for a listed node to leave drain.
- Pending in bh_wan_machines at 01:10 PST: sosborne magi2-pr (2 jobs, no node named, "ReqNodeNotAvail, May be reserved
  for other job"), nwoodall klein-w4-canvasdeep (held by its user), smarton-t14977 for b04u08, smarton t14835-tray3/4_alone
  for b05u08, ci-provisioner fabric-health jobs for b05u08, b02u02, b02u08. When a node leaves drain these go first.
- The toolkit's own rules for a node (`tt-project/exabox/remote/fh-submit.sh`, `usable`): keep-off list (a08u02, b02u02,
  b02u08, b03u02, a07u08), held (a06u02, a08u08); a node of its FH_STAGED list (a09u08, a06u08, a09u02, b05u08, b04u08,
  b05u02, ...) takes a job of ours only with `/data/smarton/fasth3/nodes/<node>.ok` (on exabox today: a06u08 only) or, for a
  cpu job, when it is on FH_SCORE_OK (a09u08). b03u08 and b04u02 are on none of these lists: the toolkit takes a cpu job
  there once the node is idle and its last fabric health check passed. `.ok` and `.fit` files are written only by the
  toolkit's own node-check and stage jobs: nothing of task 1420 writes them. `exabox/pick1420.sh` asks the toolkit
  (`fh-submit.sh --check`, read-only) and picks only a node it calls usable now.

Scripts made ready in this run (none has run on exabox yet; self-tests on blx04 only):
- `ref1420.py --yield-cmd CMD`: before each forward a process computes after its first, CMD is run; exit 0 = a job of
  another tenant waits: the run ends with exit 75, every forward so far on disk. A job always computes one forward, so a
  queue that never empties cannot stall the render. The blx04 render of seed 44 loaded the file before this edit and runs
  without the option; without the option the code path is unchanged.
- `exabox/yield1420.sh NODE` (read-only; squeue, sinfo): exit 0 and `job <id> of <user> (<name>, <reason>)` when a job
  that is not FastH3's (name not `smarton-fasth3-*`) waits for the node: it names the node, or names none and sits in one
  of the node's partitions with reason Resources, Priority or "ReqNodeNotAvail, May be reserved..."; held jobs and jobs
  waiting on drained nodes do not count. Exit 0 too when the node is draining or in maintenance. 1 none, 2 queue unreadable
  (the render goes on). Self-test: `YIELD_SQ=<rows file> YIELD_PARTS=<list> [YIELD_STATE=draining] exabox/yield1420.sh NODE`;
  12 made-up and real rows of 01:10 PST gave the expected exits.
- `exabox/seccheck-job.sh`: the charter's seconds-long CPU-only pre-check (node answers, CPUs, memory, hugepages; fails
  with 0 free hugepages or under 170 GB available). `exabox/precheck-job.sh`: the staging batch (python, weights sha256,
  dry run), now also runs the yield check from the render's own environment and fails when the queue cannot be read.
- `exabox/render-job.sh`: passes `--yield-cmd`; logs one yield check at its start (not acted on: Slurm has just given the
  node to this job). `exabox/sub1420.sh seccheck | precheck | render SEED`: partition bh_wan_machines unless
  `exabox/part` says otherwise; node state must be idle, mixed or allocated in that partition; render time = min(480,
  the partition's limit). `exabox/nodes-allowed`: b03u08, b04u02, a06u08, a09u08, b05u08, b05u02, a09u02 (order of preference).
- `exabox/pick1420.sh [--dry]` picks the node into `/home/smarton/fasth3/data/t1420/exabox-state/node`;
  `start1420.sh [SEED]` = pick + `ttp detach exa1420 --idle-ok "waits on exabox Slurm jobs" -- bash exa1420.sh SEED`;
  `exa1420.sh`: seccheck job, node healthy, staging batch, node healthy, then up to 12 render pieces; a piece that
  stepped aside (job rc 75) is queued again five minutes later; notes `ROWS hyperflow-cpu timing exabox (projected |
  measured)`. `probe1420.sh`: the wait probe (below).
- blx04 at 01:10 PST: render pid 1301453 alive, forward 1 running since 23:30 PST 12-06 (100 min), no forward file yet,
  so no measured rate. The chain `chain1420c` (files in `tt-project/state/runs/5119/`) posts `ROWS ref-s44 projected`
  when a forward ends.

## Device twins of seed 44 (task 1419, read only; coordinator 00:02 PST 12-07)
- S, as served: `/home/smarton/fasth3/data/t1419/out/hfs/hfs-ex4s-n107-f8-a-s44.{yuv,json,rows.npy,aud.npy}` (blx04 job 450);
  O, speed defaults off: `/home/smarton/fasth3/data/t1419/out/hfo/hfo-ex4s-n107-f8-a-s44.*` (job 449). Tree 3170ed33b257.
  Raw x264 crf 17 exports: `/home/smarton/fasth3/data/t1419/post/clips/<name>-raw.mp4`. Seeds 42 and 43 beside them.
- Compared with the reference run, from the twins' json (00:25 PST 12-07): prompt sha256 f5588a0c87f7 (1215 chars) equal;
  start picture file bytes equal (sha256 fa775f75695ceac3 for both paths; the json's own picture hash 8329736bfdb8ab30 is
  of another form); adapter weights sha256 9297f450.. equal; start noise video rows 291b63a011ae4d3c and audio
  52374fc7a3026b0c equal; 8 forwards, 107 frames, 1344x768; video and audio sigma grids equal at all 9 points to the
  authors' grid after its shift (12 video, 3 audio: 1, 0.99391, 0.98429, 0.96606, 0.92308, 0.83494, 0.69685, 0.46875, 0;
  audio 1, 0.97608, 0.93998, 0.8768, 0.75, 0.55843, 0.36495, 0.18072, 0); keyframe noise level 0.999 on both sides
  (diffusers `keyframe_noise_aug`).
- Not compared: the condition (keyframe) noise rows. The twins' json records only the video and audio noise sha256.
  The reference loads the tree's own condition draw (tree 74d30a3909cd, rows sha256 d38d8f9668b903f9); the twins ran tree
  3170ed33b257. The three draws come from one generator in order condition, video, audio, so equal video and audio draws
  make an equal condition draw likely, but that is an inference, not a comparison.
- S and O differ in: matmul fidelity (S HiFi2 for qkv and ff1, O HiFi4 everywhere), step cache, AdaLN precompute, prompt
  reuse, VAE decoder fidelity (see `arm_env` in the json). Both ran dense attention on all 8 forwards (pattern dddddddd).

## Next step (exact)
State after run 5234 (09:50 PST 12-07): everything the spec and the coordinator's update of 09:15 PST asked is done
and posted: three seeds rendered, read and judged by RULE-1420.txt, VBench complete, the pose-matched row, the four-way
table, the receipt on o569; both Beanfield boxes and the exabox staging are freed; no job of this task runs.
Nothing is left for this task. Open, for a follow-up with a device (this task submits none): more 4 s seeds of S
against O and A, read with `pose1420.py` and `edge1420.py`, to tell whether the 4 s late-clip gap of S on seeds 43
and 44 (0.90 and 0.91 of O; at 10 s S is the finer one) is the draw.
The numbered steps below are done; they stay for the record.
Wait probe: `/home/smarton/fasth3/tt-metal/tt-project/t1420/probe1420.sh` (exit 0 with the reason; exit 1 until then).
A run that has read a piece adds its name to `tt-project/t1420/pieces.seen` (one per line: `post-<box>-s<seed>`,
`fail-move-s44`, `fail-beanw3-s44`, `fail-beanw-s42`, `fail-beanw-s43`, `stuck-move-s44`, `blx04-s44`), so the probe
does not wake on it again.
0. First at every wake: `tail -n 8 /home/smarton/fasth3/data/t1420/move-s44.log | cut -c1-260` (did the move happen,
   how many forwards were read back on yyz2-d30u08) and `ttp steer`.
1. Seed 42 is read and posted (run 5216; `post2-yyz2-d30u08-s42/TABLE-s42.txt`). Read its VBench lines:
   `grep -m 1 '^VB ' /home/smarton/fasth3/data/t1420/vb/*-s42-*.log | cut -c1-330` and add them to the next ROWS note.
2. Probe line "rows ready: s43 (post-yyz2-d35u02-s43)" or "s44 (post-yyz2-d30u08-s44)": run
   `tt-project/t1420/read1420.sh <seed> <box> 2>&1 | head -c 8000` (run-log lines, rows and pass lines, frames before
   the encode, sheets, VBench list), open `look-s<seed>/crops-sheet-ref-s-o-m-v.png` and
   `look-s<seed>/diff-sheet-ref-s-o-m-v.png` (P4) before any number is quoted, check the export line says bframes=0,
   then post `ROWS hyperflow-cpu s<seed>` at once (at most 3 parts under 1,100 characters; verdict and numbers in the
   first 1,000; clip and difference-video paths, start noise sha256 from the section below, decode seconds, box,
   render date, diffusers 0.40.0 / torch 2.14.0+cpu), start the VBench list it names with `ttp detach`, add the piece
   to `pieces.seen` and commit. For seed 44 say which box computed which forwards: yyz2-d35u02 the first 5,
   yyz2-d30u08 the rest (forward 1 was also computed on blx04 and yyz2-d26u08, PCC 0.99999999992 between the two).
   With all three: `python3 -I tt-project/t1420/rows1420.py $D/post2-yyz2-d30u08-s42 $D/post-yyz2-d35u02-s43
   $D/post-yyz2-d30u08-s44` gives the mean-over-seeds lines; then the verdict by RULE-1420.txt (say it as seed 42's
   note does: the encoded-clip reading, the reading before the encode, what the pictures show), the conclusion (what
   is known and not known about NVIDIA's HyperFlow output on this request; whether the authors' render is sharper or
   steadier than ours at the same recipe), `ttp obligation receipt o569 "<evidence>"`.
3. Probe line "a job ended without rows": read the last 20 lines of the named log
   (`/home/smarton/fasth3/data/t1420/bean-<box>-s<seed>.log` or `move-s44.log`) and, on the box, of
   `/home/smarton/fasth3-ref1420/detach/bean-s<seed>.log` and `ref-s<seed>/run.log`, and the first error line, before
   naming a cause. A restart replays the kept forwards: `ttp detach --remote <box> --dir
   /home/smarton/fasth3-ref1420/detach bean-s<seed> -- env CPUS=<list> THREADS=28 bash
   /home/smarton/fasth3-ref1420/bin/job1420.sh <seed>`, then the watcher again (`PROG=1 CPUS=<list> bash
   tt-project/t1420/bean/watch1420.sh <box> <seed>` under `ttp detach <new name> --resumable --idle-ok ...`) and that
   name in the probe's table. Add the handled piece name to `pieces.seen`.
4. Probe line "the move of seed 44 was triggered over 30 min ago": read `move-s44.log`; if seed 44 runs nowhere,
   start it by hand as step 3 says from `move-s44/ref-s44/` (all kept forwards are there); add `stuck-move-s44`.
5. When a box's frames and forward files are on blx04 and read: look at the folder, `ssh <box> rm -rf
   /home/smarton/fasth3-ref1420`, check it is gone, `ttp machines change close <7757|7758>` (7756, yyz2-d26u08, is
   closed and that box is never used again), and tell Quad the box is free (`ttp note --to Quad "... [Authored by
   AI]"`). Both by 15:00 PST 12-07 (what Quad was told), or tell Quad the new time. After the move yyz2-d30u08
   carries seeds 42 and 44: remove its folder only after both are fetched; yyz2-d35u02 after seed 43.
6. If Quad asks for yyz2-d30u08 before the move: `touch /home/smarton/fasth3/data/t1420/move-s44.hold`, then stop seed
   42 there at its next saved forward (by the pid in `ref-s42/pid`, group of `detach/bean-s42.pid`), copy
   `ref-s42/forward*.pt` back and resume it where a box is free (the state is portable: bit-equal inputs).
7. Done, nothing left to stop: the blx04 render ended itself at 03:16 PST 12-07 (run 5163). Do not restart it on blx04.

## Files
- `RULE-1420.txt` sha256 2a03b3c526da039d0add7d4f921e88e9df980dae93b334ead79262f5f5a8e9b9, written 22:38 PST 12-06 before
  any frame; never rewritten.
- `ADDENDUM-1420-sdpa.txt` sha256 057edaa008affc01d9119268ede5d47ce0f9e8738db112727903e60ac869f29e, written 22:46 PST 12-06.
  Slip: its text says "about 23:05 PST"; 22:46 PST is right. Not rewritten.
- `ref1420.py` runner, `refrun1420.sh` wrapper, `chain1420.sh` chain, `noise1420.py` start noise, `sdpa_test1420.py`.
- `post1420.sh` post step (self-tested 23:09 PST 12-06 into `/home/smarton/fasth3/data/t1420/post-sselftest/`).
- `perframe1420.py`, `first1420.py`, `dark1420.py`: copies of `/home/smarton/chat-run`'s measures with frame 96 in place
  of 120 (the one change; named in each file's first line). `pub1420.py`: whole-frame figures for published clips.

## Start noise (the ltx-rt tree's own noise call, host only; tree 74d30a3909cd, torch 2.14.0+cpu, blx04)
- seed 44, made 22:42 PST 12-06, `/home/smarton/fasth3/data/t1420/noise-s44/`:
  sha256 over the tree's rows (condition, video, audio) 09bc2db757381a3d87dfaed6949fffd7afaa0e25f3fd2a3bcd2fac520aa523ba;
  video (1,24,32,48,84) 5c0f495aef4534ba43084516eae0835f3971303b4fa1f2ae04589e673cae6cb5;
  audio 52374fc7a3026b0ccdf24dca1e5064cdeaf40316ad010baef510e1a0d472b49f.
- seeds 42, 43: made 00:31 PST 12-07 (same script, one thread; `scratch-tmp/noise4243.sh` in the data folder), the chain
  finds them on disk. Rows sha256 (video / audio / condition):
  seed 42 983304346682b242d05f32eb45aea64fd0d0208f5c305ac8470df7d7cad0ffe3 /
  bb0049736757635b6fd6f67f958c2cceda992f136480159570327cddb92784c0 /
  ccf474aaa6d04b64996e8a89658a6c4901ce7feee12ac7678db381bae2f495de;
  seed 43 8507da4331f361f4ddb2b9cc127340d3e4dc4e949970d62f7d6b8d87e1acb3d0 /
  95aa470226dcbd33a9db3ad1a841c1dadddd2b6ef62aa5ccf6ef4126dc9f4e4e /
  e58f3456149161ee94dbcc1c1d4b56f55b62f8964207c050002e2cac396b490e;
  seed 44 291b63a011ae4d3c7d0a0f122c24e72858d8d79d8947bea5e06ff7e419123f49 /
  52374fc7a3026b0ccdf24dca1e5064cdeaf40316ad010baef510e1a0d472b49f /
  d38d8f9668b903f90a9870422d0ab9893f2ab712ec6616c88c95de2346849c3c.
- Against the device twins (task 1419, S job 450 and O job 449, tree 3170ed33b257): video and audio shas equal on all
  three seeds (the json keeps the first 16 hex). The condition (keyframe) noise is not in the twins' json: not compared
  directly; it is drawn first from the same generator and the video draw after it matches, so it is very likely equal.
- Run 5119's scratch files in /tmp (`/tmp/t1420-*`, 12 files) were moved to `/home/smarton/fasth3/data/t1420/scratch-tmp/`
  at 00:30 PST 12-07; nothing of this task is left in /tmp.

## Known so far
- gpu-check: blx04 has no NVIDIA GPU (note 22:22 PST 12-06).
- Maker: HyperFlow is Video Rebirth's adapter ("HyperFlow is Video Rebirth's 8-step LoRA for MiniMax-H3"), not NVIDIA's.
  NVIDIA's parts are the optional Sol-Attn sparse attention kernel (off by default) and the H200 GPUs the authors time
  on. The spec's "NVIDIA's step adapter" is wrong on this point.
- Card claims (vendor): two NVIDIA runs of one seed differ across GPU counts or attention backends at PSNR about 27 and
  34 dB ("only visibly similar"); Sol-Attn about 23 dB against dense; a fixed seed on one setup repeats at 43-50 dB;
  precision bf16 blocks, fp32 time embedders; example 124 frames, 1344x768. No comparison clips in the repo (README TODO).
- Published clips (step 2; fetched about 22:57 PST 12-06 from https://www.videorebirth.com/lp/hyperflow):
  8 showcase clips in `/home/smarton/fasth3/data/t1420/pub-clips/`, sha256 in `pub-clips.sha256`, figures in
  `pub-read/pub.json`, sheets `pub-read/sheet-cate*.png`. All 1344x768 24 fps web re-encodes, 243-328 frames; no prompt,
  seed, steps, hardware or start picture stated; none is the hedgehog. Camera moves or cuts in all: 4 have under 20%
  still area (no flicker number), the other 4 read 7.01, 3.58, 7.66, 4.07 on a "still" mask that holds for the first
  shot only: not a flicker reading. Whole-frame sharpness 48-226 (other scenes); ours on the hedgehog 80.8 and 80.0,
  TT Console 74.5: scale only, no verdict.
  Slips: the first note (23:03 PST) counted 5/3 instead of 4/4; the correction note right after names "23:07 PST" for it.
- Context rows by the frame-96 measures (10 s clips, so not like for like with a 4 s clip; no verdict):
  - our served HyperFlow 10 s seed 44 (`/home/smarton/chat-run/cb/b4/hf-s44.mp4`, as served 12-06, tree not known to me),
    first 107 frames, second encode: fur detail 8/24/96 = 2.01 / 1.46 / 2.87; fur flicker 1.12; luma against the start
    picture -4.4 / -4.4 / -7.2; static text 0.11, leaves 0.11.
  - TT Console 10 s seed 44 (`/home/smarton/chat-run/cb/b4/ttc-s44.mp4`): fur detail 2.45 / 2.13 / 2.43; fur flicker 0.89;
    luma -2.9 / -3.0 / -5.8; static text 0.18, leaves 0.16.

- The same shape, like for like (run 5234; 4 s, 107 frames, 1344x768, 8 forwards, seeds 42-44, same start noise, one
  encode): the authors' render (CPU, fp32, dense) is not sharper than ours as served on the three-seed mean (fur detail
  1.08x/1.06x/0.96x of theirs at frames 8/24/96) and its fur is not steadier (0.96x); its still background is steadier
  on the encoded clips (sign text 1.17x, leaves 1.29x; 0.03 and 0.05 grey levels; 1.013x and 1.033x before the encode;
  not visible); luma within 0.2 grey levels. Our clip differs from theirs at 26-29 dB PSNR, the card's figure for two
  NVIDIA setups is about 27 and 34 dB. VBench does not separate them (means within 0.001). Table: `TABLE-3seeds.txt`.

## Not known
- What an NVIDIA GPU makes of this request (no GPU here; the stand-in is the authors' code on CPU, fp32, dense).
- What the authors' code makes of it at their own precision on a GPU (bf16 blocks; the stand-in ran fp32 on CPU).
- Whether the 4 s late-clip fur detail of our clip as served (frames 80-106: 0.89 and 0.96 of the authors' on seeds 43
  and 44, 1.02 on seed 42) is the draw: the evidence says draw (seed 43 is pose and content, tt-metal main reads the
  same 0.89; at 10 s the served clip is finer than speed-defaults-off on the same seeds), but only three 4 s draws
  exist; more 4 s seeds need a device job.
- The 10 s shape: only 4 s was compared like for like (user msg 3556).

## Ledger
- blx04 change #7714: data folder `/home/smarton/fasth3/data/t1420` (undo `rm -rf` of it; ends 2026-12-20).
- Closed in run 5234: #7758 (yyz2-d35u02, 08:58 PST), #7757 (yyz2-d30u08, 09:17 PST), #7730 (exabox staging, 09:22 PST).
