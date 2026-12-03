# t1227 notes (state 07:25 PST 12-03, run 4513)

Task: why a LightX2V reference-mode clip (h3-fast-r2v) with two anchored pictures and no plain
reference goes dark in the middle (ex4, blx04 job 411). RULE.txt (never rewrite): dark = more than
10 frames with mean luma under 0.85 x frame 0's, on the served-recipe export from lossless frames.

## Found so far
- serving read (J = no): `H3_ANCHORED_REFS = False` at ltx_server/config.py:443 in all four 12-02
  commits (b0f2ea6bd, 3d56a2087, aa952f0d1, 53b0d6c93); `_prep_h3` (worker.py ~3899-3930) appends
  anchored pictures only under that switch. A 12-02 r2v job carried only the caller's plain
  references. Agrees with sulphur's reply 80d64cc6aa0c0edf (checked once, read-only). Note to
  sulphur: b42aff75227fa67e. No further question to sulphur on this point.
- kept records: job 411 y0 121.99, lowest 64.74 at frame 69 (0.531x), 124 frames under 0.85x
  (10-133). Task 1115's ten lx clips: 0 frames under 0.85x (lowest 0.935x), frame-0 luma 72-77.
- blx04 job 426 (199.5 s on the box), frames under 0.85x / lowest:
  a-d (job 411 again) 124 / 0.531 dark; a-s (ddss) 124 / 0.538 dark; pa-d (sheet plain + anchors)
  126 / 0.564 dark; pa-s 126 / 0.565 dark; fa-d (first picture also plain) 120 / 0.545 dark;
  x2a-d (anchors only, ex2) 0 / 0.978 not dark (y0 73.96). First and last frames match the pictures
  in every arm (PSNR-Y 33.4-35.4 dB). a-d: frames 0-4 at about 122, a ramp over about 20 frames
  down to 65, flat at about 65 for about 95 frames, back up at the end.
- blx04 job 434 (145.1 s), serving's 12-02 packing (the sheet as the only plain reference, no
  anchored picture, job 411's video and audio noise): p-d y0 78.24, range 78.08-79.94, lowest
  0.998, 0 frames; p-s y0 78.80, range 78.67-80.41, 0.998, 0 frames. Not dark; flat at the model's
  own level, about 0.64 x the level of the start picture serving dropped.
- ruled out: Sol, the missing plain reference, the first picture as plain reference, a cap on
  LightX2V ref2va brightness (task 972's fox clip holds 113.6-117.3), task 1136's VAE-encoder
  dtype, the last anchor's time position (the authors' fl2va placement).
- working explanation (not proven against the authors' code): in LightX2V reference mode the model
  renders this scene at its own level (about 79, flat). Anchored pictures pin about 20 frames at
  each end to the pictures' level (122); the frames between sit flat at 65-69. ex2 holds because
  its pictures (74) are already at the model's level.

## Running (all model-free)
- `cpuq` (run folder tt-project/state/runs/4500): `fasth3-cpu bash tt-project/t1227/cpuq1227.sh`:
  device measuring (`devpost`), CPU reference `anchored` (authors' Diffusers pipeline at 448x256,
  only the packed layout replaced by ours), devpost, CPU reference `plain` (authors' code unedited,
  both pictures plain), devpost. Log cpuq.log, rc cpuq.rc. Marks:
  /home/smarton/fasth3/data/t1227/ref/cpuq.after-anchored, cpuq.after-plain ("<epoch> <exit
  code>"). About 22 min a forward: `anchored` ends about 08:20 PST, `plain` about 10:00-10:30 PST.
- `lxl` (run folder 4513): `chain1227.sh lxl lxd da-d,bx2a-d - 1` = blx04 job 443, submitted
  07:18 PST behind jobs 440-442. Level arms from job 411's noise: da-d = ex4 anchors dimmed (every
  value x 0.5854, picture luma 74, the level p-d renders at); bx2a-d = ex2 anchors raised (gamma
  0.4962, picture luma 127 = ex4's). Pictures: /home/smarton/fasth3/data/t1227/frames/ex4dim-*.png,
  ex2bright-*.png; cases.json has ex4dim and ex2bright.
- `postl` (4513): `wait-post1227.sh lxl`: tp-commits the chain's records, then measures (waits for
  the fasth3-cpu place cpuq holds; cpuq's own devpost measures new device clips between its arms).
- `postp` (4500): the same for lxp, still waiting for the CPU place; lxp's records are committed
  (3fec8ca24452).

## What each result means
- da-d holds (0.85x or more): the middle falls back to a fixed model level; pictures at that level
  are safe. da-d falls to about 0.53x again: a loss in proportion, more like an error in the path.
- bx2a-d falls to about 74: the same on a second case.
- CPU `anchored` also fades to about 0.55x: the authors' model answers our layout that way, not a
  port error. It holds: resolution or port; a 448x256 device twin is the next arm (the driver has
  no size option yet).
- CPU `plain`: the level the authors' code gives this scene with its own layout.

## Next steps
1. Read job 443's arms: lxl.results; meas/lxd.jsonl rows lxd-da-d-s44 and lxd-bx2a-d-s44 in
   /home/smarton/fasth3/private/lx-ref-dark if devpost ran, else a quick luma read of
   /home/smarton/fasth3/data/t1227/out/lxd/lxd-da-d-s44.yuv and lxd-bx2a-d-s44.yuv.
2. Read cpuq.log (`postref1227 anchored: ...`), meas/ref-anchored.jsonl, look/strip-ref-anchored.png.
3. Decide W; rewrite TEXT.html in the outputs folder (it holds the interim finding of 07:20 PST)
   and rerun `page1227.py /home/smarton/fasth3/private/lx-ref-dark`.
4. Cell `fix`: ours -> smallest fix, failing-before CPU test, one device check, `ttp checks
   --target origin/ltx-rt`, ponytail lane, no push. The model's own -> the smallest change as text:
   keep anchored pictures off for LightX2V reference mode; first+last pictures without subject
   references go to first+last-frame mode (it holds ex4 at about 121). Serving's switch is off.
5. `ttp obligation progress o413` at least every 2 h (last 07:16 PST); the receipt once the answer
   is checked.
Device: 3 of 5 jobs used (426, 434, 443); about 5.8 box-minutes used, about 8.5 after job 443, of
30. 2 jobs left: a 448x256 twin only if the CPU reference holds; a fix check if code changes.
No code change on the branch (head 51a4e808fa4c = origin/ltx-rt).

## Paths written outside the worktree, task folder and data folder
/home/smarton/fasth3/private/lx-ref-dark/** (outputs, TEXT.html included), /tmp/t1227-sulphur1.txt,
/tmp/posttest/** and /tmp/look/** (scratch of run 4483), run folders 4483, 4500 and 4513. None
under /home/smarton/sulphur, a served tree, chat-run or chat-int.
