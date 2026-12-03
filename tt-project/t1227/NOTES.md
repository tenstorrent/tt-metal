# t1227 notes (state 06:45 PST 12-03, run 4500)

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
- device arms, blx04 job 426 (1 of 5 jobs, about 10 of 30 box-minutes), frames under 0.85x / lowest:
  a-d (job 411 again) 124 / 0.531 dark; a-s (ddss) 124 / 0.538 dark; pa-d (sheet plain + anchors)
  126 / 0.564 dark; pa-s 126 / 0.565 dark; fa-d (first picture also plain) 120 / 0.545 dark;
  x2a-d (anchors only, ex2) 0 / 0.978 not dark (y0 73.96). First and last frames match the pictures
  in every arm (PSNR-Y 33.4-35.4 dB). a-d fades 122 -> 65 over about 20 frames at each end.
- ruled out: Sol, the missing plain reference, the first picture as plain reference, a cap on
  LightX2V ref2va interiors (task 972's fox clip holds 113.6-117.3), task 1136's VAE-encoder dtype.
- working explanation (not proven): anchors pin only the frames near each end; the interior renders
  at about 65-75 whatever the pictures' level.

## Running (all model-free, run folder tt-project/state/runs/4500)
- `cpuq`: `fasth3-cpu bash tt-project/t1227/cpuq1227.sh`: device measuring, CPU reference
  `anchored` (authors' Diffusers pipeline at 448x256, only the packed layout replaced by ours),
  measuring, CPU reference `plain` (authors' code unedited, both pictures plain). Log cpuq.log,
  rc cpuq.rc. Marks: /home/smarton/fasth3/data/t1227/ref/cpuq.after-anchored, cpuq.after-plain
  ("<epoch> <exit code>"). It waits for 240 GB of free host memory first (two sibling CPU
  references hold about 134 GB each), then about 2 h an arm.
- `lxp`: `chain1227.sh lxp lxd p-d p-s 1`: one device job with arms p-d, p-s (the sheet as the
  only plain reference, no anchored picture = serving's 12-02 packing, job 411's video and audio
  noise). Its submit is refused every 60 s while /home/smarton/fasth3/private/urgent-2779-rows-out
  is absent (LCM order first, coordinator 06:23 PST). Never cancel a job in the line.
- `postp`: `wait-post1227.sh lxp`: measures and tp-commits lxp's records after the chain ends.

## What each result means
- p-d bright through the clip: the darkening belongs to the anchored layout; serving's 12-02
  packing is clean on ex4. p-d at about 65: the model's own level for this prompt and sheet.
- CPU `anchored` also fades to about 0.55x: the authors' model answers our layout that way, not a
  port error. It holds: resolution or port; a 448x256 device twin is the next arm.
- CPU `plain`: the level the authors' code gives this scene with its own layout.

## Next steps
1. Read cpuq.log (`postref1227 anchored: ...`), meas/ref-anchored.jsonl, look/strip-ref-anchored.png
   in /home/smarton/fasth3/private/lx-ref-dark. If ref1227.py failed early on an unverified point
   (register_to_config(reference_image_short_edge), adapter targets, audio_scheduler.set_shift),
   fix and relaunch cpuq.
2. Read p-d / p-s once rendered (lxp.results, meas/lxd.jsonl, look/strip-p-d.png).
3. Decide W; write TEXT.html in the outputs folder and rerun `page1227.py <outputs folder>`.
4. Cell `fix`: ours -> smallest fix, failing-before CPU test, one device check, `ttp checks
   --target origin/ltx-rt`, ponytail lane, no push. Else the smallest change as text.
5. `ttp obligation receipt o413` once the answer is checked.
Device left: at most 4 jobs and about 20 box-minutes (lxp takes one). No code change on the branch
(head 51a4e808fa4c = origin/ltx-rt).

## Paths written outside the worktree, task folder and data folder
/home/smarton/fasth3/private/lx-ref-dark/** (outputs), /tmp/t1227-sulphur1.txt, /tmp/posttest/**
and /tmp/look/** (scratch of run 4483), run folders 4483 and 4500. None under /home/smarton/sulphur,
a served tree, chat-run or chat-int.
