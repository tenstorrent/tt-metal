Withdrawn as a verdict 12-01 (correction #2312): the user sees shimmer on HyperFlow 8 and 10Eros-Max in motion; these numbers are no verdict, and every pair here is all dense, not as served.
# t1119: the cells task #1108 left without a valid result (is the shimmer on tt-metal main?)

Runs 4085 and 4089, 2026-12-01 PST. Finished at 21:12 PST. No device job. Nothing for ltx-rt (`no_push`).

## What was asked
cells: hedgehog-4, hedgehog-8, alley-4, alley-8, clips-folder: Mystic 0.25, start + last frame, hedgehog seed 42 and
alley seed 6, at 4 and 8 dense forwards on main's tip, shimmer_p90 at the stream export beside the ltx-rt rows.

## Why the four render cells are not run
- main's loader cannot read the Mystic 0.25 file (a pruned file: no time embedder, a 1025x8 time table).
- Task #1108's driver-side re-pack failed its Turbo control; the coordinator's decision of 19:00 PST 12-01 made those
  main rows void and said not to repair the re-pack and to spend no job on it.
- The spec forbids editing main's files under models/ or ttnn/ ("a tree that needs such an edit is 'cannot'").
- The spec's fallback (Turbo, text only) needs the same re-pack: v1t is a pruned file too.
- Task #1108 used its 6 jobs; blx04 is wanted by task #1115.
So the four cells are `cells_unrunnable`. A valid render needs a pruned-file loader in main's tree (a code change on
main, which is not this task's to make).

## What was done instead (CPU only)
shimmer_p90 (whole frame and window, one export: x264 veryfast crf 17) on the main / ltx-rt pairs already on disk for
the two models main reads itself, HyperFlow (8 forwards) and LightX2V (4 forwards), all dense on both trees:
- A: task #1108's start-frame clips of case ex4 (main ef845e9eb28a) against task #1109's same-driver ltx-rt clips
  (2c54fa19e0ee): HyperFlow seeds 42, 43, 44; LightX2V seeds 42, 44 (seed 43 has only a Sol dsss ltx-rt clip: printed,
  not counted).
- B: task #1060's text-only clips of case c4 (main a98a1131f38f) against ltx-rt 8f79ff9811f4's all-dense exact-math
  arm, seeds 42, 43; exported now at crf 17 from the kept lossless files.
Rule first: the dated task 1119 addendum at the end of `/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/RULE.txt`,
appended before shimmer.py ran on any of these clips (the clips themselves were already rendered and looked at).

## Files
- `score1119.py measure <scratch>`: exports, window cuts, shimmer.py calls; appends to `shimmer1119.jsonl`.
- `score1119.py table`: writes `SHIMMER.txt` in the result folder (head and tail from `SHIMMER-head.txt`, `SHIMMER-tail.txt`).
- Result folder: `/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/` (blx04 change #6870): `SHIMMER.txt`, 12 new
  clips `clips/*-c4-s4[23].mp4` with `clips/index-1119.jsonl`.
- Run as `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1119/score1119.py ...`.

## Coordinator update (written about 20:56 PST, read by run 4089 at 21:08 PST)
It replaced the cell list with `adapter-shimmer-pairs, table`: render none of task #1108's missing cells, finish the
on-disk reading of the adapter pairs, add the rows to the table in the result folder, one notify with the table path,
then done. The four Mystic cells were taken off this task; main's Mystic and Turbo rows stay void.

## Result (run 4089)
- 30 clips measured, all 1344x768, 243 frames at 24 fps, yuv420p, one export (ffprobe at 21:09 PST). 60 readings in
  `shimmer1119.jsonl` (whole frame and window of each clip).
- HyperFlow and LightX2V, all dense on both trees: 0.000 to 0.005 on both trees on all 9 counted pairs, no pair apart by
  more than 0.002, every pair inside the measure's grain. By the rule: HyperFlow "on main too" (4 of 5 pairs; one "less
  on main", 0.004 against 0.005), LightX2V "on main too" (4 of 4). Read plainly: no difference between the trees on
  clips that hardly shimmer; nothing points to a fault only ltx-rt has. Weak evidence, for the same reason.
- Scale rows, ltx-rt 2c54fa19e0ee only, not counted (RULE.txt's 21:02 PST line, measured 21:02 to 21:06 PST, before
  the update was read): the same ex4 request with Mystic 0.25 reads 0.029 / 0.044, 0.022 / 0.031, 0.011 / 0.008 (seeds
  42, 43, 44; those clips repaint the background) and with 10Eros-Max Turbo 0.015 / 0.006, 0.018 / 0.018, 0.004 / 0.001
  (seeds 42 and 43 zoom in slowly, seed 44 does not), against 0.001 for HyperFlow. So that scene shimmers on ltx-rt with
  the two models main cannot load, about as much as the hedgehog stream rows (0.023 to 0.028).
- Beside, not counted: ltx-rt's served-math LightX2V arm reads 0.009 on both c4 seeds against 0.004 and 0.005 at exact
  math and 0.005 on main; 0.004 apart, just inside the grain line; HyperFlow shows no such gap. A weak lead on the math
  setting, not on the tree. Not followed here.
- Mystic on main: still no answer.
- Written: `SHIMMER.txt` (answer, rule words, rows, files) and a dated section at the end of `TABLE.txt`
  ("added 2026-12-01 21:10 PST by task 1119") in the result folder. Head and tail of SHIMMER.txt are
  `SHIMMER-head.txt` and `SHIMMER-tail.txt` here.
- clips-folder: checked at 20:45 PST with ffprobe: 30 clips in clips/ and 18 pairs in pairs/ from task #1108, all h264
  with aac sound, 10.125 s (243 frames; the 6 served stream clips are fragmented files with no frame count in the
  header); plus this task's 12 crf 17 exports of task #1060's c4 clips (`clips/index-1119.jsonl`). No new pair built.
- Not done: nobody watched a clip or a pair playing; no VBench; no new still read; no device job.
- Scratch folder `/tmp/t1119.n0az1f` removed at the hand-off. Nothing of this task is left running.
