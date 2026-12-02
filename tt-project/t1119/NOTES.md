# t1119: the cells task #1108 left without a valid result (is the shimmer on tt-metal main?)

Run 4085, 2026-12-01 PST. No device job. Nothing for ltx-rt (`no_push`).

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

## State at the first hand-off (run 4085, 20:52 PST 12-01): waiting on the detached measure
- Detached job `score1119` (pid 3741266), started 20:45 PST, about 35 s a reading, 48 readings and 12 exports: likely
  done about 21:20 PST. Log `tt-project/state/runs/4085/score1119.log`, exit code `.../score1119.rc`; its last line is
  `score1119: measure done`. A rerun of the same command resumes (it skips what `shimmer1119.jsonl` holds).
- Scratch folder `/tmp/t1119.n0az1f` (window cuts, two still sheets): remove it at the last hand-off.
- First readings: HyperFlow ex4 seeds 42 and 43 read 0.001 whole frame and 0.000 window on both trees: a scene that
  hardly shimmers at all. Two dated lines for such numbers were added to RULE.txt at 20:50 PST.
- clips-folder cell: checked at 20:45 PST with ffprobe: 30 clips in clips/ and 18 pairs in pairs/, all h264 with aac
  sound, 10.125 s (243 frames; the 6 served stream clips are fragmented files with no frame count in the header).

## Next steps (in order)
1. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1119/score1119.py table` and read it.
2. Write `SHIMMER-head.txt` (the answer in plain words: what the pairs say, what they cannot say, the four cells not
   rendered and why, the ltx-rt Mystic stream rows for scale: hedgehog 0.028 / 0.025 and 0.023 / 0.023, alley
   0.168 / 0.195 and 0.153 / 0.175, the look) and rerun `table`; add one dated pointer line at the end of TABLE.txt.
3. `ttp obligation progress o379 "<evidence>"`, one `ttp notify` (normal, PST times, task links), `ttp note`.
4. `tp-commit` the t1119 files, `tp-commit --check`, `rm -rf /tmp/t1119.n0az1f`, result.json: status done,
   `cells` clips-folder, `cells_unrunnable` hedgehog-4, hedgehog-8, alley-4, alley-8, `no_push`.
