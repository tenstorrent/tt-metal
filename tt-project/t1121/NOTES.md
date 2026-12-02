# t1121: the clips-folder cell of "is the shimmer on tt-metal main?" (continues tasks 1108 and 1119)

State 2026-12-01 21:18 PST: finished. CPU only, no device job, nothing for ltx-rt (`no_push`), nothing in serving.

The one cell: `clips-folder`. The four Mystic render cells on main were taken off by the coordinator (20:56 PST 12-01:
main cannot load the pruned Mystic and Turbo files; the driver-side re-pack is void; no repair).

Result folder: `/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/` (blx04 change #6870 covers it).

What this task did
- `pairs1121.sh`: built the four side-by-side pairs the counted text-only rows had none of,
  `pairs/c4-s<42|43>-<hf|lx>-ltxrt-exact_left-main_right.mp4` (ltx-rt 8f79ff9811f4 exact math left, main a98a1131f38f
  right, the recipe of `t1108/pairs1108box.sh`). 21:13 PST.
- `clips1121.py`: decoded all 42 clips and 22 pairs end to end (ffmpeg to a null sink, picture and sound): all 64 play,
  243 frames each. Wrote `clips/index-1121.jsonl` (one row per file), `clips/README.txt` and `pairs/README.txt`: what
  each file is (tree, model, forwards, attention mode, export, counted pair, shimmer_p90 from `t1119/shimmer1119.jsonl`)
  and which are void. 21:16 PST, 55 s through `fasth3-cpu`.
- Fixed the stale "no new pair was built" sentence in the folder's `SHIMMER.txt` and in `t1119/SHIMMER-tail.txt` (so a
  rerun of `score1119.py table` keeps it), and added a task 1121 section to `TABLE.txt`.

Findings
- All 9 counted pairs (HyperFlow, LightX2V; 5 start-frame, 4 text-only) now have a pair file.
- The six `main-m025-*` / `main-v1t-*` clips and their 12 pairs are void (re-pack). They are flagged in the READMEs, not
  moved: `TABLE.txt` and earlier notes cite their paths.
- The six `ltxrt-served-*` clips are fragmented mp4s; they decode to 243 pictures, not the 245 `TABLE.txt` gave (that was
  container length times 24). Noted in `TABLE.txt`.

Not done: nobody watched a clip or pair playing; an AI read one still of two of the new pairs, for the labels only; no
VBench (none ordered); no clip was rendered or re-exported; no shimmer was measured anew.

A rerun: `tt-project/t1121/pairs1121.sh` (skips what is there), then
`tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1121/clips1121.py` (rewrites the index and READMEs).
