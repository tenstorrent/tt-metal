# Task 1315: Eros-family first+last-frame clips at 4 steps end soft (device arms)

All times PST, 2026-12-05. No push: rows and a recommendation only.

## State at 03:50 PST

- Rule written before any clip: `/home/smarton/fasth3/private/blur-4step/RULE-BLUR.txt`
  (the line is **1.40** in true units since the chat's tools were fixed at 02:50 PST; pass judged on the raw export).
- Data: `/home/smarton/fasth3/data/t1315/` (tree copy `tree-f08d45a1ebf1` = ltx-rt f08d45a1ebf1, run on task 1140's
  build e73131f2687c; outputs `out/<label>/`; ex4 pictures in `frames/`; `cases.json`).
  The prompt is the video part (tail) of the chat's `mode_matrix_inputs/ex4/prompt.txt`.
- Chains (one model load per job, 600 s preemptable, launched 03:46 PST with `ttp detach`, plans in `plans.txt`):
  - `c1315v1t` job 725: ErosMax v1t, serving's matmul keys. Arms sv, r347, lcm4, e8, c8, r3; optional r533, 2p4.
  - `c1315q7a` job 726: old Eros q7a. Arms sv, p30, e8; optional p31, p28.
  - `c1315v1tm` job 727: v1t with the tree's own matmuls (higher fidelity than served). sv; optional e8, r347.
  - `c1315q7ah`: q7a with hifi2 matmuls and AGMM accurate. sv; optional e8, p30. Waits on the 3-jobs-per-task cap.
- A chain ends by writing `c1315<label>.done` (rc) and `.results` here; a job that runs out of time (rc 7)
  gets one more job, which resumes at the first clip without a `.json`.

## Arms

| arm | what runs |
| --- | --- |
| sv | as served for streams: one pass, 4 Euler forwards, `MINIMAX_H3_LOWRES_STEPS=0` (v1t) |
| r347, r533 | sv plus one full-size refine forward: `MINIMAX_H3_REFINE_STEPS=1`, `MINIMAX_H3_REFINE_DENOISE=0.1` / `0.2` (starts at sigma 0.347 / 0.533) |
| r3 | sv plus `MINIMAX_H3_REFINE_STEPS=3` from 0.3 (the card's second pass at full size) |
| lcm4 | 4 forwards, `MINIMAX_H3_SAMPLER=lcm` |
| e8 | 8 Euler forwards, one pass (reference) |
| c8 | 8 LCM forwards, one pass (the card's one-pass line "LCM/simple, 8-12 steps") |
| 2p4 | two passes: 4 small LCM + learned upscale + 3 full LCM (the chat's rows; cross-check only) |
| p30, p31, p28 | old Eros: sv plus one forward from PDD node 30 / 31 / 28 (sigma 0.444 / 0.279 / 0.631), by a driver hook; serving would need a tree change (a refine pass on the PDD grid) |

Old Eros card line: 8 steps Euler, shift 12/3: `olderos-card` = q7a e8. Shift is the same as ours on both models.

## What changed for the 03:38 PST update (user msg 3172)

- Line 1.9 (old scale) became 1.40 (true units): dated line added to the rule file; every row is computed with the
  fixed tools (perframe.py sha256 b0b87a0e…, bands.py 63c6423e…, both of 02:46 PST).
- The raw-Y table shrinks to a one-clip agreement check.
- Arm 2p4 is only a cross-check of the chat's two-pass rows; job room goes first to arms that may reach 1.40.
- The served stream shape = arm sv exported with `unsharp=5:5:0.5:5:5:0`; cross-check against the chat's
  `cb/b1/sem-s4x.mp4` (ErosMax) and `soe-s4x.mp4` (old Eros) when they exist.
- Two time labels in the rule file were wrong (my clock estimate ran about 50 min ahead); a correction line is appended.

## State at 04:05 PST

- Job 725 (v1t) ended: all 24 clips on disk (8 arms x 3 seeds), no error file. Job 726 (q7a) running since 03:59 PST,
  727 (v1tm) and 730 (q7ah) wait in the line (other projects' 728 and 729 sit between 727 and 730: first in, first out).
- The refine pass is not dropped by the tree with `MINIMAX_H3_LOWRES_STEPS=0` (r347 record: 5 forwards run, 1 refine).
- First timing (v1t, seed 42, host load about 70-100): served arm 10.2 s per clip (denoise 7.6 s + decode 1.5 s = 9.1 s,
  over the 8.0 s target by itself); one refine forward adds about 2.1 s.
- Arm (d), LightX2V's or HyperFlow's adapter on the Eros files: left out. No line of the card files
  (`/home/smarton/fasth3/data/t1111/dl-card/`: README and the two Civitai records) names either adapter.
- CPU post step: `post1315.sh loop` runs detached as `post1315` (log and rc in the run folder of run 4800). Each pass
  exports new clips (raw and with `unsharp=5:5:0.5:5:5:0`), runs the chat's perframe.py and bands.py on them and on the
  chat's `cb/b1` clips (ttc, sem, soe, em4, em, oe4), my own rows (`measure1315.py rows`), crop sheets, pairs against
  the served clip, and `table1315.py` (TABLE-BLUR.txt, page.html). After the four chains end: marker
  `/home/smarton/fasth3/private/blur-4step/log/rows.done`, then background rows (t990/bgstab.py), VBench
  (`fasth3-score --list`), marker `log/post.done`.
- Everything a person reads is under `/home/smarton/fasth3/private/blur-4step/`: RULE-BLUR.txt, TABLE-BLUR.txt,
  page.html, clips/, pairs/, crops-s<seed>-<model>.jpg, console/, rows.jsonl, pairs.jsonl, bg/, vb/, pf/, bd/, log/.

## State at 04:15 PST

- Jobs 725 (v1t, 24 clips), 726 (q7a, 15 clips, ended 04:04 PST) and 727 (v1tm) have ended: the clips of all 12 cells
  are on disk. Job 730 (q7ah: extra rows only) waits in the line behind other projects' jobs 728 and 729.
- Start noise, seed 44: one hash (66c38c4a09d8) in every arm of v1t, v1tm and q7a.
- Timing from the table script (v1t, 2 timed clips, host load 70-100): served arm 10.04 s per clip, denoise + decode
  9.02 s = 1.02 s over the 8.0 s target by itself; one refine forward: 11.24 s.
- The post loop was restarted at 04:14 PST as `post1315b` (log and rc in the run folder of run 4800) with a new order:
  perframe.py on the chat's clips and the raw exports, then on the sharpened exports, table and one interim `ttp note`
  with the first rows (marker `log/first-rows.done`), then bands.py on the raw exports, my own rows, crops, pairs.
  `log/rows.done` is written after the first whole pass once the v1t, q7a and v1tm chains have ended (it no longer
  waits for q7ah); then background rows and VBench run once (`log/after.started`, `log/post.done`); q7ah's clips get
  their rows in a later pass. Each tool takes about 10 s a clip under this load.

## Next step

1. When `log/rows.done` exists: `table1315.py --brief` (one line per arm), then TABLE-BLUR.txt sections 2, 4 and 5
   (narrow reads), one crop sheet per model, the verdict per cell by RULE-BLUR.txt and the one recommendation.
   If no arm reaches 1.40 at frames 8-120 inside 8.0 s: say so plainly with the nearest arm, its rows on three seeds
   and its seconds; the sharpen is never the fix.
2. If `log/table.log` shows a failure, fix `table1315.py` (temp file, rename) and run it once by hand.
3. Background and VBench rows arrive later (`log/post.done`); "not ready" is said where they are missing.
4. `ttp obligation receipt o496`, result.json with the 12 cells, `tp-commit` of the notes.

## Result at 05:20 PST (run 4820; the answer for the chat is in that run's result.json `message`)

- No arm reaches 1.40 on the raw export at frames 8/24/120 and none is inside 8.0 s. The served arms are over 8.0 s
  themselves (denoise + decode: ErosMax 9.02 s, old Eros 8.83 s; 2 timed clips each, host load 66-98).
- Nearest arm: ErosMax two passes 4 small + 3 full LCM (v1t 2p4): 1.11/1.19/1.20 (mean of seeds 44/42/43; served
  0.85/0.83/0.82), flicker 0.797 (served 0.970), sign text 0.50 -> 0.36, background swim 0.093 -> 0.079,
  denoise + decode 11.06 s (+2.04 s over served). It reaches 1.40 only with the sharpen (1.87/2.02/2.03): not a pass.
- Old Eros: nothing by request keys. Nearest q7a p31 (1.02/1.08/0.92 at 10.98 s; needs a tree change: a refine pass
  on its PDD grid). With higher-fidelity matmuls (q7ah p30, read from the lossless frames by `q7ah_rows.py` of run
  4820, file `q7ah-lossless.txt`): 1.19/1.19/1.01 at 15.02 s a clip. Sharpen on the served arm (a measure):
  1.44/1.51/1.30, misses at frame 120.
- Console row (the chat's clips as they are): 1.37/1.48/1.41 whole frame; with a 16-pixel margin left out
  1.25/1.37/1.27 (`inside.txt`, task 1321's method; as served and 2p4 read the same either way).
- Background rows: `bg/summary.txt` (42 rows; t990/bgstab.py). Only q7a e8 swims more than served (0.101 -> 0.113).
- Crop look (AI only): ErosMax seeds 44 and 43 close-ups, old Eros seed 44 sheet. Console shows separate strands,
  no arm of ours does. No person has watched a clip or a crop.
- Corrected in this run: `table1315.py` said Console's export is "crf 23 ultrafast"; task 1321 read its file header:
  x264 superfast, film tune, crf 23. The table's next rewrite carries the corrected line.
- Facts from sister tasks used in the answer: task 1316 (tree ltx-rt 1f60777b73a1, seeds 44/42): two passes
  3 small + 1 full 7.53 s a clip (raw detail about 0.84-0.92 / 0.98-1.03 / 1.02-1.03), 4+1 8.05 s, 4+2 9.90 s,
  served 10.01 s; serving's two-pass route at ltx-server aca13af825f1 is 8 + 3 and leaves stream clips out.
- Still running without a model run: `post1315b` (pid 3972144): VBench on 48 clips (`vb/list.txt`, none scored at
  05:15 PST), then the table, `log/post.done`, then one more pass that adds the q7ah rows by the chat's tool, and
  "loop done" in its log. Data folder limit for any further job: under 1145 G (05:08 PST update); none is planned.

## Hand-off at 05:25 PST (run 4820)

- result.json: status done, 13 cells (the 12 of the spec, `rawy-rows` as the two-clip agreement check of TABLE-BLUR.txt lines 176-177, plus `olderos-hifi`).
- Obligation o496: progress and a milestone receipt (`rows-and-recommendation`) filed; it stays open for the VBench addendum.
- VBench: `fasth3-score --list` sent the 48 clips to exabox CPUs at 05:10 PST (45 min limit inside the post loop); no row at 05:22 PST.
- Follow-ups handed over: the addendum (VBench rows, chat-tool rows of job 730, closing receipt) and the note to sulphur with the two-pass
  stream recipe once the split is settled (4+3 here against task 1316's 3+1).
