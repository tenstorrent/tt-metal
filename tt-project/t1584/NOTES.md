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

## Order change, 2026-12-09 00:03 EST (coordinator update, user msg 4346, order o634)
- No FastH3 device job on blx04 any more. Step 4's renders move to an exabox node of partition bh_wan_machines,
  both arms of a shape in one job on one node, the node named in every row. At most 4 jobs, each at most 30 min, never 20.
- What I changed for it: nothing was submitted to blx04 by this task, so nothing had to be taken out. The job plan below
  is for exabox.

## Facts for the exabox jobs (read 2026-12-09 00:10 EST from the toolkit and the notes of tasks 1451 and 1516)
- No Flash clip was ever rendered on exabox. Staged there: Flash weights `/data/smarton/fasth3/t1451/flash/fl2va_bf16`
  (sha256 list `tt-project/t1451/remote/flash.sha256`), base weights `models/minimax-h3`, python_env. Not staged at the
  time of reading: a tree or build of 632e733c6260, its kernel cache (`jit/<tree>`, one per tree name), Flash converted
  leaves (dit cache). Lane task 1585 (running) stages them and writes `tt-project/exabox/STAGED.md`.
- No b-row node of bh_wan_machines had passed FastH3's node check when task 1516 last read them (drained, bad chips,
  held by others). Task 1585 reads tonight's states.
- Submit: `tt-project/exabox/submit.sh <worktree at the commit> <job.sh> --with <file>... --env K=V --node <node>
  --time <1..30, never 20> --share-build --name <n> --purpose "<text>"`; prints `run=`, `retry_when: .../submit.sh status
  <RUN>`, `then: .../submit.sh fetch <RUN>` (lands in `/home/smarton/fasth3/data/exabox/<RUN>`; fetch skips files over
  300 MB, so yuv frames are split into 190 MB parts on the node as `tt-project/t1451/exa-smoke1451.sh` lines 102-112 do).
- Job script pattern: `tt-project/t1451/exa-smoke1451.sh` (fh_h3_env, driver copied into the tree's tests folder, pytest
  under `timeout --foreground`, exit 75 = out of time with progress kept, rerun adopts).
- blx04 timings of task 1560's job 338 (for sizing only; exabox ran H3 9-13% slower): model load 85 s, first clip of a
  process 228 s, warm 15 s clip 26.1 s on / 28.0 s off (6 forwards x 3.99 s + VAE 1.9 s + other).

## Plan
1. Driver `tt-project/t1584/drive_flash1584.py`: task 1526's driver with a size in the plan token and 345 frames.
2. Job script `tt-project/t1584/exa1584.sh`: per shape, arm on (default) then arm off (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at
   load), each its own process: warm-up clip then the seed-44 row clip, mo prompt, 6 forwards, same start noise.
3. Submit when STAGED.md lists the shared build of 632e733c6260 and a node is usable (guarded submit, no preempt).
4. Fetch, rows (forwards x seconds + VAE + other = call_s), pairs with difference videos, TABLE.txt, `ROWS` note,
   note to sulphur.

## The Flash look rule, lines 1-9, copied by command before any clip of this task is opened (never rewritten)
RULE flash (FastH3 task #1445). Written 2026-12-07 10:27 PST, before any frame of a HyperFlow Flash clip is opened.
Never rewritten: changes come only as dated addenda below the last line.

What is judged: HyperFlow Flash (VideoRebirthAI/hyperflow-h3-flash, fl2va_bf16) at its default 6 forwards, and at its
4- and 8-forward grids, on three arms:
  A = its author's branch as is (tenstorrent/tt-metal pshah/hyperflow-flash 4bf18ea1f153, python tree over a build of
      tt-metal main 87a83b29395d), at that tree's own defaults;
  S = the ltx-rt port as it would be served (its speed defaults named in every row);
  O = the ltx-rt port with each speed default of ours off.

## Exact next step
See the end of this file (updated at each stop).
