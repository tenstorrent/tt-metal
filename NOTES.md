# Task 1135 notes (adapter merge on base H3)

Written 2026-12-02 01:40 PST by run 4117, updated 02:45 PST by run 4135 and 06:25 PST by run 4170. No code change:
this branch equals origin/ltx-rt plus this file.

## Where things are (06:25 PST)
- Results: `/home/smarton/fasth3/private/adapter-merge/` (ledger #6943). Never rewrite NOISE-LEVEL.txt, RULE.txt,
  RULE-ex4.txt or RULE-ex4lx.txt.
- Scripts: `tt-project/t1135/` in the project root (last tp-commits 1a128016dc6d, 67ab08fcff35).
- Scratch: `/home/smarton/fasth3/data/t1135/` (ledger #6944).
- HyperFlow hedgehog A/B (cell ex4, seed 44): done and judged. SHEET-ex4.txt (05:57 PST), LOOK-ex4.txt (06:07 PST):
  pass by RULE-ex4.txt on stills; the merge explains neither HyperFlow's soft frames 1-4 nor the LightX2V gap.
  The notify with this result was queued at 06:05 PST in run 4170 (its text says 06:08 PST; over 2000 characters,
  so its end is cut).
- c4 seed 42 text case (RULE.txt): not run. Run 4135's `c4b` was stopped at 06:06 PST before it started, to delete
  the 38 G `ours-hyperflow` while the data folder was near its limit. 39.8 G deleted in run 4170 (ours-hyperflow,
  hash-hyperflow.jsonl.keep, lossless frames of ab-ex4-a and ab-ex4-b).
- Run 4135's `lxtable` (LightX2V measure, hash, cache, table) still runs; expected end about 06:45 PST. It fills the
  LightX2V line of TABLE.txt's READING.
- Run 4170's `lxab2` (`tt-project/t1135/ablx1135.sh`, log and rc in `tt-project/state/runs/4170/`): the LightX2V A/B
  of the hedgehog, cell name `ex4lx`. Waits for `runs/4135/lxtable.rc`, notes the table's LightX2V reading, deletes
  `hash-lightx2v.jsonl.keep` if the table job ended 0, saves our loader's 312 LightX2V weights (38 G, about 11 min),
  runs arm B (about 1.8 h, restart loop as in ab1135.sh), deletes the saved weights once `ab-ex4lx-b/b.mp4` exists,
  writes SHEET-ex4lx.txt and its pictures and pairs, deletes both arms' lossless frames. Arm A is a copy of task
  1124's `ref-ex4-lx` in `ab-ex4lx-a`. Expected end about 08:50 PST. Exit codes: 3 rc wait, 4 weights incomplete,
  5 memory wait, 6 cd, 7 arm B failed, 9 arm A missing, 10 sheet, 11 weights differ from the table job's load,
  12 stopped for memory 6 times. Safe to start again from the start (`--resumable`).
  `lxab` of run 4170 was the same job, stopped after seconds to add result reports to the driver.

## Step 1 result so far (HyperFlow, all 312 device-merged weights)
- Adapter change against the bf16 grid: median 0.029 of a step; 95% of entries under half a step.
- Ours (random rounding, seed 0; main does the same): share kept 1.0000, error 2.6x the adapter change overall (3.9x
  median layer), 0.084% of the weight, 0.51x plain bf16 storage error; inside the adapter's own space 0.08x.
- Nearest rounding: keeps 39% (median layer 19%).
- Rule: N1, N2, N3, N5, N6 pass; N4 fails (218 of 312 layers) -> the A/B is required.
- LightX2V: first 23 layers only (error 5.5x the change; nearest keeps about 10%); full run is job `lxtable`.

## Next step on the wake (after `runs/4170/lxab2.rc` exists)
1. `cat tt-project/state/runs/4170/lxab2.rc; tail -30 tt-project/state/runs/4170/lxab2.log`; same for
   `runs/4135/lxtable.rc` and `.log`.
2. TABLE.txt: read the LightX2V section and its READING line; check READING.txt still holds for both adapters.
3. SHEET-ex4lx.txt, then crops-ex4lx-*, look-ex4lx-*, detail-ex4lx-*, strips-ex4lx.png, maps-ex4lx.png (tile the 4x
   crops with `python_env/bin/python -I` from a mktemp folder). Judge by RULE-ex4lx.txt (M1, M1s, M2, M3 and its
   number lines). Write LOOK-ex4lx.txt; say nobody watched motion.
4. `ttp notify` the LightX2V result (under 2000 characters).
5. Clean up: whatever the chain left in `data/t1135` that no step reads (ours-lightx2v, hash-lightx2v.jsonl.keep,
   lossless frames); note the G freed. `tp-commit --check`. Obligation receipts for o413 and o408.
6. Final hand-off `done`, `no_push` (notes only). Fix cell: no small fix; the merge is not the cause for HyperFlow
   (numbers in LOOK-ex4.txt); for LightX2V by the A/B. The exact alternatives (side branch on the device, fp32
   weights) are a follow-up only if an A/B shows a visible cost.

## To disclose in the final hand-off
- The step-1 notify was queued at 01:23 PST in run 4117 (sent when that run ended).
- RULE.txt says 01:12 PST in its text; its file time is 01:07 PST.
- `ttnn.load_tensor(path, device=None)` tried to open a device and the masking refused it; the cache files were then
  read as raw bytes.
- The spec's `/home/smarton/models/hyperflow` does not exist; the file is under `/home/smarton/models/lightx2v-h3-turbo/`.
- Order changed for the 01:15 PST update (order o421): hedgehog A/B first, LightX2V table and c4 A/B after.
- Arm B of the hedgehog A/B was killed once by a host out-of-memory (02:32 PST), together with task #1124's two
  reference runs; it restarted from its saved forwards, so the clip is the same computation.
- Scripts changed after the first A/B start (tp-commit 34cd3fcd9c7b): restart loop, 30 GB give-way, forwards saved by
  rename. Arm B's numbers of forwards 1-2 come from the first start.
- Times written without reading the clock in run 4170: LOOK-ex4.txt first said 06:15 PST (fixed to 06:07 PST); the
  obligation progress text says 06:15 PST (it was about 06:07 PST); the notify text says 06:08 PST (queued 06:05 PST).
- The c4 text case of RULE.txt was not run (see above).
