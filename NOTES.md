# Task 1135 notes (adapter merge on base H3)

Written 2026-12-02 01:40 PST by run 4117. No code change so far: this branch equals origin/ltx-rt plus this file.

## Where things are
- Results: `/home/smarton/fasth3/private/adapter-merge/` (TABLE.txt, layers-hyperflow.tsv, NOISE-LEVEL.txt, RULE.txt,
  RULE-ex4.txt, READING.txt, MAXERR-hyperflow.txt; later SHEET-ex4.txt, SHEET-c4.txt and their pictures and pairs).
  Never rewrite RULE.txt or RULE-ex4.txt.
- Scripts: `tt-project/t1135/` in the project root (tp-commits f579fe73c3b5, 8cb258de3749, 68c176c8d369, 0abd213a9299).
- Scratch: `/home/smarton/fasth3/data/t1135/` (blx04 ledger #6944; results folder #6943).
- Detached jobs of run 4117, logs and rc files in `tt-project/state/runs/4117/`:
  - `hash`: ended 0 at 01:33 PST (HyperFlow second load, 312 dumped weights, cache check).
  - `ex4b`: hedgehog A/B (ex4 seed 44). Arm B started 01:33 PST in `data/t1135/ab-ex4-b`; then it waits for #1124's
    `data/t1124/ref-ex4-hf/DONE` (arm A, about 04:15 PST), copies it to `ab-ex4-a` and writes the sheet. About 05:00 PST.
    Exit codes: 3 rc wait, 4 weights incomplete, 5 memory wait, 6 cd, 7 arm B failed, 8 pair wait, 9 copy, 10 sheet,
    11 memory guard (host under 8 G free). Arm B resumes from its finished `forwardNN.pt` on a relaunch.
  - `lxtable`: starts when `ex4b.rc` exists: LightX2V measure, hash, cache, table (about 40 min).
  - `c4b`: starts when `lxtable.rc` exists: the c4 seed 42 A/B and its sheet (about 3.3 h).
  Relaunch pattern (from `/home/smarton/fasth3/data/t1135`):
  `ttp detach ex4b --cores 4 --results 'ab-ex4-b/forward*.pt' -- tt-project/t1135/ab1135.sh ex4`.

## Step 1 result so far (HyperFlow, all 312 device-merged weights)
- Adapter change against the bf16 grid: median 0.029 of a step; 95% of entries under half a step.
- Ours (random rounding, seed 0; main does the same): share kept 1.0000, error 2.6x the adapter change overall (3.9x
  median layer), 0.084% of the weight, 0.51x plain bf16 storage error; inside the adapter's own space 0.08x.
- Nearest rounding: keeps 39% (median layer 19%).
- Rule: N1, N2, N3, N5, N6 pass; N4 fails (218 of 312 layers) -> the A/B is required.
- LightX2V: first 23 layers only (error 5.5x the change; nearest keeps about 10%); full run is job `lxtable`.

## Next step on the wake (after `ex4b.rc` exists)
1. `cat tt-project/state/runs/4117/ex4b.rc; tail -30 tt-project/state/runs/4117/ex4b.log`.
2. Read `private/adapter-merge/SHEET-ex4.txt`, then look-ex4-*, detail-ex4-*, strips-ex4.png, maps-ex4.png. Judge by
   RULE-ex4.txt (M1-M3). Write the line on what is seen; say nobody watched motion.
3. `ttp notify` the A/B result at once: (a) sharpness curve frames 0-12 and last frame, (b) frame difference in still
   windows, (c) dark.py fit, and whether the merge explains HyperFlow's soft frames 1-4, the 158 against 97 gap, or
   neither. If the merge is the cause: the fix is a side branch on the device (not small) -> name it as a follow-up
   with its size. `ttp obligation progress o413 ...` and `o408 ...`.
4. After `lxtable.rc`: read the LightX2V section of TABLE.txt. After `c4b.rc`: SHEET-c4.txt by RULE.txt.
5. Final hand-off: delete lossless frames once exported and `data/t1135/ours-hyperflow` (40 GB); close ledger #6944 if
   the data folder is removed; `tp-commit --check`; obligation receipts for o413 and o408.

## To disclose in the final hand-off
- The step-1 notify was queued at 01:23 PST in run 4117 (sent when that run ended).
- RULE.txt says 01:12 PST in its text; its file time is 01:07 PST.
- `ttnn.load_tensor(path, device=None)` tried to open a device and the masking refused it; the cache files were then
  read as raw bytes.
- The spec's `/home/smarton/models/hyperflow` does not exist; the file is under `/home/smarton/models/lightx2v-h3-turbo/`.
- Order changed for the 01:15 PST update (order o421): hedgehog A/B first, LightX2V table and c4 A/B after.
