# Task 1135 notes (adapter merge on base H3)

Written 2026-12-02 01:40 PST by run 4117, updated 02:45 PST by run 4135. No code change so far: this branch equals origin/ltx-rt plus this file.

## Where things are
- Results: `/home/smarton/fasth3/private/adapter-merge/` (TABLE.txt, layers-hyperflow.tsv, NOISE-LEVEL.txt, RULE.txt,
  RULE-ex4.txt, READING.txt, MAXERR-hyperflow.txt; later SHEET-ex4.txt, SHEET-c4.txt and their pictures and pairs).
  Never rewrite RULE.txt or RULE-ex4.txt.
- Scripts: `tt-project/t1135/` in the project root (tp-commits f579fe73c3b5, 8cb258de3749, 68c176c8d369, 0abd213a9299).
- Scratch: `/home/smarton/fasth3/data/t1135/` (blx04 ledger #6944; results folder #6943).
- Run 4117's `ex4b` died at 02:32 PST (rc 7 from arm B's rc 137): the host ran out of memory (user.slice peak
  553.7 GB of 566 GB, `memory.events oom_kill 3`); the kernel killed arm B after forward 2 and task #1124's
  `ref-ex4-hf` (after forward 3) and `ref-r1` (in its decode). Run 4135 stopped run 4117's `lxtable` and `c4b`.
- Detached jobs of run 4135 (started 02:41 PST), logs and rc files in `tt-project/state/runs/4135/`:
  - `ex4b`: hedgehog A/B (ex4 seed 44). Arm B restarted from forward 2 in `data/t1135/ab-ex4-b` (6 forwards of about
    20.5 min, then the decode: about 05:00 PST); then it waits up to 4 h for #1124's `data/t1124/ref-ex4-hf/DONE`
    (arm A: #1124 must rerun it, 5 forwards of 23 min and the decode), copies it to `ab-ex4-a` and writes the sheet.
    Arm B now runs with `choom -n 1000` (the kernel's first pick), gives way under 30 GB of free host memory and starts
    again (up to 6 starts) once 170 GB is free. Exit codes: 3 rc wait, 4 weights incomplete, 5 memory wait, 6 cd,
    7 arm B failed, 8 pair wait, 9 copy, 10 sheet, 12 stopped for memory 6 times.
  - `lxtable`: starts when `ab-ex4-b/DONE` or `ex4b.rc` exists: LightX2V measure, hash, cache, table (about 40 min).
  - `c4b`: starts when `lxtable.rc` exists: the c4 seed 42 A/B and its sheet (about 3.3 h; arm A is #1124's `ref-r1`,
    which needs only its decode rerun).
  Relaunch pattern (from `/home/smarton/fasth3/data/t1135`):
  `ttp detach ex4b --cores 4 --results 'ab-ex4-b/forward*.pt' -- tt-project/t1135/ab1135.sh ex4`.
- First numbers of the hedgehog A/B (arm B against the authors' side branch, `ab-ex4-b/progress.jsonl`): forward 1
  (same input) model output differs by 0.50% (cosine 0.999993), forward 2 by 0.32% with its input 0.004% apart.

## Step 1 result so far (HyperFlow, all 312 device-merged weights)
- Adapter change against the bf16 grid: median 0.029 of a step; 95% of entries under half a step.
- Ours (random rounding, seed 0; main does the same): share kept 1.0000, error 2.6x the adapter change overall (3.9x
  median layer), 0.084% of the weight, 0.51x plain bf16 storage error; inside the adapter's own space 0.08x.
- Nearest rounding: keeps 39% (median layer 19%).
- Rule: N1, N2, N3, N5, N6 pass; N4 fails (218 of 312 layers) -> the A/B is required.
- LightX2V: first 23 layers only (error 5.5x the change; nearest keeps about 10%); full run is job `lxtable`.

## Next step on the wake (after `ex4b.rc` exists)
1. `cat tt-project/state/runs/4135/ex4b.rc; tail -30 tt-project/state/runs/4135/ex4b.log`.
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
- Arm B of the hedgehog A/B was killed once by a host out-of-memory (02:32 PST), together with task #1124's two
  reference runs; it restarted from its saved forwards, so the clip is the same computation.
- Scripts changed after the first A/B start (tp-commit 34cd3fcd9c7b): restart loop, 30 GB give-way, forwards saved by
  rename. Arm B's numbers of forwards 1-2 come from the first start.
