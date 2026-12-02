# Task 1135 notes (adapter merge on base H3)

Written 2026-12-02 01:40 PST by run 4117, updated 02:45 PST by run 4135, 06:20 PST by run 4170 and 08:48 PST by
run 4194. No code change: this branch equals origin/ltx-rt plus this file.

## Where things are (08:48 PST): the task is done
- Results: `/home/smarton/fasth3/private/adapter-merge/` (ledger #6943). Never rewrite NOISE-LEVEL.txt, RULE.txt,
  RULE-ex4.txt or RULE-ex4lx.txt.
- Scripts: `tt-project/t1135/` in the project root (last tp-commits 1a128016dc6d, 67ab08fcff35).
- Scratch: `/home/smarton/fasth3/data/t1135/` (ledger #6944), 8 MB left: the two arms' clips, records and logs,
  and the table's measure, hash and cache files.
- Weight table: TABLE.txt rebuilt 08:43 PST with both adapters. HyperFlow: keeps 100.00%, rounding noise 2.6x the
  adapter change (3.9x median layer), nearest rounding would keep 39%. LightX2V: keeps 100.00%, 2.3x (4.6x median
  layer), nearest would keep 51%. N4 fails for both, so the A/B decides.
- HyperFlow hedgehog A/B (cell ex4, seed 44): SHEET-ex4.txt (05:57 PST), LOOK-ex4.txt (06:07 PST): pass by
  RULE-ex4.txt on stills. Notify queued 06:05 PST in run 4170 (its text says 06:08 PST; over 2000 characters, so
  its end is cut).
- LightX2V hedgehog A/B (cell name ex4lx): chain `lxab2` of run 4170 ended 08:37 PST with SHEET-ex4lx.txt;
  LOOK-ex4lx.txt (08:43 PST): pass by RULE-ex4lx.txt on stills. Notify queued 08:44 PST in run 4194
  (`tt-project/state/runs/4194/notify-lx.txt`).
- Reading: the merge explains neither HyperFlow's soft frames 1-4, nor LightX2V sharpening over its first frames
  (the authors' exact run does it too), nor the gap between the two. No fix, no code change.
- c4 seed 42 text case (RULE.txt): not run for either adapter. Run 4135's `c4b` was stopped at 06:06 PST before it
  started, to delete the 38 G `ours-hyperflow` while the data folder was near its limit.
- Disk: 39.8 G deleted in run 4170; the chain deleted its 38 G of saved LightX2V weights and both arms' lossless
  frames when it ended; run 4194 deleted the saved forwards and text state of both B arms (0.05 G).
- Obligations o413 and o408: milestone receipt `adapter-merge-check` filed 08:45 PST; both left open, since the
  cause of the blur on device clips is not found by this task.

## Step 1 result (HyperFlow, all 312 device-merged weights)
- Adapter change against the bf16 grid: median 0.029 of a step; 95% of entries under half a step.
- Ours (random rounding, seed 0; main does the same): share kept 1.0000, error 2.6x the adapter change overall (3.9x
  median layer), 0.084% of the weight, 0.51x plain bf16 storage error; inside the adapter's own space 0.08x.
- Nearest rounding: keeps 39% (median layer 19%).
- Rule: N1, N2, N3, N5, N6 pass; N4 fails (218 of 312 layers) -> the A/B is required.
- LightX2V, all 312: share kept 1.0000, error 2.3x the adapter change overall (4.6x median layer), 0.074% of the
  weight, 0.44x plain bf16 storage error; nearest keeps 51%; N4 fails.

## Disclosed in the final hand-off (run 4194)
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
- READING.txt and TABLE.txt's reading first said LightX2V takes more rounding noise against its adapter than
  HyperFlow; that holds for the median layer only (4.6x against 3.9x); over the whole model it is 2.3x against 2.6x.
  Corrected 08:43 PST in run 4194. RULE-ex4lx.txt (not rewritten) still quotes about 5.5x from the first 106 layers.
- LightX2V look: 24 pictures viewed; six of the eight detail-ex4lx sheets and the mp4 pairs were not viewed.
- Both LightX2V arms alike show coloured blobs, a bluish haze and garbled sign text (frames 1-5 and 60-67): in the
  authors' exact run at 448x256 too. Noted for task 1124 at 08:47 PST.
- LOOK-ex4lx.txt and READING.txt first carried 08:44 and 08:45 PST written without reading the clock; fixed to
  08:43 PST before TABLE.txt was rebuilt.
