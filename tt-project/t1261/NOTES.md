# Task 1261 notes (ErosMax full + Mystic 0.25 on LightX2V: one pass 4 against 4 small + 2 full, optional 8 + 3)

Run 4596 (started 12:11 PST 2026-12-03). Renders and measures only; no code change; nothing is pushed.
- Row v1nm025lx (task 1123's TABLE.txt, read only): tree b6a097564b9a, build worktree t889, label v1nm025lx.d, one pass
  token ex4s-10-f4-d-s44, blx04 job 450. Its records: /home/smarton/fasth3/data/t1123/out/v1nm025lx.d/ and line 14 of
  /home/smarton/fasth3/private/lightx2v-10eros/clips/index.jsonl (noise 3cf73970d8b8d41b / 2661cf4b2d127018,
  latent a43eb2758682f283, crc32 737b735d). Task 1197 deleted the base folder and the leaf at 10:34 PST 12-03.
- hybrid1261.sh rebuilt the base folder (rc 0, 66.3 G): /home/smarton/fasth3/data/t1261/h3-layout/v1nm025; cache
  folder /home/smarton/fasth3/data/t1261/dit_cache-v1nm025/minimax-h3 (links to task 1123's five shared leaves).
  The adapter leaf (about 63 G) is written there by the first device job, which ends by its clock (exit 7: expected).
- Scripts (copies of task 1123's stack set): drive_t1261.py (arms d = one pass, b = 4 small + 2 full, c = 8 small +
  3 full; both two-pass arms LCM, learned upscaler, scale 2/3, dense; checks: 2 noise draws, the first = main's hash,
  forwards + refine steps ran, the three two-pass log lines, `sampler: lcm`), run1261.sh (label v1nm025lx.d only; the
  upscaler /home/smarton/fasth3/data/t1106/ref/upscaler.safetensors at load), chain1261.sh (cap 3 jobs, LINE note
  after each submit), blx04-submit.sh (line rule: no submit while a job of tasks 1252, 1253, 1257 or 1260 waits).
- Plan: ex4s-10-f4-d-s44,ex4s-10-f4-b-s44; optional ex4s-10-f8-c-s44 (only if the same job's clock allows).
- Ledger: blx04 change 7213 (data folder; ends 12-10). Result folder (to be made and ledgered):
  /home/smarton/fasth3/private/lightx2v-10eros/refine.
- Obligations o408 and o423: progress at least every 2 h, receipt once TABLE-REFINE.txt exists and is checked.
- Never quote a time figure from the records (the optimization pause holds in this task).

Next step when chains/chain1261.done exists:
1. Read chains/chain1261.results and /home/smarton/fasth3/data/t1261/out/v1nm025lx.d/ (records `<clip>.json`, frames
   `<clip>.yuv`, renders.jsonl, setup.jsonl). A failed job: quote its last 20 log lines and first error line.
   Compare arm (a)'s crc32 and latent with job 450's; check the first noise draw is the same in every arm.
2. Export (x264 veryfast crf 17, no sharpen), measures by RULE.txt, crops, pairs with difference videos, into the
   result folder; write TABLE-REFINE.txt (no row in the old table; VBench not run).
3. Delete by literal path: the .yuv dumps, /home/smarton/fasth3/data/t1261/h3-layout/v1nm025 and
   /home/smarton/fasth3/data/t1261/dit_cache-v1nm025. Note to sulphur only if an arm reads clean. Obligation receipts.

State, run 4633 (14:35 PST 2026-12-03):
- Jobs so far: blx04 job 493 expired in the queue with the 13:16 PST host reboot (never ran); job 513 was cancelled in
  the queue before it started (never ran). No job of this task has run: 0 of 3 jobs, 0 box-minutes used.
- Clips: none. /home/smarton/fasth3/data/t1261/out is empty; the result folder
  /home/smarton/fasth3/private/lightx2v-10eros/refine holds no clip of this task yet.
- On disk: base folder /home/smarton/fasth3/data/t1261/h3-layout/v1nm025 complete (14 safetensors parts read whole by
  their headers, SOURCE.json has its end line, 62 GiB = 66.3 GB); the cache folder dit_cache-v1nm025 holds only the
  five links: the adapter leaf is not written yet (the first job writes it and ends by itself).
- The four script edits of run 4612 are committed (5a4e16f3517d).
- Relaunched 14:27 PST (run 4633, detached jobs chain1261 pid 3684246 and after1261 pid 3692606; the chain adopted job 513 as no try and waits for job 516 to end before its next submit): chain1261 with plan ex4s-10-f4-b-s44,ex4s-10-f4-d-s44 (arm b first, so the two-pass clip is
  kept even if only one clip fits; job 450's clip stands in for arm a if d is not kept), no optional arm (arm c is
  left out by the 14:12 PST update). The chain takes job 513's cancel as no try and submits when no job of tasks
  1252, 1253, 1257, 1260 waits and no job of 1253 runs. after1261.sh runs the export and measures when it ends.
- Next wake (after1261's .rc exists): read chains/chain1261.results (tail), then
  /home/smarton/fasth3/private/lightx2v-10eros/refine/rows-refine.txt (grep '^==' and the rule lines only), look at
  the fur crops, write TABLE-REFINE.txt, delete the base folder and the leaf by literal path (verdict not clean),
  hand off with the R:, L:, F:, J:, P:, X: lines.

FINAL STATE, run 4659 (16:45 PST 2026-12-03): the task is answered; nothing is left to run.
- Jobs: blx04 job 526 (leaf build, ended clean 15:33 PST, nothing rendered) and job 535 (arm b then arm a in one
  model load, ended clean 16:35 PST, 2 clips kept). Jobs 493 and 513 never ran (no try). 2 jobs of the 3 allowed.
  after1261.sh ran the export and measure1261.py (rc 0).
- Same noise: arm a (one pass, dddd) and arm b (4 small + 2 full, LLLLrr, LCM, learned upscale, scale 2/3) start
  from noise 3cf73970d8b8d41b (video) / 2661cf4b2d127018 (audio), job 450's. Arm a equals job 450's clip (latent
  a43eb2758682f283, export PSNR 99 dB). Arm b's log has the three two-pass lines; no warning, no refusal.
- Verdict by RULE.txt (an AI read stills; nobody watched in motion): arm a NOT CLEAN (blur, darkens); arm b NOT
  CLEAN (blur): spines and fur a little sharper in the first second and brightness held, but no single hairs on
  belly and cheeks where the clean end has them. No shimmer, flicker or seam seen on arm b's stills.
  Fur window hair-scale (share of the start picture's) at f0/f8/f24/f120: clean end 1.03/1.87/2.46/3.32,
  arm a 0.84/0.89/0.97/1.45, arm b 0.88/0.99/1.16/1.37. Mean luma f0 to f120: clean end -2.2, a -11.3, b -2.3.
  Region A detail: clean end 412.1, a 185.3, b 163.6.
- Stop condition reached (fur fails the rule): no further arm, no sweep, no code change, no note to sulphur.
  Arm c (8 small + 3 full, the card's counts) was left out by the 14:12 PST update and is not run.
- Table: /home/smarton/fasth3/private/lightx2v-10eros/refine/TABLE-REFINE.txt (with rows-refine.txt,
  numbers-refine.json, clips/, crops/, pairs/). No row added to ../TABLE.txt. Ledger: blx04 change #7243.
- Cleanup (verdict not clean), by literal path after ls and du: /home/smarton/fasth3/data/t1261/h3-layout/v1nm025
  (62 G) and /home/smarton/fasth3/data/t1261/dit_cache-v1nm025 (the 63 G adapter leaf and five links) are deleted;
  the linked shared leaves were checked and are still there. /home went from 1933 G to 2057 G free.
  Kept: /home/smarton/fasth3/data/t1261/out (records and the two lossless frame dumps, 741 M; change #7213, ends
  12-10). The plan line above that named the .yuv dumps for deletion is dropped: the cleanup update names the
  base folder and the leaf only.
- No time figure is quoted anywhere (the optimization pause); the records' time fields are not to be quoted.
