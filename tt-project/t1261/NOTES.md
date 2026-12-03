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
