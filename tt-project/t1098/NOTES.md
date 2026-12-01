# Task 1098: all dense with a low-res first forward and VAE tile overlap 32, at 1344x768 and 1024x768

Serves obligation o364 (the user's shimmer order). Measurement, clips and a proposal only: nothing goes to ltx-rt.

## What exists

- Rule, written 05:10 PST 2026-12-01 before any clip: `/home/smarton/fasth3/private/streaming/dense-lowres/RULE.txt`.
  Never rewritten: later additions are dated lines at its end.
- Low-res scale: 2/3 at 1344x768 (latent 48x84 -> 32x56). At 1024x768 the pipeline's size rule (`_lowres_stage`) refuses
  2/3 (latent 48x64 -> 32x42.67), so the 1024x768 Lddd arm runs 5/8 (latent 30x40, 640x480 px). Every table row says so.
- Driver `drive_t1098.py`, job script `run1098.sh` (one job, two processes: A renders and decodes with overlap 64,
  B decodes the same latents with `H3_VAE_TILE_OVERLAP=32`), chain `chain1098.sh` (at most 2 jobs, 600 s each),
  `note1098.py` (interim clip times from a job's records), `export1098.py` (crc-checked lossless copies, raw freed).
- Data: `/home/smarton/fasth3/data/t1098/` (tree `tree-ad0eadcc6592`, frames `frames/1344` and `frames/1024`,
  job records `out/ad0eadcc6592-all/`, lossless copies `exports/`). `jit` is a reflink copy: remove at hand-off.

## Device job

- Chain `chain1098` launched 05:18 PST 2026-12-01 (detached from run 3967); job 1 of at most 2 is blx04 broker job 893.
- Job exit 0: all clips and decodes done. 7: out of time or preempted (the chain resubmits once, the driver resumes
  from its records). Anything else: failed; read `out/ad0eadcc6592-all/batch/run.log` (last 20 lines, first error).
- After each job the chain posts the interim clip times itself (`ttp note`, `ttp obligation progress o364`,
  `ttp progress report result`) and makes the lossless copies.
- The chain ends by writing `tt-project/t1098/chain1098.done` with its exit code.

## Tile layout of the decode (read from the code at ad0eadcc6592, before the job)

`split_tiles(length, tile 256, overlap, steps of 16)`, and overlap 32 also packs the spare mesh columns.
- 1344x768: overlap 64 = 7x4 tiles, overlap 32 = 6x4 tiles (4 tiles fewer) and 2 spare columns packed.
  Border bands along x: overlap 64 (176,256) (352,432) (528,608) (704,784) (896,960) (1088,1152);
  overlap 32 (208,256) (416,464) (640,672) (864,896) (1088,1120).
- 1024x768: BOTH overlaps give the same 5x4 tiles (bands (192,256) (384,448) (576,640) (768,832)), so there the
  switch changes no tile border; its saving can only come from packing chunks into the 3 spare columns. Expect the
  overlap-32 frames at 1024x768 to equal the overlap-64 frames by crc. The scorer checks (`canon` in `records()`), and
  such a row takes its overlap-64 row's export and measures; the table says so. If a crc differs, it is measured.
- Rows (768 px): 4 tiles at both overlaps, same bands.

## Scoring (CPU only, starts by itself)

- `hook1098.sh all-done <commit>` is run by the chain once its jobs ended (inside the detached chain). Steps and exit
  codes, one line each: `hook1098.steps`. It runs `score1098.py work export,lists` (fasth3-cpu), then
  `fasth3-score --list /home/smarton/fasth3/data/t1098/vbench.list` beside `score1098.py work measure,frames,bg,pairs`
  (fasth3-cpu), then `score1098.py judge` (first without VBench if it still runs: `hook1098.judged1`), posts the
  interim shimmer rows (`ttp note`, `ttp obligation progress o364`), waits for VBench and judges again.
- `score1098.py` was tested on a synthetic folder (clips made from task 1066's anchors, `T1098_DATA`, `T1098_DEST`).
  Times seen there: shimmer 26-40 s a whole clip, 4-6 s a window.
- The chain writes `chain1098.done` after the hook.
- RULE.txt has a dated line at its end (05:42 PST): the hedgehog and owl prompts hold spoken lines; no speech or
  sync reading is taken.

## Coordinator update 05:52 PST 12-01 (message id 2138), applied before job 893 ended

- Dense on every forward is live on Mystic stream clips on the stream boxes since 04:41 PST, so dddd at overlap 64 is the
  served baseline now (the chat agent's readings: 10.1 s a clip at 1344x768 on two boxes, 7.4 s at 1024x768 on one; its
  figures, not this task's).
- Every report leads with Lddd + overlap 32 against dddd at each size (seconds saved; under 9.3 s or not at 1344x768),
  the alley seed 6 row first, then the hedgehog rows. No new arm, case or job.
- `note1098.py` prints `INTERIM LEAD <size>x768` lines first; `score1098.py judge` puts THE LEAD under the title of
  TABLE.txt and `brief` starts with `LEAD` lines; clip order everywhere: ca-s6, c4-s42, c4-s43, c1-s42; cells in the
  order lddd32-1344, lddd32-1024, dddd32-1344, dddd32-1024. Both were run on made-up rows in a scratch folder (removed).
- The hand-off message and the final note keep that order.

## Result (run 3979, 07:03 PST 12-01): finished, nothing left to do

- Job 893 ended clean (exit 0, 06:04 PST; 1 of at most 2 jobs used), every hook step rc 0, `chain1098.done` 06:48 PST.
- Final table: `/home/smarton/fasth3/private/streaming/dense-lowres/TABLE.txt` (07:01 PST), `verdict.json`, `index.html`,
  12 pairs in `pairs/`, sheets in `pairs/stills/`. All four cells PASS by RULE.txt; open condition: the user's look.
  - 1344x768: Lddd + overlap 32 8.95 s as a stream clip (8.84 s measured) against dddd 10.28 s (10.14 s) in this job:
    fits 9.3 s by 0.35 s; 5.25 s over 3.7 s.
  - 1024x768: Lddd (5/8) + overlap 32 6.49 s against dddd 7.26 s: under 7 s; 2.79 s over 3.7 s.
  - dddd + overlap 32: 10.12 s as a stream clip at 1344x768 (over 9.3 s by 0.82 s), 6.92 s at 1024x768.
  - Band flicker (part 2) is a narrow pass on both Lddd cells: 1.088x and 1.097x against the limit 1.10x.
- The look (parts 8, 9): an AI look on stills by this worker, recorded in `look.json`; no playback, no person's look.
- Message id 2142 (06:18 PST), done: `prompts.txt` (every clip a clean prompt: the driver sends the case's
  `video_prompt` alone; no sheet content in 5 mid-clip frames of each clip, `mid1098.py` made the sheets), and the
  reconcile with task 1086 in `gap.txt` (dddd 10.14 s here against 9.83 s there: host-bound stages, forwards 2-4 and the
  decode agree to 0.02 s; which host process is not found). No second job was needed.
- `score1098.py judge` reads `look.json`, `gap.txt` and `prompts.txt` beside it and marks a pass within 3 points of a
  limit as narrow.
- Removed at the hand-off: `/home/smarton/fasth3/data/t1098/jit` (the kernel-cache copy) and `tmp`. Kept (4.0 G, change
  ledger #6828): the tree copy, the job's records and latents, the lossless frames, exports and measures.
- Proposal only (no_push): nothing went to ltx-rt or to a serving box.
- `ttp obligation receipt o364` recorded 07:03 PST.
