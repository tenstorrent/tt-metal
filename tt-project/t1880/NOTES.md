# Task 1880: Flash sparse pre-pass, D / P / S mask comparison on CPU (no_push)

State at 03:51 PST 12-14 (run 7332, started 03:26 PST, hand off by about 04:56 PST).

## Done
- Step 1 (03:28 PST): reply to d60ebe350bb1b8d0 sent (note c65ba394a0b4649b): owner task, paths and sha256 of the
  compare file, the sol_attn.py copy, the job receipts. Snapshot folder:
  `/home/smarton/fasth3/private/flash-handover/sol-masks-t1880/` (SHA256SUMS in it).
- Step 2 (03:46 PST): fixtures listed, note `DUE flash sol masks:` posted (FIRST by 04:10 PST, ROWS by 04:30 PST).
- Updates acked: order 5809 (device arms A / B / C belong to task 1882; this task stays CPU only and uses the
  order's values: tau 1.25, kept blocks 0, 1, 45, 46 dense, 6-forward and 4-forward schedules); order 5815 (the
  3.81 times flicker figure is not passed on; this task cites no decoded-clip flicker ratio).

## Fixtures at hand
- Only one with Q and K: task 1843, Flash text case, seed 42, 4 s 1344x768, forward 1, block 0, authors' code on CPU:
  yyz2-d30u08 `/mnt/raid/smarton/fasth3-t1843/b0steps-bf16/{qr,kr}.pt` (after norm + rotary, `[1, 32712, 7168]`
  bf16 = 56 heads x 128, data at byte 640 of the torch zip; 468,960,646 bytes each), facts.json sha256
  ad0d25b5a753232cc805ef016ab4841e6597dccbc88bab5473fc1a7d72c7b4f0. fp32 twin in `b0steps-fp32/`; device side in
  `dev-b0steps/blocks-f1/` (not copied).
- Sequence: text 100 + audio 356 + video 32256 = 32712 tokens; 512 blocks of 64, block 511 has 8 tokens; prefix
  (sink) 456 tokens = blocks 0..6 whole and 8 tokens of block 7. Device: 8 shards of 4096 rows = 64 blocks each,
  so our per-shard block grid equals NVIDIA's contiguous grid here.
- No first + last + voice Q / K dump exists anywhere (blx04 `flash-fl-voice-packet` has none).
- Forward 1 / block 0 is a dense step and an edge block under NVIDIA's schedule: a real route comparison, but S is
  dense there. No fixture at a sparse forward (3-6) or an interior kept block.

## Data route
- yyz2-d30u08 -> blx04 runs at 80-240 KB/s; no CPU run is allowed on yyz2-d30u08. So a block sample is copied with
  `dd` reads only: `tt-project/t1880/fetch_blocks1880.sh` -> `/home/smarton/fasth3/data/t1880/in/{kr,qr}/b<N>.bin`
  (917,504 bytes a block, b511 114,688). About 12 s a file: the 106-block list would end about 04:28 PST, so the
  list is cut to what arrives in time, spread over the sequence.

## NVIDIA's function
- `route_and_compact` (`Sol-H3/h3_runtime/bsa_metadata.py:11-102`, the OR at `:82-89`, wrapper `:106-177`) and its feeders (`third_party/sol_attn/
  preprocess.py` `_reduce_kv_kernel`, `_reduce_kc_stats_kernel`, `_diag_threshold_kernel`) are Triton GPU kernels;
  no triton, no CUDA here (torch 2.11.0+cpu). It was read, not run. The comparison runs a line-by-line torch
  transcription of those kernels and of the score einsum of `sparse_attention.py:_build_bsa_metadata`.
- Ours: the golden `torch_reference` of `test_sol_prepass_minimax_h3.py:48-74` with `build_constants` of
  `sol_prepass.py:108-180` at origin/ltx-rt bd5ff4ccf50e (the device kernel is tested against it at >= 98.5 %).
- Differences in the policy part: ours forces block 0 of each shard exact (key blocks 0, 64, ..., 448), never takes
  the ragged block 511 as an exact key; NVIDIA can. Band 1, sink key blocks 0..7 and dense prefix query blocks
  0..7 are the same in both.

## State at 03:57 PST (4th compaction)
- Update of 03:53 PST (ltx-rt-mac's note 17fd7deb65573a14) acked: rows go as a reply to that note; task 1581's
  rows are historical edge-schedule execution on differing trees (sparse 2cb1d70adf65, dense 59c3debd2a7d), not a
  matched D / P / S; no rerender; task 1882's current-tip renders are reused when they arrive; arm S holds router,
  sink, precision and pooling fixed; the first + last + voice control is named as missing, with the pipeline route
  and the original-to-kept block ids bound (prefix sink for t2v and fl2va, text_audio only for ref2va).
- Copy: `fetch_prio1880.sh` (pid in `/home/smarton/fasth3/data/t1880/in/fetch2.pid`) runs until 04:19:01 PST,
  spread-first, 3 blocks a session (about 44 s). `in/DONE` is written when it ends.
- `route_cmp1880.py` works. Trial on 18 blocks (9 video), `/home/smarton/fasth3/data/t1880/rows-try.json`:
  tau 1.25: hits on the free pairs 12.5 % in both routes, agreement 100 % there and 99.97 % over all sampled pairs
  (5 of 18,144 differ, from NVIDIA's bf16 key centroids); NVIDIA's formulas with fp32 centroids equal ours exactly.
  Final masks differ only in the policy part: ours keeps the shard-start key blocks (64, ..., 448), NVIDIA can
  keep the ragged key block 511. A video query block keeps about 73 (NVIDIA) / 80 (ours) of 512 key blocks.
  The sample was too small then (half-sample flips 10.6 %): rerun on what the copy brings.

## Next step
1. Run on the blocks at hand: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python
   -I tt-project/t1880/route_cmp1880.py /home/smarton/fasth3/data/t1880/in 4 > tt-project/t1880/rows1880.json`.
2. Notes `FIRST flash sol masks:` (by 04:10 PST) and `ROWS flash sol masks:` (by 04:30 PST); replies to
   17fd7deb65573a14 and 3a260fb0897d9222 (<= 1000 chars a note, rc printed).
3. New section in `/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md`, snapshot + sha256 in
   `sol-masks-t1880/`.
4. tp-commit, `tp-commit --check`, result.json (no_push; cells artifact-answers, fixtures-list, route-hits,
   masks-D-P-S, note-to-ltx-rt-mac) by 04:56 PST.

## State at 04:02 PST (5th compaction)
- `FIRST flash sol masks:` note posted about 03:58 PST (rc 0), from `/home/smarton/fasth3/data/t1880/rows-first.json`
  (30 blocks, 21 video): tau 1.25: threshold hits 14.20 % (NVIDIA's formulas) / 14.19 % (ours), same choice on
  99.95 % of the pairs the threshold alone decides (12 of 23,520 differ, all from NVIDIA's bf16 key centroids;
  with fp32 centroids its formulas equal ours on every pair). Final masks differ only in the policy part. These
  are first numbers: the final run on the full sample replaces them.
- Route binding (from code and files, for the update of 03:53 PST): first + last + voice runs as task `ref2va`
  on partition `ref2va_bf16` (`pipeline_minimax_h3_flash.py:33-34, :76` at bd5ff4ccf50e; task 1870's packet
  README:20-24), not fl2va. `ref2va_bf16/config.json` drops original block 9: 49 kept, NVIDIA's dense blocks
  0, 1, 48, 49 are kept ids 0, 1, 47, 48. `fl2va_bf16/config.json` drops 6, 21, 22: 47 kept, kept ids 0, 1, 45, 46.
  Sink: ours is the prefix only (text + condition + audio rows, computed at `pipeline_minimax_h3.py:5140-5146`, handed on at `:4525-4560`); NVIDIA's
  ref2va preset is text_audio (`HF/config.py:62`), its t2v / fl2va preset is the prefix (default at `HF/config.py:38`; the preset at `:58` sets no other).
- `compose1880.py <rows json>` prints the rows table (tau 1.25 and 1.0) and the D / P / S call counts for both
  partitions at 6 forwards (2 dense) and 4 forwards (1-2 dense). Tried on rows-first.json.
- Copy: 63 blocks at 04:01 PST, ends about 04:08 PST (`in/DONE`), deadline 04:19:01 PST.

## Next step (from 04:02 PST)
1. When `in/DONE` exists: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I
   /home/smarton/fasth3/tt-metal/tt-project/t1880/route_cmp1880.py /home/smarton/fasth3/data/t1880/in 4 >
   tt-project/t1880/rows1880.json`; then `python -I tt-project/t1880/compose1880.py tt-project/t1880/rows1880.json >
   tt-project/t1880/rows1880.md`.
2. `ttp note "ROWS flash sol masks: ..."` by 04:30 PST; `ttp note --reply 17fd7deb65573a14` and
   `--reply 3a260fb0897d9222` with the rows (<= 1000 chars each, rc printed).
3. New section in `/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md`; snapshot + sha256 in
   `sol-masks-t1880/`.
4. tp-commit, `tp-commit --check`, result.json (no_push) by 04:56 PST.

## State at 04:15 PST (6th compaction)
- Copy ended 04:11 PST with 106 of 512 blocks (97 video, 8 prefix, block 511; all 7 forced key blocks).
- Final run done 04:12 PST: `tt-project/t1880/rows1880.json`, table `rows1880.md`. tau 1.25: threshold hits
  16.76 % in both routes; same choice on 99.941 % of 483,224 threshold-only triples (286 differ, from NVIDIA's bf16
  key centroids; fp32 equal on every triple); final mask on the whole grid same on 98.85 % (ours alone 2915 pairs a
  head at shard-start keys, NVIDIA alone 87 at key block 511); a video query block keeps 95.0 (NVIDIA) / 100.6
  (ours) of 512. tau 1.0: 22.59 %, 99.928 %, grid 98.93 %, 124.2 / 129.4.
- Section drafts: `section1880-head.md` (placeholders @@AGREE@@ 99.94, @@FREE@@ 483,224, @@NBLK@@ 106, @@NVID@@ 97,
  @@TABLE@@ rows1880.md, @@DIFF@@ 286, @@RFORCE@@ 16.9, @@RLAST@@ 15.3) and `section1880-tail.md`.
- Note drafts: `/home/smarton/fasth3/data/t1880/notes/{rows,ptr,bind}.txt` (cut each to 1000 characters).

## Next step (from 04:15 PST)
1. Post `ROWS flash sol masks:` (rows.txt) by 04:30 PST; `ttp note --reply 17fd7deb65573a14` with ptr.txt and
   bind.txt; `ttp note --reply 3a260fb0897d9222` with the rows.
2. Fill the placeholders, insert section c before "## Sources and model card" of
   `/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md`; snapshot + SHA256SUMS in `sol-masks-t1880/`.
3. tp-commit, `tp-commit --check`, result.json (no_push) by 04:56 PST.

## State at 04:23 PST (7th compaction)
- Notes sent 04:15 PST, all rc 0: `ROWS flash sol masks:` (no id printed); reply to 3a260fb0897d9222 = note
  38bd4ea63d50adac; replies to 17fd7deb65573a14 = b3734dd40aac50fe (rows and pointer) and 1f22d2d089190cbc
  (route binding and the missing dump). Texts: `/home/smarton/fasth3/data/t1880/notes/{rows,rows3a,ptr,bind}.txt`.
  They wait on blx04 until ltx-rt-mac's daemon takes them.
- Section c is in `/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md` (lines 118-249 of 264,
  sha256 fce132a6ea95e66145ece98a125e03f691c0dbffd75ff1bda3324432ab830593), put there by `assemble1880.py`
  (a rerun replaces the section). Snapshots in `sol-masks-t1880/`: `SOL-RECIPE-COMPARE.t1880-0418PST.md` (first
  assembly) and `-0422PST.md` (cites corrected), `rows1880.json`, `rows1880.md`; `sha256sum -c SHA256SUMS`: 27 OK.
- A read-only proofread at 04:20 PST found no wrong number and no wrong call count, and these cite slips, all
  fixed in the section, the script's docstring and these notes: `build_constants` is `sol_prepass.py:108-180`;
  the sink length is computed at `pipeline_minimax_h3.py:5140-5146` (`:4525-4560` hands it on); NVIDIA's kernel
  is `bsa_metadata.py:11-102` with the OR at `:82-89`; the bf16 kc buffer is `preprocess.py:348-352`; the score
  is `sparse_attention.py:782`; the prefix sink is the default at `HF/config.py:38` (the preset at `:58` sets no
  other); `text_audio_sink` is `HF/attention.py:340-348`. The note 1f22d2d089190cbc cites `config.py:58` for the
  prefix sink: right preset, the default itself sits at `:38`.
- The row "fp32 centroids equal ours" is equal by construction (one expression in the script), and is labelled so.
- Sources: NVIDIA's READMEs, the model card and the authors' repo name no paper; the last two do not name sparse
  attention. The compare file's last line says so.

## Next step (from 04:23 PST)
1. `tt-project/harness/bin/tp-commit` of the changed files here, then `tp-commit --check` (none of t1880).
2. `result.json` in the run folder: done, no_push, the five rows lines, paths, note ids, the missing dump.
