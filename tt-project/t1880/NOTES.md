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
- `route_and_compact` (`Sol-H3/h3_runtime/bsa_metadata.py:82-106`) and its feeders (`third_party/sol_attn/
  preprocess.py` `_reduce_kv_kernel`, `_reduce_kc_stats_kernel`, `_diag_threshold_kernel`) are Triton GPU kernels;
  no triton, no CUDA here (torch 2.11.0+cpu). It was read, not run. The comparison runs a line-by-line torch
  transcription of those kernels and of the score einsum of `sparse_attention.py:_build_bsa_metadata`.
- Ours: the golden `torch_reference` of `test_sol_prepass_minimax_h3.py:48-74` with `build_constants` of
  `sol_prepass.py:75-181` at origin/ltx-rt bd5ff4ccf50e (the device kernel is tested against it at >= 98.5 %).
- Differences in the policy part: ours forces block 0 of each shard exact (key blocks 0, 64, ..., 448), never takes
  the ragged block 511 as an exact key; NVIDIA can. Band 1, sink key blocks 0..7 and dense prefix query blocks
  0..7 are the same in both.

## Next step
1. `tt-project/t1880/route_cmp1880.py <in dir>`: run with `tt-project/harness/bin/fasth3-cpu
   /home/smarton/fasth3/tt-metal/python_env/bin/python -I`; output to `tt-project/t1880/rows1880.txt`.
2. Notes `FIRST flash sol masks:` and `ROWS flash sol masks:`, reply to 3a260fb0897d9222 (<= 1000 chars a note).
3. New section in `/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md`.
4. tp-commit, `tp-commit --check`, result.json (no_push; cells artifact-answers, fixtures-list, route-hits,
   masks-D-P-S, note-to-ltx-rt-mac).
