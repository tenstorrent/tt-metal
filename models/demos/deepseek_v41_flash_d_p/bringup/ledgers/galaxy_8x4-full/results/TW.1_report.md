# TW.1: the index top-k's K 512 two-chunk rows (upstream 40d443f5bed1's DEST-bank wait)

Owner 2026-12-22. STEP 1 / 2: Galaxy 8x4 rev B (bh-glx b09u08), one session. STEP 3: Galaxy 8x4 rev C (bh-glx-110-c10u02), with the fix. Test: `tests/test_topk_k512_two_chunk.py`.

## (i) Reach

Derived from the code (the overseer's read checked; the model-level run below logged every index top-k call's valid
length).

- `math_row<512>` with `num_chunks == 2` runs only on the split body (MATH copies/transposes, PACK runs SFPU).
  - Plain one-segment rows need `min_split_chunks = 3` for K 512 (compute.cpp:703). A row of 2 chunks therefore runs
    on one thread and never reaches it.
- Case A: the segmented split body's later segment with `seg_chunks == 2`.
  - Code: compute.cpp `reduce_split_segmented_row`, `min_split_later_chunks = 2`, `math_segment` ->
    `topk_xl_split_math_row<K>(seg_chunks)`.
  - Rows: whole rows of 32 m + 2 chunks of 512, i.e. a valid length in (16384 m + 512, 16384 m + 1024], m >= 1.
  - Model calls: the ratio-2 index layers 2 / 8 / 14 (TtIndexer.topk_of, `valid_length = kv_len =
    ceil32((start + chunk) / 2)`), on the plain path while kv_len < INDEXER_BLOCK_SELECT_MIN (262144).
  - 5120 chunks from 0: the chunks ending at 133120 / 296960 / 460800 -> 66560 / 148480 / 230400 keys (130 / 290 /
    450 chunks). The first such chunk is chunk 25 (start 128000). The chunk ending at 66560 is 33280 keys = 65 chunks:
    a one-chunk later segment, not split. 8192 chunks at chunk-aligned starts give kv_len = 4096 n, never in the band.
  - Packed (packed_glued, `valid_length_tensor`, 256 rows a chip): a 2048 segment at history 131072 -> 66560.
- Case B: the two-level program's stage 2 (block_max_tensor, cutover 0, K' 512).
  - Code: two_level.hpp `stage2_chunks = max(2, ..)`, so whole rows have 2 stage-2 chunks when the search length is
    <= 32768. `split_stage2_chunks = max(4, ..)`, so split halves have 2 chunks each when it is <= 65536. Every
    two-level item runs `reduce_split_segmented_row`, first segment, split.
  - When: a packed call's chip whose own length is that short, while another lane took the block path (>= 196608
    keys, packed).
- Op shapes tested (derived, not captured from a run): rows 160 (5120 chunk) or 256 (packed 8192); width T = 522240
  (the 1M slot's capacity / ratio 2); keys past the valid length hold a stale 100.0.

| case | shape | call |
|---|---|---|
| A | 160 x 522240, valid_length 66560 / 148480 / 230400 | plain, scalar |
| A | 256 x 522240, valid_length_tensor 66560 | plain, packed |
| B | 256 x 522240, two-level, valid_length_tensor 30720 (whole rows 2 chunks) / 50000 (halves 2 chunks) / 4000 | two-level, packed |

## (ii) The hazard

In `topk_xl_split::math_row`, MATH waits only for the SFPU parts two or more steps back (`need = posted - 1` after a
busy step), so MATH runs step s while PACK's SFPU still runs step s - 1.

A K 512 row of two chunks keeps chunk 0 in tile 0 and chunk 1 in tile 1 (`chunk_tile`, :71-80). Both tiles are in
DEST bank 0 (bank 1 starts at tile 4). Every other row alternates banks.

Steps 9-13 of such a row interleave chunk 1's stages 0-2 (tile 1) with chunk 0's stages 5-6 (tile 0, the survivor).
So MATH transposes one tile of bank 0 while PACK sorts the other tile of the same bank. The tiles never overlap.

Upstream 40d443f5bed1 makes MATH wait for every posted PACK token on these rows: `need = posted` when K == 512 &&
num_chunks == 2. Our header was byte-identical to that commit's parent.

## (iii) Results

Each (shape, input) pair ran 51 calls one at a time, each read back before the next, then 32 calls queued back to
back with no host sync between them. Every chip's output was compared byte for byte with call 0's chip 0, and every
distinct output was checked against torch (values position by position, ties counted).

Inputs: rand (randn bf16), tied (16 levels, every row identical), flat (every valid key the same value, as in
upstream's identical-logits probe). Times are the sync wall a call of the 32 queued calls (rand input; launch
included; the op itself is device-bound at these sizes).

STEP 1 ran without the fix and STEP 2 with upstream's exact change. Each side ran in a fresh process; the runner's JIT
cache rebuilt the 3 top-k compute kernels after the edit (ELFs 16:41, the header changed at 16:40:39).

| | STEP 1 (no fix) | STEP 2 (fix) |
|---|---|---|
| tk2_calls_A / B | 996 / 747 | 996 / 747 |
| tk2_wrong_A / B | 0 / 0 | 0 / 0 |
| tk2_repeat_mismatches_A / B (of 31872 / 23904 chip outputs) | 0 / 0 | 0 / 0 |
| distinct outputs per (shape, input) | 1 | 1 |

| shape | us a call, no fix | us a call, fix |
|---|---|---|
| A 160 x 522240 v66560 | 261.1 | 260.5 |
| A 160 x 522240 v148480 | 571.5 | 571.6 |
| A 160 x 522240 v230400 | 854.1 | 854.2 |
| A 256 x 522240 vt66560 | 428.9 | 431.2 |
| B 256 two-level vt30720 | 141.4 | 141.9 |
| B 256 two-level vt50000 | 158.4 | 157.8 |
| B 256 two-level vt4000 | 131.3 | 131.7 |

- STEP 1 did NOT reproduce a wrong or non-deterministic result without the fix.
  - Checked: 1743 calls x 32 chips, three input kinds (including identical logits), both cases, one call at a time
    and back to back.
  - On this hardware and these shapes, MATH and PACK working on different tiles of one DEST bank showed no hazard.
- STEP 2: upstream's wait gives the same bytes and the same op time, within noise (+-0.5 %).
  - The serialized steps (9-13 of a 2-chunk segment) are a small part of a 130-450-chunk row and of a two-level
    call.
  - The fix is taken: it costs nothing measurable and removes an overlap whose safety rests on an unverified
    hardware property.

## STEP 3: model-level determinism at a position reaching case A

With the fix (header as committed in 1737d867d7d). `TW1_MODEL_DET=1 BRINGUP_BATCH_MAX_SEQ=133120
test_topk_k512_two_chunk.py::test_topk_k512_two_chunk_model`, through the resident runner (one load, 40 layers).
Resident log `resident/logs/20261222-180830.run0.log`.

- Run: one chunk at its position (OV-178), not a history built from 0.
  - Fresh state of 133120 positions; the real previous chunk at 122880, then the chunk at 128000 (5120, ending at
    133120); random ids (seed 0).
  - Then another prompt's pair (seed 1), then the first pair again on the same load.
  - Random ids, because the spec's prompt file has 56320 tokens, fewer than 133120. The reach depends on positions
    only.
- Reach, measured from the logged index top-k calls of one run (rows, score width, valid length):

| rows | width | valid length | calls a run | |
|---|---|---|---|---|
| 160 | 66560 | 64000 | 3 | chunk at 122880: 125 chunks, no 2-chunk segment |
| 160 | 66560 | 66560 | 3 | chunk at 128000: 130 chunks = 32 x 4 + 2, **case A** (layers 2 / 8 / 14) |
| 160 | 133120 | 128000 / 133120 | 5 / 5 | 250 / 260 chunks: not 32m + 2 |
| 160 | 16640 | 16000 / 16640 | 1 / 1 | 32 / 33 chunks: not 32m + 2 |

  - The width is the private state's capacity (66560); a served slot's is 522240. The valid length decides the
    chunk count, so the reach is the same.
- Result: run 0 vs run 2 byte for byte.
  - Both chunks' final hidden: max |diff| 0.0 / 0.0.
  - Every layer's served rows of [122880, 133120): 48 state tensors, max |diff| 0.0.
  - 0 bits differ.
  - Metrics: tk2_model_case_a_calls 3, determinism_max_abs_diff_tw1 0.0, determinism_elements_differ_tw1 0.
- 190 s for the three pairs, after a 116 s load.

NON-MODEL CHANGE: tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/experimental/ckernel_sfpu_topk_xl_split.h: upstream
40d443f5bed1's wait (+3/-5, byte-identical to that commit), owner-requested; upstream commit on branch
mvasilijevic/dsv41/dj-topk-tail-wait, not yet in main (results/NONMODEL_inventory.md).

## Gate (rev C, c10u02, with the fix)

`gate TW.1 --check`: PASS.
- Op unit: tk2_calls_A / B 996 / 747, tk2_wrong 0 / 0, tk2_repeat_mismatches 0 / 0 (the same as STEP 2 on rev B).
- Model determinism unit: determinism_max_abs_diff 0.0 (novel and code).
