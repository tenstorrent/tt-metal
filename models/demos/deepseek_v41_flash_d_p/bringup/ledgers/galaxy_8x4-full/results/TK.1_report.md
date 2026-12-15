# TK.1: main's two-level topk_large_indices narrowed for k <= 512; the PB.BM chain deleted

OWNER 2026-12-15: one mechanism, main's. Main's two-level top-k (#68623) gets a narrow selection for k <= 512 (512
blocks selected, the candidates sorted at K' 512, the chain's width) as a small delta on main's code in
ds41/topk_large_indices; at parity it becomes the default and the chain (block_gather + top-k + block_keys) goes.

Result: the narrow program is faster than the chain at every DS41 shape (op: -0.27 ms a call at 131k, -0.21 at 1M;
ids beyond ties 0). INDEXER_BLOCK_TOPK = two_level (its only value); the chain, `ttnn.bringup.ds41.block_gather` and
`ttnn.bringup.ds41.block_keys` are deleted. Gate: every unit's metrics pass; the gate FAILS only on F339's isolation
reach, a false positive on a docstring-only hunk (below).

## The delta (the upstream PR shape)

ds41/topk_large_indices, TK.1's change on top of IX.4's fork (git diff, code files):

| File | + | - | What |
|---|---:|---:|---|
| device/kernels/topk_large_indices_two_level.hpp | 29 | 12 | chunk_keys = TOPK_TWO_LEVEL_CHUNK_KEYS (kernel define, default 2048); `min_width_for` / `max_width_for` / `table_page_entries_for` / `table_page_bytes_for` / `staging_bytes_for`(K'); the stage-3 remap reads a K' 512 row (32 slices, rank order) slice for slice |
| device/topk_large_indices_program_factory.hpp | 12 | 3 | `selection_k(k, true)`: 512 for k <= 512, else 2048; the K' 512 width static_assert |
| device/topk_large_indices_program_factory.cpp | 23 | 9 (+ a clang-format wrap) | the define on the three kernels; table / staging CBs sized by K'; the scratch CB for every two-level program; `two_level_supported` by K' |
| device/topk_large_indices_device_operation.cpp | 2 | 2 | the validation message prints the K' width range |

Main's kernels otherwise unchanged: stage 2 (top-512 of the maxima, at most 32 chunks of 512) and stage 3 (the 16384
gathered candidates, 32 chunks) run on main's two-level reader / writer / compute schedule and the fork's K' 512 split
segmented body (IX.4 delta T1). Widths at K' 512: [16416, 524288] (DS41's 1M slot capacity at ratio 2, chunk 8192, is
524288: the top of the range). K' 2048 programs (k > 512) are unchanged (test_two_level_wide_unchanged).

## The fork vs main @ 05a10441d31 (through fork_op's mechanical rewrite; tests, README, CHANGELOG aside)

| File | IX.4 + / - | TK.1 + / - |
|---|---:|---:|
| device/kernels/compute.cpp | 24 / 8 | 24 / 8 |
| device/kernels/topk_segment_move.h (new) | 62 / 0 | 62 / 0 |
| device/kernels/topk_large_indices_two_level.hpp | 0 / 0 | 29 / 12 |
| device/topk_large_indices_program_factory.cpp | 16 / 14 | 35 / 19 |
| device/topk_large_indices_program_factory.hpp | 3 / 0 | 13 / 1 |
| device/topk_large_indices_device_operation.cpp | 9 / 8 | 11 / 10 |
| CMakeLists.txt | 1 / 0 | 1 / 0 |
| total | 115 / 30 | 175 / 50 |

Deltas: T1 K' 512 split segmented body; T2 SFPU_CONTROL reset (DS41-416); T3 `selection_k`: two-level for any k <= 2048,
NOW narrow for k <= 512 (TK.1, the upstream candidate: main's two-level path for k <= 512 at the chain's cost); T4 the
`ttnn::experimental` entry's full name (copy-only).

## Own ops removed

- `ttnn.bringup.ds41.block_gather` (ds41/block_gather: device op, kernels, nanobind, CMake, README / CHANGELOG, its
  tests/unit/test_block_select.py), `ttnn.bringup.ds41.block_keys` (ds41/block_keys, likewise): 35 files, -1835 lines;
  their registrations in ds41/namespace_nanobind.cpp; their INDEX.md entries.
- Model: the chain in TtIndexer.block_topk (now `block_topk(logits, t, keys_vl)`: one two-level call), the gathered-
  scores buffer (bsel_buffers / _bsel), the Setting value `chain` (INDEXER_BLOCK_TOPK = two_level only);
  packed_glued's call; tests/test_indexer_block_select.py's device gathers (now host reads); the IX.4 / MW.1 probe
  tests' block_topk keywords and sides.
- Not touched: the legacy native ttnn/cpp/ttnn/operations/block_gather and block_keys (not DS41's, F327); the glued
  derive's per-chip block counts (douts[GLUED_SEGS], the chain's input; a native derive section, now unused: a
  follow-up); gather_hide's TOPK_COVER_A / BSEL_TOPK_COVER_MS (measured on the chain: a re-tune candidate).

## Probe (F340)

### (a) Op level: tests/perf/test_mw1_probe.py, MW1_MODES=chain,two_level

One load, 8x4, the held model's plain TtIndexer (256 rows a chip, q chunk 128, qk_transposed + qk_lofi), random seeded
inputs, 1044480-token slot (capacity 524288 keys), sync wall a call, median of 7; both sides in one process through the
call-time INDEXER_BLOCK_TOPK snapshot, before the deletion. /scratch/dnijemcevic/tk1/op_probe.json.

| form, history (keys) | plain score | chain: score+maxima / block top-k / total | two_level narrow: score+maxima / block top-k / total | block top-k on - off | ids beyond ties chain / two_level |
|---|---|---|---|---|---|
| ring 131072 (69632) | 0.938 | 0.989 / 0.513 / 1.502 | 1.082 / 0.242 / 1.324 | -0.271 | 0 / 0 |
| single 131072 (69632) | 1.042 | 1.076 / 0.521 / 1.597 | 1.094 / 0.240 / 1.335 | -0.281 | 0 / 0 |
| 4x2k 131072 (69632) | 1.031 | 1.091 / 0.518 / 1.609 | 1.097 / 0.243 / 1.339 | -0.275 | 0 / 0 |
| ring 1024000 (516096) | 5.580 | 5.918 / 0.647 / 6.565 | 5.945 / 0.441 / 6.386 | -0.206 | 0 / 0 |
| single 1024000 (516096) | 5.464 | 5.842 / 0.649 / 6.491 | 5.795 / 0.439 / 6.234 | -0.211 | 0 / 0 |
| 4x2k 1024000 (516096) | 5.453 | 5.858 / 0.655 / 6.513 | 5.813 / 0.449 / 6.262 | -0.206 | 0 / 0 |

The candidate source's and the re-index layers' calls (code unchanged; their top-k takes no block_max_tensor): 1.90 /
9.00 ms and 1.29 / 6.97 ms a call (131k / 1M), as MW.1. The score with maxima is the same program on both sides (its
+-0.09 ms is noise). Maxima bytes equal on both sides. The ids differ from the chain's only at ties at the 512th value
(0 ids beyond ties vs the plain top-k on both sides), as IX.4 judged two_level.

Op test (tests/test_tk1_two_level_narrow.py, wrapping the fork's tests/unit/test_two_level_narrow.py, held mesh): 12 /
12 pass: 256 x 524288 at search lengths 522240 / 131072 / 65536 / 200001 (partial block) / full, 256 x 16416 (the
narrowest width), 240 rows (whole rows only), 50 rows (split pairs only), k 256, 1000 keys (sentinel tail), a
valid_length_tensor + bit-repeatability, and k 1024 (K' 2048, unchanged).

### (b) Model level: tests/perf/test_mw1_model_probe.py, MW1M_SIDES=chain,two_level

Layers 0-2 (layer 2 the first plain indexer; the block path at >= 196608 keys packed), the gate's packed env, one load,
both sides a round in random order, median of 6, sync wall / device end stamp ms a chunk.
/scratch/dnijemcevic/tk1/model_probe.json.

| cell | chain wall / device | two_level wall / device |
|---|---|---|
| steady 4x2k 1024000 | 25.30 / 24.95 | 25.05 / 24.69 |
| resumed 4x2k 1024000 | 24.25 / 23.86 | 24.08 / 23.68 |
| steady 1x8k 1024000 | 22.06 / 21.74 | 21.42 / 21.06 |
| resumed 1x8k 1024000 | 22.21 / 21.87 | 21.66 / 21.28 |
| steady 4x2k 131072 | 17.76 / 17.51 | 18.05 / 17.84 |
| resumed 4x2k 131072 | 17.70 / 17.50 | 17.47 / 17.24 |
| steady 1x8k 131072 | 15.95 / 15.72 | 16.04 / 15.76 |
| resumed 1x8k 131072 | 16.79 / 16.52 | 16.65 / 16.41 |

Summed: wall 162.02 -> 160.42 ms, device 159.66 -> 157.97. The 131k cells do not take the block path (65536 keys,
below the threshold): same programs, noise. 0 programs built after warm-up; layer 2 at 1M differs at score ties only.
Record: results/probes/TK.1.json (verdict pays).

## Ladder vs MW.1 (the gate's ladder, recorded metrics: results/MW.1.json -> results/TK.1.json; agentic_cc)

| cell | 51200 | 131072 | 262144 | 1024000 |
|---|---|---|---|---|
| 1x8k tok/s | 96832.2 -> 97176.7 | 95255.8 -> 95145.2 | 91428.6 -> 91326.6 | 78845.0 -> 79303.0 |
| 1x8k resumed ms | 84.5 -> 84.3 | 86.5 -> 86.4 | 91.2 -> 91.0 | 103.9 -> 102.6 |
| 1x8k device ms | 74.95 -> 74.65 | 77.77 -> 76.96 | 81.87 -> 81.38 | 92.95 -> 93.38 |
| 4x2k tok/s | 92356.3 -> 92565.0 | 92669.7 -> 93303.0 | 88180.8 -> 88275.9 | 75781.7 -> 76489.3 |
| 4x2k resumed ms | 86.1 -> 86.0 | 86.9 -> 87.1 | 92.4 -> 91.8 | 104.8 -> 105.0 |
| 4x2k device ms | 75.7 -> 75.51 | 78.03 -> 77.44 | 82.14 -> 84.17 | 96.77 -> 93.14 |
| 4x1792s tok/s | 92148.5 -> 92565.0 | 92565.0 -> 92985.2 | 87428.0 -> 87802.8 | 74744.5 -> 75294.1 |
| 4x1792s resumed ms | 89.2 -> 88.1 | 86.5 -> 88.5 | 91.0 -> 92.2 | 106.9 -> 106.7 |
| 4x1792s device ms | 76.32 -> 76.13 | 77.49 -> 77.31 | 81.77 -> 82.56 | 96.42 -> 94.81 |
| 8x1k tok/s | 90820.4 -> 90619.5 | 89334.8 -> 92879.8 | 87521.4 -> 87148.9 | 72239.9 -> 73339.3 |
| 8x1k resumed ms | 89.0 -> 90.5 | 89.8 -> 87.5 | 92.2 -> 92.1 | 112.0 -> 111.1 |
| 8x1k device ms | 77.98 -> 78.42 | 77.72 -> 77.73 | 81.56 -> 82.71 | 104.28 -> 99.64 |

Serving walls: steady 51200 97292 -> 96490, 1024000 80393 -> 80472 tok/s; resumed 51200 96575 -> 96459, 1024000 79448
-> 79763 tok/s.

At 1M, the 1x8k / packed cells: the `indexer_gather` section (block_gather, 0.88-0.91 ms a chunk) is gone and
`indexer_topk` 0.75 -> 0.63-0.64 ms (packed cells; 1x8k 6.59 -> 6.54 with its plain layers); tok/s +0.6..+1.5 % at
1M in every cell, device -1.6..-4.6 ms in the packed 1M cells (1x8k +0.4); the removed sections account for
~1.0 ms a 1M chunk, the rest is the cross-load noise (MW.1: +-2-3 ms device). Below the block path's threshold
(51200-262144) the programs are the same: walls and device within the cross-load noise, both signs.

## Gate

`gate TK.1 --check` (one run, after the last edit and the commit hooks): every unit ran and every metric is within its
limit: determinism 0.0; test_chunk8192_reference, fast tier, deep sweep, served isolation, IX.4 block-top-k isolation
(26 segments, outputs / served / acks / bystanders 0), skip positions, no_rebuild (0 builds after warm-up), the four
ladder rungs. FAIL only on the isolation reach (F339): `tt/indexer.py:block_topk_mode (line 244) not reached`.

That hunk is a docstring-only edit (the function's one-line docstring, "chain (the default) / two_level" -> "two_level"):
core/isolation.judge skips docstring hunks by the new side's docstring map but checks the deleted lines with
`_text_only(gone, set())` (no docstring map for the old side), so the old docstring line counts as code. The function
itself is no longer called by the model (TK.1 removed the chain; INDEXER_BLOCK_TOPK has one value); it stays only
because the frozen gate test test_ix4_block_topk_isolation monkeypatches it (`monkeypatch.setattr(IX,
"block_topk_mode", ...)`, raising when absent). No code was changed or reverted to get around the check (F348): the
overseer is asked for a waiver (`tests.isolation_waivers: TK.1: tt/indexer.py:block_topk_mode`, why: docstring-only
hunk, F339 false positive) or a framework fix (the deleted side's docstring lines). The one note: block_topk's
BSEL_CHECK branch (a test hook) is not run by the isolation tests.

## Non-model changes

None (results/NONMODEL_inventory.md: INDEX.md docs lines only).
