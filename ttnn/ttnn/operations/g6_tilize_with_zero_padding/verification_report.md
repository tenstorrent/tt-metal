# Verification Report: g6_tilize_with_zero_padding

Verifier pass on Phase 0 (commit a6c587fbcef). Blackhole p150, 110-core compute grid.

## Code Review

Overall the implementation follows `op_design.md` closely. It runs one `ttnn.generic_op` dispatch, regime R-grid, CBs in UInt16, zero rows written in L1 and a descriptor cache. Findings:

| # | Finding | Action |
|---|---|---|
| 1 | The descriptor cache key (BB-07) left out `layout` and `memory_config`. The program depends on them: the output takes the input's memory config, and the TensorAccessor CT args come from the buffers. Today `validate()` pins both, so no wrong replay is reachable. But a later change that widens what `validate()` accepts would replay a stale program. | **Fixed**: the key now also holds `input_tensor.layout` and `input_tensor.memory_config()`. |
| 2 | The prompt's MUST rules: one program; zeros written by the op's own kernels (`async_write_zeros` into the reserved slot, no dependence on prior content); bit-exact (UInt16 CB view); no host transform; kernels written for this op; no read past row H−1 (`live` rows only); every NoC transaction finished at exit (writer `noc_async_write_barrier`, reader barriers before push). | All confirmed. No violation. |
| 3 | Kernel hygiene: `void kernel_main()`, `api/dataflow/...` includes, `TensorAccessor` (not `InterleavedAddrGen`). | OK. |
| 4 | CB sync. Reader pushes `tile_rows*bw` per unit. Compute waits `bw` per tilize block, `num_tile_rows` blocks in total, so the sums match. Compute pushes `bw` per block; the writer waits `tile_rows*bw` per unit, and the sums match again. Capacity is `DEPTH*BLOCK_TILE_ROWS*bw`, at least one push quantum. | OK. Push and wait quanta differ only when `BLOCK_TILE_ROWS>1`. The implementer verified this with the knob tests. |
| 5 | Helper usage: compute uses `compute_kernel_lib::tilize<bw, in, out>(num_tile_rows)` once per kernel, with init/uninit once. Reader and writer are custom thin block ops. The design's rejection of `read_sticks_for_tilize` holds: it has no hook between reserve and push for the zero fill. There is no kernel_lib tile writer. | OK. No raw compute API to replace. No multicast or semaphore in the op. |
| 6 | Blocking-model fidelity. `BLOCK_TILE_ROWS`, `MIN_BLOCK_WIDTH_TILES`, `FORCE_NUM_COL_BLOCKS`, `IN/OUT_DEPTH_BLOCKS` and `ROW_WISE` are each defined once, in the descriptor module. `block_width_tiles` is derived once in `plan()`, then passed as a CT arg to all three kernels. CB page counts, `chunk_bytes` and the compute RT count all come from those values. No CB is sized to a whole-op dimension. | OK (DRY holds). In the reader, `tile_height = 32` is the tile format, not a knob. The host asserts `chunk_bytes*32 == bw*tile_bytes`. |
| 7 | Expression (block schedule). Per unit, the reader does one reserve, `live` back-to-back reads, one read barrier, one zero barrier (tail only) and one push. The writer does one wait, `bw` whole-tile writes, one flush and one pop. Compute does one tilize_block per block. There is no per-tile handshake on any kernel. | OK. |
| 8 | Half-turned split. On the golden shapes every core owns exactly one unit, which is 1 tile row × `bw` (8/4/2) tiles, so the block is the whole per-core assignment. On multi-image shapes outside the corpus, a core would walk several 1-tile-row units. Each unit is still a ≥ min(Wt,4)-tile whole-tile block, and `BLOCK_TILE_ROWS` stays a live knob, verified at 1/2/3. | Not a defect. `BLOCK_TILE_ROWS` is listed as a co-tune lever in Refinement 1. |
| 9 | Performance conformance (fills the machine). c1 runs on 64 cores (cost-function choice, k=2), c2 on 8, c3 on 2. Reads are on NoC0 and writes on NoC1, with `row_wise=True`. Both dataflow halves are batched. | Conforms to the design. The remaining headroom is per-core serialization (see Recommendations / Refinement 1). |

Nothing was deferred for architectural reasons.

## Registry Conformance

- `INPUT_TAGGERS = {"alignment": tag_alignment}` with signature `(inputs, axes)`. It returns `w_non_aligned` / `h_non_aligned` / `tile_aligned` per the spec.
- `SUPPORTED = {dtype: [bfloat16], layout: [ROW_MAJOR], alignment: ["h_non_aligned"]}`. This **equals TARGET** and is not narrower than the Phase 0 list.
- `EXCLUSIONS = []`.
- `validate()` runs structural checks first (ValueError for not-on-device, rank ≠ 4, not DRAM-interleaved), then SUPPORTED per axis (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). It is the first line of the entry point.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fix was needed: there was no XPASS evidence and TARGET is already met.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. This is correct. TARGET holds one value per axis, so no cross-tensor or structural coupling exists. The canonical bf8b+ROW_MAJOR entry does not apply because bfloat8_b is not in TARGET. This is not a norm-like op, so it has no weight canonicalization.

## L1 Ledger Audit

- **Ledger currency**: 2 CBs declared (`cb_rows_in` idx 0, `cb_tiles_out` idx 16), and both have rows. The size expressions `DEPTH * BLOCK_TILE_ROWS * bw * 2048 B` match `_build()` exactly. The measured `device_l1_peak_bytes` agrees: 65536 / 32768 / 16384 B for c1/c2/c3. The 1460224 B seen on the two `stale_buffers` loose cases is the harness's own L1 fill tensors, not the op.
- **Capacity vs live set**: each CB holds 2 blocks against a live set of 1 block, for double buffering (stated). On the golden shapes each core owns one unit, so the second block is unused there (op_design lamp L3). This is the subject of Refinement 1, which restructures these buffers. Folded there, not filed separately. There is no under-capacity: `width_tile` and the two in-tile axes are spanned with capacity that scales, and `tile_row` streams.
- **Page format vs DEST**: UInt16 pages with `fp32_dest_acc_en = False`. 16-bit matches. UInt16 is chosen for bit-exactness.
- **Disjoint lifetime**: none. Both CBs are concurrent for the whole kernel, and the justification is recorded (tilize can't run in place).
- **Bounds / closed form**: `L1 = 2048·BLOCK_TILE_ROWS·bw·(IN+OUT depth)`. `bw ≤ Wt ≤ 16` on the corpus, so worst case is 131072 B, far below 1347776 B (BB-05). Closed form holds.
- **Data-movement budget**: input crosses DRAM 1×, output 1×, zeros 0× (generated in L1), with no cross-core traffic. This is consistent with the code. The cheapest-traffic split is implemented: every split moves the same bytes.
- **Block-size defaults**: interleaved means spreading across the grid, then taking the coarsest block. The cost function ties k=2 against k=4 and picks the coarser block. The implementer measured this choice: k=1 7009 ns, k=2 6932 ns, k=4 10735 ns.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_tilize_with_zero_padding/test_g6_tilize_with_zero_padding_precision_baseline.py`, randn input, whole output including padding:

| Shape | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | got/true ratio (median, p5–p95) | Bit mismatches / max ULP |
|-------|-----|-------------|--------------|------------------|-------------------------------|--------------------------|
| (1,1,1000,512) | 1.000000 | 0 | 0 | 0 | 1.0, 1.0–1.0 | 0 / 0 |
| (1,1,100,256) | 1.000000 | 0 | 0 | 0 | 1.0, 1.0–1.0 | 0 / 0 |
| (1,1,33,64) | 1.000000 | 0 | 0 | 0 | 1.0, 1.0–1.0 | 0 / 0 |

Special-bit, negative-zero and stale-buffer inputs are covered bit-exactly by the acceptance tests and the golden loose cases, and all pass.

**Assessment**: bit-exact everywhere.
**Recommended tolerances**: exact (int16 bit comparison of the whole output). The PCC/RMS tables do not grade this op.

## Verifier CLI Summary

`verifier_results/verifier_report.json` (copy of `<results_dir>/verifier_report.json`):

- supported_pass: 8 (3 INPUTS + 5 LOOSE_CASES)
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 2 (`test_regression.py`: repeat-call bit-identical, alternate shapes in one session). Both pass.

Acceptance + knob + precision tests: 31/31 pass.

## Device performance (real-time profiler, 30-run median, this board)

| Case | Tiles | g6 op | stock `ttnn.tilize_with_zero_padding` | op/stock | cores (op / stock) |
|---|---|---|---|---|---|
| c1 (1,1,1000,512), perf-flagged | 512 | 7310 ns (min 6979) | 16877 ns | 0.43 | 64 / 32 |
| c2 (1,1,100,256) | 32 | 2528 ns | 10173 ns | 0.25 | 8 / 4 |
| c3 (1,1,33,64) | 4 | 2185 ns | 3491 ns | 0.63 | 2 / 2 |

The op is faster than the incumbent on every case. c1 moves 2 072 576 B through DRAM. At the p150's nominal ~512 GB/s that is ≈ 4.05 µs, so the op is at ≈ 1.8× the nominal bound. The lead's goal is ≤ 1.35× the hardware bound, which leaves headroom on c1. Only c1 is measurable under `perf_rules.txt` (> 32 tiles). c2 and c3 only have to pass the golden suite.

## TARGET − SUPPORTED

Empty. Every TARGET axis value (`dtype=bfloat16`, `layout=ROW_MAJOR`, `alignment=h_non_aligned`) is in SUPPORTED. `tile_aligned` and `w_non_aligned` are tagger values outside TARGET, and the spec refuses them on purpose ("no refinement toward those values is planned"). That omission is documented here, not queued. The queue is therefore made up entirely of perf refinements (§ cadence: generality is exhausted).

## Recommendations

- **Per-core serialization is the c1 bottleneck, not bandwidth.** The implementer's k=4 measurement is the evidence: 18 of 110 cores own 2 units, and the kernel goes from 6.9 to 10.7 µs. A second 4-tile unit costs ~3.8 µs, far more than its bytes. Read → tilize → write run back to back on every core, and the depth-2 CBs buy nothing at one unit per core. Refinement 1 targets this.
- After Refinement 1, re-check headroom (`/perf-ceiling-dm`) before starting Refinement 2. If c1 is within ~1.35× of the measured DRAM bound, close Refinement 2 as a no-op.
- Host overhead per call (descriptor cache hit + address patch) is not part of the device-ns metric. No action needed.
- No L1 pressure concern: the worst legal knob setting is 128 KB/core.
