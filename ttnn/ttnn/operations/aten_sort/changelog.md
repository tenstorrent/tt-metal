# Changelog: aten_sort

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier): a stable
  bitonic sort of canonical `(key, position)` pairs in 32-bit DEST, one program per call, tile rows across the grid
  (`slab_sort` for lines ≤ 2 tiles, `resident_sort` for 3–64 tiles). Implementer details below.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE], mode=[sort], order=[ascending, descending],
  dim_kind=[last], alignment=[tile_aligned, non_aligned], row_length=[short] (descending and non_aligned built by the
  implementer, promoted into SUPPORTED by the verifier on golden + stress evidence).
- **Accuracy achieved**: exact — PCC=1.0, max_abs_err=0, mean_abs_err=0, relative rms_err=0, 0 ULP, 0 index / bit
  mismatches (measured on 5 shapes via `test_aten_sort_precision_baseline.py`: 64×64, 64×256, 3×2×32×512, 64×2048,
  3×1000 descending).
- **Golden suite at Phase 0**: 15 / 51 cells passing per `verifier_report.json` (15 supported_pass, 35
  xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode). The remaining item, the contract test, passes
  under `run_safe_pytest.sh` but fails under `eval_test_runner.sh` only through the harness's L1 capture
  (`no_axes_found`; see verification_report.md).
- **Issues encountered (verifier)**: SUPPORTED under-claimed descending / non_aligned (promoted); `SLAB_TILES`
  duplicated host + 3 kernels (now a host-sourced compile-time arg with a compute `static_assert`); a second
  short-line literal (`MAX_SHORT_LINE_TILES`) replaced by a budget-derived assertion; L1 ledger `n` bound
  (`2^29`) and stale sharing text fixed; perf bench env var typo fixed.
- **Tests added**: `test_aten_sort.py` (acceptance, planner), `test_aten_sort_debug.py`, `test_aten_sort_perf.py`
  (implementer), `test_aten_sort_order_alignment.py`, `test_aten_sort_precision_baseline.py` (verifier) — 73 / 73
  pass under `--dev`.
- **Refinement queue**: `op_requirements.md` — topk, long sort, perf (MoE routing), long topk, dims, perf (HF top-k),
  dtypes, perf (HF top-p).

## Phase 0 (ttnn-implementer)

SUPPORTED: float32, TILE, mode sort, order ascending, dim_kind last, alignment tile_aligned, row_length short.
Acceptance 14/14 (dev + production); golden Phase 0 gate 7/7 (3 cells, special_values, ties, padding rows_only,
invalid_call); every other golden item xfails (UnsupportedAxisValue).

Built as designed: tile rows across the grid (`split_work_to_cores`, row_wise), `slab_sort` (one DEST residency
per tile row) and `resident_sort` (keys_block → aliased ping-pong work area → network_block → emit_block),
`block_tile_rows` from `WORK_L1_BUDGET_BYTES`, one `generic_op` dispatch, every shape/order knob a CT arg.

### Deviations from op_design.md (all inside block operations; topology / algorithm / split unchanged)

| Where | Design | Implemented | Why |
|---|---|---|---|
| Key Risk #2 closing move | `RAW_VALUES` flag in the shared topk LLK | op-local normal-float key encoding (`kernels/aten_sort_common.h`): `key = sign \| ((mag >> 1) + 0x00800000)`, the dropped bit as tie bit 30 of the INT32 position word; NaN / sentinel keys are normal floats | measured: the network's DEFAULT value load/store flushes subnormal words (0x1 → 0, 0x80000001 → 0x80000000); the encoding keeps every key normal with an exact inverse and touches no shared LLK |
| positions | `generate_index_tile` per x tile into a streamed `cb_pos_tiles` | one resident column-index tile (`cb_pos_base`), `32 t` added in canonicalize | positions depend on `t` alone; −1024 reader stores per x tile |
| network cross-slab step | `topk_merge(0, 0, 32)` | `cross_merge_face` (aten_sort_sfpu.h): the LLK's own stable comparator with TTI (immediate) loads/stores | `topk_merge` encodes loads/stores at run time: RISC-issue bound (~40 cycles per vector compare-exchange) |
| writer nan_patch | scan every valid value word | one edge word per row, walk inward from a NaN edge | NaNs are the largest key: a contiguous run at the line's end (start when descending) |
| `cb_nan_fetch` | 16 × 64 B | 17 × 64 B | one spare slot to align the base to 64 B |
| unpack-to-DEST tag | UnpackToDestFp32 on Int32 CBs | not set | the host always unpacks Int32 raw to DEST (`get_unpack_dst_formats`) |

### Performance (Blackhole p150b, DEVICE KERNEL DURATION, one call, `test_aten_sort_perf.py`)

| shape | regime / cores | initial | final |
|---|---|---|---|
| 64×64 | slab, 2 | 40.6 µs | 16.8 µs |
| 4096×64 | slab, 110 | 66.7 µs | 29.8 µs |
| 1024×128 | 4 tiles, 32 | 98.8 µs | 39.5 µs |
| 64×256 | 8 tiles, 2 | 195.3 µs | 83.2 µs |
| 3×2×32×512 | 16 tiles, 6 | 360.5 µs | 200.7 µs |
| 1×2048 (golden sort_one_row) | 64 tiles, 1 | 1291 µs | 1173 µs |
| 64×2048 (golden sort_2048) | 64 tiles, 2 | 1823 µs | 1173 µs |
| 4096×2048 | 64 tiles, 110 | 3598 µs | 2399 µs |

Levers, in order: writer edge-scan nan_patch (writer-bound emit: −29..−54%), resident position base tile (slab
path −10..−17%), immediate-addressed cross merge (−6% on 64-tile lines), lean canonicalize/restore (−3..−8%).

### Findings (what still binds)

- Compute-bound on the stable network. Per 64-tile tile row (math cycles): keys 431K, cross passes 510K, in-slab
  passes 469K, emit 232K. Per slab: local sort 64 ≈ 9.2K, in-slab merge ≈ 3.4K, transposes ≈ 150 each, copy of 4
  tiles ≈ 580.
- Every slab-op pays ~500 cycles of unpack-to-DEST handshakes + packs that cannot overlap the SFPU
  (`math_unpack_to_dest_math_ready` waits for SFPU idle): ~20% of compute over the 672 slab-ops of a 64-tile row
  (ablation: cross pass 34.0K with the merge, 16.0K with the merge payload stubbed).
- Transposing only the key tiles (row-index position tile, canonicalize after a raw-word transpose) measured within
  noise: not a lever (raw words did survive `transpose_dest` bit-exactly — test_random_bit_patterns).
- Occupancy is the dominant remaining lever for few-tile-row shapes (64×2048 uses 2 of 110 cores, 1×2048 one):
  that is the design's deferred `line_split_short` / `long_line_*` regimes, outside Phase 0.

## Refinement 1 — mode topk on short lines
- Date: 2026-12-04
- What was done: `"topk"` added to `SUPPORTED["mode"]` across every supported cell (float32, largest True / False,
  tile_aligned and non_aligned, short lines along the last dim), any `1 ≤ k ≤ n`, `sorted=False` accepted (it takes
  the sorted program: a sorted answer is valid, so no separate compile). One `generic_op` per call; `k` is a
  compile-time arg (`OUT_N`), the tile-row split over the whole grid is Phase 0's, unchanged. Regimes (op_design.md):
  - `topk_tournament` (k ≤ 64, 4–64 padded tiles): `keys_block` (unchanged), then per level `D = 1, 2, 4, …`
    `tournament_cross_pass` (slab pairs `(s, s + D)`, tile-for-tile `cross_merge`; only the winner — slot 0 for the
    k largest, slot 1 for the k smallest — is packed, in place into the lower slab of the aliased work area) and
    `tournament_merge_pass` (in-slab merge of every winner, direction alternating with its next partner; the last
    level's merge is `emit_block`'s). Not a full sort plus a slice.
  - `slab_sort` (2-tile lines) unchanged but for the emitted tiles; `topk_via_sort` (k > 64) = `resident_sort` with
    `emit_block` limited to the first `ceil(ceil(k/32)/2)` slabs.
  - Emit: only the output tiles of each slab are packed (`pack_output_slab`; the CB quantum stays `SLAB_TILES`);
    columns `[k mod 32, 32)` of the last output tile are zeroed in DEST after restore by an op-local SFPU transform
    (`zero_columns_tile`, lane column from `vConstTileId`; compiled out for sort and for k a multiple of 32), so the
    writer does no CPU fill.
  - Writer: output pages `g · out_line_tiles + t`, x pages (nan_patch fetch) `g · tensor_line_tiles + …`; the NaN edge
    scan starts at the last *output* column (`(k − 1) mod 32` on the last tile).
  - Reused: keys_block, pass_begin / pass_end and the aliased ping-pong work area, cross_merge, in_slab_merge,
    emit_block, slab_sort, nan_patch, padding-row zeroing. Added: the two tournament passes, `zero_columns_tile`,
    the `OUT_N` / `IS_TOPK` compile-time args, host regime selection (`sort_geometry(shape, d, k)`). No CB added.
- Accuracy achieved: exact — every value has x's bits at its own index, the values in order equal `torch.topk`'s
  (NaN == NaN, −0.0 == +0.0), indices unique and in range, both outputs' padding zero, on shapes [(128, 8) k=2,
  (2, 33) k=33, (64, 64) k=40 ×2, (1, 128) k=8, (1024, 128) k=8, (64, 256) k=1/8, (64, 1024) k=16, (8, 512)
  k=32/33/50/64, (3, 1000) k=20, (2, 50, 96) k=5, (2, 2048) k=64, (4, 2048) k=1000, (3, 300) k=100] plus special
  values (NaN runs both ways, ±0, subnormals) and ties (PCC=1.0, relative RMS=0).
- Golden test progress: 26 / 51 passing (Phase 0's 15 + `moe_routing_128`, `moe_routing_1024`, `moe_routing_decode`,
  `knn_16`, `deepseek_routing`, `topk_large_k`, `mixtral_routing`, `test_special_values[float32-topk-largest]`,
  `[float32-topk-smallest]`, `test_ties[float32-topk-largest]`, `test_padding_never_sorted_in[topk_all_33]`); the
  other topk cells (bfloat16 / int32 / long / other dims) still xfail-strict on their other axes.
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one call, `test_aten_sort_perf.py`):

  | shape | regime / cores | topk | sort of the same shape |
  |---|---|---|---|
  | 1024×128, k=8 (golden moe_routing_1024) | tournament 1 level, 32 | 31.3 µs | 39.5 µs |
  | 64×256, k=8 (deepseek_routing) | tournament 2 levels, 2 | 58.4 µs | 83.2 µs |
  | 64×1024, k=16 smallest (knn_16) | tournament 4 levels, 2 | 221.2 µs | — |
  | 4096×2048, k=8 | tournament 5 levels, 110 | 877.2 µs | 2393.8 µs |
  | 4×2048, k=1000 (topk_large_k) | via sort, 1 | 1100.6 µs | 1173 µs |

  Sort paths unchanged (same run): 16.8 / 29.7 / 39.5 / 83.2 / 200.6 / 1173.7 / 1172.9 / 2393.8 µs against Phase 0's
  16.8 / 29.8 / 39.5 / 83.2 / 200.7 / 1173 / 1173 / 2399 µs.
- Findings (for Refinement 3): `moe_routing_1024` is dominated by `keys_block` (two 64-element stable local sorts per
  tile row, ≈ 9.2K math cycles each) on 32 of 110 cores; the tournament itself is 2 cross residencies + 1 merge. The
  key encoding's tie bit (the halving's dropped bit rides the position word) makes the comparator-stable network
  necessary for correct *values* even though topk's tie order is free: an unstable keys-only network would tie 1.0
  with 1.0 + 1 ULP. Levers left for Refinement 3: the `line_split_short` slab split across cores, SyncFull DEST
  (8 tiles: a whole tournament step per residency), a cheaper local selection than a full 64-sort.
- Issues encountered: two compile-only failures (`static_assert` inside a discarded `if constexpr` branch of a
  non-template function is still evaluated: moved to namespace scope / relaxed). `scripts/run_safe_pytest.sh` in this
  checkout has no `--no-py-zones` flag (profiled with plain `--profile`).
- Tests added: `test_aten_sort_topk.py` (27 cases: the three regimes both directions, special values, ties,
  `sorted=False`, program-cache hit); `test_aten_sort_perf.py::test_perf_topk` (5 topk shapes).

## Refinement 2 — Long lines, sort: `long_line_sort` (line split across cores + splitter exchange)
- Date: 2026-12-04
- What was done: `"long"` added to `SUPPORTED["row_length"]` for mode sort (float32, both orders, both alignments, last
  dim); `EXCLUSIONS = [{"row_length": "long", "mode": "topk"}]` (long topk is Refinement 4). One `generic_op` per call.
  A line is split over a group of `G` consecutive cores (`G = clamp(ceil(line_tiles / 40), 2, grid)`; several groups run
  side by side, lines round-robin over groups in rounds). Topology (op_design.md, "long_line_sort as built"):
  1. reader: each core's contiguous slice of source tiles, valid row only (two 64-B face rows per tile), packed densely
     (32 source rows per dense tile); compute canonicalizes with lane-computed line positions.
  2. compute `block_sort`: the slice sorted as ONE sequence — the column network, then 5 cross-column merge levels
     (transposed tiles + one single-phase LLK call each; the in-column merge with lanes of the opposite direction reversed
     by an order-reversing transform). This realizes the design's `merge_columns_block` gap without an LLK change.
  3. regular samples (32 per core, staggered by rank) → coordinator (unicast + semaphore) → its compute sorts them →
     splitters multicast with the multicast helper (`ttnn.Mcast` host, `McastArgs` sender / receiver).
  4. galloping lower bound of every splitter → count row → coordinator table (unicast + semaphore) → table multicast.
  5. bucket pulls (NoC reads from every core's run, 16-B granules) behind `g_b mod 32` low sentinels; compute sorts the
     bucket (runtime block size `T_C` via `cb_ctrl`) and restores it.
  6. writer: zero rows of every partial tile row written first (in the sort's shadow); the right neighbour's lead (< 32
     ranks) pushed into its inbox (+ semaphore), own lead merged from the left; nan_patch; whole 32-element chunks (two
     64-B face rows per page per tensor).
  - Reused: Phase 0's canonical key encoding (factored `canonical_pair`), restore, the column network passes
    (`cross_slab_pass` / `in_slab_pass` / `network_block`, now taking a `Geometry`), `cross_merge`, `in_slab_merge`,
    `transpose_slab`, the aliased ping-pong work area, `NanPatcher` + padding-row zeroing (moved to
    `aten_sort_dataflow_common.h`, shared by both writers). Added: `aten_sort_long_reader.cpp` / `aten_sort_long_writer.cpp`
    (the exchange protocol and the chunk writer share nothing structural with the tile-row reader / writer),
    `canonicalize_dense_slab`, `reverse_lanes_slab`, the long-path block sort in the shared compute kernel (`IS_LONG`).
  - Kernel text: the long build runs three block sorts per round and must fit the 70 KB kernel-config ring with its two
    dataflow kernels; its slab copies / packs / network calls are single out-of-line instances (`IS_LONG` only — the short
    regimes keep their inline code). 99-110-core builds fit under `--dev` (~61 KB).
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (indices equal torch.sort(stable=True)'s, values bit-identical, both
  outputs' padding zero) on shapes [(1, 151936) HF top-p input, (8, 4096) special values, (4, 8192) ties, (8, 4096) both
  orders, (2, 5000) descending non_aligned, (9000,) rank 1 non_aligned, (4, 8192) ties, forced long path on (1, 2048) /
  (3, 1000) / (40, 300) multi-round / (2, 8192) 4-tile dense blocks, both orders].
- Golden test progress: 29 / 51 (Refinement 1's 26 + `hf_topp`, `test_special_values[float32-sort-long]`,
  `test_ties[float32-sort-long]`); the other long cells xfail on their dtype (`llama_topk_50`, `expert_argsort_long`,
  `gpt2_sort_desc`) or on the EXCLUSIONS entry (`hf_topk`).
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one call, `test_aten_sort_perf.py::test_perf_long`, random
  logits): (1, 151936) 360.9 µs on 110 cores; (8, 4096) 133.7 µs (32 cores); (4, 8192) 140.5 µs (28); (1, 50257)
  169.3 µs (40); (64, 4096) 383.1 µs (108 cores, 3 rounds). Short paths unchanged (same run: 16.8 / 29.8 / 39.5 / 83.3 /
  201.1 / 1181.0 / 1181.0 / 2403.0 µs sort, 31.2 / 220.9 / 1109.4 / 58.3 / 876.5 µs topk; Refinement 1: 16.8 / 29.7 / 39.5
  / 83.2 / 200.6 / 1173.7 / 1172.9 / 2393.8 and 31.3 / 221.2 / 1100.6 / 58.4 / 877.2 — within 0.8 %).
- Findings (for Refinement 8, measured with reader zones on the HF shape): valid-row reads 28 µs, phase A sort 38 µs, the
  coordinator's 4-tile sample sort + splitter multicast 112 µs (the serial stage: 110 × 32 samples need a 4-tile block),
  splitter search 27 µs (galloping; binary was ~40), table 3 µs, bucket pulls 35 µs (~600 NoC reads of 16-64 B), phase C
  sort 38 µs at 2 tiles. A few buckets per call exceed 2048 slots (sampling spread + granule padding) and sort 4 tiles
  (~95 µs): those cores set the max (361 vs median 293 µs). Levers measured: staggered samples (all cores sampled the same
  32 quantiles: buckets up to 8 tiles, 499 → 365 µs); an in-place RISC compaction of the granule padding cost 27 µs on every
  reader and still left a 4-tile bucket (reverted: 365 → 405 µs). Next levers: a cheaper sample sort (fewer samples with a
  chained lead for tiny buckets, or pre-sorted sample columns), flat run layout (pack_untilize) to halve the pull reads, the
  grid lamp for the small lines.
- Issues encountered: (1) kernel text over the config ring (100 KB) — the topk network LLK inlined at every call site;
  fixed with single out-of-line instances on the long build. (2) An out-of-line `transpose_slab` broke the short resident
  network (transpose_dest pairs an unpack-thread srcB dummy-valid with each math transpose); kept inline. (3) Lines past
  ~225K elements raise ValueError (L1 budget; the regular-sampling worst-case bucket grows with `G / LONG_SAMPLES`) — the
  golden suite's longest line is 151936.
- Tests added: `test_aten_sort_long.py` (17: forced long path on short lines — groups of 2..32, multi-round, 4-tile dense
  blocks, ties — and native long lines both orders, non_aligned, rank 1, ties, the HF top-p input);
  `test_aten_sort_llk_probe.py` (10: the single-phase LLK direction facts the cross-column merge relies on);
  `test_aten_sort_perf.py::test_perf_long` (5 long shapes).

## Refinement 3 — Speed up the perf-flagged MoE routing top-8
- Date: 2026-12-04
- What was done: new regime `topk_select` for every topk with `k ≤ 8` on a short last-dim line (no SUPPORTED change).
  One SyncFull DEST residency (8 × 32-bit tiles) per tile row; the line passes through DEST tiles 0..3 in chunks of
  `min(4, tensor_line_tiles)` x tiles (raw unpack-to-DEST copy + `transpose_dest`), and a new in-register top-8 network
  (`aten_sort_sfpu.h`, `select_chunk` / `select_finish`) merges every 16-row group of every line into a running top 8
  ("acc") kept in DEST tiles 4..5 across chunks; after the last chunk the rows ≥ k are zeroed, tiles 4/5 transposed back
  and packed. The lever is the network itself, as the refinement named it: topk's tie order is free, so the plain
  unstable `SFPSWAP` network runs on **raw x words** loaded as INT32 (sign-and-magnitude order = float order once
  negative NaNs are folded up — measured exact on NaN of both signs and any payload, ±inf, ±0, subnormals); no
  canonical key encoding, no stable comparator (6 instr → 1), no position tiles (positions generated in registers), no
  work area, no restore. Per group: canonicalize (4 instr / vector) + positions with index tracking off (TEN-2932: no ALU
  writes to LREG4..7 while tracking is on), the LLK's unstable phases 0..2 (two 8-runs; elided transpose pair and the
  swap + unconditional swap), half-cleaner + bitonic rebuild (the group's top 8, increasing), half-cleaner + rebuild
  against acc (decreasing). Groups are unrolled at compile time (every DEST address a TTI immediate, one base per
  bundle); groups wholly past the line are skipped. Ascending (largest=False) negates every key's sign (NaN first made
  canonical, so the 0xFFFFFFFF sentinel stays strictly smallest) and flips the selected signs back. Writer: `nan_patch`
  refetches any NaN word (not only CANON_NAN): a negative NaN leaves the network sign-cleared.
  - Reused: the reader (push quantum now a CT arg: a slab, or select's chunk; the position base tile optional), the
    writer unchanged but for the NaN test (SLAB_TILES quantum, page 0 packed as `pack_output_slab`), the LLK's unstable
    phase bodies' structure, the tile-row split over the grid. Added: `topk_select` / `select_chunk` (compute),
    `sel::` network + `select_chunk` / `select_finish` (SFPU), `select_chunk_tiles()` + `SELECT_RUN` /
    `SELECT_CHUNK_TILES` / `IN_DEPTH_CHUNKS` (host), compute CT args 32 (`TOPK_SELECT`) and 33 (chunk tiles).
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (every value x's bits at its index, values equal torch.topk's,
  indices unique and in range, both outputs' padding zero) on shapes [(1024,128) k=8 both directions, (128,128),
  (1,128), (128,8) k=2, (64,64), (64,32) k=3, (3,100) k=5, (2,50,70) k=7, (5000,128) k=1, (40,96) k=4, (33,128) k=6,
  (64,256) k=8 / k=1, (5,300), (2,50,520) k=3, (3,1000) k=7, (4,2048) k=8] plus special values (n = 128, 100, 32, 520,
  both directions) and ties (both directions).
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one call; SOL = the 1.5–1.8 µs data-movement floor of the
  task, target ≤ 10 µs):

  | shape | regime / cores | before | after |
  |---|---|---|---|
  | **(1024,128) k=8 (moe_routing_1024)** | select, 32 | 31.38 µs | **6.50–6.62 µs** (4.8×; gap to SOL ≈ 4.8 µs) |
  | (64,256) k=8 (deepseek_routing) | select (2 chunks), 2 | 58.3 µs | 8.5 µs |
  | (4096,2048) k=8 | select (16 chunks), 110 | 876.5 µs | 145.6 µs |
  | (64,1024) k=16 smallest (knn_16) | tournament, 2 | 220.9 µs | 221.0 µs (unchanged path) |
  | (4,2048) k=1000 | via sort, 1 | 1109.4 µs | 1109.7 µs (unchanged path) |

  Sort paths (same run): 16.9 / 29.9 / 39.5 / 83.3 / 201.2 / 1181.0 / 1181.0 / 2419.1 µs against Refinement 2's
  16.8 / 29.8 / 39.5 / 83.3 / 201.1 / 1181.0 / 1181.0 / 2403.0 (≤ 0.7 %, noise band); long sort 358.6 / 133.6 / 140.9 /
  169.1 / 384.0 µs against 360.9 / 133.7 / 140.5 / 169.3 / 383.1.
  Steps on moe_routing_1024: first select network (tree of merges) 6.87 µs → running-acc chain 6.56 µs → compile-time
  unrolled groups (network 3388 → 3283 cycles) ≈ 6.5 µs.
- Findings (what binds now, moe_routing_1024, per core = one tile row, device zones on the math thread): read latency
  ≈ 1.2K cycles before the first copy, copy 0.6K, transpose in 0.6K, **network 3.3K**, transpose out 0.3K; the writer
  ends ≈ 1.5K cycles after math (pack, 2 page writes + barrier). Ablations of the network (each instruction class
  replaced by NOPs): SWAP −570 cycles (≈ 1.7 cycles each), SFPTRANSP −210 (≈ 2 each), canonicalization −516 (4 instr
  per vector), tracking toggles −200; the rest ≈ 1 cycle per instruction. Replaying the group's sort from the replay
  buffer changed nothing (−0.8 %): the network is SFPU-issue bound, not TRISC-issue bound — near the instruction-count
  floor of a bitonic top-k whose register file holds 4 tracked vectors (16 rows of 8 lines). Levers measured and not
  kept: positions "captured" by tracked SFPLOADs (TEN-2932) are not positions (probe_003.py); DEST is not cleared
  between residencies here, so the output rows ≥ k are zeroed every residency (48 stores). Next levers, not done:
  (1) `line_split_short` — two cores per tile row (chunk halves + one acc exchange through a landing CB + semaphore):
  estimated −1K cycles on the critical path against +grid-sync for 64 cores, i.e. ≈ −0.5 µs; not done because the
  target is met with a 34 % margin and it adds a cross-core protocol to a 6.5 µs op; (2) a cheaper NaN fold
  (8 % of the network); (3) more tile rows per core does not pay (compute 5K cycles per row ≫ the grid lamp).
- Golden test progress: 29 / 51 (unchanged — a perf refinement; the slice run here — moe_routing_128 / _1024 /
  _decode, deepseek_routing, mixtral_routing, knn_16, topk_large_k, sort_2048, float32 special values and ties,
  padding — 22 passed, 2 xfailed on other axes).
- Issues encountered: (1) a static_assert inside the select template fired on non-select builds (non-template
  `if constexpr` still instantiates): network template args clamped when the regime is compiled out. (2) Rows ≥ k of the
  output tiles came back non-zero on cores with several tile rows: DEST keeps the previous residency's transposed output
  (not cleared after pack in this build) — zeroed every residency.
- Tests added: `test_aten_sort_topk_select.py` (28: one- and multi-chunk lines, k = 1..8, both directions, partial
  tile rows, several tile rows per core, special values incl. NaN of both signs and subnormals, ties).

## Refinement 4 — Long lines, topk: `long_line_topk` (per-core select + candidate gather)
- Date: 2026-12-04
- What was done: `{"row_length": "long", "mode": "topk"}` removed from EXCLUSIONS (now `[]`): topk over long lines
  (float32, both orders, both alignments, last dim), one `generic_op` per call.
  - `long_line_topk` (k ≤ 64, op_design.md "long_line_topk as built"): the line split over a group of cores exactly as
    `long_line_sort` (shared `long_groups()`; own knob `LONG_TOPK_SLICE_TILES = 40`), one line per group per round,
    rank 0 collecting. Per core: the slice's valid rows packed densely one slab (64 source tiles) at a time; compute
    canonicalizes and 64-sorts every column (32 sorted runs, no transposes, one DEST residency per slab); the reader
    selects the slice's first k from the 32 column runs (+ the running run of earlier slabs) with a RISC k-way heap;
    the k-run is unicast into the collector's landing slot (round parity, rank) + an arrival-semaphore increment. The
    collector's writer merges the G runs (same heap), restores on the RISC (`restore_pair`, the scalar twin of the SFPU
    restore), refetches NaN payloads and writes row r of the line's `ceil(k/32)` output pages (columns ≥ k zero); zero
    rows of partial tile rows are written first. Multi-round groups reuse a slot parity only after the collector's
    `SEM_FREE` increment. Per-core L1 is independent of the line length (a longer slice is more slabs).
  - k > 64 on a long line: `long_line_sort` unchanged but for its writer (new CT arg `OUT_N`): output pages
    `ceil(k/32)` per line, only ranks < k written, ranks [k, 32·ceil(k/32)) zeroed, nan_patch limited to the k.
  - Deviation from the design's per-core select ("keys_block → Refinement 1's tournament"): after the tournament every
    lane still holds its own 64-run, and joining the 32 lanes needs a cross-column merge network (5 levels of transposes
    + in-slab merges, ≈ 29K SFPU cycles per slab); the reader's k-way merge reads only `≈ 32 + k log2 33` pairs of the
    column-sorted slab. Same for the collector (a heap over G landed runs instead of a tournament over a landing CB).
    The Tensix-to-Tensix contract (unicast into slot = worker rank + semaphore increment) is the design's.
  - Reused: the dense valid-row load (now `load_dense_slab`, shared with the long-sort reader), `canonicalize_dense_slab`
    / `load_block_slab` / `local_sort_slab` / `pack_slab` (compute), the long writer's zero rows (now `write_zero_rows`,
    shared), `NanPatcher`, the long path's core layout (`_long_cores`) and zero-row split (`_zero_units`), the pair
    order (`key_order` / `pair_less`, moved to `aten_sort_common.h`). Added: `aten_sort_long_topk_reader.cpp` /
    `aten_sort_long_topk_writer.cpp` (the gather + k-way select protocol shares no per-round stage with the splitter
    exchange), `select_first` (k-way heap), `restore_pair`, compute `long_line_topk()` (CT arg 34 `LONG_TOPK`), host
    `long_topk_geometry()` / `_long_line_topk_descriptor()`, semaphores `SEM_ARRIVALS` / `SEM_FREE`.
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (every value x's bits at its index, values equal torch.topk's,
  indices unique and in range, both outputs' padding zero with the outputs' DRAM dirtied first) on shapes [(1, 151936)
  k=20 (HF), (1, 8192) k=1/20/33/64 both directions, (3, 5000) k=40 both (non_aligned), (4, 32000) k=50 (4 lines in one
  tile row), (9000,) k=10 smallest (rank 1), (64, 4096) k=8 (3 rounds per group), (2, 4096) k=50 special values (NaN of
  both signs and payloads, ±inf, ±0, subnormals, 1-ULP neighbours) both directions, k > 64: (2, 5000) k=100,
  (1, 8192) k=65, (4, 4096) k=4096 both directions; forced long path: groups of 1..32, a 4-slab streamed slice, 40 lines
  in rounds (slot reuse), partial tile rows, k > 64 forced].
- Golden test progress: 30 / 51 (Refinement 3's 29 + `hf_topk`); slice run: `hf_topk`, `hf_topp`, `test_special_values`
  / `test_ties[float32-sort-long]`, `knn_16`, `topk_large_k`, `moe_routing_1024` pass, `llama_topk_50` xfails on its
  dtype (Refinement 7) — no longer on EXCLUSIONS.
- Performance (Blackhole p150b, DEVICE KERNEL DURATION, one call, `test_aten_sort_perf.py::test_perf_long_topk`, random
  logits): (1, 151936) k=20 (golden hf_topk shape) **52.2–52.4 µs** on 110 cores (stock `ttnn.topk` 23.45 ms; Refinement
  6's target ≤ 50 µs); (4, 32000) k=50 57.8 µs (100 cores); (64, 4096) k=8 65.4 µs (108 cores, 3 rounds); (1, 151936)
  k=64 smallest 79.5 µs; (2, 5000) k=100 (via sort) 126.9 µs (8 cores). Long sort after the shared-helper refactor:
  (1, 151936) 373 / 367 / 363 µs against the previous commit's kernels 363 / 357 / 366 µs measured A/B in the same
  session (medians 366.6 vs 362.5: 1.1 %, inside this shape's ±5 µs spread); (8, 4096) 133.8, (4, 8192) 140.4,
  (1, 50257) 168.7, (64, 4096) 381.6 µs (Refinement 3: 133.6 / 140.9 / 169.1 / 384.0).
- Findings (for Refinement 6, hf_topk shape, payload ablations, one variable at a time, then all at once):
  collector merge stubbed −15.5 µs (36.9), worker RISC select stubbed −8.0 µs (44.4), SFPU column sort stubbed −6.7 µs
  (45.7); all three stubbed at once 21.9 µs = valid-row reads + run gather + output writes + dispatch on 110 cores.
  The serial stage is the collector's 110-way heap merge (≈ 21K BRISC cycles: L1-resident 20-B heap entries, ≈ 60
  cycles per sift level). Levers, not taken here: prune the collector merge to the runs whose head is among the top-k
  heads (≤ k runs), or a two-level gather; index-based heap entries; the reader's `read_coalescing` / `bank_stagger`
  (Refinement 6's own list).
- Issues encountered: one compile error (a struct field named like its accessor); the tracy wrapper splits a `-k`
  expression with spaces or parentheses (use one token or a node id); its CSV post-processing intermittently fails on
  ablated runs ("Device data missing") while the device log's kernel-duration summary line is intact.
- Tests added: `test_aten_sort_long_topk.py` (35: native long topk both directions, k = 1..64, the HF shape, non_aligned,
  a multi-line tile row (4, 32000), rank 1, multi-round groups, special values, k > 64 via sort; forced long path on
  short lines: groups of 1..32, a 4-slab slice, rounds with slot reuse, partial tile rows); `test_aten_sort_perf.py::
  test_perf_long_topk` (5 shapes).

## Refinement 5 — Other dims: second_last and outer
- Date: 2026-12-04
- What was done: `"second_last"` and `"outer"` added to `SUPPORTED["dim_kind"]` for short lines across the rectangle
  (sort and topk, both orders, both alignments, float32). Long lines on the new dims are refused through
  `EXCLUSIONS = [{"dim_kind": "second_last", "row_length": "long"}, {"dim_kind": "outer", "row_length": "long"}]`
  (the verifier's partial-tick fallback; no golden cell sits there) — Refinement 5b.
  - Work split (`/interleaved-parallel`): a work unit is a tile row (last), a tile column (second_last) or a
    tile-position set (outer); `split_work_to_cores(grid, units, row_wise=True)`, `block_tile_rows` (the same L1
    formula) counted in units. One page walk for all three: line tile t of unit g is page
    `(g / stride · line_tiles + t) · stride + g % stride` (stride 1 / a matrix's tile columns / tiles per position
    along d), outputs likewise with `out_line_tiles`.
  - `down_columns`: every short regime (`slab_sort`, `resident_sort`, `topk_select`, `topk_tournament`,
    `topk_via_sort`) with the transposes dropped — lines already run down tile columns. Positions = rows, computed per
    SFPU lane (`canonicalize_rows_tile`, `vConstTileId`): no position base tile. Writer: `nan_patch_down` scans each
    valid column from its edge row (32 words per page on NaN-free data), rows ≥ the last output tile's ranks zeroed
    (topk's unselected elements) by NoC zero writes.
  - `across_tiles`: each of a tile's 1024 elements is its own line of `n` tiles. The bitonic network keeps only its
    cross-tile steps: `keys_block` does phase 0 as the slab's tile-pair `cross_merge` (the existing op-local
    compare-exchange), `network_block` runs unchanged with the in-slab merge replaced by the pair's `cross_merge`
    (`merge_slab_stage`, `pack_slab_run`: an ascending run puts the max in the upper tile), `emit_block` the final
    distance-1 step; `pack_output_slab` orders the pair by the global direction. topk emits the sort's first k tiles.
    NaN payloads ride the position word (`p << 24` above a sign + mantissa field, `ACROSS_POS_SHIFT`), so restore
    rebuilds them bit-exact and the writer runs no NaN scan (an across tile has no line edge to scan from).
  - Both: lanes past `x.shape[-1]` (garbage lines sorted from x's padding) zeroed after restore in DEST
    (`zero_columns_tile`, now with an index-tile offset for `topk_select`'s acc); across_tiles' padding rows of a
    matrix's last tile row zeroed by the writer (`zero_padding_rows`, as the last dim's partial tile rows).
  - Reused: every block operation, `network_block` / `cross_slab_pass` / `in_slab_pass` (unchanged structure),
    `cross_merge_face`, `canonical_pair`, `restore_slab_face`, `zero_columns_tile`, `zero_padding_rows`, `NanPatcher`
    (new `patch_at`), the topk_select network (transposes gated), the program descriptor (one branch: unit count /
    stride / CT args). Added: compute CT args 35..37 (`DIM_KIND`, `MATRIX_TILE_COLS`, `LAST_TILE_COLS`) + runtime arg
    `first_unit`, reader CT `UNIT_STRIDE`, writer CT 10..13, `canonicalize_rows_tile` / `canonicalize_across_tile_face`,
    restore's across variant, `nan_patch_down`.
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (sort: indices equal torch.sort(stable=True)'s, values x's bits;
  topk: values equal torch.topk's, bits of x at their own index, indices unique and in range; both outputs' padding zero
  with the outputs' DRAM dirtied first and x's padding poisoned) on shapes [second_last: (64, 32), (50, 70), (32, 40)
  d=-2, (512, 8), (3, 100, 40), (2, 1024, 16), (2047, 33), (300, 4000) sorts both orders; topk (2, 1024, 16) k=64/8,
  (50, 70) k=3, (100, 40) k=5, (512, 8) k=40/33, (300, 70) k=100; outer: (1, 50, 70), (2, 32, 32), (6, 50, 70),
  (2, 8, 32, 64) d=1, (3, 5, 40, 33) d=1, (2, 3, 4, 40, 40) d=1, (64, 32, 64), (4, 200, 300) sorts both orders; topk
  (6, 50, 70) k=1/2/6, (17, 64, 64) k=5, (2, 2, 33, 40) k=1; special values (NaN of both signs and payloads, ±inf, ±0,
  subnormals, 1-ULP neighbours) and tie classes on both walks, both orders].
- Golden test progress: 33 / 51 (Refinement 4's 30 + `head_topk_tokens`, `outer_topk_2`, `test_ties[float32-sort-dim0]`);
  slice run: those three pass, `sort_2048`, `sort_partial_rows`, `moe_routing_1024`, `mixtral_routing`,
  `test_padding_never_sorted_in[rows_only]`, `test_special_values` / `test_ties[float32-sort-long]` still pass;
  `sort_down_50`, `channel_sort`, `test_padding_never_sorted_in[down_columns]` xfail on their dtype (Refinement 7).
- Performance (p150b, DEVICE KERNEL DURATION, one call; `test_aten_sort_perf.py`). Last dim, before → after this
  refinement (the previous commit's kernels measured in the same session; every new branch is `if constexpr` on the dim
  kind): all 24 bench shapes within noise (−1.2 % … +1.9 %); the two topk_select cells re-measured 3× each, medians
  `moe_routing_1024` 6553 → 6604 ns (+0.8 %), (4096, 2048) k=8 138.1 → 140.0 µs (+1.4 %); sorts (64, 2048)
  1181.0 → 1181.4 µs, (4096, 2048) 2398 → 2406 µs. New dims (`test_perf_dims`): `head_topk_tokens` (2, 1024, 16) k=64
  213.0 µs on 2 cores (the last dim's 32-tile tournament (64, 1024) k=16 on 2 cores: 221 µs — no transposes);
  (2048, 256) d0 sort (64 tiles down, 8 units) 1154 µs (last dim, one 64-tile tile row per core: 1181 µs); (512, 4096)
  d0 sort 380.4 µs on 110 cores (128 units, 2 per core on 18 cores); outer (64, 64, 128) d0 (n = 64, 8 units) 635.4 µs;
  outer (8, 512, 256) d0 descending (n = 8, 128 units) 70.8 µs. A unit is one core's minimum: a sort with fewer units
  than cores (head_topk_tokens: 2 tile columns) leaves the grid idle — the deferred `line_split_short` regime is the
  occupancy lever there, not taken (out of this refinement's scope).
- Issues encountered: the down-column `resident_sort` first failed from the second emitted slab on (ties: runs of 16
  left reversed, i.e. the LLK in-slab merge's steps 4..1 lost; descending input: rows 0..3 of the slab garbage). The
  last dim runs `transpose_dest_init` + 4 transposes between the merge and restore; dropping them exposed a dependency
  of the topk LLK merge on the math replay buffer's slots 16..31 (where it records its per-step load / store windows):
  re-recording those slots — by `transpose_dest_init`, its MOP config alone, or 16 recorded NOPs, either right after
  the merge or right before the next merge — fixes it; an SFPU `STALLWAIT` drain or the `CLR_DVALID_SrcA_Disable`
  reset alone does not. Fix: the down path keeps `transpose_dest_init` at the transpose_out point (no transposes).
  The pre-commit hooks reject `pytest.raises` (use the `expect_error` fixture); `--no-py-zones` is not in this
  checkout's `run_safe_pytest.sh` (use `--profile` alone).
- Tests added: `test_aten_sort_dims.py` (59: second_last and outer sorts both orders over slab / resident / ragged-block
  / non_aligned / garbage-lane shapes, topk in every second_last regime and across tiles, special values both walks,
  the long-dims ExcludedCell); `test_aten_sort_perf.py::test_perf_dims` (5 shapes, the new dims' guard set).

## Refinement 5b — Long lines down a column and across tiles (line split on the new walks)
- Date: 2026-12-04
- What was done: `{"dim_kind": "second_last", "row_length": "long"}` and `{"dim_kind": "outer", "row_length": "long"}`
  removed from EXCLUSIONS (now `[]`): sort and topk (float32, both orders, both alignments) of lines of more than 64
  tiles down a tile column or across tiles of an outer dim, one `generic_op` per call. New regime `long_merge_split`
  (op_design.md, "long_merge_split as built"; l1_ledger.md, Refinement 5b):
  - Split: the unit (tile column / tile-position set, as Refinement 5) keeps its meaning; its padded line of `N` tiles is
    cut into contiguous ranges of `R = split_tiles` tiles (a power of 2, 2..32) over a group of `N / R` consecutive cores,
    the finest split the grid holds with every unit's group side by side (`split_geometry()`); groups take the units
    round-robin. Per-core L1 is `≈ 16 R + 49` KiB whatever the line length; the line is bounded by the grid
    (`N ≤ 32 · 64` tiles on the p150b: 65536 rows down a column, 2048 positions across; longer raises `ValueError`).
  - Sort: every core runs the short resident network on its range with the WHOLE line's schedule (`LOG2_LINE` of `N`)
    and run directions from the line tile index (`Geometry::dir_base`); the network's steps at a tile distance `≥ R`
    are cross-core exchanges: compute publishes its work area (`cb_split_sync` token), the reader trades "ready" with
    the partner (rank xor D / R), pulls its whole range into `cb_split_land_*` (2 NoC reads, 1 barrier), trades "pulled",
    and compute runs the tile-for-tile compare-exchange keeping its side. One semaphore per partner bit.
  - topk: a tournament when the candidate run (output tiles rounded up to a power of 2) fits a range: ranges sorted,
    then `log2(group)` levels in which the surviving lower core pulls the upper's best run, keeps the half-cleaner's
    winners and merges them; rank 0 emits. A longer k takes the sort and emits its first k ranks.
  - Across tiles on long lines: positions are `2 p` words (the short walk's NaN-payload field holds only p < 64), so a NaN
    restores to `CANON_NAN` and the writer refetches it — scanning only the core range's edge tile (NaN is the largest key:
    per lane, a range's NaN ranks are a suffix / prefix of it; an ascending range is emitted last slab first) and then
    the lanes that were NaN.
  - Deviation from the verifier's down_columns lever (transpose each tile, reuse `long_line_sort` / `long_line_topk` with
    32 lines per tile row): those paths run one line per group per round with its own splitter exchange / candidate
    gather, so a tile column would be 32 exchanges, each reading the column's tiles again or holding them transposed.
    The verifier's across lever (whole-tile merge-split between partner cores, `log P (log P + 1) / 2` exchanges, and
    the k-tile candidate runs for topk) needs no transpose, keeps every NoC transfer one contiguous whole-tile read,
    and serves both walks with the same code, so both walks use it.
  - Reused: the short reader / writer / compute and their CB set (range = `LINE_TILES_PADDED` on the split, a runtime
    tile base and unit step), `keys_block`, `network_block` (+ the exchange branch), `cross_slab_pass` / `in_slab_pass`
    (direction source now `Geometry::dir_base`), `emit_block` (the range's output slabs), `cross_merge`, the down / across
    canonicalize and restore (across canonicalize gains a `NAN_PAYLOAD` template switch), `nan_patch_down`, `NanPatcher`,
    `_long_cores`. Added: host `split_geometry()` / `split_topk_tiles()` / `split_compute_args()`, knobs
    `SPLIT_MIN_TILES` / `SPLIT_MAX_TILES`, CBs `cb_split_land_keys` / `_pos` (8, 9) and `cb_split_sync` (14), compute CT
    args 38..42, reader CT 7..15, writer CT 14..15, compute `landed_exchange` / `publish_work_area` / `exchange_pass` /
    `split_tournament`, writer `AcrossNanWalk`.
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (sort: indices equal torch.sort(stable=True)'s; topk: values equal
  torch.topk's, indices unique and in range; values carry x's bits at their index; both outputs' padding zero with the
  outputs' DRAM dirtied first and x's padding poisoned) on shapes [native: (4096, 40) d0 sort both orders and topk k = 5,
  100 both directions (8 garbage lanes), (3000, 40) d0 sort and topk k = 33 (a line ending mid-tile), (100, 32, 64) d0
  sort and topk k = 5, 1 (across), (70, 50, 70) d0 (partial tiles), special values (NaN of both signs and payloads,
  ±inf, ±0, subnormals) on (3000, 40), (4096, 40) k = 40, (80, 40, 40), (100, 32, 64) k = 5, both orders; forced splits
  on short lines: groups of 1..32 cores, ranges of 2..8 tiles, 125 units in rounds, tournaments of 1..5 levels with 2- to
  8-tile runs (down and across), special values].
- Golden test progress: 33 / 51 (no golden cell sits on these cells); slice run on the edited shared kernels:
  `head_topk_tokens`, `outer_topk_2`, `sort_2048`, `moe_routing_1024`, `hf_topk`, `hf_topp`, `test_ties[float32-sort-dim0]`,
  `test_special_values` / `test_ties[float32-sort-long]`, `test_padding_never_sorted_in[*]` — 14 passed, 1 xfailed
  (`[down_columns]`, its dtype: Refinement 7).
- Performance (p150b, DEVICE KERNEL DURATION, one call; `test_aten_sort_perf.py::test_perf_long_dims`):
  (4096, 40) d0 sort 162 µs (64 cores, R = 4), topk k = 5 59 µs (the full-sort topk measured 156 µs); (100, 32, 64) d0
  sort 127 µs, topk k = 5 108 µs (125 µs as a full sort); (16384, 32) d0 sort 439 µs (one unit, 64 cores of 8 tiles);
  (8192, 256) d0 sort 1.09–1.18 ms (8 units, R = 32: the unit count pins the range; spread over 6 runs);
  (128, 64, 128) d0 descending 318–326 µs. Levers measured: (1) split granularity — the finest split the grid holds
  wins ((4096, 40): R = 4 162 µs, 8 266 µs, 16 461 µs; (16384, 32): R = 8 440 µs, 16 804 µs); (2) the across NaN scan —
  a full branching scan of every output tile was ~13 ns per word and bound every across sort ((128, 64, 128) 524.7 µs,
  311.4 µs with it ablated); branch-free face-row chunks 408 µs; one edge tile per range + NaN-lane follow 322 µs;
  (3) the topk tournament (above). Short paths unchanged (same session, whole bench): sorts 17.0 / 29.8 / 39.4 / 83.3 /
  200.9 / 1175 / 1175 / 2395 µs, moe_routing_1024 6.68 µs, knn_16 220.9 µs (re-measured twice), topk_large_k 1104 µs,
  long sort 363 / 133 / 140 / 169 / 382 µs, long topk 52.4 / 57.4 / 65.3 / 79.2 / 126.7 µs, dims 213.1 / 1151 / 382.1 /
  628.6 / 71.6 µs — all within noise of Refinements 3–5.
- Findings (what binds now, (4096, 40) d0 sort, ablations one at a time then together): exchanges ≈ 85 µs of 162 µs
  (the pulls ≈ 33 µs: 15 × 32 KiB; CE + two handshake round trips ≈ 52 µs), local passes + reads + writes + dispatch
  ≈ 78 µs. Next levers, not taken: stream each exchange (pull the partner's range in chunks with a per-chunk "pulled"
  event, so the compare-exchange of chunk c overlaps the pull of c + 1: ≈ min(pull, CE) per exchange, est. −20 % on
  this shape); a true (non-aliased) ping-pong work area on the split so the "pulled" handshake leaves the critical path;
  a local tournament instead of the full range sort for across topk with 8-tile runs (the run forces 8-tile ranges).
- Issues encountered: (1) the first split hang — `geom["resident"]` was false at a 2-tile line, so a group of 1 ran the
  resident path with no work area; (2) the split-granularity rule first raised `ValueError` when the units did not all
  fit the grid at once instead of clamping to rounds. Both found by the forced unit tests. (3) Under `--dev` the reader
  halted at the firmware's end-of-kernel NoC flush check (`NKFW`): its last semaphore increment (a NoC atomic) was not
  acked yet; the split reader ends with `async_atomic_barrier()` (the whole file passes under `--dev`).
- Tests added: `test_aten_sort_long_dims.py` (65: native long sort / topk on both walks, special values, forced splits
  and tournaments, program cache); `test_aten_sort_dims.py::test_long_dims_excluded` (the ExcludedCell this refinement
  removes) became `test_long_dims_supported` (the same shapes, sorted exactly); `test_aten_sort_perf.py::
  test_perf_long_dims` (7 shapes).

## Refinement 5b — Long lines down a column and across tiles (line split on the new walks) — gate fix
- Date: 2026-12-04
- What was done: the harness gate overruled 5b's `[x]`: `test_topk_matches_torch[128x8-k2-L]` failed with a TRISC
  compile error, and the prior-passing golden cell `mixtral_routing` (top-2 over 8 experts, a 1-tile line) with the
  same error (confirmed by re-running the full golden suite with the fix reverted: 1 failed, 33 passed). Cause: the 5b topk tournament
  `split_tournament()` is a plain (non-template) function, so its body — including
  `static_assert(RUN_TILES >= SLAB_TILES && RUN_TILES <= LINE_TILES_PADDED)` — is compiled into every compute variant,
  not only the `long_merge_split` topk one that calls it under `if constexpr (SPLIT_TOPK_TILES != 0)`. topk_select's
  chunked lines have `LINE_TILES_PADDED == 1` (< `SLAB_TILES` = 2), so every topk_select build of a 1-tile line failed
  to compile. Fix: the assert is gated on `SPLIT_TOPK_TILES == 0 || ...` (checked exactly where the tournament is
  built). No kernel behavior changed.
- Accuracy achieved: unchanged from Refinement 5b (exact index / value match on the unit suite; golden PCC / RMS within
  `helpers.TOLERANCES` on every passing cell).
- Golden test progress: 34/51 passing (full suite, run to completion: 34 passed, 17 xfailed — every xfail is a
  bfloat16 / int32 dtype cell, Refinement 7); zero failures, zero hangs.
- Issues encountered: the previous attempt's validation did not cover a topk_select build with a 1-tile line after the
  last kernel edit. Unit directory re-run in full: 341 passed.
- Tests added: none (`test_aten_sort_topk.py::test_topk_matches_torch[128x8-k2-L]` already pins the failing build).

## Refinement 6 — Speed up the perf-flagged HF top-k 20
- Date: 2026-12-04
- What was done (perf, no SUPPORTED change): `long_line_topk` on golden `hf_topk` — `topk((1, 151936), 20)` float32 —
  **52.1 → 31.4 µs** (DEVICE KERNEL DURATION, Blackhole p150b, `test_aten_sort_perf.py::test_perf_long_topk`, random
  logits; median of 3 fresh runs 31.4, spread 31.2–31.5). Target ≤ 50 µs met. Levers, each measured on device, in the
  order landed (zones on reader / writer / compute for the timeline, removed afterwards):
  1. **k-way selects off L1** (worker select and collector merge): the binary heap of 20-B entries in L1 scratch (≈ 60
     cycles per sift level; a probe measured 10 cycles per L1 load, 4 per local-memory load, ~5 per `fence` on these RISCs)
     → a loser tree whose nodes live in the RISC's local data memory (`SelectTree`, a kernel global in `.bss`, size checked
     by the loader): worker select 8.1 → 3.8 µs, collector merge 15.3 → 7.0 µs; op 52.1 → 39.7 µs.
  2. **Split reads** (`LONG_TOPK_SPLIT_READS`, live knob; False = Refinement 4's reads): the load tail was 17.3 µs with a
     y-gradient over the grid (the reader on NoC 1 instead moved the gradient to x, same 17.3 tail). Experiments (timing
     only): one 64-B read per tile on one NoC 9.3 µs, one 1088-B span per tile 13.95 µs, both halves split over NoC 0 / NoC 1
     10.6 µs, spans split over both NoCs 15.4 µs (5.2 MB: DRAM-bandwidth-bound). So the scattered 64-B reads are bound by
     the DRAM endpoints' request rate per NoC: the reader's RISC reads half 0 of every valid row on NoC 0, the writer's
     RISC (idle on workers until then) half 1 on NoC 1, into the slab the reader reserved (`cb_half_go` carries its
     address; `cb_half_done` says half 1 landed; the reader stays `cb_x_tiles`' only producer). Load tail 17.3 → 11.1 µs;
     with everything else final, split off 36.7 µs vs on 31.4 µs.
  3. **Collector off the critical path as far as one RISC allows**: (a) the runs' arrival order as a ticket — each worker's
     NoC atomic increment-and-get on a per-round-parity counter in the collector's scratch, issued before its last select
     (round trip hidden), so the collector polls slots in landing order, one tag word each (polling every pending slot cost
     22K cycles of 30K: the collector fell ~4.5 µs behind the last arrival); (b) per landed run only its head is offered to
     a max-heap of the k best heads (`HeadHeap`, local memory; a run whose head is not among the first k heads cannot hold
     any of the first k pairs), then the loser tree over the ≤ k kept runs, initialized from the heap's heads. An
     incremental full top-k merge (insertion per contributing pair) was measured first: 26K cycles of merging for 110 runs,
     never caught up — replaced. Tail after the last arrival now ≈ 2.5 µs (offers of the late, bunched arrivals) + 3.0 µs
     (final tree) + 1.0 µs (restore + DRAM write).
  4. **Slice knob** `LONG_TOPK_SLICE_TILES` 40 → 64 (one full dense slab): per-core sort / select cost is per slab and the
     reads are aggregate-bound, so fuller slices only cut the collector's runs: 110 → 75 cores, 33.0 → 31.4 µs.
  5. **Per-tile pipelining** of the slab load: each dense tile's reads tagged with their own transaction id on both RISCs,
     pushed to compute as soon as both halves of it landed; compute canonicalizes dense tile 0 while tile 1 is in flight
     (`canonicalize_dense_tile`, `load_block_slab` waits per tile; shared with `long_line_sort`, whose reader still pushes
     a whole slab): −0.3 µs (the slowest cores' two tiles land close together under contention).
  - Bug found and fixed on the way: `noc_fast_atomic_increment<program_ret_addr = true>` re-programs the reader RISC's
    atomic command buffer return address; the firmware re-programs it only when the NoC mode changes, so the next
    program's semaphore increments on those cores returned into this program's scratch address and corrupted its L1 (a
    `long_line_sort` after the long topk tests repeated indices). The reader restores the firmware's return address
    (`MEM_NOC_ATOMIC_RET_VAL_ADDR`) as soon as its ticket has returned. Pinned by `test_aten_sort_long_topk.py` in file
    order (without the restore, `test_long_topk_via_sort[(4, 4096)]` fails after the long topk tests; it does not
    reproduce in a two-program test, the clobbered word has to land on live data).
  - Tried and dropped: skipping canonicalize's per-lane sentinel test for vectors wholly inside the slice (−0.24 µs) —
    it puts `v_if` blocks under a runtime scalar `if`, which is not a pattern to rely on in sfpi; reverted. The top-32-only
    final phase of the column sort (`topk_merge` + `topk_rebuild(skip_second)`, ≈ −0.8 µs for k ≤ 32) not attempted.
  - Reused: `long_groups`, the dense slab layout and compute column sort, `NanPatcher`, `restore_pair`, the landing-slot /
    `SEM_FREE` slot-reuse contract, `select_first`'s interface (now a loser tree). Added: `SelectTree`, `HeadHeap` /
    `offer_head` / `CandidateRuns`, `read_dense_rows` (half / tile ranges) + `read_half_slab_by_tile`
    (`aten_sort_dataflow_common.h`), `key_from_order` (`aten_sort_common.h`), `canonicalize_dense_tile` (per tile, was
    per slab), the writer's half reads, the tickets / tags; removed the heap offsets, `RUN_HEAD_BYTES` and
    `SEM_ARRIVALS`.
- SOL / measured / gap (hf_topk): data-movement floor = the valid-row reads at the measured per-NoC DRAM request rate,
  9.3–10.6 µs (one / both NoCs, timing experiments above); measured 31.4 µs; gap ≈ 21 µs = the serial chain after the
  slowest core's reads (≈ 11.3 µs): canonicalize of the second dense tile ≈ 1.4 + column sort 6.8 + select 3.9 + gather
  0.35 µs (last run lands ≈ 25 µs), then the collector's ≈ 6.5 µs tail (above). Next levers, not taken: the column sort's
  top-32-only last phase (k ≤ 32, ≈ 0.8 µs, LLK merge / rebuild on one tile of the slab); splitting the worker's select
  over its two data-movement RISCs (≈ 0.7 µs); a second collector RISC (the collector core's reader, idle once its own
  run is out) taking half the tickets (≈ 1 µs of the offer backlog); none alone moves the op by more than ~3 %.
- Other shapes (same session, before → after, device ns): long topk (4, 32000) k=50 57.5 → 34.2 µs (100 → 64 cores),
  (64, 4096) k=8 65.5 → 43.3 µs (2 rounds per group now, was 3), (1, 151936) k=64 smallest 79.5 → 45.0 µs; k > 64 via
  `long_line_sort` (2, 5000) k=100 126.6 → 127.1 µs. Guard set (A/B in one session, old kernels checked out from
  b8d7d2b5c87 and restored): every short sort / topk / topk_select shape, long sort (1, 151936) 363.9 → 363.1, (8, 4096),
  (4, 8192), (1, 50257), (64, 4096), the down_columns / across_tiles shapes and long_merge_split shapes within ±1.3 %;
  one long_merge_split reading at +6.3 % ((8192, 256) d0) re-measured 3× each: 1105.0 µs after vs 1103.0 / 1119.9 before
  (that path's kernels are untouched).
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (values equal torch.topk's, indices valid and unique, x's bits at
  each index, both outputs' padding zero) on shapes [(1, 151936) k=20, (1, 8192) k=1/20/33/64 both directions, (3, 5000)
  k=40 both, (4, 32000) k=50, (9000,) k=10, (64, 4096) k=8, (2, 4096) k=50 special values both, k > 64 via sort, forced
  long paths (groups of 1..32, a 4-slab slice, multi-round slot / ticket reuse, partial tile rows), split reads on and
  off].
- Golden test progress: targeted slice (`hf_topk`, `hf_topp`, long special values / ties, `moe_routing_1024`, `knn_16`,
  `mixtral_routing`) 7 passed, 3 xfailed (the dtype cells `llama_topk_50`, `expert_argsort_long`, `gpt2_sort_desc`:
  Refinement 7); full suite not re-run (Refinement 5c: 34 passed, 17 xfailed).
- Issues encountered: the atomic return-address leak above (found by the unit directory's file order, not by the
  isolated test); a mis-bisect from an order-dependent failure (the sentinel-skip revert above was taken partly on it);
  the Tracy capture tool intermittently crashes on profiled runs (exit 70) without a CSV — such runs were discarded;
  this checkout's `run_safe_pytest.sh` has no `--no-py-zones`.
- Tests added: `test_aten_sort_long_topk.py::test_long_topk_split_reads_knob` (the knob both ways on the HF shape and a
  2-round shape); unit directory 343 passed.

## Refinement 7 — dtypes bfloat16 and int32
- Date: 2026-12-04
- What was done: `ttnn.bfloat16` and `ttnn.int32` added to `SUPPORTED["dtype"]` on every built regime (slab, resident,
  tournament, topk_via_sort, topk_select, down_columns, across_tiles, long_merge_split, long_line_sort,
  long_line_topk); `EXCLUSIONS` stays `[]`. The keys stay the float32 path's canonical 32-bit words, so the networks,
  sentinels, RISC pair order and every exchange are unchanged; only canonicalize's input word, restore's output word
  and the x / values CB formats change (one `VALUE_KIND` compile-time arg per kernel, host `VALUE_KINDS`).
  - Format probe first (`test_aten_sort_format_probe.py`, Blackhole p150b): a **Float16_b** CB copy_tile'd into 32-bit
    DEST goes through srcA — NaN → ±inf, subnormals and −0.0 → +0.0, even 0x0080 → 0x00C0 — and packing DEST into
    Float16_b rounds and turns NaN into inf. A **UInt16** CB unpacks raw (DEST low half == w, 1024/1024); the UInt16
    pack reads a swizzled high half, which an SFPU store in **HI16** mode of the float32 word `w << 16` produces exactly
    (1024/1024; LO16 of `f >> 16` too, U16 mode not).
  - bfloat16, whole-tile regimes (`IO16`): `cb_x_tiles` / `cb_values_out` are UInt16 (2048-B pages); canonicalize
    widens `w << 16` (`X_RAW16`), restore stores the value HI16 (`VALUES16`), topk_select shifts its raw loads
    (`TTI_SFPSHFT 16`) and converts its output tile (`values_to_pack16_tile`). srcA is reconfigured to the x CB only
    around the x copies and the packer to the values CB only around the value packs (`pack_output_slab` now packs both
    value tiles, then both index tiles); hw_startup names an Int32 CB (`cb_word`). No nan_patch: a bfloat16 NaN only
    has to stay a NaN (CANON_NAN's high half 0x7FC0 is one).
  - bfloat16, long regimes: every CB stays 32-bit. The readers land each 32-B bfloat16 face row in the half of its
    64-B dense slot that matches the source's DRAM alignment (an odd source row sits at 32 mod 64) and widen it in
    place on the RISC (`widen_dense_rows`; long_line_topk's split reads: once both halves of a dense tile landed);
    long_line_sort's writer narrows each owned chunk and the collector its output row (`narrow_to_bf16`) before the
    32-B face-row writes; zero rows written in 16-bit face rows.
  - int32: sign-magnitude (`w ^ 0x7FFFFFFF` for negatives, `int_sm_flip`) then the same halving encoding without the
    ±0 / NaN classes (so −1 → sm 0x80000000 → key 0x80800000 stays below 0 → 0x00800000); the dropped bit of the
    halving is bit 0 of x itself. restore (SFPU and the collector's `restore_pair<.., INT_KEYS>`) inverts it. int32
    topk with k ≤ 8 takes topk_tournament / slab_sort instead of topk_select (its unstable network orders raw words,
    and int32 has 2^32 classes where sign-magnitude has 2^32 − 1 — its −0 = −1 would tie 0): `sort_geometry(...,
    int_keys)`.
  - nan_patch compiled out for bfloat16 / int32 (`patches_nans`); the short writer's x accessor takes x's own page
    size (`X_PAGE_BYTES`, the verifier note) and its padding-row zeroing / the long writers' zero rows take the value
    element size.
  - Reused: every network block operation, the work areas, the regime split, the readers' whole-tile reads, the
    writers' page writes. Added: one compile-time arg per kernel (+ `IO16` on compute), the int / raw16 branches of
    `canonical_pair` / `restore_vector`, two RISC helpers (`widen_bf16_slot`, `narrow_to_bf16`), the HI16 store. No
    new kernel file, CB or program-descriptor branch.
- Accuracy achieved: exact — PCC=1.0, relative RMS=0, 0 ULP, 0 index / bit mismatches for bfloat16 and full-range
  int32 on shapes [(64, 64), (64, 256), (3, 2, 32, 512), (64, 2048), (3, 1000) desc] (`test_aten_sort_precision_baseline.py`,
  now parametrized over the three dtypes); bfloat16 special values (NaN of both signs / payloads, ±inf, −0.0, subnormals)
  and int32 extremes exact on every regime (`test_aten_sort_dtypes.py`).
- Golden test progress: every golden item is now inside SUPPORTED (xfail_expected 0). Run directly this refinement
  (targeted slices): the ten R4 cells `attn_topk_32`, `mask_sort`, `expert_argsort`, `int_topk_10`, `sort_bf16`,
  `llama_topk_50`, `expert_argsort_long`, `gpt2_sort_desc`, `sort_down_50`, `channel_sort` + `test_special_values
  [bfloat16-sort-descending]`, `test_ties[int32-sort-ascending]`, the four `test_int32_extremes`,
  `test_padding_never_sorted_in[down_columns]` — 17/17 pass; float32 representatives on the edited shared paths
  (`hf_topk`, `moe_routing_1024`, `head_topk_tokens`, `outer_topk_2`, special values / ties long and descending, the
  contract test) 9/9. Expected 51/51 (the full suite is the harness's run of record).
- Performance (float32 unchanged; Blackhole p150b, DEVICE KERNEL DURATION, `test_aten_sort_perf.py`): 1024×128 sort
  39.4 µs (was 39.5), 64×2048 1174.7 µs (1173), 4096×2048 2404.5 µs (2399), moe_routing_1024 6.55 / 6.56 / 6.68 µs
  (median 6.56; was 6.5), hf_topp (1, 151936) sort 362.0 µs (361–373), hf_topk 31.5 µs (31.4). bfloat16 / int32 were not
  perf targets; findings for later: int32 top-k ≤ 8 runs the stable tournament (no int32 topk_select); bfloat16 long
  lines pay a RISC widen of ≈ 2 instructions per element on the reader and a narrow per output row on the writer.
- Issues encountered: the design's "bfloat16 through srcA" warning measured true and worse (subnormals flushed too);
  the HI16 store (not U16) is what the UInt16 packer reads. A first probe run looked all-zero: run_safe_pytest's
  precompile pass compiles without executing — the second pass carries the real values.
- Tests added: `test_aten_sort_format_probe.py` (16-bit unpack / pack / store-mode facts, DO NOT DELETE),
  `test_aten_sort_dtypes.py` (109 items: 21 regime cases × bfloat16 special / int32 extremes × both orders, dense
  bfloat16 logits / int32 full range, forced long_merge_split, int32 regime routing),
  `test_aten_sort_precision_baseline.py` parametrized over float32 / bfloat16 / int32 (15 items).

## Refinement 8 — Speed up the perf-flagged HF top-p sort
- Date: 2026-12-04
- What was done (perf, no SUPPORTED change): `long_line_sort` on golden `hf_topp` — `sort((1, 151936))` float32,
  measured on random logits (`test_aten_sort_perf.py::test_perf_long[1x151936]`, Blackhole p150b, DEVICE KERNEL
  DURATION, 110 cores): **368.9 → 185.3 µs** (median of 3 fresh runs: 184.3 / 185.3 / 190.5; the guard run 184.8).
  Target ≤ 400 µs met; the 260 µs stretch (2× the write floor) beaten. HF's own input (151916 tied −inf, the golden
  case) runs at 157.6 µs: its buckets split the tie class by position and are balanced (1341-1409 elements, simulated).
  Levers, each measured on device in this order (zones on reader / writer / compute for the timeline, removed after):
  1. **Split reads + zero-row gate** (`LONG_SORT_SPLIT_READS`): half 1 of every valid row read by the writer's RISC on
     NoC 1 (`long_line_topk`'s `read_half_slab_by_tile`, half_go / half_done CBs moved to 21 / 22 for both programs);
     the zero rows (~38 MB of DRAM writes, issued first before) start once every core of the group has loaded its slice
     (`SEM_LOADED` + a 16-B multicast + `cb_zero_go`). Load max 43 → 12.5 µs, every run (without the gate the slowest
     load drifted 14-33 µs run to run: early zero rows on NoC 1 crowd the late loads). 364 → 332 µs.
  2. **Exact bucket pulls**: each piece lands at a slot congruent to its source mod 16 B with exact bytes, placed greedily
     by alignment class (< 4 gap slots per piece; was up to 3 + 3 granule neighbours, ~330 wasted slots per bucket):
     pulls 37 → 16-23 µs. 4-tile phase C sorts (a bucket over 2048 slots, +60 µs on its core and its right neighbour's
     lead) now need a real bucket over ~2017 elements.
  3. **Samples fill the sample block** (`LONG_SAMPLES_MAX = 64`, a multiple of 4: 16-B slots): 32 → 36 per core at
     G = 110; bucket spread ∝ m / s (host simulation `probes/bucket_sim3.py`: buckets over 2048 slots on 2 / 20 random
     lines with 32 samples, 1 / 20 with 36, none on the bench input, whose 32-sample bucket of 2091 forced a 4-tile sort).
     With 2 + 3: 332 → ~265 µs.
  4. **Two sample sorters + co-rank splitters** (scheme-change of the serial stage): `G · 32 > 2048` sorts the samples as
     two halves on ranks 0 and `HALF` in parallel (two 2-tile in-DEST block sorts, 36 µs, instead of one 4-tile sort,
     93 µs); rank `HALF` writes its sorted half into rank 0's `cb_pool`, rank 0 multicasts both halves (one send), every
     rank `b ≥ 1` picks splitter `b` (pool rank `s b`, the same splitter as one sorter's) by a co-rank binary search and
     writes it into rank 0's splitter array (inline writes + `SEM_SPLITTERS`), rank 0 multicasts the splitters. Pool
     stage 96 → 41 µs (samples in → splitters received). ~265 → ~208 µs.
  5. **Writer assist** (`LONG_SORT_WRITER_ASSIST`): the writer's RISC (idle between its zero rows and the bucket's
     output) takes splitter searches `[(G + 3) / 2, G)` and the positions' bucket pulls through a reader → writer task
     CB, polled between its zero-row writes; shared `splitter_bounds` (position word read only on a key tie),
     `pull_pieces`, `block_rank_word` in `aten_sort_dataflow_common.h`. Search 26 → 13 µs, pulls 24 → 11 µs. ~208 →
     ~185 µs.
  6. **Division-free sample ranks** (quotient / remainder stepping instead of a 64-bit division per sample): the last
     sample reaches the sorters ~5 µs earlier. **Zero rows in 2 writes per page** (face 1's rows ≥ h_valid and faces 2 /
     3 are one span; also the long topk writer): within noise, fewer transactions.
  Parked (correct, unit-tested both ways in `test_long_r8_knob_flipped`, default byte-identical off):
  - `LONG_SORT_READER_ZERO_HELP`: the reader's RISC takes zero-row pages from the front of its core's range during phase
    A (two-ended frontier words; the writer from the back). The writers' zero rows end ≤ 138 µs instead of ≤ 160 and no
    pull overlaps them, but each reader notices its run late (blocked mid-issue on NoC 0, the slow direction for DRAM
    writes — `noc_placement`), samples ~4 µs later: 182.4 / 182.6 vs 180.8 / 184.0 µs (median core 177 vs 172). A fixed
    half on the reader was worse: its leftover zero rows ran 128 → 200 µs.
  - `LONG_SORT_ZERO_CHUNK`: zero-row pages claimed 4 at a time by every writer from one counter (NoC increment-and-get,
    return address restored after — the Refinement 6 bug; `restore_atomic_ret_addr` now shared): 200-204 µs. The zero
    rows are bound by the DRAM / NoC 1 as a whole (~140 µs after the gate); shared claims keep every writer busy until
    the pool runs dry, so every pull overlaps them; static ranges free most writers by ~86 µs.
  - `LONG_SORT_READER_INDEX_ROWS`: the reader's RISC (idle after its pulls) writes the last round's indices rows on NoC 0
    while the writer writes the values: the final writes stay 7.5-9.8 µs (bound by the DRAM's small-write rate, ~19K
    64-B writes from 110 cores at once, not by the issuing RISC).
  - Reused: Refinement 2's topology, block sorts, mcast helper channel (+ the pool and gate sends), Refinement 6's split
    reads. Added: `cb_pool`, task / zero-gate CBs, 4 semaphores, the piece plan (local memory + L1), the shared helpers
    above. No new kernel file; one program-descriptor branch (the same `_long_line_sort_descriptor`).
- SOL / measured / gap (hf_topp): write floor — the zero rows' 37.7 MB at the measured whole-tile write rate ≈ 131 µs,
  plus the ~12.5 µs gated load ≈ 143 µs; measured 185.3 µs; gap ≈ 42 µs. The critical path (median core 173 µs): load
  12.5 → phase A block sort 38 → samples 2 → half sorts 36 → pool + splitters 4.6 → search 13 → table 3 → plan 5 → pulls
  11 → phase C block sort 37.5 → lead + writes 9.5 µs; the max adds ~12 µs on the few cores whose writers are still
  writing zero rows (bottom-right of the grid) when their positions' pulls run. Three 2-tile block sorts (SFPU, ~111 µs)
  are 60 % of the path.
- Next levers, not taken: the block sort itself (two `transpose_dest` slabs + two lane reversals per cross-column level,
  10 + 10 per 2-tile sort; a cross-lane compare-exchange would remove the transposes — LLK work, every long and short
  regime would gain); level 0 of the sample sort from the cores' pre-sorted sample runs (~15 % of the halves' sort);
  a placement-aware zero-row split (fewer pages to the cores whose NoC 1 path to the DRAM is congested) for the tail.
- Other shapes (same session, before → after, device ns): long sort (8, 4096) 133.8 → 131.6, (4, 8192) 139.9 → 133.8,
  (1, 50257) 169.5 → 146.2, (64, 4096) 383.5 → 381.1; long topk (1, 151936) k=20 31.4 → 31.3, (4, 32000) k=50 34.2 →
  34.0, (64, 4096) k=8 43.3 → 43.4, (1, 151936) k=64 smallest 45.0 → 45.1, (2, 5000) k=100 (long sort) 127.1 → 124.7;
  short / other-dim representatives unchanged (1024×128 sort 39.4, 64×2048 1174.6, moe top-8 6.57, (4096, 40) d0 163.7,
  (2048, 256) d0 1148.5; their kernels are unchanged).
- Accuracy achieved: exact — PCC=1.0, relative RMS=0 (indices equal torch.sort(stable=True)'s, values bit-identical,
  both outputs' padding zero) on shapes [(1, 151936) random logits and HF's top-p input, (8, 4096) both orders, (2, 5000)
  descending non_aligned, (9000,) rank 1, (4, 8192) / (2, 9000) ties, forced long (1, 2048) / (3, 1000) / (40, 300)
  multi-round / (2, 8192) 4-tile dense blocks; every Refinement 8 knob flipped on (1, 151936), (2, 9000) desc ties,
  (40, 300) multi-round]; bfloat16 / int32 long cells exact (`test_aten_sort_dtypes.py`).
- Golden test progress: targeted slice 10 / 10 (`hf_topp` on HF's input, `hf_topk`, `llama_topk_50`,
  `expert_argsort_long`, `gpt2_sort_desc`, `test_special_values[float32-sort-long]`, `test_ties[float32-sort-long]`,
  `moe_routing_1024`, `sort_2048`, `head_topk_tokens`); full suite not re-run (Refinement 7: 51 / 51 expected).
- Issues encountered: NoC reads of exact byte counts at congruent (mod 16 B) offsets land exactly (no neighbouring
  words clobbered — relied on by the packed pulls and checked by every long test); the sample slot stride must stay a
  multiple of 16 B (hence s a multiple of 4); Tracy's op report intermittently drops the program (`Device data missing`)
  — the durations were read from `cpp_device_perf_report.csv` / the device log then (`probes/prof.sh`).
- Tests added: `test_aten_sort_long.py::test_long_r8_knob_flipped` (5: each Refinement 8 knob flipped; 22 long tests
  pass); probes `bucket_sim*.py` (host bucket simulation), `zone_report.py`, `prof.sh`, `zones.py` (perf tooling).

## Perf 1
- Date: 2026-12-04. Perf tournament round 1 of 2 (no SUPPORTED change). Blackhole p150b, DEVICE KERNEL DURATION,
  permanent zones on (both sides of every A/B), one fresh run per number unless stated; cells over 32 tiles only.
- Focus: the three cells feature_spec.py marks "perf target" (no `attention:` extras): **hf_topp** (1, 151936) f32 sort
  ascending (measured on random logits, as the spec says; HF's top-p input in the guard set), **hf_topk** (1, 151936)
  f32 topk k = 20, **moe_routing_1024** (1024, 128) f32 topk k = 8 — all TILE / DRAM interleaved, in SUPPORTED.
- Instrumentation (commit fdadc2c689c, PERMANENT): `MaybeDeviceZoneScope` (kernels/aten_sort_perf_zones.h, an alias of
  DeviceZoneScopedN; ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp does not exist in this checkout and is used when
  it appears) at every stage boundary of long_line_sort, long_line_topk, topk_select and the resident / slab sorts; waits
  are zoned apart from work where a wait call exists (R-runwait, R-sampwait, W-outwait, W-gatewait, C-sel-wait).

### Measured breakdown (before)
hf_topp 190.0 µs (110 cores). Serial chain, µs from kernel start (median core / slowest): load 2.1 → 11.0 / 12.4; gate
13.3; **phase A block sort** → 49.0 (≈ 38 after the last dense tile); samples → 52.2; **sample sorts** → 88.0 (36);
pool + splitters → 92.7; search 13.0 → 105.8; table 3.0 → 108.8; plan 5.7 → 114.5; pulls 11.6 / **25.8** → 126.1 /
140.7; **phase C block sort** 37.5 → 163.8 / 178.3; writes 8.2 → 173.6 / 189.9. Zero rows (writer, NoC 1): 13.3 →
86.7 / **158.9** — the slowest cores' writers still write zero rows when their positions' pull and final writes come.
Ablation, peeled cumulatively: phase C sort stubbed 175.4 (−14.6 although it is 37.5: the zero rows then bind); + zero
rows off 141.7 (−33.7 more); zero rows off alone 178.5 (−11.5). Phase C and the zero rows are **co-bound**: the three
2-tile block sorts (~111 µs, 58 % of the chain) only pay in full once the zero-row tail goes too.
hf_topk 31.8 µs (75 cores): reads land 11.2 (the per-NoC DRAM request-rate floor, Refinement 6) → last dense tile
canonicalized +2.6 → **column sort 6.8** → RISC select ≈ 4.2 → gather 0.4 → collector backlog 2.5 + merge 3.1 +
write 1.0. Ablation: column sort stubbed → 25.1 (−6.8: fully on the critical path).
moe_routing_1024 6.7 µs (32 cores, one tile row each): reads land 1.5–1.9 → copy + transpose + top-8 network 3.2 →
finish 0.3 → pack + write ≈ 1.2. The network is at its instruction floor (Refinement 3); the remaining lever is
occupancy (a line split), not floated this round.
Ranked by measured headroom: (1) the 2-tile stable block sort ×3 on hf_topp (SFPU; ~40 % of it transposes, lane
reversals, re-inits — not at a roofline); (2) hf_topk's stable column sort (topk does not need stability); (3) the
zero-row tail on hf_topp (a NoC-1 placement imbalance, not the DRAM floor: the median writer finished at 86.7 µs).

### Portfolio (one perf-part-optimizer each, chip 1, sequential waves: one spare chip)
| idea | verdict | baseline → candidate (subagent, chip 1) | domain |
|---|---|---|---|
| `block_sort_2tile`: the 2-tile stable block sort as compile-time-addressed SFPU passes (no lane reversals, 9 transposes not 11, SFPLE tie test) | **WIN** | per sort 35.5 → 19.3 µs canonical, 37.9 → 21.7 dense in, 37.2 → 20.9 restored out (bit-exact, every io kind, both orders) | every T = 2 block sort; also the short regimes' column sort 7.28 → 4.89 µs; T ≥ 4 untested; non-Blackhole inexpressible (SFPLE) |
| `long_topk_colsort`: long_line_topk's column sort unstable on raw keys + TTI raw canonicalize | **WIN** | per slab chain 13.4 → 7.3 µs (column sort 6.7 → 2.3, canonicalize 1.7 → 0.7 per tile, select 3.4 → 3.6) | every long_line_topk (k ≤ 64, f32 / bf16 / int32, both orders), 768/768 cases |
| `zero_rows_tail`: zero rows shared reader (gated W1 + W3, NoC 0) / writer + two-ended pulls while they are pending | **WIN** | hf_topp whole op 174.8 → 152.9 µs (medians of 5 / 8; ±7 µs run to run) | every long_line_sort with zero rows, flat elsewhere ((8,4096) 81.7/81.8, (1,50257) bf16 112.6/113.1, (32,151936) 3530/3530); two-ended pulls without pending zero rows: **measured-regression** +4.0 % on (32, 151936) |

Menus (every variant measured, kept in each experiment's results.jsonl): block sort v10 (LLK comparator) 22.5, v11
within-face transposes flat, v14 SFPLE 19.4, v15 one transpose init 19.07 (inlined, 13.1 KB math) / 19.26 µs
(out of line, 8.26 KB — graduated: fits the long build's text). Column sort: stable custom passes 4.31, top-32 3.79,
raw unstable 2.30, raw top-32 2.02 (+ TTI canonicalize: v9 7.29 / v10 7.01 µs per slab chain), the LLK's unstable
network on canonical keys 3.19 — **incorrect** (the halving encoding's dropped bit is a tie bit in the position word).
Zero rows: placement-weighted static splits 178–182 (per-core NoC-1 zero-row rate varies ~150×: rates shift with the
split), Refinement 8's parked READER_ZERO_HELP 160.3, ZERO_CHUNK 4 / 1 187.3 / 184.3, help in the pool-multicast window
191.1 (samples to the sorters 55 µs late), writer-gated / paused variants 162–180, bank-near split 182.9.

### What graduated (as wide as it is correct)
1. **SFPU sort networks** (commit ff492d2adab, kernels/aten_sort_net.h): the whole 2-tile block sort of long_line_sort
   (the LLK T = 2 branch deleted) **and**, spread by the coordinator beyond the subagent's measurement, every
   comparator-stable 64-sort of slab columns and in-slab merge of every short regime (`local_sort_slab` /
   `in_slab_merge`: slab, resident, tournament, via-sort, down_columns, long_merge_split, the long T ≥ 4 levels) — the
   same stable total order, bit-identical output, so one path everywhere; topk_local_sort survives only in the long
   T ≥ 4 cross-column levels. Carve-outs: (a) long_line_sort T ≥ 4 work-area block sorts keep the LLK cross-column
   levels — the one-residency network cannot express their interleaved work-area passes (inexpressible as built;
   untested territory, not a measured exclusion); (b) non-Blackhole builds keep the LLK's XOR tie test (SFPLE does not
   exist there). long_line_topk: raw keys + the unstable column network everywhere it runs; the reader merges raw runs
   and converts the slice's run to canonical pairs (int32: sentinel-skipping select); the collector is unchanged. The
   top-32-only specialization (−0.28 µs per slab, float / bf16 k ≤ 32) was **not** graduated: a second path for ~1 %.
2. **Zero-row sharing** (commit c3e0ed471d0): the reader's gated W1 + W3 help is the one path for every long_line_sort
   with zero rows; the old LONG_SORT_READER_ZERO_HELP knob and the LONG_SORT_ZERO_CHUNK path (+ SEM_ZERO_NEXT) deleted.
   One carve-out, measured: two-ended pulls only while zero rows are pending (`if (!zero_pending) {split by array}`),
   because unconditional two-ended pulls were +4.0 % on (32, 151936). test_aten_sort_long.py now dirties the outputs'
   DRAM before every op (fresh DRAM is zero: the padding check passed with no zero rows written at all).

### Whole op, focus cells (chip 0)
| cell | before | after | |
|---|---|---|---|
| hf_topp (logits) | 190.0, 185.7 µs | 146.7, 160.1, 147.5, 150.0, 145.4 µs (median **147.5**) | −20.6 % |
| hf_topk | 31.85, 31.80 µs | 25.58, 26.00, 25.54 µs (median **25.6**) | −19.5 % |
| moe_routing_1024 | 6.66 µs | 6.70 µs | flat (path untouched) |
After (hf_topp, median / slowest core, µs): phase A ends 32.7, sample sorts 55.3, search 73.3, pulls 98 / 117–130,
phase C 119.5 / 138–150, zero rows end 106 / ~135, writes 132 / 145–160. The slowest cores' zero rows and pulls are
again the bound (zero rows off: 129.8 µs, subagent); the three block sorts are now ~21 µs each.

### Guard set (one representative per kernel path × dtype, > 32 tiles; layout TILE / DRAM interleaved only)
| cell | regime | before ns | after ns | Δ |
|---|---|---|---|---|
| (4096, 64) | slab_sort | 30186 | 25244 | −16.4 % |
| (1024, 128) | resident 4 tiles | 39404 | 32044 | −18.7 % |
| (3, 2, 32, 512) | resident 16 tiles | 200327 | 154376 | −22.9 % |
| (1, 2048) golden sort_one_row | resident 64 tiles | 1172811 | 922228 | −21.4 % |
| (64, 2048) golden sort_2048 | resident 64 tiles | 1172727 | 922162 | −21.4 % |
| (1024, 128) k 8 golden moe_routing_1024 | topk_select | 6663 | 6700 | flat |
| (64, 1024) k 16 golden knn_16 | tournament | 220850 | 164099 | −25.7 % |
| (4, 2048) k 1000 golden topk_large_k | topk_via_sort | 1100075 | 869521 | −21.0 % |
| (4096, 2048) k 8 | topk_select 16 chunks | 148067 | 148340 | flat |
| (1, 151936) golden hf_topp | long_line_sort | 185671 | 146706 | −21.0 % |
| (8, 4096) | long_line_sort | 131017 | 81700 | −37.6 % |
| (1, 50257) | long_line_sort | 145746 | 96239 | −34.0 % |
| (64, 4096) | long_line_sort multi-round | 374661 | 227761 | −39.2 % |
| (1, 151936) k 20 golden hf_topk | long_line_topk | 31804 | 26001 | −18.2 % |
| (4, 32000) k 50 | long_line_topk | 34294 | 29082 | −15.2 % |
| (64, 4096) k 8 | long_line_topk multi-round | 43453 | 30816 | −29.1 % |
| (2, 5000) k 100 | long topk via long_line_sort | 124996 | 75857 | −39.3 % |
| (2, 1024, 16) d1 k 64 golden head_topk_tokens | down_columns topk | 213681 | 156644 | −26.7 % |
| (2048, 256) d0 | down_columns sort | 1147516 | 896375 | −21.9 % |
| (64, 64, 128) d0 | across_tiles | 628043 | 628070 | flat (cross_merge only: untouched) |
| (4096, 40) d0 | long_merge_split sort | 163117 | 145347 | −10.9 % |
| (4096, 40) d0 k 5 | long_merge_split topk | 59404 | 47282 | −20.4 % |
| golden attn_topk_32 bf16 | tournament, IO16 | 31247 | 25121 | −19.6 % |
| golden gpt2_sort_desc bf16 | long_line_sort | 161386 | 111749 | −30.8 % |
| golden llama_topk_50 bf16 | long_line_topk | 46510 | 41523 | −10.7 % |
| golden expert_argsort_long int32 | long_line_sort | 132236 | 82938 | −37.3 % |
| hf_topp on HF's top-p input | long_line_sort | 159407 | 148810 | −6.6 % |
No regression: every changed path faster, every untouched path within ±0.6 %. Golden 51/51 (before and after, and on
the committed tree); unit 396/396 (+ the long file's dirtied-DRAM padding check).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib sort / merge family; the lowest layer is the compute API `topk_local_sort`) | capability | a bitonic network over (key, position) DEST tile pairs with per-lane run directions: topk_local_sort takes ONE direction per call (the op needed 10 lane-reversal passes + 11 transposes per 2-tile sort), encodes every SFPLOAD/STORE address at run time (RISC-issue bound) and runs one load/store pass per merge step; its stable comparator's tie test is XOR/SETCC/XOR where Blackhole's SFPLE does it in one | 35502 (2-tile block sort, canonical) | 19263 | aten_sort_net.h:104 (`Net`), aten_sort_compute.cpp:1162 (`slab_block_network`) |
| same (`topk_local_sort` phases 0..5 / phase 5 steps 6..1) | capability | the same limits on the per-slab column sort and in-slab merge of every short regime | 7280 (one slab's column sort) | 4890 | aten_sort_compute.cpp:404-406 (`local_sort_slab`, `in_slab_merge`) |
| same (`topk_local_sort`, stable_sort = false) | capability | its unstable mode only orders canonical keys, whose halving encoding moves x's lowest bit into the position word (so the unstable order is wrong by one ULP); no entry point sorts raw sign-magnitude words with index tracking | 6689 (stable column sort, the only correct LLK option) | 2344 | aten_sort_compute.cpp:1378 (`RawNet::column_sort`), aten_sort_net.h:493 (`raw::dense_tile`) |
| no helper covers this (dataflow NoC: "would this write block") | capability | the reader's zero-row help must never sit blocked mid-issue when its run lands; no NoC helper / `Noc` method reports whether a write command would be accepted, so the gate reads `ncrisc_noc_nonposted_writes_sent` | 152.1 µs (ungated, 1 run: the reader 3–5 µs late to its run) | 152.9 µs (gated, median of 8) — effectively equal on the whole op; kept for the bounded lateness | aten_sort_dataflow_common.h:311 (`writes_sent`), aten_sort_long_reader.cpp:285 (`zero_help`) |

### Not done this round (next levers, measured where stated)
moe_routing_1024 line split (two cores per tile row: ≈ −0.5 µs estimated, Refinement 3); across_tiles / every short
cross-slab pass still use `cross_merge_face` with the XOR tie test (SFPLE would cut 2 of 8 cycles per vector CE; the
resident sorts' cross passes are ~30 % of their cycles; across_tiles stayed flat at 628 µs); the T ≥ 4 block sort;
hf_topp's remaining zero-row / pull tail on the bottom-right cores (zero rows off: 129.8 µs) and the sample sorts'
pre-sorted runs; hf_topk's collector (2.5 + 3.1 µs) and select (≈ 4.4 µs).

## Perf 2
- Date: 2026-12-05. Perf tournament round 2 of 2 (no SUPPORTED change). Blackhole p150b (110-core grid), DEVICE KERNEL
  DURATION = CSV col 19 of `run_safe_pytest.sh --profile` (the firmware span: moe_routing_1024 reads 7.46 µs there,
  6.7 µs as Perf 1's kernel-zone span), permanent zones on in every A/B, cells over 32 tiles only. Coordinator numbers on
  chip 0, subagent numbers on chip 1.
- Focus: the three cells feature_spec.py marks "perf target" (no `attention:` extras): **hf_topp** (1, 151936) f32 sort
  ascending (random logits, as the spec says), **hf_topk** (1, 151936) f32 topk k 20, **moe_routing_1024** (1024, 128) f32
  topk k 8 — all TILE / DRAM interleaved, in SUPPORTED. Secondary (after one idea per focus cell): the supported cells
  that kept most of the grid idle.
- Instrumentation: new permanent zones R-plan (Step 1), C-tk-sort32, R-sortwait (long topk), R-cocollect / R-cozero /
  W-cowait (collector core), R-pullend, W-zero2, R-w3bar, C-dense-row; every new path zoned.

### Measured breakdown (before; perf_experiments/p2_breakdown/*_zones.txt)
**hf_topp** 147.1 / 160.7 µs (zero rows removed: 130.4 µs). Serial chain, median core, µs: load 11.0, gate 2.3, phase A
block sort 19.7, samples 3.8, sample sort 19.6, pool + co-rank + splitter multicast 4.9, **search 13.2**, table 3.3,
**plan 5.7** (unzoned before: R-plan added), **pulls 15.9 (44.8 max)**, phase C sort 21.1, writes 8.8 (15.1 max). The zero
rows (38.9 MB of DRAM writes, ~81 % of the 512 GB/s peak at the median end) run 13.3 → 107.5 median / 136.3 max:
co-bound with the chain (the slowest cores' pulls and writes contend with them on NoC 1).
**hf_topk** 26.6 µs: reads land ≤ 11.2 (the DRAM request-rate floor, Refinement 6: excluded), column sort 2.4, RISC select
4.4, gather 0.4, collector 2.5 backlog + 3.1 merge + 1.0 write — a 14.5 µs serial tail after the reads.
**moe_routing_1024** 7.46 µs: 32 of 110 cores (one tile row each); reads 1.3, copy + transpose + top-8 network 3.2 (4
bundles × 8 groups), finish 0.3, pack + write 1.2.
Secondary: golden sort_one_row (1, 2048) 922.8 µs on ONE core (keys 217, 19 network passes 591, emit 112); sort_2048 922.7,
topk_large_k 870.1, (2048, 256) d0 896.9, (64, 64, 128) d0 628.6 µs on 1-8 cores.
Ranked by measured headroom (roofline-gated: the long reads at the DRAM request floor and, later, the zero rows at the
DRAM write limit were excluded as levers): moe's 78 idle cores; hf_topk's post-read tail; hf_topp's RISC exchange
(27 µs) + pulls, then (after it graduated) the zero-row tail; the one-core short regimes; the 2-tile block sort (3 per
hf_topp round, ~21 µs each, ~2× its compare-exchange issue floor).

### Portfolio (one perf-part-optimizer each, chip 1, sequential waves: one spare chip)
| idea | verdict | baseline → candidate (subagent, chip 1) | domain |
|---|---|---|---|
| `moe_face_split`: topk_select on half tile rows (faces 0-1 / 2-3), two x tiles' halves per DEST tile, 2 of 4 bundles | **WIN** | moe 6727 → 4821 ns (medians of 3); (4096, 2048) k 8 144287 → 125128; second_last (1024, 128) d0 25455 → 13777; bf16 (4096, 2048) 108588 → 83667 | every topk_select cell (last + second_last, f32 + bf16, k ≤ 8, partial rows / columns); flat (7040, 128); no exception |
| `hftopk_tail`: per-tile column sort overlapped with the reads, SFPU top-k reduction (32 → 8 → 1 runs), late ticket, sorted-heads walk, a dedicated collector core with shared thresholds | **WIN** | hf_topk 26346 → 22150 ns (medians of 3); bf16 38125 → 33551; int32 27620 → 24621 | every long_line_topk; int32 reduction **incorrect** (sentinel ties the bottom int32 class); walk with group < k **measured-regression** +10.3 % (llama_topk_50); collector core adding a round **measured-regression** +3.9 % ((32, 20480) k 8) |
| `hftopp_exchange`: rank-linear run copy, local-memory face-row index search, plan fused with the pulls, writer check-in + gate | **WIN** | hf_topp 148762 → 139759 ns (medians); zero rows removed 131.9 → 119.3 µs; search 12.8 → 8.3, plan + pulls 20.2 → 11.5 µs; HF top-p input 153718 → 127279 | every long_line_sort; no exception |
| `short_lines_split`: short lines onto the split regimes by a measured cost rule; new `dense_row` regime (one core per line) | **WIN** | sort_one_row 922253 → 32962, sort_2048 922129 → 37553, topk_large_k 869490 → 31053, knn_16 164143 → 12779, head_topk_tokens 156667 → 28694, (2048, 256) d0 896341 → 174113, (64, 64, 128) d0 628127 → 146452 | routed where the rule predicts a win; unconditional routing **measured-regression** on 2-tile lines ((4096, 64) 25 → 887 µs), many lines of ≤ 32 tiles ((1024, 128) 32 → 236; attn_topk_32 25 → 228), a second long_merge_split round ((2048, 2048) d0 929 → 989), bf16 64-tile lines at ≤ 110 tile rows (+3.7 %) |
| `hftopp_tail` (floated after the exchange graduated: the zero rows now set the end): output first, writer pulls only once its zero rows are done, W3 group barrier | **WIN** | hf_topp 145.0 → 129.4 µs (medians; spread 18 → 1.3 µs); int32 155.2 → 130.2 | every long_line_sort (dense_row's shared writer flat); no exception |
| `block_sort_v2`: the one-slab block sort network | **WIN (small)** | network split 19.2 µs: compare-exchanges 8.0, loads / stores 4.1, transposes 3.7 (near its floor); TTI dense canonicalize 2.66 → 1.49 µs per slab; 4-pass column sort −0.9 %; whole op sort_one_row 33009 → 31642 (both) / 31837 (canonicalize alone) | everywhere; TTI canonicalize **inexpressible** off Blackhole; "both" **measured-regression** +3.3 % (bimodal) on (4096, 2048), canonicalize alone −4.7 % there |
Menus (every variant in each experiment's results.jsonl): moe — `packed` (positions in the keys tile: one transpose + one
pack) 4661 ns, −3.3 % vs half, f32 last-dim only; `sparse` 5200; 1-tile chunks 4947. hftopk — ovl 25739, red 24891,
red_walk 24276, + collector core 23122, + shared τ 22839, + half τ + lane levels 22150; nulls: exact running first k
26881, SFPNOP after swaps 26746, rank 0's reader as co-collector 25050, 2-word kept entries 23346. hftopp_exchange —
face-row index + placement sentinels 127.2 (zero rows removed), published plan 125.7, linear copy 121.1, streamed
column 118.5-119.9 by help distance (2 / 4 / 8), 2-word plan entries flat, reader-only search 124.9, reader-only pulls
while pending worse, reads on two command buffers BLOCKED (hang). short_lines — long_line_sort at group 2 / 4 for short
lines 78.3 / 74.3 µs (dense_row 38.5, + reader index rows 33.0); long_merge_split R = 4 / 8 / 16 per shape.
hftopp_tail — zero rows alone (zw/) 116-128 µs however split (the DRAM write limit); rejected: cross-core zero-row
stealing 160.9 / 146.3, per-core gate 158.5, reader re-pulls 136.6, writer never pulls 131.1-131.8. block_sort_v2 —
interleaved independent CEs null, ADDR_MOD / INCRWC base advance +13.9 / +2.6 %, SFPLOADMACRO not buildable (index
tracking makes every key load overwrite LREG4..7: no registers left to overlap the next group's loads).

### What graduated (as wide as it is correct)
1. **topk_select half tile rows** (commit 2befc270e32): the one path for every topk_select cell; the whole-row path
   (4-bundle `select_chunk` / `select_finish`, `group_stage`, `bundle_groups`) deleted. No carve-out. `packed` not
   graduated (a second path for −3.3 %, f32 last dim only).
2. **long_line_topk tail** (commit b1a8ca73075): every long_line_topk. Carve-outs: int32 keeps its 32 runs (incorrect
   otherwise); group < k keeps the loser-tree collector (measured +10.3 %); the collector core only where it adds no
   round (measured +3.9 %). Widened past the subagent: its arbitrary group ≥ 8 minimum for the collector core dropped —
   (16, 8192) k 2 (group 4) measured flat with / without it (14818 / 14836 ns). The experiment's other variants and the
   8-run `reduce_top32` deleted; the long topk no longer calls the full column sort.
3. **long_line_sort exchange** (commit 2029521effa): every long_line_sort; the gallop search, the separate plan pass,
   `pull_pieces` / `pull_piece_pair` and the TASK_PULL / TASK_PULL2 tasks deleted. No carve-out (Perf 1's "two-ended
   pulls only while zero rows are pending" survives as: shared claim word while pending, else split by array).
4. **short lines on the split regimes** (commits be1497ff38a, baadd11f7bf): `route_short_lines` (host, after the
   grid-free `sort_geometry`) + the new `dense_row` regime. Carve-outs, each measured: 2-tile lines never route; on the
   last dim a short line routes only where the per-round cost rule predicts a win (the old regime measured faster on
   many lines of ≤ 32 tiles); other dims only when every unit gets ≥ 2 cores in one round; **topk_select down a column
   never routes** — found by the coordinator's guard set, not the subagent: (1024, 128) d0 k 8 measured 30.6 µs on
   long_merge_split vs 14.2 µs on topk_select's half rows. The regime of a short cell now depends on the grid.
5. **long_line_sort tail** (commit 0a6b5a8b321): every long_line_sort (the dense_row writer path flat). No carve-out.
6. **TTI dense canonicalize** (commit 93f1e576200): every full dense tile of the long block sorts (dense_row, phase A);
   carve-outs: the line's partial tile keeps the sfpi version (the TTI one assumes every position valid), non-Blackhole
   keeps it too (inexpressible). The 4-pass column sort not graduated (flat whole-op; with it (4096, 2048) measured
   +3.3 % bimodal).

### Whole op, focus cells (chip 0)
| cell | before | after | |
|---|---|---|---|
| hf_topp (logits) | 147.1, 160.7, 145.9 µs (median 147.1) | 128.8, 129.2, 130.1-131.0 µs (median ≈ 129.2) | −12 % |
| hf_topk | 26.6, 27.0 µs | 22.4, 23.0, 22.8 µs | −15.8 % |
| moe_routing_1024 | 7.46, 7.46, 7.63 µs | 5.62, 5.64, 5.67 µs | −25 % |
After (hf_topp): the zero rows run at the DRAM write limit (~116-128 µs measured alone) and now end the op — the
last zero rows and the last final writes finish together at ~128 µs. hf_topk: the reads (DRAM request floor, 11 µs) are
now about half of the op.

### Guard set (one representative per kernel path × dtype, > 32 tiles, TILE / DRAM interleaved; test_aten_sort_perf_guard.py; before = commit 5180ced18bb, after = HEAD, one run each, chip 0)
| cell | regime (after) | before ns | after ns | Δ |
|---|---|---|---|---|
| moe_routing_1024 | topk_select | 7633 | 5665 | −25.8 % |
| (4096, 2048) k 8 | topk_select | 148791 | 125700 | −15.5 % |
| (4096, 2048) k 8 bf16 | topk_select | 109039 | 84314 | −22.7 % |
| (1024, 128) d0 k 8 | topk_select (second_last) | 25914 | 14250 | −45.0 % |
| hf_topk | long_line_topk | 27034 | 22775 | −15.8 % |
| hf_topk bf16 | long_line_topk | 38761 | 34438 | −11.2 % |
| hf_topk int32 | long_line_topk | 30475 | 29371 | −3.6 % |
| (1, 151936) k 64 smallest | long_line_topk | 40729 | 41421 | +1.7 % (noise) |
| llama_topk_50 bf16 | long_line_topk (loser tree) | 42656 | 40620 | −4.8 % |
| (32, 20480) k 8 | long_line_topk | 53169 | 53761 | +1.1 % (noise) |
| (16, 8192) k 2 | long_line_topk (collector core) | 14956 | 15108 | +1.0 % (noise) |
| (64, 4096) k 8 | long_line_topk | 31329 | 30470 | −2.7 % |
| hf_topp | long_line_sort | 145903 | 129239 | −11.4 % |
| gpt2_sort_desc bf16 | long_line_sort | 112512 | 108744 | −3.3 % |
| expert_argsort_long int32 | long_line_sort | 83561 | 80724 | −3.4 % |
| (8, 4096) | long_line_sort | 82576 | 80535 | −2.5 % |
| (64, 4096) | long_line_sort multi-round | 228647 | 221299 | −3.2 % |
| (2, 5000) k 100 | long_line_sort | 76493 | 74560 | −2.5 % |
| (4096, 64) | slab_sort | 25544 | 25614 | flat |
| (1024, 128) | resident 4 tiles | 32894 | 32843 | flat |
| (3, 2, 32, 512) | dense_row (was resident 16) | 154890 | 55107 | −64.4 % |
| golden sort_one_row (1, 2048) | dense_row (was resident 64) | 922879 | 32447 | −96.5 % |
| golden sort_2048 (64, 2048) | dense_row | 922728 | 37126 | −96.0 % |
| golden knn_16 | long_line_topk (was tournament) | 164718 | 13616 | −91.7 % |
| golden topk_large_k | dense_row (was topk_via_sort) | 870122 | 30484 | −96.5 % |
| golden attn_topk_32 bf16 | tournament (not routed) | 25967 | 26012 | flat |
| golden head_topk_tokens | long_merge_split (was down_columns) | 157264 | 29493 | −81.2 % |
| (2048, 256) d0 | long_merge_split (was down_columns) | 896979 | 172194 | −80.8 % |
| (64, 64, 128) d0 | long_merge_split (was across_tiles) | 628647 | 144390 | −77.0 % |
| (4096, 40) d0 | long_merge_split | 146797 | 145627 | flat |
| (4096, 40) d0 k 5 | long_merge_split topk | 47501 | 47211 | flat |
No regression beyond the noise band (largest +1.7 %). Golden 51/51 and unit 436/436 on the committed tree; every
graduation also passed a dirtied-DRAM `check_sort` probe of its regime's edge cases (special values, ties, int32
extremes, partial rows, multi-round, small groups).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib topk / select family; the LLK entry points `topk_local_sort` / `topk_merge` / `topk_rebuild`) | capability | a top-8 select over HALF a tile row with two x tiles' halves per DEST tile: the LLK calls take a whole 2-tile slab per call with run-time DEST addresses and one direction, so they cannot run 2 of 4 bundles over a half-packed tile pair, nor generate positions in registers | — (inexpressible; the previous raw whole-row path 6727) | 4821 (moe_routing_1024, whole op) | aten_sort_sfpu.h:626 (`sel::half_stage`), aten_sort_compute.cpp:879 (`select_chunk`) |
| no helper covers this (kernel_lib sort / merge family; LLK `topk_local_sort` / `topk_merge`) | capability | a cross-column TOP-K REDUCTION of 32 sorted column runs to 8 / 1 with per-lane run directions: the LLK merges whole 2-tile slabs in one direction per call and has no lane-column step (here SFPSHFT2 SUBVEC_SHFLROR1 rotations + per-lane sign flips, index tracking off because the shuffles do not move tracked positions) | — (inexpressible; without the reduction, all else equal: 25739) | 24891 (hf_topk, whole op, reduction alone; 22150 with the collector changes) | aten_sort_net.h:312 (`sort32_tile`), :347 (lane levels), :456 (`reduce_top32_one`), aten_sort_compute.cpp:1472 |
| no helper covers this (kernel_lib dataflow: no gather of placed variable-length pieces, no RISC search of an L1 run) | capability | the bucket's pieces are placed greedily by 16-B class and pulled as they are placed (one stateful `noc_async_read_with_state` per array), and the splitter lower bounds are searched in local memory: no helper takes a per-piece (core, source, length, destination) plan or searches L1 | 148762 (Perf 1's hand-written plan + gallop search, hf_topp) | 139759 (hf_topp, whole op) | aten_sort_long_reader.cpp:625 (fused plan + pulls), aten_sort_dataflow_common.h:255 (`splitter_bounds_lin`), :301 (`pull_pair_lin`) |
| no helper covers this (kernel_lib has no key / position canonicalize; the op-local sfpi `canonicalize_dense_tile`) | capability | a 2-output (key, position word) canonicalize with compile-time position offsets: the sfpi version builds a 32-bit position constant per vector at run time and re-runs the sentinel / class tests with v_if chains (~56 cycles / vector vs ~28 TTI); SFPSHFT's copy-shift mode exists on Blackhole only | 2661 per slab (sfpi) | 1490 per slab (TTI); sort_one_row 33607 → 32384 whole op | aten_sort_dense_canon.h:111 (`canon_dense_full`), aten_sort_compute.cpp:1161 |
Reused, not new: the writer's NoC-1 gate reads `aten_sort::writes_sent()` (Perf 1's row: no NoC helper reports whether
a write would block). The collector core, the output-first zero rows, the W3 barrier (Semaphore + the multicast helper)
and dense_row (the op's own dense-load helpers) add no bypass.

### Not done this round (next levers, measured where stated)
hf_topp now ends at the zero rows' DRAM write limit (~128 µs; only a different output strategy moves it); the TTI
restore (≈ −0.3 µs per restored block) and the TTI canonicalize for the short regimes' `canonicalize_tile_face`
(block_sort_v2, not built); the 4-pass column sort (−3 % per column sort, flat whole-op); splitting the bucket
placement over both RISCs (hftopp_exchange: the reader's column read + placement, ~10.5 µs, is now the pull stage's
floor); hf_topk's reads (the DRAM request-rate floor) are now half of the op; `topk_select`'s `packed` variant (−3.3 %).
