# Verification Report: aten_gather

Phase 0 — regime `row_gather` (token embedding: bfloat16 TILE table, one ids row, `D % 32 == 0`). Blackhole p150b,
11×10 grid. Verified 2026-12-04.

## Code Review

### Fixed
- **`out_depth` was a collapsed knob (writer).** The writer reused an output slot after `noc_async_writes_flushed`,
  which waits for *every* outstanding write on the NoC. The previous tile's write (issued just before) was therefore
  always flushed before the next tile started. `cb_output_tiles`' second slot was never live while the first drained,
  and `OUT_DEPTH = 2` behaved exactly like 1, against the design's "assemble tile k+1 while tile k's write drains".
  Each tile write is now tagged with its slot's own write transaction id (`noc_async_write_one_packet_with_trid`, trid
  = slot + 1 on NoC1), and a slot waits only for its own previous write (`noc_async_write_flushed_with_trid`). The
  sticky packet tag is cleared at kernel end (`noc_async_write_set_trid(0)`, mirroring the reader's read-trid reset).
  Host and kernel both bound `OUT_DEPTH ≤ NOC_MAX_TRANSACTION_ID`. On Blackhole the output-slot zero fill is a loopback
  *read* (`noc_zero_l1.inl`), so it never touches the write command buffer. Verified with acceptance 18/18 under `--dev`
  (watcher + NoC sanitizer) and the golden suite. Perf is neutral, as expected: the writer is not the bound in the
  request-bound regime. Device ns (2nd call), before → after: decode 2032 → 2029; prefill 13702 → 14074 / 13833;
  OPT 199252 → 190876 / 191136; RoBERTa 5548 → 5510 / 5621. All within the 2–3 % noise band. `out_depth` is now a real
  knob for later perf work. The ledger row and symbol table were updated.
- **New test: program-cache hits across shapes** (`test_aten_gather_cache_shapes.py`). The generic-op hash covers CT
  args, core ranges and CB sizes, never RT values. `row_gather`'s CT args are dtype geometry only, so calls that differ
  only in V (clamp bound), T or D map to one cache entry whenever their output tile counts give the same rectangle. The
  acceptance test only covered a hit with new ids. The new test runs three same-hash calls (V 1000 → 5000, then T
  64 → 50) and two full-grid calls (D 1024 → 256) under one program. It asserts that the hit really happened and that
  the results are bit-exact. Passes.
- **New test: precision baseline** (`test_aten_gather_precision_baseline.py`): see below.

### Checked, no change needed
- **Registry wiring**: `INPUT_TAGGERS` (verbatim from the prompt, `(inputs, axes)` signatures, declared in order mode
  → dim_kind → index_rows → alignment), `SUPPORTED` (all six TARGET axes), `EXCLUSIONS = []`, and `validate()`
  (contract `ValueError` → SUPPORTED `UnsupportedAxisValue` → EXCLUSIONS `ExcludedCell`). `aten_gather()` calls
  `validate()` first. No `INVALID` in the op file.
- **Kernels**: `void kernel_main()`, `api/dataflow/dataflow_api.h` includes, `TensorAccessor` throughout (no
  `InterleavedAddrGen`). CB sync: `cb_staging` push = pop (one page per row group, ragged pages keep the nominal page).
  `cb_ids` and `cb_output_tiles` are kernel-private rings with no handshake. The reader's sliding window (page k →
  slot `k mod depth`, trid `ids_depth + k mod depth + 1`, push only after its trid wait) is correct. `reserve(in_flight
  + 1)` equals "the writer popped page k − depth". The drain count `min(k, depth)` is right.
- **Blackhole cache coherence**: the reader's ids RISC loads follow `noc_async_read_barrier_with_trid`, which
  invalidates the L1 cache. The writer calls `invalidate_l1_cache()` after `cb_wait_front` before reading the NCRISC-
  written header (the implementer's fix; `cb_wait_front` does not fence the cache).
- **Helper usage**: `dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid` / `local_addr` are used
  where they apply. The rejected helpers (`set_read_state` / `read_with_state` with a fixed source, `zero_tile` with
  whole-tile scope, compute `copy` changing bits) are justified in `op_design.md`. No multicast exists in the built
  regime, so the mcast helper is not applicable.
- **Blocking-model fidelity / DRY**: every block knob is one host constant passed as a CT arg (`STAGING_ROWS`,
  `IDS_DEPTH`, `STAGING_DEPTH` derived from `STAGING_ROWS` and capped by the trid ring, `OUT_DEPTH`). CB page counts
  and the kernels' loop bounds derive from those same CT args. No CB scales with V, T or D. Block extents are derived
  on device from RT args (segment = this core's tiles of one output tile row; `block_rows = valid_rows(R)`). The
  `32` / `16` literals are tile/face geometry, not extents.
- **Expression**: ids fetch and row resolution happen once per block (segment). The reader retires one trid and pushes
  once per 8-row staging page; the writer waits, barriers and pops once per page, and writes once per tile. There is no
  per-row handshake. The 8-row staging quantum (vs the design's one page per tile) is a measured departure (sweep
  32/16/8/4/2 → 15.0/14.8/14.5/15.6/17.6 µs on prefill) recorded in the ledger and changelog.
- **Performance conformance**: the grid is filled (`min(N_tiles, 110)` cores on one rectangle; 8×4 decode … 11×10).
  Both dataflow halves are batched: the reader keeps up to `STAGING_DEPTH − 1` pages of reads in flight behind trids,
  and the writer writes whole tiles. Reads go on NoC0 and writes on NoC1, with a row-wise split. The bottom-up walk is
  a measured departure.

### Prompt rules (`eval/prompts/aten_gather.txt` § Rules) — all MUSTs hold for the supported surface
| Rule | Status |
|---|---|
| one program per call, no other ttnn op, no host round trip | ✓ one `ttnn.generic_op`; output via `allocate_tensor_on_device` |
| x read as stored, only the selected rows (spans), never whole table tiles | ✓ one 544-B span per (row, table tile) |
| bit-exact, no unpacker / packer path | ✓ no compute kernel; precision baseline exact, special bit patterns included |
| zeros in output padding; x padding never reaches the output; index padding never used | ✓ padding rows zeroed per partial tile; only `valid_rows(R)` ids read; the span's other rows are never moved |
| clamp every entry before it addresses memory | ✓ signed clamp in `resolve_rows_block`; acceptance runs −1, V, 2^31−1, −2^31 |
| program-cache hit on new index values | ✓ acceptance test; now also across same-hash shapes (new test) |
| output: mode's shape, x's dtype, TILE, memory_config, new buffer | ✓ (DRAM and L1 interleaved tested) |

No soft ("prefer / consider") rules are present in the prompt.

## Registry Conformance
- `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` and `validate()` are present and correctly wired in
  `ttnn/ttnn/operations/aten_gather/aten_gather.py`. The op file does **not** declare `INVALID`.
- No auto-fixes to SUPPORTED were needed (no XPASS).
- **INVALID audit** (`eval/golden_tests/aten_gather/feature_spec.py`): `INVALID = []`, which is well-formed. `mode`
  rides in the inputs tuple and is never iterated, so tag combinations no call can make (embedding × cols / outer,
  index_select × many) never arise and need no entry. There are no cross-tensor entries. The canonical bf8b + ROW_MAJOR
  entry is not applicable: TARGET has neither bfloat8_b nor ROW_MAJOR. The op is not norm-like, so there is no
  no-weight canonicalization.

## L1 Ledger Audit
- **Ledger currency**: the three rows (`cb_ids`, `cb_staging`, `cb_output_tiles`) match the three declared CBs, and
  the size expressions match the allocation. The golden run's measured L1 peak is **43,648 B per core**, exactly the
  ledger's closed form. Updated for the writer fix: `cb_output_tiles`' lifetime column and `out_depth`'s bound in the
  symbol table.
- **Capacity vs live set**: `cb_staging` slots are 576 B for 64 B moved, and `cb_ids` pages are 1088 B for ≤ 128 B
  used. Both are justified by the single-request transfer quantum (one 544-B span reaches both face rows; one span
  reaches both ids face rows) plus the 64-B DRAM congruence shift. These are valid mechanism reasons. `cb_output_tiles`
  had a live set of 1 under a capacity of 2 (the collapsed `out_depth` above); **fixed in place**. Under-scaling: none
  (every buffer streams over `out_tile_col`; spans of `tile_row_rows` are bounded by 32).
- **Page format vs DEST**: no compute kernel and no DEST. Every page is a dataflow-only raw-byte payload. N/A.
- **Disjoint lifetimes**: every `Shares with / why not` cell gives a concrete reason (concurrent lifetimes across the
  pipelined segments, different kernels). No findings.
- **Bounds / closed form**: no op dimension appears in any capacity expression. Every symbol is bounded (trid ring
  `ids_depth + staging_depth ≤ 15`, `out_depth ≤ 15`, `staging_rows ≤ 32`).
- **Data-movement budget**: present for prefill and decode and consistent with the implemented split. x is read as one
  span per (output row, table tile) with no re-read; ids are read once per core-segment; output is written once. The
  cheapest-traffic split (output-tile split + `ids_broadcast`) is a `deferred` row with a positive reason (latency of
  the first dependent step; ≤ 3 % of requests). Per the queue rules a deferred reuse-shared broadcast is settled by
  building it, so it is filed as **Refinement 6**.
- **Block-size defaults**: interleaved → the full grid first (`min(N_tiles, 110)`), then the coarsest block (the whole
  segment = every tile the core owns in the tile row). The finer streaming quantum (8-row pages) is justified by
  measurement, not by a budget solve (there is none; the footprint is ~3 % of L1).
- **Per-core footprint**: `F = ids_depth · ids_span_bytes + staging_depth · (HEADER_BYTES + staging_rows · slot_bytes)
  + out_depth · tile_bytes` = 2·1088 + 8·4672 + 2·2048 = 43,648 B (bf16). The `staging_depth` term dominates and scales
  with `staging_rows · staging_depth` (capped by the trid ring at ≈ 59 KiB). `out_depth` scales with `tile_bytes`
  (×2 in 4-byte dtypes; 78.6 KiB total). Nothing scales with V, T or D.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_gather/test_aten_gather_precision_baseline.py`: randn bfloat16 tables
(the first shape adds NaN payloads, ±inf, −0.0, subnormals and the largest finite value on every 7th element), random
ids, x padding = NaN.

| Shape (table × ids) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP max | got/true ratio p5 / p50 / p95 |
|-------|-----|-------------|--------------|------------------|---------|------|
| (64, 128) × (1, 64), special bits | 1.000000 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (1000, 256) × (1, 64) | 1.000000 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (514, 768) × (1, 50) (partial tile rows) | 1.000000 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (151936, 1024) × (1, 128) (Qwen3 prefill) | 1.000000 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |

**Assessment**: bit-exact on every element. The output tile padding is zero, and NaN stays NaN. This is what a pure
data-movement op with no unpacker / packer path should give. The ratio check finds no scale signature.
**Recommended tolerances**: exact (the golden `helpers.check_exact` compares bits; no PCC / RMS tolerance applies).

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_gather/` → `python3 -m eval.verify_supported` (final run, after the
writer fix; artifact copied to `ttnn/ttnn/operations/aten_gather/verifier_report.json`):

- supported_pass: 8 (roberta_positions [cartesian], qwen3_decode, qwen3_prefill, clip_ids_1d, opt_positions,
  test_repeated_indices[embedding-two_ids], test_first_and_last_rows[qwen3_embedding],
  test_special_values[bfloat16-embedding])
- xfail_expected: 36 (each mapped to a refinement: R1 → 11, R2 → 9, R4 → 16)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1, `test_regression.py::test_invalid_call_raises_value_error`. This is **not an op failure**. The
  runner exports `EVAL_CAPTURE_L1=1`, and `eval/l1_profiling.py::capture_for_item` raises `L1ProfilingError:
  peak_total=0` for any test whose body dispatches no device program. This test correctly raises `ValueError` before
  any dispatch for all 13 malformed calls, so its L1 peak is 0 by construction. It passes standalone (`run_safe_pytest.sh
  --dev …::test_invalid_call_raises_value_error` → 1 passed). The implementer's "9 passed" golden count predates this
  harness capture. **Harness finding for the eval maintainers**: contract-only tests (no graded dispatch) should be
  exempt from the positive-peak requirement. The op cannot fix this without dispatching a program for an invalid call,
  which would itself violate the contract.

TARGET − SUPPORTED coverage: dtype {float32, int32} → R4; mode {index_select} → R1, {gather} → R2; dim_kind
{cols, outer} → R1 (and R2); index_rows {many} → R1; alignment {non_aligned} → R4; layout: nothing missing. No value is
left unqueued.

## Performance (measured, Blackhole p150b)

| Target (prompt § Performance) | Gate | Device kernel time (2nd call) | Per call in a replayed trace | Status |
|---|---|---|---|---|
| Qwen3 decode, (1, 1) ids → 32 tiles on 8×4 | ≤ 3 µs device, ≤ 4 µs trace | 2.03–2.08 µs | 2.80 µs | met |
| Qwen3 prefill, (1, 128) ids → 128 tiles on 11×10 | ≤ 12.7 µs both | 13.4–14.1 µs | 14.05 µs | **not met** (+6–11 %) → R3, R6 |
| Top-p value gather (`topp_sort`, float32) | ≤ 140 µs both | — (unsupported until R4) | — | → R5 |
| OPT positions (no gate) | — | 185–199 µs (request floor ≈ 182 µs) | — | — |
| RoBERTa positions (no gate) | — | 5.5–5.7 µs | — | — |

Trace methodology: `tests/ttnn/unit_tests/operations/aten_gather/probes/trace_per_call_probe.py` captures 20 calls
per trace and replays 200 times. Its `ttnn.clone((1, 1, 1024))` control gives 3.44 µs, against the prompt's 3.33 µs
reference. **Capturing one call per trace measures host enqueue, not the op**: 6.0 µs for decode and 20.3 µs for
prefill.

## Recommendations
- **Queue order and why** (details in `op_requirements.md`). R1 (index_select on every dim + ids of several rows) and
  R2 (gather on every dim) build the new reader kinds first, which is the structural work. R3 is the prefill perf phase
  (T1/T2 knobs; the perf-1 target's whole contract is already in SUPPORTED, so R1/R2 needed no anchoring). R4
  (float32 / int32 + non_aligned) extends every regime once and lands `topp_sort`'s float32 contract right before R5.
  R5 is the T3 vocabulary-row multicast for `topp_sort`. R6 builds and measures the deferred `ids_broadcast`. R7 is
  the decode tail (gates already met; ≈ 0.5 µs headroom to a clone of the output). Ordering deviates from the prompt's
  R3 (dtype) → R4 (non_aligned): the two are bundled (they share `outer_partial` / `topk_sampling`, and dtype alone is
  under-sized for a data-movement op whose dtype geometry is already CT-derived).
- **A slower path must not slow a passing one** (prompt rule). Every generality refinement's Done-when carries the
  Phase 0 perf cells as a guard.
- **`op_design.md` CB table is stale vs. the build**: it shows `cb_staging` as 18,560 B × 2 pages, while the build
  uses 4,672 B × 8 pages (`STAGING_ROWS = 8`). `l1_ledger.md` is current and authoritative. The next refinement that
  touches the design should fix the table.
- **`resident_table`** (deferred regime row) is the natural fit for `t5_bias`, whose table is 1 tile. Noted in R4 as
  optional.
- **Harness / tooling friction** (not op issues): (1) the L1-capture failure on contract-only tests above;
  (2) the profiler CSV column layout varies between runs (with / without `OP CODE`), so read `DEVICE KERNEL DURATION
  [ns]` by header name. The implementer's breadcrumb already records this, and it reproduced here.
