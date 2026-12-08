# Verification Report: gen_group_norm

Board: Blackhole, 11 x 10 worker grid (110 cores). Results directory of the final golden run: `/tmp/ggn_verify_results/` (`verifier_report.json`, `test_results.json`, `junit.xml`; not committed).

## Code Review

Fixed in this pass:

| # | Finding | Fix |
|---|---------|-----|
| 1 | **CB inventory stated twice (DRY, L1 bound).** The BB-05 regime predicate (`l1_bytes_per_core` in `_build_plan`) was a hand-written closed form, and the program's `CBDescriptor` list in the program descriptor was a second, independent statement of the same eleven allocations. A refinement that resized one CB would have left the predicate checking a footprint the program no longer allocates. | One `cb_inventory(...)` in `gen_group_norm_program_descriptor.py` returns `(pages, dtype, [CB ids])` per allocation. The plan computes `l1_bytes_per_core = cb_inventory_bytes(inventory)` and carries the list as `plan["cb_inventory"]`; `create_program_descriptor` builds its `CBDescriptor`s from that same list. Measured after the change: plan and graph-captured CB bytes are equal (see L1 Ledger Audit). |
| 2 | **Derived rendezvous counts restated in three kernels.** `handoff_tiles = 2 * block_width_tiles`, `gather_tiles = 2 * gather_tiles_per_col * block_width_tiles`, `num_stats = 2` and `spread_matrices = 2` were re-derived or re-stated in the reader, the compute kernel and the writer, and again on the host as CB capacities. | `NUM_STATS` and `SPREAD_MATRICES` are defined once on the host; `num_stats`, `handoff_tiles`, `gather_tiles`, `spread_matrices` are named compile-time arguments that the three kernels read. `mcast_send_tiles` is derived from `NUM_STATS`. |
| 3 | **Second set of compute-config defaults.** `_resolve_compute_config` fell back to literals (`HiFi4`, `math_approx_mode=False`, ...) for a config object without the field; `math_approx_mode=False` disagreed with the factory. The op spec allows one default only. | Missing fields fall back to `default_compute_kernel_config(dtype, use_welford)`. |

Checked and left as built:

- **Prompt rules (MUST / MUST NOT)**: one program per call (`device_num_programs == 1` on every passing cell); no other ttnn op is called (zero volume allocates the output and dispatches nothing); weight / bias are read in the native packing of the channel split `n` (validated on the host; for an interleaved input every valid `n` gives the same stick-to-tile-column map); masks are validated and never read; the variance is centred (`s - e^2` on pivot-centred data, large-offset acceptance cases pass at float32 offset 1000 and bf16 offset 100); the default config comes from the one factory; every kernel ends with its barriers taken (reader read barrier, writer `async_full_barrier`); the plan report exists and the program is built from it; the program description is memoised with buffer addresses patched per call. No violation found.
- **Design conformance**: algorithm, phase ownership, core split and the cross-core combine match `op_design.md`. The split fills the grid (110 of 110 cores on the flagged shape, 32 of 110 where a sample has 32 tile rows), both dataflow halves are batched (`load_batch_tiles` / `store_batch_tiles` per barrier), the output CB is double-buffered. One departure from the design, already recorded by the implementer: a float32 input is centred in DEST (`UnpackToDestFp32` + SFPU subtract) instead of on the FPU, because FPU operand intake truncates the mantissa and lost the spread of a group with a large mean.
- **Blocking-model fidelity**: every knob (`BLOCK_SAMPLES`, `MIN_BLOCK_ROWS_TILES`, `PIVOT_ROWS_TILES`, `LOAD_BATCH_TILES_MAX`, `STORE_BATCH_TILES_MAX`, `OUTPUT_DEPTH_BATCHES`, block rows / width / column start, `gather_tiles_per_col`) is a host constant or plan value threaded as a compile-time or runtime argument. No CB is unconditionally sized to an op dimension: the resident block is predicate-guarded (refusal on the host, the streaming fallback `streamed_two_pass` is a deferred regime row). No half-turned split: each core runs one block that is its whole assignment. Expression: reader, compute and writer each handle the block as a block (batched barriers, whole-block helper invocations).
- **Helper usage**: the compute kernel is helpers only (`reduce`, `eltwise_chain`, `sub`, `copy`, `matmul_block`); the multicast uses `ttnn.Mcast` + `McastArgs`. The raw rows (interleaved page streaming through `TensorAccessor`, the many-to-one gather with a semaphore, the spread-matrix fill, sticks placed as tile rows) have no matching helper; the design's rejection table holds.
- **Correctness items**: CB push / wait counts balance per block; `TensorAccessor` throughout; `void kernel_main()`; `api/dataflow/...` include paths.

Deferred, with reason:

- **Mesh device** (campaign rule): the host takes the device from the tensor, but root coordinates and buffer addresses are resolved once per call for one device. This board is a single chip, so a multi-device mesh could not be exercised here. Finding only.
- `_VALIDATED` and `_PROGRAMS` grow without bound over distinct call signatures. Not a correctness issue.

## Registry Conformance

- Confirmed in `gen_group_norm.py`: `INPUT_TAGGERS` (`num_groups`, `alignment`, `group_alignment`, in that order, each `(inputs, axes)`), `SUPPORTED` (all 19 axes of `feature_spec.TARGET`), `EXCLUSIONS` (`{dtype: float32, fp32_dest_acc_en: False}`), `validate()` (malformed call -> `ValueError`, then SUPPORTED per axis -> `UnsupportedAxisValue`, then EXCLUSIONS -> `ExcludedCell`). The entry point validates before any plan or program work; the result is cached per call signature, which the op spec allows. The op file does not declare `INVALID`.
- No SUPPORTED auto-fix was needed: `xpass_drift` is 0.
- INVALID audit (`feature_spec.py`): well-formed. The `"none"` affine sentinel is canonicalised both ways. The bf8b + ROW_MAJOR entry does not apply (TARGET has no bfloat8_b; the native op refuses it and `test_validation.py` covers the refusal). Entries that couple the input's placement with the output's (`memory_layout` x `output_memory`, `inplace` x `output_layout`) describe two tensors, but each carries its documented coupling in the native op (the sharded program writes the output into the input's shard spec; in place needs one layout). No entry encodes "not built yet".

Golden-suite harness findings (read-only files, for the suite owner):

1. `eval/golden_tests/gen_group_norm/test_regression.py`: `_axes()` omits `num_groups`, so all 9 tests raise `TypeError: run_gen_group_norm() missing 1 required keyword-only argument: 'num_groups'` before reaching the op. The same value domains are exercised against the torch reference in `test_gen_group_norm_debug.py` (constant group, per-sample scales, epsilon inside the square root) and in the acceptance test (large offset); all pass.
2. Under `eval_test_runner.sh` (L1 capture on), 15 of 17 `test_validation.py` tests and both `test_rank_edges.py::test_zero_volume` cases fail with `L1ProfilingError: L1 profiling returned peak_total=0`: the op correctly refuses on the host, or returns the empty tensor, without building a program, and the profiler requires a positive CB peak. Run through `scripts/run_safe_pytest.sh` (no L1 capture) all 19 pass.

These 26 tests are the runner's "26 failed"; the verifier CLI files them (with the 2 passing validation tests) under `no_axes_found`, not under a loud category.

## L1 Ledger Audit

- **Ledger currency**: the 12 CB ids (11 allocations, `cb_input_tiles` / `cb_centred_tiles` aliased) match the declared CBs; every size expression matches the allocation. Since fix 1 the ledger's closed form, the predicate and the allocation are one expression. Measured with `ttnn.graph.extract_resource_usage_per_core` around the op alone: (1,1,16384,256) bf16 = 432128 B, (1,1,65536,128) bf16 = 333824 B, both equal to `plan["l1_bytes_per_core"]`; the small golden cells match too (38912 B for (1,1,32,32) bf16). The ledger now records this.
- **`device_l1_peak_bytes` in the golden results is not the op's footprint for cells with the native second check**: the capture window also holds the native `ttnn.group_norm` program. The 944128 B recorded for (1,1,65536,128) is that program; this op uses 333824 B there. BB-05 holds for every supported shape (largest: 534528 B, float32 (1,1,1024,256) with float32 affine).
- **Size vs live set**: no unexplained excess. `cb_output_tiles` is twice its live set by the depth knob. Under: no buffer spans an axis its capacity does not scale with.
- **Page format vs DEST width**: stat CBs follow the DEST width (no wide page under 16-bit DEST). `cb_affine_rows` may be Float32 under 16-bit DEST: a dataflow payload that never went through DEST. One "under" case, accepted with a mechanism reason: with a bf16 input and fp32 DEST, `cb_centred_tiles` stores `d = x - pivot` at bf16. It is the working copy of the input at the input's and output's own precision, the moments and the normalisation read the same stored `d` (so the statistics are consistent with what is normalised), and a wide page would double the dominant L1 term. Measured cost: none visible (bf16 + fp32 DEST cells: relative RMS 0.0026-0.0041 against a 0.04 limit).
- **Disjoint lifetimes**: every pair has a stated reason (page size differs, opposite direction, remote writers overlap).
- **Finding, folded into Refinement 2**: `cb_pivot_src_tiles`, `cb_affine_rows`, `cb_group_spread`, `cb_gather` are allocated on every core for address identity and used on roots only: `(pivot_rows_tiles + 2 + 2 * Kt) * Wb + 2` pages, 90 of 211 on the flagged case. Inside the budget for every Phase 0 shape; it matters once resident shards share L1.
- **Bounds / closed form**: every symbol has a bound and a predicate; the total is closed-form.
- **Data-movement budget**: present and consistent with the code (input once plus the pivot rows re-read per group root; output once; weight / bias once per root; three small cross-core transfers per group). The cheapest-traffic split considered is the one implemented; the cheaper-occupancy alternatives are regime rows with reasons.
- **Block-size defaults**: held (interleaved: work spread over the whole grid, then one block per core = the coarsest block; it fits L1 for every golden shape).
- **Per-core footprint**: `R*Wb*T_in + OUTPUT_DEPTH_BATCHES*store_batch_tiles*T_out + pivot_rows_tiles*Wb*T_in + 2*Wb*T_aff + 2048 + 2*T_stat + (8 + 2*Kt)*Wb*T_stat`. The first term scales with `block_rows_tiles`; all but the output window and the constants scale with `block_width_tiles`; the gather term with the cores of a group.

## Precision Baseline

`tests/ttnn/unit_tests/operations/gen_group_norm/test_gen_group_norm_precision_baseline.py`, weight + bias, epsilon 1e-6, HiFi4, `math_approx_mode=False`, `torch.randn` input. Ratio = got / true over references above 5% of the reference std.

| Shape (G) | dtype, DEST | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Ratio median (p5 .. p95) |
|-----------|-------------|-----|-------------|--------------|------------------|--------------------------|
| (1,1,32,32) (1) | bf16, 16-bit | 0.9999854 | 0.0313 | 0.00547 | 0.00557 | 1.00000 (0.9867 .. 1.0185) |
| (1,1,32,32) (1) | bf16, fp32 | 0.9999970 | 0.0313 | 0.00159 | 0.00259 | 1.00000 (0.9926 .. 1.0063) |
| (1,1,32,32) (1) | fp32, fp32 | 0.9999998 | 0.0089 | 0.00092 | 0.00089 | 0.99944 (0.9972 .. 1.0007) |
| (4,1,256,64) (2) | bf16, 16-bit | 0.9999887 | 0.0625 | 0.00336 | 0.00483 | 1.00000 (0.9870 .. 1.0138) |
| (4,1,256,64) (2) | bf16, fp32 | 0.9999960 | 0.0625 | 0.00155 | 0.00302 | 1.00000 (0.9925 .. 1.0065) |
| (4,1,256,64) (2) | fp32, fp32 | 0.9999998 | 0.0107 | 0.00061 | 0.00070 | 0.99949 (0.9976 .. 1.0009) |
| (1,1,1024,256) (16) | bf16, 16-bit | 0.9999909 | 0.0938 | 0.00328 | 0.00428 | 1.00000 (0.9900 .. 1.0100) |
| (1,1,1024,256) (16) | bf16, fp32 | 0.9999965 | 0.0625 | 0.00148 | 0.00278 | 1.00000 (0.9930 .. 1.0056) |
| (1,1,1024,256) (16) | fp32, fp32 | 0.9999998 | 0.0168 | 0.00074 | 0.00073 | 0.99944 (0.9978 .. 1.0007) |
| (1,1,16384,256) (16) | bf16, 16-bit | 0.9999927 | 0.1250 | 0.00281 | 0.00401 | 1.00000 (0.9904 .. 1.0071) |
| (1,1,16384,256) (16) | bf16, fp32 | 0.9999966 | 0.0625 | 0.00140 | 0.00275 | 1.00000 (0.9931 .. 1.0060) |
| (1,1,16384,256) (16) | fp32, fp32 | 0.9999998 | 0.0170 | 0.00067 | 0.00073 | 0.99949 (0.9979 .. 1.0009) |

**Assessment**: every cell is one to two orders of magnitude inside its limit, and the error does not grow with the element count (1 K to 4.2 M elements per group set) or with the core count (1 to 110). bf16 ratios are centred on exactly 1.0: rounding only. The float32 cells show a small systematic gain of about -0.05% (ratio median 0.9994-0.9995 on all four shapes), independent of shape, group size and core count. Its size and its constancy are what a truncating (not rounding) operand intake of the FPU multiplies in `normalize_block` and in the second moment would produce, and the bf16 cells, which run the same kernels apart from the centring step, do not show it; I did not isolate which multiply carries it. It is 30x inside the float32 limit (relative RMS 0.0007 against 0.02) and no golden cell fails on it, so it is recorded here, not queued. Lever if a tighter float32 result is ever required: take the float32 `d * scale` on the SFPU in DEST, as the centring already does.

**Recommended tolerances**: defaults hold. bfloat16: `eval.metrics.DEFAULT_TOLERANCES` (PCC >= 0.99 / RMS <= 0.13 at 16-bit DEST, PCC >= 0.995 / RMS <= 0.04 at fp32 DEST). float32: `helpers.TOLERANCES[float32]` = (0.999, 0.02); measured relative RMS is at most 0.00094 over the golden cells, so the shared default (0.999, 0.01) would hold as well.

## Verifier CLI Summary

Final run (after the fixes above), `eval/eval_test_runner.sh` + `python3 -m eval.verify_supported`:

- supported_pass: 128 (126 `test_op` + 2 `test_op_loose`: the flagged (1,1,16384,256) case at 101 us and (1,1,65536,128) at 172 us device kernel duration)
- xfail_expected: 942 (every one maps to a refinement, see below)
- invalid_skipped: 856
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 28 (non-registry tests: 17 validation, 2 zero volume, 9 regression; see the harness findings above)

Other suites: `tests/ttnn/unit_tests/operations/gen_group_norm/` 77 / 77 passed (54 acceptance, 11 debug, 12 precision baseline).

`TARGET - SUPPORTED` coverage:

| Axis | Missing values | Where |
|------|----------------|-------|
| alignment | hw_non_aligned | Refinement 1 |
| alignment | c_non_aligned | Refinement 4 (INVALID for interleaved; sharded ROW_MAJOR only) |
| group_alignment | straddling_groups | Refinement 1 |
| use_welford | True | Refinement 1 |
| num_out_blocks | explicit | Refinement 1 |
| memory_layout | HEIGHT_SHARDED, BLOCK_SHARDED | Refinement 2 |
| orientation | ROW_MAJOR, COL_MAJOR | Refinement 2 |
| layout, output_layout | ROW_MAJOR | Refinement 4 |
| inplace | True | Refinement 4 |
| negative_mask | given | Refinement 4 |

## Recommendations

- **Queue order.** The op spec fixes the order of the generality work ("most used first": alignment and straddling groups, then HEIGHT_SHARDED, then BLOCK_SHARDED, then sharded ROW_MAJOR / in place / negative mask / C not a multiple of 32, then `use_welford`, then explicit `num_out_blocks`). The queue follows it, bundled into three refinements, and that order takes precedence here over a hardest-first ranking, which would have put the sharding work first. The two host-level values (`use_welford`, explicit `num_out_blocks`) are pulled forward into Refinement 1 because INPUTS (1,1,1000,128) needs an explicit `num_out_blocks` to pass at all. The flagged perf case's full contract is already in SUPPORTED and passing at Phase 0, so the two perf refinements (3 and 5) measure the real config from the start.
- **Perf, not yet measured as headroom.** 101 us on the flagged case against a native median of 386 us. Lamps the perf refinements should look at first: `load_batch_tiles` / `store_batch_tiles` must divide the nominal block, which gives 4 instead of 8 on (1,1,65536,128) (19 x 4 tiles) and would give 1 for a prime tile count; the divisor is only needed on multi-block cores for the output ring, and never for `cb_input_tiles` (capacity equals the block, so every block starts at the ring base). The resident block is loaded column-major, one NoC transaction per tile, against a row-major DRAM page order. Three walks over the resident block (centre, first moment, second moment) precede the gather.
- **Golden coverage gap for Refinement 2**: no INPUTS cell has HEIGHT_SHARDED or COL_MAJOR BLOCK_SHARDED with TILE in and TILE out; the refinement asks for one unit test each, and Refinement 4 completes their golden cells.
- **Sharded cells and L1 capture**: the sharded golden cells will record `device_l1_peak_bytes` including the native second check and the L1 shards; read the op's own footprint from the plan report, as done above.
- **Float32 gain of -0.05%**: see Precision Baseline. No lever in scope while every cell passes at 30x margin.
- **Mesh device**: not exercisable on this board; whoever first runs the op on a multi-device mesh should check per-device root coordinates and buffer addresses in `create_program_descriptor` / `patch_buffer_addresses`.
