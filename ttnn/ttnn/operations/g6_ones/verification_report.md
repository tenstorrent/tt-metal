# Verification Report: g6_ones

Verified on Blackhole (110-core worker grid), single device. Phase 0 = commit `1c03c4af9b0`.

## Code Review

**Fixed in place**
- Deleted `kernels/g6_ones_reader.cpp` and `kernels/g6_ones_compute.cpp`. Both were comment-only stubs. The program descriptor does not reference them and the design has no reader or compute kernel, so they were dead files that read as if the op had three kernels.

**Reviewed, no change needed**
- **Kernel API usage:** `void kernel_main()`, `api/dataflow/dataflow_api.h`, `TensorAccessor` + `TensorAccessorArgs<5>` (not `InterleavedAddrGen`), and `noc_async_write_page(..., page_size_bytes)` with an explicit size, so the RM-page risk K6 is covered ahead of time.
- **Helper use:** the source page is made by `dataflow_kernel_lib::fill_l1_range<4>` (the planned helper). No helper writes pages to DRAM, so the raw write and barrier are correct. There is no multicast or semaphore code, so the `McastArgs` helper does not apply.
- **Store ordering (K2):** a volatile read-back of the last word runs after the fill and before the first NoC read of the region.
- **Completion (BB-03):** `noc_async_write_barrier()` runs after every block, so it also runs before return.
- **Blocking-model fidelity:**
  - Every planned knob is a parameter with one source of truth in `g6_ones_program_descriptor.py`: `MIN_PAGES_PER_CORE`, `MAX_BLOCK_PAGES` (None = the core's whole range), `SOURCE_PAGES` and `ROW_WISE`. Each is passed once, as a CT or RT arg, and is part of the host cache key.
  - CB capacity is `SOURCE_PAGES × align_up(page_size, dram_alignment)`, which never scales with an op dimension.
  - The kernel's fill size is `source_pages * source_bytes`, taken from the same CT args.
- **Schedule expression:** a block issues all its page writes back-to-back and has one barrier. There is no per-page handshake, and `block_pages` sets how writes are grouped for synchronization, not only the trip count. Not a half-turned knob: block = the core's whole range.
- **Work distribution (performance conformance):** `split_work_to_cores(row_wise=True)` over `min(grid, ceil(num_pages / MIN_PAGES_PER_CORE))` cores. Profiled: c2 and c3 both run on 110/110 cores. Each core takes a contiguous page range, and the asserted coverage puts every page on exactly one core.
- **Program cache (BB-07):** the host dict is keyed on grid, page count, page size, dtype, layout and every knob. A hit patches only `dst_addr`. Golden `one_program` and `then_shapes` pass.

## Prompt rules (eval/prompts/g6_ones.txt `## Rules`)

| Rule | Status |
|---|---|
| Every logical element written with the pattern of 1 of its dtype | ✓. Host `ONE_WORD` table (bf16 `0x3F803F80`, fp32 `0x3F800000`, uint32 `0x1`). Golden dirty-destination passes. |
| Output newly allocated by the call | ✓ `allocate_tensor_on_device` on every call. `new_storage` passes. |
| Exactly one program of the op's own, no delegation or host fill | ✓ one `ttnn.generic_op`. `one_program` passes. |
| Every page crosses DRAM once as a write, no reads | ✓ no DRAM read in the kernel, and each page is written once from L1. |
| Mesh: allocated and written on every device | ✓ by construction: mesh allocation plus the SPMD `ProgramDescriptor` overload of `generic_op`. **Not observable here (single device).** |
| No size/shape/rank/alignment axis, extra tagger or excluding entry | ✓ only `tag_dtype` and `tag_layout`. `EXCLUSIONS = []`. |
| RM / non-aligned handled natively | ✓ no host transforms. Not yet in SUPPORTED, but a probe shows the kernel already handles both (below). |
| Core count = blocking decision | ✓ `MIN_PAGES_PER_CORE` and the grid decide it, not the tensor's shape. |
| BB-03 / BB-04 / BB-05 / BB-06 / BB-08 | ✓ barrier before return / 5 RT args, 1 CB / ≤ 4096 B L1 per core / dirty-destination run twice gives bit-identical output / single regime, no plan selection. |

No soft-guidance advisories outstanding.

## Registry Conformance

- `INPUT_TAGGERS` (`tag_dtype`, `tag_layout`, signature `(inputs, axes)`), `SUPPORTED` and `EXCLUSIONS` are declared in the op file. `validate()` checks the argument errors (ValueError), then SUPPORTED per axis (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). It is the first line of `g6_ones()`.
- The op file does **not** declare INVALID.
- No auto-fixes to SUPPORTED: there was no XPASS evidence.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`, which is correct. Every TARGET dtype can be stored in both TARGET layouts, and INPUTS are scenario dicts, so no unbuilt combination is generated. bf8b is not in TARGET, so the canonical bf8b+ROW_MAJOR entry does not apply. There are no weight axes.

## L1 Ledger Audit

- **Ledger currency:**
  - The only CB declared (`cb_ones_source`, index 0) has a row.
  - The size expression `SOURCE_PAGES × align_up(page_size_bytes, dram_alignment)` matches `_build()` exactly.
  - There are no stale rows.
- **Capacity vs live set:** capacity = live set = 1 page. The `page` axis is streamed, because every page has identical bytes; it is not spanned. `in_page` is spanned and scales with `page_size_bytes`. No finding.
- **Page format vs DEST:** there is no compute kernel and no DEST. The CB is a dataflow-only payload that is never unpacked, so an fp32 page in R1 is correct. No finding.
- **Disjoint lifetimes:** only one buffer. N/A.
- **Bounds:** `page_size_bytes ≤ 4096` for every INPUTS case. `dram_alignment = 64`. `source_pages = 1`, with a burst-cap bound of ≤ 4.
- **Block-size defaults:** held. Pages are spread over the whole grid, and the block is the core's whole range, which is the coarsest possible.
- **Per-core footprint:** `L1 = SOURCE_PAGES × align_up(page_size, 64)`, at most 4096 B (2048 B for bf16 TILE), against the 1 347 776 B budget. Only `SOURCE_PAGES` scales it; `block_pages` costs no L1.
- **Data-movement budget:**
  - Present and consistent with the code: output written once, 0 DRAM reads, 0 cross-core bytes.
  - The cheapest-traffic split is implemented.
  - The deferred R-bankrun row has the same bytes in fewer transactions. Its stated reason ("unmeasured gain") is a perf question, so it is filed as a lever in perf Refinement 4 rather than as a traffic-budget defect.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_ones/test_g6_ones_precision_baseline.py` gates on an exact bit-pattern match. The contract is exact, so PCC and relative RMS are recorded only.

| Shape | dtype / layout | Bit mismatches | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | got/true ratio (median, p5–p95) |
|-------|----------------|----------------|-----|-------------|--------------|------------------|----------------------|
| (1,1,32,128) | bf16 / TILE | 0 / 4096 | 1.0 | 0 | 0 | undefined (std(ref)=0); abs RMS 0 | 1.0, 1.0–1.0 |
| (1,512,3072) | bf16 / TILE | 0 / 1 572 864 | 1.0 | 0 | 0 | undefined; abs RMS 0 | 1.0, 1.0–1.0 |
| (1,1,1,5120) | fp32 / TILE | skipped: not in SUPPORTED (bypass probe: 0 / 5120 wrong) | — | — | — | — | — |
| (1,1,1024) | uint32 / RM | skipped: not in SUPPORTED (bypass probe: 0 / 1024 wrong) | — | — | — | — | — |

**Assessment:** the output is bit-exact. The scale-bug detector (ratio spread) gives exactly 1.0, so there is no structural error.

Note: `comp_pcc` reports 0.999999 for an all-zeros tensor against all-ones (seen during the precompile collect pass). PCC must never gate this op.

**Recommended tolerances:** exact, for every dtype (`helpers.TOLERANCES`).

## Verifier CLI Summary

- supported_pass: 14
- xfail_expected: 6. These are c3 (fp32 TILE) ×3 and c4 (uint32 RM) ×3. They are queued in Refinements 1 and 2.
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

Artifacts are in `/tmp/g6_golden/verifier_report.json`; a copy is committed next to this report.

## Performance baseline (device kernel ns, Tracy, `_op_bench.py`)

| Case | Pages × bytes | Cores | Device kernel ns | Achieved write BW |
|---|---|---|---|---|
| c2 bf16 TILE (1,512,3072) | 1536 × 2048 = 3.15 MB | 110 | 12 073 | ≈ 261 GB/s |
| c3 fp32 TILE (1,1,1,5120), **PERF FOCUS** | 160 × 4096 = 655 KB | 110 | 5 059 (validate() bypassed; not yet in SUPPORTED) | ≈ 130 GB/s |

c3 moves a fifth of c2's bytes but takes 42 % of its time. With 1–2 pages per core, the per-core fixed cost dominates: launch, the 4 KB L1 fill, and a round trip for each write plus the final barrier. That is the headroom Refinements 3 and 4 target.

## Probe: dtype/layout generality already in the kernel

Probe `tests/ttnn/unit_tests/operations/g6_ones/probes/probe_002.py` dispatched the descriptor directly, skipping `validate()`. c3 (fp32 TILE, H = 1) and c4 (uint32 RM) both came back with 0 wrong elements. The kernel is dtype- and layout-agnostic as designed, so Refinements 1 and 2 are expected to be SUPPORTED widenings plus tests, with no kernel change.

## TARGET − SUPPORTED coverage

| Axis value | Disposition |
|---|---|
| dtype = float32 | Refinement 1 |
| dtype = uint32 | Refinement 1. Its only case is RM, so its cells pass after Refinement 2. |
| layout = ROW_MAJOR_LAYOUT | Refinement 2 |

## Recommendations

- R1 and R2 are both small. The probe says each is a SUPPORTED edit plus test runs. One implementer pass may land both.
- Perf work must target c3 (the flagged case) in its exact config, fp32 TILE. That config is admitted by R1, so perf cannot start before R1.
- The host descriptor cache is keyed by `id(device)`. After a device is closed and a new one opens at the same address, a stale entry could be reused. This is harmless today: the descriptor holds no device handle, and grid and bank layout are identical. Note it if multi-device grids ever differ.
- Mesh coverage (every device written) cannot be observed on this single-device board. It is correct by construction (SPMD `generic_op`).
