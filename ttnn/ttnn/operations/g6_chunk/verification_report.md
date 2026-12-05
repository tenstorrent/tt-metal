# Verification Report: g6_chunk

## Code Review

**Result: no code defects found, so no kernel or host fix was required.** The reviewed points are below.

- **Prompt rules (`eval/prompts/g6_chunk.txt` § Rules).** Every MUST/MUST NOT whose condition applies holds:
  - **P ≥ 2: one program.** The entry point makes exactly one `ttnn.generic_op` with io `[x, piece_0..piece_{P-1}]`. Its only other device calls are `allocate_tensor_on_device` per piece, so there is no slice, copy or chain. Each piece is a fresh buffer.
  - **P = 1: no program, no allocation.** `g6_chunk` returns `[input_tensor]` after `validate()`, before any allocation (acceptance `test_g6_chunk_one_piece` checks `out[0] is tt_x`).
  - **Every x tile is read at most once, every piece tile written once.** `split_work_to_cores` gives contiguous flat ranges that partition `[0, total_pages)`, and the build asserts the coverage. There is no DRAM scratch.
  - **Bit-for-bit, no format conversion.** There is no compute kernel. The CB is a raw byte container in x's dtype, and NoC reads and writes move whole pages.
  - **Map derived from d and the whole shape (rule 5).** It uses the general `(outer, A_d, inner, T)` map. A probe (`probes/probe_003`) checked ranks 2/3/4, dims 0..r-1, a ragged last piece (P < chunks: 5 in 4 → 3 pieces), non-aligned own H/W (190, 70, 33×65) and chunks 4 on c3. All were bit-exact. Non-aligned cuts are refused with `UnsupportedAxisValue`.
  - **Core count is a blocking choice.** It uses the full 11×10 grid, with a flat split independent of the tensor's shape.
  - **OOM rule.** The CB never scales with the tensor (≤ 64 KiB), so no golden shape can OOM.
  - **BB-03.** There is one final `noc_async_write_barrier` in the writer and a read barrier per block in the reader.
  - **BB-07.** The Python cache key holds `(shape, dtype, layout, mem_cfg, S, d, P, device)`, and addresses travel as common RT args. I checked `generic_op`'s hash (`generic_op_device_operation.cpp:compute_program_descriptor_hash`): it hashes `common_runtime_args.size()`, not the values, so the device program cache also hits across calls.
  - **BB-08.** `g6_chunk_plan()` is present.
- **Design conformance.**
  - **Algorithm and pipeline.** These match `op_design.md`: a reader on NCRISC/NoC0 and a writer on BRISC/NoC1, with one CB.
  - **Work distribution.** `split_work_to_cores(full grid, total_pages, row_wise=True)`; c1 and c2 run on 110 cores and c3 on 80.
  - **Kernels launched only on non-empty cores.** Kernels are placed only on `all_cores` from the split.
  - **Writer cursor.** It is the carry cursor, with one div/mod per kernel.
- **Blocking-model fidelity.**
  - **Single-source knobs.** `BLOCK_TILES`, `CB_DEPTH_BLOCKS` and `grid` are single-source host knobs. `plan_work()` derives `block_tiles = min(BLOCK_TILES, core_pages_max)`, and the CB capacity, the `block_tiles` CT arg (reader and writer) and both kernels' trip counts all come from it.
  - **No duplicate literals.** The page size comes from `x.buffer_page_size()` on the host and `get_tile_size(cb)` in the kernels.
  - **Schedule reads as blocks.** Per block, the reader does one reserve, `block_extent` reads, one barrier and one push. The writer does one wait, `block_extent` writes, one `writes_flushed` and one pop. No per-page handshake exists on either side, and the knob is not half-turned (16-page blocks, not 1).
- **Helper usage.** Not applicable: there is no compute kernel, no cross-core traffic and no kernel_lib dataflow helper for interleaved page streaming. The design's rejection table holds. `TensorAccessor` is used rather than `InterleavedAddrGen`, the kernels use `void kernel_main()`, and the includes are `api/dataflow/dataflow_api.h`.
- **CB sync.** It is balanced: push and wait both use the nominal `block_tiles` quantum, including on the ragged last block.
- **Notes (not defects).**
  - **Per-page accessor.** The writer builds a `TensorAccessor` per page. This is address arithmetic that the design allows, and on a DRAM-bound op it does not move device time.
  - **Placeholder kernel file.** `kernels/g6_chunk_compute.cpp` is an empty placeholder that is never attached to the program. It is harmless and documented in-file.
  - **`MAX_PIECES` lowered.** It is 256, not the design's 1024, because of the 341-word portable RT-arg floor. This is correct and is recorded in the ledger.

## Registry Conformance

- `INPUT_TAGGERS` (dtype, layout, memory_config, alignment), all `(inputs, axes)`; `SUPPORTED` covers every tagged axis; `EXCLUSIONS = []`; `validate()` = structural ValueErrors → SUPPORTED per axis → EXCLUSIONS → mechanism caps, and is the first line of `g6_chunk()`. The op file does **not** declare `INVALID`.
- No XPASS evidence → no SUPPORTED auto-fix.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. That is correct. TARGET has one dtype (bf16, not a block format), one layout (TILE) and one placement, so the canonical bf8b + ROW_MAJOR entry is not applicable. There are no cross-tensor entries, and the norm canonicalization rule does not apply.
- **TARGET − SUPPORTED = ∅** on every axis (BB-22: TARGET = the contract's production config), so no generality refinement can be filed.

## L1 Ledger Audit

- **Currency.** One CB (`cb_page_stage`, index 0). Its capacity in the code, `cb_depth_blocks * block_tiles * page_size`, matches the ledger row. The symbol table matches the code, including `MAX_PIECES = 256`.
- **Capacity vs live set.**
  - **Over.** Capacity is 2 slots and the live set is 2 slots (one being filled by the reader, one drained by the writer). The depth is a stated pipelining decision.
  - **Under.** The CB spans only `flat_page` (`block_tiles`), and capacity scales with it. Every other axis is folded or decoded per page. No collapsed extent.
- **Page format vs DEST.** Not applicable: no unpack, pack or DEST, so it is a raw byte container in x's dtype.
- **Disjoint lifetimes.** There is only one CB, so no pair exists.
- **Bounds and closed form.** `L1 = CB_DEPTH_BLOCKS · min(BLOCK_TILES, core_pages_max) · page_size ≤ 65536 B` (4.9% of BB-05's 1347776 B). This is closed form, and no op dimension appears unbounded.
- **Data-movement budget.**
  - **Crossings.** x crosses DRAM once, each piece once, with zero cross-core traffic. This matches the code.
  - **Cheapest-traffic split.** It is implemented (delta 0). The only deferred row (L1 piece-address table for P > MAX_PIECES) has the same traffic.
- **Block-size defaults.** The design departed from "coarsest block that fits". For c1 the coarsest block is 84 pages per core (344 KiB at depth 2, which fits); for c2 it is 336 pages, which does not fit at depth 2. The design chose 16, justified by measurement:
  - the catalog `double_buffer` (per-block cost invisible past 4–8 pages on a DRAM copy);
  - the sibling page-permutation `g6_split`, measured flat across block 4–32 and depth 2–4.

  Both sources are measured, not borrowed by budget settling. The c1 co-tune is still a lever in Refinement 1.
- **Disposition.** No in-place fix needed; nothing folded.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_chunk/test_g6_chunk_precision_baseline.py` (BB-22: the contract's cases plus the rule-5 dim −2 form):

| Shape | chunks, dim | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | Bit mismatches | got/true ratio (median, p5–p95, min–max) |
|-------|-------------|-----|-------------|--------------|------------------|---------|----------------|------------------------------------------|
| (1,1,32,2560) | 2, −1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (1,1,512,18432) | 2, −2 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (1,1,512,18432) | 2, −1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (1,1,2048,18432) | 2, −1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |

**Assessment**: the copy is bit-exact. NaN payloads, ±inf, −0.0, denormals and max-finite also survive (golden `special_values` loose case).
**Recommended tolerances**: exact, as `helpers.TOLERANCES` already holds (`("exact", None)`).

## Device performance baseline (Blackhole, Tracy, 3 calls each)

Bench: `tests/ttnn/unit_tests/operations/g6_chunk/test_g6_chunk_perf_bench.py` (run with `--profile --no-py-zones`).

| Case | Cores | DEVICE KERNEL DURATION | DRAM bytes | Effective BW | vs 512 GB/s floor |
|------|-------|------------------------|-----------|--------------|-------------------|
| c1 (flagged) (1,1,512,18432) | 110 | 85.9 / 86.2 / 85.9 µs | 37.75 MB | ≈ 439 GB/s | 73.7 µs → **1.17×** |
| c2 (1,1,2048,18432) | 110 | 336.7 / 337.6 / 337.9 µs | 151.0 MB | ≈ 448 GB/s | 294.9 µs → 1.14× |
| c3 (1,1,32,2560) | 80 | 1.36 / 1.37 / 1.35 µs | 0.33 MB | — (launch-bound) | — |

The flagged case is already inside the lead's 1.35× goal. The sibling `g6_split` (same scheme, 438 GB/s) exhausted the DRAM-side levers without a win.

## Verifier CLI Summary

Official run (`eval/eval_test_runner.sh`, L1 capture on; `verifier_report.json`):
- supported_pass: 7
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: **1**. This is `test_op_loose[L3-one_piece-…-c1-…]`, and it is a **harness instrumentation conflict, not an op failure** (see below).
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 3 (`test_regression.py`, untagged by design; all passed)

Re-run with `EVAL_CAPTURE_L1=0` (`verifier_report_no_l1_capture.json`): **11/11 passed; supported_pass 8, supported_fail 0**, with every loud category at 0.

### Escalation: `one_piece` vs the harness's L1 capture

The op's grading assertions pass: the P = 1 call returns `[input_tensor]`. The test then fails in teardown:

`eval/l1_profiling.py:86 L1ProfilingError: L1 profiling returned peak_total=0; expected a positive allocation peak from the graded operation`

For P = 1 the prompt has a hard **MUST**: "MUST return a list holding input_tensor itself — MUST NOT launch a program or allocate a tensor". That makes the L1 peak 0 by contract. The op cannot satisfy both rules: "fixing" it by allocating or dispatching would violate the MUST, and EXCLUSIONS cannot express it (it is a supported cell that works). The L1 capture (`tt_ops_code_gen` commit `3fc744fa`, "Capture per-test L1 usage on graded eval runs") post-dates the Phase 0 implementer's 11/11 run.

**Requested harness change (owner of `eval/l1_profiling.py` / `feature_spec.py`)**: either accept `peak_total == 0` when the graded call dispatched no program, or let a loose case opt out of L1 capture, for example `extras["l1_capture"] = False` on `LOOSE_CASES[3]`. I did not edit the harness or `feature_spec.py`. No refinement is filed for this, because no op change can meet it.

## Recommendations

- **Queue.** TARGET equals SUPPORTED, so the queue is perf only. Refinement 1 targets the flagged c1. Its lead hypothesis is specific to c1's page geometry:
  - **Start banks.** c1's `core_pages = 84 ≡ 4 (mod 8)` makes the 86 group-1 cores start on only DRAM banks {0, 4}.
  - **Write bank equals read bank.** Since `A_d = 576 ≡ 0` and `T = 288 ≡ 0 (mod 8)`, each page's write bank is the same as its read bank.

  The sibling g6_split (`71 ≡ 7`, write bank offset 4k) had neither pattern, so its flat-lever result does not settle c1.
- **c3** (80 tiles, 1.35 µs) is launch-bound. The grid-cap lamp (L2) applies to it, but c3 is not flagged, so it is a guard shape, not a target.
- **Incumbent comparison.** The lead's goal includes "faster than stock ttnn on every production case", and no stock baseline was taken. Refinement 1 records `ttnn.chunk`'s device time per case alongside.
- **Harness escalation** as above.
