# Operation Requirements: g6_chunk

## Definition
- **Formula**: `d = dim + r if dim < 0 else dim`, `S = ceil(N_d / chunks)`, `P = max(ceil(N_d / S), 1)`, `L_k = S` (k < P-1), `L_{P-1} = N_d - S(P-1)`; `piece_k[.., i_d, ..] = x[.., k*S + i_d, ..]`. A bit-exact copy with no arithmetic. P = 1 returns `[input_tensor]` with no program.
- **PyTorch Reference**: `[p.clone() for p in torch.chunk(x, chunks, dim)]`
- **Import Path**: `from ttnn.operations.g6_chunk import g6_chunk`
- **Function Signature**: `g6_chunk(input_tensor: ttnn.Tensor, chunks: int, dim: int = 0) -> list[ttnn.Tensor]`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED memory_config**: [dram_interleaved]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **SUPPORTED op-specific scope**:
  - ranks 2–4;
  - every `dim` in [-r, r-1];
  - every `chunks ≥ 1` with tile-boundary cuts (shorter last piece and P < chunks included);
  - P ≤ `MAX_PIECES` = 256.
- **Cores**: full compute grid (11×10 on this BH board). Contiguous flat-page ranges come from `split_work_to_cores(row_wise=True)`: 110 cores on c1/c2 and 80 on c3.
- **Compute config**: none (data movement only, no compute kernel)
- **Golden baseline**:
  - With L1 capture off: 11/11, supported_pass 8, every loud category 0.
  - With the harness L1 capture on: 10/11. The `one_piece` loose case trips `L1ProfilingError: peak_total=0`, because P = 1 must allocate nothing by contract. This is escalated to the harness owner in `verification_report.md`, and it is not an op defect.
- **Device perf (Tracy)**:
  - **c1 (flagged)**: 86.0 µs, ≈ 439 GB/s, 1.17× the 512 GB/s DRAM floor.
  - **c2**: 337 µs, ≈ 448 GB/s.
  - **c3**: 1.36 µs (launch-bound).

**Generality queue: empty.** `TARGET − SUPPORTED = ∅` on every axis (dtype, layout, memory_config, alignment). `feature_spec.py` limits TARGET to the contract's production config (BB-22), and `INVALID = []`. No generality refinement can be filed, so under the 2:1 cadence the queue is perf only, on the flagged case.

### [x] Refinement 1 — Speed up the perf-flagged production chunk (c1)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` is flagged `attention: PERF FOCUS`.
- **Case**: x `(1, 1, 512, 18432)` bfloat16 TILE DRAM-interleaved, `chunks = 2`, `dim = -1` → 2 × `(1, 1, 512, 9216)`. It is graded `bit_exact`.
- **Goal**: faster than the incumbent (stock `ttnn.chunk`) on every production case, and within 1.35× of the hardware bound. The bound is 37.75 MB across DRAM, a ≈ 73.7 µs floor at 512 GB/s.
- **Today**: 86.0 µs (1.17×), so this pass targets the remaining gap. No SUPPORTED change.

The regime is DRAM-bound, a pure page permutation. The levers come from the DRAM-side and block-surface entries of `ttnn/ttnn/operations/examples/master.md`. The lead hypothesis is specific to c1, and is why the sibling `g6_split`'s flat result does not carry over:
- **Start-bank aliasing (op_design lamp L3, catalog `bank_stagger`).** c1 has `core_pages = 84 ≡ 4 (mod 8 DRAM banks)`, so the 86 group-1 cores all start their streams on banks {0, 4}. Rotate each core's start offset within its own range, or reorder its walk, so concurrent cores spread over all 8 banks. g6_split had `71 ≡ 7` and rotated for free.
- **Read/write bank coincidence.** Since `A_d = 576` and `T = 288` are both ≡ 0 (mod 8), every page's write bank (`q mod 8`) equals its read bank (`p mod 8`). Each core's reader and writer therefore chase each other on the same bank. Decorrelating them is worth measuring, e.g. offset the writer's in-block order, or walk the block in a bank-rotated order.
- **Block/depth co-tune (lamp L1, a knob-turn).** Use `BLOCK_TILES ∈ {8, 16, 32, 42, 84}` × `CB_DEPTH_BLOCKS ∈ {2, 3, 4}`. 84 is the coarsest block that fits c1, at one block per core. Keep whole-tile blocks, per the master.md granularity floor.
- Read-trid window (L4, `trid_double_issue`) only if the above leaves headroom. The sibling measured it flat.

Keep every knob single-source in `plan_work()` / host constants.

**Verifier notes**:
- **Only refinement in the queue.** It is the only one because no generality work exists.
- **Expect a small gain.** The op already sits at ~86% of spec bandwidth, and the noise band is 2–3% (`eval/prompts/perf_rules.txt`). Keep or revert each lever on its own measurement.
- **How to measure.**
  - Use `tests/ttnn/unit_tests/operations/g6_chunk/test_g6_chunk_perf_bench.py` under `scripts/run_safe_pytest.sh --profile --no-py-zones`.
  - Read DEVICE KERNEL DURATION of the GenericOpDeviceOperation rows (3 calls per case).
  - Record stock `ttnn.chunk` device time for c1/c2/c3 once, as the incumbent baseline the lead's goal names.
- **c3 grid cap (lamp L2) is out of scope.** c3 is not flagged, so it is a guard shape here, not a target.
- **Golden `one_piece` L1-capture failure.** It is pre-existing and harness-side; see `verification_report.md`. It is not this refinement's concern; judge "golden green" with `EVAL_CAPTURE_L1=0` until the harness is fixed.

**Done when**: one of these holds.
- **(a) A lever lands.**
  - It shows a device-ns win beyond the 3% noise band on c1.
  - c1 stays bit-exact, and the golden suite is green (11/11 with `EVAL_CAPTURE_L1=0`).
  - There is no regression on the guard set. There is one kernel path × TILE × DRAM-interleaved, so the guard set is c2 (the other > 32-tile production case, 336 pages per core), c3 (80 tiles, launch-bound) and the dim −2 form of c1 (`d4 = 2`, `T = 8`; a different routing pattern).
- **(b) Every lever is measured and reverted.** Every lever named above is measured, with before/after device-ns recorded in `changelog.md` and the incumbent's time noted. This establishes that c1 is at its practical DRAM bound.
- **Outcome**: Every lever was measured on c1 and kept as a live host knob in `g6_chunk_program_descriptor.py`, defaulted to the Phase-0 behaviour.
  - Default c1 is 85.9 µs, against 86.0 µs before (c2 337.5 µs, c3 1.34 µs, unchanged).
  - Stock `ttnn.chunk` (the incumbent, two Slice ops) takes 100.2 µs on c1, 405 µs on c2 and 2.37 µs on c3. g6_chunk already beats it by 1.17×, 1.20× and 1.77×.
  - `BANK_STAGGER` gave 86.0 µs; `WRITE_BLOCK_ROTATE = 8` gave 86.5 µs; both together (rotate 4) gave 86.6 µs.
  - The block/depth sweep {8, 16, 32, 42, 84} × {1, 2, 3, 4} spanned 85.6–89.3 µs. None of these beat the 3% noise band.
  - Ablation of c1: read-only took 48.8 µs (387 GB/s, NoC0) and write-only 62.9 µs (300 GB/s, NoC1). Both halves match the NoC estimator's 110-core interleaved DRAM ceilings (≈ 398 GB/s read on NoC0, ≈ 312 GB/s write on NoC1).
  - NoC swap: writes on NoC0 took 106 µs and reads on NoC1 took 76.7 µs, so the default NoC assignment is the best one.
  - **Bottleneck**: the DRAM / NoC endpoint ceiling for the combined read+write stream, 439 GB/s (86% of spec).
  - **Not tried**: the read-trid window (L4). It is issue-side, the sibling op measured it flat, and the reader is not the binding half. Splitting writes over both NoCs would need DM_DYNAMIC_NOC, and NoC0 is already saturated by reads.
