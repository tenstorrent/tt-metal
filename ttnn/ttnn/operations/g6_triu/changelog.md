# Changelog: g6_triu

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - **Regime**: the tile-class stream from op_design.md. Two data-movement kernels, no compute kernel.
  - **Reader** (NCRISC / NoC0): reads only the keep/edge tiles of its cyclic tile list, with one reserve/push and
    one read barrier per block. It clears edge-tile row prefixes in L1 with `fill_l1_range`.
  - **Writer** (BRISC / NoC1): writes zero tiles from a `prepare_zero_tile` page before waiting on the reader,
    then the block's keep/edge slots. It calls `writes_flushed` before each pop and issues one write barrier at
    kernel end.
  - **Knobs**: single source in `g6_triu_program_descriptor.py`:
    - `BLOCK_TILES_REQUEST`: None = the whole per-core assignment, clamped by the BB-05 L1 cap.
    - `CB_DEPTH_BLOCKS`: 2, effectively 1 when a core has one block.
    - `MIN_TILES_PER_CORE`: 1 = fill the grid.
  - **Diagonal**: clamped to [-H, W] on the host and passed as a common RT arg. The descriptor is cached per
    plan, and only the addresses and `d` are rewritten per call.
  - **Advisory deviation**: `tensor_w_tiles`, `tensor_h_tiles` and `num_cores` are CT args (they are part of
    the cache key anyway), and the classifier walks the cyclic list without divisions.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE_LAYOUT], which equals TARGET. `diagonal` takes any int.
- **Accuracy achieved**: bit-identical. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 and got/true ratio ≡ 1,
  measured on 4 shapes via test_g6_triu_precision_baseline.py. Special values (NaN, ±inf, -0.0, subnormals) are
  also bit-exact.
- **Golden suite at Phase 0**: 23 / 23 passing: 11 supported_pass + 12 regression rows; 0 supported_fail /
  xpass_drift / xfail_wrong_mode (`verifier_report.json`). Graded with `EVAL_CAPTURE_L1=0`.
- **Device kernel time** (110-core Blackhole): c1 ≈ 4.1 us, c4 ≈ 4.0 us, c2 ≈ 36.3 us, c3 ≈ 3.0 us.
- **Issues encountered**:
  - Verifier fix: the reader's element size was hard-coded to 2 B. It is now derived from the `page_bytes` CT
    arg (DRY), with a static_assert that the page is a whole 32x32 tile.
  - Harness: with the default `EVAL_CAPTURE_L1=1`, the three `test_regression.py::test_validation` cases with
    DRAM inputs fail with `L1ProfilingError: peak_total=0`. The op correctly raises before allocating anything.
    Escalated as a harness issue; not an op defect.
- **Tests added**: test_g6_triu.py (acceptance), test_g6_triu_debug.py (knob coverage),
  test_g6_triu_precision_baseline.py.
- **Refinement queue**: perf only (TARGET == SUPPORTED). R1 host-knob co-tune, R2 cross-RISC rebalance, R3
  in-flight depth / issue order. All target the flagged c1 profile.

## Refinement 1 — Co-tune the exposed host knobs on the flagged c1 profile
- Date: 2026-12-05
- What was done:
  - Added a host knob `CORE_ASSIGNMENT` ∈ {"cyclic", "contiguous"} in `g6_triu_program_descriptor.py` (single source).
    The plan carries `core_assignment` and `tile_stride` (num_cores for cyclic, 1 for contiguous), and `core_assignment()`
    derives each core's `first_tile`. The kernels' cursor stride CT arg was renamed `num_cores` → `tile_stride`; there
    is no other kernel change.
  - Swept on device: min_tiles {1, 2, 3, 4, 5, 6, 8} x assignment {cyclic, contiguous} on c1/c4/c2; block {whole, 2,
    4, 8, 16} x depth {2, 3} on c2 and c1.
  - New defaults: `MIN_TILES_PER_CORE = 4`, `CORE_ASSIGNMENT = "contiguous"`. `BLOCK_TILES_REQUEST = None` and
    `CB_DEPTH_BLOCKS = 2` are unchanged, because block and depth moved nothing beyond noise.
  - Device-ns medians of 3 runs, old → new:
    - c1: 3825 → 3525 (−7.8%)
    - c4: 3788 → 3493 (−7.8%)
    - c2: 36.0 → 33.8 us (−6.0%)
  - Contiguous beat cyclic on c2 as well, even though the design ranked cyclic first for read balance.
  - Single runs varied by about ±5% (one c1 run came in at 3292 ns), so the decision was made on repeated medians.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every swept shape: 512², 2048², 96x320 and 32².
- Golden test progress: 23/23 passing.
- Issues encountered:
  - A tracy-capture crash (exit 3, no trace written) on an 84-op profile run. The tests passed, and the run
    succeeded at 48 ops.
  - Finding: c1 stays at ≈2.2x its bandwidth bound (≈1.6 us). Every core-count setting lands at 3.5–4.0 us, which
    points at fixed per-core latency (the serial read→barrier→write chain) rather than bandwidth. That is R2/R3
    territory.
- Tests added:
  - `test_g6_triu_sweep.py`: an env-driven knob sweep for profiling, bit-exact checked.
  - `test_g6_triu_debug.py::test_knobs`: now parametrized on assignment, with cyclic cases added and contiguous as
    the default path.

## Refinement 2 — Rebalance c1's work across the two data-movement RISCs
- Date: 2026-12-05
- What was done:
  - Measured first: per-RISC kernel durations put BRISC (writer) on the critical path everywhere (c1: BRISC 3.53 /
    NCRISC 3.1 us; c2: 34.4 / 19.8 us). Ablation by moving the edge mask to the writer ("owner") dropped NCRISC to
    1.4 us with no change to the wall. So on c1 the RISC-V edge clear (≈1.8 us) on the diagonal cores was the
    critical stage, chained behind the read barrier.
  - New host knobs in `g6_triu_program_descriptor.py`, each with a single source and plumbed into the plan and kernel CT args:
    - `READER_ZERO_SHARE` / `READER_NZ_SHARE` (of `SHARE_DEN = 4`) give the share of zero tiles and of keep tiles
      whose output write the reader issues on NoC0. Zero tiles come from the reader's own zero page
      (`cb_zero_tile_reader`, CB 2), issued while its reads are in flight. Keep tiles go straight from the CB slot
      after the read barrier, with no hand-off. Ownership is `g6_triu::reader_owns` (Bresenham spread over
      per-class counters), shared by both kernels.
    - `EDGE_MASK_RISC` ∈ {"reader" (R1), "owner", "split"}. "split" halves every edge tile: the reader clears and
      writes rows 0–15 (faces 0–1) on NoC0, and the writer clears and writes rows 16–31 (faces 2–3) on NoC1. A
      face that is entirely zero is written from the zero page rather than cleared with RISC-V stores, which
      balances the two halves on the diagonal: for d=1, face 2 is all zero. The halves are disjoint in L1 and in
      DRAM, so no extra hand-off is needed.
    - The `mask_edge_tile` / `mask_face` / `store_edge_half` helpers moved into the shared `g6_triu_tile_class.hpp`.
  - BB-03: the reader flushes its own writes before a slot is refilled (`noc_async_writes_flushed` at the top of
    each later block) and issues a write barrier at kernel end. BB-06: each zero page is built and completed
    (`write_zeros_l1_barrier`) before its first use.
  - Defaults: `EDGE_MASK_RISC = "split"`, `READER_NZ_SHARE = 2`, `READER_ZERO_SHARE = 0`. Reader zero writes were
    +12–35% on c1, so that knob stays live but parked at its byte-identical 0.
  - Device-ns medians of 3 runs, R1 defaults → R2 defaults:
    - c1: 3570 → 2799 (−21.6%)
    - c4: 3493 → 2693 (−22.9%)
    - c2: 34.4 → 31.0 us (−10.1%)
  - The two levers move different shapes:
    - "split" alone: c1 −19%, c4 −19%, c2 flat.
    - nz share 2 alone: c2 −11%, c1/c4 flat.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0). Shapes: 512² (d 0, 1), 2048² (d 1, 17, −40), 96x320 (d 7, −20)
  and 32². Knob products swept: reader zero share {0..4} x reader keep share {0..4} x edge mask {reader, owner,
  split} x assignment {cyclic, contiguous} x min tiles {1, 4}; 192 + 144 + 72 variants, all bit-exact.
- Golden test progress: test_golden.py 11/11 passing (regression rows untouched by this change; the harness re-runs all).
- Issues encountered:
  - None blocking.
  - Finding: c1 now sits at ≈1.75x its ≈1.6 us bandwidth bound, with BRISC ≈ NCRISC ≈ 2.8 us. What binds is the
    per-core read-latency → barrier → write chain, which is R3 territory (per-tile / trid read retirement).
- Tests added:
  - `test_g6_triu_debug.py::test_rebalance_knobs`: 7 cases covering multi-block, single-buffer refill after the
    reader's own writes, ragged blocks, cyclic assignment, and two edge deltas per row.
  - `test_g6_triu_sweep.py`: now also sweeps `G6_RZ` / `G6_RNZ` / `G6_EM`, plus a c3 case.

## Refinement 3 — Keep more bytes in flight on c1 (barrier granularity + issue order)
- Date: 2026-12-05
- What was done:
  - Headroom gate first. Added `tests/.../g6_triu/test_g6_triu_ablation.py` + `ablation_kernels/`, which swap the op's
    kernels for floor kernels on the real plan/descriptor (same 64-core grid, CBs, args). c1 medians of 12:
    - empty: 0.2–0.34 us
    - read-only (4 tiles per core): 1.78 us
    - write-only (4 zero tiles per core): 2.52 us
    - memcpy chain (read 4 → barrier → write 4): 3.02 us
    c1's critical cores are the row-0 all-keep cores, which are exactly the memcpy chain. triu runs at 2.70–2.81 us,
    already at or below that floor.
  - Lever 1, per-tile / trid read retirement: measured on the floor kernels, null. Per-tile trid hand-off 3029 vs
    block barrier 3020 ns; reader writing each tile as its trid lands 4565 vs 4558 ns. The 4 x 2 KB reads land
    within noise of each other, so it was not ported into the op kernels.
  - Lever 2, bank-staggered issue order, landed. New host knob `BANK_STAGGER` (default True) with
    `plan.dram_banks` from `device.dram_grid_size()`. Each core's walk starts at list position
    `walk_rot = (first_tile // dram_banks) % core_tiles` (new RT arg 2 for both kernels, computed once in
    `core_assignment`) and wraps. Kernel side: a shared `g6_triu::Walk` cursor (`make_walk` / `advance` with one
    wrap) in `g6_triu_tile_class.hpp`, replacing `TileCursor` in both kernels, so the reader and writer still
    agree on slot order and ownership counters. False (or rot 0) = byte-identical R2 schedule.
  - Reused: the cursor/advance machinery, the per-core RT arg path and the plan cache key. Added: `Walk`, one RT
    arg, one knob.
  - Device-ns, stagger off → on:
    | case | reps | off | on | change |
    |---|---|---|---|---|
    | write-only floor | 12 | 2522 | 2218 | −12% |
    | memcpy floor | 12 | 3063 | 2851 | −7% |
    | c1 | 8 / 15 | 2810 / 2796 | 2809 / 2777 | flat |
    | c4 | 8 | 2818 | 2720 | −3.5% |
    | c2 | 8 | 31.35 us | 30.73 us | −2% |
    | all-zero 512² (d=512) | 12 | 2610 | 2282 | −12.6% |
    | all-keep 512² (d=−512) | 12 | 3106 | 3170 | +2%, noise band |
  - Also re-checked `MIN_TILES_PER_CORE` 2/4/8 x cyclic/contiguous with the stagger. MT2 (110 cores) was ≈ −3% on
    c1 in one 15-rep run, inside the noise band, so the R1 default was kept.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on 512² (d 1, 0, 512, −512), 2048² (d 1, 17, −40), 96x320 (d 7)
  and 32², including rotated walks across ragged multi-block, single-buffer and cyclic cases.
- Golden test progress: test_golden.py 11/11 passing (regression rows not touched; the harness re-runs all).
- Issues encountered:
  - Run-to-run noise on c1 is ±5%, so 3-rep medians flipped sign. Every decision was made on 8–15 rep medians.
  - Finding: c1 is now bound by the fixed DRAM read → write round trip on its all-keep cores (≈ the memcpy-chain
    floor), not by NoC occupancy, bank pressure or barrier granularity. Next lever: a cost-weighted core assignment
    (keep/edge tile = read + write, zero tile = write) so keep-heavy cores take fewer tiles. That is a
    work-distribution scheme change, out of this refinement's scope.
- Tests added:
  - `test_g6_triu_debug.py::test_bank_stagger` (4 cases).
  - `test_g6_triu_ablation.py` + `ablation_kernels/` (floor modes 0–9, profiling only).
  - `test_g6_triu_sweep.py`: new `G6_BS` axis and z512 / k512 shapes.

## Refinement 4 — g6_triu answers every ttnn.triu call itself
- Date: 2026-12-07
- What was done:
  - **Surface established (black box).** `ttnn_unit_test_refusals.md` lists 0 refused calls: no ttnn unit test calls
    `ttnn.triu`. Stock's surface was therefore taken from its binding signature `(input_tensor, *, diagonal=0,
    memory_config=None)`, its docstring and on-device probes (`probes/probe_001..005.py`):
    - dtypes: bf16, f32, bf8b, bf4b, int32, uint32 (uint16 / uint8 raise RuntimeError);
    - TILE: any rank (1-D upward), unaligned and zero-volume shapes;
    - ROW_MAJOR: rank >= 2 with tile-aligned last two dims, or zero volume; it is tilized, so **the output is always
      TILE**;
    - placement: DRAM / L1, interleaved / height / width / block sharded inputs. The output takes `memory_config`, else
      the input's memory config;
    - `diagonal`: an int32, with bool taken as an int. It raises TypeError for float / None / out-of-int32 and for a
      positional `diagonal`. A host-tensor input raises RuntimeError, a torch tensor TypeError;
    - mask: stock keeps (i, j) iff `j >= int32(i + diagonal)`. For `diagonal > 2**31 - H`, the rows
      `i >= 2**31 - diagonal` wrap and are kept whole, and every other row is zeroed.
  - **Op file.**
    - SUPPORTED dtype and layout widened to the six dtypes and to {TILE, ROW_MAJOR}.
    - The new signature is `g6_triu(x, *args, diagonal=, memory_config=None)`. It allocates a TILE output and
      launches no program for zero volume. `_mask_args` reproduces the int32 wrap with a row-split plan variant.
    - Error kinds match stock. `DiagonalTypeError(TypeError, ValueError)`; `UnsupportedAxisValue` is a RuntimeError.
    - **Two call contracts.** The stock forms (keyword or default `diagonal`) get stock's contract. The frozen Phase-0
      positional form `g6_triu(x, d)`, which stock never accepts and the golden suite uses, keeps its Phase-0
      contract: (1, 1, H, W) DRAM interleaved, any Python int clamped, ValueError for bool and everything else.
      This keeps the golden suite's `test_validation` / `test_diagonal_extremes` rows green: they pin the old
      refusals and 2**40 diagonals, which stock's keyword form treats differently.
  - **Kernels.** Reused: the classifier and walk, the block loop, the R2 split/owner write paths, the plan and the
    descriptor cache. Added:
    - `TileFmt<elem_bits, data_offset>`. Edge masks clear data bits, including the bf8b mantissa bytes and the bf4b
      nibbles after the 64 B exponent section, so kept elements stay a bit copy. Split edge halves are disabled for
      block-float (the plan falls back to "owner").
    - A row-split variant for the int32 wrap (`tile_delta<row_split>`, `mask_rows_tile`).
    - The ROW_MAJOR input path (`RmMode`, host knob `RM_TILIZE`):
      - **compute (default):** the reader issues one read per row of each run of consecutive nonzero tiles into a
        row-major block `block_tiles` wide and masks it in row-major form. A new compute kernel
        (`g6_triu_compute.cpp`) runs the `tilize<block_tiles>` helper. Both CBs are declared uint16 / uint32 (plus
        `fp32_dest_acc_en` + UnpackToDestFp32 + Lossless for 4-byte elements) so the tilizer moves raw bits. With
        float formats it canonicalized NaN → +inf, -0.0 → +0.0 and subnormal → 0, exactly as stock does.
      - **direct** (parked knob): 64 face-row-segment reads per tile. Legal only where segment offsets keep
        Blackhole's 64 B DRAM read alignment (4-byte elements) or for an L1 input.
      - **staged** (parked knob): row-run reads plus a RISC-V face rearrange.
    - Sharded and L1 tensors go through TensorAccessor on the existing flat-tile split.
  - **Host.** The plan carries the format, RM mode, input page geometry and row split. The descriptor cache key adds
    both memory configs and layouts. CB slot 3 is `cb_rm_rows`. `RM_COMPUTE_BLOCK_TILES` (None = the whole
    assignment) is passed into the cached plan explicitly.
- Accuracy achieved:
  - **Kept elements are a bit copy** (PCC=1.0, relative RMS=0) for every dtype, layout, rank and memory config of the
    grid, special values included. The bits are compared with `torch.triu`, and with stock on every position whose
    value stock does not canonicalize.
  - **Stock-only canonicalization** (its FPU multiply): NaN → +inf (bf16), -0.0 → +0.0, subnormal → 0. g6_triu keeps
    torch.triu's bits, which the golden special-value cases require.
- Golden test progress: 23/23 passing (with and without `EVAL_CAPTURE_L1=0`).
- A/B vs stock (device kernel ns, median of 11 launches per side in one session; `test_g6_triu_stock_ab.py` +
  `ab_report.py`). Stock is one BinaryNg program, plus a Tilize program for ROW_MAJOR:

  | form | stock | g6_triu | ratio |
  |---|---|---|---|
  | c1 bf16 512² d1 | 5907 | 2817 | 0.48 |
  | c4 bf16 512² d0 | 5960 | 2714 | 0.46 |
  | c2 bf16 2048² d1 | 58408 | 30981 | 0.53 |
  | c3 bf16 32² | 1971 | 1499 | 0.76 |
  | batch (2,3,256,256) | 9119 | 3886 | 0.43 |
  | rank3 (8,256,256) | 9933 | 5348 | 0.54 |
  | rank2 1024² | 15884 | 8517 | 0.54 |
  | unaligned (1,1,500,470) | 5778 | 2934 | 0.51 |
  | f32 512² | 8173 | 4689 | 0.57 |
  | bf8b 512² | 4580 | 3187 | 0.70 |
  | bf4b 512² | 3791 | 3059 | 0.81 |
  | int32 / uint32 512² | 10083 / 10077 | 4620 / 4606 | 0.46 |
  | RM bf16 512² | 13488 | 6656 | 0.49 |
  | RM bf16 2048² | 153775 | 32813 | 0.21 |
  | RM f32 / int32 512² | 23288 / 25047 | 8181 / 8165 | 0.35 / 0.33 |
  | L1 interleaved | 3515 | 2082 | 0.59 |
  | DRAM → L1 out | 4142 | 2532 | 0.61 |
  | height / width / block sharded | 9666 / 9656 / 9730 | 3160 / 3416 / 2255 | 0.33 / 0.35 / 0.23 |
  | RM height sharded | 10587 | 6127 | 0.58 |
  | sharded → DRAM / DRAM → sharded | 4685 / 5019 | 3239 / 2919 | 0.69 / 0.58 |

  **No case ties or loses.** The prior-supported cases are unchanged within noise vs R3: c1 2809 → 2817, c4
  2720 → 2714, c2 30.73 → 30.98 us. Zero-volume calls launch no program.
- Issues encountered:
  - **(1) Blackhole DRAM read alignment.** DRAM reads need source and destination congruent mod 64 B, so bf16
    16-element segments cannot be read straight into face order.
  - **(2) RM rearrange variants measured.** RISC-V word copies of the face rearrange measured 1.4–1.9x stock, and local
    NoC rearranges 1.0–1.2x. Per-tile 64 B row reads were read-latency bound (bf16 2048² 138 us).
    - Row-run reads into a block-wide tilize brought it to 33 us. Block width: whole assignment 33 us, 16 → 38, 8 → 43,
      4 → 58.
    - The 4-byte compute path is 8.2 us vs 18 us direct.
  - **(3) Float tilize is lossy.** Fast and float tilize canonicalize special values, so the uint16 / uint32 CB formats
    are used.
  - **(4) Spec conflict.** The golden suite (frozen) pins Phase-0 refusals and clamped 2**40 diagonals; these are kept
    only for the positional form, which stock refuses.
  - **(5) Finding: sharded inputs are not consumed natively.** Sharded inputs are read through TensorAccessor on the
    flat-tile split, not as zero-copy shards. It already beats stock 3–4x. A shard-local split would be a later perf
    lever.
- Tests added:
  - `test_g6_triu_ttnn_calls.py` (360 cases): every stock call form of the grid is compared with `ttnn.triu` on the same
    input (values or bits, shape, padded shape, dtype, layout, memory config, storage, new tensor), or with the same
    error kind where stock raises. It covers:
    - dtypes x layouts, ranks / shapes, zero volume;
    - diagonals including the int32 wrap, bad types, special values;
    - call styles, bad inputs, 5x6 memory configs x layouts, and the RM tilize knob modes.
  - `test_g6_triu_stock_ab.py` + `ab_report.py`: the A/B harness.
  - `probes/probe_001..005.py`: stock surface probes.
