# Changelog: aten_mm

## Phase 0 — Core Implementation
- **Date**: 2026-12-03
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime
  `bf16_out2d_dram`: output 2-D block split over the full grid, one `matmul_block` per block over the whole K range
  (fp32 partial by packer L1 accumulation), one downcast to bf16, per-core DRAM reads.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], transpose_a=[False], transpose_b=[False],
  alignment=[tile_aligned], weight_batch=[single]
- **Accuracy achieved**: PCC=0.9999986, max_abs_err=0.053–1.05 (scales with sqrt(K)), relative RMS=0.00167–0.00170
  (1.02–1.03× torch's own CPU bf16 matmul), ULP p99=3–4 (torch: 0), got/true ratio median 1.0000±6e-5, measured on
  4 shapes (K 32 → 8192) via test_aten_mm_precision_baseline.py
- **Golden suite at Phase 0**: 2 / 30 cells passing (per `verifier_report.json`): 2 supported_pass, 27 xfail_expected,
  0 supported_fail, 0 xpass_drift, 1 xfail_wrong_mode = `test_regression::test_float32_identity_keeps_low_bits`
  (non-registry-gated float32 test; the op refuses float32 correctly; clears with Refinement 2)
- **Issues encountered** (verifier, fixed in place):
  - `downcast_block` used per-tile CB credit and a per-tile DEST acquire inside a `bm*bn`-tile block. It is now
    block-expressed (`cb_partial_acc` waited once / popped once; output reserved/pushed per DEST batch).
    Perf-neutral on the DRAM-bound shapes (±1%); verified under `--dev`.
  - CB indices duplicated as literals on host and in the three kernels; now CT args from the host constants.
  - Probe finding queued as Refinement 1: transpose_b / non_aligned / batched compute correctly on zero-padded
    inputs, but non-zero K padding leaks into the result (max err 1180 vs ref std 31), so the reader K-pad
    zero-fill is required before `non_aligned` is claimed.
- **Tests added**: test_aten_mm.py (planner), test_aten_mm_debug.py, test_aten_mm_perf.py (+ skip-gated
  perf-target shapes, verifier), test_aten_mm_precision_baseline.py (verifier), probes/probe_001.py, probe_002.py

#### Verifier perf baseline (Blackhole, DEVICE KERNEL DURATION, median of 5 after warm-up)

| Shape (logical), bf16                          | Cores | Measured | SOL (weight @ 512 GB/s) | Gap                      |
|------------------------------------------------|-------|----------|-------------------------|--------------------------|
| (1,1024) @ w(3072,1024)^T: decode target*      | 96    | 32.7 µs  | 12.3 µs                 | 2.66× (target ≤ 16.0 µs) |
| (1,1024) @ w(1024,1024)^T*                     | 32    | 11.8 µs  | 4.1 µs                  | 2.9×                     |
| (1,3072) @ w(1024,3072)^T*                     | 32    | 32.4 µs  | 12.3 µs                 | 2.6×                     |
| (128,1024) @ w(3072,1024)^T: prefill*          | 96    | 65.8 µs  | 12.3 µs                 | 5.3×                     |
| (1,1024) @ w(16384,1024)^T: wide-N loose case* | 103   | 109.8 µs | 65.5 µs                 | 1.68×                    |

\* transpose_b / M=1 cells, measured with SUPPORTED widened in-process only (they enter SUPPORTED in Refinement 1).

### Implementer notes — regime `bf16_out2d_dram`

Built exactly as `op_design.md` → Blocking Model: output 2-D block split over the whole grid
(`split_work_to_cores(row_wise=True)`), one `matmul_block` call per block over the whole K range
(packer-L1 fp32 accumulation into caller-owned `cb_partial_acc`), one `copy` downcast per block,
per-core DRAM reads (stepping stone to `bf16_out2d_mcast`). CB inventory and capacities match
`l1_ledger.md` row for row; no ledger change.

Correctness: acceptance `test_aten_mm.py` 15 passed / 55 xfailed (`--dev` and non-dev). Golden
`test_golden.py` 2 passed / 27 xfailed; `test_regression.py::test_float32_identity_keeps_low_bits`
fails by design until R2 (float32 is outside Phase 0 SUPPORTED and that test is not xfail-gated).

Advisory deviation: the writer issues `noc_async_writes_flushed` per block-row (enough to recycle the
row's L1) and one `noc_async_write_barrier` at the end, instead of a full barrier per row.

#### Measured (Blackhole, 110-core grid, `--profile`, DEVICE KERNEL DURATION, HiFi4, half-sync DEST)

`tests/ttnn/unit_tests/operations/aten_mm/test_aten_mm_perf.py`, non-transposed B (transpose_b is R1).

| Shape (A @ B)                      | Block, cores, windows    | DRAM tiles (scheme) | Kernel ns | Aggregate DRAM GB/s |
|------------------------------------|--------------------------|---------------------|-----------|---------------------|
| (128,1024) @ (1024,3072) prefill   | 2×2, 96, 4×8             | 12672 (26.0 MB)     | 66 977    | 387                 |
| (32,1024) @ (1024,3072)            | 1×1, 96, 4×8             | 6240 (12.8 MB)      | 34 183    | 374                 |
| (32,1024) @ (1024,1024)            | 1×1, 32, 4×8             | 2080 (4.3 MB)       | 12 500    | 341                 |
| (4096,512) @ (512,4096) multi-wave | 4×13, 110 (3 waves), 3×6 | 102400 (209.7 MB)   | 543 919   | 386                 |
| (1024,1024) @ (1024,1024)          | 1×11, 96, 4×8            | 36864 (75.5 MB)     | 188 740   | 400                 |

Classification: **DRAM-bandwidth-bound on every shape.** Aggregate DRAM throughput is flat at
340–400 GB/s while the busiest core's compute load varies 5× (218–1068 ns per tile-matmul), so time
follows bytes, not FLOPs (HiFi4 tile-matmul ≈ 64 cycles ≈ 47 ns: compute is ≤ 25% of every wall
above). The bytes are the scheme's operand re-reads (`num_blocks_n·|A| + num_blocks_m·|B|`), exactly
as the regime table predicts for the stepping stone. Inferred from the throughput pattern, not yet from
a stubbed-payload ablation.

Where the headroom is (for the perf rounds, in design order):
- `bf16_out2d_mcast` (deferred regime): DRAM → `|A|+|B|+|C|`; prefill 12672 → 3584 tiles, the
  (32,1024)@(1024,3072) decode-like shape 6240 → 3200 (A re-read is half its bytes).
- Lamp L2/L9 (coarser blocks): `choose_output_blocking` is occupancy-first; e.g. (1024)³ picks 1×11 on
  96 cores (36864 tiles) where 4×4 on 64 cores reads 17408 tiles — at the measured ~390 GB/s that is
  ~90 µs vs 189 µs. Worth measuring before mcast lands.
- A-panel bank hot spot: every core of a block-row reads the same A pages in the same order (the A
  analogue of lamp L4); rotating the per-core issue order within a window is a cheap test.

Lamp findings so far:
- L6 (HiFi2): **misses the bf16 tolerance** (allclose rtol 2^-7; rms ~4.4e-3, ulp_p99 ~35,
  PCC 0.999994) on every shape tried — HiFi4 is required for torch-exact bf16 (`test_aten_mm_debug.py`).
- L7 (`dst_full_sync_en=True`, 8-tile subblocks): correct on prefill, multi-wave and ragged-K shapes;
  perf not measured yet (compute is not the bound in Phase 0).

## Refinement 1 — bf16 nn.Linear / bmm path: transposed weight, non-aligned shapes, batched B
- **Date**: 2026-12-03
- **What was done**: `SUPPORTED` gains `transpose_b=True`, `alignment="non_aligned"`, `weight_batch="batched"`
  (bf16, regime `bf16_out2d_dram`). transpose_b and batched B were already wired (reader page `n*Kt + k` +
  `matmul_block<transpose=true>`; `fold_batch=False` → `batch_groups = tensor_batch`, `b_batch_stride_tiles =
  Kt*Nt`); the substance is the **reader K-pad zero-fill** for `non_aligned` (op_design.md → Dataflow Strategy, R3):
  - new CT arg `k_pad_valid = K % 32` (host `MatmulGeometry.k_pad_valid`, single source); everything is
    `if constexpr`-gated on it, so tile-aligned K compiles to the Phase 0 reader.
  - only the window holding K tile `Kt-1` (once per block), only the block's valid A rows / B columns.
  - **face-granular, not a RISC store loop** (`KPadTilePlan`, built once per kernel): the padded tile's bytes
    that hold valid K are read from DRAM; the bytes that hold only K padding are **not read** but zeroed by a NoC
    loopback read from the zero page (`Noc::async_write_zeros`). Both land on the read counter in disjoint L1
    ranges, so the window's one `noc_async_read_barrier` covers both: no extra barrier, no extra CB handshake.
    K along tile rows (B as stored) is contiguous runs → NoC only. K along tile columns (A; B stored transposed)
    leaves the partial columns of one face pair when `K % 16 != 0`, zeroed by RISC stores after the barrier
    (≤ 8 words per face row, half-word store for an odd bf16 column).
  - first version (RISC stores over every padded byte) was correct but cost +4.5 µs on (128,1000)@w(3072,1000)^T
    and +10.5 µs (+26%) on (2048,40)@(40,2048) (ablation: fill forced off). Replaced by the face-granular fill.
- **Accuracy achieved**: PCC=0.9999985–0.9999986, relative RMS=0.00169–0.00173 (same as Phase 0) on
  (1,1024)@(1024,3072) tb∈{F,T}, (128,1024)@w(3072,1024)^T, (16,128,64)@(16,64,128) tb∈{F,T}, (15,1000)@w(50,1000)^T,
  (1,1024)@w(16384,1024)^T, (2,15,1024)@w(512,1024)^T.
- **Golden test progress**: bf16 `transpose_a=False` slice 9/9 passing (6 `test_op` + 3 `test_op_loose`); with Phase 0's
  `test_bfloat16_long_k` that is 10 supported_pass, 0 supported_fail, 0 xpass_drift. Remaining: 6 bf16
  `transpose_a=True` + 12 float32 cells xfail_expected; `test_float32_identity_keeps_low_bits` is still the float32
  `xfail_wrong_mode` artifact (Refinement 2).
- **Issues encountered**: none in correctness. The garbage-padding acceptance test fails without the fill (negative
  control: max err 1180 with 7.0 padding, as in the verifier's probe_002), passes with it.
- **Tests added**: `test_aten_mm_garbage_padding.py` (28 cases: K%32 ∈ {1, 2, 4, 8, 13, 16, 17}, 7.0 and NaN
  padding on every dim of both operands, tb both ways, batch-folded and batched B, ragged K window, many blocks);
  `test_aten_mm_debug.py::test_batched_forced_blocking` (batched path at forced 1×1 / 1×2 / 2×2 / 4×4 blocks);
  `test_aten_mm_perf.py::test_aten_mm_perf_nonaligned_k` (fill cost vs aligned twins); `test_aten_mm_perf_targets`
  now runs (was skip-gated on this refinement).

#### Measured (Blackhole, `--profile`, DEVICE KERNEL DURATION, one fresh run per variant, default config)

| Shape (logical), bf16                          | Cores | No fill (ablation) | RISC-store fill (v1) | Face-granular fill (shipped) | Aligned twin    |
|------------------------------------------------|-------|--------------------|----------------------|------------------------------|-----------------|
| (128,1000) @ w(3072,1000)^T (Kt=32, 4 windows) | 96    | 66.2 µs            | 70.7 µs              | 66.8 µs                      | K=1024: 66.2 µs |
| (2048,40) @ (40,2048) (Kt=2, 6×7 blocks)       | 110   | 41.2 µs            | 51.6 µs              | **38.8 µs**                  | K=64: 40.5 µs   |

The short-K shape is faster than with no fill at all: the all-padding faces are never read from DRAM.

No regression on the Phase 0 perf shapes (aligned K: fill compiled out): prefill 67.6 µs (Phase 0 67.0),
(32,1024)@(1024,3072) 33.8 (34.2), (32,1024)@(1024,1024) 12.0 (12.5), multi-wave 551.5 (543.9, +1.4%, noise
band), (1024)³ 187.6 (188.7). Perf targets now running natively: decode (1,1024)@w(3072,1024)^T 32.2 µs (verifier
32.7), (1,1024)@w(1024,1024)^T 11.7, (1,3072)@w(1024,3072)^T 32.4, prefill^T 66.3, wide-N 109.8.

Batched grid check (verifier note): (16,128,64)@(16,64,128) selects 2×2 blocks, 16 groups × 4 = 64 blocks on 64
cores, one wave (not one block per batch). Forced alternatives, measured: 1×1 on 110 cores (3 waves) 7.9 µs,
1×2 on 110 cores (2 waves) 6.5 µs, **2×2 on 64 cores 5.1 µs (selected)**, 4×4 = one block per batch on 16 cores
5.9 µs. The block counts per group are quantized (16 / 8 / 4), so no blocking reaches all 110 cores in one wave;
the selection's fewest-waves-first order picks the fastest.

## Refinement 2 — float32 to float32 accuracy (regime `fp32_sfpu_rank1`)
- **Date**: 2026-12-03
- **What was done**: `ttnn.float32` added to `SUPPORTED["dtype"]`, served by the new regime `fp32_sfpu_rank1`
  (`select_regime` already routed float32 there). Reused: the reader (K-pad zero-fill works unchanged at 4 KiB tiles),
  the writer, the work split, the K streaming (`choose_k_chunking`), the CB ids and `cb_a_chunk` / `cb_b_chunk` /
  `cb_out_block`. Added: one compute kernel `kernels/aten_mm_compute_fp32.cpp` (block operation
  `sfpu_fp32_matmul_block`, op_design.md → API Mapping R2; a separate file because it is a different compute engine
  with a different CB set — no `cb_partial_acc`, no downcast — selected by the descriptor from the regime), and a regime
  branch in the descriptor: block bound C10 `bn*(bm+1) ≤ 8`, Float32 CBs with `UnpackToDestFp32` on `cb_b_chunk`,
  no `cb_partial_acc`, full-sync DEST on this path, and compute-cost block selection (`FP32_SFPU_TILE_COST`, the bf16
  selection key is unchanged). The engine: `bm × bn` fp32 accumulators resident in DEST for the whole K range (one
  acquire / pack per block, packed straight into the Float32 output CB); B tiles unpacked to DEST in fp32
  (`copy_tile`, or `transpose_tile`'s 32-bit unpack-to-dest path for `transpose_b`) and rearranged row-oriented by
  SFPTRANSP; rank-1 updates `C[r,:] += A[r,k]·B[k,:]` with `A[r,k]` read from L1 by the math RISC and splatted with two
  SFPLOADI; the 32 products of a K tile summed in LREGs then folded into DEST (two-level summation); per-window
  MATH→UNPACK release handshake before `cb_pop_front(cb_a_chunk)` (cap C11).
- **Accuracy achieved** (golden operands, vs float64): PCC = 1.000000000 (≥ 0.999999 required), relative RMS
  1.44e-7 (decode (1,1024)@(1024,3072), tb 0/1), 1.48e-7 (prefill (128,1024)@(1024,3072), tb 0/1), 1.07e-7
  (attention (16,128,64)@(16,64,128), tb 0/1), 2.28e-7 (long-K (64,4096)@(4096,64)), 1.46e-7 ((15,1000)@w(50,1000)^T);
  worst allclose margin 0.074 of the golden limit (rtol 1e-5, atol 1e-5·std). torch's own CPU fp32 matmul on the same
  operands: 1.45e-7..5.74e-7 — the op is more accurate on every cell (two-level summation). A @ I is bit-exact
  (`test_float32_identity_keeps_low_bits`). math_fidelity has no effect on this path (identical numbers HiFi4..LoFi).
- **Golden test progress**: 18 / 30 passing (all 6 float32 `transpose_a=False` `test_op` cells, the float32 loose
  case, `test_float32_identity_keeps_low_bits` — the former `xfail_wrong_mode` entry — plus the 10 prior bf16 cells);
  12 xfail_expected (the `transpose_a=True` cells, Refinement 4); 0 supported_fail, 0 XPASS.
- **Issues encountered**:
  - First light was correct but slow (decode 360 µs, long-K 1340 µs). Ablations on the device (constant splat; inline
    B loads; no splat at all; whole rank-1 sweep removed → 65 µs DRAM floor at decode) classified it as math-RISC
    instruction-issue bound. Levers kept, each measured: (1) the TRISC L1 data cache is off at boot, so every A
    element read stalled the RISC — switched on per window (decode 360 → 302, long-K 1340 → 1074); (2) K-sweep B row
    layout + `ADDR_MOD_6` auto-advance + replayed k-step bodies (pair path 6.7 → 4.7 µs per tile product: prefill
    859 → 595); (3) tile-quad kernel (3.5 µs per tile product) enabled by running this regime full-sync DEST and
    choosing blocks by compute cost (prefill 595 → 458, attention 42.5 → 32.0).
  - Deviation from op_design (recorded there): `dst_full_sync_en` is not honored on the float32 path (always
    full-sync); it is a perf-only knob and half-sync's math/pack overlap is worthless when the accumulators are
    resident for the whole K range and packed once per block.
  - Precision-matrix gate for bf16 uniform inputs: all-positive inputs give outputs with a large mean, so the single
    bf16 output rounding (≤ 0.5 ULP, unavoidable) reads as PCC ~0.998 / rel RMS up to 0.09 against std — torch's own
    bf16 matmul is identical (1.00x); that subset is gated against torch's floor (rel RMS ≤ 1.10x, ULP p99 ≤ 1).
- **Tests added**: `test_aten_mm_fp32_debug.py` (26: every C10 block shape incl. pair / quad / pair+single / bm 7,
  both caller sync settings, both `transpose_b`, LoFi ignored, multi-block cores, bit-exact position / permutation
  checks); `test_aten_mm_garbage_padding.py::test_garbage_k_padding_fp32` (28: 7.0 / NaN K padding at 4 KiB tiles);
  `test_aten_mm_precision_matrix.py` (130: 8 shapes × bf16/fp32 × HiFi4..LoFi × uniform/normal + the
  `fp32_dest_acc_en=False` contract) with `precision_matrix_results.md`; `test_aten_mm_perf.py::test_aten_mm_perf_fp32`
  and `::test_aten_mm_perf_fp32_blocking` (per-kernel price); probes 005-006.

#### Measured: float32 vs bfloat16 (Blackhole, `--profile`, DEVICE KERNEL DURATION, one fresh run per variant)

| Shape (logical)                             | fp32 cores, block | fp32 first light | fp32 shipped | bf16 (same run set) | fp32 / bf16 |
|---------------------------------------------|-------------------|------------------|--------------|---------------------|-------------|
| decode (1,1024) @ w(3072,1024)^T            | 96, 1×1           | 360 µs           | **296 µs**   | 32.5 µs             | 9.1×        |
| prefill (128,1024) @ w(3072,1024)^T         | 96, 1×4           | 933 µs           | **458 µs**   | 65.5 µs             | 7.0×        |
| attention (16,128,64) @ (16,64,128)         | 64, 1×4           | 54 µs            | **32 µs**    | 5.1 µs (R1)         | 6.3×        |
| long-K (64,4096) @ (4096,64) (golden loose) | 4, 1×1            | 1340 µs          | **1083 µs**  | —                   | —           |

Per-kernel price (prefill, forced blockings, µs per 32×32×32 tile product): single (bn=1) 8.8, pair (bn=2) 4.7,
pair + single (bn=3) 6.0, quad (bn=4) 3.5. bf16 perf shapes unchanged by this refinement (prefill 67.4 µs, decode
target 32.5, multi-wave 546.6, (1024)³ 187.1 — all within noise of Refinement 1).

Where the remaining time is: the math RISC builds one splat (L1 load + two SFPLOADI words, ~6 RISC instructions) per
output-tile row per k; with one output tile sharing an A element (decode, long-K: the shapes whose output under-fills
the grid choose `1×1`) that is ~30 RISC instructions per 4 MADs. Next levers (not done here): an fp32 split-K regime
for under-filled grids (long-K 4 → ~110 cores; decode 96 → 110 with K slices), and splat words precomputed by an idle
RISC (lw/sw pairs instead of build-and-store, est. −30% on the single-tile path).

## Refinement 3 — Speed up the decode target `(1,1024) @ w(3072,1024)^T`
- **Date**: 2026-12-03
- **What was done**: built regime `bf16_out2d_mcast` (op_design.md → Regimes): A is multicast along block-rows so
  each A row-panel crosses DRAM once per block-row instead of once per block. The float32 engine shares the reader and
  writer, so it uses the same delivery. As built:
  - **Channel**: one `ttnn.Mcast` (fixed sender = the block-row's first core, receivers grouped `RowMajor` in runs of
    `num_blocks_n`; `split_work_to_cores(row_wise=True)` assigns block ids in that same (y, x) order, which the host
    checks). It is attached when `a_mcast_applies`: one block per core (one wave), `num_blocks_n > 1`, the A K-panel
    ≤ `A_PANEL_BYTES_MAX` (256 KiB), and the A re-reads removed ≥ `A_MCAST_MIN_SAVED_BYTES` (1 MiB). Otherwise the
    channel is absent and every core reads its own A per window, as before (`A_MCAST = False` restores the old delivery
    and blocking key everywhere).
  - **Panel-resident, no handshake**: `cb_a_chunk` holds the core's whole A K-panel (`num_k_chunks` windows, same slot
    layout), each slot written once, so the injector needs no readiness handshake and no core waits on another core's
    progress.
  - **A on the writer (BRISC, NoC1)**: new block operation `deliver_a_panel` in the writer. The injector reads the
    panel (with the R1 K-pad zero-fill, now shared via `kernels/aten_mm_dataflow_common.hpp`), sends it once (Flag
    data-ready), and receivers `receive()`; both push the panel. The reader streams B only (`a_from_writer` CT flag)
    and never waits on A.
  - **Blocking key**: under the channel, A counts once per block-row in the DRAM term. One-wave shapes with tied
    occupancy now pick tall blocks (prefill 2×2 → 4×1: B is read once, and A is multicast to 95 cores).
  - **Not built**: the B channel along block-columns. Cores sharing an `n_block` are `num_blocks_n` apart in the
    row-major assignment, which the helper's consecutive grouping can't express without a 2-D core remap. With the
    A-aware key, every R3 shape picks `num_blocks_m = 1`, so B already crosses DRAM once on all of them.
- **How it got there** (each step measured, decode device-ns):
  1. Fresh baseline 32.3 µs. The upper bound, with A's DRAM reads stubbed, is 17.0 µs; that is the B-only floor.
  2. Per-window handshake multicast on the reader's NoC0: 27.7 µs, while wide-N got worse (109.5 → 112.3 µs).
     Ablation (injector skips its A reads): 21.8 µs. Two things bound: the injector's A-read latency on every window,
     and per-window lockstep across ~100 cores. Wide-N was +19 µs over its floor from the lockstep alone.
  3. Panel-resident, no handshake, Counter round per window: 21.3 µs. Zones: 4 window sends took 10 µs (2.5 µs each)
     on NoC0, which every core's B responses saturate; the panel read took 3.9 µs. A single Flag send took 2.3 µs,
     but the wall didn't move, because receivers' B streams idled while waiting on A.
  4. A on the writer / NoC1, single send: **17.0 µs = the B-only floor** (the A delivery is fully hidden).
  5. Per-window Counter sends on NoC1 (to cut the head latency on small shapes): worse everywhere (prefill
     22.3 → 29.3 µs, decode 1024² 7.6 → 12.0 µs). Reverted to the single send.
  6. Small latency-bound guards regressed by the hop: (15,1000)@w(50,1000)^T 5.7 → 6.2 µs, batched 5.3 → 5.9 µs.
     That cost is the hop itself, not the blocking change: forcing 2×2 with the multicast gave 6.9 µs. Fixed by the
     1 MiB saved-bytes gate (batched saves 768 KiB, (15,1000) 64 KiB, decode 1024² 2 MiB, every R3 shape ≥ 6 MiB).
- **Accuracy achieved**: unchanged math (same compute kernels, same K order). Golden: PCC 0.9999986 / rel RMS ≈ 1.7e-3
  (bf16), PCC 1.0 / rel RMS ~1.4e-7 (fp32) on decode, prefill, attention and the loose cases. Precision baseline and
  matrix: 130 + baseline cases pass.
- **Golden test progress**: `transpose_a=False` slice 18/18 (12 `test_op`, 4 `test_op_loose`, 2 `test_regression`);
  the remaining 12 `transpose_a=True` cells are xfail_expected (Refinement 4). No SUPPORTED change.
- **Issues encountered**: (a) the K-pad NoC zero addresses L1 relative to the CB write pointer, but a panel window is
  not at the write pointer; `read_k_padded_tile` now derives the base from `cb.get_write_ptr()`. (b) `--profile` runs
  intermittently exit 70 with no CSV (tracy wrapper); a rerun succeeds. (c) This checkout's `run_safe_pytest.sh` has
  no `--no-py-zones`.
- **Tests added**: `test_aten_mm_mcast.py` (36 + 1 skip). It asserts the channel is attached / gated off / absent as
  predicted, per dtype, and checks correctness through it: one group, batched groups, a ragged last block-row,
  transpose_b both ways, garbage 7.0 / NaN K padding with K % 16 ≠ 0 (the injector's zero-fill reaching receivers),
  float32, and `A_MCAST = False`. Also `test_aten_mm_perf_r3.py`: the perf A/B, 16 shapes × multicast on/off.

#### Measured (Blackhole 11×10, `--profile`, DEVICE KERNEL DURATION, one fresh run per arm, same session)

| Shape (logical)                                   | Cores        | DRAM path (A_MCAST off) | A multicast                            | SOL (weight @ 512 GB/s)      |
|---------------------------------------------------|--------------|-------------------------|----------------------------------------|------------------------------|
| **decode (1,1024) @ w(3072,1024)^T** (R3 target)  | 96           | 32.3 µs                 | **16.9 µs** (16.7–17.1 over 4 runs)    | 12.3 µs (1.37×; target 16.0) |
| wide-N (1,1024) @ w(16384,1024)^T (loose)         | 103          | 109.2 µs                | **93.5–94.6 µs**                       | 65.5 µs (1.44×)              |
| prefill (128,1024) @ w(3072,1024)^T               | 96           | 66.1 µs (2×2)           | **22.3 µs** (4×1)                      | 12.3 µs                      |
| decode (1,1024) @ w(1024,1024)^T                  | 32           | 11.9 µs                 | 7.7 µs                                 | 4.1 µs                       |
| decode (1,3072) @ w(1024,3072)^T                  | 32           | 32.3 µs                 | 21.7 µs                                | 12.3 µs                      |
| guard: prefill aligned (128,1024)@(1024,3072)     | 96           | 67.3 µs                 | 22.6 µs                                | —                            |
| guard: (15,1000) @ w(50,1000)^T                   | 2            | 5.8 µs                  | 5.7 µs (gated off)                     | —                            |
| guard: batched (16,128,64)@(16,64,128)            | 64           | 5.4 µs                  | 5.3 µs (gated off)                     | —                            |
| guard: fp32 (64,4096)@(4096,64)                   | 4            | 1083.0 µs               | 1083.0 µs (panel > cap)                | —                            |
| guard: multi-wave (4096,512)@(512,4096)           | 110          | 549.0 µs                | 532.9 µs (absent; same kernels, noise) | —                            |
| P0: (32,1024)@(1024,3072) / (32,1024)@(1024,1024) | 96 / 32      | 33.9 / 12.3 µs          | 17.9 / 7.9 µs                          | —                            |
| P0: (1024,1024)@(1024,1024)                       | 96           | 188.4 µs                | 176.3 µs                               | —                            |
| fp32 decode / prefill / attention                 | 96 / 96 / 64 | 296.4 / 476.1 / 32.0 µs | 283.4 / 448.1 / 31.6 µs                | —                            |

What binds now: the B stream alone. Decode sits on the B-only floor (17.0 µs measured with A's reads stubbed): 6.29 MB
in ~16 µs on the readers, ~400 GB/s, 78% of the 512 GB/s peak. Each core keeps one 8-tile B window in flight behind
one barrier. Measured on the A-free kernel: larger K windows are worse (16: 17.4 µs, 32: 18.2 µs: longer fill and
tail), and rotating each core's in-window issue order (lamp L4, bank stagger) gave −2% decode / −4% wide-N. Next
levers, which are Refinement 6's lamps and not landed here: L3 (two B windows in flight via read transaction IDs;
the reader now carries B only, so the trid split is clean), L4 stagger, and L5 (half of B on the writer's NoC1, which
sits idle on receivers once the A panel has landed). Prefill (22.3 µs, the same B volume as decode) is ~5 µs above
decode: its 4×1 block does 4× the tile-matmuls per core. Refinement 6 classifies it.

## Refinement 4 — transpose_a (both dtypes)
- **Date**: 2026-12-03
- **What was done**: `True` added to `SUPPORTED["transpose_a"]` for bfloat16 and float32. Built natively in the
  existing kernels, one dispatch, per op_design.md R5:
  - **Dataflow (shared)**: `load_a_window` in `aten_mm_dataflow_common.hpp`, used by both the reader and the A-multicast
    injector, takes `transpose_a` / `m_tiles_per_image` as CT args. `a_row_page` reads the stored tile (k, m) into the
    logical window slot (m, k), at page `bg*a_batch_stride + img*Mt*Kt + k*Mt + m`, where (img, m) splits the folded
    M per image. The K-pad zero-fill plans the stored A^T with K along its **rows** (`make_a_k_pad_plan`): NoC zeros
    only, no RISC partial-column stores. The window, and the multicast panel, carry **stored** tiles. The injector
    sends before any transpose: `send()` guards the source, so the push that lets compute transpose in place cannot
    race the multicast.
  - **bf16 (`transpose_a_window`)**: `cb_a_stored` (id 4) is a second format descriptor on `cb_a_chunk`'s allocation
    (`_cb(..., alias_indices=...)`, 0 extra bytes). The reader / injector push A there. In `matmul_block`, the
    `PreKBlockFn` `TransposeAWindow` waits the stored window, reserves the same bytes as `cb_a_chunk`, transposes
    each valid tile (`transpose_tile` → DEST → `pack_tile<out_of_order>` back to its own slot) in `DEST_AUTO_LIMIT`
    batches, then pushes. It first resets packer L1 accumulation, which the multiply leaves on. The
    `PostKBlockFn` `ReleaseAStoredWindow` pops `cb_a_stored` after the multiply popped `cb_a_chunk`.
    `InitMode::ShortAfterPreKBlock` restores matmul state per window. ta0 compiles to the previous kernel
    (`NoPreKBlock`, `InitMode::Short`).
  - **float32**: no data movement. The SFPU splat reads A[r, k] = S[k, r] from the stored tile through `AAddr<true>`:
    row and K offsets swap, row step 1, k step 16 words. It covers the single / pair / quad kernels.
- **Accuracy achieved** (golden `transpose_a=True` cells; identical to ta0, because the transposes are exact):
  - bf16: PCC 0.9999986, rel RMS 1.69e-3 on (1,1024)@(1024,3072), (128,1024)@(1024,3072) and (16,128,64)@(16,64,128),
    both `transpose_b`.
  - float32: PCC 1.0, rel RMS 1.07e-7..1.49e-7.
- **Golden test progress**:
  - `transpose_a=True` slice: 12/12 `test_op` (bf16 + fp32 × tb ∈ {F, T} × 3 INPUTS), plus the decode
    `ta=False tb=True` representative.
  - The other 17 `transpose_a=False` tests ran only on compile-time-identical paths (18/18 at R3), so the golden total
    is expected to be 30/30. I did not run the full suite myself.
- **Perf** (Blackhole, `--profile`, DEVICE KERNEL DURATION, one session, `test_aten_mm_perf_r4.py`):

  | Shape (logical)                                         | Cores        | ta0                     | ta1                     | ta1 / ta0          |
  |---------------------------------------------------------|--------------|-------------------------|-------------------------|--------------------|
  | decode (1,1024)@w(3072,1024)^T (R3 target, A multicast) | 96           | 17.1 µs                 | 17.1 µs                 | 1.00               |
  | prefill (128,1024)@w(3072,1024)^T (4×1, multicast)      | 96           | 22.4 µs                 | 25.4 µs                 | 1.13               |
  | guard: prefill aligned (128,1024)@(1024,3072)           | 96           | 22.2 µs                 | 25.5 µs                 | 1.15               |
  | guard: (15,1000)@w(50,1000)^T                           | 2            | 5.8 µs                  | 6.0 µs                  | 1.03               |
  | guard: batched (16,128,64)@(16,64,128)                  | 64           | 5.4 µs                  | 5.7 µs                  | 1.04               |
  | guard: fp32 (64,4096)@(4096,64)                         | 4            | 1083.0 µs               | 1149.6 µs               | 1.06               |
  | guard: multi-wave (4096,512)@(512,4096)                 | 110          | 533.0 µs                | 548.1 µs                | 1.03               |
  | fp32 decode / prefill / attention                       | 96 / 96 / 64 | 282.8 / 448.5 / 31.7 µs | 317.9 / 476.4 / 34.2 µs | 1.12 / 1.06 / 1.08 |

  - The ta0 column matches the R3 / R2 numbers, so there is no regression.
  - bf16 ta1 costs one unpack + pack per A tile per block. At decode, that hides under the B DRAM stream: the transpose
    runs in the PreKBlockFn before the B wait. On the compute-heavier prefill block it costs +3 µs for 128 tiles per
    core (≈ 23 ns ≈ 32 cycles per tile, close to unpack/pack throughput).
  - float32 ta1 reads 32 face-rows of the stored tile per output row group instead of 8, so the math RISC's L1 data
    cache reuse is lower.
  - Next lever, not built because it is a scheme change: for ta1 + tb1, compute C^T = b_stored · a_stored with no
    input transpose, and transpose only the bm·bn output tiles in the downcast (fp32 `transpose_dest`). Prefill
    would do 4 transposes per core instead of 128. It swaps operand roles through the reader, compute and the A
    multicast.
- **Issues encountered**: none on device; first light passed under `--dev`. As in R3, this checkout's
  `run_safe_pytest.sh` has no `--no-py-zones`.
- **Tests added**:
  - `test_aten_mm_transpose_a.py` (86 passed, 2 skipped):
    - garbage 7.0 / NaN K padding on the stored A^T and on B: the R1 shape set × both dtypes × tb. With the
      stored-row fill ablated, 9/12 sampled cases fail.
    - the A multicast with ta1 (channel attached, plus garbage padding through it).
    - several blocks per core, a ragged K window (Kt=13), ragged output blocks, 4-D folded batch, the 3-D linear with
      M padding.
    - `dst_full_sync_en` (8-tile DEST batches).
  - `test_aten_mm_perf_r4.py`: the ta0 / ta1 perf pairs above.

## Refinement 5 — Fill the grid on the under-filled decode shapes (split-K)
- **Date**: 2026-12-03
- **What was done**: built regime `bf16_splitk_combine` (op_design.md → Regimes; "R5 as built"), with a root combine,
  as one dispatch on the existing kernels.
  - **Host**:
    - `select_regime` gains the split-K branch (`splitk_applies`: bf16, `2*batch_groups*Mt*Nt ≤ G`,
      `Kt ≥ 2*K_SLICE_MIN_TILES`).
    - `choose_k_split` gives `Gk = min(G // num_blocks, ceil(Kt/8), 1 + 64 // (bm*bn))` and slices of `ceil(Kt/Gk)`
      tiles. Gk is re-derived so no slice is empty; the last slice is the shortest.
    - Work units are `(block-row, K slice, n_block)` with n fastest, one per core. The R3 A multicast composes
      unchanged: each group of `num_blocks_n` cores shares one (block-row, K slice) panel.
    - Per-core K range, window count (`k_windows`) and role (`K_SLICE_WHOLE / ROOT / PEER`) are runtime args.
      `k_chunk_tiles` stays a CT arg, sized for the largest slice.
    - Knob `SPLIT_K` (False restores the R4 schedule everywhere).
  - **Peer** (every slice but the last):
    - Compute stops after `matmul_accumulate_block`.
    - The writer (`send_partial`, NoC1) consumes `cb_partial_acc` directly: it NoC-writes the fp32 partial into the
      root's `cb_partial_gather` slot, write barrier, increments the root's semaphore, atomic barrier.
    - No `cb_partial_handoff`: on a peer the writer is the accumulator's only consumer, so the copy pass and CB the
      design planned are not needed.
  - **Root** (the last, shortest slice):
    - The reader (`gather_partials`) waits for `Gk-1` increments after its own K stream, then pushes the gather.
    - Compute `combine_block`: one `eltwise_chain` over `grid(Gk-1, bm*bn)`. Each gathered tile is reloaded
      `UnpackToDestFp32` and packed with `L1Accumulation::AddToExisting` and strided addressing (row stride 0) onto
      tile t of the still-reserved `cb_partial_acc`. The partial sums stay fp32 throughout, the fold order is fixed,
      and `downcast_block` is unchanged.
  - **Reduce-scatter**: not built. Under the selection, `bm*bn = 1 < Gk` on every split-K shape, so it is
    unreachable. The root combine is general in `bm*bn` (tested with forced 1×2 / 2×1 blocks).
- **Measured** (Blackhole 11×10, `--profile`, DEVICE KERNEL DURATION, `test_aten_mm_perf_r5.py`; whole-K = `SPLIT_K`
  off on the same build; baseline = the R4 code, measured at the start of this session):

  | Shape (bf16, logical)                     | R4 baseline       | whole-K arm | **split-K**                  | SOL (weight @ 512 GB/s) | gap   |
  |-------------------------------------------|-------------------|-------------|------------------------------|-------------------------|-------|
  | **(1,1024) @ w(1024,1024)^T** (target)    | 7.7 µs / 32 cores | 7.7         | **7.3–7.4 µs** / 96 (Gk 3)   | 4.1 µs                  | 1.8×  |
  | **(1,3072) @ w(1024,3072)^T** (target)    | 21.7 µs / 32      | 21.8        | **17.4–17.9 µs** / 96 (Gk 3) | 12.3 µs                 | 1.43× |
  | (32,1024) @ (1024,1024) (P0)              | 7.8 / 32          | 7.8         | 7.3 / 96                     | —                       | —     |
  | guard (15,1000) @ w(50,1000)^T            | 5.7 / 2           | 6.1         | **3.6** / 8 (Gk 4)           | —                       | —     |
  | (2,15,1024) @ w(512,1024)^T               | —                 | 8.7 / 32    | 7.6 / 96                     | —                       | —     |
  | (32,4096) @ (4096,32) (split-K pin)       | —                 | 15.7 / 1    | **5.2** / 16 (Gk 16)         | —                       | —     |
  | (64,8192) @ (8192,512) (precision long-K) | —                 | 84.5 / 32   | **46.8** / 96                | —                       | —     |

  Non-split shapes, same session, before → after:
  - R3 decode target 17.4 → 17.1–17.4 µs.
  - Prefill 22.1 → 22.4; guard prefill aligned 22.5 → 22.6–22.7.
  - Batched 5.2 → 5.3–5.4; fp32 long-K 1083 → 1083; multi-wave 540.9 → 533.9–547.7; wide-N 93.7 → 94.7.
  - P0 (32,1024)@(1024,3072) 17.7 → 17.9 (median of 3: 17.6 / 17.9 / 18.5); square 1k 175.1 → 175.3.
  - fp32 decode / prefill / attention 282.8 / 447.8 / 32.6 → 284.3 / 448.4 / 32.8.
  - All within the ±2–3% noise band: no regression.
- **Bottleneck now** (cumulative ablation on the split-K arm: full → −peer rendezvous → −A delivery → −B stream →
  −store → −compute):

  | Shape            | full | −peer | −A   | −B  | −store | −compute (sync floor) |
  |------------------|------|-------|------|-----|--------|-----------------------|
  | decode 1024²     | 7.4  | 6.4   | 6.6  | 2.0 | 1.7    | 1.1 µs                |
  | decode 3072×1024 | 17.4 | 16.8  | 16.4 | 3.0 | 2.6    | 1.2 µs                |

  - Both targets are DRAM-bound. The B stream takes ≈ 4.6 µs (2.1 MB, ≈ 456 GB/s) and ≈ 13.4 µs (6.29 MB,
    ≈ 470 GB/s): about 90% of the 512 GB/s peak, against ~290–340 GB/s on 32 cores before.
  - The A multicast stays hidden.
  - The combine rendezvous costs 1.0 / 0.6 µs. Of that, the 4 KiB write + its barrier is ≈ 0.2–0.3 µs (ablated
    separately). The rest is inherent to any combine: the root's fold/downcast/store starts after the slowest peer.
  - That is why decode 1024² moves only 5%: three times the cores stream its 2.1 MB at ~1.3× the rate, but the
    fixed ~1.1 µs floor, the ~0.6 µs store/compute tail and the 1.0 µs combine are now ~40% of its 7.3 µs.
- **Levers tried and not kept**:
  - `K_CHUNK_TILES_MAX` ∈ {12, 16, 32} on the split-K shapes (one whole-slice window, no packer L1-accumulate pass):
    flat to worse (decode 3072×1024 17.7 → 17.8 / 18.1 / 18.9 µs; decode 1024² 7.4 → 7.6), as R3 found. Stays 8.
  - Dropping the write barrier before the semaphore increment: not adopted. It would save ≈ 0.2 µs, but no
    write→atomic ordering guarantee is documented.
- **What next, and why not here**: the B stream is the wall. Refinement 6's lamps (L3 two B windows in flight via
  read trids, L4 bank stagger, L5 part of B on the writer's NoC1) target exactly this and are out of this heading's
  scope. Past those, decode 1024² is bounded by the ~1.1 µs sync floor plus the combine: a fused fold + downcast
  (one SFPU chain instead of an L1-accumulate pass plus a copy) would save one unpack/pack pass on the root
  (est. ≤ 0.1–0.2 µs, inside the noise band). For float32, an fp32 split-K (the R2 outcome's lever) is the same
  scheme on the SFPU engine.
- **Accuracy achieved**: identical to whole-K at the reported precision.
  - Split-K and whole-K give the same PCC and rel RMS on every split-K shape:
    - (1,1024)@w(1024,1024)^T: PCC 0.9999986, rel RMS 1.664e-3.
    - (1,3072)@w(1024,3072)^T: PCC 0.9999985, rel RMS 1.740e-3.
    - (15,1000)@w(50,1000)^T: PCC 0.9999985, rel RMS 1.747e-3.
    - (32,4096)@(4096,32): PCC 0.9999987, rel RMS 1.638e-3.
    - (64,8192)@(8192,512): PCC 0.9999986, rel RMS 1.701e-3.
    - (2,15,1024)@(1024,512): PCC 0.9999986, rel RMS 1.669e-3.
  - That is 1.01–1.02× torch's CPU bf16 floor. The combine adds partials in fp32 (packer L1 accumulation, lossless
    reload), so only rare bf16 roundings can move.
  - The precision baseline passes, including `(64,8192)@(8192,512)`, which now takes split-K.
- **Golden test progress**: targeted slice 14/14 passed (every golden cell that now takes split-K: `test_op_loose`
  (15,1000)@(1000,50) tb and (2,15,1024)@(1024,512) tb, `test_regression::test_bfloat16_long_k` (Gk 13), plus the bf16
  decode / attention `test_op` cells and the float32 loose / regression cells). No SUPPORTED change; R4 was 30/30.
- **Issues encountered**:
  - Under `--dev`, every peer writer tripped the end-of-kernel assert `ncrisc_noc_nonposted_atomics_flushed`
    (brisck.cc:92): the remote semaphore increment was still in flight at exit. Fixed with
    `noc_async_atomic_barrier()`. Default mode compiles the assert out, so it had passed there.
  - `if constexpr` in the non-template `kernel_main` does not discard, so the runtime-carrying PreKBlockFn is built
    by a small function template.
  - The R3 / R4 tests' "A channel attached" proxy (`len(desc.semaphores) > 0`) now ignores the split-K gather
    semaphore (`SEM_PARTIAL_GATHER`). The assertion intent is unchanged.
- **Tests added**:
  - `test_aten_mm_split_k.py`, 38 cases, 21 device cases also clean under `--dev`:
    - Regime-pinned: (32,4096)@(4096,32) is split-K on 11 grid sizes from 2 to 140 cores;
      (128,1024)@(1024,3072) never is; float32 never is.
    - `choose_k_split` edge cases.
    - Correctness through every role and edge: both targets, Gk 16 roots, ragged slices with fewer windows on the
      last slice, transpose_a / transpose_b, folded batch, batched B groups.
    - Garbage 7.0 / NaN K padding on the root's slice (K % 16 ≠ 0).
    - Forced multi-tile blocks, the `SPLIT_K = False` knob, and repeated calls (semaphore / CB state on re-launch).
  - `test_aten_mm_perf_r5.py`: the perf A/B above. `perf_csv.py`: a CSV reader for the perf files (not a test).

## Refinement 6 — Co-tune the cheap perf lamps on prefill and decode
- **Date**: 2026-12-03
- **What was done**: every lamp the heading names was built as a host knob (one source of truth in
  `aten_mm_program_descriptor.py`) and measured on device, alone and combined. Kept ones ship on; correct ones that
  did not win are parked as live knobs at a no-op default; L5 and L7 were measured out.
  - **Kept (L3, ring depth)**: `B_CHUNK_DEPTH` 2 → 3. On the A-multicast path compute cannot start before the A panel
    lands, and with two windows the B reader stalled on `reserve_back` behind it. With three, B keeps streaming
    during the panel's delivery: prefill 22.2 → 20.6 µs. Flat on every other measured shape, never worse.
  - **Kept (L4, issue order)**: `B_STORED_PAGE_ORDER`. With `transpose_b` the reader issues a B window column by
    column, so consecutive reads are consecutive stored pages on round-robin DRAM banks; before, it went K row by K
    row, `bn` reads in a row on one bank. Wide-N (1,1024)@w(16384,1024)^T 93.5 → 86.3 µs.
  - **Kept (L2 / L9, output blocking)**: `DRAM_AWARE_BLOCKING`. The occupancy-first key ignored operand re-reads; on
    (1024)³ it picked 1×11 blocks that read B 32 times. A cost model now re-prices the candidates, fitted on 13
    forced blockings of (1024)³ and (4096,512)@(512,4096), all within ~10%: the busiest core's tile products at
    44 ns plus every DRAM crossing at 470 B/ns, added (max() does not fit). The priced pick replaces the occupancy
    pick only when it predicts ≥ 1.1× on a shape predicted at ≥ 20 µs. Small latency-bound shapes keep their
    measured-best blocks. Applies to bf16 without split-K only (split-K fills the grid along K; float32 has its own
    compute-cost key). Passed positionally, so the tests' `lambda *args` overrides still work.
  - **Parked, correct (L3, trid ring)**: `READS_IN_FLIGHT` (default 1 = one barrier per window). For T ≥ 2 the reader
    tags window w with transaction id (w % T) + 1 and retires the oldest by a per-id barrier. It lands each window
    `in_flight` slots past the lagging write pointer, wrapped by hand, across blocks. The K-pad window is retired
    by a full barrier, because its NoC zeros are not counted per id. T is clamped to the A and B rings and to the
    255-read per-id counter. Measured flat to +3% (decode 17.0 → 17.4–17.5 µs). The aggregate B stream already runs
    at ~460 GB/s with 96 × 16 KiB in flight, so in-flight depth per core is not what binds.
  - **Parked, correct (L4, cross-core stagger)**: `B_BANK_STAGGER` (RT arg `b_issue_rotation = rank % k_chunk_tiles`).
    Wide-N −4 to −5% on its own, a tie once the stored-page order is on (86.4 vs 86.6 µs).
  - **Parked, correct (A delivery, "what else binds" on prefill)**: `A_MCAST_PER_WINDOW`. One multicast per K window
    on a Counter data-ready channel, with the injector's next window read in flight during each send, pushed per
    window. Prefill 20.7 → 29.3 µs, decode 1024² 7.4 → 10.5 µs. Every Counter round pays a write-ack barrier and an
    atomic barrier per rectangle, and the 96-core group is 2 rectangles. The writer selects the path from the
    channel's data-ready mode (a function template, so the absent channel is never instantiated).
  - **Not built (L5, split reader)**: its precondition fails. Device zones (temporary) on decode and prefill: per
    8-tile B window, NCRISC spends 0.32 µs issuing vs 2.95 µs waiting, so it is not issue-bound.
  - **Dropped (L7)**: `dst_full_sync_en = True` (8-tile subblocks) no win. Prefill's 4×1 block is already one 4-tile
    subblock; multi-wave +3% (562.9 vs 546.6 µs); (1024)³ +1%. The default compute config is unchanged.
  - **Dropped (L1)**: `K_CHUNK_TILES_MAX` 16 / 32 are worse everywhere: decode +4 / +9%, prefill +2 / +1%,
    (1024)³ +27 / +28%. Stays 8.
  - **Perf-only ablation hook**: `PERF_ABLATION_DEFINES` (empty in production). It stubs the B reads, the A reads,
    the A multicast or the store, keeping the sync, plus the matmul helper's `SKIP_COMPUTE`.
- **Measured** (Blackhole 11×10, `--profile`, DEVICE KERNEL DURATION, `test_aten_mm_perf_r6.py`, one session; the
  `r5` arm sets every R6 knob to its pre-R6 value on the same build):

  | Shape (bf16 unless noted)                      | R5 config | **R6 shipped** |                                        |
  |------------------------------------------------|-----------|----------------|----------------------------------------|
  | **prefill (128,1024)@w(3072,1024)^T** (target) | 22.2 µs   | **20.6 µs**    | −7%                                    |
  | **decode (1,1024)@w(3072,1024)^T** (R3 target) | 17.2      | 17.1           | =                                      |
  | decode (1,1024)@w(1024,1024)^T (R5 target)     | 7.4       | 7.4            | =                                      |
  | decode (1,3072)@w(1024,3072)^T (R5 target)     | 17.4      | 17.5           | =                                      |
  | wide-N (1,1024)@w(16384,1024)^T                | 93.5      | 86.3           | −8%                                    |
  | guard: prefill aligned (128,1024)@(1024,3072)  | 22.7      | 20.6           | −9%                                    |
  | guard: (15,1000)@w(50,1000)^T                  | 4.2       | 4.2            | =                                      |
  | guard: batched (16,128,64)@(16,64,128)         | 5.4       | 5.3            | =                                      |
  | guard: fp32 (64,4096)@(4096,64)                | 1084.6    | 1083.0         | =                                      |
  | guard: multi-wave (4096,512)@(512,4096)        | 540.3     | 462.3          | −14% (4×13 → 8×8)                      |
  | P0 (1024,1024)@(1024,1024)                     | 176.6     | 58.7           | 3.0× (1×11 → 4×3)                      |
  | fp32 decode (1,1024)@w(3072,1024)^T            | 282.4     | 284.4          | =                                      |
  | (128,1024)@(1024,4096)                         | 87.7      | 28.2           | 3.1× (1×5 → 4×2)                       |
  | (512,1024)@(1024,2048)                         | 95.1      | 53.3           | 1.8× (2×5 → 4×3; 50–57 µs across runs) |
  | (2048,1024)@(1024,1024)                        | 174.0     | 119.2          | 1.46× (5×4 → 4×6)                      |
  | (1024,1024)@(1024,3072)                        | 210.0     | 168.7          | 1.24× (3×10 → 4×8)                     |
  | (64,1024)@(1024,4096)                          | 45.6      | 24.4           | 1.87× (1×3 → 2×2)                      |
  | (256,256)@(256,4096)                           | 28.4      | 19.7           | 1.44× (2×5 → 8×2)                      |

- **Bottleneck now** (cumulative ablation on the shipped config: full → −A delivery → −B → −store → −compute):

  | Shape              | full | −A   | −B   | −store | −compute (floor) | solo −B | solo −compute | A delivery alone |
  |--------------------|------|------|------|--------|------------------|---------|---------------|------------------|
  | prefill            | 20.6 | 19.4 | 10.2 | 7.7    | 2.0 µs           | 20.3    | 18.1          | 13.7             |
  | decode (R3 target) | 17.0 | 17.2 | 3.2  | 2.5    | 1.3 µs           | 6.4     | 16.7          | 4.6              |

  - **Prefill**, as the prompt asks: it is neither DRAM-bound nor compute-bound. Its B stream (6.29 MB, ~13.6 µs) is
    now fully hidden: removing B alone saves 0.3 µs. The wall is a serial chain: the A K-panel delivery (one
    injector reads 256 KiB, then multicasts it to a 96-core group of two rectangles, so 512 KiB leave its NoC1
    port; ≈ 11.7 µs, 7 µs of it the multicast), then compute (5.7 µs, 128 tile products per core at the HiFi4 FPU
    rate, which cannot start before the panel lands), then the 768 KiB output burst (2.5 µs).
  - **Decode**: B-DRAM-bound. The B stream is 14 µs of 17.0 (~450–460 GB/s, ~90% of the 512 GB/s peak). The rest is
    the 1.3 µs dispatch / sync floor, compute 0.7 µs, store 0.7 µs.
  - **(1024)³ at 4×3**: B (28.7 µs) and compute (17 µs) both bind.
- **What next, and why not here**: prefill's lever is the A delivery. One option is per-window delivery without
  per-round barriers: a monotonic round value multicast as a linked write behind each window. The helper's Flag
  must be consumed before the next round, and its Counter pays two barriers per rectangle, so neither does it, and
  the helper needs a new data-ready mode for it. The other is several injectors per group (each reads and
  multicasts part of the panel). Either should let compute follow the panel window by window: estimated prefill
  ≈ 19 µs, the B stream plus the last window's compute and the store. Both change R3's multicast topology, so
  neither is a cheap lamp. Decode is at the DRAM stream; what is left is its fixed head and tail.
- **Accuracy achieved**: unchanged. The blocking does not change the K summation order inside a block; only the
  window size on big blocks changes, and that only moves where the fp32 packer L1 accumulation happens. bf16 PCC
  0.9999986 and rel RMS 1.670e-3 .. 1.703e-3 (1.02× torch's CPU bf16 floor) on prefill^T, decode^T, wide-N^T,
  (1024)³, (4096,512)@(512,4096) and (128,1024)@(1024,4096). The precision baseline and the precision matrix
  (130 cases) pass.
- **Golden test progress**: targeted slice 17 / 17 passed (all 12 bf16 `test_op` cells, the 3 bf16 `test_op_loose`
  cases, `test_bfloat16_long_k`, `test_float32_identity_keeps_low_bits`). No golden shape changes block; the
  reader / writer paths they run changed. No SUPPORTED change; R4 was 30 / 30.
- **Issues encountered**:
  - `if constexpr` in the non-template `kernel_main` does not discard, so the absent A channel's missing `signal`
    member broke compilation of every non-multicast program. The new tests caught it; it is now a function template.
  - A keyword argument on `choose_output_blocking` broke the earlier tests' positional `lambda *args` overrides.
    It is now passed positionally.
  - `--profile` splits a spaced `-k` expression, so the R6 perf file selects shapes / arms via `ATEN_MM_R6_SHAPES` /
    `ATEN_MM_R6_ARMS`.
- **Tests added**:
  - `test_aten_mm_r6_lamps.py` (91):
    - blocking pins: the priced and occupancy picks of 8 shapes;
    - the cost model's ordering of the measured (1024)³ points;
    - `reads_in_flight` clamps;
    - correctness for 9 knob sets (shipped, trid 2 / 3 / 3 with deeper rings, stagger, K-row order, depth 2,
      per-window A, all parked knobs on) × 9 cases: multicast decode, K-padded prefill with NaN padding, ta1
      through the multicast, split-K with 7.0 padding, multi-block cores with the trid ring wrapping across blocks
      and ragged K windows (with and without NaN padding), re-blocked (1024)³, float32.
  - `test_aten_mm_perf_r6.py`: the perf arms and ablations above.

## Perf 1
- **Date**: 2026-12-03. Perf tournament round 1 of 2 (coordinator + 8 `perf-part-optimizer` subagents in 3 waves,
  chips 5-7). No `SUPPORTED` change. All numbers: Blackhole 11x10, `--profile`, DEVICE KERNEL DURATION, one fresh run
  per cell unless noted; ~2-3% is noise. Every measured cell is > 32 tiles.
- **Focus shapes**: no LOOSE_CASE carries an `attention:` perf flag, so the targets were picked by measured headroom
  over all 28 golden / loose cells (+ 6 guard cells): the float32 engine first (fp32 cells were 9-60x their bf16
  twins), then bf16 wide-N and prefill.
- **Instrumentation (permanent)**: `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (absent in this checkout;
  same content as the shared header) and block-level `MaybeDeviceZoneScope` zones in every kernel: `reader_block`,
  `reader_gather_wait`; `writer_a_slice_reads`, `writer_a_slice_sends`, `writer_a_mcast_recv`, `writer_send_partial`,
  `writer_store_block`, `writer_final_barrier`; `compute_matmul_block`, `compute_a_slice_transpose`,
  `compute_combine`, `compute_downcast`; `compute_fp32_kstream`, `compute_fp32_first_wait`, `compute_fp32_combine`,
  `compute_fp32_restore`, `compute_fp32_pack`. None sits in a per-tile / per-window loop; no RISC near the marker cap
  on any cell. Perf-only fp32 ablation switches `ATEN_MM_ABLATE_FP32_RANK1` / `_STAGE` (+ `SKIP_COMPUTE` on the fp32
  engine). Harness `tests/.../aten_mm/test_aten_mm_perf_p1.py` (all cells x ablation / probe arms, env-selected) and
  `perf_zones.py` (per-stage zone summary + truncation check).

### Measured breakdown (start of round)
Cumulative + single-stage ablation (stub the payload, keep the sync), us:

| cell                                   | base | rank-1 sweep stubbed | all compute stubbed | compute + B stubbed | notes                                                                                 |
|----------------------------------------|------|----------------------|---------------------|---------------------|---------------------------------------------------------------------------------------|
| fp32 decode (1,1024)@(1024,3072)       | 286  | 35.9                 | 35.9                | 8.5                 | 87% rank-1; M = 1: 31 of 32 swept rows are padding                                    |
| fp32 prefill (128,1024)@(1024,3072)    | 454  | 143.8                | 130.5               | 14.4                | rank-1 ~310 us; hidden B floor ~116 us (1x4 blocks read B 4x)                         |
| fp32 attention (16,128,64)@(16,64,128) | 32.7 | 12.6                 | 10.2                | 6.2                 |                                                                                       |
| fp32 long-K (64,4096)@(4096,64)        | 1092 | 32                   | 21                  | 13.9                | 4 of 110 cores busy                                                                   |
| bf16 prefill tb1                       | 20.7 | —                    | 18.2                | 16.1                | peel C,B then A: 16.1 -> 4.7 (A delivery ~11.4 serial); peel A,B,store: 19.2/10.3/7.8 |
| bf16 wide-N tb1                        | 87.1 | —                    | 84.6                | 8.0                 | B alone stubbed 15.6; reader_block 25 us (row 10) .. 83 us (row 3): NoC0 row gradient |
| bf16 decode tb1                        | 17.4 | —                    | 16.7                | 5.6                 | B stubbed 6.6; ~90% of DRAM peak                                                      |

Ranked by measured headroom (gated by hand: the NoC-estimator CLI is not built here, so DRAM peak 512 GB/s / NoC
port 64 B/cycle; SFPU MAD roofline 0.76 us per 32x32x32 tile product):
1. fp32 rank-1 SFPU sweep: 60-97% of every fp32 cell, 9-22% of the SFPU roofline (quad 3.5 / pair 4.7 / single
   8.8 us per tile product), and 32x redundant on M = 1.
2. fp32 under-filled grids (long-K: 4 cores).
3. bf16 wide-N B stream: ~79% of DRAM peak vs ~90% this op reaches elsewhere; NoC0 route congestion by row.
4. bf16 prefill A-panel chain (one injector: read 4.7 + send 7.8 us before any compute) and ta1's per-core
   transpose (+5 us).
Gated out: bf16 decode's B stream (~90% of peak).
Re-measured after graduations 1-2 (the round shifted the critical path): fp32 prefill's UNPACK
`compute_fp32_first_wait` reached 92.7 us max / 38 median / 7 min with B on vs 8.9 with B stubbed (B stubbed alone:
345 -> 263 us): start-up starvation, floated as idea #8 in wave 3.

### Portfolio and verdicts
| #   | idea (dir under `perf_experiments/`)                                                            | wave | verdict | focus before -> after (isolated)                                                                          | outcome                                 |
|-----|-------------------------------------------------------------------------------------------------|------|---------|-----------------------------------------------------------------------------------------------------------|-----------------------------------------|
| 1   | `fp32_rank1_throughput`: unrolled k sweep + A look-ahead, 3-row single splat, SFPLOADMACRO quad | 1    | WIN     | per tile product quad 2.69 -> 1.72, pair 3.97 -> 3.04, single 8.21 -> 5.62 us (bench); prefill 454 -> 346 | graduated                               |
| 2   | `fp32_valid_rows`: sweep only the A tile's valid rows (exact tails)                             | 1    | WIN     | fp32 decode 287.6 -> 40.3 (coarse tails 59.6); non-aligned M 1.8-2.2x; aligned M flat                     | graduated via #4                        |
| 3   | `fp32_split_k`: K split for under-filled fp32 grids, tree combine                               | 1    | WIN     | long-K 1092 -> 34.3; (32,4096)@(4096,32) 45x; (15,1000)@w(50,1000)^T 19x                                  | graduated via #4                        |
| 4   | `fp32_compose`: #2 + #3 on #1, row-aware joint plan                                             | 2    | WIN     | decode 204 -> 38.6-39.3 (bit-exact); long-K 746 -> 29.0                                                   | graduated                               |
| 5   | `bf16_wide_n_noc_balance`: 1/3 of B on NoC1                                                     | 2    | WIN     | wide-N 86.73 -> 76.71; decode -5..-9%; (1024)^3 -14%                                                      | graduated via #7                        |
| 6   | `bf16_a_multi_injector`: sliced A multicast + transpose-once                                    | 2    | WIN     | prefill ta1 -21%, ta0 -4.5..-6.2%                                                                         | graduated via #7                        |
| 7   | `bf16_compose`: #5 + #6 as one data-movement path                                               | 3    | WIN     | prefill 21.0/20.7/25.7/25.6 -> 19.4/19.4/20.4/19.7; wide-N 86.7 -> 76.1                                   | graduated                               |
| 8   | `fp32_prefill_b_startup`: K window / ring / B share                                             | 3    | WIN     | prefill 343 -> 266 (1-tile windows), 268-288 with B share                                                 | window rule graduated; B share deferred |

Nulls and losing options (measured, recorded so they are not re-floated):
- #1: splat instruction words precomputed off the math thread (host-built upper bound): no gain once the sweep is
  unrolled; B loads reordered ahead of MADs: no gain; accumulating in DEST via SFPLOADMACRO: rejected (one-level
  summation, rel RMS 5.9e-7 / 1.1e-6 simulated at K = 1024 / 4096 vs 1.5e-7); SFPLOADMACRO on all 4 quad tiles:
  inexpressible (4 MAD templates). An inlined rank-1 kernel spilled the splat registers (+38%): the tile kernels are
  `noinline`.
- #3: SFPU-add combine slower everywhere (e.g. 1x2 Gk43 one root 53.2 vs L1-acc 43.2; 2x2 Gk64 109.3 vs 81.5) —
  dropped; flat combine slower than the tree (43.2 vs 34.3); 2x1 Gk43 72.4, 2x2 Gk64 81.5.
- #5: re-balancing N columns by row / all 110 cores / per-row weights (86.0-87.4: null — the stream is bound by the
  NoC links as a whole); per-row NoC choice (82.4-99.6); split by DRAM bank group (139.5); K-tile split 38-50%
  (92-93); NoC1 share without the panel deferral (prefill +10-17%).
- #6: 4 in-group injectors sending at once (22.6 vs 20.7: multicasts into the same rectangles fight); 4 slices
  without per-window pushes (24.9); one injector per rectangle reading the whole panel (19.8-24.3).
- #7: opening the NoC1 share on the first A slice instead of the whole panel: prefill worse on all four cells.
- #8: ring depth 2 (311.5); 3 windows in flight (272.3, tb1 300.8); reader-forwarded B share on NoC0 (327.2).

### What graduated (4 commits; the old code is deleted, no fallback paths)
1. **fp32 rank-1 kernels** (#1): replace the previous quad / pair / single kernels everywhere (every ta / tb).
   Bit-identical. `FP32_SFPU_TILE_COST` re-measured on them: {1: 6.1, 2: 3.8, 3: 4.6, 4: 2.7} (was 8.8 / 4.7 / 6.0 /
   3.5; picks unchanged).
2. **Valid rows + fp32 split-K** (#4): every rank-1 kernel sweeps only valid rows (M % 32 on an image's last M tile,
   0 past a ragged block); fp32 blocking, Gk and combine-tree fan-in chosen jointly by `choose_fp32_plan` (row-aware
   `fp32_tile_us`, combine tree, B-stream and DRAM floors; split only when modelled >= 1.1x faster). Children's fp32
   partials are folded by packer L1 accumulation in a fixed order through `ckl::eltwise_chain` (helper, as the bf16
   root). Deleted: the fp32 never-split path, the full-row sweep. Unsplit cells bit-identical; split cells rel RMS
   1.18-1.35e-7 (before 1.44-2.38e-7). Known model misses (not regressions): (1,3072)@(3072,1024)^T picks 1x2 Gk6
   (48.0) where 1x1 Gk3 ran 40.9-42.4.
3. **B on both NoCs + sliced A multicast** (#7): reader puts 1/3 of every core's B tiles on NoC1 (one barrier per NoC
   per window; NoC1 read count re-synced from the NIU when the share opens and at the writer's exits); the share
   opens once the core's whole A panel has landed. Writer multicasts the A panel in up to 4 slices (one Flag
   `ttnn.Mcast` channel each, per-slice trid reads, `CallerManaged` sends); receivers push per K window; bf16
   transpose_a transposes each slice once on the injector. Deleted: `READS_IN_FLIGHT` trid ring (reads on two NoCs
   can't share one id ring), `A_MCAST_PER_WINDOW` Counter path, the single-send path. Bit-identical.
4. **fp32 K window** (#8, window rule): `fp32_k_chunk_max` — 1 K tile on split plans, `max(1, 4 // bn)` on unsplit
   plans. Bit-identical.

**Carve-outs (each measured)**:
- B streams under `B_NOC1_MIN_TILES = 16` tiles keep every read on NoC0: the share measured +4-15% there (attention
  +4.2%, (15,1000)@w(50,1000)^T split-K +6.0%).
- `A_MCAST_SLICE_BYTES_MIN = 32 KiB`: each slice send costs ~0.6 us; a 44 KiB panel ran 4 slices 15.67 / 1 slice
  14.76 us (HEAD 14.94).
- fp32 K window: transpose_b with bn = 1 keeps the 8-tile window — 4-tile windows measured 33.8 -> 35.6 us (ta1 34.1
  -> 35.4, 3 runs each) on fp32 decode^T (a stored column's K tiles walk the DRAM banks in lock-step on every core).
- The per-core A transpose remains only where there is no multicast (no injector to transpose once).
- The isolated #5's injector carve-out was not needed once the NoC1 share waits for the whole panel.
- Checked, no carve-out: bf16 (2,15,1024)@w(512,1024)^T 7.7 -> 7.8-8.0 (3 runs; the NoC1-off and one-slice probes
  don't move it: noise); bf16 attention flat.

**Not graduated**: #8's B share (the m-block-0 core's writer forwards each B window to the 3 peers sharing its
column panel; tb1 prefill ~294 -> 281 us in isolation). It is a second B-delivery path (source / peer roles, raw NoC
writes, 2 semaphores, resident panel) that applies to one fp32 regime and is inexpressible on multi-block, split and
single-m-block plans; its gain was measured before the dual-NoC reader and the sliced multicast landed. Deferred to
round 2 as a measured candidate (ideally as a general B multicast along block-columns).

### Whole op, before -> after (start of round vs final HEAD, us)
| cell                                   | ta0tb0         | ta0tb1         | ta1tb0         | ta1tb1         |
|----------------------------------------|----------------|----------------|----------------|----------------|
| bf16 decode (1,1024)@(1024,3072)       | 18.0 -> 16.0   | 17.3 -> 15.4   | 18.2 -> 16.4   | 17.3 -> 15.5   |
| bf16 prefill (128,1024)@(1024,3072)    | 20.7 -> 19.4   | 20.7 -> 19.7   | 25.8 -> 20.2   | 25.7 -> 19.8   |
| bf16 attention (16,128,64)@(16,64,128) | 5.5 -> 5.4     | 5.4 -> 5.5     | 5.8 -> 5.6     | 5.9 -> 5.9     |
| fp32 decode                            | 287.1 -> 31.0  | 283.9 -> 34.9  | 315.1 -> 31.2  | 311.0 -> 34.7  |
| fp32 prefill                           | 456.5 -> 263.8 | 457.8 -> 295.7 | 480.2 -> 270.0 | 486.8 -> 301.2 |
| fp32 attention                         | 33.1 -> 24.1   | 33.8 -> 25.1   | 34.6 -> 24.5   | 35.1 -> 25.5   |

| loose / guard cell                          | before | after |
|---------------------------------------------|--------|-------|
| bf16 (15,1000)@w(50,1000)^T                 | 4.4    | 3.7   |
| bf16 wide-N (1,1024)@w(16384,1024)^T        | 86.2   | 76.1  |
| fp32 long-K (64,4096)@(4096,64)             | 1092.1 | 29.0  |
| bf16 (2,15,1024)@w(512,1024)^T              | 7.8    | 7.8   |
| guard bf16 multi-wave (4096,512)@(512,4096) | 464.3  | 448.7 |
| guard bf16 (1024)^3                         | 58.4   | 53.8  |
| guard fp32 (32,4096)@(4096,32)              | 1091.8 | 18.8  |
| guard fp32 (1,1024)@w(1024,1024)^T          | 277.4  | 15.0  |
| guard fp32 (2,15,1024)@w(512,1024)^T        | 279.4  | 29.0  |
| guard fp32 (15,1000)@w(50,1000)^T           | 271.5  | 8.7   |

**Guard set / no regression**: one representative per kernel path x layout x placement (bf16 multicast / no
multicast / split-K / multi-block / multi-wave / ta1 / K-pad; fp32 quad / pair / single / split / non-aligned M /
ta1 / tb1): none slower beyond noise; bf16 attention and (2,15,1024)^T flat. Precision: bf16 and unsplit fp32
bit-identical to the start of the round; fp32 split cells more accurate. Golden 30/30 after every graduation; the
non-perf unit suites (581 passed, 3 skipped) after the last; golden + split-K + multicast + transpose_a clean under
`--dev`.

**Where the time is now** (final zones): fp32 prefill is SFPU-bound (`compute_fp32_kstream` ~250 us per core, first
window wait 5.7 us max, was 92.7); its tb1 cells are ~30 us above tb0 (DRAM bank lock-step; the deferred B share).
bf16 prefill: A slices land at ~13-14 us (`writer_a_mcast_recv`), the B stream runs 11.5-15.8 us. bf16 decode
15.4-16.4 us against a ~14 us B floor; wide-N 76 us against ~72 us at ~90% of DRAM peak. fp32 long-K 29 us: K
slices ~22 us + the tree combine (`compute_fp32_combine` up to ~12 us on the root path).

### Helper bypasses
| helper                                                                                           | kind       | what was missing / hard                                                                                                                                                                                                                                                                                                                                         | helper ns                                                 | raw ns                                                                  | site                                                                                                                         |
|--------------------------------------------------------------------------------------------------|------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------|-------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| no helper covers this (SFPU rank-1 / tile-matmul block; family: `matmul_block`)                  | capability | `matmul_block` is FPU-only (19-bit SrcA/SrcB: float32 accuracy unreachable, measured in R2); no helper exposes a register-resident SFPU rank-1 update, SFPU co-issue (SFPLOADMACRO MAD templates + sequences), or a valid-row bound on an SFPU sweep                                                                                                            | — (no fp32-accurate helper)                               | fp32 prefill 456500 -> 263800; decode 287100 -> 31000                   | `aten_mm_compute_fp32.cpp:317` (`quad_loadmacro_config`), `:423` / `:490` / `:575` (`rank1_tile_pair` / `_quad` / `_single`) |
| no helper covers this (dataflow read helpers; family: `dataflow_kernel_lib` read / trid helpers) | capability | no helper issues one read stream over both NoCs and retires it with one barrier per NoC; none re-syncs a RISC's NoC1 read counter from the NIU (`NIU_MST_RD_RESP_RECEIVED`) when two RISCs share that NoC's read command buffer and response counter — the writer must re-sync at its exits too, or BRISC's end-of-kernel read-flush assert fires under `--dev` | 86200 (single-NoC stream, also raw `noc_async_read_page`) | 76100 (wide-N)                                                          | `aten_mm_reader.cpp:258`, `:364`; `aten_mm_writer.cpp:95`                                                                    |
| `eltwise_chain` (no Transpose element)                                                           | capability | no chain element transposes a tile within itself and packs it back to its own slot (out-of-order pack into the CB it was unpacked from); the injector's once-per-slice transpose uses `transpose_tile` + `pack_tile<out_of_order>`, like the pre-existing per-core `TransposeAWindow`                                                                           | —                                                         | bf16 prefill ta1 25800 -> 20200 (transpose once instead of on 96 cores) | `aten_mm_compute.cpp:227-232`                                                                                                |

Not bypasses (helper used), recorded as helper feedback:
- `ttnn.Mcast` / `McastArgs` (ergonomics): one channel = one data-ready signal, so S panel slices need S `ttnn.Mcast`
  objects attached back to back and a chained device-side decode (`next_compile_time_args_offset()` /
  `next_runtime_args_offset()`); a multi-round Flag channel or an array-of-channels decoder would remove that.
  `receiver()` / `sender()` refuse to compile on a placement without that role, so generic code needs
  `if constexpr (Head::receiver_available)` guards (hit by 1-core rectangles on split-K). Capability: rotating
  senders need rectangular groups (the 96-core group is not), and every group must be the same size (one injector per
  rectangle needs one channel and one writer kernel per rectangle).
- fp32 split-K combine: helper-expressed (`ckl::eltwise_chain`, CopyTile -> PackTile with L1 add-to-existing).

## Perf 2
- **Date**: 2026-12-04. Perf tournament round 2 of 2: a coordinator plus 8 `perf-part-optimizer` subagents in 3 waves
  plus 2 integration ports, on chips 5-7 (coordinator measurements on chip 4). No `SUPPORTED` change.
  - All numbers: Blackhole 11x10, DEVICE KERNEL DURATION, one fresh run per cell unless noted. ~2-3% is noise.
  - Every measured cell is > 32 tiles.
  - Whole-op tables come from `tests/.../aten_mm/test_aten_mm_perf_p1.py` (all 34 golden / loose / guard cells).
- **Focus**: no LOOSE_CASE carries an `attention:` flag, so I free-selected by measured headroom:
  1. float32 prefill (4 cells, 264-302 us; compute-bound);
  2. its transpose_b gap;
  3. float32 attention (64 of 110 cores);
  4. bf16 prefill.
- **Harness quirks of this checkout**:
  - `run_safe_pytest.sh` has no `--no-py-zones`.
  - The ops CSV has no `OP CODE` column, so DEVICE KERNEL DURATION is read per row in run order. `perf_csv.py`'s
    filter finds 0 rows.
- **Instrumentation (permanent)**: the round-1 zones were reused. New paths are covered at block level:
  - stream-K / split: `writer_send_partial`, `reader_gather_wait`, `compute_fp32_combine`;
  - row slabs: `writer_store_block`;
  - bf16 DEST-resident path: `compute_matmul_block`.

  No zone sits in a per-tile loop, and no RISC is near the marker cap on any cell (`perf_zones.py` truncation check
  clean).

### Measured breakdown (start of round)
Cumulative and reverse peels (stub the payload, keep the sync), us:

| cell                  | base        | peel                                       | reverse peel / single                                                                    | zones                                                              |
|-----------------------|-------------|--------------------------------------------|------------------------------------------------------------------------------------------|--------------------------------------------------------------------|
| fp32 prefill tb0      | 263.7       | compute stubbed 106.8; + B 16.2            | rank-1 sweep stubbed 107.3; sweep + B 44.7; B staging stubbed 233.0; A + B stubbed 260.7 | `compute_fp32_kstream` 256-259 on all 96 cores; first wait 4.4 med |
| fp32 prefill tb1      | 296.7       | compute stubbed 144.8                      | staging stubbed 255.3; A + B stubbed 272.7                                               | first wait 20.5 med / 28.2 max                                     |
| fp32 decode tb0 / tb1 | 31.9 / 34.8 | compute stubbed 29.4 / 30.6; + B 8.6 / 8.6 |                                                                                          | B 12.6 MB: ~94% of DRAM peak                                       |
| fp32 attention        | 24.3        | A 23.5, + B 21.8, + store 17.5, all 1.9    | compute stubbed 11.8; + B 6.7                                                            | 64 of 110 cores                                                    |
| bf16 prefill          | 19.1        | A 18.2, + B 10.4, + store 7.8, all 2.0     | compute stubbed 19.3 (!); + B 16.3                                                       | A lands at ~13-14 us; B ~15                                        |
| bf16 decode tb1       | 16.1        | A + B 3.2                                  | compute + B 5.3                                                                          | B ~95% of DRAM peak                                                |
| wide-N                | 76.1        |                                            | compute 73.6; B alone 15.0                                                               | 86% of DRAM peak                                                   |

Ranked by measured headroom. Gated by hand: the NoC-estimator CLI is not built here, so DRAM peak was taken as
512 GB/s and the SFPU MAD roofline as 0.76 us per tile product.
1. **fp32 rank-1 sweep**: ~219 of 264 us on prefill. Round 1's bench shows the quad at 1955 ns per tile product,
   against 1930 for its splat issue alone: the math RISC's per-k-step splat path, not the SFPU, is the bound.
2. **fp32 transpose_b B stream**: the grid read one DRAM bank at a time. B alone is +38 us (145 vs 107); the first
   window waits 20 vs 4.4 us.
3. **fp32 B staging**: ~30 us (tb0) / ~42 us (tb1), serial with the sweep.
4. **fp32 grid under-fill**: prefill on 96 of 110 cores (balanced within 1%); attention on 64.
5. **bf16 prefill**: two balanced chains, the A delivery (14 us) and the B stream (~15 us), followed by a shared serial
   tail (last window + downcast + store).

Gated out:
- bf16 decode: B at ~95% of DRAM peak.
- fp32 decode tb0: ~94%.
- wide-N: 86%, and round 1 exhausted its balance levers.

The round shifted the critical path twice; each re-measure is in the per-graduation table below.

### Portfolio and verdicts
All runs use the same compute config (the op default; the precision contract was never a lever).

| #   | idea (dir under `perf_experiments/`)                                        | wave | verdict        | focus, isolated (us)                                                               | outcome                  |
|-----|-----------------------------------------------------------------------------|------|----------------|------------------------------------------------------------------------------------|--------------------------|
| 1   | `fp32_splat_words`: the UNPACK RISC builds the next K tile's SFPLOADI words | 1    | WIN (marginal) | prefill 263.7 -> 257.0 (-2.5%: in the noise band); ta1 -5.8%, tb1 -3.6%, pairs -6% | graduated via #8         |
| 2   | `fp32_stream_k`: (block, K tile) units in balanced runs over the whole grid | 1    | WIN            | prefill 263.6 -> 236.7; (1024)^3 786.5 -> 609.0                                    | graduated via #8         |
| 3   | `fp32_tb1_bank_spread`: per-core K-window rotation                          | 1    | WIN            | prefill tb1 295.7 -> 275.6; decode tb1 35.4 -> 31.4 (carve-out deleted)            | graduated                |
| 4   | `fp32_b_staging`: one unpack-to-dest call per K tile + replayed stage pass  | 2    | WIN            | prefill tb1 296.2 -> 277.3, tb0 263.8 -> 242.9                                     | graduated                |
| 5   | `bf16_prefill_tail`: DEST-resident accumulation for one-sub-block blocks    | 2    | WIN (modest)   | prefill 19.33 -> 18.58 (median, n = 14); attention -6..-10%                        | graduated                |
| 6   | `fp32_row_split`: a block's rows as <= 32-row slabs over idle cores         | 3    | WIN            | attention 21.46 -> 19.41 (median of 3)                                             | graduated via #7         |
| 7   | `fp32_row_split_port`: #6 onto the stream-K / words HEAD                    | 3    | WIN            | attention 21.72 -> 19.44                                                           | graduated                |
| 8   | `fp32_compose2`: #2 then #1 onto the staging + rotation HEAD                | 3    | WIN            | prefill 242.7 -> 217.7 (#2) -> 211.3 (+#1)                                         | graduated as two commits |

Nulls and losing options (measured; recorded so they are not re-floated):
- **#1**:
  - The "headroom" was ~3%, not ~20%. Round 1's 1517 ns bound was already the 8-slot floor. Whole-op floor ablation
    (constant splat words): 263.6 -> 255.7.
  - The builder waiting for the next A regressed tails 28.5 -> 30.4.
  - A 16-bit-store builder: 6.59 vs 5.86 us per K tile.
  - Builder with L1 cache off: 6.76 us per K tile.
  - Words on the single kernel (bn = 1): forced 7x1 0.93x (the builder is slower than the single sweep).
  - Words on split-K combine-tree quads: +3.1..4.1% in 3 sessions, +3.5% pooled on the composite.
- **#2**:
  - A first model tied stream-K with split-K Gk = 6 on (8,15,512)@(8,512,256) and picked stream-K: 24.7 -> 26.2.
    Fixed with a start-up term and ties going to split-K.
  - Stream-K forced on attention: 24.9 (whole K tiles cap it at 2 units per core).
  - Unsplit without the A multicast: 266.9 (the multicast is worth ~1%).
- **#3**:
  - Rotation periods P = 2 / 4 / 16 / 32: 291.3 / 287.6 / 276.1 / 277.2 (rotating into later A slices waits for
    them). The bank-capped period, capped by the first A slice, is shipped.
  - Window shape and the B share were not needed.
- **#4**:
  - SFPU column gather for transpose_b: inexpressible (SFPLOAD / SFPSTORE / SFPTRANSP never move data between DEST
    column pairs). The unpacker transpose is undefined with unpack-to-dest.
  - Overlap with the sweep: inexpressible on 1x4 (DEST full).
  - `pipe` (per-tile signals): no gain.
  - Co-issuing stage stores through SFPLOADMACRO: inexpressible (a scheduled store writes the macro's own address).
  - B pre-arranged in L1: not built (a 4096-word permute per K tile would regress decode).
- **#5**:
  - The helper's reload path (`LastBlockTarget::Out`): 19.51 (flat). Raw reload before the last wait: 19.33.
  - Per-row B push with trids: 18.46 (flat).
  - One flush per block: 18.56 (flat).
  - 2-3 B windows in flight: 20.3-20.7 (regression: bank 0's service order gets less fair).
  - Smaller windows: 18.6-19.0.
  - NoC1 share at period 2 / bank stagger / share off: 19.50 / 19.06 / 19.98.
  - The bf16 prefill wall is now bank 0's B columns: with B not transposed, column n lives in bank n % 8. Bank-0 cores
    finish B at 15.7-16.9 us, banks 6 / 7 at 13.5-14.6.
- **#6 / #7**:
  - 16-row (face-half) slab boundaries: 23.12 (more B re-reads, no compute gain).
  - 8-row-aligned quarters: 20.71.
  - All B on NoC0: 20.4-20.5.
  - Slabs forced on stream-K shapes: Kt 6 / 8 / 32 +4.5% / +2.8% / +11.4%, so the model keeps stream-K from Kt >= 5.
  - Forced slabs on (16,45,64)@(16,64,32)^T +3.8% and (16,100,60)@(16,60,100) ta1tb1 +7.5%: priced out.
  - B-for-free ablation: 17.09 (a slab-group B multicast could add ~-2 us; not built).

### What graduated (7 commits; replaced code deleted, carve-outs only where measured or inexpressible)
1. **bf16 DEST-resident accumulation** (`16676ee0e69`, #5).
   - An unsplit bf16 block that is one matmul sub-block acquires DEST once, accumulates every K window in place, and
     packs once straight to the output dtype: no fp32 partial, no per-window packs, no downcast.
   - Inexpressible elsewhere, so those keep the helper path: multi-sub-block blocks (DEST half), split-K slices (fp32
     partial combine), and per-window transpose_a without the multicast (needs DEST between windows).
   - Not bit-identical: 62 of 393216 prefill outputs differ by 1 bf16 ulp; rel RMS equal (1.6882448e-3 vs
     1.6882487e-3).
2. **fp32 B staging** (`adcdc86afba`, #4).
   - One raw unpack-to-dest call per K tile (one UNPACK<->MATH handshake instead of bn).
   - transpose_b as whole-tile in-DEST transposes.
   - The SFPU native -> sweep rearrangement replayed from the replay buffer.
   - Deleted: the per-tile `copy_tile` / `transpose_tile` staging and the runtime-built `stage_b_rows`.
   - Bit-identical. Every fp32 plan; no carve-out.
3. **fp32 per-core K rotation** (`247266be1e9`, #3).
   - Core `rank` streams its K windows from window rank % period and wraps:
     period = min(windows, first A-multicast slice, banks / gcd(k_chunk_tiles, banks)).
   - The reader's B / own-A and the compute's K order rotate together; the resident A panel is addressed by window
     index.
   - Deleted: the transpose_b bn = 1 8-tile-window carve-out of `fp32_k_chunk_max` (its cause is gone; one window
     rule).
   - Every fp32 plan. bf16 keeps period 1: `matmul_block` consumes the panel in K order, so rotation has no meaning
     there.
   - Not bit-identical (K-tile fold order); rel RMS unchanged within 0.03e-7.
4. **fp32 stream-K** (`cb0e4a0d314`, #8 layer 1).
   - A third fp32 work split, priced by the same model (`fp32_stream_k_us`, `FP32_SEGMENT_US`,
     `FP32_STREAM_K_STARTUP_US`; ties go to split-K).
   - Each core's run is cut at block boundaries. A first segment that is a block's K tail sends its partial; the core
     holding a block's K head gathers and folds (the split-K machinery).
   - Rotation applies inside every segment: tb1 242.9 -> 231.4 with it.
   - Inexpressible carve-out: no A multicast on stream-K plans (runs can span two block-rows; the Mcast helper needs
     disjoint one-block-per-core groups).
   - Rel RMS 1.367e-7 vs 1.478e-7.
5. **fp32 splat words** (`9d626abf2e0`, #8 layer 2).
   - Every tile-quad / tile-pair fp32 plan, stream-K included.
   - Carve-outs: bn = 1 (measured 0.93x); bn = 3 (inexpressible: its pair and single halves splat different
     registers); split-K combine-tree quads (measured +3.1..4.1%: 3-K-tile slices in 1-tile windows, the next A has
     rarely landed).
   - The block's first K tile and a late A window take the plain path by construction (no words built yet).
   - Plans without the A multicast keep 3 A windows. Bit-identical.
6. **fp32 row slabs** (`39a0b3f0d54`, #7).
   - `choose_fp32_row_split` prices slabs against `choose_fp32_plan`'s pick. In practice slabs win at Kt <= 4 and
     stream-K from Kt >= 5 (measured).
   - A slab folds into one 1 x bn accumulator set. The reader loads only the A tiles it touches; the writer writes
     face-row runs (<= 3 NoC writes per tile); splat words apply to slab sweeps (bit-exact); the B NoC1 share is on
     for slab plans.
   - Inexpressible elsewhere: a slab reaching into an image's M % 32 padding, and A-multicast / multi-block / split-K /
     stream-K plans.
   - Bit-identical on <= 2 K windows.
7. **Test pins** (`909dbaf2580`).
   - The A-multicast / transpose_a suites' `_mcast_attached` built its geometry without `m_rows_last` (fp32 decode
     looked like 32 valid rows to the model). It now matches `aten_mm.py`.
   - The compute-bound fp32 cells that now take stream-K expect no A channel. Every numerical check is unchanged.

**Carve-outs (each measured or inexpressible)**:
- Splat words: bn = 1 and split-K combine-tree quads (measured); bn = 3 (inexpressible).
- Stream-K: no A multicast (inexpressible).
- Row slabs: where inexpressible, and where the model prices them slower (measured +2.8..11.4% vs stream-K,
  +3.8..7.5% on two ragged cells).
- bf16 DEST-resident: inexpressible on multi-sub-block / split-K / per-window-transpose blocks.
- No carve-out was erected for an untested regime.

### Whole op, before -> after (start of round vs final HEAD, us)
| cell                                   | ta0tb0                  | ta0tb1                  | ta1tb0                          | ta1tb1                  |
|----------------------------------------|-------------------------|-------------------------|---------------------------------|-------------------------|
| fp32 prefill (128,1024)@(1024,3072)    | 263.9 -> 211.1 (-20.0%) | 296.0 -> 227.1 (-23.3%) | 269.7 -> 212.1 (-21.4%)         | 302.1 -> 225.8 (-25.3%) |
| fp32 attention (16,128,64)@(16,64,128) | 24.3 -> 19.7 (-19.0%)   | 25.3 -> 20.6 (-18.7%)   | 24.5 -> 19.6 (-20.0%)           | 25.6 -> 21.0 (-18.0%)   |
| fp32 decode (1,1024)@(1024,3072)       | 31.3 -> 30.4            | 35.8 -> 31.4 (-12.2%)   | 31.3 -> 30.9                    | 34.8 -> 30.6 (-12.1%)   |
| bf16 prefill                           | 19.4 -> 18.8 (-3.0%)    | 19.5 -> 18.8 (-3.6%)    | 20.2 -> 19.5 (-3.6%)            | 19.7 -> 19.7            |
| bf16 attention                         | 5.45 -> 5.06 (-7.2%)    | 5.96 -> 4.96 (-16.8%)   | 5.66 -> 6.01 (noise: see guard) | 5.85 -> 5.66            |
| bf16 decode                            | 16.5 -> 16.2            | 15.5 -> 15.7            | 16.1 -> 15.5                    | 15.7 -> 15.4            |

| loose / guard cell                                  | before                                                     | after                                  |
|-----------------------------------------------------|------------------------------------------------------------|----------------------------------------|
| fp32 long-K (64,4096)@(4096,64)                     | 29.0                                                       | 26.3 (-9.3%)                           |
| bf16 wide-N (1,1024)@w(16384,1024)^T                | 76.5                                                       | 76.3                                   |
| bf16 (15,1000)@w(50,1000)^T                         | 3.73                                                       | 3.70                                   |
| bf16 (2,15,1024)@w(512,1024)^T                      | 7.88                                                       | 8.00 (noise; 7.9-8.1 across the round) |
| guard bf16 multi-wave (4096,512)@(512,4096)         | 452.6                                                      | 452.8                                  |
| guard bf16 (1024)^3                                 | 53.5                                                       | 54.2 (re-measured 53.0 / 53.2: noise)  |
| guard fp32 (32,4096)@(4096,32)                      | 18.8                                                       | 18.9                                   |
| guard fp32 (1,1024)@w(1024,1024)^T                  | 15.1                                                       | 14.8                                   |
| guard fp32 (2,15,1024)@w(512,1024)^T                | 29.0                                                       | 26.9 (-7.1%)                           |
| guard fp32 (15,1000)@w(50,1000)^T                   | 8.67                                                       | 8.67                                   |
| extra fp32 (1024,1024)@(1024,1024) (compose2 bench) | 711.6 at round-2 HEAD `247266be1e9` (786.5 at round start) | 548.7                                  |

Per-graduation whole-op steps on fp32 prefill tb0 / tb1 / ta1 / ta1tb1:
- round start: 263.9 / 296.0 / 269.7 / 302.1
- +staging: 242.7 / 278.1 / 248.7 / 283.1
- +rotation: 243.0 / 256.1 / 248.7 / 262.4
- +stream-K: 214.7 / 232.2 / 220.2 / 232.0
- +words: 211.1 / 226.0 / 212.0 / 225.4
- +row slabs: 210.9 / 225.8 / 211.7 / 224.7

fp32 attention ta0tb0:
- round start: 24.3
- +staging: 23.0
- +rotation: 21.6
- +row slabs: 19.6

**Guard set / no regression**:
- All 34 golden / loose / guard cells were re-measured after every graduation. These are one representative per
  kernel path x layout x placement: bf16 multicast / no multicast / split-K / multi-block / multi-wave / ta1 / K-pad;
  fp32 quad / pair / single / split / stream-K / slabs / non-aligned M / ta1 / tb1.
- None is slower beyond noise.
- The bf16 attention transpose_a cells share the reader / writer and read +3.5% once. I checked them with an A/B of the
  round-start op against HEAD (`perf_experiments/p2_guard_ab/`, medians of 3 and of 5, alternating) and a per-commit
  bisect over the round's 7 snapshots (5 alternating repeats each).
  - The per-commit medians bounce between -1.0% and +3.0% with no step; final HEAD is +2.8% / +1.0%.
  - That is ~0.15 us on a 5.7 us cell, inside the noise band. No carve-out is earned.
- Precision:
  - Bit-identical where stated above.
  - fp32 rel RMS is unchanged or better on every reordered cell (stream-K 1.37e-7 vs 1.48e-7).
  - bf16 is within 1 ulp on 62 / 393216 prefill outputs.
- Correctness:
  - Golden 30/30 after every graduation, and 30/30 under `--dev` on the final HEAD.
  - Non-perf unit suites: 551 passed, 3 skipped (test_aten_mm, split_k, mcast, transpose_a, garbage_padding,
    precision_baseline, precision_matrix, r6_lamps, the debug files).

**Where the time is now** (final zones):
- fp32 prefill runs on 110 cores: `compute_fp32_kstream` 195-209 us, first wait 4.9 med / 8.0 max, stream-K combine
  1.1 med / 3.7 max. Still SFPU / math-RISC bound: the 8-slot k-step is at ~97% of its own floor.
- fp32 transpose_b is still ~+14 us over transpose_b=False on prefill: the in-DEST 32-bit transposes; the bank effect
  is gone.
- fp32 attention runs on 96 cores; the start-up B burst (every slab re-reads its block's B) is now co-critical.
- bf16 prefill: A lands at ~13 us, and the bank-0 B columns land last (~16 us).
- bf16 decode and wide-N are at 86-95% of DRAM peak.

### Helper bypasses
| helper                                                                                                                                                       | kind       | what was missing / hard                                                                                                                                                                                                                                                                                                                                                       | helper ns                                                        | raw ns                                                           | site                                                                                                                                 |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------|------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `compute_kernel_lib::matmul_block`                                                                                                                           | capability | no mode that keeps a one-sub-block output resident in DEST across K blocks while waiting / popping in0 / in1 per K block. It always packs every K block out of DEST: packer-L1-accumulated into an interm partial, or spilled and reloaded with `LastBlockTarget::Out`. The reload variant measured 19510 (flat) because the reload waits for the previous window's pack      | 19330 (helper + downcast, median n = 23)                         | 18580 (median n = 14)                                            | `aten_mm_compute.cpp:176` (`dest_resident_block`), `:311`                                                                            |
| `copy_tile` / `transpose_tile` (and `copy_block` / `transpose_block`, which loop the per-tile handshake); family: kernel_lib copy / `eltwise_chain` CopyTile | capability | no API unpacks several consecutive CB pages to consecutive DEST tiles (unpack-to-dest fp32) under ONE UNPACK<->MATH handshake: each call drains the SFPU, mailboxes the DEST address and waits for UNPACK (~140 cycles per tile, serial with the sweep). The rest of this change (the replayed SFPU stage pass) sits inside the already-recorded raw SFPU engine (Perf 1 row) | 263800 (fp32 prefill, per-tile copy_tile)                        | 257400 (block unpack alone); 242900 with the replayed stage pass | `aten_mm_compute_fp32.cpp:1223` (`unpack_b_to_dest`), `:533` (`math_b_unpacked`), `:488` (`stage_b_rows`)                            |
| no helper covers this (a cross-thread SFPU instruction-word producer; family: the SFPU rank-1 / tile-matmul block of the Perf 1 row)                         | capability | nothing lets one thread build SFPU instruction words (SFPLOADI splat pairs) that another thread's RISC pushes, with a ready/skip handshake on the UNPACK->MATH mailbox. The quad / pair sweeps are bound by the math RISC's word building (~8.35 RISC cycles per 8-slot k-step)                                                                                               | 215800 (fp32 prefill stream-K, splat built on MATH; median of 3) | 211500 (median of 3)                                             | `aten_mm_compute_fp32.cpp:218` (`sw_build_step`), `:257` (`sw_unpack_next`), `:835` / `:889` (`quad_step_words` / `pair_step_words`) |
| no helper covers this (dataflow write helpers; family: `TensorAccessor` page writes / dataflow write helpers)                                                | capability | no helper writes a byte range of an interleaved page: a row slab stores rows [lo, hi) of each output tile as at most 3 face-row runs (`get_noc_addr(page, offset)` + `noc_async_write`). Other cores write the disjoint rest of the same pages                                                                                                                                | — (inexpressible with page writes)                               | 19440 (fp32 attention, vs 21720 on the unsplit plan)             | `aten_mm_writer.cpp:106` (`write_tile_rows`), `:382`                                                                                 |

Not bypasses (helper used), recorded as helper feedback:
- Stream-K and row slabs reuse the split-K combine (`ckl::eltwise_chain` CopyTile -> PackTile, L1 add-to-existing)
  and the existing raw NoC partial hand-off. They add no new raw mechanism.
- `ttnn.Mcast` (capability): a group must be disjoint runs of one-block-per-core cores. Stream-K runs that span two
  block-rows would need overlapping groups, so stream-K plans read their own A (worth ~1% on prefill).

## Refinement 7 — bias: F.linear / addmm with a row bias (both dtypes)
- Date: 2026-12-08
- What was done:
  - `SUPPORTED["bias"] = [False, True]`. `aten_mm(..., bias=b)` returns op(A) @ op(B) + b, b of shape (N,) or (1, N),
    on every regime: bf16_out2d_dram / _mcast, bf16_splitk_combine, fp32_sfpu_rank1, fp32_split_k, stream-K and row
    slabs. Still one `ttnn.generic_op` per call (the bias is one more input tensor).
  - Only the core that finishes a block adds the bias: an unsplit core, the split-K / combine-tree root, or a stream-K
    segment that starts at k = 0. A peer's partial never carries it.
  - Reader (`load_block_bias`): the block's bn bias tiles (`cb_bias`, id 9, 2 blocks deep) are issued with the block's
    first K window and retired by that window's read barrier, with no barrier of their own. Only row 0 of each tile is
    read (face 0 / face 1 row 0, two short reads); rows 1..31 are never read anywhere.
  - bf16, `dest_resident_block` (one-sub-block blocks: decode, prefill 4x1, attention): DEST is preloaded with the
    row-broadcast bias (`unary_bcast<ROW>`, exact) before the first K window. The tile products accumulate onto it and
    the block packs once.
  - bf16, the matmul_block + downcast path (bigger blocks, split-K root after the combine): the downcast copy is
    replaced by the `add_bias_bcast_rows` helper. It reads the fp32 partial through SrcA, the bias row broadcast comes
    from SrcB, and one pack to bf16 follows.
  - The exact variant is kept as the parked knob `BIAS_DOWNCAST_EXACT`: the partial is reloaded losslessly and the SFPU
    adds the row (`sfpu_add_bcast_row`). It measured +6% on SDXL (4096,640)@w(640,640)^T and on (1024)^3 (the extra
    copy init and the SFPU pass per tile pair). The helper variant is within noise and its downcast zone is shorter
    than the plain copy's (1.0-1.7 vs 2.4-3.2 us on SDXL).
  - float32 (`bias_epilogue`): after the K stream and the accumulator restore, the bias tiles are staged into the free B
    stage slots (unpack-to-dest fp32, the existing one-call staging). `sfpu_add_bcast_row` adds them to every
    accumulator before the block's single pack; a tree root's children then fold on top as before.
- Accuracy achieved (PCC / relative RMS vs float64, bias ~ 4 x randn):
  - bf16: PCC 0.9999985-0.9999987, rel RMS 1.60e-3 .. 1.76e-3 on [(1,1024,3072)^T, (128,1024,3072)^T,
    (1024,1024,1024)^T, (32,4096,32) split-K, (4096,640,640)^T, (15,1000,50)^T]. That is the bias-free level
    (1.67e-3 .. 1.74e-3), the bf16 rounding floor.
  - The FPU downcast variant is <= 1% above the exact one (SDXL 1.695e-3 vs 1.685e-3; split-K 1.759e-3 vs 1.742e-3).
  - float32: rel RMS 1.33e-7 .. 1.49e-7 on [(1,1024,3072)^T, (64,4096,64) split-K, (128,1024,3072) stream-K].
- Golden test progress: the bias slice is 32/32 (all 24 `bias=True` test_op cells, the bias loose case
  (2,15,1000)@w(50,1000)^T, and 7 `bias=False` representatives). No XPASS drift: every `bias=True` cell is now
  supported and passes.
- Performance (Blackhole, device ns, default compute config, bias=False -> bias=True):

  | Shape                                  | bias=False     | bias=True      | Delta   |
  |----------------------------------------|----------------|----------------|---------|
  | decode (1,1024)@w(3072,1024)^T, 5 reps | 15.76 mean     | 15.53 mean     | -1.5%   |
  | SDXL (4096,640)@w(640,640)^T, no mcast | 128.1 mean (5) | 128.3 mean (5) | +0.2%   |
  | SDXL, default path                     | 75.0-86.5      | 70.6-85.1      | noise   |
  | prefill (128,1024)@w(3072,1024)^T      | 18.7-18.8      | 18.8           | +0.2%   |
  | (1024,1024)@w(1024,1024)^T             | 53.5-54.2      | 52.3-52.8      | -2.4%   |
  | fp32 decode                            | 31.5-31.7      | 31.8-32.7      | +1..3%  |
  | fp32 prefill (stream-K)                | 226.2-228.1    | 229.3-229.7    | +1.0%   |
  | (15,1000)@w(50,1000)^T                 | 3.84           | 3.86           | +0.3%   |
  | attention (16,128,64)@(16,64,128)      | 4.98           | 5.67           | +0.7 us |
  | fp32 (64,4096)@(4096,64)               | 26.6           | 26.8           | +0.5%   |
  | (4096,512)@(512,4096)                  | 457.4          | 442.2          | noise   |
  | split-K (32,4096)@(4096,32)            | 5.51           | 5.60           | +1.5%   |

  - The default SDXL path swings +-10-25% run to run, also between identical calls in one process. A direct +-3% A/B
    is not measurable there; the stable no-multicast lens (`A_MCAST=False`) and the downcast zone carry the evidence.
  - Attention (a bmm, never biased in practice): +0.4 us is the DEST preload's init / uninit on a 4-tile block, +0.3
    us the bias read. Reading the full 2 KiB bias tile cost +0.8 us there, because 64 cores read the same 4 bias pages;
    reading row 0 only halved it.
  - Stock `ttnn.linear(x, w, bias=b)` on the SDXL shape: 56.1-59.3 us (default config) and 60.2-60.9 us (HiFi4 +
    fp32 accumulation). aten_mm with the bias is 69-76 us at HiFi2 and 71-76 us at HiFi4, so it is still slower than
    stock there. That gap is the base op's schedule, not the bias (see Issues).
- Issues encountered:
  - SDXL (4096,640)@w(640,640)^T is not faster than stock (perf conformance unmet). The breakdown (zones and ablations,
    110 cores) is below.
  - 6x4 blocks with the A multicast along block-rows re-read B 22 times: 17.6 of the op's 28 MB of DRAM traffic. The
    per-core B stream ends at ~41 us median (~440 GB/s aggregate).
  - Each block-row has a single A injector (240 KiB panel). Its DRAM reads queue behind the B stream (issue alone 6-13
    us), and its slice sends end at 26 us median, up to 84 us on stragglers. That is the source of the run-to-run
    variance.
  - With 12x2 blocks (`A_PANEL_BYTES_MAX` = 512 KiB) the B stream ends at ~29 us, but the 480 KiB panels bind
    (66-86 us).
  - Ablations (12x2): A multicast stubbed 58 us; A reads stubbed too 47 us; B reads stubbed too 43 us; stores stubbed
    too 27 us (compute alone, HiFi4); everything stubbed 5-6 us. So the output store (5.2 MB after each core's single
    block) adds ~16 us unoverlapped.
  - Tried and rejected here:
    - One injector per panel slice (`A_MCAST_MULTI_INJECTOR`, new, parked at False): correct (8/8 with garbage-padded
      bias), but 94-127 us.
    - No A multicast: 127-129 us, stable.
    - `A_MCAST_SLICES_MAX` = 1, and no B NoC1 share: same variance.
  - The lever is a scheme change, filed as Refinement 7b: a B channel along block-columns (2D multicast on a 2D core
    mapping, DRAM 28 -> 11.2 MB, which also frees the A injectors' reads), then a store overlapped with compute.
  - `test_aten_mm_garbage_padding.py` and the old unit-test directory are absent from this checkout. The directory is
    re-created here with a garbage-padding test (128 cases).
- Tests added (all in `tests/ttnn/unit_tests/operations/aten_mm/`, with a module-device `conftest.py`):
  - `test_aten_mm_bias.py`: 74 cases.
    - The golden INPUTS + the 3-D non-aligned linear, every transpose, both dtypes.
    - Garbage (7.0 / NaN) in the bias tile's padding rows / columns, both bias spellings, on every regime. The plan
      each case pins (split-K, stream-K, row slabs) is asserted.
    - Both downcast variants, and the parked multi-injector knob.
  - `test_aten_mm_garbage_padding.py`: 128 cases. Garbage K / M / N padding on A and B (plus bias), both dtypes,
    every transpose, aligned / non-aligned / batched.
  - `test_aten_mm_bias_perf.py`: perf driver (profile run). Bias off / on, the R3 guard set, stock ttnn.linear at
    default / HiFi2 / HiFi4, and a variance probe.

## Refinement 7b — SDXL tall-M linears: B channel along block-columns (2D multicast) to beat stock ttnn.linear
- Date: 2026-12-08
- What was done (regime `bf16_out2d_mcast2d`; bf16 only, one native dispatch, no SUPPORTED change):
  - 2D block → core map: when one block per core and the block grid fits the 11×10 grid (`mcast_2d_orientation`),
    block (m, n) runs on core (n, m) or (m, n) of a sub-grid. A block-row and a block-column are each one multicast
    rectangle (`plan_mcast_2d`). The blocking key prices A and B as one DRAM crossing each (`mcast_2d_applies`).
  - B channel along block-columns (`deliver_b_panel`, reader, NoC0): the column's injector reads the whole-K B panel
    once and multicasts it (Flag channel, single-use slots, no handshake). The A channel along block-rows (R3) is reused
    with its slice machinery factored into `APanel` / `PanelSliceChannels` (`aten_mm_dataflow_common.hpp`), shared by
    the writer and the reader.
  - Injectors on the sub-grid's diagonal (`MCAST_2D_DIAGONAL`; the B diagonal shifted by num_blocks_m / 2,
    `MCAST_2D_B_SHIFT`). With all A injectors on one row the panel reads queued: SDXL 72 → 47 µs (HiFi2).
  - A panel read by the injector's READER on NoC0 (`read_a_panel`, `A_READ_ON_READER`), one `cb_a_landed` token per
    landed slice to the writer, which multicasts on NoC1. Read-ahead of 2 slices (`A_READ_AHEAD_SLICES_2D`):
    up-front issue held the first send ~11 µs. Compute-bound blocks (modelled, `block_compute_ns` vs the panel at
    `A_INJECTOR_BYTES_PER_NS`) issue A only after the core's B panel has landed (`A_READ_AFTER_B`).
  - Row-sliced whole-K panels + `panel_rows_block` (compute): the A panel travels in slices of whole subblock rows
    (at most `A_MCAST_2D_SLICES_MAX` = 8); per slice one `matmul_block` call (one K block, the whole K in DEST,
    B kept with `WaitAndRetainOnLastBlock`) packs straight to bf16, or with a bias into an fp32 row chunk that
    `add_bias_bcast_rows` (or the parked exact SFPU variant) rounds into the output. Compute starts on the first rows;
    no fp32 block accumulator, no downcast pass.
  - No C5 accumulator on this map, so its blocks may reach `OUT_BLOCK_2D_TILES_MAX` = 128 tiles within
    `MCAST_2D_L1_BYTES_MAX` = 1152 KiB (panels + output block + one partial row chunk + bias): SDXL's
    `(4096,640)@w(2560,640)^T` runs one 12×8 block per core instead of two waves.
  - Writer: `store_row` with the block geometry decoded once per block (`OutBlock`).
  - Parked live knobs (correct, tested, measured slower or flat): `A_MCAST_2D_MULTI_INJECTOR` (one injector per
    slice: 47 → 55 µs), `A_READ_SPLIT_NOCS` (even slices on NoC0, odd on NoC1: 34.2 → 37.4 µs HiFi2),
    `EARLY_STORE_DRAIN` (receivers store finished rows between A slices: 34.2 → 38.9 µs, the stores compete with the
    A delivery), `A_ISSUE_STAGGER` (A bank stagger: flat), `MCAST_2D_B_SHIFT=False`, read-ahead 1 / 3 / all,
    `A_MCAST_2D_SLICES_MAX` 4 / 12 (all within ±3% except slices 4: +10% at HiFi4).
- Accuracy achieved (bias, vs float64): HiFi4 (the op's default) PCC 0.9999986, rel RMS 1.695e-3 .. 1.701e-3 on
  [(4096,640,640), (1024,1280,1280), (4096,640,2560), (1024,1024,1024)] — the R7 bias level. HiFi2: PCC 0.9999942,
  rel RMS 4.34e-3 (PoC bf16 limits 0.995 / 0.04).
- Performance (Blackhole, device µs, bf16 + bias, transpose_b; same session; HiFi2 / HiFi4 = with fp32 accumulation):

  | Shape                        | Config          | R7          | R7b         | stock ttnn.linear |
  |------------------------------|-----------------|-------------|-------------|-------------------|
  | `(4096,640)@w(640,640)^T`    | HiFi2           | 68.2–72.8   | 34.0–34.7   | 58.6–59.5         |
  | `(4096,640)@w(640,640)^T`    | HiFi4 (default) | 71.8–99.3   | 39.3–39.4   | 60.3–61.2         |
  | `(4096,640)@w(640,640)^T`    | stock default   | —           | —           | 56.8–57.1         |
  | `(1024,1280)@w(1280,1280)^T` | HiFi2           | 90.0–90.2   | 38.7–39.9   | 71.4–72.4         |
  | `(1024,1280)@w(1280,1280)^T` | HiFi4           | 95.6–96.4   | 50.0–50.5   | 73.4–79.6         |
  | `(4096,640)@w(2560,640)^T`   | HiFi2           | 344.9–347.1 | 99.6–100.2  | 170.4–173.1       |
  | `(4096,640)@w(2560,640)^T`   | HiFi4           | 371.2–379.3 | 129.2–129.9 | 197.9–199.3       |
  | `(4096,2560)@w(640,2560)^T`  | HiFi2 / HiFi4   | 406 / 432   | 406 / 435   | 216 / 227         |
  | `(1024,1024)@w(1024,1024)^T` | HiFi2           | 48.0–49.2   | 28.2–28.4   | 52.0–52.1         |
  | `(1024,1024)@w(1024,1024)^T` | HiFi4           | 52.7–54.7   | 37.3–37.6   | 54.6–55.0         |

  Unchanged (not on the 2D map): decode 15.9 / 15.4 µs (R7 16.1 / 15.2), prefill 19.2 / 18.9 (19.2 / 19.0),
  float32 decode 31.8 / 32.4 (31.4 / 31.2), float32 prefill 226.7 / 229.1 (226.4 / 231.9), and the R3 guard set:
  (15,1000)@w(50,1000)^T 3.8 / 3.9, attention 5.0 / 5.7 (A/B 4× alternated: 5.04 vs 4.98 mean), fp32 long K 26.5,
  multi-wave 454 / 437, split-K 5.5 / 5.6 — all within noise of R7.
- What binds now (SDXL `(4096,640)@w(640,640)^T`, zones + ablations): compute alone is 15.2 µs (HiFi2) / 26.6 µs
  (HiFi4) for 12×2 blocks (55 ns per tile product at HiFi4: ~4 µs of chunk inits, bias pass and packs above the FPU
  rate). HiFi2 is bound by the A delivery (last slice received ~18.5 µs; 11 injectors at ~30 GB/s each on NoC0) plus
  the output store after it (5.2 MB, ~400 GB/s). HiFi4 is bound by B's arrival (~5.6 µs) + compute (26.6 µs) + the
  store tail.
- Issues encountered:
  - All A injectors on one row (n_block 0) read their panels at ~11 GB/s each; the diagonal fixed it.
  - A DRAM reads issued on NoC1 cap at ~200 GB/s aggregate regardless of injector count; NoC0 reads plus read-ahead
    fixed it.
  - B's multicast shares NoC0 with the A reads (B landed ~8 µs instead of ~5.6 µs), hence the compute-bound gate.
  - `(4096,2560)@w(640,2560)^T` (K = 2560) does not fit: a whole-K A panel at 12×2 is 1.9 MiB. It needs K-streamed
    panels with a per-window handshake (stock's scheme); still 2x slower than stock (finding, not done here).
  - An `if constexpr` branch in a non-template `kernel_main` is still constant-evaluated: `bm / a_slice_unit_rows`
    divided by zero on the 1D build (compile error), fixed with a guarded divisor.
- Golden test progress: bf16 golden slice 28/28 (`-k bfloat16`); unit tests 274/274 (`test_aten_mm_mcast2d.py`
  72/72, `test_aten_mm_bias.py` 74/74, `test_aten_mm_garbage_padding.py` 128/128).
- Tests added:
  - `test_aten_mm_mcast2d.py` (72 cases): small shapes forced onto the 2D map (ragged M / N, K padding with NaN
    garbage, transpose_a / _b, both orientations, one-sub-block blocks, bias with garbage padding rows), every 2D knob
    turned away from its default, and SDXL at HiFi2 / HiFi4 (plan asserted: the 2D map, orientation "mn").
  - `test_aten_mm_mcast2d_perf.py`: perf driver (SDXL's linears, (1024)^3, stock ttnn.linear at default / HiFi2 /
    HiFi4).
  - `test_aten_mm_bias.py::test_multi_injector_knob` pins the 1D path (`B_MCAST=False`): it tests a 1D knob.

## Refinement 7c — Tall-M linears whose panels do not fit L1: K-streamed panels and M blocks in the 2D map
- Date: 2026-12-09
- What was done (perf, bf16 only, no SUPPORTED change, one native dispatch). R7b's 2D map (block (m, n) on core (m, n)
  of a sub-grid, A along block-rows, B along block-columns) now also serves blocks whose whole-K panels do not fit L1.
  A slot is then rewritten, so each channel is a ring slot with a readiness handshake (`McastConfig(handshake=True)`;
  the send waits for every receiver's ack and returns once its source was read out). Both rings run on the reader
  (NoC0); the writer only stores. The resident map keeps precedence (`mcast_2d_fits`); then:
  - Streamed rows (`mcast_2d_stream_plan`, reader `stream_a_rows`): B's whole-K panel stays resident (sent once, as in
    R7b), A streams along the block-row in row slices of whole K through `A_STREAM_DEPTH` slots. Compute is R7b's
    `panel_rows_block` over the slices; the output is a ring (`OUT_STREAM_DEPTH_SLICES`) the writer drains. A core's
    rows form an M stream (the "M blocks per core"), so the block has no output cap.
  - K-streamed panels (`mcast_2d_kstream_plan`, reader `stream_k_windows`): when not even B's panel fits (long K),
    both operands travel in K windows (A's bm x kw, B's kw x bn; `K_STREAM_*_DEPTH` slots, kw ≤
    `K_STREAM_WINDOW_TILES_MAX`). Compute is the 1D path's `matmul_accumulate_block` + `downcast_block` (fp32
    partial); bf16 transpose_a works there (every core transposes its windows).
  - S blocks per core on wide N (K-streamed): when the block-columns outnumber the grid, a core runs S consecutive
    blocks of its block-row, A re-streamed per block. The blocking key prices the 2D map's waves as its blocks per
    core and A's DRAM crossings as S.
  - The blocking search tries the 2D blocks above `OUT_BLOCK_2D_TILES_MAX` (one per block grid, each axis ≤
    `MCAST_2D_GRID_DIM_MAX`).
  - Tuned (each a live knob, measured): no read-ahead on the injectors (the next slice's DRAM responses share the
    injector's NoC0 port with its multicast: 5–25% slower with 1–2 ahead), 96 KiB A slices, a 3-slice output ring,
    the depth kept before the slice size when L1 is short (`A_STREAM_DEPTH_FIRST`), 8-tile K windows (4 / 6 / 10 / 12
    / 16 measured).
- Accuracy achieved (bias, w scaled by 1/sqrt(K), vs float64): PCC 0.9999986, rel RMS 1.687e-3 .. 1.691e-3 at HiFi3
  and HiFi4 on [(8192,640,640), (16384,512,512), (4096,1024,1024), (8192,2560,640), (2048,5120,1280),
  (1500,1280,5120)]: the R7 bias level.
- Performance (Blackhole, device µs, bf16 + bias, transpose_b, HiFi3 + fp32 accumulation = the backend's config; stock
  `ttnn.linear` with the backend's 2D-multicast program config; one run each, 2 calls):

  | Shape                         | Path now        | Before | R7c    | Stock |
  |-------------------------------|-----------------|--------|--------|-------|
  | `(8192,640)@w(640,640)^T`     | rows `24×2`     | 144    | 58–62  | 95    |
  | `(8192,640)@w(5120,640)^T`    | rows `24×16`    | 1223   | 357    | 683   |
  | `(8192,2560)@w(640,2560)^T`   | rows `24×2`     | 607    | 185    | 293   |
  | `(16384,512)@w(512,512)^T`    | rows `47×2`, 88 | 243    | 84–101 | 183   |
  | `(4096,1024)@w(1024,1024)^T`  | rows `13×3`     | 227    | 65     | 94    |
  | `(4096,1024)@w(4096,1024)^T`  | rows `13×12`    | 775    | 247    | 357   |
  | `(4096,4096)@w(1024,4096)^T`  | K `13×3`        | 750    | 227    | 245   |
  | `(2048,1280)@w(10240,1280)^T` | K `6×8` ×4      | 1153   | 341    | 624   |
  | `(2048,5120)@w(1280,5120)^T`  | K `6×4`         | 814    | 171    | 201   |
  | `(1970,768)@w(3072,768)^T`    | rows `7×9`      | 261    | 97     | 126   |
  | `(1970,3072)@w(768,3072)^T`   | rows `7×3`, 80  | 297    | 111    | 102   |
  | `(1500,1280)@w(5120,1280)^T`  | K `5×8` ×2, 100 | 525    | 159    | 203   |
  | `(1500,5120)@w(1280,5120)^T`  | K `5×4`, 100    | 624    | 150    | 147   |
  | `(4096,512)@w(4096,512)^T`    | rows `13×12`    | 445    | 164    | 249   |
  | `(2048,2048)@w(2048,2048)^T`  | K `6×7`         | 405    | 141    | 147   |
  | `(1024,4096)@w(4096,4096)^T`  | K `3×13`        | 740    | 232    | 279   |
  | `(256,2048)@w(2048,2048)^T`   | rows `1×6`, 88  | 78     | 56     | 38    |

  "Before" is the same tree with `A_STREAM_2D = K_STREAM_2D = False` (the R7b schedule). Unchanged (same descriptors):
  R7b's `(4096,640)@w(640,640)^T` 35.4 (stock 51), `(4096,640)@w(2560,640)^T` 107 (168), `(2048,1280)@w(1280,1280)^T`
  64 (71), `(1024)^3` 33 (29), prefill 18.5 (34), decode 15.4 (25.7); and the R3 guard set ((15,1000)@w(50,1000)^T,
  attention, float32 long K, split-K, wide N, 3-D x, float32 prefill: identical program descriptors).
- What binds now (ablations, one stage stubbed at a time vs all at once):
  - `(8192,640)@w(5120,640)^T` 357 µs: compute stubbed 320, store stubbed 347, DRAM reads stubbed 335, multicasts
    stubbed 343, all stubbed 35. The stages are balanced and overlapping, not overhead.
  - Compute floor ~43 ns per tile product at HiFi3: the K-streamed shapes run at 91–97% of their busiest core's
    compute, the streamed rows at 70–93%.
  - Without a bias, `(8192,640)@w(5120,640)^T` runs 384–433 µs depending on the output ring (the direct bf16 pack
    lets the output stores burst against the A delivery). The bias path paces them.
- Issues encountered:
  - A `static_assert` inside `if constexpr` of the non-template `kernel_main` is still evaluated (as R7b found): written
    as an implication.
  - The blocking key first counted the sub-blocked map's waves as `num_blocks / G`, which picked an 80-core grid for
    `(2048,1280)@w(10240,1280)^T`; it now counts blocks per core.
- Golden test progress: bf16 golden slice 29/29 (`-k bfloat16`); unit tests 416/416 (`test_aten_mm_mcast2d_stream.py`
  142, `test_aten_mm_mcast2d.py` 72, `test_aten_mm_bias.py` 74, `test_aten_mm_garbage_padding.py` 128).
- Tests added:
  - `test_aten_mm_mcast2d_stream.py` (142 cases): both streamed maps forced onto small shapes. Covers ring wrap,
    ragged slices / M / N, K padding with NaN garbage, both orientations, S = 2 / 3 blocks per core, transpose_a / _b,
    the bias with garbage padding rows, and every stream knob turned. It also runs the R7c targets on their own at
    HiFi3 and HiFi4 with the plan asserted.
  - `test_aten_mm_r7c_perf.py` + `perf_summary.py`: the perf driver (the backend's cases and stock comparator,
    `ATEN_MM_PERF_KNOBS` / `_SHAPES` / `_NO_BIAS`).

## Refinement 8 — block-float B (bfloat8_b / bfloat4_b weights); decode and short-prefill streaming
- Date: 2026-12-13 (torch-tt on ttnn: Qwen3.8-27B's 497 bfloat4_b Linear weights per step went to stock ttnn.linear)
- What was done:
  - Contract: B may be bfloat8_b / bfloat4_b against a bfloat16 A (`BLOCK_FLOAT_B`; output A's dtype). Only B as
    matmul reads it (`transpose_b=False`: a transposed block-float tile would need its shared exponents regrouped) and
    K % 32 == 0 (no K padding inside B's blocks); otherwise `UnsupportedAxisValue`. A float32 A with a block-float B
    is a `ValueError` (the dtype rule). The kernels needed no format code: the CB formats and page sizes come from the
    tensors, the unpacker expands the blocks.
  - Trimmed A (decode, every image's M <= 32: `planner::a_trim_rows`): this reader's own 1D A reads fetch only rows
    [0, M % 32) of each tile (two face-row runs at M <= 16, three above), 1/32 of the bytes at M = 1; cb_a_in is zeroed
    once, so the other rows stay zero and the output's padding rows come out zero. 109 cores each reading the whole A
    row loaded the banks holding it with ~35k requests (gate/up decode: 64 us of a 199 us call).
  - Pipelined 1D window stream (the reader's `stream_windows_pipelined`, bf16 engine, own A, K tile-aligned, no bias):
    up to 3 windows on the wire ahead of compute, each tagged with its transaction id on NoC0 / NoC1, in rings of 4
    window slots, instead of one window per read barrier.
  - 1D A ring (`stream_a_ring_1d`; plan `a_ring_1d`, one unit per core, no resident A panel): the block-row's A crosses
    DRAM once, multicast in K windows through a 4-slot ring with a readiness handshake; every core streams its own B
    columns pipelined. One injector for panels up to 1.25 MB, one per slot above (`A_RING_1D_MULTI_INJECTOR_BYTES`:
    17408x5120 at M = 128 326 -> 274 us; small panels: one is faster). Rotating senders need rectangular groups (the
    helper's rule), so the slots' injectors are fixed. The planner sizes the ring's windows for L1
    (`ring_k_chunk_max`: 4 A + 4 B slots within 640 KB, <= 200 reads per transaction id) and prices a ring-served 1D
    blocking with A crossing once, which moves 128-512-row products off the 2D K-streamed map onto all cores.
  - B NoC balance for a block-float B: its 576 / 1088-byte pages are bound by the request rate per NoC, so its reads
    split evenly (`B_NOC1_PERIOD_BLOCK_FLOAT = 2`; bfloat4_b B-only 340 -> 398 GB/s; bf16 keeps period 3).
  - Bank-strided B columns (`Plan::b_stride_banks`, with the 1D A ring, nt % 8 == 0, B not transposed): n-block j owns
    columns r + 8 (q0 + c) of the residue r = j % 8; a DRAM-interleaved B's pages round-robin over the 8 banks, so
    those columns' tiles of one K row are consecutive pages of one bank and the reader fetches a K row of the block in
    ONE read (`load_b_window_strided`) instead of one per tile; the writer stores column c at r + 8 (q0 + c). Up to 4
    tile rows the blocking key counts a strided block's tiles at 60% where B's pages are small (bfloat4_b) or at 4 tile
    rows (5120x17408 decode: strided on 96 cores 119 us, contiguous on 109 cores 130; bfloat8_b decode: contiguous 4-5%
    faster, so it keeps the plain count). The ring's K windows go to 16 tiles above 256 K tiles (17408x5120 decode
    160 -> 126 us with the strided columns) and need at least 4 (taller blocks take the 2D maps: 17408x5120 at 1024
    rows, a 2-tile ring 1642 us against the 2D map's 592).
  - Blocking price: DRAM crossings at each operand's page size (identical for bf16 / float32: one page size).
- Perf (device kernel time, bh-lb-18 p150b, Qwen3.8-27B projections, bfloat4_b LoFi, the step's 497 count-weighted):
  1 row 35.3 ms (stock ttnn.linear 75.3), 128 rows 53.7 (94.9), 256 rows 88.8 (118.9), 512 rows 139.1 (185.2), 1024
  rows 189.9 (310.1), 2048 rows 642.4 (972.5). Decode bfloat4_b weight bandwidth: 5120x17408 119 us = 420 GB/s (stock
  178 us, 282 GB/s), 17408x5120 126 us = 399 GB/s (stock 347 us, 144), 5120x12288 84 us = 424 GB/s, 5120x1024 15 us
  (stock 75); bfloat8_b (HiFi2) 5120x17408 208 us = 455 GB/s (stock 250, 379). bf16 aten_mm gains too: Qwen3.8's shapes
  in bf16 per step, decode 134.5 -> 105.4 ms (stock 127.5), 128 rows 210.2 -> 124.6 (stock 139.9).
- What binds now: the per-request cost of single-tile B reads where the strided columns do not apply (nt % 8 != 0) or
  lose (bfloat8_b / bf16 decode); 5120x17408 at 512 rows (the 2D K-streamed map, 444 against stock 418 us);
  5120x17408 at 2048 rows (no 2D map fits nt = 544: 1D with 5 waves, 3.7 ms against stock 4.1).
- Tests: `eval/golden_tests/aten_mm/test_block_float.py` (24 cases in six clusters: decode, split-K, prefill, bias,
  odd sizes, fidelities; plus the refusals; lower-fidelity PCC 0.99 and bf16's relative RMS 0.04 against float64 with
  B's block-float values); the whole aten_mm golden suite 80 / 80.
