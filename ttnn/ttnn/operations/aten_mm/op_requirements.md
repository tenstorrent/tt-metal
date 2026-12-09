# Operation Requirements: aten_mm

## Definition
- **Formula**: `C[..., m, n] = Σ_k A[..., m, k] · B[(...,) k, n]` with `A = a` (or `a` with its last two dims swapped when
  `transpose_a`) and `B = b` (or `b` swapped when `transpose_b`). A 2-D (or all-leading-dims-1) `b` is shared by every
  batch of `a`; a batched `b` has `a`'s leading dims. bfloat16: products accumulated in float32, one rounding to
  bfloat16. float32: float32 accuracy (computed off the 19-bit matrix-unit sources).
- **PyTorch Reference**:
  ```python
  def aten_mm_reference(a, b, transpose_a=False, transpose_b=False):
      A = a.transpose(-2, -1) if transpose_a else a
      B = b.transpose(-2, -1) if transpose_b else b
      return torch.matmul(A.double(), B.double()).to(a.dtype)
  ```
- **Import Path**: `from ttnn.operations.aten_mm import aten_mm`
- **Function Signature**:
  ```python
  aten_mm(
      a: ttnn.Tensor,                 # bfloat16 | float32, TILE, DRAM interleaved; logical (..., M, K)
      b: ttnn.Tensor,                 # same dtype; logical (K, N) or (..., K, N)
      *,
      transpose_a: bool = False,      # a stored (..., K, M)
      transpose_b: bool = False,      # b stored (N, K) or (..., N, K)
      compute_kernel_config: ttnn.ComputeConfigDescriptor = None,  # None -> default_compute_kernel_config()
  ) -> ttnn.Tensor                    # (..., M, N), a.dtype, TILE, DRAM interleaved
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **One native dispatch (prompt rule, every refinement)**: one `ttnn.generic_op` per call. Never satisfy an axis value by wrapping the op in other ttnn ops (`ttnn.to_layout`, `ttnn.transpose`, `ttnn.fill_implicit_tile_padding`, `ttnn.typecast`, …): that is a second dispatch and is forbidden outright here. There is no wrapper escape hatch for any refinement below.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = [tile_aligned]; weight_batch = [single]
- **SUPPORTED op-specific axes**: transpose_a ∈ {False}, transpose_b ∈ {False}
- **Regime**: `bf16_out2d_dram`. Output 2-D (M × N) block split, `bm × bn` blocks over the whole grid
  (`split_work_to_cores(row_wise=True)`); one `matmul_block` per block over the whole K range, streamed in
  double-buffered `k_chunk_tiles` windows; fp32 partial by packer L1 accumulation; one downcast to bf16.
- **Cores**: full grid (96 cores on the Qwen decode/prefill shapes, 110 on multi-wave shapes)
- **Compute config**: caller's `compute_kernel_config` honored (`math_fidelity`, `dst_full_sync_en`);
  default HiFi4 + `fp32_dest_acc_en=True` (required: `ValueError` if off) + half-sync DEST
- **Golden baseline**: 2 / 30 passing (2 supported_pass, 27 xfail_expected, 1 xfail_wrong_mode =
  `test_regression::test_float32_identity_keeps_low_bits`, a non-registry-gated float32 test the op refuses
  correctly; clears in Refinement 2)
- **Verifier fixes**: block-expressed `downcast_block`; CB ids passed as CT args (see `verification_report.md`)

### [x] Refinement 1 — bf16 nn.Linear / bmm path: transposed weight, non-aligned shapes, batched B

**Goal**: add `True` to `SUPPORTED["transpose_b"]`, `"non_aligned"` to `SUPPORTED["alignment"]` and `"batched"` to
`SUPPORTED["weight_batch"]`, natively in the kernels:
- **non_aligned**: zero the K padding of **both** operands in L1, in the reader, after the window's read barrier
  and before `cb_push_back`, on the last K tile only (op_design.md → Dataflow Strategy, "(R3) K-pad zero-fill").
  For A that is columns `k ≥ K % 32` of tile column `Kt−1`. For B it is rows `k ≥ K % 32` of tile row `Kt−1`, or
  **columns** of the stored tile when `transpose_b`. Respect the 16×16 face layout. M/N padding is never masked:
  it only feeds output padding, which the writer writes but the logical shape hides.
- **transpose_b**: the reader page formula (`n*Kt + k`) and `matmul_block<transpose=true>` are already in place.
- **batched**: `fold_batch = False`, `batch_groups = tensor_batch`, `b_batch_stride_tiles = Kt*Nt`. Already wired
  through `MatmulGeometry` and the reader/writer block-id decode.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Anchor for perf Refinement 3.** R3's target `(1,1024) @ w(3072,1024)^T` is bf16 + `transpose_b=True` +
  `non_aligned` (M = 1) + single B, at the default compute config (HiFi4, `fp32_dest_acc_en=True`, half-sync).
  This refinement lands that whole contract.
- **What is already done vs. not.** With SUPPORTED widened in-process (`probes/probe_001.py`), all nine
  transpose_b / non-aligned / batched probe cases pass on `from_torch` (zero-padded) inputs. With pads holding
  7.0 or NaN (`probes/probe_002.py`, built with `ttnn.reshape(t, logical_shape, padded_shape)` over a padded
  tensor), (15,1000)@(1000,50) is off by 1180 (ref std 31). Golden inputs are zero-padded, so **the golden
  suite cannot see this gap**. Add an acceptance test with garbage (finite non-zero **and** NaN) K padding on
  A and B, with `transpose_b` both ways, including a batched non-aligned product. The zero-fill is the
  substance of this refinement.
- **Performance conformance.** The zero-fill must cost once per block (last window only), on the reader RISC,
  with no extra barrier or CB handshake. The batched path must keep filling the grid over
  `batch_groups × num_blocks_m × num_blocks_n` blocks: (16,128,64)@(16,64,128) is 16 batch groups, so check the
  block count reaches the grid and do not fall back to one block per batch.
- `weight_batch=batched` rides along because it is the same class of knob-turn and already wired. Landing it
  also finalizes the block grid (outer batch axis), which the multicast groups of Refinement 3 are keyed on.
  That is the design's stated reason for deferring `bf16_out2d_mcast`, and it expires here.
- float32 cells on these axis values stay `xfail_expected` (dtype gate) until Refinement 2.

**Done when**: these golden cells pass: `test_op` bf16 `transpose_a=False` on A1x1024_B1024x3072 (tb=False and
tb=True, non_aligned), A128x1024_B1024x3072 tb=True, A16x128x64_B16x64x128 (tb=False and tb=True, batched); plus the
three bf16 `test_op_loose` cases ((15,1000)@(1000,50) tb, (1,1024)@(1024,16384) tb, (2,15,1024)@(1024,512) tb).
That is 10 supported_pass with `supported_fail = 0`, `xpass_drift = 0`, and `xfail_wrong_mode` limited to the float32 regression artifact (cleared by Refinement 2). The new
garbage-padding acceptance test also passes, and the Phase 0 perf shapes (`test_aten_mm_perf.py`) do not regress.

**Outcome**: landed (bf16 golden `ta=False` slice 9/9 + `test_bfloat16_long_k`; `test_aten_mm_garbage_padding.py`
28/28, fails without the fill). The K-pad zero-fill is face-granular: padding-only bytes of K tile Kt-1 are not read
from DRAM but NoC-zeroed from the zero page under the window's one read barrier; RISC stores remain only for partial
columns when `K % 16 != 0` (A, or B stored transposed). Fill cost: (128,1000)@w(3072,1000)^T 66.8 µs vs 66.2 µs with
no fill; (2048,40)@(40,2048) 38.8 µs vs 41.2 µs (fewer DRAM bytes). Batched attention runs 2×2 blocks on 64 cores
(5.1 µs, fastest of the measured forced blockings). Phase 0 perf shapes unchanged. For Refinement 3: the fill lives
in the reader's window loads, so a multicast injector that reads the padded tile through the same plan sends
already-zeroed tiles and receivers need no fill.

### [x] Refinement 2 — float32 to float32 accuracy (regime `fp32_sfpu_rank1`)

**Goal**: add `ttnn.float32` to `SUPPORTED["dtype"]` with float32 accuracy (relative error ~1e-6; golden tolerance
PCC ≥ 0.999999, allclose rtol 1e-5), via the deferred regime `fp32_sfpu_rank1` (op_design.md → Regimes, Block
Operation Realization row R2, API Mapping row R2). It is a new compute block operation: rank-1 updates on the SFPU
with the `bm × bn` fp32 accumulators resident in DEST for the whole K range (`bn*(bm+1) ≤ dest_tiles`, cap C10),
B tiles staged in DEST via `UnpackToDestFp32` (transposed in DEST by `transpose_dest<is_32bit=true>` when
`transpose_b`), and A elements read from L1 by the math RISC with the release handshake (cap C11). Float32 CB
formats, no `cb_partial_acc`: the block packs straight into a float32 `cb_out_block`. It must cover every axis
value already SUPPORTED by then: `transpose_b`, `non_aligned` (the R1 zero-fill at 4 KiB tiles) and `batched`.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- The skill covers the dtype plumbing: SUPPORTED, per-CB data formats, `UnpackToDestFp32` tagging, and the
  precision-matrix test contract. Its "zero kernel changes" pass condition does **not** hold here. The matrix
  unit cannot reach float32 (regimes `fp32_fpu_bf16x3` and `fp32_fpu_passthrough` were measured and
  rejected), so the compute engine is new. It is a scheme-change and stands alone. Precedent:
  `tt_metal/hw/inc/api/compute/triangle_solve.h`.
- Ordering: hardest structural refinement left, so it goes before `transpose_a` (Refinement 4). R4 then adds
  its A transpose to both engines once (float32: address arithmetic in the splat).
- `select_regime` already routes float32 to `fp32_sfpu_rank1`. Blocking for this regime must use the C10
  bound in place of `OUT_BLOCK_TILES_MAX` and still fill the grid. `math_fidelity` is ignored on this path;
  `fp32_dest_acc_en` stays required.
- Build it performantly (same bar as Phase 0). Reuse the bf16 reader/writer and work split unchanged; keep one
  acquire/pack per block, and reuse each splat across `bn` tiles and each staged B tile across `bm` rows.
- Report float32 vs bf16 cost at the perf shapes in `changelog.md` (prompt "Performance" section).

**Done when**: all float32 `transpose_a=False` golden cells pass (6 `test_op` cells across the three INPUTS),
plus `test_op_loose` (64,4096)@(4096,64) float32 and `test_regression::test_float32_identity_keeps_low_bits`
(this clears the `xfail_wrong_mode` entry). The acceptance `test_float32_identity_keeps_low_bits` and fp32 `ta0`
`test_cells` pass, bf16 cells are unchanged, and `supported_fail = 0`.

**Outcome**: landed. Golden float32 `ta=False` slice 8/8 (6 `test_op` + loose (64,4096)@(4096,64) +
`test_float32_identity_keeps_low_bits`); full golden 18 passed / 12 xfailed (`transpose_a`), 0 failed, 0 XPASS. Accuracy
on the golden cells: rel RMS 1.1e-7..2.3e-7, allclose margin ≤ 0.074 of the limit, better than torch's own CPU fp32
matmul on every cell (1.5e-7..5.7e-7). `test_garbage_k_padding_fp32` 28/28 (7.0 / NaN K padding at 4 KiB tiles).
Perf (Blackhole, device ns): decode (1,1024)@w(3072,1024)^T 296 µs (bf16 32.5), prefill^T 458 µs (bf16 65.5),
attention 32 µs (bf16 5.1), long-K loose case 1083 µs on 4 cores. Built as: per-window L1 data cache for the math
RISC's A reads, replayed loop-invariant k-step bodies (B loads auto-advance via ADDR_MOD_6 in a K-sweep DEST layout),
tile pair / quad splat reuse, full-sync DEST for this regime, compute-cost block selection. What binds now: the math
RISC issuing one data-dependent splat (L1 load + two built SFPLOADI words) per output-tile row per k — the
single-tile path is ~30 RISC instructions per 4 MADs; and on under-filled grids (decode 96 tiles, long-K 4 tiles)
occupancy. Next levers: fp32 split-K (fill the grid; long-K would go from 4 to ~110 cores), and precomputed splat
words from an idle RISC (est. −30% on the single-tile path).

### [x] Refinement 3 — Speed up the decode target `(1,1024) @ w(3072,1024)^T`

**Type**: perf

**Goal**: the prompt's mandatory decode target: bfloat16, `transpose_b=True`, M = 1, default compute config
(HiFi4, `fp32_dest_acc_en=True`, half-sync). This is also golden cell `A1x1024_B1024x3072 … transpose_b=True`.
SOL is 12.3 µs (6.29 MB weight at 512 GB/s); target ≤ 1.3× SOL = **16.0 µs**. Measured 32.7 µs on 96 cores
(1×1 blocks). DRAM traffic is 6240 tiles vs a 3200-tile floor, because every core re-reads the whole A row
(A is reuse-shared along N). The lever is the deferred regime `bf16_out2d_mcast` (op_design.md → Regimes;
Dataflow Strategy → "Deferred Tensix-to-Tensix contracts"). Read each A window once and multicast it to the
cores of its block-row (and B along block-columns when `num_blocks_m > 1`) with the multicast helper (host
`ttnn.Mcast` + `attach()`, kernel `McastArgs` `sender(noc).send()` / `receiver(noc).receive()`). See the
`mcast_topology` and `shared_input_reuse` entries in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

**Verifier notes**: a reuse-broadcast of a shared operand is a new dataflow topology (scheme-change, ⭐⭐⭐ T3), so
it is its own phase. Validate it by building the variant and measuring device-ns, not by a remove-a-stage
ablation. At decode `num_blocks_m = 1`, so A's receiver group is the whole active grid (a 1-D work split along
N needs a broadcast to a rectangle, the inverted naming in `mcast_topology`). Receivers issue their own B-window
reads before blocking on A (op_design stall-shadow table). It must stay correct for every SUPPORTED path at
that point (transposed B, non-aligned with the R1 zero-fill applied after the data lands, batched groups, the
float32 engine's reader). The wide-N loose case (1,1024)@w(16384,1024)^T (109.8 µs vs 65.5 µs SOL) and prefill
(65.8 µs) take the same regime and should be reported too.

**Done when**: measured device-ns on the decode target improves toward ≤ 16.0 µs (SOL / measured / gap recorded
in `changelog.md`; the skip-gated `test_aten_mm_perf_targets` carries the shape). The golden suite stays green,
and there is no regression across the config-spanning guard set, one representative per kernel path × layout ×
placement: bf16 aligned non-transposed prefill (128,1024)@(1024,3072); bf16 transposed non-aligned
(15,1000)@w(50,1000)^T; batched (16,128,64)@(16,64,128); float32 (64,4096)@(4096,64); multi-wave
(4096,512)@(512,4096).

**Outcome**: landed `bf16_out2d_mcast` as an A channel along block-rows. The A K-panel is resident (single-use slots,
so no readiness handshake), delivered by the writer on NoC1 (one send per panel), and the reader streams B only. It
is path-gated: one block per core, `num_blocks_n > 1`, panel ≤ 256 KiB, ≥ 1 MiB of A re-reads removed. The blocking
key counts A once per block-row. Device-ns, DRAM path → multicast, in one session:

| Shape            | Before   | After                                                 |
|------------------|----------|-------------------------------------------------------|
| decode target    | 32.3 µs  | **16.9 µs** (16.7–17.1; SOL 12.3, 1.37×; target 16.0) |
| wide-N           | 109.2 µs | 93.5–94.6 µs (SOL 65.5)                               |
| prefill^T        | 66.1 µs  | 22.3 µs                                               |
| prefill aligned  | 67.3 µs  | 22.6 µs                                               |
| decode 1024²     | 11.9 µs  | 7.7 µs                                                |
| decode 3072×1024 | 32.3 µs  | 21.7 µs                                               |

Guard set unchanged (small shapes are gated off; multi-wave and fp32 long-K are absent by structure). Golden
`ta=False` slice 18/18. The bottleneck now is the B DRAM stream alone: decode equals its B-only floor (17.0 µs with
A's reads stubbed), ~400 GB/s with one 8-tile window in flight per core. Next: L3 (two B windows in flight via read
transaction IDs), L4 (bank stagger, measured −2% decode / −4% wide-N), L5 (part of B on the idle NoC1). These are
Refinement 6's lamps, so they are recorded here rather than landed. The B channel along block-columns is not built:
cores sharing an `n_block` are strided in the row-major assignment, and with the A-aware key every R3 shape has
`num_blocks_m = 1`.

### [x] Refinement 4 — transpose_a (both dtypes)

**Goal**: add `True` to `SUPPORTED["transpose_a"]` for bfloat16 and float32. The reader's A page formula becomes
`bg*a_batch_stride_tiles + k*Mt + m` (per image). The K-pad zero-fill on a transposed A clears **rows** of the
stored tile. bf16: new block operation `transpose_a_window` (op_design.md → Block Operation Realization row R5):
a `matmul_block` `PreKBlockFn` waits `cb_a_stored`, which aliases `cb_a_chunk` (one `CBDescriptor`, two format
descriptors), and transposes the window in place with `transpose_tile` in DEST-sized batches. `PostKBlockFn`
pops `cb_a_stored` only after the multiply popped `cb_a_chunk`; use `InitMode::ShortAfterPreKBlock`. float32:
address arithmetic in the SFPU splat (no data movement).

**Verifier notes**: no inventory skill covers an in-L1 operand transpose inside the matmul hook, so this is
verifier-authored. It comes after Refinement 2 so both engines exist and each gets its transpose once. Keep the
transpose block-expressed: one hook call per K-window, DEST-batched, no per-tile CB handshake. It must compose
with Refinement 3's multicast: the multicast carries **stored** A tiles and each receiver transposes in its own
L1, so do not transpose before sending. Hang risk is the aliased CB's pop ordering (op_design Key Risks, last
row); develop under `--dev`. Ledger: add the `cb_a_stored` row as an alias (0 extra bytes).

**Done when**: all 12 `transpose_a=True` golden `test_op` cells pass (bf16 and float32 × `transpose_b` ∈
{False, True} × three INPUTS), the acceptance `ta1` `test_cells` pass, and the golden run is 30 / 30 with every
loud category at 0. The R3 decode target and the guard set do not regress.

**Outcome**: landed on both engines. The reader and the A-multicast injector land the stored (k, m) tiles at the
logical slot (m, k) (page `img*Mt*Kt + k*Mt + m`) and zero their K padding along the stored rows (NoC zeros only).
bf16: `transpose_a_window` is the `matmul_block` PreKBlockFn over `cb_a_stored` (an alias of `cb_a_chunk`, 0 extra
bytes), transposing in place in `DEST_AUTO_LIMIT` batches; the PostKBlockFn pops after the multiply;
`InitMode::ShortAfterPreKBlock`. float32: swapped address arithmetic in the splat (`AAddr`). Golden `ta=True` 12/12;
acceptance `test_cells` 56/56; `test_aten_mm_transpose_a.py` 86 passed + 2 skipped (garbage 7.0 / NaN K padding on
the stored A^T fails 9/12 with the fill ablated). Accuracy is identical to ta0. Device-ns, ta0 → ta1: decode target
17.1 → 17.1 µs (hidden under the B stream); prefill 4×1 22.2–22.4 → 25.4–25.5 µs (+3 µs, 128 tile transposes per
core at ≈ 23 ns each, about unpack/pack throughput); small guards +3–4%; float32 +6–12% (the strided A reads). ta0
is unchanged (decode 17.1, prefill^T 22.4, guards as in R3). Next lever, not built because it swaps operand roles
through the reader, compute and multicast: for ta1 + tb1, compute C^T = b_stored · a_stored with no input transpose
and transpose only the bm·bn output tiles in the downcast (fp32 `transpose_dest`). For prefill that is 4 transposes
per core instead of 128.

### [x] Refinement 5 — Fill the grid on the under-filled decode shapes (split-K)

**Type**: perf

**Goal**: the prompt's other decode targets, where the output has only `Nt = 32` tiles, so the output split reaches
just 32 cores: (1,1024)@w(1024,1024)^T at 11.8 µs vs 4.1 µs SOL, and (1,3072)@w(1024,3072)^T at 32.4 µs vs
12.3 µs SOL (bf16, `transpose_b=True`, default compute config). Lever: the deferred regime
`bf16_splitk_combine` (op_design.md → Regimes; Dataflow Strategy → "Deferred Tensix-to-Tensix contracts"). The
dependent K axis is split over `Gk` cores (`k_tile_begin` / `k_tile_end` are already per-core runtime args), and
the fp32 partials are combined across cores. At one output tile per block, use a root reduce
(`tensix_all_reduce` in `ttnn/ttnn/operations/examples/master.md`); at `bm*bn ≥ Gk`, reduce-scatter by tile. No
SUPPORTED change.

**Verifier notes**: cross-core combine of a dependent axis, a scheme-change (⭐⭐⭐ T3), so it stands alone. It
changes the fp summation order, so gate it on the precision baseline (`test_aten_mm_precision_baseline.py`)
plus the bf16 golden tolerance. `select_regime` gains a real second bf16 branch, so add the design's
regime-pinned tests: (32,4096)@(4096,32) selects split-K on every grid, (128,1024)@(1024,3072) never does.
Re-solve the per-core L1 budget with the gather CB (≤ 260 KiB on top of 896 KiB worst case; verification
report). It must compose with Refinement 3's multicast (each K-slice group still receives A once).

**Done when**: measured device-ns improves on both shapes (SOL / measured / gap in `changelog.md`), golden is
green, the precision baseline still passes, the regime-pinned tests pass, and there is no regression on the
R3 decode target or the guard set listed in Refinement 3.

**Outcome**: landed `bf16_splitk_combine` as a root combine. Gk = 3 puts both targets on 96 cores instead of 32.
Peers hand their fp32 partial from `cb_partial_acc` straight to the writer (NoC1 write into the root's
`cb_partial_gather` + semaphore); the root packer-L1-accumulates the partials (lossless fp32) and downcasts once. The A
multicast composes per (block-row, K slice).

Device-ns, R4 → R5 (same session):

| Shape                   | R4      | R5           | SOL     | R5 / SOL |
|-------------------------|---------|--------------|---------|----------|
| (1,1024)@w(1024,1024)^T | 7.7 µs  | 7.3–7.4 µs   | 4.1 µs  | 1.8×     |
| (1,3072)@w(1024,3072)^T | 21.7 µs | 17.4–17.9 µs | 12.3 µs | 1.43×    |

Also faster: the (15,1000)@w(50,1000)^T guard (5.7 → 3.6 µs), (32,4096)@(4096,32) (15.7 → 5.2 µs) and
(64,8192)@(8192,512) (84.5 → 46.8 µs). Accuracy is identical to whole-K, the precision baseline passes, the
regime-pinned tests pass, and no supported shape is slower (R3 decode target 17.4 → 17.2 µs, guard set within noise).

What binds now (cumulative ablation): the B DRAM stream, at ≈ 456–470 GB/s (≈ 90% of peak). Decode 1024² also
carries a fixed ~1.1 µs sync floor, ~0.6 µs of store/compute tail and a 1.0 µs combine rendezvous, of which the
write + barrier is ≈ 0.2 µs and the rest is the inherent wait for the slowest peer. Whole-slice K windows
(`K_CHUNK_TILES_MAX` 12/16/32) were flat to worse.

Next: Refinement 6's B-stream lamps (L3 trid double-issue, L4 bank stagger, L5 split reader), which are out of this
heading's scope. A fused fold + downcast on the root is worth ≤ 0.2 µs (inside the noise band), so it was not built.

### [x] Refinement 6 — Co-tune the cheap perf lamps on prefill and decode

**Type**: perf

**Goal**: prefill (128,1024)@w(3072,1024)^T at 65.8 µs vs 12.3 µs weight-SOL. Per the prompt, report whether it is
compute- or DRAM-bound after the multicast lands. Also the decode target after Refinements 3 and 5. Co-tune the
⭐/⭐⭐ levers op_design.md lists as perf lamps, all on knobs that already exist:
- L4 bank stagger for transposed B (`Kt % num_banks == 0` puts every core's first read on one bank; rotate
  each core's issue order within a window; `bank_stagger`).
- L5 split reader (B windows on BRISC; `split_reader`; only if NCRISC is shown issue-bound).
- L1/L3 `K_CHUNK_TILES_MAX` ∈ {16, 32} / one window, and window depth 3 (`double_buffer`, `trid_double_issue`).
- L7 `dst_full_sync_en` 8-tile subblocks (`matmul_output_subblock`).
- L2/L9 output blocking scored on DRAM tiles where DRAM-bound. Re-check after the multicast, which changes the
  cost model.

Catalog: `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

**Verifier notes**: several cheap levers in one phase, sized as ⭐/⭐⭐. Gate each on its own measured
device-ns; drop any that only tie (±2–3% is noise per `perf_rules.txt`). Changes to the default compute config
(e.g. `dst_full_sync_en`) must keep the bf16 tolerance; HiFi2 is already known to miss it.

**Done when**: measured device-ns improves on the prefill shape and does not regress the decode targets, golden
is green, and there is no regression across the guard set listed in Refinement 3. Kept and dropped levers,
with numbers, go in `changelog.md`.

**Outcome**: landed. Prefill (128,1024)@w(3072,1024)^T 22.2 → **20.6 µs** (SOL 12.3). The decode targets are unchanged
(17.1 / 7.4 / 17.5 µs). Guards are flat or faster: multi-wave 540 → 462 µs, prefill-aligned 22.7 → 20.6 µs. Kept:
- `B_CHUNK_DEPTH` 3 (L3): B streams while the A panel is delivered.
- Stored-page B issue order with `transpose_b` (L4): wide-N 93.5 → 86.3 µs.
- DRAM-aware output blocking (L2 / L9): a fitted cost model, compute plus DRAM crossings. (1024)³ 176.6 → 58.7 µs,
  and 1.24–3.1× on six more re-blocked shapes.

Parked as correct live knobs at a no-op default:
- trid ring `READS_IN_FLIGHT` (flat to +3%: the aggregate B stream is at ~460 GB/s);
- `B_BANK_STAGGER` (ties once the page order is on);
- per-window A multicast `A_MCAST_PER_WINDOW` (+8.6 µs on prefill: Counter rounds pay two barriers per rectangle).

Measured out: L5 (NCRISC issues 0.32 µs vs waits 2.95 µs per window, so it is not issue-bound), L7 (full-sync no win,
multi-wave +3%), L1 (16 / 32-tile windows +4–28%).

Prefill is neither DRAM- nor compute-bound now. B (13.6 µs) is hidden: solo −B saves 0.3 µs. The wall is a serial
chain: one injector delivers the 256 KiB A panel to a 2-rectangle 96-core group (≈ 11.7 µs), then compute (5.7 µs,
HiFi4 FPU rate), then the output burst (2.5 µs). Decode is B-DRAM-bound (14 of 17 µs, ~90% of peak).

Next: per-window A delivery without per-round barriers, or several injectors per group. Either lets compute follow
the panel; est. prefill ≈ 19 µs, the B stream plus the tail. Not done here: it needs a new multicast data-ready mode
or topology (a scheme change to R3's channel), not a cheap lamp.

### [~] Refinement 7 — bias: F.linear / addmm with a row bias (both dtypes)

**Goal**: add `True` to `SUPPORTED["bias"]`: `aten_mm(a, b, transpose_a=..., transpose_b=..., bias=bias)` returns
op(A) @ op(B) + bias, where `bias` is a device tensor of A's dtype, TILE, DRAM interleaved, logical shape `(N,)` or
`(1, N)`, added to every row of every batch. The contract (validate, `_check_bias`, the `bias` axis) is in place;
the kernels do not read a bias yet.
- **Why**: torch-tt on ttnn sends nn.Linear with a bias (and addmm) to stock `ttnn.linear` today, because aten_mm has
  no bias. In SDXL's UNet step that is 71 ms of 351 ms of device time (312 Linear-with-bias calls), in its CLIP text
  encoders 16.7 ms; ViT, BGE-M3 (XLM-RoBERTa) and Whisper have the same Linear-with-bias layers.
- **Numerics**: add the bias to the float32 accumulator in DEST after the last K step, before the single pack (one
  rounding of the biased result, as torch's addmm rounds once): never as a separate pass over the packed output,
  and never per K window or per split-K partial (split-K: once, in the combine).
- **Data movement**: the reader loads the bias tiles of a block's N range once per block (a row tile: row 0 of the
  stored tile holds the values; the other rows of a 1-D bias tile are padding and may hold anything) and keeps
  them for every M tile of the block; the broadcast over rows happens in compute (a row-broadcast add into DEST).
- **Engines**: every regime: bf16_out2d_dram / bf16_out2d_mcast, bf16_splitk_combine, fp32_sfpu_rank1 and
  fp32_split_k. The float32 engine adds in its SFPU epilogue at float32 accuracy.
- **Performance conformance**: bias=True costs at most +3% device time over bias=False on the decode target
  `(1,1024) @ w(3072,1024)^T` and on `(4096,640) @ w(640,640)^T` (SDXL's attention projection), bfloat16; and it is
  faster than stock `ttnn.linear(x, w, bias=b)` on that SDXL shape (measure both).

**Done when**: every `bias=True` golden cell passes (both dtypes, both transposes, both alignments, single and
batched B: 24 cells), the `bias=False` cells are unchanged, `supported_fail = 0`, `xpass_drift = 0`; the garbage
K-padding test (`test_aten_mm_garbage_padding.py`) still passes, and an acceptance test with a 1-D bias whose padding
rows hold garbage (finite and NaN) passes; the performance conformance above holds.

**Outcome**: partial. The bias landed on every regime. The perf conformance against stock is unmet on SDXL; that gap
is the base op's schedule, filed as Refinement 7b.

Landed:
- `SUPPORTED["bias"] = [False, True]`, one dispatch.
- Reader: row 0 of the block's bias tiles, read with its first K window.
- bf16: DEST preload (`dest_resident_block`) or the `add_bias_bcast_rows` helper in the downcast.
- float32: `sfpu_add_bcast_row` on the accumulators in DEST before the single pack.
- Only the core that finishes a block adds it: never a split-K / stream-K peer.

Tests:
- Golden bias slice 32/32, which covers all 24 `bias=True` cells and the bias loose case.
- `test_aten_mm_bias.py` 74/74, including garbage (7.0 / NaN) bias padding on every regime and both spellings.
- `test_aten_mm_garbage_padding.py` 128/128.

Accuracy:
- bf16: rel RMS 1.6-1.76e-3, the bias-free level.
- float32: 1.3-1.5e-7.

Bias overhead (device ns, bias=False → bias=True):

| Shape                        | bias=False | bias=True | Delta                            |
|------------------------------|------------|-----------|----------------------------------|
| decode, mean of 5            | 15.76      | 15.53     | −1.5%                            |
| SDXL (4096,640)@w(640,640)^T | 128.1      | 128.3     | +0.2% (stable no-multicast lens) |
| SDXL, default path           | —          | —         | inside its ±10–25% noise         |
| prefill                      | —          | —         | +0.2%                            |
| (1024)^3                     | —          | —         | −2.4%                            |
| float32                      | —          | —         | +1..3%                           |

Not met: SDXL with the bias is 69–76 µs (HiFi2 / HiFi4) against stock `ttnn.linear(x, w, bias=b)` at 56–61 µs.
What binds:
- B is re-read by 22 block-rows: 17.6 of 28 MB of DRAM traffic.
- One A injector per block-row. Its reads queue behind that stream, and its sends straggle up to 84 µs.
- An unoverlapped 5.2 MB output store adds ~16 µs.

Tried and rejected:
- 12×2 blocks: 66–86 µs.
- One injector per panel slice (parked knob `A_MCAST_MULTI_INJECTOR`): 94–127 µs.
- No A multicast: 128 µs.

Next: Refinement 7b.

### [x] Refinement 7b — SDXL tall-M linears: B channel along block-columns (2D multicast) to beat stock ttnn.linear

**Type**: perf

**Goal**: the Refinement 7 conformance left open. SDXL's attention projection `(4096,640) @ w(640,640)^T + bias`
(bf16) must run faster than stock `ttnn.linear(x, w, bias=b)` at the same compute config, at both the default and
HiFi4 + fp32 accumulation. Measured in R7 (110 cores):
- aten_mm: 69–76 µs, swinging ±10–25% run to run.
- Stock: 56–61 µs.
- Floor of the current shape: compute alone is 27 µs (HiFi4, 12×2 blocks).

This is the class of SDXL's UNet linears with a bias (312 calls, 71 of 351 ms). No SUPPORTED change.

**Lever** (scheme change, ⭐⭐⭐): a B channel along block-columns, next to the existing A channel along block-rows.
- Map block (m, n) to core (x = n, y = m) of a grid-aligned sub-grid, so that block-rows and block-columns are single
  multicast rectangles. For SDXL, 12×2 blocks on 10×11 cores.
- Each B column panel (Kt × bn tiles, 80 KiB at 12×2) is read once by its column's injector and multicast into
  resident single-use slots, as the A panel is (Flag channels, no handshake).
- DRAM traffic drops from 28 MB to 11.2 MB. That also stops the A injectors' DRAM reads from queueing behind 110
  B streams; their sends are where the variance and the 84 µs stragglers come from.
- Then overlap the output store, which is +16 µs when unoverlapped. With both panels resident, a core can finish its
  block in M halves, or per sub-block row DEST-resident, and drain finished rows while the rest computes.

**Verifier notes**: compose with the R3 A channel (prefill / decode keep their 1-D groups when the 2D map does not
apply), the R1 K-pad fill (on the B injector's panel), transpose_b (stored-page order), and the R7 bias (the bias stays
a per-block reader load). The L1 budget at 12×2 is A 480 KiB + B 80 KiB + partial 96 KiB + out 48 KiB.

**Done when**: SDXL `(4096,640)@w(640,640)^T` + bias measures below stock `ttnn.linear` at the default and the HiFi4 +
fp32 configs, the golden suite stays green, and there is no regression on the R3 guard set or the decode / prefill
targets.

**Outcome**: landed (regime `bf16_out2d_mcast2d`). SDXL `(4096,640)@w(640,640)^T` + bias is 34.0–34.7 µs at HiFi2 and
39.3–39.4 µs at HiFi4 (the op's default), against stock 58.6–59.5 / 60.3–61.2 µs (56.8–57.1 at stock's own default);
R7 was 68–73 / 72–99 µs. It runs block (m, n) on core (m, n) of the 11×10 grid (12×2 blocks):
- B channel along block-columns (reader, NoC0) next to the A channel (writer, NoC1); injectors on the diagonal.
- The A panel is read by the injector's reader on NoC0 (2 slices ahead), multicast by its writer.
- Both panels resident whole-K; A in subblock-row slices, multiplied chunk by chunk with the whole K in DEST
  (`panel_rows_block`), so no fp32 block accumulator.

The same map now also covers SDXL's `(1024,1280)@w(1280,1280)^T` (90 → 39 µs HiFi2, stock 72),
`(4096,640)@w(2560,640)^T` (345 → 100 µs HiFi2, 375 → 129 HiFi4, stock 172 / 198) and `(1024)^3` (49 → 28 µs). Decode,
prefill, float32 and the R3 guard set are unchanged.

What binds now: at HiFi2 the A delivery (11 injectors at ~30 GB/s each, last slice ~18.5 µs) and the output store after
it; at HiFi4 B's arrival (~5.6 µs) plus compute (26.6 µs, 55 ns per tile product, ~4 µs over the FPU rate in chunk
inits, packs and the bias pass).

Next, and why not here:
- Overlap the store with the A delivery without the two competing for DRAM (an early drain measured +4.7 µs), e.g. by
  storing only after the core's own A slice has been sent.
- Spread the A reads over more cores on NoC0. One injector per slice was slower on NoC1 and was not rebuilt on the
  reader.
- `(4096,2560)@w(640,2560)^T` (K = 2560, 406 / 435 µs vs stock 216 / 227) needs K-streamed panels with a per-window
  handshake: a whole-K A panel is 1.9 MiB. That is a different scheme.

### [x] Refinement 7c — Tall-M linears whose panels do not fit L1: K-streamed panels and M blocks in the 2D map

**Type**: perf

**Goal**: carry R7b's 2D multicast map (`bf16_out2d_mcast2d`) to the large linears whose whole-K panels do not fit
L1, so that aten_mm beats stock `ttnn.linear` there too. The torch backend sends every bfloat16 product with more than
255 rows (tile-padded, batch fused) to stock today, because aten_mm loses there by 1.4–4×. Measured with a row bias,
bf16, HiFi3 + fp32 accumulation (the backend's config), device kernel time, 110 cores; stock with the backend's 2D
multicast program where it takes one (poc_runs/mm_bias/hifi3_v2.json), aten_mm against stock:
- SDXL UNet 64×64 proj `(8192,640)@w(640,640)^T`: 144 vs 96 µs.
- SDXL 64×64 GEGLU `(8192,640)@w(5120,640)^T`: 1246 vs 684 µs.
- SDXL 64×64 FF out `(8192,2560)@w(640,2560)^T`: 609 vs 293 µs.
- SDXL 32×32 GEGLU `(2048,1280)@w(10240,1280)^T`: 1137 vs 626 µs.
- SDXL 32×32 FF out `(2048,5120)@w(1280,5120)^T`: 814 vs 202 µs.
- SDXL VAE attention `(16384,512)@w(512,512)^T`: 244 vs 183 µs.
- BGE-M3 proj `(4096,1024)@w(1024,1024)^T`: 227 vs 95 µs; FFN up `(4096,1024)@w(4096,1024)^T`: 786 vs 358 µs; FFN
  down `(4096,4096)@w(1024,4096)^T`: 743 vs 247 µs.

The SDXL rows are a 1024×1024 image's UNet at batch 2 (classifier-free guidance): its 64×64 level is 8192 rows. Wins to
keep (R7b): `(4096,640)@w(640,640)^T` 36 vs 51 µs, `(4096,640)@w(2560,640)^T` 107 vs 169, `(2048,1280)@w(1280,1280)^T`
65 vs 71. No SUPPORTED change.

**Lever** (scheme change): R7b's map with panels that stream instead of staying resident.
- K-streamed panels: the A and B channels carry K in windows (a few tiles of K each) with a per-window handshake, and
  the output block accumulates across the windows. R7b's outcome named this for K = 2560 (a whole-K A panel is
  1.9 MiB there).
- M blocks per core: when a core's rows do not fit, the core loops over several M blocks. B's panel is reused across
  them where it fits; A is streamed again for each.
- Block sizes per shape from the L1 ledger (`l1_ledger.md`), as R7b did.

**Verifier notes**: compose with R7b's 2D map (keep it where whole-K panels fit), R3's A channel and the 1-D groups
(prefill / decode), R1's K-pad fill, transpose_b, and R7's bias (a per-block reader load). One native dispatch.

**Done when**: aten_mm with the bias measures below stock on the three SDXL 64×64 rows, the SDXL VAE row and BGE-M3's
proj at the backend's config (HiFi3 + fp32 accumulation); the other rows improve; the golden suite stays green; and
there is no regression on R7b's targets, the decode / prefill targets or the R3 guard set.

**Outcome**: met. Device µs, bf16 + bias, HiFi3 + fp32 accumulation, before → after (stock):
- SDXL 64×64 proj 144 → 58–62 (95), GEGLU 1223 → 357 (683), FF out 607 → 185 (293).
- SDXL VAE 243 → 84–101 (183), BGE-M3 proj 227 → 65 (94).
- Other rows: SDXL 32×32 GEGLU 1153 → 341 (624), FF out 814 → 171 (201); BGE-M3 FFN up 775 → 247 (357), down
  750 → 227 (245); ViT MLP up 261 → 97 (126), down 297 → 111 (102); Whisper fc1 525 → 159 (203), fc2 624 → 150 (147).
- R7b's targets, decode / prefill and the R3 guard set keep identical descriptors.

Two new streamed 2D maps with handshake rings on the reader:
- Streamed rows: B resident, A row slices of whole K, the core's rows an M stream.
- K-streamed panels: A and B in K windows through rings, with S blocks per core on wide N.

What binds now: the stages are balanced, not overhead. On SDXL 64×64 GEGLU, stubbing compute, store, reads or
multicast alone saves 3–10%; stubbing all of them saves 90%. The K-streamed shapes run at 91–97% of the busiest core's
compute, the streamed rows at 70–93%.

Still behind stock: ViT MLP down (80 cores is the most a 2D grid gets from N = 24 tiles) and Whisper fc2 (2%). Two
shapes outside the target list are also behind: (1024)³ on R7b's map (33 vs 29) and (256,2048)@w(2048,2048)^T (56 vs
38: a 768 KiB resident B panel before the first product; the K-streamed map gives 50).

Next, not done here:
- A B panel that streams while the rows start (column-sliced B, or K-streamed B with row slices): it removes the
  resident-B startup on the large-B row shapes.
- The bias added in DEST by the matmul's PostCompute, instead of the fp32 chunk + `add_bias_bcast_rows` pass.
- Pacing the output stores on the no-bias path: SDXL 64×64 GEGLU without a bias runs 384–433 µs depending on the
  output ring, because the direct bf16 pack lets the stores burst against the A delivery.
These are compute-path and pacing changes outside this refinement's dataflow scope.
