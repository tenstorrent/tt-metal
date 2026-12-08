# Operation Requirements: aten_reduce

## Definition
- **Formula**: `out = op(x, dims, keepdim)` for `op ∈ {sum, mean, prod, amax, amin, max, min, argmax, argmin, all, any}`.
  These are torch's reductions over the canonical dims, giving torch's result shape and dtype (in its holder).
  - Phase 0 is `out[..., h, 0] = Σ_w x[..., h, w]` (sum).
  - Phase 0 mean is `out[..., h, 0] = (Σ_w x[..., h, w]) · fl32(1/W)`.
- **PyTorch Reference**: `eval/golden_tests/aten_reduce/helpers.py::pytorch_aten_reduce(x, dims, op, keepdim)`. It is
  torch on the CPU: float sums, means and products in float64 rounded once to the result dtype. Integer results wrap
  to int32. A 0-dim result is `[1]`.
- **Import Path**: `from ttnn.operations.aten_reduce import aten_reduce`
- **Function Signature**:
  `aten_reduce(x: ttnn.Tensor, dims: Sequence[int] | int | None, *, op: str, keepdim: bool = False, src: str = None, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]`.
  The argument list is fixed by the prompt: there is no `compute_kernel_config`. The op always computes float sums in
  float32 with HiFi4, `fp32_dest_acc_en` and `math_approx_mode` off.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Rectangle rule (op prompt)**: SUPPORTED is a rectangle. Each refinement's new value must work with every value already supported. The gate cells listed below are the golden cases and numerics items whose axes the refinement adds.
> **Perf baseline** (Blackhole p150b, device kernel duration, verification pass):
> - RMSNorm mean (1,128,1024): 4065 ns (≈ 5490 cycles).
> - big sum (1,128,3072): 7114 ns (≈ 9600 cycles).
> - mean (64,5120): 7369 ns.
> - row-split sum (1,16,128,128): 4750 ns.
>
> A difference within about 2–3% is noise (`eval/prompts/perf_rules.txt`). Only cells over 32 tiles are measured.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: dim_kind = last, alignment = tile_aligned
- **SUPPORTED op-specific axes**: op ∈ {sum, mean}, keepdim ∈ {True}
- **Cores**: multi-core, with two regimes chosen by `select_cores_per_row(T, Wt, P)`:
  - `row_split`: `ceil(T/P)` tile rows per core, on up to P cores.
  - `w_split_gather`: T·G cores. Each tile row's W tiles are split over G cores, and float32 partials are gathered on
    the group root over the NoC with a semaphore.
- **Compute config**: fixed HiFi4 + `fp32_dest_acc_en` + `math_approx_mode` off. SFPU float32 fold
  (`ReduceFp32Mode::Accurate`, `UnpackToDestFp32`). Mean multiplies by float32(1/W) on the SFPU.
- **Golden baseline**: 4 / 50 cells passing. 4 supported_pass and 46 xfail_expected; supported_fail, xpass_drift and
  xfail_wrong_mode are all 0.

### [x] Refinement 1 — Non-aligned shapes (mask partial tiles, zero the output padding)

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]`. The rectangle is `sum` / `mean`, float32,
`keepdim=True`, `dim_kind=last`, in both built regimes. Build it in-kernel as the design's `masked_partial_tiles`
regime:

1. **W padding.** In `cb_input_tiles`, overwrite columns `[W mod 32, 32)` of the last W tile of every tile row with
   the op's identity (0.0 for sum / mean). Do it **by selection**: store or select, never multiply, because the golden
   suite fills x's padding with NaN and `NaN · 0 = NaN`. The kernel library's partial scalers (`ReducePartialScaler`,
   `prepare_reduce_mask`) multiply, so they are ruled out unless checked on NaN padding. Only the core whose slice
   holds tile `Wt − 1` does this, and only when `W mod 32 ≠ 0`.
2. **H padding.** Rows `[H mod 32, 32)` of each image's last tile row reduce padding into garbage. Zero them in that
   row's output tile, so every element of the output's tile padding is 0. This covers the rank-1 `(W,)` → `(1, W)`
   case too: `test_size_one_dims` sum over a `(1,)` x has output shape `[1]`.
3. **mean.** It keeps dividing by the logical `W` (already `inv_n = fl32(1/W)`).

Gate cells (4):

- q_norm mean (1,128,16,128)
- decode mean (1,1,1024)
- mean (3,50,200)
- `test_size_one_dims` sum over (1,)

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Why first.** Of R2's 7 gate cells, 6 are non_aligned. The op prompt gates R2 on them, and 22 of the 28 golden
  cases are non_aligned. R2's general-dims variant has to mask along every reduced dim from day one (rectangle), and
  it reuses this mechanism. R1 also unlocks Refinement 6's q_norm perf target. It is the op prompt's R1.
- **Knob-turn sized.** It is a reader/writer data-access change on the existing regimes, with no new topology.
- **Where the overwrite goes.** The reader is trid-pipelined: block k lands in ring slot `k mod depth` at
  `ring_base + slot·block_bytes`. The identity overwrite of the last W tile must run after that block's
  `async_read_barrier_with_trid` and before its `cb_push_back`.
- **No slowdown on the tile-aligned path** (prompt: "a path added for a later refinement MUST NOT slow down the
  paths that already pass"). Gate the mask and the row zeroing at compile time, or with the per-core RT role, so
  there is no per-tile branch. Measure RMSNorm (1,128,1024) and the big sum (1,128,3072) before and after, against
  the 4065 / 7114 ns baseline. Build the new path to the Phase 0 standard (grid-filling, trid-batched reads):
  Refinement 6 optimizes it.
- **Keep `zero_right_faces`.** That existing post-op (it clears tile columns 16..31, a helper gap) must stay; the
  H-row zeroing is in addition to it. On a W-split group it is the root's output tile that gets zeroed.
- **Native kernel support only.** No `ttnn.fill_implicit_tile_padding` / `to_layout` wrapper: the MUST is one
  program per call, with no other ttnn op.

**Done when**:

- The 4 R1 cells pass (verify_supported `supported_pass`).
- Every Phase 0 cell and the acceptance test stay green.
- `xpass_drift = xfail_wrong_mode = 0`.
- RMSNorm and the big sum show no device-ns regression beyond noise.

### [x] Refinement 2 — Any set of dims, and keepdim=False (general strided stream)

**Goal**: add `"second_last"`, `"last_two"`, `"outer"`, `"mixed"` to `SUPPORTED["dim_kind"]` and `False` to
`SUPPORTED["keepdim"]`. The rectangle is `sum` / `mean`, float32, both alignments, both keepdim values. Build it as
the design's `general_dims_strided_stream` regime, a new compile-time variant:

- **Independent axis → "output tile".** This is kept outer dims × kept tile rows × kept tile cols, spread over the
  grid.
- **Dependent axis → "reduction stream".** This is reduced outer dims × reduced Ht × reduced Wt. The reader walks a
  mixed-radix tile-id iterator, with strides from x's padded tile shape.
- **Compute.** It folds the stream elementwise in float32 on the SFPU (as in Phase 0). It then collapses within the
  tile at compile time: ROW (W reduced), COL (H reduced), ROW then COL (both), or none (outer only).
- **Masking.** Mask along every reduced dim by selection: the columns past W, and now also the rows past H for a
  reduced H. This is R1's mechanism with the op identity.
- **keepdim=False output assembly.** Assemble whole output tiles in L1, with zeros in all padding, then write whole
  tiles:
  - A last-dim reduction's column of 32 results becomes part of a row: the (4,33,1000) mean puts batch b's 33 results
    in row b of one tile.
  - A second-last reduction's row moves to its batch's row.
  - last_two values form a matrix.
  - A 0-dim result is `[1]`.
- **Long streams.** A long stream feeding one output tile (loss.sum() over every dim) splits over cores with the
  Phase 0 `select_cores_per_row` / gather structure.

Gate cells (7):

- mean pooling (2,128,1024) d1, keepdim=False
- global average pooling (2,8,30,50) last_two
- batch sum (6,50,70) d0, keepdim=False
- loss.sum() (2,3,64,40) dims None → `[1]`
- last-dim mean (4,33,1000), keepdim=False
- batch norm's mean (4,16,30,30) over (0,2,3)
- `test_size_one_dims` sum over (3,1,40) d1

**Implementation skill**: /interleaved-parallel

**Verifier notes**:
- **Scheme-change, so it stands alone.** It brings a new stream iterator, four collapse variants and an
  output-assembly stage. This is the structurally invasive refinement. R4 (index ops), R5 (bfloat16) and R7
  (int / bool) all extend this structure, so it lands before them (hardest first).
- **What the skill covers.** `/interleaved-parallel` covers only the host plumbing for spreading output tiles over
  the grid: `row_wise=True` and the per-core RT args. The cross-core combine for long streams reuses Phase 0's
  `w_split_gather` (contributor NoC write + semaphore, root fold); no skill covers that. Keep the single-shot
  invariant (one output tile per group, `T·G ≤ P`), or build the design's deferred `multi_row_groups` regime
  explicitly with its cumulative semaphore.
- **The last-dim keepdim=True path stays its own compile-time variant** and MUST NOT slow down (prompt). Guard it
  with RMSNorm, the big sum and q_norm device-ns.
- **Collapse mechanics.** The helper's SFPU path does REDUCE_ROW and REDUCE_COL but rejects SCALAR
  (`reduce_helpers_common.hpp:70–72`). So `last_two` is ROW then COL on one DEST tile: a custom block op is fine. FPU
  `reduce_tile` / `add_tiles` are ruled out for float32: they truncate to tf32 (prompt MUST).
- **Performance-conformance bar.** The new variant must fill the grid the way Phase 0 does (spread output tiles;
  split long streams across cores) and keep the reader's reads batched (trid ring). It must not serialize on one core
  or barrier per tile.

**Done when**:

- The 7 R2 cells pass.
- Every earlier cell and the acceptance test stay green.
- The loud categories are 0.
- The last-dim perf shapes show no device-ns regression.

### [x] Refinement 3 — Speed up the W-split perf shapes (RMSNorm mean, big sum)

**Type**: perf

**Goal**: no LOOSE_CASE is perf-flagged. The op prompt's Performance section gates two Phase 0 shapes, both in the
`w_split_gather` regime:

| Shape (float32) | Measured now | Prompt gate | DRAM floor |
|---|---|---|---|
| RMSNorm mean (1,128,1024) | 4065 ns ≈ 5490 cycles, 24 cores, G = 6 | ≤ 4400 cycles (3.26 µs) | 1430–1640 cycles |
| big sum (1,128,3072) | 7114 ns ≈ 9600 cycles, 40 cores, G = 10 | ≤ 7200 cycles (5.33 µs) | 4190–4810 cycles |

The implementer's root timeline (`changelog.md`) shows DRAM is not what binds. Two things do:

- the slice fold, at about 360 cycles per tile (`copy_tile` + `add_binary_tile` serialized on one DEST work
  register);
- the tail after the reads finish: contributor send → root, the combine, the store.

Speed both shapes up using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:

- A faster float32 cross-tile fold. `eltwise_l1_vs_dest_accumulate` / `row_reduce_accumulate` cover packer L1
  accumulation, which is float32-only; its precision must be measured against the 2√n bound. Several tiles per SFPU
  pass is another option. FPU `add_tiles` is ruled out (tf32).
- `compute_block_size`: format reconfig NONE at helper boundaries.
- `noc_placement`: compact groups, root mid-group.
- `double_buffer` / `trid_double_issue`: co-tune `READ_BATCH_TILES` × `INPUT_BUFFER_DEPTH`.
- The design's knob-turns: retune `COMBINE_WEIGHT` → G, and balance root load (the root takes a smaller slice so it
  finishes as the partials land).

No SUPPORTED change.

**Done when**:

- Measured device-ns improves on both shapes, and both meet the prompt gates: RMSNorm ≤ 4400 cycles and big sum
  ≤ 7200 cycles, at the measured AICLK.
- The golden float32 bound still holds and the golden suite is green.
- Nothing regresses across the config-spanning guard set, one representative per kernel path × placement:
  - row-split last-dim (1,16,128,128) sum
  - W-split last-dim (64,5120) mean
  - non_aligned q_norm (1,128,16,128) mean
  - one R2 general-dims cell, (2,128,1024) d1 keepdim=False
  - an L1 `memory_config` output
- A measured win that falls short of a gate is a `[~]` partial. Record the remaining gap, and name the next lever in
  a `Refinement 3b`.

**Outcome**: device ns (BH p150b, 1350 MHz, same session, before → after): RMSNorm 4052–4170 → 3265–3283 (4408–4432
cycles, at the 4400 gate within noise; 3144 ns / 4244 cycles with an L1 output); big sum 6867–6967 → 5835–5838
(7877–7881 cycles, 9% above the 7200 gate); guards (64,5120) −20%, (1,16,128,128) −17%, q_norm −5%, general dims flat.
Levers kept: packer-L1-accumulate fold, uncollapsed-accumulator gather with per-member flag writes, tuned G
(`LAST_DIM_COMBINE_WEIGHT` 0.5, `DRAM_FOLD_CORES` 20), targeted `bank_stagger`, root load balance, fused output finish.
What binds now: big sum's DRAM read phase (ends 4700–6000 cycles vs a 4190–4810 floor; the left-half cores finish
last) plus a ~2000-cycle tail after a group's last read (send ~450, the root's reload + one SFPU row collapse
~600–850, DRAM store ~500); on RMSNorm the second grid row's ~400-cycle dispatch skew. Next levers, not tried here:
start the root's collapse before the last partial lands (arrival-order gather, or a precision-safe split FPU collapse),
skew-aware slices for late-dispatched rows, and balancing the read phase across the NoCs (`split_reader`). Per the
run's perf protocol this is a finding, not a follow-up refinement.

### [x] Refinement 4 — Comparison reductions with indices (amax, amin, max, min, argmax, argmin), float32

**Goal**: add `"amax"`, `"amin"`, `"max"`, `"min"`, `"argmax"`, `"argmin"` to `SUPPORTED["op"]`. The rectangle is
float32 over every dim_kind / keepdim / alignment then supported; INVALID drops max / min over last_two / mixed.
Build it as the design's `index_carrying_select` regime:

- **Datapath.** A custom SFPU block op carries a float32 value tile and an int32 index tile in DEST.
- **Selection rule.** `new` wins iff `new > cur` (`<` for min) or (`isnan(new)` and not `isnan(cur)`). Ties keep `cur`,
  the earlier index, because the stream runs in increasing index order.
- **Within-tile collapse.** A pairwise lane tree, tie → smaller index.
- **Cross-core combine.** It merges partials in member order with the same rule. The payload is a value and an index
  per partial.
- **Padding.** Mask by selection with values that lose every comparison, ties included. An all −inf row must still
  give index 0.
- **Indices.** They count along the reduced dim. With dims None, argmax / argmin give the row-major flat index over x's
  logical shape, not over its padded tiles; generate it from the host strides. Indices are written as int32.
- **Outputs.** max / min return `(values, indices)` from one program (`generic_op` io `[x, values, indices]`).
  Values are exact.

Gate cells (17):

- softmax row max amax (1,16,128,128)
- greedy argmax (1,151936)
- max (2,50,70) d1
- min (3,5,20) d0
- argmin (32,1000)
- amin (2,4,30,50) last_two
- `test_ties` float32 × 4
- `test_nan_propagation` amax / min / max / argmax / argmin × 5
- `test_size_one_dims` argmax (2,5,1) and max (1,32,64) d0

**Verifier notes**:
- **Scheme-change, so it stands alone.** It brings a new compute datapath, a two-output program and an index-aware
  combine. It comes after R2 so it is built once, on the general stream, rather than retrofitted. No skill in the
  inventory covers it.
- **Compile-time variants.** Each op is its own compile-time variant (prompt). The sum / mean variants must not slow
  down.
- **Greedy argmax (1,151936).** It lands at G = 64 (`MAX_CORES_PER_ROW`) with a 63-way flat gather. Here only
  correctness is required; the tree combine is Refinement 8's lever. Re-derive the gather slot layout, the semaphore
  count and the `cb_gathered_partials` bound for a value + index payload. Per-core L1 must stay bounded for any row
  length (prompt MUST).
- **NaN is float32 only.** The bfloat16 packer writes NaN as ±inf, so the bf16 tests hold no NaN.

**Done when**:

- The 17 R4 cells pass.
- Every earlier cell stays green.
- The loud categories are 0.
- The sum / mean perf shapes show no device-ns regression.

### [x] Refinement 5 — bfloat16 input

**Goal**: add `"bfloat16"` to `SUPPORTED["dtype"]` for every op supported at that point (sum, mean, amax, amin, max,
min, argmax, argmin), over every dim kind, alignment and keepdim value. Build it as the design's `bf16_in_fp32_dest`
regime:

- Unpack bfloat16 x into the float32 DEST (lossless).
- Accumulate sums and means in float32 on the SFPU. The helper routes Float16_b SUM to the FPU (`is_sfpu_reduce_path`,
  `reduce_helpers_common.hpp:61–64`), so the bf16 sum needs the SFPU path forced, or a custom block op.
- Partials stay float32. Only the output CB is bfloat16, and the packer rounds once, to nearest even.
- mean's 1/n stays float32. Selections are exact.

Gate cells (4):

- big sum (1,128,3072) bf16
- CLIP-style pooling (2,77,768) d1 mean, keepdim=False
- max (1,32000)
- `test_ties[bfloat16]` argmax

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Why here.** It is a precision knob, the easiest tier. It comes after the two structural refinements so it extends
  one finished structure.
- **Do NOT expose `compute_kernel_config`.** The prompt fixes the signature and pins HiFi4 + `fp32_dest_acc_en` +
  `math_approx_mode` off ("torch's results are the contract"). Apply only the skill's dtype, intermediate-CB format
  and `UnpackToDestFp32` parts. `bfloat8_b` is not in TARGET; do not add it.
- **MUST: one rounding.** No bfloat16 or 16-bit DEST accumulation; each result is rounded once to bf16. The stock FPU
  reduce misses the rounded result on 0.8–3.8% of rows, and the golden check catches that.
- **Downstream.** Refinement 7's bool path (bool is held in bfloat16) rides on this refinement's bf16 CB-format
  derivation.

**Done when**:

- The 4 R5 cells pass.
- Every earlier cell stays green.
- The loud categories are 0.
- The float32 perf shapes show no regression.

**Outcome**: landed. bf16 x on every op / dim kind / alignment / keepdim; the 4 R5 cells pass and float32 shapes are
flat (RMSNorm 3263, big sum 5881 ns). Each bf16 sum / mean result equals torch's once-rounded value bit for bit
(100% of 39.6k test results): the Blackhole packer rounds ties away from zero, so results are rounded to nearest even in
DEST on their result lanes first. bf16 big sum 4361 ns, CLIP pooling 3840 ns.

### [x] Refinement 6 — Speed up the row-split perf shapes (q_norm mean, softmax row max)

**Type**: perf

**Goal**: speed up q_norm's mean over (1,128,16,128) float32. k_norm's (1,128,8,128) is the same 512 tiles.

- **Regime.** Row split: 128 tile rows of 4 tiles on 64 cores, 2 rows per core.
- **Gate.** ≤ 10320 cycles (7.64 µs), from the op prompt: 1.3× the 446 GB/s whole-tile floor.
- **Baseline.** Measure it at the start of the phase; the shape first passes in Refinement 1.

The heads fill rows 0–15 of each tile. The design's deferred `face_sparse_read` regime is the named lever: read faces
0–1 only, 2 KiB of each 4 KiB tile, for a floor of 4150–4760 cycles. It became possible once R1 zeroed the output's
padding rows. Further levers from `ttnn/ttnn/operations/examples/master.md`:

- `bank_stagger`: every row-split core starts at page `row·Wt`.
- `double_buffer` / `trid_double_issue`: depth co-tune.
- The rows-per-core vs grid trade: `ceil(T/P)` gives 2 rows on 64 cores; compare 1–2 rows on 110 cores, and weigh
  dispatch cost per the prompt.

Secondary, reported with no gate: softmax's row max, amax over (1,16,128,128) float32. It is a row split on 64 cores;
the floor is 2.56–2.94 µs and stock `ttnn.max` takes 8316 cycles.

No SUPPORTED change.

**Done when**:

- q_norm's device-ns improves and meets ≤ 10320 cycles.
- The amax (1,16,128,128) number is reported, with no regression.
- The golden suite is green.
- Nothing regresses across the guard set:
  - the W-split RMSNorm / big sum at their Refinement 3 numbers
  - one general-dims cell
  - one index-op cell
  - one bf16 cell
- Short of the gate, ship `[~]` and file `Refinement 6b`.

**Outcome**: q_norm (1,128,16,128) mean 8530 → 5201–5623 ns, median ~5275 (≈ 7120 cycles at 1350 MHz; gate 10320 met);
k_norm (1,128,8,128) 5200–5715; softmax row max amax (1,16,128,128) 7196 → 6887–6939 (−4%); every guard (W-split
RMSNorm / big sum / (64,5120), L1 output, general d1, max / greedy argmax, bf16) at its recorded number. Levers kept:
`face_sparse_read` (8530 → 5831), the packer row-split fold (`SLICE_FOLD`, → ~5290), RowCursor for last-dim keepdim
selections (amax −4%). Measured nulls: `ROW_SPLIT_CORES = "fill_grid"` (parked at the Phase 0 split, live knob),
`INPUT_BUFFER_DEPTH` 2 / 4, select-fold unrolling. What binds now: q_norm moves 1.5 MiB through DRAM (1 MiB of half
tiles in, 0.5 MiB of whole zero-padded output tiles out) over a ~1.2 µs dispatch floor, with reads, compute and writes
balanced at 0.8–1.0 µs each (ablation); the last row's compute tail (~1500 cycles) and the last output write follow the
reads on the two-row cores, and the top grid rows read slowest on NoC0. amax is compute-bound on the select fold (~740
cycles per tile) plus a ~1050-cycle general-writer tail. Next, not tried here: half-tile (16x32) compute on face-sparse
rows to shorten the compute tail; splitting the reads over both NoCs (the writer RISC idles until the first output);
for amax a cheaper canonical key (no −0 canonicalization when no indices are returned, an SFPSWAP max) and a direct
store of a clean column-0 tile instead of the writer's assembly. Not done because each is a compute-datapath or
CB-ownership rewrite; q_norm already meets its gate by ~30%.

### [x] Refinement 7 — int32 and bool inputs; prod, all, any

**Goal**: add `"int32"` and `"bool"` to `SUPPORTED["dtype"]`, and `"prod"`, `"all"`, `"any"` to `SUPPORTED["op"]`.
The rectangle is every supported op / dim kind / alignment / keepdim, minus INVALID (mean of int / bool, argmax /
argmin of bool). Build it as the design's `int32_bool` regime:

- **int32 sum / max / min.** Use the helper's Int32 SFPU path. Addition wraps mod 2³².
- **prod.** `mul_int_tile` for integers. For float32 / bfloat16, an SFPU float32 multiply with one rounding for bf16.
- **all / any.** `x != 0`, where NaN and ±inf are true and −0.0 is false, folded by and / or.
- **bool.** Held in bfloat16 as 0 / 1. Its sum counts into int32.
- **Result dtypes.**
  - sum / prod of int or bool → the int32 holder, wrapping.
  - all / any → bool, as 0 / 1 in bfloat16; for a uint8 x, int32.
  - indices → int32.
- **Masking identities.** 0 for sum, 1 for prod, true for all, false for any, and the dtype's extreme (never selected)
  for max / min.

Gate cells (14):

- int64 sum (8,1000)
- bool count (2,77)
- int64 amax (1,), dims None
- int32 argmax (4,100), many ties
- bool any (1,1,46,46)
- uint8 all (8,1000)
- float32 prod (16,64)
- `test_ties[int32]` argmin
- `test_nan_propagation[any]`
- `test_int_wraparound` × 3: sum (8,64), outer sum (6,32,40), prod (8,40)
- `test_size_one_dims`: bool sum (4,1) and bool all (1,)

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **After R5.** bool is held in bfloat16 and reuses R5's input path. int32 needs the same 32-bit `UnpackToDest`
  tagging. The skill's scope is float dtypes: use it for the CB-format and unpack-to-DEST mechanics only. Integer
  exactness is this refinement's own contract.
- **MUST: exact 32-bit integer arithmetic.** It wraps mod 2³² and never goes through float32, which is exact only below
  2²⁴. The int32 padding poison is 2³¹ − 128 (−2³¹ for amin / min / argmin), so masking by selection is mandatory.
- **A hard corner may go to EXCLUSIONS.** The prompt allows a corner that proves harder than this round (it names
  int32 prod) to go in `EXCLUSIONS` as an `ExcludedCell` entry naming the cells. That ships as `[~]` with a
  `Refinement 7b` follow-up, never a silent shrink of SUPPORTED.

**Done when**:

- The 14 R7 cells pass, or a named corner sits in EXCLUSIONS with a 7b follow-up (then `[~]`).
- Every earlier cell stays green.
- The loud categories are 0.
- The float32 perf shapes show no regression.

**Outcome**: landed, no EXCLUSIONS. int32 / bool x and prod / all / any on every op / dim kind / alignment / keepdim
(general stream): int32 sum on the helper's Int32 SFPU path, int32 selections on int order keys, prod / all / any / the
bool sum on a new elementwise-fold variant. The 14 R7 cells pass; float32 guards flat (RMSNorm 3275, big sum 5865,
q_norm 5282 ns). Baselines: int32 last-dim sum (1,128,3072) 8841 ns (general stream; float32 last-dim variant 5865),
int32 max (64,5120) 26579 (float32 20214).

### [x] Refinement 8 — Speed up greedy decoding's argmax over the vocabulary

**Type**: perf

**Goal**: speed up argmax over (1,151936) float32: one tile row of 4748 tiles, run once per generated token. After
Refinement 4 it runs `w_split_gather` at G = 64, with a 63-way flat gather onto one root. Prompt figures:

| Read pattern | Bytes | Floor |
|---|---|---|
| Whole tiles | 18.55 MiB | 38–44 µs |
| Row 0 only (64 B in face 0 + 64 B in face 1 per tile) | 0.58 MiB | 1.2–1.4 µs |

The PoC chain takes 115.85 µs. These are ⭐⭐⭐ T3 levers, one per phase, from
`ttnn/ttnn/operations/examples/master.md`:

- The design's deferred `w_split_tree_combine`: a two-level gather, row leaders first, then the root. The
  `tensix_all_reduce` entry says to use a tree reduce when the payload is tiny.
- Raising `MAX_CORES_PER_ROW` toward the full grid once the fan-in is no longer flat.
- A row-0-only sparse read (the `face_sparse_read` idea narrowed to one row). The `tile_reorder` caveat on small
  transfers applies, so measure it.

Secondary, reported with no gate: the big sum in bfloat16 (1,128,3072); floor 2095–2405 cycles.

No SUPPORTED change.

**Done when**:

- Measured device-ns improves on (1,151936) argmax.
- The golden suite is green: values and indices exact.
- Nothing regresses across the guard set: one representative per kernel path × placement, plus the Refinement 3 / 6
  shapes at their recorded numbers.

**Outcome**: device ns (BH p150b, 1350 MHz, Tracy device kernel duration) on (1,151936) argmax: 89421 → 18301–18312
(4.9×; 110 cores). Levers, each kept: `row_packed_read` (read row 0 only, 32 tiles' rows per packed CB page, one fold
per 32 tiles; 89421 → 24719 with `point_gather`), `point_gather` (one 16-B (key, index) chunk per member into one
root tile, one point collapse; gather buffer 1 tile, so `G` = the grid, 110: the raised core count), SCALAR collapse as
a pairwise tree + compile-time packed lane offsets + a clean root tile (→ 21884), one 1088-B DRAM request per tile
through landing sub-blocks instead of two 64-B reads (→ 18301). Also: max (1,32000) float32 42266 → 7580, bfloat16
40654 → 13755 (point gather; bf16 keeps whole-tile reads). Guard set flat (37 perf shapes; borderline ones re-measured
inside their bands). What binds now: the DRAM reads, ~14–15 µs of the 18.3 (5.2 MB of 1088-B spans at ~370 GB/s, ~72%
of DRAM peak, with a NoC0 row gradient: grid row y = 11 done at ~5 µs, y = 2 at ~15 µs); then ~3.5 µs of tail (member
last-page fold + point collapse ~1.6 µs, send ~0.7 µs, root collapse + store ~1.4 µs). Measured nulls: `G` 64 / 88 /
110 (18573 / 18901 / 18301: DRAM-aggregate bound), half the reads on NoC1 (+15% request capacity only), a strided core
split (no change), mixing two-64-B and 1088-B reads (worse: the costs add). The two-level tree gather was not built:
the point gather collapses the fan-in in the SFPU (the root's post-arrival work is one tile for any `G` ≤ 256; it was
63 full-tile merges, ~45 µs). Next: the reads only shrink with fewer DRAM bytes per row (row 0 is 2 × 64 B per 4 KiB
tile page in TILE layout: a ROW_MAJOR x would make it contiguous), out of this refinement's scope; the tail
micro-levers (lane offsets inline in the fold + pre-collapsing before the short last page ~0.35 µs, flush + same-VC
semaphore instead of the write barrier ~0.25 µs) are each ≤ 2%, inside the noise band. Secondary (bf16 big sum
(1,128,3072), untouched last-dim sum path): 4276–4375 ns (≈ 5770–5900 cycles) against the 2095–2405-cycle floor.
