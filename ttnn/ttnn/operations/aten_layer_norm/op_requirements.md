# Operation Requirements: aten_layer_norm

## Definition
- **Formula**: over each group of the last `k = len(normalized_shape)` dims of `x` (`N` elements):
  `mean = sum(x) / N`, `var = sum((x - mean)^2) / N` (biased), `rstd = 1 / sqrt(var + eps)`,
  `out = (x - mean) * rstd * weight + bias` (weight / bias optional, shape `normalized_shape`).
- **PyTorch Reference**: `torch.native_layer_norm(x, normalized_shape, weight, bias, eps)` on the CPU in float64 over
  the inputs' values; out rounded to x's dtype, mean / rstd to float32
  (`eval/golden_tests/aten_layer_norm/helpers.py::pytorch_aten_layer_norm`).
- **Import Path**: `from ttnn.operations.aten_layer_norm import aten_layer_norm`
- **Function Signature**: `aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True,
  memory_config=None) -> (out, mean, rstd)`. Frozen: no `compute_kernel_config` (the precision is fixed by the bar).
  - `out`: x's shape and dtype, TILE, `memory_config` placement (DRAM interleaved by default), zeros in its tile padding.
  - `mean`, `rstd`: shape `x.shape[:-k] + (1,) * k`, **float32 for both x dtypes** (torch's GPU / meta semantics; the
    CPU returns x's dtype), TILE, zeros in their tile padding. `stats=False` returns `(out, None, None)` (torch's
    `layer_norm`: inference callers that drop mean and rstd) and must not pay for them.
  - `ValueError` (never NotImplementedError: torch-tt on ttnn reads that as "fall back") for malformed calls:
    normalized_shape not x's trailing dims / empty / zero-size, weight or bias of another shape, dtype or layout, not
    on x's device, a non-real eps, a non-bool stats, a sharded x or memory_config (`aten_layer_norm.py::_check_call`).
- **The bar** (`helpers.py`, checked on the CPU against float32 algorithms and wrong models; see its docstring):
  out float32 x: per element `|out - ref| <= 1e-5 + 1.3e-6 |ref|` (torch-tt's float32 row); out bfloat16 x: within
  one bfloat16 ULP (`rtol 2^-7`, atol 1e-5) **and at least 99% of elements exactly the float32 result rounded once**;
  mean / rstd: `1e-5 + 1.3e-6 |ref|`; out PCC >= 0.9999; zeros in every output's tile padding (inputs carry NaN there).
- **Accuracy bar since 2026-12-04** (the user's policy; supersedes "The bar" above and every exactness statement in
  this file, completed sections included): the tt-ops-gen pipeline defaults, as `helpers.py` now gates them
  (`eval/metrics.py` `default_tolerance(dtype, fp32_dest_acc_en=True)`, as `check_output` does): out bfloat16 PCC
  ≥ 0.995 / relative RMS ≤ 0.04, out float32 PCC ≥ 0.999 / relative RMS ≤ 0.01; mean / rstd at the float32 row (RMS
  of their per-row relative error ≤ 0.01). No one-ULP / rounded-once / exact-share gate: bfloat16 with HiFi2 and fp32
  DEST is the standard, float32 may use the matrix unit with fp32 accumulation (TF32-grade operands pass), and no
  vector-unit path is to be built just for exactness. Still required: the contract (shapes, dtypes, layouts; mean /
  rstd float32 of torch's shape), zeros in every output's tile padding, NaN input padding never in an output, one
  program per call. Hardware limits (subnormals flushed, a bfloat16 NaN / -0.0 through the packer) are not misses.
- **Users** (torch-tt on ttnn's `native_layer_norm`, `torch_tt_ttnn/_ops_reduce.py`, today a float32 composition of
  about 8 ttnn ops): SDXL UNet transformer blocks `(2, 4096, 640)` and `(2, 1024, 1280)` bfloat16, CLIP-L / CLIP-G
  text encoders `(2, 77, 768)` / `(2, 77, 1280)`, the cross-attention context `(2, 77, 2048)`; eps 1e-5, weight + bias.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases (golden suite and
> `tests/ttnn/unit_tests/operations/aten_layer_norm/`).
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **SUPPORTED is a rectangle**: every new axis value must work with every value already supported, not only on the golden cells that name it. `tests/ttnn/unit_tests/operations/aten_layer_norm/test_aten_layer_norm.py::test_cell` runs small shapes over every TARGET value and enforces it (a supported cell must pass the golden check, an unsupported one must raise NotImplementedError).
> **One program per call**: exactly one `ttnn.generic_op` dispatch per call (out, mean and rstd from the same program); no ttnn op from Python besides allocating the outputs.
> **The bar is the semantics, not a tolerance to tune**: never loosen `helpers.py`, never add an EXCLUSION or tagger to hide a precision miss. The golden suite is not to be modified.

**Gap coverage (`TARGET − SUPPORTED` → refinement).** `INVALID` is empty; every TARGET value is assigned.

| Axis | Missing values | Refinement | Golden / numerics cells it turns on |
|------|----------------|------------|-------------------------------------|
| `dtype` | bfloat16 | 1 | 6 golden |
| `stats` | True | 2 | 4 golden + 3 numerics |
| `alignment` | w_non_aligned, h_non_aligned | 3 | 7 golden |
| `dtype` | float32 | 4 | 4 golden + 2 numerics |
| `norm_dims` | last_two, beyond_two | 5 | 4 golden |
| `layout`, `affine` | — (TARGET = SUPPORTED already) | — | — |

30 `xfail_expected` cells at Phase 0 = 6 + 7 + 7 + 6 + 4. Perf: Refinement 6, then one trailing perf tournament.

### [x] Phase 0 — Adopted engine: tt-op-lib's gen_layer_norm behind the ATen entry

- **Source**: tt-op-lib `ops/gen_layer_norm/op` (github.com/kgrujcic-tt/tt-op-lib, last changed at 977269ef; generated
  on tt-metal 2ce5e2644d9 over the pin b5df3ad3989): a ttnn.layer_norm-compatible op over the **last dim**, 20
  refinements deep (regimes `row_resident` and `width_split_combine`, affine broadcast by multicast, read waves; see
  `op_design.md`, `l1_ledger.md`). Files kept under their names: `gen_layer_norm.py` (its entry, an internal gate with
  its own registry — the op's registry is `aten_layer_norm.py`), `gen_layer_norm_program_descriptor.py`, `kernels/`.
- **Shim for base 933469be** (op-local, nothing outside the op directory changed): `kernels/adopt_compat_compute.hpp`
  / `adopt_compat_dataflow.hpp` forward the newer kernel_lib DataflowBuffer overloads and VectorMode SFPU forms to the
  base's id-only helpers (9 call sites); `gen_layer_norm_compute.cpp` passes `cb_row_sum` to `ckl::Accumulate` (the
  float32 partial-width path; it did not compile without it); `gen_layer_norm.py` tolerates the base's missing
  `ttnn.LayerNorm*ProgramConfig`. Kernels otherwise byte-identical to tt-op-lib.
- **Entry**: `aten_layer_norm.py` validates (`_check_call`, then SUPPORTED) and calls the engine's `gen_layer_norm`
  for out (HiFi4, fp32 DEST). The engine has no mean / rstd outputs.
- **SUPPORTED**: dtype `[]` (nothing passes the bar), layout [TILE], affine all four, stats [False], norm_dims [last],
  alignment [tile_aligned]. Every call is refused; the non-dtype values are Refinement 1's rectangle.
- **Probe** (SUPPORTED widened, golden suite on chip 6; numbers per row from a no-affine run fitted to torch):
  - bfloat16: 19-27% of out elements are not the float32 result rounded once; 0.02-5.6% are beyond one ULP + 1e-5,
    up to 988x the bound, at outputs near 0 (x_hat * w and b cancel). Even torch-tt's own bfloat16 tolerance (rtol
    1.6e-2, atol 1e-5) misses 2.0-2.4% of the elements of the SDXL / CLIP shapes (up to 720x). Cause: the statistics
    pass through the matrix unit's 19-bit source registers: per row rstd up to 2.7e-3 relative off and the mean up to
    1.6e-3 sigma.
  - float32: out 1.2-2.1e-2 off on randn rows (344x the bound on 8-sigma offset rows); rstd up to 1.1e-3 relative off.
  - Tile padding of out is not zero (finite values for bfloat16, NaN in part of the float32 (3, 5) padding).
  - float32 engine defects (unsupported cells, Refinement 4's): rows whose W is not a multiple of 32 and spans more
    than one tile have a row-mean error up to 0.066 sigma (relative RMS 0.017-0.028 on (4, 50), (2, 64, 100),
    (1, 17, 33); this path called a newer `ckl::Accumulate` overload and did not compile before the shim); rows of one
    partial tile with NaN in x's padding ((3, 5)) come out all inf / NaN in 8 of 20 repeated identical calls (a race;
    float32 with zero padding: 0 of 120 calls, bfloat16 with NaN or zero padding: 0 of 240).
  - What works: every affine form, any rank (rank 1 included), W and H padding masked out of the sums, NaN padding
    in x / weight / bias does not reach the logical output.
- **Golden baseline**: 0 / 30 pass; 30 `xfail_expected`; `eval.verify_supported` clean (0 supported_fail, 0
  xpass_drift, 0 xfail_wrong_mode). Unit tests 29 pass, 1 skip (program cache: no supported cell).
- **Perf baseline** (engine, out only, bfloat16 weight + bias, eps 1e-5; device kernel time, realtime profiler,
  median of 7; Blackhole p150b, 11x10 grid; DRAM floor = bytes in + out at 512-446 GB/s):

  | Shape | dtype | Engine | Cores | ttnn.clone(x) | Floor (+ mean/rstd) |
  |-------|-------|-------:|------:|-------------:|-------|
  | (2, 4096, 640) | bf16 | 58.5 us | 110 | 53.3 us | 41.0-47.0 (45.1-51.7) us |
  | (2, 1024, 1280) | bf16 | 36.2 us | 64 | 29.0 us | 20.5-23.5 (21.5-24.7) us |
  | (2, 77, 2048) | bf16 | 27.5 us | 6 | 5.3 us | 3.1-3.5 us |
  | (2, 77, 1280) | bf16 | 18.7 us | 6 | 3.5 us | 1.9-2.2 us |
  | (2, 77, 768) | bf16 | 12.8 us | 6 | 2.3 us | 1.2-1.3 us |
  | (2, 1024, 1280) | f32 | 65.3 us | 64 | 57.8 us | 41.0-47.0 us |

  The 77-token shapes have 6 tile rows, so the engine's `row_resident` split uses 6 cores. Its own logical width
  split (development override `regime=width_split_combine`, `group_size` g cores per tile row) measured:
  (2, 77, 2048) 27.5 -> 13.4 us (g=16, 96 cores), (2, 77, 1280) 18.7 -> 11.4 us (g=10), (2, 77, 768) 12.8 -> 9.9 us
  (g=8); on (2, 1024, 1280) it is slower (39-48 us).

### [x] Refinement 1 — bfloat16 out to the bar: float32-accurate statistics and normalization, rounded once

**Goal**: add `ttnn.bfloat16` to `SUPPORTED["dtype"]`. On the rectangle bfloat16 x TILE x {weight_bias, weight, bias,
none} x stats False x last x tile_aligned, out must be the float32 result rounded once (>= 99% exact, all within one
ULP; mean-of-row and rstd internally float32-accurate). Today 19-27% of elements are not, because the row mean, the
centred values, the variance and rstd enter the matrix unit (srcA / srcB keep 19 bits) as operands.

Cells this turns on (6): `2x4096x640_over640` and `2x1024x1280_over1280` (weight_bias, the SDXL UNet shapes),
`4x128x512_over512` (none), `2x64x1024_over1024` (weight, eps 1e-6), `1x32x4096_over4096` (bias, a 128-tile row),
`1x256x1280_over1280` (rows at 50 + randn); all bfloat16, stats=False.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Scheme change in the compute kernel**, not a tolerance question. A bfloat16 x is exact in srcA / srcB; what loses
  precision is every float32 *intermediate* fed back as a matrix-unit operand: the mean (already split hi / lo for the
  subtract: keep that), the centred value `d` (needed exactly for the square and for `d * rstd`), the variance sum and
  `rstd` (the engine's `normalize_block` / `square_accumulate_block` take `rstd` / `c` as FPU operands, 11 significant
  bits: upstream Refinement 1's own note). Two families of fixes, pick by measurement: (a) the vector unit on
  float32 DEST (UnpackToDestFp32 CBs, SFPU square / multiply / add, `ReduceFp32Mode::Accurate` for the sums), (b)
  exact matrix-unit products by splitting each float32 operand into a 19-bit hi part and a lo part
  (`d * r = d_hi r_hi + d_hi r_lo + d_lo r_hi`), which keeps the fast path. The bar needs about 1e-5 relative
  accuracy before the final rounding; 2^-11 is not enough.
- Round once, at the pack, to nearest even (the packer's float32 -> bfloat16 rounding; never truncate, never a
  bfloat16 intermediate). Weight and bias multiply / add in float32 too (they are bfloat16, exact as operands).
- **Performance bar**: this path is the SDXL hot path (Refinement 6 tunes it). Build it at Phase 0's structure (same
  regime, split, read waves, affine multicast) and record the device-ns of `(2, 4096, 640)` and `(2, 1024, 1280)`
  before / after in the changelog; prefer the variant that keeps the extra work off the hot loop.
- The float32 x path (Refinement 4) and stats (Refinement 2) build on this one: keep the new statistics as float32
  tiles a later phase can also write out.

**Done when**: the 6 cells pass; `test_aten_layer_norm.py` green (its bfloat16 stats=False tile_aligned cells now run);
the device-ns of the two SDXL shapes recorded in the changelog.
**Outcome**: the 6 cells pass (at most 0.083% of elements off the float32 result rounded once; PCC 1.0); the
exact-statistics path (SFPU statistics and normalize, `kernels/gen_layer_norm_exact.hpp`). Device kernel time,
before (Phase 0 statistics) -> after: (2, 4096, 640) 59.5 -> 63.2 us, (2, 1024, 1280) 36.3 -> 37.4 us, after four
kept levers (DEST window + packed affine, affine wait behind the statistics, interleaved normalize, 40-page output
ring; changelog.md). Bound now: per-row SFPU math behind the read on the 3-row cores of (2, 4096, 640) and on the
single row per core of (2, 1024, 1280). Not built: rows wider than one core's L1 (weight + bias W > 4544) are refused
(the width split's statistics are not exact).

### [x] Refinement 2 — mean and rstd outputs (stats=True), float32 for a bfloat16 x

**Goal**: add `True` to `SUPPORTED["stats"]`: the same program also writes `mean` and `rstd` as float32 TILE tensors of
shape `x.shape[:-k] + (1,) * k` (row r of x in column 0, element (r % 32, 0) of tile row r // 32 for k = 1), zeros in
their tile padding (columns 1-31 and rows past the logical end). `stats=False` keeps today's program (no stats
buffers, no extra writes): a compile-time switch.

Cells this turns on (7): `2x4096x640_over640` and `2x1024x1280_over1280` stats=True (**the perf focus**: the PoC's
call), `8x32x256_over256` (none), `2x128x2048_over2048` (weight, rows at 50 + randn: mean near 50 to float32
accuracy); numerics `test_constant_rows[...BFLOAT16...]` (var 0: rstd = 1 / sqrt(eps) = 316.2, out = bias),
`test_large_values[...BFLOAT16...]` (1e3 * randn), `test_small_variance[...BFLOAT16...]` (var 1e-6 < eps).

**Verifier notes**:
- Knob-turn on Refinement 1's statistics: the row mean and rstd exist per tile row inside the compute kernel (a
  REDUCE_ROW result is a column-0 tile). Pack them to two new output CBs (float32 format whatever x's dtype) and
  write them from the writer; zero the padding by selection or fill (NaN * 0 is NaN).
- mean / rstd are judged at float32's bar (1e-5 + 1.3e-6 |ref|) for both dtypes: they must be the float32 statistics,
  not values rounded to x's dtype.
- Allocate the two outputs in the entry point (same placement as out); the dispatch stays one `generic_op`.

**Done when**: the 7 cells pass; `stats=False` device-ns unchanged on the two SDXL shapes.
**Outcome**: the 7 cells pass (mean <= 0.001 and rstd <= 0.077 of their bound; zeros in every output's padding); `split_statistics` (SFPU column-0 select inside `row_statistics`' DEST acquisition) packs float32 mean / rstd tiles into `cb_statistics_out`, the writer stores them at each tile-row's first write batch. Device kernel time (median of 3): stats=False unchanged, (2, 4096, 640) 63.3 us / (2, 1024, 1280) 37.1 us (Refinement 1: 63.2 / 37.4); stats=True 65.1 / 37.1 us. The +1.8 us on (2, 4096, 640) is about half the extra 2 MB of stores (64.1 us with them ablated) and half the split + packs on its 3-row cores; Refinement 6's starting point. The widest stats=True exact row with weight + bias is 4480 elements (4544 without stats).

### [x] Refinement 3 — Non-aligned shapes and rank 1: zeros in every output's tile padding

**Goal**: add `"w_non_aligned"` and `"h_non_aligned"` to `SUPPORTED["alignment"]` (bfloat16 x, both stats values,
last dim). The sums already mask the padding (Phase 0 probe); what is missing is zeros in out's padding (today:
nonzero values) and in mean / rstd's padding rows, for rank 1 to 4.

Cells this turns on (7): `2x77x768_over768`, `2x77x1280_over1280` (CLIP-L / CLIP-G), `2x77x2048_over2048` (the
cross-attention context), `64x1000_over1000` (stats=False, rows end 8 columns into a tile), `1x17x33_over33` (bias),
`100_over100` (rank 1: mean / rstd of shape (1,)), `1x2_over2` (torch-tt GPU golden, rows of 2); all bfloat16.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- In-kernel only: no `ttnn.fill_implicit_tile_padding` / `to_layout` or any ttnn op from Python. Zero the padding of
  the last tile row / last tile column in the writer or at the pack, by selection, compile-time off for aligned shapes.
- The golden inputs carry NaN in x's, weight's and bias's padding; the logical output already ignores it — keep it so.

**Done when**: the 7 cells pass; aligned cells show no device-ns regression.
**Outcome**: the 7 cells pass (PCC 1.0, at most 0.0042% of elements not the float32 result rounded once; mean <= 0.003
and rstd <= 0.011 of their bound; zeros in every output's padding). x's padding is dropped by selection in DEST and
every edge tile of out / mean / rstd is zeroed by selection before its pack (`zero_tile_padding`, compile-time off when
aligned). Aligned cells unchanged (median of 3, same-session A/B: (2, 4096, 640) 63.3 -> 64.2 / 65.5 -> 65.4 us,
noise; (2, 1024, 1280) 37.0 -> 37.1 / 37.3 -> 37.3 us). Two latent races fixed on the way: L1 padding stores vs the
unpack, and the reader's transaction-id barrier passing a one-batch row before its data landed (now the plain read
barrier on a row's last batch; Refinement 4's float32 race note matches it). Left: (2, 77, 2048) 42.9 us on 6 cores
(Refinement 6), of which 1.6 us is the H-padding zeroing against its aligned twin.

### [x] Refinement 4 — float32 x at float32 accuracy (~1e-5)

**Goal**: add `ttnn.float32` to `SUPPORTED["dtype"]` across the whole rectangle so far (stats both, every alignment):
out within `1e-5 + 1.3e-6 |ref|` (torch-tt's float32 goldens), mean / rstd likewise.

Cells this turns on (6): `2x1024x1280_over1280` (weight_bias, stats), `2x77x768_over768` (CLIP in float32),
`4x128x512_over512` (none, stats=False, rows at 8 + randn), `3x5_over5` (weight, rows of 5); numerics
`test_constant_rows[...FLOAT32...]`, `test_large_values[...FLOAT32...]`.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- A float32 x is itself truncated as a matrix-unit operand: every use of x (the sum, x - mean) and of the float32
  intermediates must stay exact (UnpackToDestFp32 + vector unit, or the hi / lo split of Refinement 1 extended to x).
  The engine already sums a float32 x on the vector unit (`exact_input`, `ReduceFp32Mode::Accurate`); the losses are
  downstream of the sum.
- 8-sigma offset rows are within float32's own floor (CPU float32 algorithms: 0.14 of the bar); a two-pass centred
  variance is required (E[x^2] - E[x]^2 fails them).
- Two engine defects of the float32 path to fix here (Phase 0 probe): the partial-width row mean (W not a multiple of
  32, more than one tile: up to 0.066 sigma off; the tail tile joins the row sum through `ckl::Accumulate`), and a race
  on rows of one partial tile: with NaN in x's padding, (3, 5) comes out all inf / NaN in 8 of 20 identical calls --
  the reader's padding sanitization (`kernels/gen_layer_norm_padding.hpp`, SANITIZE_PADDING) must complete before
  compute reads the tile. Repeat a call 20 times when checking it.
- The bfloat16 paths must not slow down (compile-time dtype branch).

**Done when**: the 6 cells pass; bfloat16 cells unchanged in device-ns.
**Outcome**: the 6 cells pass (out <= 0.115, mean <= 0.743, rstd <= 0.077 of the float32 bound; PCC 1.0; zeros in
every output's padding) on Refinement 1's exact path: x, weight, bias and the packed affine tiles reach DEST through
unpack-to-DEST (w / b by the unpacker's 32-bit row broadcast), every operation on them on the SFPU at fp32. Both Phase
0 float32 defects are gone (partial-width mean <= 0.003 of its bound; (3, 5) with NaN padding 0 of 20 calls wrong).
bfloat16 unchanged (the same program: (2, 1024, 1280) 37.3 / 37.0 us, (2, 77, 768) 17.2 / 17.4 us). float32
(2, 1024, 1280) 72.0 / 73.7 us (stats False / True; the inaccurate Phase 0 engine 65.3 us): data-movement bound on 64
cores (69.0 / 68.1 us with every SFPU payload stubbed) -- Refinement 6's width split is the lever. Widest exact
float32 row: weight + bias 2272 (stats 2240), one operand 3200, none 8032; wider float32 rows are refused.

### [x] Refinement 5 — normalized_shape over 2 or more dims

**Goal**: add `"last_two"` and `"beyond_two"` to `SUPPORTED["norm_dims"]`: a group is one (H, W) matrix (k = 2) or
several whole matrices (k >= 3) of x; weight / bias have shape normalized_shape (elementwise over the group, not a
broadcast row); mean / rstd have shape `x.shape[:-k] + (1,) * k`, one value per group.

Cells this turns on (4): `2x2x3_over2x3` (bfloat16, bias, eps -0.5: torch-tt GPU golden), `1x2x3_over1x2x3`
(float32, weight, eps 0.5, every dim: GPU golden), `2x4x32x64_over32x64` (bfloat16, weight_bias, aligned),
`2x8x16x16_over8x16x16` (float32, none, k = 3, non-aligned).

**Verifier notes**:
- Scheme change in the reduction: the group spans tile rows (and matrices), so the sum runs over whole tiles in both
  directions with H padding masked inside the group (W padding as for k = 1); the weight / bias reader reads full
  tiles of the (…, H, W) operand instead of one tile row. A group larger than one core's L1 needs a streamed pass or
  a cross-core combine (the engine's `width_split_combine` is the existing combine machinery).
- Reuse Refinement 1's float32-accurate statistics; k = 1 must not slow down (compile-time branch).

**Done when**: the 4 cells pass; every earlier cell and unit test stays green.
**Outcome**: the 4 cells pass (bfloat16: 0% of elements off the float32 result rounded once; float32 out <= 0.019 of
the bound; mean / rstd <= 0.011 of theirs; PCC 1.0; zeros in every output's padding). A group is one contiguous run of
x's tiles, so the exact path takes it where it took a tile-row (`group_geometry`, `Plan.norm_dims`; reader, split and
writer reused): padding rows / columns of every matrix selected out of both sums, the 32 x 32 lanes summed on the SFPU
at fp32 (`tile_sum`), weight / bias whole tiles applied elementwise. k = 1 unchanged (same-session A/B, us:
(2, 4096, 640) 64.5 / 65.7 -> 63.8 / 65.4, (2, 1024, 1280) 37.4 / 37.5 -> 37.3 / 38.0, (2, 77, 768) 17.1 / 17.4 ->
17.2 / 17.4). Left (findings, not follow-ups): a group must fit one core with its weight / bias (bfloat16 166 tiles
with both, float32 83; larger refused); few large groups use few cores ((8, 16, 64, 64): 8 cores, 56 us, normalize
~33 us of it) -- a cross-core split of a group is the lever; stats=True on many small groups is bound by the mean /
rstd stores ((2, 320, 64, 64): 54.1 us, 32.5 with them ablated; k = 1 narrow rows likewise).

### [x] Refinement 6 — Speed up the SDXL calls

**Type**: perf

**Goal**: the perf focus of `feature_spec.LOOSE_CASES` (`# attention: PERF FOCUS`): the PoC's `native_layer_norm`
calls at SDXL's transformer blocks, bfloat16, weight + bias, eps 1e-5, stats=True, DRAM interleaved. After
Refinements 1-5 the math is float32-accurate, which may cost compute; win it back. Targets (device kernel time):
- `(2, 4096, 640)`, golden `2x4096x640_over640` stats=True: **<= 58.5 us** (the adopted engine's out-only time; at
  ttnn.clone's efficiency the bytes with mean / rstd take 58.6 us; floor 45.1-51.7 us).
- `(2, 1024, 1280)`, golden `2x1024x1280_over1280` stats=True: **<= 33 us** (engine 36.2 us on 64 cores, one tile
  row each; clone 29.0 us on 110; floor 21.5-24.7 us).
- `(2, 77, 2048)`, golden `2x77x2048_over2048`: **<= 13.5 us** (engine 27.5 us on 6 cores; its own width split
  measured 13.4 us on 96 cores, Phase 0 table).
- Report, no gate: `(2, 77, 768)`, `(2, 77, 1280)` (engine 12.8 / 18.7 us; split 9.9 / 11.4 us), `(2, 1024, 1280)`
  float32 (engine 65.3 us, clone 57.8 us).

No SUPPORTED change.

**Verifier notes**:
- Classify the bound first (ablation per /perf-measure) on each target before spending a lever. `(2, 4096, 640)` runs
  on all 110 cores (about 2.3 tile rows each): data movement vs the new float32 compute. `(2, 1024, 1280)` has 64
  tile rows: 46 cores idle under the tile-row split. The 77-token shapes have 6 tile rows: only a width split (the
  engine's `width_split_combine` regime, a cross-core combine) fills the grid; its combine rounds bound it near 10 us.
- Levers to weigh (`ttnn/ttnn/operations/examples/master.md`): compute-path cost of the float32 statistics (matrix-unit
  hi / lo products vs vector-unit passes), the width split for few tile rows (and a cheaper combine), read waves /
  `noc_placement` / `bank_stagger` for the large shapes, writing mean / rstd under the out writes.
- In torch-tt's replayed trace a call costs about max(kernel, dispatch), and dispatch grows with the program's cores
  (about 3.3 us on 32 cores, 5-5.6 us on 96-110, measured for aten_typecast): size the grid to the work for the
  77-token shapes.

**Done when**: measured device-ns improves on the three gated shapes, meeting the targets or else recording SOL /
measured / gap in `changelog.md` with the bound classified; golden suite green; no regression across one
representative per kernel path (stats True / False, aligned / non-aligned, bfloat16 / float32, k = 1 / k >= 2).
**Outcome**: (2, 77, 2048) 43.3 -> 12.0 us (target 13.5: met) by the exact width split (a row's width across g =
floor(sqrt(Wt)) cores, slice partials all-gathered by the writers and merged by Chan's update; (2, 77, 768) 17.4 -> 7.2,
(2, 77, 1280) 27.8 -> 8.9, float32 (2, 77, 768) 26.8 -> 9.8). (2, 1024, 1280) 37.4 -> 36.5 (target 33: missed; floor
21.5-24.7, clone 29.0): balanced statistics compute (0.42 us / tile) and output writes. (2, 4096, 640) stats=True 65.2
-> 65.7, unchanged (target 58.5: missed; clone efficiency 58.6): uneven DRAM service by grid row (first tile-row at 5
-> 28 us) under the 3-row cores' math; the reversed core line removes that tail (stats=False 64.6 -> 57.5, kept) but
then the mean / rstd stores cost 8.6 us instead of 1.8 (58.2 with them ablated), so it is path-gated off there. Next,
not done here (each a structural change of its own): a per-member multicast of the affine slices so the split stops
re-reading them (it doubles the large shapes' reads, keeping the split off them) plus a one-row lookahead of the
exchange; and the write congestion of the mean / rstd stores under the reversed line. Parked (measured flat): one-pass
shifted statistics, deferred mean / rstd pop.

### [x] Refinement 7 — Wide rows: the width split under the default tolerances (found after the run, by the by-hand sweep)

**Type**: generality

**Goal**: rows too wide for one core's L1 are refused today (`exact_path_or_refuse`: "no exact-statistics plan for
this call (regime 'width_split_combine' ...)"), because the engine's width split takes its statistics through the
matrix unit, which missed the old exactness bar. The lead's by-hand sweep after the run
(`tests/sweeps/test_aten_layer_norm_sweep.py`, 256 cases) passed 228 and had these 28 refused: rows of 2560 to 65536
elements (80 to 2048 width tiles), bfloat16 and float32, with and without stats. The bar is now the pipeline's
default tolerances (see the note under Definition: bf16 PCC 0.995 / relative RMS 0.04, float32 0.999 / 0.01, the
statistics at 1 % per-group relative RMS). Check whether `width_split_combine` meets it as it is (likely), support
these calls where it does, and fix what does not (for example float32 statistics in the combine).

**Golden cells added**: `(1, 32, 4096)` float32 stats, `(2, 16, 5120)` bfloat16 stats, `(1, 16384)` bfloat16 stats,
`(1, 8, 32768)` bfloat16 stats, `(2, 40000)` float32 out only (`feature_spec.py`).

**Done when**:
- The five cells pass and the whole golden suite stays green.
- The by-hand sweep passes with no refusal left except calls that are truly impossible in L1 (say which, and why).
- No perf regression above 3 % on the SDXL perf cells ((2, 4096, 640), (2, 1024, 1280), (2, 77, 2048)).
**Outcome**: the five cells pass (PCC 1.0, out relative RMS <= 4.3e-5, mean / rstd <= 9e-8); the by-hand sweep 256/256
with none refused (was 228 + 28 refused). Not through `width_split_combine` (matrix-unit statistics, no mean / rstd
outputs, no zeroed padding) but through Refinement 6's exact width split, now also taken by rows too wide for one core
with the cheapest group whose slice fits (`exact_split_wide_groups`; groups up to 128, merge weights sized by the
group). Truly impossible in L1 on the 110-core grid: k = 1 rows no group of the whole grid holds a slice of -- bfloat16
with weight + bias wider than 269568 elements, float32 135680 (without affine 946880 / 478720): the gather (2 x
ceil(g / 2) float32 pages) and the slice exceed 1 MB. SDXL cells: plans and whole-row binaries unchanged ((2, 4096,
640) 51.8 / 56.0 -> 51.3 / 57.2 us medians stats False / True, noise on an identical program; (2, 1024, 1280) 29.9 /
30.0 -> 29.8 / 30.5; (2, 77, 2048) 10.5 / 10.4 -> 10.4 / 10.4). Finding, not a follow-up: a wide call's members each
read their own weight / bias slice (3x x's bytes with both, one tile-row per group) -- the affine multicast of
Refinement 6's next steps is the lever for those calls.
