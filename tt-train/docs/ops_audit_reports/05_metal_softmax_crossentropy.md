# AutoDebug — Proactive correctness audit of tt-train custom Metal device ops

**Scope (this run):** `cross_entropy_fw`, `cross_entropy_bw`, `select_target_logit`, `subtract_at_target`,
`softmax`, `softmax_backward` — host op + device operation + program factory + reader/writer/compute kernels.

**Repo:** `/Users/jmalone/work/tt-metal` (branch `jmalone/async-rl`, HEAD `4f221dfb62d`)
**Method:** inspection only. No hardware was used and none is assumed. Every claim below is anchored to
`file:line`. Claims that would need a device run to settle are marked as such and demoted to
*Other Potential Issues*.

---

## 1. Headline findings (severity-ranked)

| # | Sev | Op | Finding | Reachable today? |
|---|-----|----|---------|------------------|
| H1 | **High** | `softmax_backward` | Row count derived from *padded* volume divided by *logical* H and W → out-of-bounds DRAM read **and write**, or silently unwritten output rows | Yes, via the public op API (this op has no production caller yet) |
| H2 | **High** | `softmax_backward` | Row-reduction intermediates (`partial`, `sum_reduce`) are BF16 for BF16 activations, discarding the FP32 DST accumulation — the forward op deliberately keeps these FP32 | **Yes — already failing**, tracked as #41944 (`max_abs_diff = 0.72`) |
| H3 | **Medium** | `softmax` | Streaming (non-L1) path never masks the vocab-padding lanes of the *output*; the L1 path does. Output padding holds `exp(x_pad − max)/Σ` (or NaN) instead of 0 | Wrong bytes: yes, on every `W > ~10 500`, `W % 32 != 0` call. Wrong user-visible result: only via the SDPA-composite matmul at those sizes |
| H4 | **Medium** | `cross_entropy_fw` | The loss tensor's 31 padded columns are written as `−inf` (from `log(0)`) plus uninitialised L1 | Wrong bytes: yes, every call. Wrong result: **no** — every in-tree consumer masks (see adjudication) |
| H5 | **Medium** | test suite | The only test that exercises `ttml::ops::cross_entropy_loss`'s **backward** compares two root-output gradients that `backward()` seeds with `ones_like` — it passes for any backward implementation, including a no-op | Yes — the loss gradient is effectively unverified off N300 |
| H6 | **Low-Med** | `cross_entropy_fw`, `select_target_logit`, `subtract_at_target`, `softmax` | `preallocated_output` is validated for layout/dtype but **not shape** → out-of-bounds DRAM writes | Via the public `ttnn::prim::ttml_*` entry points |
| H7 | **Low-Med** | `select_target_logit`, `subtract_at_target` | `local_V` is never bounds-checked against the tensor width → OOB tile read / silently dropped subtraction | Via the public op API; current callers pass a consistent value |
| H8 | **Low** | `cross_entropy_bw`, `subtract_at_target` | `float_to_bfloat16()` truncates instead of round-to-nearest-even on the target-element read-modify-write | Yes — a systematic ≤1 ULP bias on every target-position gradient |
| H9 | **Low** | 5 of 6 ops | `compute_program_hash` overrides drop memory config / buffer type, while `IsDram` is baked into compile-time `TensorAccessorArgs` | No — every tt-train caller uses DRAM |

Deliberately **not** headlined: the mid-kernel `compute_kernel_hw_startup()` calls in `softmax` /
`cross_entropy_fw` / `cross_entropy_bw`. That is a real, in-tree-acknowledged violation of the API's
documented contract and it correlates with two disabled non-deterministic tests, but I could not
establish a corruption mechanism from the code (both MATH and PACK reset their DST half pointers inside
the same call). It is written up in *Other Potential Issues* §4.1.

---

## 2. Per-operation sections

### 2.1 `softmax_backward`

Files: `tt-train/sources/ttml/metal/ops/softmax_backward/`

**Math verified correct.** The kernel computes `dL/dx = y ⊙ (dy − Σ_j dy_j·y_j)`, which is the analytic
derivative of `y = softmax(x)` along the last dim:
- pass 1 mul-accumulates `y[t]·dy[t]` into FP32 DST across all `Wt` tiles
  (`device/kernels/compute/softmax_backward_kernel.cpp:50-63`), then collapses the 32 column partials
  with one `matmul` against a ones-column tile (`:68-79`);
- pass 2 does `sub_tiles_bcast<COL>(grad, sum, ...)` = `dy − sum` (correct, non-commutative order,
  `:94`) followed by `mul_reuse_dest_tiles<DEST_TO_SRCA>(y, ...)` = `DST · y` (`:101`).
The op consumes the softmax **output** `y`, not the pre-softmax input — confirmed at
`softmax_backward.cpp:13-26`, `device/softmax_backward_device_operation.cpp:73-82`, and in the test at
`tests/ops/softmax_backward_op_test.cpp:120-126`.

The `mul_tiles`-accumulates-into-DST assumption the kernel relies on is real on WH/BH
(`tt_metal/hw/inc/api/compute/eltwise_binary.h:166-168`), and DST is guaranteed zero at each
`tile_regs_acquire()` because `_llk_pack_dest_section_done_` issues `ZEROACC` on the half it just packed
(`tt_metal/third_party/tt_llk/tt_llk_wormhole_b0/llk_lib/llk_pack_common.h:41-49`).

---

#### **H1 (High) — `num_rows` mixes padded volume with logical H and W**

`tt-train/sources/ttml/metal/ops/softmax_backward/device/softmax_backward_program_factory.cpp:137-147`

```cpp
const uint32_t height = softmax_output.logical_shape()[-2];   // 137  LOGICAL
const uint32_t width  = softmax_output.logical_shape()[-1];   // 138  LOGICAL
const uint32_t height_tiles = height / tile_height;           // 142  floor, on the LOGICAL height
width_tiles = tt::div_up(width, tile_width);                  // 143
const uint64_t num_outer_dims =
    softmax_output.physical_volume() / height / width;        // 146  PADDED numerator
num_rows = num_outer_dims * height_tiles;                     // 147
```

`Tensor::physical_volume()` is `padded_shape().volume()` (`ttnn/core/tensor/tensor.cpp:438`), and for
TILE layout the last two dims are rounded up to 32
(`tt_metal/impl/tensor/spec/layout/tensor_layout.cpp:403-404`). So the expression evaluates
`floor(floor(N·C·Hp·Wp / H) / W) · floor(H/32)` instead of `N·C·ceil(H/32)`.

`num_rows` is the tile-row work count handed to all three kernels
(`:211`, `:269-271`); the reader and writer turn it straight into an interleaved page id
(`kernels/dataflow/reader_softmax_backward.cpp:46`, `writer_softmax_backward.cpp:34` →
`metal/common/dataflow_utils.hpp:386` / `:520`). `TensorAccessor` does **not** bounds-check: the
interleaved specialisation inherits `InterleavedAddrGen::get_noc_addr`, which is pure arithmetic
(`tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:291-297`).

**Concrete triggers** (4-D logical shape, TILE, bf16 or fp32, `dim = -1`):

| Shape | code `num_rows` | correct | tiles in tensor | tiles touched | Effect |
|---|---|---|---|---|---|
| `[1,1,32,10]` | **3** | 1 | 1 | 0..2 | reads tiles 1–2 past the end of both inputs; **writes tiles 1–2 past the end of the output buffer** |
| `[16,1,32,450]` | **17** | 16 | 240 | 0..254 | 15 tiles (30 KB) written past the end of the output |
| `[64,1,32,33]` | **124** | 64 | 128 | 0..247 | 120 tiles (≈245 KB) read and written past the end — a ~2× overrun |
| `[1,1,40,64]` | **1** | 2 | 4 | 0..1 | tile-row 1 (logical rows 32–39, *valid data*) never computed; output there is uninitialised DRAM |
| `[1,1,1,64]` (any `H < 32`) | **0** | 1 | 2 | — | `TT_FATAL("SoftmaxBackward: no cores have work")` at `:212` |

The output tensor is freshly allocated with no zero-fill
(`device/softmax_backward_device_operation.cpp:48-52` → `ttnn::create_device_tensor`), so the
under-count cases return stale DRAM as the gradient.

**Closed form for the W-only failure** (H a multiple of 32): the count is correct iff
`NC·(Wp − W) < W`. Every existing padded test satisfies that inequality because it pairs a small
batch with a very wide row — which is exactly why the suite is green today:

| Test (`tests/ops/softmax_backward_op_test.cpp`) | shape | `NC·(Wp−W)` vs `W` |
|---|---|---|
| `padded_non_streaming_type_a` (:260) | `[1,1,128,450]` | 30 < 450 ✓ |
| `padded_non_streaming_type_b` (:261) | `[2,1,256,464]` | 32 < 464 ✓ |
| `padded_streaming_type_b` (:273) | `[7,1,64,9616]` | 112 < 9616 ✓ |

and **every** test in the file uses `h ∈ {32, 64, 128, 256, 2048, 6400}`, i.e. a multiple of 32, so the
`floor(H/32)` truncation never fires.

**Why this is the outlier, not the convention.** All five sibling ops derive the row count from
`padded_shape()` and are correct:
`softmax/device/softmax_program_factory.cpp:134-137`,
`cross_entropy_fw/device/cross_entropy_fw_program_factory.cpp:157-160`,
`cross_entropy_bw/device/cross_entropy_bw_program_factory.cpp:144-147`,
`select_target_logit/device/select_target_logit_program_factory.cpp:94-97`,
`subtract_at_target/device/subtract_at_target_program_factory.cpp:100-103`.
Each of those also asserts `padded_volume % TILE_HW == 0` and `rank == 4`;
`softmax_backward`'s `validate_on_program_cache_miss`
(`device/softmax_backward_device_operation.cpp:16-37`) checks only shape equality, dtype, TILE layout
and `dim` — nothing that rejects any of the triggering shapes.

**Reachability.** `ttml::metal::softmax_backward` currently has no production caller (see §2.1 note
below), so this is reachable through the public op API and the test suite, not through today's
training loop. It is still the most concrete defect found.

**Fix shape:** mirror the siblings —
`height_tiles = padded[-2]/tile_height; num_outer = physical_volume() / (padded[-2] * padded[-1]);`
keeping `logical_shape()[-1]` only for `mask_w`.

---

#### **H2 (High) — reduction intermediates are BF16, discarding the FP32 accumulation**

`tt-train/sources/ttml/metal/ops/softmax_backward/device/softmax_backward_program_factory.cpp:150-151`

```cpp
// y*grad and reduction tiles use the same format as activations (BFLOAT16 or FLOAT32 today).
intermed_data_format = input_data_format;
```

`partial_cb` (`c_15`) and `sum_reduce_cb` (`c_14`) are created with that format (`:230-235`). The kernel
accumulates `Σ y·dy` in FP32 DST (`kernel:50-61`) and then immediately packs it to a **BF16** tile
(`kernel:63`, `pack_and_push(DST_REG_ID, partial_cb_id)`); the matmul collapse packs the row scalar to
BF16 again (`kernel:78`). So the value fed into the cancellation-prone `dy − sum` carries only an
8-bit mantissa, twice rounded.

The forward op does the opposite on purpose: `precise_data_format = tt::DataFormat::Float32` is used for
`cb_exp_sum_before_reduction` / `cb_exp_sum_after_reduction` even with BF16 activations
(`softmax/device/softmax_program_factory.cpp:184`, `:220-234`), with the comment "reduce_tile causes a
loss of precision".

**Evidence this is the live failure, not a theoretical one:** the test suite already skips BF16 for
`many_short_rows` and records `max_abs_diff = 0.72139114141464233`
(`tests/ops/softmax_backward_op_test.cpp:230-237`, tracking tt-metal#41944). The FP32 parameterisation
of the identical shape passes. Trigger: `[1,30,6400,160]`, BF16, `grad ∈ [−10,10]` — 32 column partials
each ≈ the sum of 5 products of magnitude up to 10, rounded to BF16 (ULP ≈ 0.04 near 10), then summed
over 32 columns, then rounded again. Causal chain is coherent with the observed magnitude; classified
**strongly suspected** for the specific 0.72 number, **confirmed** for the deviation itself.

Note that fixing this makes a currently-benign bug live: `fused_sub_mul` calls
`reconfig_data_format_srca(y_cb_id)` (`kernel:98`) before a `DEST_TO_SRCA` reuse op, where the CB tile is
unpacked into **SrcB**, not SrcA (`tt_metal/hw/inc/api/compute/eltwise_binary.h:186-187`). It is a no-op
today only because every CB in the op shares one format.

---

**Verified clean for `softmax_backward`:**
- Padding of the reduction is handled correctly and defensively: the reader zeroes the width-padded
  columns of the last tile of *both* `y` and `dy` after the read barrier
  (`kernels/dataflow/reader_softmax_backward.cpp:73-80`), on both streaming passes, so
  `Σ dy_j·y_j` excludes pad lanes and the padded output lanes become `0·(0−sum) = 0`. This is what makes
  it immune to H3 in `softmax`'s forward output.
- Tail blocks: `read_tiles_by_row` reserves/pushes `tiles_per_block` but DMAs only `current_block_size`;
  the unread slots are explicitly zero-filled (`reader:84-88`), compute processes/pops the full block,
  and the writer writes only `current_block_size` (`writer:38-46`). Consistent across all three kernels.
- Compile-time and runtime arg tables match index-for-index across reader/writer/compute (verified
  against `program_factory.cpp:237-253`, `:265-272`).
- CB capacities ≥ max live tiles for all six CBs; `get_kernel_mode` (`:104-118`) correctly falls back to
  4-tile streaming for vocab-scale rows, so there is no L1 blow-up at `Wt = 1572`.
- `fp32_dest_acc_en = true`, `HiFi4`, `math_approx_mode = false` (`:157-166`); only `DST[0]` is used.
- `override_runtime_arguments` rewrites all three buffer addresses (`:278-293`); nothing variable is
  baked compile-time. This op does *not* override `compute_program_hash`, so it is the one op in scope
  that is **not** exposed to H10.
- `dim` is normalised in `softmax_backward.cpp:19` and restricted to the last dim in two places.
- **Autograd:** there is no autograd node. `ttml::ops::softmax_backward`
  (`tt-train/sources/ttml/ops/softmax_backward_op.cpp:12-19`) returns
  `autograd::create_tensor(result)` with no `set_node`, and has **zero callers** — the SDPA composite
  backward uses `ttnn::moreh_softmax_backward` instead
  (`tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp:197`). So there is no lifetime,
  accumulate-vs-overwrite, or in-place-reuse hazard today, and also no integration coverage.

---

### 2.2 `softmax`

Files: `tt-train/sources/ttml/metal/ops/softmax/`

**Math verified correct.** Standard 3-pass stable softmax over the last dim only: element-wise max
across all `Wt` tiles → `reduce_tile<MAX, REDUCE_ROW>`; `exp(x − max)` with COL-broadcast subtract;
row sum via `matmul_tiles` against a ones-column tile (`reduce_tile` is deliberately commented out for
precision, `device/kernels/compute/softmax_kernel.cpp:346-357`); one `recip_tile` per row in FP32;
COL-broadcast multiply. `dim != rank-1 && dim != -1` is rejected
(`device/softmax_device_operation.cpp:68-71`). Operand order in both subtractions is `x − max` (correct).
`block_size = get_block_size(Wt, 3U)` always divides `Wt`, so no partial tail block exists anywhere.

---

#### **H3 (Medium) — streaming path leaves the output's vocab-padding lanes unmasked**

`tt-train/sources/ttml/metal/ops/softmax/device/kernels/compute/softmax_kernel.cpp:415-439`

The two variants of the final output loop are asymmetric:

- `EVERYTHING_FITS_IN_L1` (`:416-421`) copies from `cb_exp`, whose padded lanes were already zeroed by
  `mask_tile` in `calculate_sum_exp_x` (`:219-229`). Output padding = **0**. ✅
- Streaming `#else` (`:422-435`) recomputes the tile:
  ```cpp
  sub_tiles_bcast<BroadcastType::COL>(cb_input, cb_max_value_after_reduction, input_tile_idx, 0, block_idx);
  exp_tile_init<false>();
  exp_tile</* approx */ false>(block_idx);
  ```
  followed by `mul_binary_tile(block_idx, sum_exp_register, block_idx)` at `:437-438`. **No
  `mask_tile`.** Output columns `[W % 32, 32)` of the last tile hold `exp(x_pad − max)/Σ`.

The kernel's own comment at `:80-82` documents that the input padding may contain NaN; the max path
(`:83-93`) and the sum path (`:224-228`) both defend against it, the output path does not — so
`exp(NaN)` can put NaN into the padded output lanes as well.

**Trigger:** `W % 32 != 0` **and** `Wt` too large for L1. The L1 threshold from
`device/softmax_program_factory.cpp:161-180` is `4096·Wt + 4096·block_size + 32768 ≤ available_L1`, i.e.
`Wt ≲ 325`, `W ≳ 10 500`. The enabled test `SoftmaxTest_Big_Batch` (`tests/ops/softmax_test.cpp:78`,
`W = 128007`, `mask_w = 7`, `Wt = 4001`) hits this path every run; it is invisible because
`core::to_xtensor` strips padding.

**Wrong value:** for a `[1,1,32,128007]` bf16 input built by `from_xtensor` (padding = 0), output
columns 7..31 of tile 4000 contain `exp(0 − max_row)/Σ` instead of 0 — a small but nonzero value in
every row. For an input produced by a preceding device op (padding arbitrary) the value is unbounded
and may be NaN.

**Consumer impact.** `ttml::metal::softmax` has exactly one production caller,
`tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp:181`, where the result is contracted over the
padded `S` axis by `group_shared_matmul(attention_weights, value, ...)` at `:186`. Nonzero padding there
is a genuine wrong-answer path. It is latent today only because that combination needs
`S ≳ 10 500` **and** `S % 32 != 0`. TTNN's tile-padding contract is that padded lanes are zero for
exactly this reason, and the op's own L1 path honours it — the streaming path silently does not.

---

**Other `softmax` findings (lower severity, confirmed by inspection):**

- `softmax_kernel.cpp:277-282` and `:407-410` call `compute_kernel_hw_startup()` mid-kernel, inside an
  open `tile_regs_acquire()` window, once per block of every row — an explicit violation of that API's
  documented contract. Full write-up and adjudication in §4.1.

- `softmax_kernel.cpp:62` — `cb_reserve_back(cb_max_value_before_reduction, onetile)` is **commented
  out** while `pack_tile`/`cb_push_back` at `:107-109` still run. `llk_push_tiles` advances the write
  pointer regardless, so only the free-space wait is lost. Safe today (2 pages, PACK cannot get 2 rows
  ahead of the `cb_pop_front` at `:194`), but the streaming variant at `:115` *does* reserve — the two
  branches disagree.
- `softmax_kernel.cpp:184` calls `reduce_uninit()` **before** the `pack_tile` at `:190`, clearing the
  packer edge mask that `reduce_init` installed to zero columns 1..31. `cb_max_value_after_reduction`
  therefore carries reduce residue in its padded columns. Benign — every consumer reads it through
  `BroadcastType::COL`, which only reads column 0 — but inverted relative to the documented contract.
- **DST budget is exactly saturated, with zero headroom.** `fp32_dest_acc_en = true` +
  `DstSync::SyncHalf` ⇒ 4 DST tiles on WH (`DEST_NUM_TILES_FP16 = 16`, halved for SyncHalf, halved
  again for fp32). Max index used is 3 (`sum_exp_register = block_size` at `:398`,
  `mask_register = block_idx + 1` at `:223`). Raising `get_block_size(Wt, 3U)`
  (`softmax_program_factory.cpp:150`) to 4 would silently write DST index 4.
- `cb_exp` is allocated `num_input_tiles` pages even in the streaming path where the compute kernel
  never touches `c_7` (`softmax_program_factory.cpp:217-218`); `cb_mask`/`cb_max_mask` are allocated
  when `mask_w == 0`. Both are counted in the L1 estimate, so it is self-consistent — just pessimistic.

**Verified clean for `softmax`:** reduction axis; whole-row max subtraction; `mask_w == 0` path (the
define is simply absent, so no all-zero mask is ever applied); `Wt == 1` / `W < 32`; the −inf max-mask
ordering (`mask_tile` first to kill NaN, then add −inf) — and `mask_tile` is a *select*, not a multiply
(`tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_mask.h:21-30`), so `NaN×0`
cannot occur; the sum's pad-lane masking in both variants; the all-ones scaler being harmless for
`PoolType::MAX` (GMPOOL pools SrcA only); matmul operand/reconfig order
(`matmul_init` maps in1→SrcA, so the reversed `reconfig_data_format(cb_mat_mul_reduce, cb_exp_sum_...)`
at `:359` is correct); all compile-time and runtime arg tables index-for-index; CB depths and the
1-vs-3 reader-pass accounting; L1 sizing at vocab scale (`W = 50304` → streaming, ≈69 KB of CBs, no
overflow); `override_runtime_arguments`.

---

### 2.3 `cross_entropy_fw`

Files: `tt-train/sources/ttml/metal/ops/cross_entropy_fw/`

**Math verified correct.** Per position,
`out = −x[target] + max_w(x) + log(Σ_w exp(x − max))` = `logsumexp(x) − x[target]`, reduced over the
last (vocab) axis, with no scaling — `ttml::ops::cross_entropy_loss`
(`tt-train/sources/ttml/ops/losses.cpp:74,82`) applies `moreh_mean` afterwards. Hand-checked on
`W=5, logits=[1,2,3,4,5], target=2`: `−3 + 5 + 0.4519 = 2.4519` = reference. ✅

Out-of-range targets (including the `0xFFFFFFFF` padded-row sentinel) contribute a zero logit rather
than gathering garbage (`device/kernels/dataflow/reader_cross_entropy_fw_interleaved_start_id.cpp:119-126`),
with `num_inner = (Wt−1)·32 + (mask_w == 0 ? 32 : mask_w)` correctly reconstructing the logical width
at `:39`. `cross_entropy_bw`'s writer uses the identical convention (`:67`), so forward and backward
agree.

---

#### **H4 (Medium) — the loss tensor's padded columns are written as `−inf` + uninitialised L1**

Three sources combine into one output tile:

1. `device/kernels/dataflow/reader_cross_entropy_fw_interleaved_start_id.cpp:107-147` writes **only**
   `get_tilized_idx(h, 0)` for `h ∈ [0,32)` — 32 of the 1024 datums of `cb_target_logits`. The other 992
   are stale L1 (uninitialised on the first rows). The sibling `select_target_logit` zero-fills its
   output tile for exactly this reason (`select_target_logit_reader.cpp:53`); this op does not.
2. `device/kernels/compute/cross_entropy_fw_kernel.cpp:334-339`: the matmul row reduce leaves exact
   zeros in columns 1..31, and `log_tile` then maps them to `−inf`.
3. `:376-389` copies `cb_target_logits`, negates it, and `add_tiles(..., acc_to_dest = true)` folds in
   `max + logsumexp`. The writer (`writer_cross_entropy_fw_interleaved_start_id.cpp:28`) writes the
   **whole tile**.

Net: every loss tile is `−inf` (or NaN, if the stale L1 happens to be `+inf`) in its 31 padded columns.

**Adjudication — why this is not headline #1.** I traced every in-tree consumer:
- `ReduceType::MEAN`: `ttnn::moreh_mean(loss, nullopt, ...)` (`losses.cpp:82-89`). The W reduction has
  `origin_W = 1`, so `do_mask_w` is true and `moreh_mean_w.cpp:78-85` applies `mask_tile`, which is a
  *conditional set to 0.0f*, not a multiply — so `−inf`/NaN in columns 1..31 is replaced by exact zero.
  NC/H reductions are element-wise per column, so nothing leaks into column 0.
- `ReduceType::NONE` (SFT/GRPO): `loss = loss * batch.loss_mask` then `ttml.ops.unary.mean(loss)`
  (`tt-train/sources/ttml/ttml/trainers/sft_trainer.py:368-370` → `ops/unary_ops.cpp:114-125`, the same
  masked `moreh_mean`). `(−inf)·0 = NaN` does materialise in the intermediate's padding but is then
  zeroed by the same `mask_tile`.

So it is a **latent landmine, not an active wrong answer**: any future consumer that multiplies by a
mask and then sums with an unmasked `reduce_tile`/`ttnn::sum` would return NaN. A
`fill_reserved_tiles_with_zero` on the reserved `cb_target_logits` slot (the helper already exists at
`metal/common/dataflow_utils.hpp:151`) closes both this and source (1).

---

#### **Coverage hole: the production configuration is untested**

The L1-fit decision is `Wt·2048 + 41088 ≤ available_L1`
(`device/cross_entropy_fw_program_factory.cpp:192-209`) ⇒ `Wt ≲ 660`, `W ≲ 21 000`. Every test that
takes the streaming `#else` branches (`cross_entropy_fw_kernel.cpp:108-157`, `:254-316`) uses
`W = 65536` or `W = 128000` — both ≡ 0 (mod 32), so `DO_MASK_W` is undefined. Every masked test
(`W = 8, 4, 157, 1018`) takes the L1 path. GPT-2's `vocab_size: 50257`
(`tt-train/configs/model_configs/gpt2s.yaml`) gives `Wt = 1571, mask_w = 17` — **streaming + masking**,
the one combination with zero coverage. I read that branch line-by-line and found it logically
equivalent to the L1 branch; the gap is coverage, not a proven defect.

---

**Also note:** `cross_entropy_fw_kernel.cpp:201-205`, `:263-267` and `:357-359` share the mid-kernel
`compute_kernel_hw_startup` pattern described in §4.1, and `:177` calls `reduce_uninit()` before the
`pack_tile` at `:183` (same packer-edge-mask issue as `softmax`; here it only compounds the already-junk
padded columns of H4).

**Verified clean for `cross_entropy_fw`:** the whole padding story on the *input* side (mask/max_mask
face arithmetic in `reader:64-81`; `mask_tile` then `+(−inf)` in `find_max`, `exp` then `mask_tile` in
the sum pass — no `exp(0)=1` leakage, no `−inf×0` NaN); the tilized target index and the
`page = tiled_row / Ht` mapping (including `C > 1`); `read_target_indices_page_clamped`'s clamp +
sentinel back-fill; all compile-time/runtime arg tables index-for-index; the `split_work_to_cores`
column-major enumeration matching `{i / num_cores_y, i % num_cores_y}` in both the factory and
`override_runtime_arguments`; `get_block_size` always dividing `Wt`; CB depths and deadlock freedom in
both paths; the all-ones reduce scaler being harmless for MAX; matmul operand/reconfig order with a
mixed FP32/BF16 pair; DST budget (max index 3 of 4) and `mask_tile`'s adjacency requirement at every
call site; `add_init(..., acc_to_dest = true)` genuinely accumulating so the `−target_logit` term
survives; `override_runtime_arguments` rewriting all three buffer addresses.

---

### 2.4 `cross_entropy_bw`

Files: `tt-train/sources/ttml/metal/ops/cross_entropy_bw/`

**Backward math verified correct.** The full expression is
`dL/dx = ((softmax(x) − onehot(target)) · scaler) · grad`:
- the device primitive produces `softmax(x) · scaler` with the vocab-padding lanes masked to exactly 0
  (`device/kernels/compute/cross_entropy_bw_kernel.cpp:434-450` — the deliberate fix in commit
  `0b8f8a1be96`, "bw padding grads");
- the writer subtracts `scaler` at the target column in an L1 read-modify-write
  (`device/kernels/dataflow/writer_cross_entropy_bw_interleaved_start_id.cpp:62-83`);
- the host wrapper multiplies by the upstream gradient
  (`cross_entropy_bw.cpp:13`, `ttnn::multiply(prim, grad)`).

**Scaling matches the forward.** `moreh_mean(dim = nullopt)` divides by the product of *logical* dim
extents = `N·H`; the backward scaler is `1/target->logical_volume()` = `1/(N·H)`
(`tt-train/sources/ttml/ops/losses.cpp:92-98`). Mean is over batch × sequence in both directions. For
`ReduceType::NONE`, `scaler = 1.0` and the `[N,1,H,1]` upstream grad broadcasts over the vocab dim.

**Gradient accumulation is correct.** `prediction->add_grad(grad)` (`losses.cpp:99`) and
`Tensor::add_grad` (`tt-train/sources/ttml/autograd/tensor.cpp:35-63`) accumulate out-of-place
(`m_grad = ttnn::add(m_grad, grad)`), with an explicit comment that in-place would corrupt aliased
grads. A grep over `sources/ttml/ops/` and `sources/ttml/modules/` finds **zero** uses of `set_grad` —
all 105 gradient writes use `add_grad`. Weight tying (`models/gpt2.cpp:77-82`, `models/llama.cpp:136-141`
share the same `autograd::Tensor` between the embedding and the LM head) therefore accumulates
correctly; `module_base.cpp:61-93` dedups the parameter list by pointer so the optimizer updates it once.

**Tensor lifetime:** the backward lambda captures `[target, prediction, out, reduce]` by value
(shared_ptr copies, `losses.cpp:91`). No `deallocate()` exists anywhere in `ops/losses.cpp`.

---

#### **H8 (Low) — truncating BF16 round-trip on the target element**

`device/kernels/dataflow/writer_cross_entropy_bw_interleaved_start_id.cpp:79-81`

```cpp
float value = bfloat16_to_float(write_output_l1_ptr[index_inside_tile]);
value -= scaler;
write_output_l1_ptr[index_inside_tile] = float_to_bfloat16(value);
```

`float_to_bfloat16` (`tt-train/sources/ttml/metal/common/dataflow_utils.hpp:302-306`) is
`static_cast<uint16_t>(tmp >> 16)` — a **truncation toward zero**, not round-to-nearest-even. Error is
up to 1 ULP (2⁻⁸ relative) and **systematically biased**, versus 0.5 ULP for RNE. The same helper is
used by `subtract_at_target`'s reader (`subtract_at_target_reader.cpp:78-81`).

Compounding: `softmax·scaler` has already been rounded to BF16 by the packer, so the exact quantity
`(p_t − 1)·scaler` is formed as `bf16(p_t·scaler) − scaler`. When `p_t → 1` (a confident model) the
relative error at the target position is unbounded, though the absolute error stays ≈ `2⁻⁹·scaler`. The
tests use `allclose(3e-2, 1e-2)` with an absolute term, so this is invisible to them.

---

**Verified clean for `cross_entropy_bw`:** softmax recomputed with max subtraction, operand order
`x − max`; the pad-lane exclusion in the denominator; the sorted-target block walk in the writer (once a
sorted target exceeds `num_inner` every remaining one does, so the `break` is safe; every in-range
target satisfies `tile_idx ≤ Wt−1`, so none is skipped); the tilized target index; the `−1` landing at
exactly one column per row; `scaler` being part of the program hash (`args` reaches the reflection
branch), which matters because `ReduceType::NONE` (scaler 1.0) and `MEAN` (scaler 1/(N·H)) run on the
same shape; H not a multiple of 32 (clamped page read + sentinel); `C > 1` rejected by the
`target_pages == input_nc_pages` check; all arg tables; per-core partitioning; CB accounting in both
paths (reader pushes `Wt` / `3·Wt`, compute consumes exactly that); `fp32_dest_acc_en = true` and the
FP32 exp-sum CBs; DST budget exactly satisfied (`get_block_size(Wt, 3U)` caps `block_size` at 3, max
index 3 of 4); `mask_tile`'s hard-coded `idst+1` adjacency honoured at every call site;
`pack_reconfig_data_format` before every pack; `override_runtime_arguments` rewriting all three
addresses.

**Doc drift:** `cross_entropy_bw.hpp:16` says grad "support only (1, 1, 1, 1)" — false;
`ReduceType::NONE` legitimately passes an `(N,1,H,1)` grad and the broadcasting `ttnn::multiply` handles
it. `cross_entropy_bw_kernel.cpp:388` says "take log and push"; it takes the reciprocal (copy-paste
from fw). `cross_entropy_bw_kernel.cpp:392` declares an unused `working_register`;
`cross_entropy_bw_program_factory.cpp:393-397` fetches compute runtime args that do not exist.

---

### 2.5 `select_target_logit`

Files: `tt-train/sources/ttml/metal/ops/select_target_logit/`

**Semantics verified correct.** `out[n,c,s,0] = logit[n,c,s, target − first_v]` when the target falls in
this device's shard window, else exactly `0.0`. There is no compute kernel — the reader performs the
gather with direct L1 loads/stores (`device/kernels/dataflow/select_target_logit_reader.cpp:79-84`).
Every output tile is zeroed each iteration via `fill_zeros_async` + `write_zeros_l1_barrier`
(`:53`, `:60`) before any element store, so padded columns 1..31 and padded rows read back as exact 0 —
which is what the downstream `all_reduce` in `ops/distributed/losses.cpp:128` requires.

---

#### **H7 (Low-Med) — `local_V` is never bounds-checked**

`device/select_target_logit_device_operation.cpp:77` is the only constraint on it:
`TT_FATAL(args.local_V > 0U, ...)`. The reader then does
(`device/kernels/dataflow/select_target_logit_reader.cpp:68-77`):

```cpp
if (c >= first_v && c < last_v) {
    const uint32_t local_c = c - first_v;
    read_tiles_by_row(cb_logit_scratch, logit_addr_gen,
                      logit_row_start + local_c / TILE_WIDTH, onetile, tile_bytes, onetile);
```

with nothing clamping `local_c / 32 < Wt`.

**Trigger:** `logit = [1,1,32,64]` (`Wt = 2`), `target = [[100]]`, `local_V = 128`, `first_v = 0`.
**Wrong behaviour:** tile index `0·2 + 3 = 3` in a 2-tile buffer → a 2 KB DRAM read past the logit
allocation. With `row > 0` on a multi-row tensor it instead silently gathers from a *later row's* tile
and returns a plausible but wrong logit with no diagnostic.

#### **H6 (Low-Med) — `preallocated_output` shape is not validated**

`device/select_target_logit_device_operation.cpp:90-109` checks storage / non-null buffer / TILE /
BFLOAT16 / INTERLEAVED but never shape or volume; `compute_output_specs` (`:114-116`) returns the
preallocated spec verbatim, while the writer's tile count comes from the **logit**
(`select_target_logit_program_factory.cpp:97`, `select_target_logit_writer.cpp:23-25`).
**Trigger:** `logit = [1,1,128,64]` (4 tiles) with `preallocated_output = [1,1,32,1]` (1 tile) →
tiles 1..3 (6 KB) written past the end of the output buffer. Reachable only through
`ttnn::prim::ttml_select_target_logit`, which is a public entry point
(`device/select_target_logit_device_operation.hpp:53`).

#### **Doc mismatch on the `cluster_axis = nullopt` fallback**

`select_target_logit.hpp:23` and `device/select_target_logit_device_operation.hpp:39` both document
`tp_rank = cluster_axis ? mesh_coord[*cluster_axis] : 0`. The code uses the flat mesh index
(`select_target_logit_program_factory.cpp:58-60`):

```cpp
const uint32_t tp_rank = attrs.cluster_axis.has_value()
                             ? mesh_coord[*attrs.cluster_axis]
                             : static_cast<uint32_t>(mesh_coord.to_linear_index(mesh_shape));
```

The sibling `subtract_at_target.hpp:24` documents this correctly, so it is the *header* that is wrong.
On a >1-device mesh with `cluster_axis` omitted, every device except linear index 0 returns `0.0` for
every position. This is not currently reachable from `vocab_parallel_cross_entropy_loss`: on a 1-D TP
line mesh the linear index *is* the TP rank, and on a non-line mesh the preceding
`ttnn_fixed::distributed::all_gather` hard-fails first —
`get_topology(nullopt)` does `TT_FATAL(mesh_shape.is_line_topology(), "cluster_axis must be specified
for non-line mesh topologies")` (`tt-train/sources/ttml/ttnn_fixed/distributed/ttnn_ops.cpp:64-68`,
reached from `all_gather` at `:96`). Still a footgun for the pure-DP `[N,1]` line-mesh case, which
nothing validates.

---

**Verified clean for `select_target_logit`:** the flat-row → `(page, offset)` mapping and its pinning by
validate (`device_operation.cpp:60-75` forces `target[-1] == logit[-2]` and
`target_pages == logit_nc_pages`); sentinel handling (`0xFFFFFFFF >= first_v && < last_v` is
unsatisfiable for any valid window); the clamped page read for `S % 32 != 0` (checked
`S = 1, 32, 33, 64, 91, 157`); the target CB being exactly `TILE_HEIGHT` uint32s; `get_tilized_idx`
face arithmetic; output tile count `== total_rows`; per-core partitioning matching
`split_work_to_cores`'s column-major order in both the factory and the override; mesh-workload
create/override consistency in both the `cluster_axis` slab branch and the per-coordinate branch;
`override_runtime_arguments` rewriting all three addresses plus `first_v`/`last_v`; V not a multiple of
32; the `ignore_index = -100` → `4294967196` encoding falling outside every shard window (matching the
`cross_entropy_fw` convention).

**Also adjudicated and cleared:** the reader passes the *logical* page size as the third
`TensorAccessor` argument (`select_target_logit_reader.cpp:43`), overriding the compile-time
`AlignedPageSize`, unlike the `cross_entropy_fw`/`bw` readers which pass none. I initially flagged this
as a wrong inter-page DRAM stride. It is **not** a bug: the interleaved specialisation inherits
`InterleavedAddrGen<IsDram>`, whose stride is
`align_power_of_2(page_size, DRAM_ALIGNMENT)` (`tt_metal/hw/inc/internal/dataflow/dataflow_api_addrgen.h:278-287`),
the same rounding the host allocator applies (`tt_metal/impl/buffers/buffer.cpp:764`), and interleaved
ROW_MAJOR page size is exactly `S · 4` with `Alignment({1})`
(`tt_metal/impl/tensor/spec/layout/page_config.cpp:47-57`, `:125`, `:134-136`). Two independent
verification passes agree. See §4 for the residual fragility.

**Performance (not correctness):** `select_target_logit_reader.cpp:71-77` reads a full 2 KB logit tile
with a blocking `noc_async_read_barrier` *per gathered scalar* — up to 32 serialised full-tile reads
(64 KB) to produce one 2 KB output tile, with a 1-page scratch CB that prevents any overlap. The
`cross_entropy_fw` reader has the same shape (`reader:129-135`).

---

### 2.6 `subtract_at_target`

Files: `tt-train/sources/ttml/metal/ops/subtract_at_target/`

**Semantics verified correct.** `out[n,0,s,c] = in[n,0,s,c] − subtract_value` iff
`c + first_v == target[n,s]` and the target is inside this device's shard window; otherwise a verbatim
tile copy. No compute kernel — the reader streams the input tile into the output CB, patches it in L1,
and pushes to the writer (`device/kernels/dataflow/subtract_at_target_reader.cpp:59-87`).

The scalar is carried as a full IEEE-754 FP32 bit pattern in reader runtime arg 6
(`subtract_at_target_program_factory.cpp:40-44`, recovered with `bit_cast<float>` at reader `:42`) —
notably it does **not** use `pack_two_bfloat16_to_uint32`, so there is no BF16 truncation of the scaler
itself.

**Composite backward math verified correct.** `ttml::ops::distributed::vocab_parallel_cross_entropy_loss`
(`tt-train/sources/ttml/ops/distributed/losses.cpp:161-190`) computes
`p_k = exp(x−M)/Z`, `g_k = p_k · (1/N)`, then `g_k[b,s,y] −= 1/N` via this op, then multiplies by the
upstream grad — i.e. `(softmax − onehot)/N · ∂L`. The `1/N` is folded consistently into *both*
`scaled_softmax` (`:176`) and `subtract_value` (`:187`), and `inv_N = 1.0` for `ReduceType::NONE` where
the upstream grad is the per-position `[B,1,S,1]` tensor. This matches the forward's reduction
convention (`:91-95`, `:136-142`) exactly.

**In-place usage is safe.** The only production call passes `scaled_softmax` as both input and
`preallocated_output` and discards the return (`distributed/losses.cpp:180-187`). Per tile the reader
does `cb_reserve_back` → `noc_async_read_page` → `noc_async_read_barrier()` (`reader:62`) → L1 patch →
`cb_push_back`; the writer only touches the slot after `cb_wait_front` and issues
`noc_async_write_barrier()` before `cb_pop_front`. Each DRAM tile is owned by exactly one core, read
strictly before it is written, and the 2-deep CB guarantees tile *T* is fully written out before tile
*T+2* is read. `scaled_softmax` is a fresh intermediate created inside the lambda (`:176`, a
`ttnn::multiply` with a dtype change), so nothing else holds it.

---

#### **H8 (Low) — truncating BF16 round-trip** (same helper as `cross_entropy_bw`)

`device/kernels/dataflow/subtract_at_target_reader.cpp:78-81` uses
`float_to_bfloat16` (`metal/common/dataflow_utils.hpp:302-306`), which truncates.
**Concrete:** `in = 1.0f`, `subtract_value = 0.005f` → true result `0.995`, nearest bf16 `0.99609375`,
emitted `0.9921875` — 2.8× the correctly-rounded error, biased toward zero. Since the target-position
gradient is `(p_t − 1)·inv_N`, this systematically *under*-estimates it. Tests pass only because they
use `rtol = 3e-2` (`tests/ops/subtract_at_target_op_test.cpp:84`).

#### **H7 (Low-Med) — `local_V` not validated**

`device/subtract_at_target_device_operation.cpp:77` only checks `local_V > 0`. If `first_v + local_V`
overshoots the tensor, the shard test at `reader:74` accepts the target but the per-tile-column test at
`:77` never fires for `local_c ≥ Wt·32`, so the subtraction is **silently dropped**.
**Trigger:** `input = [1,1,32,64]` (`Wt = 2`), `local_V = 100`, `first_v = 0`, `target[0,0] = 70` →
column 70 should be modified per the documented contract (`subtract_at_target.hpp:29-31`); the kernel
writes nothing and returns the input unchanged.

#### **H6 (Low-Med) — `preallocated_output` shape not validated**

`device/subtract_at_target_device_operation.cpp:90-96` — same gap as `select_target_logit`.
**Trigger:** `input = [1,1,64,64]` (4 tiles) with `preallocated_output = [1,1,32,32]` (1 tile) → tiles
1–3 written past the end of the output allocation.

**Minor:** the sibling reader has
`static_assert(target_read_page_size == TILE_HEIGHT * sizeof(uint32_t))`
(`select_target_logit_reader.cpp:32-34`); this one does not, even though its `h` loop hard-codes
`TILE_HEIGHT` against a host-computed capacity and a 128-byte CB.

---

**Verified clean for `subtract_at_target`:** tilized index math including passing the shard-local column
to `get_tilized_idx` (which applies `w % TILE_WIDTH` internally); the flat-row → `(page, offset)` mapping
and its validation pinning; the clamped target page read + `0xFFFFFFFF` sentinel (unsatisfiable against
any valid window); vocab not a multiple of 32 (padding copied through untouched); the read-modify-write
ordering and barriers; the in-place aliasing analysis above; all compile-time and runtime arg tables
index-for-index; per-core partitioning; CB sizing (target CB = exactly 128 B; output CB double-buffered
and balanced); `override_runtime_arguments` rewriting all addresses plus `first_v`/`last_v`/
`subtract_bits`; `cluster_axis` correctly being part of the hash (it changes the mesh-workload
structure) while `first_v`/`local_V`/`subtract_value` correctly are not (they are runtime args patched
per coordinate).

---

## 3. Cross-cutting findings

### H5 (Medium) — the only autograd-level cross-entropy backward test asserts nothing

`tt-train/tests/ops/cross_entropy_bw_op_test.cpp:224-259`
(`CrossEntropyForwardBackward_ReduceMeanVsNone`)

Lines 249-250 read `result_mean->get_grad()` and `result_none_with_mean_after->get_grad()` — the
**root output** gradients. `Tensor::backward()` unconditionally seeds the root with `ones_like`
(`tt-train/sources/ttml/autograd/tensor.cpp:76` → `try_init_grad(/*init_ones=*/true)` at `:94-101`).
Both tensors are `[1,1,1,1]`, so line 258 compares `1.0` against `1.0`. `input->get_grad()` — the thing
the backward actually produces — is never read.

The value check at line 256 is also a tautology: it compares `ops::mean(CE_none)` against `CE_mean`, and
both sides call the identical `ttnn::moreh_mean(x, nullopt, true, ...)`
(`ops/unary_ops.cpp:114-125` vs `ops/losses.cpp:82-89`), so it cannot detect a wrong reduction
convention.

This test would pass for a no-op backward, a sign flip, or a wrong scaler. The only independent
end-to-end check of the non-distributed MEAN forward+backward is
`tests/ops/distributed/vocab_parallel_cross_entropy_loss_test.cpp:364-425`, which is gated behind
`check_board_is_n300()` at `:147-149`. **On any non-N300 board there is zero validation of
`cross_entropy_loss`'s gradient.**

Related: `cross_entropy_bw_op_test.cpp` always passes `xt::ones({1,1,1,1})` as the upstream grad
(`:77, :104, :137, :170, :203`), so the `[B,1,T,1]` broadcast path — the one SFT and GRPO actually use —
is never value-checked. And `cross_entropy_fw/bw_op_test.cpp` use bare `assert()` for shape checks
(`fw:75,99,125,152,178,204`; `bw:88,121,154,187,220,255,257`), which is a no-op under `NDEBUG`, after
which `xt::allclose` just broadcasts.

### H6 (Low-Med) — `preallocated_output` shape unvalidated in four ops

`cross_entropy_fw` (`device_operation.cpp:78-84`), `softmax` (`device_operation.cpp:52-58`),
`select_target_logit` (`:90-109`), `subtract_at_target` (`:90-96`). All validate layout/dtype/memory
layout and then let `compute_output_specs` return the caller's spec verbatim, while the writer's tile
count is derived from the *input*. Reachable only through the `ttnn::prim::ttml_*` entry points, which
are public.

### H9 (Low) — `compute_program_hash` overrides drop memory config / buffer type

Five of the six ops override `compute_program_hash` and key on `(attributes, dtype, logical_shape)`
only:

| Op | file:line |
|---|---|
| `softmax` | `device/softmax_device_operation.cpp:101-107` |
| `cross_entropy_fw` | `device/cross_entropy_fw_device_operation.cpp:115-123` |
| `cross_entropy_bw` | `device/cross_entropy_bw_device_operation.cpp:114-120` |
| `select_target_logit` | `device/select_target_logit_device_operation.cpp:141-145` |
| `subtract_at_target` | `device/subtract_at_target_device_operation.cpp:123-126` |

`TensorAccessorArgs(buffer)` bakes `ArgConfig::IsDram` into **compile-time** args
(`tt_metal/impl/buffers/tensor_accessor_args.cpp:157`), and the `TT_FATAL(buffer_type() == DRAM)` guards
live only in the program factories' `create()`, which is skipped on a cache hit. The
`validate_on_program_cache_miss` bodies check `TensorMemoryLayout::INTERLEAVED` but never `BufferType`.
Sequence: run with DRAM tensors (program cached), then run with the same logical shape/dtype but an
`INTERLEAVED, BufferType::L1` tensor → validate passes, cache hits, DRAM-baked accessors resolve L1
offsets against DRAM banks. Not reachable from tt-train's current callers (everything is DRAM).
`softmax_backward` does **not** override the hash and is therefore not exposed.

---

## 4. Other Potential Issues (unproven / demoted)

These are documented for completeness. I could not prove any of them reaches a wrong user-visible
result, or the causal chain requires hardware.

### 4.1 Mid-kernel `compute_kernel_hw_startup()` inside an open `tile_regs_acquire()` window

Sites (all executed once per row, or once per block of every row):
- `softmax/device/kernels/compute/softmax_kernel.cpp:277-282`, `:407-410`
- `cross_entropy_fw/device/kernels/compute/cross_entropy_fw_kernel.cpp:201-205`, `:263-267`
- `cross_entropy_bw/device/kernels/compute/cross_entropy_bw_kernel.cpp:214`, `:277`, `:404`

Example (`softmax_kernel.cpp:407-410`):
```cpp
tile_regs_acquire();                                                                 // 407
reconfig_data_format(cb_exp_sum_after_reduction, cb_exp_sum_after_reduction);        // 408
compute_kernel_hw_startup(cb_exp_sum_after_reduction, cb_exp_sum_after_reduction);   // 410
```

The API's documented contract (`tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:36-40`) says
verbatim: *"it is unsafe to call this function in the middle of a kernel execution. This function should
be called only once at the beginning of the kernel, before any other calls to Compute API are made …
Calling this function after other API calls may lead cause race conditions and undefined behavior which
can be hard to debug."* Mid-flight it issues `llk_unpack_hw_configure`, `llk_math_pack_sync_init`,
`llk_math_hw_configure`, `llk_pack_hw_configure`, `llk_pack_init`, `llk_pack_dest_init` (`:63-71`), and
`_llk_math_pack_sync_init_` executes `tensix_sync()`, a spin on the MATH↔PACK semaphore,
`TTI_SEMINIT(2, 0, SEMAPHORE_1)`, `reset_dest_offset_id()` and `set_dest_section_base<StartZero>()`
(`tt_metal/third_party/tt_llk/tt_llk_wormhole_b0/llk_lib/llk_math_common.h:83-102`).

Related: `softmax_kernel.cpp:384-386` and `cross_entropy_fw_kernel.cpp:357-359` call `init_sfpu()`
(itself a full HW configure) and then `compute_kernel_hw_startup` immediately after, undoing
`init_sfpu`'s `_configure_unary_preserve_zero_flag_state_()`.

**Why this is *not* headlined.** I tried to build a concrete corruption mechanism and it did not hold:
the same call also runs `_llk_pack_dest_init_`
(`tt_metal/third_party/tt_llk/tt_llk_wormhole_b0/llk_lib/llk_pack_common.h:119-126`), which does its own
`reset_dest_offset_id()`, so MATH and PACK reset their DST half pointers together rather than desyncing,
and the preceding semaphore drain serialises outstanding packs. Without hardware I cannot show a value
being corrupted.

**What keeps it on the list.** Two tests are disabled for *non-deterministic accuracy failures*, both on
ops that use this pattern, and both in the exact configurations it would be most likely to disturb:
- `tests/ops/softmax_test.cpp:43-44` — `DISABLED_SoftmaxTest_Batch` `[64,1,59,197]` (issue #46422); the
  only softmax configuration combining the L1-resident path, masking, and >1 row per core. The test
  input was made deterministic in an earlier commit, so the non-determinism is device-side.
- `tests/ops/cross_entropy_fw_op_test.cpp:129-130` — `DISABLED_CrossEntropyForward_Large_Batch`
  `[64,1,1017,1018]` (issue #46121), the comment explicitly says "non-deterministic accuracy failures".

Each site carries an in-tree `TODO(#52395)` saying it should become "a targeted DST re-arm" and notes it
preserves pre-cleanup behaviour, so it is a known migration artifact rather than a new regression.
Settling it needs a device run (e.g. re-enable both tests, replace the mid-kernel startup with a
targeted re-arm, and check whether the flake disappears) — outside this inspection-only scope.

### 4.2 Remaining unproven items

1. **`cross_entropy_bw`: sequence-dim (H) padding rows receive nonzero gradient.** Only the *vocab* (W)
   padding is zeroed (`cross_entropy_bw_kernel.cpp:434-450`); tile-rows covering logical rows
   `[H, round_up(H,32))` are fully computed. For `[1,1,91,187]` with `scaler = 1/91`, padded rows 91–95
   hold `≈ 5.9e-5` instead of 0. Invisible through `to_xtensor`, and it cancels in `dW = Xᵀ·dY` if the
   activations' padded rows are zero — but it would leak into any reduction over the padded sequence
   axis. This is a general tt-train padding-hygiene question rather than an op-local defect.

2. **`softmax_backward`: `reconfig_data_format_srca` on a `DEST_TO_SRCA` reuse op**
   (`softmax_backward_kernel.cpp:97-99`) reconfigures SrcA when the CB tile is unpacked into SrcB. A
   no-op today (single data format throughout); becomes live the moment H2 is fixed by making the
   intermediates FP32.

3. **`softmax_backward`: duplicate cores in `sub_core_grids`.** `get_worker_cores_in_order`
   (`softmax_backward_program_factory.cpp:47-69`) does not de-duplicate across `CoreRange`s and does not
   validate the cores against `compute_with_storage_grid_size()`. Overlapping ranges yield two
   `SetRuntimeArgs` calls for the same core; the second silently wins and the first core's rows are
   never computed.

4. **Masking assumes `padded_W == round_up(logical_W, 32)`.** `Wt` comes from `padded_shape` while
   `mask_w` comes from `logical_shape`, and only tile `Wt−1` is masked (`softmax_kernel.cpp:73-94`,
   `:219-229`, `:302-314`; same in `cross_entropy_fw/bw`). A tensor carrying ≥1 *whole* extra tile of
   trailing padding would leave interior tiles unmasked. Always false for TILE tensors created by
   `TensorLayout`, but nothing asserts the invariant and `compute_program_hash` keys on the logical
   shape only.

5. **`TensorAccessor` third-argument fragility** (`select_target_logit_reader.cpp:43`,
   `subtract_at_target_reader.cpp:40`). Proven harmless for interleaved DRAM (see §2.5), but if a target
   tensor were ever DRAM-**sharded**, the generic `TensorAccessor` specialisation would be selected and
   `tensor_accessor.h:307` would use the passed value *raw* as the stride. The program factories assert
   only `buffer_type() == DRAM`, not interleaved-ness. Passing the 2-arg form (as the `cross_entropy_fw`
   reader already does) and keeping `target_page_size` solely for the clamp removes the hazard.

6. **`vocab_parallel_cross_entropy_loss` does not validate `cluster_axis` against the mesh layout**
   (`ops/distributed/losses.cpp:43-96`). On a pure-DP `[N,1]` line mesh with the default
   `cluster_axis = nullopt`, `to_linear_index` returns the DP rank, so device *d* gets vocab window
   `[d·V, (d+1)·V)` and only device 0 finds any target — while the `all_reduce` would also be summing
   across DP replicas. That is a misuse of a TP-only op, but nothing rejects it. Non-line meshes are
   caught loudly by `get_topology`.

7. **`ttnn::sum` on `per_pos` padding in the distributed MEAN reduction**
   (`ops/distributed/losses.cpp:137-138`). `log_normalizer` can be `−inf` in the padded columns
   (`log(global_sum)` where the padded sum is 0). Reductions over dims 0 and 2 keep columns independent,
   so column 0 is unaffected and the `[1,1,1,1]` result is correct — but the `ReduceType::NONE` output
   carries `−inf` in its padded columns, the same landmine as H5. Every distributed test uses
   `S ∈ {1, 32}`, so this is untested either way.

8. **Precision of the distributed backward** (`ops/distributed/losses.cpp:173-189`). `p_t · inv_N` is
   rounded to BF16 *before* `inv_N` is subtracted, so the absolute rounding error survives into a result
   that is near-zero by construction when the model is confident. For `N = 1024`, `p_t = 0.99`: true
   target gradient `−9.766e-6`, BF16 ULP near `9.668e-4` is `3.81e-6` → ≈20% relative error on that
   element (non-target elements are ≈0.4%). The op already accepts an exact FP32 scalar, so the fix
   belongs on the caller side.

9. **`ttml::ops::softmax_backward` creates no autograd node**
    (`tt-train/sources/ttml/ops/softmax_backward_op.cpp:12-19`) and has zero callers. Its `requires_grad`
    stays false and the graph terminates silently. Dead code today; a trap for the first caller, who
    must also add the `+=` themselves (the metal op always writes to a fresh output tensor).

10. **`softmax`: rank validation is loose.** The rank-range check in
    `device/softmax_device_operation.cpp:62-66` is **commented out**; a rank-3 tensor with `dim = 2`
    passes `validate()` at `:68-71` and then dies on `TT_FATAL(rank == 4U)` in `create()`
    (`softmax_program_factory.cpp:132`) with a confusing message. Also `dim = 3` and `dim = -1` hash
    differently, producing a duplicate compile of an identical program.

---

## 5. Test coverage gaps

| Op | Notable gap |
|---|---|
| `softmax_backward` | No `H % 32 != 0` case (all `h ∈ {32,64,128,256,2048,6400}`) → hides H1. No small/heavily-padded `W` with large `N·C` → hides the OOB variant of H1. No `W < 32`. No output-sentinel test (would catch unwritten rows). Known BF16 failure skipped rather than fixed (`:230-237`). No program-cache test, no validation-failure tests, no overlapping `sub_core_grids`. |
| `softmax` | Only 4 tests, one disabled. **No enabled test covers the L1-resident + masked path** — the only one is `DISABLED_SoftmaxTest_Batch`. **No enabled test runs more than one row per core**, so the whole per-row CB recycling loop (`:388-462`) is untested. `block_size == 3` (which saturates the 4-tile DST budget) is never exercised. No `W < 32`, no all-negative-row test (where the −inf max mask is load-bearing), no padded-region assertion (H3 is invisible to `to_xtensor`), no `dim` rejection tests, no program-cache test. |
| `cross_entropy_fw` | **The production configuration (streaming + `mask_w != 0`, i.e. GPT-2 `V = 50257`) has zero coverage.** No out-of-range/sentinel target test despite the documented convention. No `core_group_2` (remainder) case — all tests give 1/6/64/2048 rows on a 64-core grid. No `preallocated_output`, no negative/validation tests, no padded-output assertion, no `W ≡ 0 (mod 32)` on the L1 path. `DISABLED_CrossEntropyForward_Large_Batch` removes the only large masked case. |
| `cross_entropy_bw` | Upstream grad is always `ones([1,1,1,1])`, so the `[B,1,T,1]` broadcast path is never value-checked. No gradient-accumulation test (`backward()` twice / a tensor with two consumers). No peaked-softmax/cancellation test. No `W = 32` or `W = 33`. No `core_group_2`. No `preallocated_output`. No padded-region assertion. Plus H6. |
| `select_target_logit` | **No multi-device coverage at all** (`AutoContext` opens `MeshShape(1,1)`), so the entire `cluster_axis` slab path and the linear-index fallback are untested. `override_runtime_arguments` is never executed (no test calls the op twice). No `preallocated_output`, no out-of-range target, no `local_V` mismatch, no `core_group_2`, no `C > 1`, no exact-equality assertion (the op is a pure bf16 bit copy, so `EXPECT_EQ` would be strictly better than `rtol = 3e-2`). |
| `subtract_at_target` | **No test exercises more than one tile-row per core** (largest is 6 rows on a ≥64-core grid), so `start_row` offsetting and the remainder core group never run. **The in-place `preallocated_output == input` form — the only production usage — is never tested** (the public wrapper hardcodes `nullopt`). The two tests that use the production `subtract_value = 1/128` draw inputs from `U[0, 0.01]` with `atol = 1e-2` (`:162-216`), so an op returning all zeros would pass. No out-of-range target, no `cluster_axis`, no `V = 33` (target at a tile boundary), no program-cache test. |

---

## 6. Suggested regression cases

```
softmax_backward:  [16,1,32,450]  (over-count → OOB write)
                   [1,1,32,10]    (over-count, 3× the tensor)
                   [1,1,40,64]    (under-count → stale output rows)
                   [1,1,1,64]     (num_rows == 0 → TT_FATAL)
                   pre-fill the output with a sentinel and assert every element was written
                   re-enable the BF16 `many_short_rows` case after making the intermediates FP32

softmax:           re-enable [64,1,59,197] (L1 + mask + 2 rows/core)
                   W = 96 or 3072 (block_size == 3, saturates DST)
                   assert ttnn::sum(out, dim=-1) == 1 on the PADDED tensor for W = 128007

cross_entropy_fw:  [2,1,32,50257]  (streaming + mask_w = 17 — the GPT-2 path)
                   target >= V (documented zero-logit branch)
                   total_rows coprime with the grid size (core_group_2)

cross_entropy_bw:  ReduceType::NONE with a real [B,1,T,1] upstream grad, checked against a reference
                   assert input->get_grad() (not out->get_grad()) in the loss-level test
                   near-one-hot softmax with a relative-error check on the target column
```
