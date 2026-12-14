# AUTODEBUG — Correctness audit of tt-train fused normalization METAL ops

**Scope (this run):** the six custom TT-Metal device operations
`rmsnorm_fw`, `rmsnorm_bw`, `layernorm_fw`, `layernorm_bw`, `polynorm_fw`, `polynorm_bw`
under `/Users/jmalone/work/tt-metal/tt-train/sources/ttml/metal/ops/`, including host entry, device
operation, program factory, and all reader/writer/compute kernels; their `ttml::ops` autograd wrappers;
and their tests under `tt-train/tests/ops/`.

**Method:** inspection only, no hardware. Six per-op deep audits plus targeted adjudication passes.
Every claim about TT-Metal / LLK semantics below was verified against primary source
(`tt_metal/hw/inc/api/compute/`, `tt_metal/tt-llk/tt_llk_wormhole_b0/`), not from memory. Repo HEAD
`4f221dfb62d`, branch `jmalone/async-rl`. Target assumed Wormhole B0, `fp32_dest_acc_en = true`,
`DstSync::SyncHalf` (all six ops), `MathFidelity::HiFi4`.

---

## Headline

**The gradient math in all six operations is correct.** Each backward was re-derived analytically and
compared term-by-term against both the kernel and the in-tree pure-TTNN composite reference. No
wrong-value bug was found in any of the six forward or backward computations, at any of the shapes
audited (including non-tile-multiple `C`, non-tile-multiple `S`, multi-tile rows, and the L1-fits /
L1-doesn't-fit variants).

The real findings are concentrated in **`polynorm_bw`**, and are about the *contract at the op
boundary* rather than the arithmetic:

| # | Severity | Op | Finding |
|---|---|---|---|
| **H1** | **High (latent)** | `polynorm_bw` | Fused backward returns **FLOAT32** `dL_dw`/`dL_db`; both optimizers `TT_FATAL` on non-BFLOAT16 gradients, and the composite path returns BFLOAT16 — the two variants silently disagree on output dtype |
| **H2** | **Medium-High** | `polynorm_bw` | Fused backward has **no `C % 32` guard** although the fused forward does; reachable through three public entry points, including an in-tree benchmark |
| **M1** | Medium | 5 of 6 ops | No cross-tensor shape validation → out-of-bounds DRAM reads with silent garbage output |
| **M2** | Medium (perf) | all 6 | `compute_kernel_hw_startup` called mid-kernel inside acquired DEST windows — up to **3× per output tile** — each a documented-unsafe MMIO reconfig + math↔pack pipeline drain |
| **M3** | Medium-Low | rmsnorm ×2, layernorm ×2 | `1/C` reduce scaler is **truncated**, not rounded, to bf16 → systematic one-sided bias up to −0.39 % for non-power-of-two `C` |
| L1–L4 | Low | various | latent DEST-register coupling, thin program hashes, wasted work, stale comments |

Eight attractive-looking hypotheses were **disproved** during adjudication and are listed in
[§9](#9-hypotheses-tested-and-disproved) so they are not re-raised.

---

## 1. Load-bearing low-level facts (established from source first)

Everything below depends on these. Each was verified directly, because several of them invert the
"obvious" reading of the code.

| Fact | Evidence |
|---|---|
| **DEST is all-zero at every `tile_regs_acquire()`.** `tile_regs_release()` → `_llk_pack_dest_section_done_` issues `TT_ZEROACC(CLR_HALF / CLR_HALF_32B)` over the whole active DEST half. | `tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_pack_common.h:34-49`; `tt_metal/hw/inc/api/compute/reg_api.h:90-92` |
| **`mul_tiles` / `mul_tiles_bcast_*` (FPU ELWMUL) ACCUMULATE into DEST** (`DEST[dst] += A*B`). The LLK hardcodes `dest_accum_en = 0` for ELWMUL at all six sites, but the FPU MACs regardless — proven by the HiFi MOP running 2–4 passes over the same DEST rows with that bit at 0. | `llk_math_eltwise_binary.h:153-183`; hardware test `tests/tt_metal/tt_metal/llk/test_single_core_binary_compute.cpp:1064` + kernel `eltwise_binary_2_0.cpp:86-96,165` + golden `:288-290` |
| **`add_tiles` / `sub_tiles` / `*_bcast_*` (ELWADD/ELWSUB) OVERWRITE** — they honor `acc_to_dest`, which `add_init`/`sub_init` default to `false`. | `llk_math_eltwise_binary.h:143` |
| `copy_tile`, `unary_bcast`, `fill_tile`, and all SFPU `*_binary_tile` ops **overwrite**. | `tile_move_copy.h:112-120`; `ckernel_sfpu_binary.h:103-145` |
| **`matmul_tiles` accumulates** (`DST += C`), so it is only correct on a freshly acquired DEST or as part of a deliberate accumulation. | `tt_metal/hw/inc/api/compute/matmul.h:117` |
| **`reduce_init` for `REDUCE_ROW` + SUM requires the *swapped* `reconfig_data_format(scaler, data)`.** This is documented, not a bug. | `tt_metal/hw/inc/api/compute/reduce.h:66-70` |
| Likewise `matmul_tiles(in0, in1, …)` maps **in0 → SrcB, in1 → SrcA**, so `reconfig_data_format(in1, in0)` before a matmul is correct. | `matmul.h:83-84`, `compute_kernel_hw_startup.h:32-34` |
| **`BroadcastType::ROW`** ⇒ `C[h,w] = A[h,w] ⊙ B[0,w]` (row vector, e.g. gamma). **`COL`** ⇒ `C[h,w] = A[h,w] ⊙ B[h,0]` (per-row scalar, e.g. rstd). The index expressions in the `bcast.h:396-406` doc block are transposed typos. | `llk_unpack_AB.h:74-107`; LLK golden `tests/python_tests/helpers/golden_generators.py:1639-1782` |
| **`mask_tile(idst_data, idst2_mask)` ignores its second argument** — the mask must physically be at `idst_data + 1` (`dst_reg[32]` is hardcoded). All six kernels honor this. | `mask.h:30-33`; `ckernel_sfpu_mask.h:20-30` |
| **`ttnn::sum` on a TILE tensor zero-fills implicit tile padding before reducing** (`fill_implicit_tile_padding`). This is what makes the host-side dgamma/dbeta/dw/db reductions safe for `S % 32 ≠ 0`. | `ttnn/cpp/ttnn/operations/reduction/generic/generic_reductions.cpp:569-576` |
| DEST capacity with `fp32_dest_acc_en=true` + SyncHalf = **4 tiles** (max legal `idst` = 3). | `ckernel.h:630-674`; `docs/source/tt-metalium/.../compute_engines_and_dataflow_within_tensix.rst:122-170` |

---

## 2. `rmsnorm_fw`

### No functional bug found.

**Verified correct**

* **Forward math.** `rms = sqrt(mean_j(x_j²) + eps)`, with **eps added inside the sqrt**
  (`device/kernels/compute/rmsnorm_fw_kernel.cpp:316-319`: `add_binary_tile(...)` then `sqrt_tile(...)`),
  then `recip_tile` and `out = (x·gamma)·(1/rms)`. Matches the reference definition and
  `rmsnorm_composite`.
* **Mean is over the LOGICAL `C`.** `num_inner = input.logical_shape()[-1]`
  (`device/rmsnorm_fw_program_factory.cpp:154`), while `Wt` comes from the padded shape (`:146`).
  `mask_w = num_inner % 32` (`:159`) gates `DO_MASK_W`, and the mask is applied to the last tile
  **before squaring** (`kernel:64-78`, `:111-126`), so the sum runs over exactly `C` elements and is
  divided by exactly `C`. There is no `sqrt(C_pad/C)` scaling error for `C = 48`, `96`, `1023`, …
* **Second output semantics.** The op returns **`rms(a)`**, not `1/rms(a)`
  (`kernel:333-348` copies `cb_rms_after_reduction_intermediate`). `rmsnorm_bw` consumes it and applies
  `recip_tile` itself (`rmsnorm_bw_kernel.cpp:145-157`) — forward and backward agree.
* **CBs.** All 11 CBs balance push/pop exactly, per row and across the whole row loop, in all three L1
  tiers. The apparent double-read of the input in the neither-fits tier (`reader:71-79`) is intentional:
  the compute kernel consumes `cb_input` twice in that configuration.
* **Args.** Reader/writer/compute CT and RT arg tables match the host index-for-index, including the
  `TensorAccessorArgs<5>` / `<2>` chaining offsets and the `TensorAccessorArgs()` placeholder when
  `return_intermediates == false`.
* **Partitioning.** `split_work_to_cores` (default `row_wise=false`, column-major) matches the factory's
  `core = {i / num_cores_y, i % num_cores_y}` enumeration; no zero-work cores; output tile ranges tile
  `[0, total_rows*Wt)` with no gaps or overlaps.
* **DEST.** `block_size = get_block_size(Wt, 3U) ∈ {1,2,3}` and always divides `Wt`; max DEST index used
  is 2, inside the 4-tile budget.

**Findings** — see [M1](#m1--missing-cross-tensor-shape-validation-5-of-6-ops),
[M3](#m3--1c-reduce-scaler-is-truncated-not-rounded-to-bf16), and
[§8](#8-other-potential-issues-unproven) items *reduce_tile*, *reduce_uninit ordering*.

---

## 3. `rmsnorm_bw`

### No functional bug found.

**Verified correct**

Analytic reference (derived independently): with `u = g·dy`,
`dL/dx = u/r − x·(x·u)/(C r³)` and `dL/dg = Σ_{B,N,S} dy·x/r`.

Symbolic trace of the kernel:

| step | code | value |
|---|---|---|
| `compute_gained_dL_dout` (`kernel:50-70`) | zero → `mul_tiles_bcast_rows(recip_rms, gamma)` → `× dL_out` | `u/r` |
| `compute_scale` (`:160-233`) | accumulate `x·(u/r)` over `Wt`, mask last tile, then `matmul_tiles(cb_scale, ones_tile)` | `(x·u)/r` in column 0 |
| `compute_dL_da` (`:72-114`) | `mul_tiles_bcast_cols(x, scale)` → `× (1/r)` twice → `× (1/C)` | `x·(x·u)/(C r³)` |
| | `sub_binary_tile(gained, rhs, gained)` | `u/r − x·(x·u)/(C r³)` ✓ |
| `compute_dL_dgamma_components` (`:116-137`) | `mul_tiles(x, recip_rms)` → `× dL_out` | `dy·x/r` ✓ |

**`r³` is correct, not `r²`** — one `1/r` is already folded into `u/r` inside `scale`. Line-for-line
identical to `rmsnorm_composite` (`ops/rmsnorm_op.cpp:137-224`).

* **dgamma reduction axis.** The device op returns full `[B,1,S,C]` *components*; the host reduces with
  `ttnn::sum(dim={0,1,2}, keep_dim=true, precise())` (`rmsnorm_bw.cpp:26-34`) — over `B,N,S`, keeping
  `C`. There is **no cross-core reduction and nothing to zero**: each core writes a disjoint row range.
* **Padded rows are safe.** `dL_dgamma_components` is *not* width-masked, and the forward writes
  `sqrt(eps)` (so `1/r ≈ 10³`) into padded rows' rms — but `ttnn::sum` zero-fills implicit tile padding
  before reducing (see §1), so neither padded rows nor padded columns reach the sum.
* **Gradient accumulation.** `Tensor::add_grad` (`autograd/tensor.cpp:35-63`) assigns on first call and
  otherwise accumulates out-of-place via `ttnn::add`. The device op therefore must fully overwrite its
  outputs, and it does — no L1 accumulation appears anywhere in this op.
* **Non-tile-multiple `C`.** The mask is applied to the accumulator inside `compute_scale` before it
  contributes, and `calculate_mask` is a **select**, not a multiply
  (`v_if(is_fp16_zero(mask)) dst_reg[0] = 0`), so even `inf`/`NaN` in padding lanes is hard-zeroed.
* **Autograd lifetime.** `[tensor, gamma, out, rms_a]` — `TensorPtr` are `shared_ptr`s; `rms_a` is an
  `auto` **copy** of `rmsnorm_fw_result[1].value()`, not a reference into the temporary vector. No
  dangling. `retain_graph=false` replaces `grad_function` with a stub, releasing the captures, so
  capturing `out` is not a leak.

**Findings**

### L1a — `compute_dL_da` hard-codes DEST registers 2 and 3; safe only because `block_size ≤ 2`

`device/kernels/compute/rmsnorm_bw_kernel.cpp:346-363`

```cpp
uint32_t dL_da_register;  // Depending on the block_idx, it will be 0 or 1.
const uint32_t rhs_register = 2U;
const uint32_t tile_register = 3U;
...
    dL_da_register = block_idx;
    compute_dL_da(input_tile_idx, dL_da_register, rhs_register, tile_register);
```

`dL_da_register` scales with `block_size`, but `rhs_register`/`tile_register` are fixed. The only thing
preventing a collision lives in a different file: `block_size = get_block_size(Wt, 2U)`
(`rmsnorm_bw_program_factory.cpp:221`), which caps it at 2. There is **no `static_assert`** in the kernel.

**Not currently triggerable.** But the sibling `layernorm_bw` hard-codes `block_size = 3U` and
`polynorm_*` use 4, so the "optimization" is one line away. If `block_size` became 3 with `Wt` divisible
by 3, then on `block_idx == 2`: `compute_dL_da` writes `rhs` into reg 2, then `compute_gained_dL_dout`
overwrites reg 2 with `gained`, then `sub_binary_tile(2, 2, 2)` yields **exactly 0.0** — every third
tile of `dL_da` becomes a zero tile. `compute_dL_dgamma_components` has the same shape of hazard
(`dL_dg_components_register = block_idx` vs `tile_register = 2`), producing `dy²` instead of
`dy·x/r`. DEST capacity is 4, so index 3 stays legal and no assert fires.

*Fix:* `static_assert(block_size <= 2)` in the kernel, or derive `rhs_register = block_size`,
`tile_register = block_size + 1`.

### L4a — The caller's `epsilon` is silently dropped on the backward path

`ttml::metal::rmsnorm_bw(input, gamma, rms, dL_dout)` (`rmsnorm_bw.cpp:12-22`) takes **no** epsilon
parameter and calls `ttnn::prim::ttml_rmsnorm_bw` with four arguments, so `RMSNormBackwardParams::epsilon`
always takes its `1e-6F` default — even though `ops::rmsnorm` is called with `eps = 0.0078125F` in the
tests and `1e-5F` from `RMSNormLayer`. Harmless **today** because the backward kernel never reads
epsilon (it is already folded into `r` by the forward), and `epsilon` *is* in the program hash. It is a
trap: any future eps-dependent term in the backward would silently use `1e-6` regardless of what the
model was trained with, with no assert comparing it against the forward's value.

### L4b — Reader/writer pass raw `block_size` as the transfer count

`reader_rmsnorm_bw_interleaved_start_id.cpp:78-84,108-112` and
`writer_rmsnorm_bw_interleaved_start_id.cpp:50-55` pass `block_size` as `num_tiles_to_read`/`_write`
rather than `std::min(block_size, Wt - c)`. Both siblings clamp. Safe today only because
`get_block_size` returns a divisor of `Wt` — the same coupling as L1a, but the failure mode is an
out-of-range NoC read/write into the neighbouring row.

Also: compute CT arg 2 (`mask_w`, `kernel:20`) is **never used** (masking is driven entirely by the
`DO_MASK_W` define); `program_factory.cpp:331` says "compute kernels for cross_entropy_bw"; and the
`shared_variables` initialiser comments say `rmsnorm_fw_*`.

---

## 4. `layernorm_fw`

### No functional bug found.

**Verified correct**

* **The variance formula is the numerically stable one.** `layernorm_fw` uses the **two-pass** form
  (`kernel:186-217`): `mu = (1/N)Σx`, then `var = (1/N)Σ(x−mu)²` via
  `sub_binary_tile` → `mul_binary_tile`. There is **no** `E[x²] − (E[x])²` and therefore no catastrophic
  cancellation. Eps is added before `rsqrt_tile` (`:310-315`). Biased (divide-by-`C`) variance ✓.
  *(Note: the in-file "reference", `composite_layernorm`, **is** the one with catastrophic cancellation —
  see [§7](#7-a-defect-in-the-in-file-reference-implementation).)*
* **Mask ordering is correct in both passes.** In `compute_sum` the mask is applied to `x` *before*
  accumulating; in the variance pass it is applied *after* squaring — which is the correct order, since
  `(0 − mu)² = mu² ≠ 0` would otherwise pollute the variance.
* **The `1/N` scaler tile is filled uniformly**, so `matmul_tiles(cb_sum, cb_scaler)` produces the mean
  **replicated across all 32 columns**. This is required, because the downstream `sub_binary_tile` /
  `sub_tiles` are full-tile elementwise ops, not broadcasts. Same for `rstd`. Self-consistent.
* **mean/rstd ↔ `layernorm_bw` contract holds.** fw emits `mean = (1/C_logical)Σx` and
  `rstd = rsqrt(var+eps)`, bf16, `[B,N,S,1]`, value replicated across the tile; bw reads them with
  `unary_bcast<COL>` (column 0) and uses `rstd` as a *multiplier* and `mean` as a *subtrahend*.
  Consistent. (Verified against the fw test, which compares `output_tensors[2]` against `1/sqrt(var+eps)`.)
* **DEST budget.** `block_size = 3U` with the comment "Need 1 extra registers"; peak index is
  `temp_reg = x_hat_reg + 1 = 3`, exactly at the 4-tile ceiling. Legal.
* **Partial blocks.** `block_size = 3` does **not** divide `Wt` in general (unlike rmsnorm). Every loop
  clamps with `std::min(block_size, Wt - col)` while reserving/pushing/popping the full `block_size`;
  the stale tail slots are pushed but never read (compute indexes `< current_block_size`, the writer
  writes `current_block_size` tiles). `cb_x_hat` is sized `closest_to_Wt_multiple_of_block_size` on the
  L1 path, exactly what compute pushes — no deadlock.
* **`beta_val` is not a dangling reference.** `ops/layernorm_op.cpp:86` mixes an lvalue
  (`get_value()` → `const ttnn::Tensor&`) with a prvalue (`core::zeros_like(...)`); per `[expr.cond]` the
  conditional yields a **prvalue**, and `const auto&` lifetime-extends it. Safe (it does force one
  Tensor-handle copy — `auto` would be clearer and identical in cost).
* **`return_mean_rstd = false` host path is legal.** The zero-size dummy buffer
  (`program_factory.cpp:355-357`) is explicitly supported: `Buffer::create` short-circuits at size 0 and
  `TensorAccessorArgs::append_to` still emits the same 2 args, so the writer's
  `next_compile_time_args_offset()` chain stays consistent.

**Findings** — see [M1](#m1--missing-cross-tensor-shape-validation-5-of-6-ops),
[M3](#m3--1c-reduce-scaler-is-truncated-not-rounded-to-bf16),
[L2](#l2--program-hashes-omit-inputs-that-create-actually-depends-on),
[L3](#l3--wasted-work-and-dead-allocations), and the `cb_sum` anomaly in
[§8](#8-other-potential-issues-unproven).

---

## 5. `layernorm_bw`

### No functional bug found in the current tree.

Note for context: a **real** double-subtract bug in `compute_dx` was fixed in commit `94743881d6c`
(#53215, 2026-08-26) — `mul_tiles` accumulated onto a `temp` register still holding `mean(dy·γ)`,
producing `dx = rstd·(dy·γ − 2·mean(dy·γ) − x̂·mean(dy·γ·x̂))` for every model using fused layernorm
backward. The current code carries the fix. I re-verified it and swept the whole file (and the other
five kernels) for the same class of hazard — see below.

**Verified correct**

Symbolic trace of `compute_dx` (`kernel:428-464`), with `u = dy·γ`, `s1 = mean_j(u_j)`,
`s2 = mean_j(u_j·x̂_j)`:

| line | op | `DST[dx]` | `DST[temp]` |
|---|---|---|---|
| 432 | `zero_dst_reg(dx_register)` | 0 | – |
| 435 | `mul_tiles_bcast_rows(dL_out, gamma, …, dx)` | `u` | – |
| 440 | `copy_tile(scaled_dy_gamma_sum, 0, temp)` | `u` | `s1` |
| 444 | `sub_binary_tile(dx, temp, dx)` | `u − s1` | `s1` |
| **449** | **`zero_dst_reg(temp_register)`** ← the #53215 fix | `u − s1` | 0 |
| 452 | `mul_tiles(x_hat, xnorm_sum, …, temp)` | `u − s1` | `x̂·s2` |
| 456 | `sub_binary_tile(dx, temp, dx)` | `u − s1 − x̂·s2` | – |
| 461/463 | `copy_tile(rstd_bcast, 0, temp)`, `mul_binary_tile` | `rstd·(u − s1 − x̂·s2)` | – |

Exactly `dL/dx_i = rstd·(u_i − mean_j(u_j) − x̂_i·mean_j(u_j x̂_j))` ✓, matching both
`composite_layernorm`'s backward (`ops/layernorm_op.cpp:171-203`) and the xtensor reference.

* **`compute_dy_gamma_sum` is correct as written**, despite looking like it forgets to accumulate:
  the non-final columns write into `sum_register` with no explicit add (`kernel:125,129,281,285`), which
  is only right because **ELWMUL accumulates into DEST** (§1) and the packer zeroed the half at the
  previous release. I flagged this and then proved it, including with a Wormhole-runnable gtest that
  asserts the accumulate golden.
* **I swept all six kernels for the #53215 hazard** (a register written more than once inside one
  acquire window where at least one write is an FPU `mul_tiles*`). **No remaining instance.** All the
  near-misses are safe:
  * `compute_x_hat_preprocessing` — `x_hat_reg = block_idx` lands on the previous iteration's
    `temp_reg`, but the write is `sub_tiles` (ELWSUB → **overwrite**), not a mul.
  * `compute_dgamma_components` (`:469-475`) — un-zeroed `mul_tiles`, but each `dgamma_register =
    block_idx` is written exactly once per window, onto a DEST half the packer already zeroed.
  * `rmsnorm_bw`, `polynorm_fw`, `polynorm_bw` reuse registers only through overwrite-class ops
    (`copy_tile`, `unary_bcast`, SFPU `*_binary_tile`) or explicitly zero first.
* **dgamma/dbeta reduction.** `res` is **always size 3**, so the `res[2]`-only-if-beta pattern at
  `ops/layernorm_op.cpp:105-107` is not an index bug. The op emits full `[B,N,S,C]` components; the host
  reshapes to `[B*N*S, C]` and `ttnn::sum` over dim 0 — over `B,N,S`, not `C`. No cross-core
  accumulation exists, so nothing needs zeroing; `pack_l1_acc_block` / `pack_reconfig_l1_acc` /
  `first_block` appear **nowhere** in this op.
* **Arg tables, CB balance, partitioning, DEST budget, masking**: all verified correct, including the
  single-page fp32 CBs `c_13`/`c_14` (which work because every pop precedes its push) and the running
  partial sum carried through `c_14` on the non-L1 path.

**Findings**

### L4c — The `compute_dx` header comment inverts the `rstd` relation

`device/kernels/compute/layernorm_bw_kernel.cpp:425`

```cpp
// Computes dx = (1/rstd) * (dy*gamma - (1/N) * sum(dy*gamma) - x_normalized * (1/N) * sum(dy*gamma * x_normalized))
```

The code multiplies **by `rstd`** (`:458-463`, whose own comment correctly says `dx = rstd * (...)`).
`1/rstd` is `sqrt(var+eps)` — the reciprocal of the truth. No runtime effect, but this is precisely the
kind of stale comment that invites a "fix" into `recip(rstd)`, which would scale `dx` by `(var+eps)`.
Given that #53215 documents this exact op silently producing wrong gradients for every model, the
comment is worth correcting.

Also: compute CT arg 2 (`mask_w`) is dead; `compute_dgamma_components`/`compute_dbeta_components`/
`compute_dy_gamma_*` take unused `global_col`/`row` parameters; `temp_register` at `:95` is unused.
`block_size = 3U` sits exactly on the DEST ceiling with no `static_assert` (same shape as L1a).

---

## 6. `polynorm_fw`

### No functional bug found.

**Verified correct**

* **The weight→power mapping is correct** — the prompt's primary hypothesis (a swapped `w0`/`w2`) is
  **disproved**. `prepare_weighted_coeffs_for_row` (`kernel:162-168`) pairs `inv_rms(x)·w2`,
  `inv_rms(x²)·w1`, `inv_rms(x³)·w0`; the Horner chain (`:204-231`) expands to
  `w0·ir3·x³ + w1·ir2·x² + w2·ir1·x + b`, identical to `polynorm3_composite_forward`
  (`ops/polynorm_op.cpp:131-134`), to the xtensor reference, and to the PolyCom paper's definition.
  Cross-checked with the one-hot cases `w=[1,0,0]` and `w=[0,0,1]`.
* **Powers are real multiplies**, `mul_binary_tile` (`:121-123`), not `pow`/exp-log — so **negative `x`
  is exact** and the sign carries correctly through `x³`.
* **Three genuinely separate normalizations**: `Σx²`, `Σx⁴`, `Σx⁶` accumulate into three fp32 CB slots
  and are reduced in one window (`:66-68`); `mean(z_k²) = mean(x^{2k})` ✓.
* **The scaler is FP32**, not bf16 (`program_factory.cpp:200`, `reader:33`
  `generate_tile_with_uint32_value`) — so polynorm is the one family member **not** subject to
  [M3](#m3--1c-reduce-scaler-is-truncated-not-rounded-to-bf16). Eps is passed as an fp32 bit pattern
  through `add_unary_tile` and applied before `sqrt`+`recip` ✓.
* **No stale-weight bug on a program-cache hit.** Weights and bias are *tensor* reads by DRAM address,
  re-read every launch by the reader (`:44-55`), and `override_runtime_arguments` refreshes the input,
  weight and bias addresses, the scaler (`rr[5]`) and eps (`cr[…][0]`)
  (`program_factory.cpp:254-270`). This is more robust than the siblings, which bake scaler and eps in
  as compile-time args.
* Tail blocks, CB balance across all 11 CBs, per-core partitioning, and the 4-tile DEST budget all check
  out.

**Findings** — see [M1](#m1--missing-cross-tensor-shape-validation-5-of-6-ops) (polynorm's variant is
the most consequential: neither the `C % 32` guard nor the weight-shape check lives in the device op)
and [M2](#m2--compute_kernel_hw_startup-called-mid-kernel-inside-acquired-dest-windows) (3× per output
tile). The `cb_scratch` aliasing is in [§8](#8-other-potential-issues-unproven).

---

## 7. `polynorm_bw`

### The gradient math is correct; two contract-level defects.

**Verified correct**

Analytic reference: for term `k` with `z_k = x^k`, `f_k = w_{3−k}`, `s_k = inv_rms_k`, `g_k = Σ x^k·dy`:
`dL/dx_i = Σ_k α_k·(dy_i − γ_k·x_i^k)·k·x_i^{k−1}` with `α_k = f_k·s_k`, `γ_k = s_k²·g_k/C`.
This is algebraically identical to the composite's `q_i·s − z_i·(Σ q z)·s³/C` form, with `f_k` folded
through `α` rather than `γ`.

The kernel implements exactly this (`kernel:471-521`): chain factors `1`, `2x`
(`add_binary_tile(reg1,reg1,reg1)`, `:496`) and `3x²` (`:516-517`) are all present and correct;
`sub_binary_tile(a,b,c)` is confirmed `dst[c] = dst[a] − dst[b]`, so all three
`dy − γ·x^k` subtractions have the right sign. `dL/dw_k = s_k·g_k`, `dL/db = Σ dy` ✓.

**The weight index mapping is correct in all five places** (reader col 0/1/2 → w0/w1/w2;
`prepare_weighted_inv_rms_for_row:262-264`; `emit_packed_partials_for_row:413-418` →
tiles `[dw0, dw1, dw2, db]`; `polynorm_bw.cpp:48-52` slices columns `0/32/64/96`; and the forward's
Horner chain). The tests use asymmetric weights `[0.2, 0.3, 0.5]` and compare `grad_w` elementwise, so
a swap would be caught.

The per-tile-row partials are placed at **column 0 of each row** by `REDUCE_ROW` / the matmul
row-reduce tile, and the host `ttnn::sum(dims {0,1,2})` reduces over `B,N,S` — with
`fill_implicit_tile_padding` zeroing padded rows first (§1), so `S % 32 ≠ 0` is safe. Accumulators are
correctly zeroed on the first tile (`first = (col == 0 && block_idx == 0)`, `:379` → `pack_reconfig_l1_acc(0)`).
CB balance, arg tables, per-core partitioning and the 4-tile DEST budget all check out.

### H1 — Fused backward returns FLOAT32 `dL_dw`/`dL_db`; both optimizers hard-require BFLOAT16

**Severity: High (latent — fires the moment `polynorm3` weights are optimized).**

`packed_partials` is created as FLOAT32:

```cpp
// metal/ops/polynorm_bw/device/polynorm_bw_device_operation.cpp:117-121
output_specs.emplace_back(
    ttnn::Shape({input_shape[0], input_shape[1], input_shape[2], 128U}),
    tt::tt_metal::TensorLayout(
        tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, tensor_args.input.memory_config()));
```

`ttnn::sum`, `ttnn::slice` and `ttnn::concat` all preserve dtype, so `metal::polynorm3_bw`
(`polynorm_bw.cpp:37-54`) returns **FLOAT32** `dL_dw` and `dL_db`. (Verified for `ttnn::sum`
specifically: `output_dtype` defaults to `std::nullopt` throughout the generic reduce path, and the
only dtype-forcing branch, `call_fast_nc`, is gated to `BFLOAT16`/`BFLOAT8_B` inputs —
`generic_reductions.cpp:483-487,496,612`.) `Tensor::add_grad` stores it verbatim
— the first-call path is a bare assignment with only a *shape* check, no dtype check and no cast
(`autograd/tensor.cpp:40-49`). `AdamW::step()` then passes the raw gradient straight through:

```cpp
// optimizers/adamw.cpp:84,100-101
auto gradients = theta_ptr->get_grad();
...
ttml::metal::adamw(param, gradients, exp_avg, exp_avg_sq, ...);
```

and the device op rejects it:

```cpp
// metal/optimizers/adamw/device/adamw_device_operation.cpp:81
// Gradient is always bf16
check_tensor(grad, "Gradient", tt::tt_metal::Layout::TILE, tt::tt_metal::DataType::BFLOAT16);
```

`check_tensor` raises `TT_FATAL` on a dtype mismatch. `SGDDeviceOperation` is identical
(`sgd_device_operation.cpp:59`).

**Triggering configuration:** any training step where a `polynorm3` weight or bias is a registered,
optimized parameter and `PolyNorm3BackwardVariant::Fused` is selected. **Behavior:** hard
`TT_FATAL("Tensor 'Gradient' must have data type 'BFLOAT16', but got 'FLOAT32'")` on the first
`optimizer.step()`.

**Why it is latent today:** `polynorm3` is referenced only in `ops/polynorm_op.{cpp,hpp}`, the tests, a
benchmark, and the nanobind binding — there is no `modules/` layer wiring it into a parameter dict yet.
The tests convert through `to_xtensor<float>()`, which erases dtype, and never call an optimizer.

**Secondary, and independently a bug:** the **composite** backward returns BFLOAT16
(`polynorm_op.cpp:109-116` — `scalar_sum` of a bf16 product). So the two variants of the *same public
API* silently disagree on output dtype, which also means `add_grad`'s accumulate branch
(`ttnn::add(m_grad, grad)`) would see mixed dtypes if a parameter ever received one of each.

*Fix:* cast to `input.dtype()` in `polynorm3_bw` before returning, or make the column extraction produce
bf16.

### H2 — Fused backward has no `C % 32` guard, and it is reachable

**Severity: Medium-High.**

The forward guards explicitly:

```cpp
// ops/polynorm_op.cpp:152-156
if (forward_variant == PolyNorm3ForwardVariant::Fused) {
    if (x.logical_shape()[-1] % 32U != 0U) {
        throw std::runtime_error(
            "polynorm3 fused forward currently requires C to be divisible by 32 (no tail-channel masking yet).");
```

`polynorm3_backward_variant` (`:230-240`) has **no equivalent check**, and neither does
`validate_on_program_cache_miss`, which checks only storage/layout/dtype/memory-layout. Unlike its five
siblings, `polynorm_*` has **no width-masking machinery at all** — no `mask_w`, no mask tile, no
`mask_tile` call.

**Three entry points bypass the forward guard:**

1. `ops::polynorm3(x, w, b, eps, PolyNorm3ForwardVariant::CompositeComparisonOnly,
   PolyNorm3BackwardVariant::Fused)` — a legal public combination, already used in-tree by
   `tests/benchmark/polynorm_fusion_benchmark.cpp`.
2. The Python binding, which exposes independent `fused_forward` / `fused_backward` flags
   (`nanobind/nb_ops.cpp:565-578`).
3. `ttml::metal::polynorm3_bw(...)` directly (exported through `metal/operations.hpp`).

**Exact wrong value.** To be precise about the mechanism: the *divisor* is not wrong —
`scaler = 1/logical_shape[-1]` (`program_factory.cpp:312`) correctly uses logical `C`, so with **zero**
tile padding the result is exactly right. The op is wrong when padding is non-zero, which nothing
enforces — and on this path it reliably is, because the composite forward's own output has
`out_pad = w0·norm(0) + w1·norm(0) + w2·norm(0) + b = b ≠ 0` in the padded channels, so the `dy` flowing
back has non-zero padding.

* `dy`-padding `q ≠ 0`: `dL/db = Σ_real dy + n_pad·q`. Instantiating the arithmetic with `dy ≡ 1` in
  both logical and padded lanes for `(1,1,32,100)` (`Wt = 4`, padded to 128, so 28 padded columns per
  row): `db = 32·100 + 32·28 = 4096` instead of `3200` — **+28 %**. (The `≡ 1` is chosen to make the
  ratio legible; the mechanism is the padded lanes entering an in-kernel reduction that runs over the
  full 128-wide tile, and only the *host*-side `ttnn::sum` over `S` gets the `fill_implicit_tile_padding`
  protection.)
* `x`-padding `p ≠ 0`: `Σx^{2k}` gains `Σ_pad p^{2k}`, so `s_k` is too small — corrupting `grad_x` *and*
  all three `dw_k`. Because the sum is over `x⁶`, a padding lane of magnitude 10 injects `10⁶` into
  `Σx⁶`, collapsing `inv_rms(x³)` and driving the cubic term to ~0 across the entire row.

*Fix:* move the `C % 32`, weight-shape and bias-shape checks into `validate_on_program_cache_miss`, where
every entry point sees them.

### L5 — `dL/db` uniquely round-trips through a bfloat16 CB

`dw0..dw2` stay in FLOAT32 CBs end-to-end (`cb_sum_x*dout`, `program_factory.cpp:198-203`). `dL/db` does
not: it is accumulated in FP32 (`cb_db_acc`) but then reduced **into the bfloat16 `cb_inv_rms_x` slot**:

```cpp
// kernel:583
reduce_sum_to_scalar(cb_db_acc, cb_inv_rms_x);   // cb_inv_rms_x is Float16_b (program_factory.cpp:206-207)
```

So every tile-row's `db` partial is quantized to 8 mantissa bits *before* the fp32 cross-row sum, while
the three `dw` partials are not. This is a pure slot-reuse artifact — `cb_inv_rms_x` happened to be free
after `prepare_weighted_inv_rms_for_row` popped it. Similarly, `γ_k` is stored in bf16
(`program_factory.cpp:214-219`) while `α_k` is stored in fp32 with the explicit justification "reused
across every Pass-2 tile" (`kernel:121`) — even though `γ` sits inside the cancellation-sensitive
`dy − γ_k·x^k` that the α/γ form was adopted to stabilize (`kernel:28-30`).

---

## 8. Cross-cutting findings

### M1 — Missing cross-tensor shape validation (5 of 6 ops)

Only **`rmsnorm_bw`** validates that gamma's shape matches the input
(`rmsnorm_bw_program_factory.cpp:176-189`) — and even there the checks live in `create()`, i.e. the
program factory, so they run **only on a program-cache miss**; since the hash does not cover gamma
(see [L2](#l2--program-hashes-omit-inputs-that-create-actually-depends-on)), a second call that changes
only gamma's shape skips them. The other five check only storage type, buffer non-null, DRAM, TILE
layout, BFLOAT16 and INTERLEAVED — never a *dimension*:

| Op | What is unchecked | Consequence |
|---|---|---|
| `rmsnorm_fw` | gamma shape (`device_operation.cpp:16-46`) | input `[1,1,32,4096]` + gamma `[1,1,1,64]` → reader issues `noc_async_read_page` for tile ids up to 127 against a 2-tile buffer |
| `layernorm_fw` | gamma / beta last dim vs input `C` (only `rank()==4`, `program_factory.cpp:196-202`) | same: reads `Wt` gamma tiles derived from the *input*'s width |
| `layernorm_bw` | gamma, **and mean/rstd row count** (`device_operation.cpp:14-74`) | `mean`/`rstd` are indexed at tile `r` for `r < total_rows` derived solely from the input |
| `polynorm_fw` / `polynorm_bw` | weight rank/shape *and* `C % 32` | a `[3]` or `[1,1,3,1]` weight silently yields `w1 = w2 = 0`, degrading PolyNorm3 to `w0·norm(x³) + b` |

The only guards are one layer up: `ops/rmsnorm_op.cpp:36` uses a plain `assert()` (compiled out under
`NDEBUG`), and `ops/polynorm_op.cpp:30-55` has real runtime checks — both bypassed by direct
`ttml::metal::*` / `ttnn::prim::*` / nanobind calls. `ops::layernorm` has no check at all; it is safe
only because `LayerNormLayer` constructs gamma and beta from the same `features`.

Failure mode is silent garbage or a NoC fault, not a clean error.

### M2 — `compute_kernel_hw_startup` called mid-kernel inside acquired DEST windows

Every one of the six kernels violates this API's explicit contract, and the in-tree `TODO(#52395)`
comments acknowledge it:

> "it is unsafe to call this function in the middle of a kernel execution. This function should be
> called only once at the beginning of the kernel, before any other calls to Compute API are made …
> may cause race conditions and undefined behavior which can be hard to debug."
> — `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:37-41`

| Op | Sites | Frequency |
|---|---|---|
| `polynorm_bw` | `kernel:131` (via `bcast_col_to_reg`), called at `:246`, `:292`, `:472`, `:484`, `:503` | **3× per output tile** |
| `polynorm_fw` | `kernel:202`, `:215`, `:225` | **3× per output tile** |
| `layernorm_bw` | `kernel:504`, `:516` | 2× per row |
| `rmsnorm_bw` | `kernel:150` | 1× per row |
| all six | `init_sfpu(...)` immediately *before* `compute_kernel_hw_startup(...)` | once per kernel |

**Proven cost** (independent of the correctness question): the MATH half expands to
`_llk_math_pack_sync_init_` (`llk_math_common.h:113-132`), which does `tensix_sync()`, then
`while (semaphore_read(MATH_PACK) > 0) {}` — a **full drain of the math→pack pipeline** — then
`TTI_SEMINIT` and `reset_dest_offset_id()`. The PACK half adds another `tensix_sync()` plus packer
offset re-init. For `polynorm_bw` on a `C = 8192` row that is ~768 pipeline drains *per row*, and it
pins both threads to DEST half 0, defeating double-buffering entirely.

**Correctness:** I traced the MATH/PACK `dest_offset_id` reset and it appears self-consistent — both
threads reset their own counter inside the same call, the MATH side first drains to semaphore 0, and
because the reset happens at the same point in every iteration the two threads stay pinned to the same
half. I am **not** claiming a live miscompute. But the code runs outside its documented contract on the
hot path of all six ops.

**Secondary effect of `init_sfpu` preceding the startup:** `unary_op_init_common` ends with
`_configure_unary_preserve_zero_flag_state_()`, whose in-place comment says it must be "the last writer"
after `hw_configure`. Running `compute_kernel_hw_startup` afterwards resets that flag to the
operand-driven default, so bf16 `−0.0` is no longer preserved through SFPU ops. Immaterial for these
float-only norm kernels; noted for completeness.

### M3 — `1/C` reduce scaler is truncated, not rounded, to bf16

`metal/common/program_utils.hpp:21-25`:

```cpp
inline uint32_t pack_two_bfloat16_to_uint32(float value) {
    uint32_t uint32_data = std::bit_cast<uint32_t>(value);
    uint32_t casted_uint16_data = uint32_data >> 16U;   // truncate, no round-to-nearest
    return casted_uint16_data | (casted_uint16_data << 16U);
}
```

The shift drops the low 16 mantissa bits (round-toward-zero), so the error is **systematic and
one-sided**, not noise: `|1/C|` is always too small. Used by `rmsnorm_fw:157`, `rmsnorm_bw:226`,
`layernorm_fw:240`, `layernorm_bw:249`. (`polynorm_*` is unaffected — it uses an fp32 bit-cast scaler.)

Worked values:

| `C` | exact `1/C` | truncated | scaler error | effect |
|---|---|---|---|---|
| 48 / 96 / 384 / 3072 / 5120 | — | — | **−0.3906 %** | rmsnorm output **+0.1959 %** |
| 768 | 0.00130208 | 0.00129700 | −0.3906 % | as above |
| 1023 | 0.00097752 | 0.00097656 | −0.0977 % | +0.0489 % |
| 64 / 1024 / 4096 | exact | exact | 0 | 0 |

For **rmsnorm** the result is a uniform scale error on the whole output (mean too small → rms too small
→ `1/rms` too large), and the returned `rms` inherits it, propagating into `rmsnorm_bw`. Magnitude is
below bf16's own ~0.39 % output quantization and, being a uniform scale, is largely absorbed by the
learned `gamma` — but it is a *bias*, not noise, so it does not average out.

For **layernorm** the same factor scales both `mu` and `var`; the `var` half largely cancels in `y`
(rstd absorbs it), but the `mu` half does not: `y = (x − mu(1+δ))·rstd`. For zero-centred data
`mu ≈ 0` and this is negligible — which is why the tests do not see it — but for inputs with a DC
offset it becomes co-dominant with bf16 input quantization.

Forward and backward use the *same* truncated constant within each op, so the gradient is the exact
gradient of the *implemented* forward; the bias is versus the mathematical definition. Fix is one line:
round-to-nearest-even before the shift.

### L2 — Program hashes omit inputs that `create()` actually depends on

None of the six ops defines `validate_on_program_cache_hit`, and every `compute_program_hash` covers
only the *input* tensor plus the operation attributes. Not hashed, but consumed by `create()`:

* every buffer's `buffer_type()` — `TensorAccessorArgs` bakes DRAM-vs-L1 into compile-time args, while
  the `TT_FATAL(... == BufferType::DRAM ...)` checks live inside `create()` and therefore run **only on
  a cache miss**;
* the auxiliary tensors' shapes/dtypes/memory configs (gamma, beta, mean, rstd, dL_dout, weight, bias);
* the presence of `preallocated_*` outputs.

**Triggering configuration:** call with a DRAM input `[1,1,32,1024]` bf16 (caches the program), then
again with an identical logical shape/dtype but an **L1-interleaved** input or gamma. Identical hash →
cache hit → `create()` skipped → DRAM-baked accessors applied to an L1 address. Unreachable from
tt-train today (everything is DRAM-interleaved), but it compounds M1: a cached program built for one
gamma can be replayed against an incompatible one with no cache miss and no validation.

*Fix:* move the DRAM and shape checks into `validate_on_program_cache_miss`, which the framework re-runs
on hits (`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:229-235`).

### L3 — Wasted work and dead allocations

* `ops/layernorm_op.cpp:89-93` allocates `mean` (`core::empty`) and `rstd` (`ttnn::empty_like`), never
  passes them to `layernorm_fw` (which takes no preallocated stats), and unconditionally overwrites both
  at `:99-100`. Two dead DRAM allocations per layernorm forward. The pattern was copied from
  `layernorm_moreh` (`:32-47`), where the tensors *are* passed through.
* `metal::layernorm_bw` (`layernorm_bw.cpp:40-43`) unconditionally reduces **both** dgamma and dbeta
  components, and the device op unconditionally allocates and fills a full `[B,N,S,C]`
  `dbeta_components` — even when `layernorm(x, gamma, std::nullopt)` discards `res[2]`. For
  `(3,1,273,8462)` bf16 that is ≈14 MB written and fully reduced, then thrown away.
* `rmsnorm_fw`'s reader re-streams the entire gamma row from DRAM **per row** in two of its three L1
  tiers (`reader:70`, `:78`), and `cb_input`'s capacity equals exactly `Wt` in the fitting tiers, fully
  serializing reader and compute.
* `polynorm_fw`'s `cb_input_pass_1/2` and `cb_output` are sized `block_size` (not `2*block_size`), so
  the reader cannot run a block ahead of compute.

---

## 9. A defect in the in-file "reference" implementation

Not one of the six ops in scope, but directly relevant to anyone validating them:

**`composite_layernorm` — the pure-TTNN reference living beside the fused op — is the one with
catastrophic cancellation**, not the kernel.

```cpp
// ops/layernorm_op.cpp:134-144
auto tensor_squared = ttnn::square(tensor->get_value());
...
auto variance = ttnn::subtract(mean_squared, ttnn::square(mean));
```

`ttnn::square(x)` materializes a **bf16** tensor. For `x ≈ 100 ± 1` its values are ≈10⁴ where the bf16
ulp is 32, while the true variance is 1 — so `E[x²] − E[x]²` is pure noise (±32 against a true value
of 1), regardless of the `ComputeKernelConfig::precise()` accumulation inside `moreh_mean`. Anyone using
`composite_layernorm` as the golden for a large-magnitude regression test would see the *correct* fused
kernel fail against a *broken* reference. Use the xtensor reference in
`layernorm_fw_fused_op_test.cpp:17-47` (which correctly uses the two-pass form) instead.

---

## 10. Other potential issues (unproven)

These are real observations that I could not prove cause incorrect behavior. They are here, not above,
deliberately.

**O1 — `layernorm_fw`'s `cb_sum` / `cb_variance_sum` are declared bf16 but sized fp32, and this is
deliberate.** `layernorm_fw_program_factory.cpp:288-289,297-298` pass `default_data_format`
(`Float16_b`) with `float32_single_tile_size_bytes` (4096) as the page size, while `fits_in_l1_check`
budgets fp32 for exactly these two and the sibling `rmsnorm_fw` declares its equivalents
`tt::DataFormat::Float32`. This looks unambiguously like an unfinished change — **and it is not.**
Commit `94743881d6c` (#53215) records that changing them to `Float32` was **retracted** (`be7e3e2584e`)
because it made end-to-end nanogpt training diverge (loss 2.5 → 10) while every unit suite stayed green.

So the current state is intentional, and the naive fix is known-harmful. What remains genuinely open is
*why*: an fp32 CB feeding `matmul_tiles(cb_sum, cb_scaler)` puts fp32 data into **SrcB**, which is only
19 bits wide (`bcast.h:45-46`: "32bit formats are implemented using unpack to dest, since SrcB is only
19bits wide"), and this call site has no unpack-to-dest path. **Hypothesis (unproven):** the fp32 format
made the matmul row-reduce *wrong*, not merely imprecise. That would be a latent LLK-contract bug
affecting anyone who tries the same "precision improvement". Worth a dedicated investigation; needs
hardware. Meanwhile the cost of the current state is 4 KB/core of wasted L1 plus row-partial sums
stored at bf16 — whose numeric impact I estimated as ≈0.11 % relative error in the mean and
`0.00113/√N` absolute in `x̂`, i.e. negligible.

**O2 — `reduce_uninit()` is called before the pack, forfeiting the packer's zero-mask.** In
`rmsnorm_fw_kernel.cpp:293-330` and `polynorm_bw_kernel.cpp:190,221` the order is `reduce_init` →
`reduce_tile` → `reduce_uninit()` → SFPU → `pack_tile`. Per `reduce.h:44-52`, the "everything outside
column 0 is zero" guarantee is a *packer* property that only holds while the reduce mask is live, so the
packed tiles carry `sqrt(eps)`-derived values (≈`1/sqrt(eps)` after the reciprocal) in columns 1–31
rather than zeros. **Currently harmless** — every consumer reads column 0 only, via `bcast<COL>`,
`mul_tiles_bcast_cols`, or the host's `slice` at `k*32` — and TTNN's own layernorm does the same thing
(`ttnn/.../compute/layernorm.cpp:255-271`). It silently invalidates the "scalar tile" invariant the
comments rely on, and would become live the moment anyone full-tile-multiplies two of these tiles. One
sub-audit speculated this could produce NaN from *stale* DEST; that is **wrong** — DEST is zeroed at
every acquire (§1), so the values are deterministic, not garbage.

**O3 — `reduce_tile<SUM>` is still used where four sibling ops abandoned it.** `rmsnorm_fw:299-307`
and `polynorm_bw` (for all `C > 128`) use `reduce_tile`, while `rmsnorm_bw`, `layernorm_bw`, `softmax`
and `cross_entropy_bw` all migrated to a `matmul_tiles`-with-ones workaround, citing in-code:
> "Currently, there is a bug in reduce_tile that causes precision issues. To avoid this, we use a
> workaround of matmul with appropriate scale." — `rmsnorm_bw_kernel.cpp:217-219`

and `dataflow_utils.hpp:203-205` ("used to avoid the precision loss observed when using the reduce_tile
operation"). `rmsnorm_fw` is the only op combining `reduce_tile` with a **bf16** scaler feeding an
**fp32** accumulator. Notably, `polynorm_bw` has the matmul path implemented
(`row_reduce_sum_to_reg`) but gates it to `Wt ≤ 4` — so every realistic model width takes the
`reduce_tile` branch. **Missing evidence:** the magnitude of the `reduce_tile` defect (none of the three
in-tree comments names a root cause) and a hardware A/B. Nightly tolerances (`rtol = atol = 1e-2`) are
loose enough to hide a meaningful regression.

**O4 — `polynorm_fw`'s reader aliases its scratch CB onto `cb_w0`.**
`reader_polynorm_fw_interleaved_start_id.cpp:43` sets `cb_scratch = tt::CBIndex::c_3`, which **is**
`kW0CbIndex`. `read_bfloat16_scalar_from_tile` performs real `cb_reserve_back`/`push_back`/`pop_front`
on it, so the reader momentarily publishes a *raw weight tile* on `cb_w0` while the compute kernel is
waiting on it. I traced this and it is **safe today**, for three independent reasons: `cb_w0` is exactly
1 page (`program_factory.cpp:138-139`) so four scratch cycles wrap the write pointer back to base; the
compute's read pointer is still at base; and decisively, the compute blocks at
`cb_wait_front(cb_w1, 1)` / `cb_wait_front(cb_w2, 1)` (`kernel:259-260`), which the reader pushes
*after* filling `cb_w0`. If any of those changes — e.g. someone double-buffers `cb_w0` — the compute
would copy the raw weight tile instead of the broadcast tile; element `[r][0]` is `w[0]` only for
`r = 0`, so **31 of every 32 output rows would collapse to `bias`** with row 0 correct. Silent, and no
test would localize it.

**O5 — `matmul_init` is used without `compute_kernel_hw_startup<SrcOrder::Reverse>`.** `matmul.h:83-84`
states matmul needs `SrcOrder::Reverse`; `layernorm_fw`, `layernorm_bw`, `rmsnorm_bw` and `polynorm_bw`
all call the default `Regular` form. The *formats* end up correct because each kernel issues a reversed
`reconfig_data_format` before every matmul, but the SrcOrder-sensitive tile/face-dimension state is from
the Regular mapping. Benign for uniform 32×32 tiles; unproven for any future non-standard tile config.

**O6 — Reference-type `tensor_args_t` members.** `rmsnorm_fw`, `polynorm_fw` and `polynorm_bw` declare
their input tensors as `const ttnn::Tensor&` (the other three use values). I verified this is **not** a
dangling hazard: every framework layer takes `const tensor_args_t&`, the program cache stores only
`MeshWorkload + shared_variables_t`, there is no deferred-execution path, and the referents are either
long-lived `AutocastTensor` members or local copies alive across the call. Stylistic inconsistency only.

---

## 11. Test coverage gaps

Ranked by what a new test would actually buy.

1. **`core_group_2` is never exercised — in any of the six ops.** Every test shape yields a tile-row
   count that is either `< 64` or an exact multiple of 64 (rmsnorm: 1,2,16,64,512,1024; layernorm fw/bw:
   1,2,7,265,256; polynorm: 1,8,64,128,1024). On an 8×8 grid `core_group_2` is therefore **empty in
   every test**, so the second compute kernel and the entire remainder path are dead in CI. Worse, the
   coverage is *grid-dependent*: on a 56-core part some of those counts would hit group 2 — so whether
   this path is tested at all is accidental. **Add one shape per op with a tile-row count that is not a
   multiple of the grid** (e.g. `{1,1,2080,C}` → 65 rows).
2. **No end-to-end fused-forward → fused-backward test for layernorm or rmsnorm.** The `layernorm_bw`
   test feeds `mean`/`rstd` built from the fp32 xtensor reference, never the forward's bf16 outputs, so
   the stats handoff is completely unguarded. #53215 records that this exact gap let a forward precision
   regression through every unit suite while breaking e2e training (O1). A test comparing
   `ops::layernorm` against `ops::composite_layernorm` end-to-end (dx, dgamma, dbeta) is the single
   highest-value addition here.
3. **`layernorm_bw` never tests `mask_w == 0`.** All five `C` values (20, 33, 8462, 8191, 213) give a
   non-zero `mask_w`, so `DO_MASK_W` is always defined and the `do_mask_w == false` branch of both
   row-sum functions (`kernel:127-130`, `:283-286`) **never executes** — even though every real model
   width (768, 1024, 2048, 3072, 4096) takes exactly that path. Add `C = 1024`.
4. **`polynorm_bw`'s reachable bypass is untested.** No test uses
   `(CompositeComparisonOnly, Fused)` — the combination that makes H2 live — and the only ragged-`C`
   test (`{1,1,2,100}`) is an `EXPECT_THROW` satisfied by the *forward* guard. No test calls
   `metal::polynorm3_fw` / `ttnn::prim::ttml_polynorm3_*` directly, which is where M1 bites.
5. **No dtype assertion anywhere on the returned gradients.** H1 is invisible because every test
   converts through `to_xtensor<float>()` and none calls an optimizer.
6. **No large-magnitude or non-zero-mean inputs.** Every test in all four files draws `x ~ U(−1,1)`, so
   `mu ≈ 0` and `|x| < 1`. This is precisely the regime that hides M3 (scaler truncation), that cannot
   distinguish the two-pass variance from `E[x²]−E[x]²`, and that never stresses `Σx⁶` in polynorm. A
   case at `x ≈ 100 ± 1` would be the highest-value numerical addition.
7. **Padding contents are never adversarial.** All inputs come from `core::from_xtensor`, which
   zero-pads, and `core::to_xtensor` slices back to the logical shape — so padded lanes are
   structurally unobservable and the "padding is zero" invariant that O4, H2 and several masking
   arguments lean on is never tested.
8. **`layernorm_fw`'s mean tolerance is vacuous.** `layernorm_fw_fused_op_test.cpp:124` uses
   `atol = 5e-2`, while the true row mean of `U(−1,1)` data has magnitude `≈1/√(3C) ≈ 0.02` for
   `C = 512` — **smaller than the tolerance**. A kernel returning all-zeros for `mean` would pass.
9. **`rmsnorm_fw`'s second output is never checked at all** — no test reads `rmsnorm_fw_result[1]`,
   asserts its shape, or validates it against `sqrt(mean(x²)+eps)`. It is exercised only transitively.
10. **No program-cache tests.** No test runs the same shape twice with freshly allocated tensors (which
    would exercise `override_runtime_arguments`), or with a different memory config (L2), or with
    different `polynorm` weights across a cache hit.
11. **No gradient-accumulation test** for any of the six ops — `add_grad`'s `ttnn::add` branch is never
    entered, so a double-counting or dtype-mixing bug in the second backward would be invisible.
12. **Never tested:** `N > 1` for rmsnorm/layernorm_bw; `Wt % block_size == 0` for layernorm_bw
    (`Wt mod 3` is 1 or 2 in all five cases); `beta_opt == nullopt`; `return_mean_rstd = false`;
    `return_intermediates = false`; all `preallocated_*` paths; `epsilon = 0`; any negative test for
    rank/layout/dtype/memory-config rejection.
13. `polynorm_op_test.cpp:207-235` — `BackwardKernelVariant` has one enumerator and
    `run_backward_kernel_variant` ignores its `variant` parameter entirely, so the loop at `:300` is a
    no-op. All assertions are `EXPECT_*`, so a forward failure cascades into the backward.

---

## 12. Hypotheses tested and disproved

Recorded so they are not re-raised. Each looked like a bug on first read.

| Hypothesis | Why it is wrong |
|---|---|
| `reconfig_data_format(cb_scaler, cb_data)` before `reduce_init`/`matmul_init` has swapped operands | **Required** by the API: `reduce.h:66-70` mandates the swapped form for `REDUCE_ROW` SUM; `matmul.h:83-84` maps `in0 → SrcB, in1 → SrcA` |
| `matmul_tiles` / `reduce_tile` accumulate onto stale DEST (no zeroing before them) | The packer `ZEROACC`s the whole DEST half on every `tile_regs_release()` (`llk_pack_common.h:34-49`) |
| `layernorm_bw`'s `compute_dy_gamma_sum` forgets to accumulate across `Wt` | FPU ELWMUL **accumulates** into DEST; verified from the LLK MOP and a Wormhole-runnable gtest with an accumulate golden |
| Padded rows (`S % 32 ≠ 0`) pollute dgamma / dbeta / dw / db | `ttnn::sum` calls `fill_implicit_tile_padding(input, 0)` before reducing (`generic_reductions.cpp:569-576`) |
| `layernorm_op.cpp:86` binds `const auto& beta_val` to a dangling temporary | The conditional yields a **prvalue**; `const auto&` lifetime-extends it |
| `layernorm_fw`'s `mask_register` (2) aliases `mean_register` (2) in the variance pass | The clobber happens only on the **last** loop iteration, after the mean's final use; the next row re-loads it |
| `polynorm` swaps `w0` ↔ `w2` | The mapping is correct and consistent across all five places (reader, coefficient prep, partial packing, host column extraction, forward Horner chain) |
| `layernorm_fw` uses the unstable `E[x²] − E[x]²` | It uses the stable two-pass form. The *composite reference* in the same file is the unstable one (§9) |
| `rmsnorm_fw`'s rms tensor can contain NaN in padded columns | Follows from the disproved "stale DEST" premise; the values are `1/sqrt(eps)`, deterministic and finite |
| `rmsnorm_bw`'s writer never pops `cb_dL_dgamma_components` | `write_tiles_by_row<UseBarrier=true>` pops internally; `dL_da` uses `false` + an explicit pop. Both balanced |
| `rmsnorm_bw`'s reader double-pushes input/dL_out | `UseBarrier=false` skips **both** the barrier and the push |
| A zero-work core executes `cb_pop_front(cb_gamma, Wt)` on tiles never pushed | `split_work_to_cores` clamps `target_num_cores` to the unit count — zero-work cores do not exist |
| `polynorm_fw`'s fp32 scaler in SrcA is a Tf32/`MOVD2B` hazard | That workaround path is `"Only used for MAX pool"`; REDUCE_ROW SUM takes the MVMUL path |
| `layernorm_fw`'s zero-size dummy buffer (`return_mean_rstd=false`) is illegal | `Buffer::create` short-circuits at size 0 and `TensorAccessorArgs::append_to` still emits the same arg count |

---

## 13. Residual uncertainty

* **No hardware was used.** Every finding above is derived from source. H1 (the FLOAT32 gradient dtype)
  and H2 (the missing `C % 32` guard) are provable from code alone and do not need hardware. M2's
  *performance* cost is provable from the LLK; its *correctness* is not settled either way. M3's
  arithmetic is exact.
* **O1 is the largest open question.** The retracted fp32-stats-CB change is a documented empirical fact
  (e2e loss 2.5 → 10) with no root cause on record. My SrcB-width hypothesis is a hypothesis. Anyone
  touching `layernorm_fw`'s intermediate CBs should treat that as a live landmine.
* **O3 (the `reduce_tile` precision defect) is asserted by three separate in-tree comments but never
  quantified anywhere.** Two of the six ops still depend on it for all realistic widths.
* The `ELWMUL` accumulate verdict rests on the LLK MOP structure plus a Wormhole-runnable gtest
  (`unit_tests_llk --gtest_filter="*MultiTileMulDestAcc*"`) that I read but did not execute. One
  in-tree inconsistency is worth noting: the fuser golden models disagree by architecture — the
  Wormhole model treats ELWMUL as accumulate (agreeing with this verdict), while the Blackhole and
  Quasar models treat it as overwrite.
