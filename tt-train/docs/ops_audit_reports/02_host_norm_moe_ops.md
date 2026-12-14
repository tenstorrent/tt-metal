# AutoDebug — Proactive correctness audit: tt-train normalization + MoE/activation ops

**Scope for this run:** `layernorm_op`, `rmsnorm_op`, `polynorm_op`, `swiglu_op`,
`moe_ffn_swiglu_op`, `moe_group_op`, `moe_ungroup_op` (host autograd ops under
`tt-train/sources/ttml/ops/`, plus the `metal/ops/` device ops they lower to).

**Method:** inspection only — no hardware. Every claim below is grounded in `file:line`
evidence. Where a claim would need a device run to settle, it is marked and moved to
*Other Potential Issues*.

**Repo state:** `/Users/jmalone/work/tt-metal`, branch `jmalone/async-rl` @ `4f221dfb62d`.

---

## Executive summary

No bug was found that makes a *default-configured* tt-train training run numerically
wrong. What the audit did find, ranked below. To help triage, the findings fall into four
kinds:

* **Fires on correct usage:** #1 (an opt-in config path), #3, #10, #12, #13.
* **Fires on correct-but-unguarded usage** — a legal input shape the op neither supports
  nor rejects: #2, #7.
* **Validation gap** — turns a *caller* mistake into silent corruption instead of a clean
  error: #5, #6, #8.
* **Latent** — proven defect that cannot fire in the current tree: #4, #11.
  (#9 is documentation that contradicts the code.)

| # | Severity | Op | Finding |
|---|---|---|---|
| **1** | **High** | layernorm | `composite_layernorm` computes variance as `E[x²]−E[x]²` in **bf16** — the unstable one-pass form. The fused path uses the stable two-pass form, so `use_composite_layernorm` silently changes numerics; a hand-verified 32-lane input drives the variance to **−64 → `rsqrt` → NaN**. |
| **2** | **High (latent)** | swiglu | `flatten_leading` uses the *unchecked* `Tensor::reshape` (raw view) where the sibling path uses the guarded `ttnn::reshape`. For `S%32≠0` **and** `B·N>1` the weight gradients silently drop tokens and ingest nonzero tile-padding rows. |
| **3** | **High** | polynorm | The fused backward returns **FLOAT32** `dL_dw`/`dL_db` (the composite returns bf16). `add_grad` only checks shape, so the first `optimizer.step()` hard-fails: *"Gradient must have data type BFLOAT16, but got FLOAT32"*. Blocks any real training use of the op. |
| **4** | **High (latent; blocks a known-wanted fix)** | layernorm | The fused forward's compute kernel configures the unpacker data formats **once**, for the matmul-reduce phase only, and never per phase — its three eltwise/broadcast phases run with the matmul's operand-format configuration. Correct today *only* because all 13 of its CBs are bf16. This is a concrete candidate root cause for the *documented but undiagnosed* nanogpt divergence recorded in the revert `be7e3e2584e` (loss 2.5→10), and it must be fixed before the forward's stats precision can be raised. |
| **5** | **Medium-High** | moe_ungroup | `moe_ungroup` validates every shape *relative to* `t_cap`/`h`/`e_local` but never checks `d·b·s` against the index range `plan` contains, and the writer dereferences `plan` unbounded → **out-of-bounds DRAM read *and write*** (silent corruption of the next allocation), not a clean error. Worst consequence of any finding here. |
| **6** | **Medium-High** | layernorm, rmsnorm | Neither fused **forward** validates that `gamma`/`beta`'s `C` matches the input's `C`; the readers read `Wt` gamma pages derived from the *input* width → out-of-bounds DRAM pages consumed as gain/shift. For LayerNorm nothing catches it in either direction. |
| **7** | Medium | polynorm | The fused **backward** has no `C % 32` guard although the fused forward rejects it, and the BW kernel has no tail masking — so `composite-fwd + fused-bwd` (a first-class benchmark mode, and independent kwargs in Python) silently corrupts `dL_db`, `dL_dw` and `dL_dx`. |
| **8** | Medium | moe_ffn_swiglu | Only `w_gate[0]`'s inner dim is validated. `variable_matmul` accepts `K_w ≤ K_in` and silently truncates the reduction, so a per-expert weight with a short contraction dim produces a wrong forward and wrong gradients with **no error**. |
| **9** | Medium | moe_ungroup | `moe_ungroup_op.cpp:61-63` states the opposite of what the kernel does. The contract it misstates is exactly the one `moe_ffn_swiglu_op.hpp:19-22` depends on to keep six gradients NaN-free. |
| **10** | Medium | layernorm | `layernorm_moreh` **throws on every call** — it passes rank-4 `[B,N,S,1]` stats where `moreh_layer_norm` now requires rank-3 `[B,N,S]` (validation added downstream in #46068). It is also the only op in scope that omits `gamma`/`beta` from its autograd links. Fully dead code — recommend deleting it. |
| **11** | Medium | swiglu, moe_ffn_swiglu | The grad lambdas are not re-runnable (moved-from / deallocated / in-place-clobbered captures). `retain_graph=true` is a first-class API; **no in-tree caller passes `true`** (all 14 call sites pass `False`). |
| **12** | Low-Med | all four norm kernels | `1/C` is packed to bf16 by **truncation**, not round-to-nearest → a one-sided `−0.39%` scaler error for every non-power-of-two `C` (384, 768, 1536, 3072, 5120). ttnn's own `moreh_mean` rounds, so the fused and composite paths are systematically offset from each other. |
| **13** | Low-Med | moe_group, moe_ungroup | `ones_gs`/`dummy_scores` use `ttnn::full`/`ttnn::zeros` on a raw shape, which resolves to a **host** `std::vector` + `std::fill` + H2D copy every backward step (and `ones_gs` is built *before* both early-return guards). Makes the MoE backward non-trace-capturable. |
| **14** | Test gaps | all | The two MoE autograd wrappers have **no** backward test on any arch; `moe_ffn_swiglu` is Blackhole-gated; SwiGLU/MoE backwards use an all-ones output grad; the rmsnorm fused-vs-composite backward parity check is numerically vacuous at realistic shapes; the production `layernorm_bw` branch (`mask_w == 0`, i.e. every real GPT-2 width) is never compiled by a test; no gradient-accumulation test exists for any of the 7 ops. |

---

## Per-operation findings

### 1. `layernorm_op` — `composite_layernorm`

**BUG — unstable one-pass variance in bf16.**

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/layernorm_op.cpp:123-147`

```cpp
auto mean = core::zeros(shape, &ctx().get_device(), tensor->get_value().dtype());   // :124  → BFLOAT16
ttnn::moreh_mean(tensor->get_value(), 3, true, ..., mean, ..., precise());          // :125
auto tensor_squared = ttnn::square(tensor->get_value());                            // :134
auto mean_squared  = core::zeros_like(mean);                                        // :135  → BFLOAT16
ttnn::moreh_mean(tensor_squared, 3, true, ..., mean_squared, ..., precise());       // :136
auto variance = ttnn::subtract(mean_squared, ttnn::square(mean));                   // :144
auto rstd     = ttnn::rsqrt(ttnn::add(variance, eps));                              // :147
```

**Root cause.** `Var = E[x²] − E[x]²` is the *naive/one-pass* variance. Both operands are
**bf16 device tensors** — `get_value()` defaults to `PreferredPrecision::HALF`
(`autograd/tensor.hpp:39`) and `AutocastTensor::get_tensor` returns/creates the bf16 slot
(`autograd/autocast_tensor.cpp:61-66`), so `dtype()` at line 124 is always `BFLOAT16`
regardless of the parameter's storage dtype. The `precise()` compute config makes the
*accumulation* fp32, but `mean` and `mean_squared` are rounded to bf16 **before** the
subtraction, which is where the cancellation happens.

The fused path does **not** do this. `metal/ops/layernorm_fw/device/kernels/compute/layernorm_fw_kernel.cpp:170-220`
implements the stable two-pass form:

```
// Step 2a: Compute variance = (1/N) * sum((x - mean)^2)
sub_binary_tile(target_register, mean_register, target_register);   // :195  (x - mean)
...                                                                  // :197  square
```

So the two paths are **not** numerically equivalent, which contradicts what the
`use_composite_layernorm` toggle implies (`models/gpt2.cpp:173-174`, `models/gpt2.hpp:41`,
`modules/layer_norm_module.cpp:27-29`, and the Python mirror at
`sources/ttml/ttml/models/nanogpt/__init__.py:144`).

**Error magnitude.** bf16 has an 8-bit significand → max relative rounding error `2⁻⁸`.
With `μ = E[x]`, `σ² = Var`, `r = |μ|/σ`:

```
abs err(Var) ≈ (μ²+σ²)·2⁻⁸  +  2μ²·2⁻⁸   ≈  3μ²·2⁻⁸       (μ ≫ σ)
rel err(σ²)  ≈ 3r²/256
```

| `r = |mean|/std` | relative error in the variance |
|---|---|
| 1 | ≈ 1 % |
| 3 | ≈ 10 % |
| **≥ 9.2** | **≥ 100 % — variance can round to 0 or go negative** |

**Triggering configuration → NaN (arithmetic verified by hand, every intermediate exact).**
`C = 32`, one row, `γ = 1`, `β = 0`, `eps = 1e-6`, bf16: **15 lanes = `100.0`, 17 lanes =
`100.5`** (both exactly representable — bf16 spacing at 100 is `2⁶·2⁻⁷ = 0.5`).

| step | value | bf16 result |
|---|---|---|
| `100.0²` | 10000 | **9984** (spacing at 2¹³ is 64; 9984 is 16 away vs 10048 at 48) |
| `100.5²` | 10100.25 | **10112** |
| `E[x²] = (15·9984 + 17·10112)/32` | 10052 | **10048** |
| `E[x] = (15·100.0 + 17·100.5)/32` | 100.265625 | **100.5** |
| `E[x]² = 100.5²` | 10100.25 | **10112** |
| `variance = 10048 − 10112` | — | **−64** |
| `rstd = rsqrt(−64 + 1e-6)` | — | **NaN** |

There is no `abs`/`clamp` before the `rsqrt` (`:147`), so the entire output row becomes NaN
and propagates into `dx`, `dgamma` and `dbeta` (the backward reuses the captured `rstd` at
`:203`) — and from there into every downstream layer and the optimizer state.

**Mirror case — no NaN, but ~1000× wrong.** 16 lanes `100.0` + 16 lanes `100.5`:
`E[x²] → 10048`, `mean → 100.0` (tie-to-even), `mean² → 9984`, so
`variance = +64` versus the true `0.0625`; `rstd = 0.125` instead of `4`, and
`x̂ ∈ {0, 0.0625}` instead of `{−1, +1}`. This violates the op's own invariant asserted at
`tests/ops/layernorm_composite_test.cpp:63` (`EXPECT_NEAR(exp_var, 1.F, 3e-2)`) by ~1000×.

A smoother variant: `C = 64`, `x_j = 8 + n_j`, `n_j ~ N(0, 0.25²)` (`r = 32`) gives
`E[x²] = 64.0625 → 64.0` and `E[x]² = 64.0` exactly, so `variance = 0` and
`rstd = 1/sqrt(1e-6) = 1000` versus the true `4` — **output 250× too large**.

The backward captures the same `mean`/`rstd` (`:157`), so forward and backward are
*self-consistently* wrong — a gradient check against this forward would pass.

**Why the test doesn't catch it.** `tests/ops/layernorm_composite_test.cpp:36-37` draws
`uniform(-1, 1)` → `μ ≈ 0`, `r ≈ 0`, error `≈ 4·10⁻⁵`. The backward test (`:75`) uses
`{0,1,2}` (`r = 1.22`) with tolerances `3e-2 … 6e-2`, ~30× the effect. The assertion at
`:62-63` (`mean ≈ 0`, `var ≈ 1`) is precisely the check that *would* fail on
nonzero-mean input, but it is only ever run on zero-mean input.

**Reachability.** Every shipped config sets `use_composite_layernorm: false`
(`configs/model_configs/*.yaml`), so this is an opt-in experimental path, not a default.
It is reachable from C++ (`models/gpt2.cpp:107-109`), from Python
(`ttml/models/nanogpt/gpt_block.py:50-55`), and directly via the nanobind binding
(`nanobind/nb_ops.cpp:188-195`).

**Fix.** Allocate `mean`/`mean_squared` as `FLOAT32`, or (better) compute
`Var = mean((x − mean)²)` to match the fused kernel.

---

### 2. `layernorm_op` — `layernorm` (fused) and `layernorm_moreh`

**BUG (validation) — gamma/beta `C` is never checked against the input's `C`.**
See the shared finding **§3 below**; for LayerNorm neither direction catches it.

**BUG — the fused forward's compute kernel configures the unpacker data formats exactly
once, for one phase, and never re-establishes them; it is only correct because all 13 of
its CBs happen to share one format. This is a concrete candidate root cause for the
documented, still-unexplained nanogpt divergence in `be7e3e2584e`.**

Contract first, since the mechanism is easy to get backwards: **`reconfig_data_format` is
the only API that writes the SrcA/SrcB data-format cfg registers**
(`tt_metal/hw/inc/api/compute/reconfig_data_format.h:26-31` → `llk_unpack_reconfig_data_format`
+ `llk_math_reconfig_data_format`). The various `*_init` calls program MOPs, **not**
formats: `matmul_init` (`api/compute/matmul.h:100-112`) issues only
`llk_math_matmul_init` + `llk_unpack_AB_matmul_init`, and
`_llk_unpack_AB_matmul_init_` touches only the haloize-mode and ADC x-end registers —
its own comment says the format side "is configured in cfg register in **hw_configure**"
(`tt_llk_wormhole_b0/llk_lib/llk_unpack_AB_matmul.h:174`), and `matmul_init`'s doc adds
"It does not re-program the tile descriptor" (`matmul.h:86-89`).

With that, the forward kernel has exactly **two** format-configuration points, both before
the row loop:
```cpp
:506    compute_kernel_hw_startup(cb_input_idx, cb_gamma_idx, cb_output_idx);
:508    reconfig_data_format(cb_scaler_idx, cb_sum_idx);   // SrcA=fmt(scaler), SrcB=fmt(sum)
:509    matmul_init(cb_sum_idx, cb_scaler_idx);
:511    for (uint32_t row = 0; row < num_rows_per_core; ++row) {
:517        compute_sum();        // matmul_tiles(cb_sum, cb_scaler)                        (:99-100)
:520        compute_rstd();       // matmul_tiles(cb_variance_sum, cb_scaler)               (:297-298)
:523        compute_output();     // sub_tiles(cb_input, cb_mean_bcast),
                                  // mul_tiles_bcast_rows(cb_x_hat, cb_gamma),
                                  // add_tiles_bcast_rows(cb_output_intermediate, cb_beta)  (:340-444)
```
So the **only** format configuration in the whole kernel is the one tuned for the
matmul-reduce, and the three eltwise/broadcast phases in `compute_output()` run with an
operand-format configuration that belongs to `(cb_scaler, cb_sum)` rather than to their own
operands. Nothing reconfigures per phase, and nothing reconfigures per row.

The **backward** kernel does the opposite — `reconfig_data_format` at 18 sites, immediately
before every phase and every matmul, with the contract spelled out:
> `layernorm_bw_kernel.cpp:141` — "matmul reverses operands (in0 -> SrcB, in1 -> SrcA), so
> reconfig in reversed (in1, in0) order."
(`:56, 99, 142, 172, 221, 249, 302, 346, 353, 409, 433, 438, 450, 459, 495, 502, 514, 576`.)

**Why it is latent today.** Every one of the forward factory's 13 CBs is created with
`default_data_format = Float16_b` — **zero** uses of `precise_data_format`
(`layernorm_fw_program_factory.cpp:262-312`, 16 occurrences of the former, 0 of the
latter). All formats coincide, so the missing reconfigs cannot bite. Two of those CBs are
nevertheless *sized* for fp32:
```cpp
// layernorm_fw_program_factory.cpp:289, 298
create_circular_buffer(program, all_cores, kSumCbIndex,         default_data_format, float32_single_tile_size_bytes, kNumSumTiles);
create_circular_buffer(program, all_cores, kVarianceSumCbIndex, default_data_format, float32_single_tile_size_bytes, kNumSumTiles);
```
— 2× oversized (~4 KB wasted L1/core) while the row partial sums stay at bf16 precision.
The backward's twin CBs use `precise_data_format` correctly
(`layernorm_bw_program_factory.cpp:323-336`).

**Why it matters.** Someone already tried the obvious precision fix and had to revert it:
> `be7e3e2584e` "ttml: revert layernorm fw stats CBs to bf16 format" — *"End-to-end nanogpt
> training diverges (loss 2.5 -> 10) with the fp32 stats-CB format while every unit suite
> stays green: the bw tests feed reference stats, so the fused fw->bw stats handoff is
> unguarded."*

The single-configuration-point defect predicts exactly that. Promote `cb_sum` /
`cb_variance_sum` to `Float32` and the `reconfig_data_format(cb_scaler, cb_sum)` at `:508`
now sets `SrcB = Float32` for the *whole kernel* — so the matmul-reduces become correct
while `compute_output()`'s `sub_tiles(cb_input, cb_mean_bcast)` and
`mul_tiles_bcast_rows(cb_x_hat, cb_gamma)` unpack **bf16 data through an fp32 SrcB
descriptor** → corrupted `x_hat` and output, and a corrupted `mean`/`rstd` handoff into the
backward. The unit suites stay green because `layernorm_bw_fused_op_test.cpp` feeds
host-computed fp32 stats instead of the fused forward's, and
`layernorm_fw_fused_op_test.cpp` has no backward. It is architecture-independent (a
format-config issue, not an arch fast path), appears only when a CB format changes, and
disappears on revert.

*Remaining uncertainty:* I cannot execute the kernel, so the link to the observed loss
divergence is a strong code-level hypothesis, not a proven root cause. What **is** proven
from source is the structural defect: one format-configuration point serving phases with
different operand formats, no per-phase `reconfig_data_format` unlike the backward twin,
and CB declarations whose format and page size disagree. A secondary inconsistency on the
same lines: `matmul_init`'s doc requires the one-time configure to have been
`compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out)`, but `:506` calls the
default-order overload and compensates only for the *format* order via the manually
reversed `reconfig` at `:508`.

*Practical consequence:* any attempt to raise the forward's stats precision must add
per-phase `reconfig_data_format` calls **first** — and the 2× L1 oversizing should be fixed
in that same change, not before it.

**BUG — `layernorm_moreh` throws on every call (shape contract drift).**

`ops/layernorm_op.cpp:32-37` allocates the stats as **rank-4** `[B,N,S,1]` and passes them
as preallocated outputs at `:46-47`. But `moreh_layer_norm` with `normalized_dims = 1`
expects **rank-3** `[B,N,S]`:
```cpp
// ttnn/cpp/ttnn/operations/moreh/moreh_layer_norm/device/moreh_layer_norm_device_operation.cpp:39-52
for (uint32_t i = 0; i < logical_shape.rank() - normalized_dims; ++i) dims.push_back(logical_shape[i]);
return canonicalize_shape_for_validation(ttnn::Shape(std::move(dims)));   // only rewrites rank 0/1
// :36-40
TT_FATAL(canonicalize_shape_for_validation(mean->logical_shape()) == expected_mean_rstd_shape,
         "mean must have logical shape {}. Got {}.", ...);
```
`Shape::operator==` is exact-rank, so `[B,N,S,1] != [B,N,S]` → **`TT_FATAL` on any call**,
with the same wrong shapes then fed to `moreh_layer_norm_backward` at `:64-65`. The
validation was added by `697cb0bc83a` (#46068) *after* `layernorm_op.cpp` was last
touched — a downstream contract change that broke a caller nobody exercises.

**BUG (dead code) — `layernorm_moreh` registers the wrong autograd inputs.**

`ops/layernorm_op.cpp:79`
```cpp
out->set_node(autograd::add_backward_node(std::move(grad), out, tensor));   // gamma, beta MISSING
```
but the closure writes `gamma->add_grad(res[1])` and `beta->add_grad(res[2])` (`:75-76`).
`add_backward_node` computes `needs_grad = any_requires_grad(tensors...)` and returns
`std::nullopt` when false, after setting `output->set_requires_grad(false)`
(`autograd/graph_utils.hpp:78-85`). So applied to a frozen input with trainable
`gamma`/`beta`, **no node is created at all** — `gamma`/`beta` receive zero gradient and
the downstream graph is pruned. `layernorm` (`:111`) and `composite_layernorm` (`:222`)
list all three correctly.

*Reachability: none.* `layernorm_moreh` has zero callers, zero tests, and is not bound to
Python (verified by full-text sweep of `sources/`, `tests/`, `sources/ttml/ttml/`).
**Recommend deleting it** rather than fixing it.

**Perf — dead DRAM allocation on every call.** `ops/layernorm_op.cpp:89-93` allocates
`mean` (`core::empty`, `[B,1,S,1]`) and `rstd` (`ttnn::empty_like`), but
`metal::layernorm_fw` (`:95-96`) takes **no** preallocated mean/rstd — both locals are
overwritten at `:99-100`. Pure transient DRAM churn, twice per LayerNorm call.
(In `layernorm_moreh` the equivalent allocations *are* passed in and used.)

**Reference deviation (minor).** Epsilon is hardcoded `1e-6` at `:42`, `:96` and `:146`
and is not exposed by `LayerNormLayer` or by `models::gpt2::TransformerConfig`
(`models/gpt2.hpp:29-44`). `torch.nn.LayerNorm` and GPT-2 use `1e-5`. Also,
`LayerNormLayer` has no `has_bias` flag and unconditionally creates `beta`
(`modules/layer_norm_module.cpp:14`), so the C++ GPT-2 path cannot express the
`bias=False` variant that the Python model supports (`ttml/models/nanogpt/gpt_block.py:35-38`)
— the two are not parameter-set compatible.

**Verified correct (no issue):** the fused forward math vs the reference definition
(two-pass variance, eps inside the sqrt, biased variance, last-dim-only reduction);
`1/C` uses the **logical** `C`, not the padded one (`layernorm_fw_program_factory.cpp:224`,
`layernorm_bw_program_factory.cpp:233`), with tail-tile masking via `mask_w` (`:228`/`:237`);
`composite_layernorm`'s backward formula
`dx = (dnorm − mean(dnorm) − norm·mean(dnorm·norm))·rstd` (`:173-203`) and its
`dgamma`/`dbeta` reductions over `{0,1,2}` (`:163`, `:209`); the `beta_val` temporary at
`:86` (a conditional expression yielding a prvalue bound to `const auto&` — lifetime
**is** extended to the enclosing block; **not** a dangling reference); grad-lambda
captures (all by value, nothing can be freed before backward).

---

### 3. Shared finding — fused norm forwards do not validate `gamma`/`beta` width

**BUG (validation → silent out-of-bounds reads).**

| device op | gamma rank-4 | gamma `[1,1,1,*]` | `input C == gamma C` |
|---|---|---|---|
| `rmsnorm_fw` (`rmsnorm_fw_device_operation.cpp:14-60`) | ✗ | ✗ | ✗ |
| `rmsnorm_bw` (`rmsnorm_bw_program_factory.cpp:174-189`) | ✓ | ✓ | ✓ |
| `layernorm_fw` (`layernorm_fw_program_factory.cpp:196-202`) | ✓ (+beta) | ✗ | ✗ |
| `layernorm_bw` (`layernorm_bw_program_factory.cpp:196-199`) | ✓ | ✗ | ✗ |

`RMSNormForwardDeviceOperation::validate_on_program_cache_miss` checks only
storage / non-null buffer / TILE / BFLOAT16 / INTERLEAVED — **no shape checks at all**.
The only forward-side shape check in the RMSNorm host op is
`ops/rmsnorm_op.cpp:36` (and `:79`), which is a bare `assert` — under `-DNDEBUG` it
expands to `((void)0)` and the expression is **not even evaluated**.

Both readers then read `Wt` gamma pages where `Wt` comes from the **input**'s width:
```cpp
// layernorm_fw reader_layernorm_fw_interleaved_start_id.cpp:62-63
read_tiles_by_row</*UseBarrier=*/false>(cb_gamma_idx, gamma_address_generator, 0, Wt, tile_bytes, Wt);
read_tiles_by_row(cb_beta_idx, beta_address_generator, 0, Wt, tile_bytes, Wt);
```

**Triggering configuration and wrong value.** input `[1,1,32,1024]` (`Wt = 32`), gamma
`[1,1,1,32]` (1 page). The reader requests gamma pages `0..31` from a one-page
interleaved buffer. `noc_async_read_page` performs no bounds check and DRAM reads never
fault, so **31 tiles of a neighbouring allocation are consumed as gain values** →
silently wrong output.

* For RMSNorm the mismatch surfaces at the *first* `backward()` (`rmsnorm_bw` `TT_FATAL`s),
  so **inference-only use is silently incorrect**.
* For LayerNorm **nothing** catches it in either direction — forward and backward are both
  silently wrong forever.

A second shape (`gamma = [1,1,S,C]`, `S>1`) is likewise accepted by both forwards and
silently uses row 0 only (`mul_tiles_bcast_rows`).

**Reachability.** Both modules construct gamma/beta with the correct `C`
(`modules/layer_norm_module.cpp:13-14`, `modules/rms_norm_module.cpp:13`), so this needs a
direct op call — reachable from Python (`nanobind/nb_ops.cpp:188-195` for layernorm,
`:470` for rmsnorm). This is a *validation* defect: a caller error that should be a loud
`TT_FATAL` instead becomes silent garbage.

**Fix.** Copy `rmsnorm_bw`'s three `TT_FATAL`s into `rmsnorm_fw`'s validate and into both
layernorm program factories.

---

### 4. `rmsnorm_op` — `rmsnorm` (fused) and `rmsnorm_composite`

Beyond the shared validation finding (**§3**), the RMSNorm math and plumbing came out
clean. Verified:

* **Forward math** matches `y = x/sqrt(mean(x²)+eps)·gamma`. Squares accumulate in **fp32
  DEST** (`fp32_dest_acc_en=true`, `rmsnorm_fw_program_factory.cpp:322`), the tail tile is
  masked *before* squaring (`rmsnorm_fw_kernel.cpp:64-78` — correct order), and the
  reduction scaler is `1/logical_C` (`rmsnorm_fw_program_factory.cpp:154,157`), **not**
  padded `C`.
* **The saved intermediate is `rms`, not `1/rms`.** `rmsnorm_fw_kernel.cpp:333-348` writes
  out the post-`sqrt`, pre-`recip` value; the host stores it as `rms_a`
  (`ops/rmsnorm_op.cpp:44`) and `rmsnorm_bw_kernel.cpp:150-154` reciprocates it.
  Consistent end-to-end.
* **Epsilon is plumbed and used**, and it is in the program hash:
  `ops/rmsnorm_op.cpp:38` → `rmsnorm_fw.cpp:13` → `rmsnorm_fw_device_operation.cpp:141`
  → `rmsnorm_fw_program_factory.cpp:158` → reader CTA → `rmsnorm_fw_kernel.cpp:309-319`.
  (The `eps = 1e-6` default in `rmsnorm_fw.hpp:17` is dead — every caller passes eps
  explicitly. `RMSNormBackwardParams::epsilon`
  (`rmsnorm_bw_device_operation_types.hpp:13`) is dead state, read by nothing yet hashed.)
* **Backward** implements `dL/da_i = g_i·dL_i/r − a_i·Σ_j(a_j·gained_j)/(C·r²)` exactly
  (`rmsnorm_bw_kernel.cpp:50-114`), with the tail masked before the row-sum
  (`:188-199`, `:261-273`) into an **fp32** CB (`rmsnorm_bw_program_factory.cpp:267-268`).
  `dgamma = Σ_{B,N,S} dL_out·(a/rms)` is reduced host-side by the *identical*
  `ttnn::sum({0,1,2}, precise())` call in both the fused and composite paths
  (`rmsnorm_bw.cpp:28-33` vs `ops/rmsnorm_op.cpp:217-222`), and `ttnn::sum` zero-fills
  implicit tile padding first
  (`ttnn/cpp/ttnn/operations/reduction/generic/generic_reductions.cpp:576`), so padding
  cannot leak in. Ordering `grads[0]=dx`, `grads[1]=dgamma` matches the host
  (`ops/rmsnorm_op.cpp:56,59`).
* **`rmsnorm_composite`'s backward is analytically correct**, including eps handling
  (`d r/d a_i = a_i/(C·r)` holds for `r² = mean(a²)+eps`).
* **Non-tile-multiple `C` is handled correctly in both directions** and is well tested
  (`C ∈ {5, 8, 33, 34, 126, 127, 1023, 4079, 4091, 4095, 4097, 16383, 1048558, 1048575}`).
* **`N > 1` works.** `NC = padded[0]·padded[1]` (`rmsnorm_fw_program_factory.cpp:148`) and
  the host-side `{0,1,2}` dgamma reduction are both correct for the
  `[B, num_heads, S, head_dim]` shape that Qwen3's QK-norm feeds it
  (`ttml/models/qwen3/attention.py:111-112`). It is however **never tested** with `N>1` —
  see the coverage section.
* The apparently operand-reversed `reconfig_data_format(cb_scaler, cb_rms_before_reduction)`
  at `rmsnorm_fw_kernel.cpp:298` is **required**, not a bug
  (`tt_metal/hw/inc/api/compute/reduce.h:69-70`: REDUCE_ROW SUM uses MVMUL with swapped
  operands). All CT/RT arg indices, CB page counts, block-size divisibility, and the
  reader/writer/compute CB handshakes balance in every `#ifdef` combination.
* `ttnn::divide(..., fast_and_approximate=true)` in the composite forward
  (`ops/rmsnorm_op.cpp:121`) but not its backward is immaterial: it selects the FPU
  `a·recip(b)` path, ≤ half a bf16 ULP and RNE (unbiased), and the **fused** forward also
  uses `recip_tile` (`rmsnorm_fw_kernel.cpp:359-360`).

**Medium (precision, magnitude unproven without hardware).** The RMSNorm **forward**
computes `mean(x²)` with `reduce_tile` (`rmsnorm_fw_kernel.cpp:299-306`), which this repo
treats as precision-buggy and works around everywhere else — including *this op's own
backward*:

> `rmsnorm_bw_kernel.cpp:217-218` — "there is a bug in reduce_tile that causes precision
> issues… we use a workaround of matmul"

Same workaround in `softmax_kernel.cpp:347-361`, `cross_entropy_bw_kernel.cpp:342-356`,
and `layernorm_fw_kernel.cpp:99-105` (matmul-reduce from the start). The fp32 partials are
demoted to Tf32 (~10-bit mantissa) on unpack into Src
(`tt_metal/hw/inc/api/compute/reduce.h:105-107`). Since the resulting `rms` feeds *both*
the forward and the backward, it sets the accuracy floor of the whole op. The asymmetry is
provable from source; the numeric magnitude is not, without a device.

---

### 5. Shared finding — `1/C` is packed to bf16 by truncation

**BUG (systematic one-sided bias).** `metal/common/program_utils.hpp:21-25`

```cpp
inline uint32_t pack_two_bfloat16_to_uint32(float value) {
    uint32_t uint32_data = std::bit_cast<uint32_t>(value);
    uint32_t casted_uint16_data = uint32_data >> 16U;      // truncate toward zero, NOT round-to-nearest
    return casted_uint16_data | (casted_uint16_data << 16U);
}
```

Used for the reduction scaler by all four norm program factories:
`rmsnorm_fw_program_factory.cpp:157`, `rmsnorm_bw_program_factory.cpp:226`,
`layernorm_fw_program_factory.cpp:240`, `layernorm_bw_program_factory.cpp:249`.

Because it truncates rather than rounds, the error is **one-sided** (always low) for every
`C` whose reciprocal is not exactly representable:

| `C` | `1/C` (fp32) | packed bf16 | error |
|---|---|---|---|
| 384 (nanollama) | 2.604167e-3 | 2.593994e-3 | **−0.390 %** |
| 768 (GPT-2 small) | 1.302083e-3 | 1.296997e-3 | **−0.390 %** |
| 1536, 3072 | — | — | −0.390 % |
| 5120 (Qwen3-32B) | 1.953125e-4 | 1.945496e-4 | **−0.391 %** |
| 1024, 2048, 4096 | exact | exact | 0 |

**Consequences.** RMSNorm: `mean(x²)` is 0.39 % low → `rms` 0.195 % low → **every output
element is 0.195 % high**, uniformly and systematically. LayerNorm: both the mean and the
variance are 0.39 % low, so the normalized output picks up an additive DC bias of
`≈0.0039·(mean/std)` on top of a 0.195 % gain error — i.e. LN's output mean is not exactly
0. Forward and backward use the identical constant, so they stay mutually consistent and
no parity test can see it; the magnitude is below one bf16 ULP (0.4 %), which is why it
has gone unnoticed. It is nonetheless a *bias*, not noise, so it does not average out
across layers. One-line fix: round-to-nearest-even instead of truncating.

---

### 6. `polynorm_op`

**BUG — the fused backward returns FLOAT32 weight/bias gradients; the first optimizer
step aborts.**

`metal/ops/polynorm_bw/device/polynorm_bw_device_operation.cpp:116-120`
```cpp
output_specs.emplace_back(
    ttnn::Shape({input_shape[0], input_shape[1], input_shape[2], 128U}),
    tt::tt_metal::TensorLayout(
        tt::tt_metal::DataType::FLOAT32, ...));      // packed partials: FLOAT32
```
`dL_dx` (spec 0, `:110`) correctly uses `input.dtype()`, but the packed-partials tensor is
hardcoded `FLOAT32`, and `metal/ops/polynorm_bw/polynorm_bw.cpp:37-54` derives `dL_dw` and
`dL_db` from it through `ttnn::sum` → `extract_scalar_at_column` (slice) → `ttnn::concat`
with **no typecast back**. Every one of those steps preserves the input dtype
(`reduce` uses `output_dtype.value_or(input_tensor.dtype())`), so `dL_dw` and `dL_db` come
out **FLOAT32** while `dL_dx` is bf16.

`ops/polynorm_op.cpp:264-266` then does `weight->add_grad(dL_dw); bias->add_grad(dL_db);`
and `Tensor::add_grad` checks only the **logical shape**
(`autograd/tensor.cpp:41-49`) — so `weight->m_grad` becomes FLOAT32. Both optimizers then
hard-fail:

```cpp
// metal/optimizers/sgd/device/sgd_device_operation.cpp:59
check_tensor(grad, "Gradient", Layout::TILE, DataType::BFLOAT16);
// metal/optimizers/adamw/device/adamw_device_operation.cpp:80-81
// "Gradient is always bf16"
check_tensor(grad, "Gradient", Layout::TILE, DataType::BFLOAT16);
```

**Triggering configuration.** Any real training use of the op with default variants
(`Fused`/`Fused`) and any shape, e.g.
```
w = create_tensor(from_xtensor(...[1,1,1,3]...), /*requires_grad=*/true);
out = ops::polynorm3(x /*[1,1,32,128]*/, w, b);
loss->backward();
optimizer.step();      // ← TT_FATAL: Tensor 'Gradient' must have data type 'BFLOAT16', but got 'FLOAT32'
```
`zero_grad()` does not help — it only touches already-initialized gradients
(`optimizers/sgd.cpp:36`), so step 1 always sees the fp32 grad. From step 2 onward
`ttnn::add(bf16, fp32)` is permitted for ADD and silently returns bf16 (it takes
`input_tensor_a.dtype()`), so the failure is specific to the first step and the dtype is
inconsistent thereafter.

The **composite** backward returns bf16 (`scalar_sum` on a bf16 product), so the returned
gradient dtype is silently *path-dependent*. `rmsnorm_bw` gets this right — it builds
`dgamma` with `gamma.dtype()` (`rmsnorm_bw_device_operation.cpp:89`).

*Why it wasn't caught:* nothing in the tree steps an optimizer on polynorm3 parameters
(`tests/benchmark/polynorm_fusion_benchmark.cpp:130-137` runs fwd+bwd only), and
`tests/ops/polynorm_op_test.cpp:278-296` compares values via `to_xtensor`, never dtype.

*Fix:* `ttnn::typecast(dw/db, weight_tensor.dtype())` in `polynorm_bw.cpp` before
returning.

**BUG — no `C % 32` guard before the fused backward.**

`ops/polynorm_op.cpp:230-240` calls `metal::polynorm3_bw` unconditionally, while the
forward rejects the same case at `:152-158` ("no tail-channel masking yet"). The
`polynorm3_bw` device op's `validate_on_program_cache_miss` has no such check either, and
the BW kernel has **no tail masking anywhere** — all seven per-row reductions
(`Σx²,Σx⁴,Σx⁶,Σx·dout,Σx²·dout,Σx³·dout,Σdout`) run over the full padded row
(`polynorm_bw_kernel.cpp:361-395`, `num_inner = Wt` from the *padded* shape), while the
divisor is `1/logical_C` (`polynorm_bw_program_factory.cpp:312`). Correct divisor,
unmasked numerator.

**Triggering configuration.**
`ops::polynorm3(x, w, b, 1e-5F, ForwardVariant::CompositeComparisonOnly, BackwardVariant::Fused)`
with `x = [1,1,32,100]` (`Wt=4`, 28 padding columns in the last tile) — a first-class mode
(`tests/benchmark/polynorm_fusion_benchmark.cpp:281-283`) and directly reachable from
Python, where the two variants are independent kwargs (`nanobind/nb_ops.cpp:564-586`).

**Wrong value.** This configuration *guarantees* non-zero `dL_dout` padding, because
PolyNorm is affine and the composite forward writes `bias` into the padding
(`polynorm_op.cpp:143`: `x_norm`'s padding is 0, so `out`'s padding is `bias`), and the
loss chain is elementwise. With `b = 0.1`, MSE against zeros, `numel = 3200`:
`dout_pad = 6.25e-5`, so each row's `Σdout` is inflated by `28 · 6.25e-5 = 1.75e-3`, and
`dL_db` picks up **≈0.056 of pure error** over 32 rows. If `x`'s padding is also non-zero
(true whenever `x` is the output of any op that writes full tiles — including this one),
`Σx²/Σx⁴/Σx⁶` are corrupted too: with `x_pad ≡ 1.0` and `C = 100`, `Σx²` goes from ≈33 to
≈61, so `inv_rms` is off by ≈24% and **`dL_dx` plus all three `dL_dw` are wrong for every
channel of the affected row**.

A user who deliberately selects the composite forward *because* it supports non-tile-aligned
`C` therefore gets a correct forward and a silently wrong backward. Minimal fix: hoist the
same `C % 32` check into `polynorm3_backward_variant`, and into the BW device op's validate.

**Verified correct (no issue):**

* **Forward math vs the PolyNorm reference**
  (`y = w0·rms_norm(x³) + w1·rms_norm(x²) + w2·rms_norm(x) + b`). Critically, the fused
  kernel uses each branch's *own* mean-of-powers, not a shared `mean(x²)`:
  `polynorm_fw_kernel.cpp:104-133` computes `x²,x⁴,x⁶` per tile and L1-accumulates them into
  three **separate** slots of `cb_sum_pows`, which `reduce_sum_pows_to_inv_rms_triplet`
  (`:53-93`) reduces independently. Weight pairing matches the composite: the Horner
  evaluation (`:198-237`) yields `w0·x³·inv_rms(x³) + w1·x²·inv_rms(x²) + w2·x·inv_rms(x) + b`.
  Bias is added exactly once. Epsilon is plumbed as a bit-cast fp32 runtime arg
  (`polynorm_fw_program_factory.cpp:95,201` → kernel `:72-76`) and added to the **mean**,
  per the reference.
* **Fused backward math** implements
  `dL/dx_i = Σ_k α_k(dout_i − γ_k x_i^k)·k·x_i^{k−1}` with `α_k = f_k·inv_rms_k`,
  `γ_k = inv_rms_k²·g_k/N` — algebraically identical to `grad_wrt_rmsnorm_input` × the chain
  factor, with the `2x`/`3x²` factors at `polynorm_bw_kernel.cpp:496` and `:516-517`.
  `dL_dw_k = g_k·inv_rms_k = Σ dout·rms_norm(x^k)`, `dL_db = Σ dout`.
* **`dL_dw` component ordering is correct and is covered by tests.**
  `emit_packed_partials_for_row` (`:407-421`) packs tiles `[dL_dw0, dL_dw1, dL_dw2, dL_db]`;
  the host reads columns `0,32,64,96` (`polynorm_bw.cpp:48-51`) and concatenates
  `[dw0,dw1,dw2]`, matching `polynorm_op.cpp:225`. The test uses distinct weights
  `{0.2, 0.3, 0.5}` and compares components individually
  (`polynorm_op_test.cpp:293,314`), so a swap would be caught.
* **The composite path is padding-safe for any `C`**: `ttnn::mean` calls
  `fill_implicit_tile_padding(input, 0)` and divides by the *logical* volume
  (`generic_reductions.cpp:551,572-576,163`); `ttnn_fixed::sum_over_dim` lowers to
  `moreh_sum`'s W-reduce, which generates an explicit `mask_w`.
  `scalar_sum` over `{0,1,2,3}` takes the padding-aware `reduce_nd_loop` path and yields
  exactly `[1,1,1,1]`.
* **`extract_scalar_from_last_dim`** on a TILE `[1,1,1,3]`: indices 1 and 2 fail
  `check_handled_tile_alignment` (`slice.cpp:236-249`) and take the RM round-trip, which
  restores the input layout (`:178`) — so the result is a correct TILE `[1,1,1,1]`, and the
  subsequent full broadcast against `[B,1,S,C]` is legal.
* **`ttnn::concat` of three TILE `[1,1,1,1]` along dim 3** produces the right shape *and*
  values: the untilize-unpad → concat → retilize path fires precisely because
  `logical[dim] != padded[dim]` (`concat.cpp:95-101`). `add_grad`'s shape check passes
  (`[1,1,1,3]` / `[1,1,1,1]`).
* **Autograd wiring**: all three inputs are registered (`polynorm_op.cpp:269`); captures
  are `shared_ptr`s plus handle copies — nothing can dangle.
* **All compile-time/runtime arg indices agree** between both program factories and all six
  kernels, `override_runtime_arguments` patches exactly the address+scalar slots, CB
  reserve/push and wait/pop counts balance, per-core partitioning uses the standard
  `split_work_to_cores` mapping, and `fp32_dest_acc_en=true` + `HiFi4` +
  `math_approx_mode=false` are set on both.
* **The `x⁶` overflow concern I raised is not a practical bug, and the fused path is the
  more robust one.** `x²,x⁴,x⁶` are computed by SFPU in **fp32 DEST** and accumulated into
  **Float32** CBs, so `Σx⁶` overflows only for `|x| ≳ 6e5` at `C=8192`, and even then
  `inv_rms → 0` yields `bias` rather than NaN. The **composite** path materializes `x³` and
  `x⁶` in **bf16** and produces NaN for `|x| ≳ 7e12`. The real difference is precision, not
  range: the composite rounds `x²,x³,x⁶` to 8 mantissa bits at each step (≈1-2% error on
  `mean(x⁶)`), while the fused path keeps them in fp32 but stores `inv_rms` and `γ_k` in
  bf16 (≈0.4% per-branch coefficient accuracy) — which is what forces the 2e-2 forward
  tolerance.

**Low — FW reader aliases `cb_w0` as its weight-scalar scratch CB.**
`reader_polynorm_fw_interleaved_start_id.cpp:43` sets `cb_scratch = tt::CBIndex::c_3`,
which *is* `cb_w0`. `read_bfloat16_scalar_from_tile` does reserve/push/pop on it
(`dataflow_utils.hpp:353-361`), so `cb_w0` briefly holds the **raw** weight tile (values
only in row 0, columns 0-2) and its `received` counter is bumped 4× before the real
uniform `w0` tile is written. The compute kernel's `cb_wait_front(cb_w0, 1)` (`:258`) can
therefore pass while the raw tile is resident. It is safe *today* only because compute also
waits on `cb_bias` (`:261`), which the reader pushes last (`:55`). The BW reader does this
correctly with a dedicated scratch CB (`c_23`,
`reader_polynorm_bw_interleaved_start_id.cpp:66`). One reordering away from producing
`coeff = 0` for rows 1-31.

**Info — the fused forward writes `bias` into tile padding.** Because PolyNorm is affine,
padded rows/columns receive `bias` rather than 0. Benign for the fused backward (the
padding-aware `ttnn::sum` zeroes the packed-partials height padding) and for `dL_dx`, and
the composite behaves identically — but it is the mechanism that makes the missing `C%32`
guard fire, and it makes PolyNorm3's output unsafe as input to any non-padding-aware
consumer.

*Reachability note for the whole op:* `polynorm3` has **no module or model consumer** —
only `tests/ops/polynorm_op_test.cpp`, `tests/benchmark/polynorm_fusion_benchmark.cpp`, and
the nanobind binding. `polynorm3_composite` has zero callers and zero tests.

---

### 7. `swiglu_op`

**BUG (latent, high impact) — `flatten_leading` uses the unchecked raw view.**

`ops/swiglu_op.cpp:29-32`
```cpp
ttnn::Tensor flatten_leading(const ttnn::Tensor& t) {
    const auto vol = t.logical_volume() / static_cast<uint64_t>(t.logical_shape()[-1]);
    return t.reshape(ttnn::Shape({static_cast<uint32_t>(vol), t.logical_shape()[-1]}));
}
```

**Root cause.** `t.reshape(...)` is the *member* function, i.e.
`Tensor::reshape` → `tt::tt_metal::view(*this, s, s)` → `view_device`
(`ttnn/core/tensor/tensor.cpp:402`, `ttnn/core/tensor/tensor_ops.cpp:465,481,321`).
`view_device` has **no volume check and no tile-padding check** for interleaved TILE
tensors — only a `logical_volume()==0` guard (`:323-325`). It mints a new `MeshBuffer` at
the same address with the new spec (`:398-410`) and returns.

The sibling path in the same tree does it safely: `ttnn_fixed::matmul_backward`
(`ttnn_fixed/matmuls.cpp:44-47`) performs the identical flatten with **`ttnn::reshape`**,
which gates on
```cpp
// ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp:613-619
bool this_is_view = (tensor_shape_last_dim == shape_last_dim) && ... &&
     ((tensor.layout() == ROW_MAJOR) ||
      (tensor_shape_second_last_dim == shape_second_last_dim) ||
      (shape_second_last_dim % tile_second_dim == 0 && tensor_shape_second_last_dim % tile_first_dim == 0));
```
and otherwise falls through to `reshape_tiled` (`:654`), which does real data movement.
`swiglu` bypasses that gate entirely.

**Why the view is wrong.** For a TILE tensor `[B,N,S,D]` the physical extent is
`(B·N·round32(S)) × round32(D)`; the view `[B·N·S, D]` claims
`round32(B·N·S) × round32(D)`. These are equal **iff `S%32==0` or `B·N==1`**.

**Triggering configuration and wrong value.** input `[2,1,48,128]` bf16 TILE,
`w1`/`w3` `[1,1,H,128]`, `w2` `[1,1,128,H]`:

* source padded shape `[2,1,64,128]` → 4 tile-rows (b0: rows 0-47 real + 48-63 pad;
  b1: rows 0-47 real + 48-63 pad).
* `flatten_leading` → `[96,128]` → `ceil(96/32) = 3` tile-rows.
* Row mapping is `buffer_tile_row = i/32`, so the view covers: b0 s0-47 ✓, then
  **b0's 16 tile-padding rows consumed as data**, then b1 s0-31 ✓ — and
  **b1 s32-47 is never read at all**.

Therefore `dL_dW2` (`:152`), `dL_dW1` (`:176`) and `dL_dW3` (`:182`) silently
(a) **omit the gradient contribution of the last `S mod 32` rows of every batch element
after the first** (16 of 96 token positions, ~17 % here) and (b) **add spurious
contributions from tile-padding rows**. Those padding rows are *not* zero: the only
production path that produces a non-tile-multiple `S` is
`models/llama.cpp:187-223`, which pads tokens to 32 for the embedding and then
un-pads with `ttnn::slice(tok_emb_out, start, end, step)` (`:222`) — the 4-argument form,
so `pad_value` is `std::nullopt` and `ttnn::slice` skips its
`fill_implicit_tile_padding` (`ttnn/cpp/ttnn/operations/data_movement/slice/slice.cpp:391-392`).
The padding therefore holds the *embeddings of the pad tokens*.

There is no `TT_FATAL` and no out-of-bounds access (`ceil(NC·S/32) ≤ NC·ceil(S/32)`
always, and the view inherits the source's buffer size). `dL_dtensor` (`:166-171`) is
computed **without** `flatten_leading` and stays correct — so the input gradient looks
healthy, which is exactly what hides the bug. Degenerate cases are worse:
`[4,1,16,D]` drops two of four batch elements entirely.

**Reachability.** Not triggered by anything in-tree today, by accident of two independent
layers rather than by contract:
`models/llama.cpp:124-128` validates `max_sequence_length % 32 == 0`; GRPO pads `T` to a
multiple of 32 (`ttml/trainers/grpo_trainer.py:70`); every generation entry point rounds
up first; and all shipped configs use `S ∈ {128, 256, 1024, 2048}`. But the
`llama.cpp:209-223` un-pad path exists *specifically* to support a non-aligned runtime
`S`, `swiglu_op.cpp:69-91` does not validate `S % 32`, and
`nanobind/nb_ops.cpp:546-548` exposes the op directly.

**Fix.** Either `TT_FATAL` on `S % 32 != 0` in `swiglu`, or switch `flatten_leading` to
`ttnn::reshape` (which degrades gracefully to a data-movement reshape).

**BUG (validation) — weight leading dims are unchecked.** `swiglu_op.cpp:76-91` validates
only the trailing two dims and permits rank > 2. With `w1 = [2,1,H,D]` and `x = [2,1,S,D]`
the forward succeeds (batched matmul), but `dL_dW1` comes out `[H,D]` (the flatten already
summed over the batch) and `:177` views it as `[2,1,H,D]` — twice the buffer's volume.
`view_device` has no volume check, so the result is a view reading past the allocation, and
`add_grad`'s check passes because the *logical* shape matches. Both the math (a per-batch
weight needs per-batch gradients) and the memory access are wrong. No in-tree caller
builds per-batch weights.

**BUG (latent) — the grad lambda is not re-runnable.** The lambda is `mutable` and
`std::move`s its three saved tensors on first invocation (`:146-148`); `Tensor`'s move
constructor leaves `tensor_attributes == nullptr`
(`ttnn/api/ttnn/tensor/tensor.hpp:44`) and every accessor dereferences it unconditionally
(`ttnn/core/tensor/tensor.cpp:467`, reached from `logical_volume()` at `:437`). A second
invocation therefore **segfaults** at `:152`. In C++ this is unreachable:
`backward(retain_graph=false)` replaces the grad function with a clean throw
(`autograd/tensor.cpp:79-86`). It *is* reachable from Python, where `retain_graph` is a
required argument (`nanobind/nb_autograd.cpp:110`) — but **no caller anywhere in the tree
passes `true`** (full-text sweep: every one of 14 call sites passes `False`).
`swiglu_composite` is re-entrant, so the two paths are not behaviourally equivalent under
`retain_graph=true`.

**Verified correct (no issue):**

* **The input/output aliasing at `:161`** — `swiglu_elemwise_bw(linear1, gate, dL_dprod, linear1)`
  passes `linear1` as both input #1 and the preallocated output. This is **safe**, proven
  two ways. (i) Per-tile ordering is strictly serialized: the reader
  (`reader_swiglu_elemwise_bw_interleaved.cpp:32-46`) walks `row_tile_idx = r*Wt + c`
  monotonically and calls `noc_async_read_barrier()` *before* `cb_push_back`; the writer
  (`writer_...:28-36`, `metal/common/dataflow_utils.hpp:510-529`) walks the identical index
  over the identical per-core range and waits on the output CB. So for any tile `T`,
  `read(T) → compute(T) → write(T)`; the reader may run ahead (CBs are `2·block_size`
  deep) but never behind, and cores own disjoint row ranges. (ii) In the compute kernel the
  **last read of `cb_linear1` is at `swiglu_elemwise_bw_kernel.cpp:88`** (inside
  `compute_silu_grad`), while `cb_dL_dlinear1` is only packed at `:129` — and they are
  separate L1 CBs (`c_0` vs `c_3`). `dL_dgate` is therefore computed from the true
  `silu(linear1)`. `compute_output_specs` returns the preallocated tensor's own spec
  (`swiglu_elemwise_bw_device_operation.cpp:99-107`), so a spec mismatch is impossible by
  construction. The same verdict holds for `moe_ffn_swiglu_op.cpp:249`.
* **The fused backward math**:
  `dL_dgate = dL_dprod·(U·sigmoid(U)) = dL_dprod·silu(U)` (`kernel:50-65`) and
  `dL_dlinear1 = (gate·dL_dprod)·[sigmoid(U)·(1 + U·(1−sigmoid(U)))]` (`:74-129`) — the
  correct SiLU derivative, byte-identical to `silu_bw_kernel.cpp:54-117`. No output swap
  (compute packs `c_3`/`c_4` → writer arg0/arg1 → factory `{dL_dlinear1, dL_dgate}`).
* **Dropout mask reproducibility across the forward/backward program pair.** The mask is a
  pure function of `(seed, tile-index-within-core, position-in-tile)`; the per-core split
  depends only on `physical_volume()` and the compute grid
  (`ttnn/cpp/ttnn/operations/experimental/dropout/device/dropout_program_factory.cpp:151-164`);
  the LFSR is hard-reset from the seed at the top of every invocation
  (`dropout_kernel.cpp:19-49`). `dL_dout` has the same logical shape as `swiglu_result`
  (enforced by `add_grad`), so the split and mask match. In-place vs out-of-place produces
  a different cache entry but an identical mask. Two in-tree tests already assert
  cross-launch bit-identity (`tests/ttnn_fixed/dropout_op_test.cpp:44-57`).
* **All the explicit `.deallocate()` calls are safe.** Ground truth:
  `Tensor::deallocate(force=false)` frees only when `tensor_attributes.use_count() == 1`
  **and** `DeviceStorage::is_sole_owner_of_device_memory()`
  (`ttnn/core/tensor/tensor.cpp:124-155`), and `Tensor` copies share
  `tensor_attributes`. So `:158` (`dL_dout`, when `dropout_prob == 0`), `:171`
  (`dL_dtensor` after `add_grad` stored the same handle) and `:179` (`dL_dlinear1`, which
  aliases the still-live `linear1`) are **silent no-ops** — not use-after-free. The
  intended DRAM-peak reduction simply does not happen on those lines (perf, not
  correctness).
* **`ttnn::multiply`'s activation-span position** at `:101`: `silu_lhs` lands in
  `input_tensor_a_activations`, so SiLU is applied to `saved_linear1` — correct.
* **The `w1`/`w2`/`w3` ↔ Llama gate/down/up mapping** at every call site.
  `LinearLayer` stores weights as `[1,1,out,in]` (`modules/linear_module.cpp:19-25`), so
  `llama_block.cpp:25-27` yields `w1,w3 = [H,D]`, `w2 = [D,H]` and
  `swiglu` computes `down(silu(gate(x))·up(x))`. Cross-checked against
  `tools/weight-utils/llama_export.py:176-178` (`w1→gate_proj`, `w2→down_proj`,
  `w3→up_proj`). No call site swaps `w1`/`w3` — though note that `:86-88` *requires*
  `w1` and `w3` to have identical shapes, so a swap would be dimensionally undetectable.
* **`TTML_SWIGLU_FORCE_COMPOSITE`** (`:34-37`) cannot produce a mismatched forward/backward
  pair: the branch is taken once, at forward time, and each path builds its own closure.
  RNG consumption is identical (exactly one generator draw iff `dropout_prob > 0`), so the
  stream cannot desync. It is read per-invocation (a `getenv` scan per MLP per layer per
  step) and logs nothing when it fires; the benchmark toggles it in-process with
  `setenv`/`unsetenv` (`tests/benchmark/swiglu_fusion_benchmark.cpp:80-82`), which is not
  thread-safe against concurrent `getenv`.
* Non-multiple-of-32 `H`/`D` are fine — the width padding is identical on both sides of the
  view, so **§7's first finding is purely about `S`**.

---

### 8. `moe_ffn_swiglu_op`

**The pad-row contract question is resolved: the design is correct.** The two
contradictory comments in the tree are settled by the kernels:

* `grouped` is allocated uninitialized (`moe_group_device_operation.cpp:131-142`).
* Within the written range, the reader substitutes **real hardware zeros** for every
  `plan[r] == SENTINEL` row:
  ```cpp
  // moe_group_combined_kernel.cpp:581-592
  if (src == SENTINEL) { noc.async_write_zeros(src0_cb, hidden_chunk_bytes, {.offset_bytes = row_off}); }
  ```
* The writer covers only tile-rows `[0, offsets[E_local]/32)`
  (`moe_group_worker_writer.cpp:79,86-96`), leaving the **trailing** slack
  `[offsets[E_local], T_cap)` as raw DRAM — deliberately (`moe_group_worker_writer.cpp:6-15`).

So: **within-slot pad rows are exactly `0.0`; the trailing slack is garbage.**
`moe_ffn_swiglu_op.hpp:19-22` is correct. Every stage is then zero-in/zero-out —
`grouped[pad]=0 → gate_proj[pad]=0 → activated[pad]=silu(0)·0=0 → y[pad]=0`, and in the
backward `dY[pad] = grad_grouped[pad]·grouped_scores[pad] = 0 → d_activated[pad]=0 →
d_gate_proj[pad]=0`, so the K-sliced `dW_*` pad contribution is `0⊗0 = 0`. All six
gradients are clean, and I traced every trailing-garbage carrier to a consumer that slices
it away. **No NaN escapes to a caller.**

**BUG (contract drift, Medium) — `moe_ungroup_op.cpp:61-63` states the opposite.**
> "the moe_group kernel doesn't zero pad rows of `grouped` … by-design"

This is true only of the trailing slack, and false for the within-slot pad rows. The
invariant it misstates is precisely the one all six MoE weight gradients depend on. If
someone acted on this comment — e.g. "optimized away" the SENTINEL zero-fill in
`moe_group` as dead work — then `dW_gate_e` (which K-reduces over the **whole** slot,
`moe_ffn_swiglu_op.cpp:258-265`) would pick up `d_gate_proj[pad]ᵀ·grouped[pad]`. Even with
`dY[pad] == 0` exactly, `gate_proj[pad] = grouped[pad] @ W_gateᵀ` turns a single bad
element into a whole NaN row via the H-reduction, and `0·NaN = NaN`. Uninitialized bf16
DRAM *can* be NaN/Inf (exponent-all-ones is 512/65536 ≈ 0.78 % of random 16-bit words) and
DRAM is never scrubbed (`tt_metal/impl/allocator/bank_manager.cpp:448,559`;
`TT_METAL_CLEAR_DRAM` defaults off). Concrete: `T_cap=1024, E_local=4, counts={40,0,60,32},
H=256, I=1024` — one NaN word in expert 0's 24×256 pad values poisons
`w_gate[0]`/`w_up[0]`/`w_down[0]` on the first step. **Load-bearing and entirely
unenforced.** Fix the comment and add a poisoned-pad-row regression test.

**BUG (Medium) — a per-expert weight with a short contraction dim silently truncates the
reduction.** `moe_ffn_swiglu_fw:63-66` validates **only** `w_gate[0]`'s inner dim; nothing
checks `w_gate[e>0]`, `w_up[e]`, or `w_down[e]`. And `variable_matmul`'s K validation is
deliberately asymmetric to support parent-K slicing:

```cpp
// variable_matmul_device_operation.cpp:78-85
const bool in1_parent_mode = K_w_tiles > K_in_tiles;
if (in1_parent_mode) { TT_FATAL(K_in_tiles <= K_w_tiles, ...); }
else                 { TT_FATAL(K_w_tiles <= K_in_tiles, ...); }
// variable_matmul_program_factory.cpp:117
const uint32_t K_tiles = in1_parent_k_mode ? parent_K_tiles_in0 : parent_K_tiles_in1;   // == min(...)
```

**Trigger:** `H = 256`, `I = 512`, `w_gate[0] = [1,1,512,256]` (passes validation),
`w_gate[1] = [1,1,512,128]`. Expert 1 then computes `grouped[:, 0:128] @ w_gate[1]ᵀ`,
**silently ignoring hidden dims 128-255**. `matmul_N` still matches, so no `TT_FATAL` fires
anywhere — wrong forward, wrong `dW_gate[1]`, wrong `dX`. (The `I`-dim mismatches *are*
caught, by `TT_FATAL(out_N == matmul_N)` at `variable_matmul_device_operation.cpp:141`; and
`w_down[e]` accidentally transposed to `[1,1,I,H]` throws loudly when `I != H` but is
silently wrong when `I == H`.) **Fix:** assert for all `e` that `w_gate[e]`/`w_up[e]` are
`[1,1,I,H]` and `w_down[e]` is `[1,1,H,I]`.

**BUG (Medium) — accepts dtypes its own backward cannot execute.** `dtype` is taken from
`grouped` with no check (`:101`). `variable_matmul` accepts `FLOAT32`/`BFLOAT8_B`/`BFLOAT4_B`
(`variable_matmul_device_operation.cpp:40-46`) but `swiglu_elemwise_bw` accepts
**BFLOAT16 only** (`swiglu_elemwise_bw_device_operation.cpp:16-38`). An fp32 `grouped`
therefore completes an entire forward and then hard-fails at `:249` — the worst possible
place to discover it. Add `TT_FATAL(grouped.dtype() == BFLOAT16)` plus TILE/rank-4 checks
to the forward.

**BUG (latent, Medium) — the grad lambda is not re-runnable.** `up_proj` is deallocated at
`:250` (it *is* the sole owner there, so the free really happens) and `gate_proj` is
overwritten in place at `:249` (`d_gate_proj` aliases it). A second invocation dies at
`:230-231` — `ttnn::multiply(gate_proj, up_proj, …)` on a freed buffer — and had it
survived, `activated`, `dW_down`, `dW_gate`, `dW_up` and `dX` would all be computed from
`d_gate_proj` masquerading as `gate_proj`. Same reachability caveat as `swiglu`: no in-tree
caller passes `retain_graph=true`.

**BUG (Low, watcher-only) — skewed routing trips a stale-argument assert.**
`dm_in0_sender.cpp:163-166` / `dm_in1_sender_out.cpp:144-147` build
`TensorShape2D(M_tiles, …, padded_M_tiles, …)` where `M_tiles` is the **runtime**
`actual_eff_M` but `padded_M_tiles` is still the **host** value
`round_up(expected_M_tiles, in0_axis_cores)` (`variable_matmul_program_factory.cpp:159`,
RT index 13, never overridden). `TensorShape2D`'s ctor asserts `_d0 <= _padded_d0`
(`matmul_dataflow_common.hpp:27`). Trigger: `T_cap = 1024` (32 tiles), `E_local = 4`,
`H = 256`, `I = 1024`, Blackhole 13×10 grid, `counts = {800, 96, 96, 32}` →
`per_expert_M_tiles = 8`, `transpose_core_grid = false` → `in0_axis_cores = 10` →
`padded_M_tiles = 10`; expert 0's `actual_eff_M = 25 > 10` → `assert_and_hang()` →
`while(1)` on BRISC/NCRISC (`tt_metal/hw/inc/api/debug/assert.h:22,132-134`). Release
builds are unaffected (`padded_d0` is dead outside the asserts), so the symptom is:
*turning on `TT_METAL_WATCHER=1` to debug a skewed MoE run produces a spurious hang.*

**Verified correct (no issue):**

* **`expected_M_tiles` really is only a grid-orientation hint.** In `OFFSET_ROW_MODE` all
  three kernels override the host's `M_tiles_per_core` / `M_start` / `M_end` /
  `M_blocks_per_core` from the runtime offsets:
  ```cpp
  // dm_in0_sender.cpp:115-142 (mirrored in dm_in1_sender_out.cpp:111-127)
  const uint32_t actual_eff_M = (row_end - row_start) / 32U;
  const uint32_t per_core = (actual_eff_M + kAxisCores - 1U) / kAxisCores;
  M_start_tile = per_core * in0_idx;  M_end_tile = per_core * (in0_idx + 1U);
  ```
  `per_core · kAxisCores ≥ actual_eff_M` by construction, so a skewed expert whose real
  `M_tiles` exceeds the hint **does not drop rows and does not write out of bounds**; CBs
  are sized purely from block sizes (`:169-177`), never from `M`. My initial suspicion here
  was wrong.
* **`variable_matmul_k_sliced` returns rank-4 exact shapes.** `compute_output_specs:198-212`
  copies `in0.logical_shape()` and overwrites `[-2]=M`, `[-1]=N` → `dW_down = [1,1,H,I]`,
  `dW_gate/dW_up = [1,1,I,H]`, matching the weights exactly, so `add_grad`'s shape check
  passes. The `std::logic_error` at the first backward that I suspected **cannot fire**.
* **K-slicing composes with `transpose_a=true`.** Both operands derive
  `in0_k_offset_tiles = row_start/32` and `K_tiles` from the same offsets and publish `K`
  to compute via `cb_ctrl[3]`; K-block tail tiles beyond `K_tiles` are zero-filled on
  *both* operands (`matmul_dataflow_common.hpp:98,162,185`).
* **All matmul-N == output-N constraints hold** at all six `into_rows` call sites, enforced
  by `TT_FATAL` at `variable_matmul_device_operation.cpp:141,144-148`.
* **Offsets ABI**: moe_group emits rank-4 `[1,1,1,E_local+1]` UINT32 ROW_MAJOR DRAM
  (`moe_group_device_operation.cpp:118-121`), matching `moe_ffn_swiglu_op.cpp:77-80`'s
  `TT_FATAL`s; the device op additionally checks `start+2 <= volume()` and
  `(start+2)*4 <= page_size` (`:166-185`).
* **Program-cache reuse across varying `M`/`K` is safe**: every consumer of them is either
  a runtime arg refreshed by `override_runtime_arguments:709-759` or re-derived kernel-side
  from offsets, and everything compile-time (`N_tiles`, `N_blocks_per_core`, block sizes,
  `transpose_core_grid`, `use_offset`, role, dtypes) *is* in the hash.
* **Empty experts** (`K_num_blocks == 0`) are handled on both paths (`compute.cpp:285-290`
  `zero_blocks`; `dm_in0_sender.cpp:295-297` forces `defer_write = false`).
* **`make_var_mm_config`** satisfies every `TT_FATAL`: `M_block%subblock_h`,
  `N_block%subblock_w`, `subblock_h·subblock_w = 4 ≤ max_dest_volume = 8` (fp32 dest acc,
  half sync), grid bounds; and partial `M` blocks are handled
  (`current_subblock_h = min(current_M_block_tiles, subblock_h)`, `compute.cpp:263-264`).
  `MathFidelity::HiFi4`, `fp32_dest_acc_en=true`, `packer_acc=true` with an fp32
  intermediate CB (`:311-317`).
* **Gradient accumulation is accumulate, never overwrite.** All six weight grads and
  `grouped`'s go through `add_grad`, which is explicitly non-in-place for the second and
  later accumulations (`autograd/tensor.cpp:59-62`). Weight tying within a role list, or
  across `w_gate`/`w_up`, accumulates correctly; duplicated entries in `inputs` are
  harmless (leaves contribute no link, and `topological_sort` dedupes via `visited`).
* **`dY = out->get_grad()` layout/dtype**: production feeds TILE bf16
  (`moe_ungroup_op.cpp:66`), tests feed `ones_like(y)`; a ROW_MAJOR or fp32 grad hits a
  `TT_FATAL` at the *first* `variable_matmul` call, not silent misreading.
* **No `.deallocate()` frees anything read later.** `activated` (`:245`), `d_activated`
  (`:251`) and `dX_via_*` (`:304-305`) are all past their last read.
  `d_gate_proj.deallocate()` (`:300`) is a guaranteed no-op (`use_count ≥ 2`), so the
  `[T_cap,I]` buffer survives until the graph node is destroyed — a perf, not a
  correctness, issue.
* Stale comment: `:143-144` ("pad rows compute silu(0)·0=0") is true for within-slot pads
  and **false** for the trailing slack, contradicting the accurate description at `:92-97`.
* Perf: `ttnn::moreh_full_like(ttnn::empty(shape, …), 0.F)` (`:102-109`, `:196-199`)
  allocates *and immediately discards* a full DRAM buffer, three times per fwd+bwd —
  `moreh_full_like` allocates its own output. `ttnn::zeros(...)` is the direct equivalent.

---

### 9. `moe_group_op`

**No correctness bug found.** This was the highest-suspicion op going in (single commit,
newest code, an exotic uint32/one-hot backward), and every specific suspicion cleared.

**Verified correct:**

* **Forward semantics** match the header, from the kernels:
  `grouped[i] = dispatched[plan[i]]` (`moe_group_combined_kernel.cpp:582-588`);
  `grouped_scores[i] = scores[plan[i], k_slot[i]]`, `k_slot[i] = ki`
  (`:436-443`, with a `break` so a token is recorded **at most once per expert** even if
  its top-K repeats an id); `offsets[e+1] = round_up(running, 32)`, `offsets[0] = 0`
  (`:313-323`) — so the tile-alignment contract `variable_matmul` and `moe_ungroup` depend
  on really is produced.
* **Pad-row values are exactly as the consumers assume**, and this is *kernel* evidence, not
  comments: `grouped_scores` is `0.0` in pad slots (`:363-366` writes `MEM_ZEROS_BASE` over
  all `T_cap`, plus `:483`); `k_slot` is `0xFFFF` in pad slots (`:123-125` `KS_SEED_U64`,
  `:336-340`, `:367`, `:484`); `plan` is pre-filled `SENTINEL` over all `T_cap` (`:330-368`).
* **The two-node sync trick at `moe_group_op.cpp:112-121` is sound.** Two of us tried to
  build a counterexample graph and failed: the sync node `Q` has a real edge to the primary
  `P`, so every path reaching `Q` reaches `P`; reversed DFS post-order over a DAG places a
  node before every node it points to, so `P` runs after every consumer of *either* output.
  The `!primary_node.has_value()` branch is safe because `Tensor`'s constructor defaults
  `requires_grad = false` (`autograd/tensor.hpp:29`), so `grouped_scores_out` stays
  non-grad-requiring and `moe_ungroup_op`'s `add_backward_node` correctly returns `nullopt`.
* **Step A (`d(dispatched)`)**: mathematically, `grouped[i,:] = dispatched[plan[i],:]` ⇒
  `d_dispatched[t,:] = Σ_{i: plan[i]==t} d_grouped[i,:]` — an *unweighted* scatter-add, so
  `ones_gs` is right. `t_cap = grouped_v.logical_shape()[2]` is exactly what the device op
  expects. A token routed to two local experts gets the **sum**, via the inter-expert
  barrier (below). A ROW_MAJOR or fp32 `d_grouped` would be a loud `TT_FATAL`
  (`moe_ungroup_device_operation.cpp:32-46`), not silent garbage.
* **Step B (`d(scores)`) — the prime suspect, and it is clean.** Every link in the uint32
  one-hot pipeline is supported and integer-exact:
  * `typecast(uint16 → uint32)` on ROW_MAJOR has a dedicated program factory
    (`typecast_device_op.cpp:71-73`) and **zero-extends** (`ckernel_sfpu_typecast.h:519-530`
    masks with `0xFFFF`), so `0xFFFF → 65535` is preserved and the pad rows' one-hot really
    is all-zero.
  * `to_layout(uint32 → TILE)` is supported and pads **deterministically with 0**
    (`to_layout_op.hpp:26` → `to_layout_op.cpp:206-219`), not garbage.
  * `transpose(uint32 TILE, -2, -1)` is supported (no dtype `TT_FATAL`;
    `fp32_dest_acc_en` is set for UInt32, `transpose_wh_program_factory.cpp:152-154`), and
    the logical `[1,1,1,N] → [1,1,N,1]` bookkeeping is correct
    (`transpose_device_operation.cpp:52-55`).
  * `ttnn::eq([1,1,T_cap,1], [1,1,1,K])` is exactly `SubtileBroadcastType::ROW_B_COL_A`
    (`binary_ng_device_operation.cpp:239-241`) — this outer-product broadcast **is**
    supported (the legacy `BcastOpDim` restriction no longer exists in this tree), UINT32 is
    in the relational allow-list, the output dtype is UINT32, and it lowers to the integer
    `eq_int_tile<DataFormat::UInt32>` path (`SFPLOAD INT32 / SFPXOR / SFPSETCC`), not an
    fp32 subtract. Directly unit-tested at
    `tests/ttnn/unit_tests/operations/eltwise/test_binary_uint32.py:124,134`.
  * `moe_ungroup` with `H = K` (2-8, i.e. **`H < 32` and non-tile-multiple**) is handled:
    `Wt = 1`, `tiles_per_chunk = 1`, `last_chunk_bytes = 2K`; the reader zero-pads the
    padded tile page (`moe_ungroup_reader.cpp:156-174`) and the writer moves exactly `2K`
    bytes per row, zero-padding the L1 tail *after* the read barrier
    (`moe_ungroup_rmw_writer.cpp:219-274`). DRAM **write** alignment is 16 B on both WH and
    BH (`NOC_DRAM_WRITE_ALIGNMENT_BYTES`), and a 4/8/16-byte RM DRAM page is legal
    (`buffer.cpp:213-218`). Output `[D,B,S,K]` matches `scores`' shape, so
    `scores->add_grad` passes.
  * Chain rule verified: `sparse_dot[i,j] = [k_slot[i]==j]·d_gs[i]` ⇒
    `d_scores[t,j] = Σ_{i: plan[i]==t, k_slot[i]==j} d_gs[i]`, which is exactly right for
    `gs[i] = scores[plan[i], k_slot[i]]`.
* **`moe_group_op` itself checks only rank-4, but its device op validates everything**
  (`moe_group_device_operation.cpp:16-92`): on-device/DRAM/INTERLEAVED, exact layout+dtype
  for all four inputs, `metadata == [d,b,s,k]`, `scores == [d,b,s,k]`,
  `local_expert_ids` rank-1 with `size == e_local`, and all scalars `> 0`.
* **`T_cap` is not under-allocated.** Worst case
  `offsets[E] ≤ min(E,k)·T_total + E·(7N + 31)` versus the host's
  `min(E,k)·T_total + E·(32 + 7·N_grid)` with `N_grid ≥ N_workers` — one slot of slack per
  expert. No out-of-bounds DRAM write from capacity.
* **All compile-time/runtime arg indices agree** across all four factory↔kernel pairs
  (three carry a `static_assert` pinning the total CT count); CB page counts match the
  actual NOC transfer sizes; remainder cores are covered by `ceil`+clamp slicing;
  `cursor_align` agrees between host (`moe_group_device_operation.cpp:169`) and kernel
  (`:137`); `H % 32 != 0` is zero-padded in both the reader (`:589-591`) and the writer.

**BUG (perf, backward hot path) — `ones_gs` is a host allocation + H2D copy on every step,
built even when unused.** `moe_group_op.cpp:51-56` uses `ttnn::full(shape, 1.0f, …)`, which
for a raw shape resolves to the **host-side** `creation_detail::full_impl` —
`std::vector` + `std::fill` + `to_device`
(`ttnn/cpp/ttnn/operations/creation/creation.cpp:51-74`, `:288-299`); only `full_like` on a
device TILE tensor has a device fast path (`:238-247`). So every backward step does a
`2·T_cap`-byte host allocation and H2D copy (~223 KB at the nightly shape), which also makes
the backward **non-trace-capturable**. Worse, it is created at `:51`, *before* both
early-return guards at `:61` and `:72`, so it is built even when neither step runs. Same
pattern at `moe_ungroup_op.cpp:49-50` (`ttnn::zeros` for `dummy_scores`).

**Perf — Step B does ~6 full-tensor passes and ~50 MB of transient DRAM.** The one-hot
pipeline inflates `[1,1,1,T_cap]` to `[1,1,32,T_cap]` (32×) twice and materializes
uint32→f32→bf16 copies of `[1,1,T_cap,32]`. At a production `T_cap ≈ 1.1e5` that is ~50 MB
transient per step. The `uint32→float32→bfloat16` detour at `:97-99` costs one of those
passes and **its justifying comment is very likely stale**: the direct `uint32→bf16` pair
*is* implemented (`compute/eltwise_unary/typecast.h:208-215`) and the macro store-mod fix
landed in `c4b546a9e7a`, an ancestor of HEAD, with CI asserting exactness over `[0,100]`.
Confirming this needs hardware.

**Perf — Step A and Step B run even when their target has `requires_grad == false`.**
`add_backward_node_always` at `:120` forces `grouped_scores_out->requires_grad = true`, so
with a frozen router the entire one-hot + ungroup pipeline executes and then
`scores->add_grad` no-ops (`autograd/tensor.cpp:36-38`). Guarding on
`dispatched->get_requires_grad()` / `scores->get_requires_grad()` would skip it.

**Low (missing validation) — duplicate ids in `local_expert_ids` silently double a token's
contribution.** `moe_group_device_operation.cpp:85-86` checks only rank and size. With
`leids = {3,3}`, every token routing to expert 3 is grouped into *both* slots and the
inter-expert RMW barrier correctly *sums* them → **2× the value, forward and backward**.

**Info — `MoEGroupOutputs::counts` is computed, written to DRAM by the lead core
(`moe_group_combined_kernel.cpp:371-372`) and returned, but no consumer in the tree reads
it.**

---

### 10. `moe_ungroup_op`

**BUG (missing validation → out-of-bounds DRAM write).** `moe_ungroup`'s device op
validates every shape *relative to* `attrs.t_cap` / `attrs.h` / `attrs.e_local`
(`moe_ungroup_device_operation.cpp:51-84`) but **never cross-checks `attrs.d · attrs.b ·
attrs.s` against the index range that `plan` actually contains** — and the writer
dereferences `plan` with no bound check:

```cpp
// moe_ungroup_rmw_writer.cpp:222-234  (read-modify)
uint32_t flat = plan_buf[r];
if (flat == SENTINEL) { ... continue; }
uint64_t dst_noc = ungrouped_addrgen.get_noc_addr(flat, chunk * hidden_chunk_bytes);
noc_async_read(dst_noc, row_buf, chunk_bytes);
// moe_ungroup_rmw_writer.cpp:266-273  (writeback)
uint64_t dst_noc = ungrouped_addrgen.get_noc_addr(flat, chunk * hidden_chunk_bytes);
noc_async_write(src_l1 + r * hidden_chunk_bytes, dst_noc, write_bytes);
```

**Triggering configuration.** Run `moe_group` on `dispatched = [2,1,32,64]` (so
`T_total = 64` and `plan` values span `[0,64)`), then call
`moe_ungroup_op(..., e_local, k, /*d=*/1, /*b=*/1, /*s=*/32)`. `t_cap` comes from
`expert_out` so it still matches; every shape `TT_FATAL` passes; the output is allocated as
`[1,1,32,64]` = 32 pages, and `total_rows = 32`. Rows whose `plan[i] ∈ [32,64)` are then
read from and **written to DRAM pages 32-63 of a 32-page buffer** →
**silent corruption of whatever tensor was allocated next**, plus those tokens never get
their pre-zero.

This matters because `moe_ungroup_op`'s signature ends in three bare positional
`uint32_t`s — `..., uint32_t e_local, uint32_t k, uint32_t d, uint32_t b, uint32_t s`
(`moe_ungroup_op.hpp:31-35`) — and the wrapper validates nothing at all. The sole in-tree
caller gets it right (`moe_sparse_ep.py:149-151` passes `int(B), 1, int(S)`, matching
`moe_group_op.cpp:35-37`), and its own comment flags the trap
(`# D in the wrapper's signature`). *Fix:* thread the plan's `T_total` through and
`TT_FATAL` on `d·b·s == T_total`, or bound-check `plan` in the writer.

Related, lower-severity argument-order hazards on the same signature: a transposed
`b`/`s` produces byte-identical output data (the writer indexes by flat row) but a wrongly
*shaped* tensor, and in the backward `metal::moe_group` re-derives `(d,b,s)` from
`d_ungrouped`'s own shape and `TT_FATAL`s on the metadata check — silent in the production
config only because `b == 1`. A mismatched `e_local` *is* caught (the `offsets` length
check), and `k` cannot diverge (it must equal `metadata.shape[-1]` in both calls).

**BUG (contract drift) — `moe_ungroup_op.cpp:61-63` documents the opposite of what the
kernel does.** See §8; the definitive two-tier answer is: **within-slot pad rows of
`grouped` are zero-filled** (`moe_group_combined_kernel.cpp:584-585`, reached because the
lead pre-fills `plan[0..T_cap) = SENTINEL` and every tile-row `< offsets[E_local]/32` is
processed), while the **trailing slack `≥ offsets[E_local]` is uninitialized allocator
DRAM** (`moe_group_worker_writer.cpp:79-96`, documented at `:6-15`). Both agents that read
these kernels independently reached the same conclusion. The comment should state the
two-tier contract, ideally in `moe_group.hpp`.

**BUG (design fragility, currently correct) — the backward silently re-derives
`plan`/`offsets` and discards the caller's.** `moe_ungroup_op.cpp:51-52` recomputes
`metal::moe_group(d_ungrouped, metadata, dummy_scores, local_expert_ids, e_local, k)` and
uses only `grad_grouped`; the forward's `plan`/`offsets` (parameters 5 and 6) are **not
captured**. Correctness therefore rests on an unasserted equality between the re-derived
permutation and the one the caller passed.

*That equality does hold — I had this flagged as a prime suspect and it is proven clean.*
`plan` is a pure function of `(metadata, local_expert_ids, e_local, k, T_total,
num_total_cores)`: the per-core slice is `worker_idx · ceil(total_rows / num_total_cores)`
with no runtime cursor (`moe_group_program_factory.cpp:113,359-364`); the reservation
prefix-sum is computed **serially on the lead core**
(`moe_group_combined_kernel.cpp:313-323`) and each core emits matches in ascending row
order (`:433-465`). `num_total_cores` and `t_cap` depend on `e_local, k, d·b·s` and the
grid — **`H` does not appear**, so the forward (`H = hidden_dim`) and the backward (same
`H`) get identical grids. Independently corroborated by
`tests/ops/moe_group_op_test.cpp:117-171`, which reproduces `plan` exactly with a CPU model
and asserts element-wise equality (`:276-279`).

Still, if `metadata`, `local_expert_ids`, `e_local`, `k`, `(d,b,s)` or the worker grid ever
differ between the two calls — or if `plan`/`offsets`/`grouped_scores` come from a
*different* `moe_group` invocation — the result is silently wrong gradients with no error.
The recompute also allocates a full `[1,1,T_cap,H]` TILE tensor plus five discarded side
tensors every step. *Mitigation:* capture `plan`/`offsets` and assert equality in debug
builds, or add a gather-only `moe_group` variant that consumes `plan` directly.

**Verified correct:**

* **The cross-expert RMW accumulation is correct and globally barriered** (this was my
  second prime suspect). Two stages: a local BRISC↔NCRISC handshake
  (`moe_ungroup_rmw_writer.cpp:69-77`, `moe_ungroup_reader.cpp:81-93`), then a **grid-wide**
  fan-in/mcast barrier — every non-lead core increments the lead's `up_sem`, the lead waits
  for `N-1`, resets, and issues one
  `mcast_sender_signal_receivers_loopback` on `down_sem` over the whole worker rectangle
  (`moe_ungroup_reader.cpp:56-76`), once per expert (`:146`), with the writer signalling
  after each expert (`rmw_writer.cpp:292-294`). Handshake counts balance exactly
  (`e_local` reader waits vs `1 + (e_local−1)` writer signals), and writes are ACKed before
  signalling (`noc_async_write_barrier()` at `:274`). Intra-expert there is no race at all:
  the group kernel's `break` guarantees each token appears ≤1× per expert, so slices are
  disjoint. **A token in two local experts gets the SUM, not the last writer's value.**
* **The output is pre-zeroed by the kernel** before the per-expert loop, as the header
  claims: `rmw_writer.cpp:130-138` zeroes this core's slice, followed by a global barrier
  before expert 0.
* **`d_ungrouped` really is ROW_MAJOR bf16 in production.** The only consumer of `ungrouped`
  is `to_layout(output_rm, TILE)` (`moe_sparse_ep.py:153`), whose autograd wrapper's
  backward is `ttnn.to_layout(grad_output, ctx.source_layout)` with
  `source_layout = ROW_MAJOR` (`ttml/models/deepseek/autograd_ops.py:291-305`), and
  multi-consumer accumulation stays RM (`ttnn::add` preserves RM only when both inputs are
  RM). If it were TILE it is a loud `TT_FATAL`, not silent garbage.
* **Step B** `multiply([1,1,T_cap,H], [1,1,T_cap,1])` is a supported `COL_B` broadcast;
  `to_layout(gs RM → TILE)` pads with 0 and `transpose(-2,-1)` puts the `T_cap` values in
  column 0.
* **Step C** `sum(dim=-1, keep_dim)` is padding-safe even for `H % 32 != 0`:
  `generic_reductions.cpp:569-576` runs `fill_implicit_tile_padding(input, 0)` before the
  reduce (and the input here is the fresh temporary `prod`, so the in-place fill is
  harmless). The `transpose → to_layout(ROW_MAJOR)` round-trip yields the `T_cap` values
  contiguously.
* **The NaN chain is complete and it is stopped.** `grad_grouped`'s trailing rows are
  uninitialized DRAM, which as bf16 *can* be Inf/NaN (exponent-all-ones is ≈0.78 % of random
  16-bit words, and DRAM is never scrubbed — `bank_manager.cpp:448,559`,
  `TT_METAL_CLEAR_DRAM` off by default). `y_grouped`'s trailing rows are deliberately 0
  (`moe_ffn_swiglu_op.cpp:96-107`) and `grouped_scores`' trailing slots are 0, so
  `0 × NaN = NaN` appears in both `d_expert_out` and `dot`. Both are contained:
  `d_expert_out` is only ever consumed row-sliced or K-sliced to `[offsets[e],
  offsets[e+1])`; and `dot`'s NaN flows into `moe_group_op` Step B where the one-hot row is
  all zeros (`k_slot = 0xFFFF`), producing NaN in `sparse_dot_tile` — which
  `moe_ungroup` then **skips at writeback** for every `plan[i] == SENTINEL` row
  (`rmw_writer.cpp:267-270`) and never reads for rows `≥ offsets[E_local]`.
  **NaN does not reach `scores`' gradient.** This is correct but load-bearing on a single
  sentinel check.
* **Lifetime is safe.** Captures are `expert_out`, `grouped_scores`, `out` (TensorPtrs) and
  `metadata`, `local_expert_ids` (by value); `plan`/`offsets` are correctly *not* captured.
  `expert_out->get_value()` (= `y`) is never deallocated by `moe_ffn_swiglu_fw`'s backward
  (which frees only `activated`, `up_proj`, `d_activated`, `d_gate_proj`, `d_up_proj`,
  `dX_via_*`) nor by the Python caller (which force-deallocates only `pre_add_output` and
  `shared_out`, `moe_sparse_ep.py:180-181`) — **and the backward ordering saves it anyway**:
  `moe_ungroup_op`'s node is downstream of `y`, so reverse-post-order runs it *before* the
  ffn's node.

**Low — asymmetric `is_grad_initialized()` guard.** `moe_ungroup_op.cpp:43` calls
`out->get_grad()` unconditionally where `moe_group_op.cpp:61,72` guards both steps. If
`out`'s node runs but no consumer ever called `add_grad`, `d_ungrouped` is a
default-constructed `ttnn::Tensor` and `metal::moe_group`'s storage-type check faults.
Contrived, but inconsistent with the sibling op.

---

## Test coverage gaps

Ranked by how much risk each gap leaves uncovered.

| Gap | Evidence |
|---|---|
| **`ops::moe_group_op` and `ops::moe_ungroup_op` are never instantiated by any C++ test.** `moe_group_op_test.cpp` and `moe_ungroup_op_test.cpp` call `ttml::metal::moe_group`/`moe_ungroup` **directly**, so *both autograd wrappers' backward closures are dead code as far as CI is concerned* — including the whole uint32 one-hot `d(scores)` pipeline, the `H = K` ungroup call, the two-node sync trick, both `is_grad_initialized()` branches, and the plan re-derivation. | `tests/ops/moe_group_op_test.cpp`, `tests/ops/moe_ungroup_op_test.cpp` |
| **`moe_ungroup` with `H < 32`** — the `H = K ∈ {2..8}` backward configuration — is untested at any level. Minimum tested `H` is 64. I traced every `H`-dependent loop bound, CB page size and NOC transfer and found them correct, but inspection is currently the only validation. | ibid. |
| **`moe_ffn_swiglu_op` is arch-gated off.** `GTEST_SKIP` unless `arch == BLACKHOLE` (`:31`, `:241`), and the Python sparse-MoE test skips unless `"blackhole" in ttnn.get_arch_name()` (`test_deepseek_sparse_moe.py:143-145`). **On Wormhole the MoE FFN has zero coverage, forward and backward.** | `tests/ops/moe_ffn_swiglu_op_test.cpp` |
| **The production `layernorm_bw` branch is never compiled by a test.** All five cases use `C ∈ {20,33,8462,8191,213}` → `mask_w ∈ {20,1,14,31,21}`, **never 0**. Real GPT-2 widths (768/1024/1600) all give `mask_w == 0`, exercising the untested `else` branches at `layernorm_bw_kernel.cpp:127-130` and `:283-286` — which are also the *least* defensive code (they rely purely on implicit `mul_tiles`-into-DEST accumulation with no explicit `zero_dst_reg`). | `tests/ops/layernorm_bw_fused_op_test.cpp:196-214` |
| **There is no test of `ops::layernorm` (the autograd entry point) at all**, and no test of the fused **fw→bw stats handoff** — the bw tests feed host-computed fp32 `mean`/`rstd`. This is exactly the hole the `be7e3e2584e` revert message calls out, and it is what lets finding **§2/#4** hide. | `layernorm_fw_fused_op_test.cpp` (fwd only), `layernorm_bw_fused_op_test.cpp` (bwd only) |
| **SwiGLU and MoE-FFN backwards are exercised only with an all-ones output gradient.** A constant grad is invariant under row/column permutations and transposed `dW` accumulations — precisely the bug class these ops are most exposed to (their `dW` paths flatten and transpose). The Python MoE test deliberately avoids this (`test_deepseek_sparse_moe.py:206-216`); the C++ tests should too. | `swiglu_op_test.cpp:301` (all 14 bwd tests), `moe_ffn_swiglu_op_test.cpp:293` |
| **`moe_ffn_swiglu`'s single backward test has no value reference** — it asserts only shapes, `isfinite`, `dW == 0` for the empty expert and `dW != 0` elsewhere. | `moe_ffn_swiglu_op_test.cpp:246-352` |
| **The rmsnorm fused-vs-composite *backward* parity check is numerically vacuous at realistic shapes.** `allclose(rtol=1e-3, atol=2e-3)` with `mse_loss` over the full volume gives `dL_dout ≈ 2·out/n`; at `{64,1,256,384}`, `n = 6.29e6` → grads ≈ `3e-7…2e-5`, i.e. **atol is 100×-6000× the signal**. Only `{1,1,2,32}` gives a meaningful check. Similarly `rmsnorm_op_test.cpp:152` asserts `dL_da ≈ zeros` (a smallness check, not a correctness check) and `:58` uses `atol=1e-2` against `~1e-4` expected values. | `rmsnorm_op_test.cpp:379-380` |
| **`S % 32 != 0` with `B > 1` is never tested for SwiGLU** — the exact trigger for §7's headline finding. `swiglu_op_test.cpp:496` has `S=48` but with `B=1`, where the view is coincidentally correct; `:499` (`S=96`) is aligned despite its `NonAligned` name. No test has `N > 1`. | `swiglu_op_test.cpp:334-368, 455-502` |
| **No gradient-accumulation test for any of the 7 ops.** No test calls `backward()` twice into one parameter, none uses `retain_graph=True`, and every parity helper allocates separate tensors per path with `reset_graph()` between. So `add_grad`'s `ttnn::add(m_grad, grad)` branch (`autograd/tensor.cpp:62`) is only ever hit incidentally — and it is where the polynorm fp32/bf16 mix would first surface. | all 11 test files |
| **No finite-difference gradcheck harness exists anywhere in `tests/`** (two independent full-text sweeps). | — |
| **No running golden-loss E2E.** `tests/model/nano_gpt_test.cpp` builds Llama (RMSNorm + SwiGLU) and has a golden-loss table with `EXPECT_NEAR 1e-3`, but is force-disabled by `constexpr bool is_nigthly_tt_train_tests_enabled = false;` (`:33`, issue 37337). `gpt2s_test.cpp` runs no training step, so LayerNorm has **zero** E2E coverage in C++. | `tests/model/nano_gpt_test.cpp:33,329-343` |
| **No module-level tests.** `tests/modules/` contains only `distributed/linear_test.cpp`. `RMSNormLayer`, `LlamaMLP`, `LlamaBlock`, `GPTBlock` and `DeepSeekMLP` have no C++ test; `LayerNormLayer` appears only in a parameter-*name* test. | `tests/modules/`, `tests/model/model_names_test.cpp:21-32` |
| **Ops with no backward test at all:** `layernorm_moreh`, `ops::layernorm`, `polynorm3_composite`, `swiglu_composite`, `ops::moe_group_op`, `ops::moe_ungroup_op`; `composite_layernorm` only via one 3-element tensor. | — |
| **Composite-vs-fused parity in *both* directions** exists only for rmsnorm (and degenerately for silu). Forward-only for polynorm. **None at all** for layernorm (the fused and composite paths are graded against *different* references on *non-overlapping* shapes), swiglu, or moe_ffn_swiglu. | — |
| **Never tested:** non-tile-multiple `C` for polynorm's positive path (it is a hard throw); non-tile-multiple `H`/`I` for moe_ffn; `N > 1` for rmsnorm despite a live `[B, num_heads, S, head_dim]` call site (`qwen3/attention.py:111-112`); `grouped`'s within-slot pad rows `== 0` (deliberately skipped, yet moe_ffn depends on it); T_cap saturation / fully-skewed routing (`make_metadata_shuffle` always emits K *distinct* experts, so duplicate-expert routing is never generated and the worst-case-capacity path is never correctness-checked); `dropout_prob > 0` for swiglu; `beta = nullopt` for either layernorm variant; `return_mean_rstd = false`; any dtype other than bf16; polynorm grad **dtype** or an optimizer step. | — |
| **Test-quality bugs worth fixing while in these files:** `rmsnorm_op_test.cpp:327` copies the RNG (`auto` instead of `auto&`) so repeated `CompareKernelVsComposite` calls reuse identical data; `polynorm_op_test.cpp:207-211` has a single-valued `BackwardKernelVariant` enum driving a one-iteration loop; `silu_op_test.cpp:84` computes `allclose_strict` and never asserts it. | — |

---

## Other Potential Issues (unproven, or too weak to headline)

1. **`layernorm_fw`'s stats CBs are 2× oversized.**
   `layernorm_fw_program_factory.cpp:288-289, 297-298` pass `default_data_format`
   (`Float16_b`) together with `float32_single_tile_size_bytes`, wasting ~4 KB L1/core and
   keeping the row partial sums at bf16 precision. The backward's twin CBs use
   `precise_data_format` correctly. **Do not fix this in isolation** — see §2/#4; the
   missing `reconfig_data_format` calls must land first.

2. **`rmsnorm_fw` uses `reduce_tile` where the rest of the repo works around it.** The
   forward computes `mean(x²)` with `reduce_tile` (`rmsnorm_fw_kernel.cpp:299-306`) while
   its own backward, `softmax_kernel.cpp:347-361`, `cross_entropy_bw_kernel.cpp:342-356`
   and `layernorm_fw_kernel.cpp:99-105` all use a matmul-reduce instead, with
   `rmsnorm_bw_kernel.cpp:217-218` explicitly citing "a bug in reduce_tile that causes
   precision issues". The fp32 partials are demoted to Tf32 on unpack into Src
   (`reduce.h:105-107`), and the resulting `rms` sets the accuracy floor of both directions.
   **The asymmetry is provable from source; the magnitude needs hardware.**

3. **`reduce_uninit()` is called with the default `icb = 0`** (`rmsnorm_fw_kernel.cpp:307`),
   which resolves to `cb_input` (bf16) while the reduce's operand-A was the **fp32**
   `cb_rms_before_reduction_intermediate`. `reduce.h:105-108` documents this argument as the
   fp32→Tf32 SrcA-format restore on Wormhole. It is a **no-op today**
   (`llk_math_reduce.h:487-489` is an empty body), so latent only. It also runs *before* the
   pack (`:307` vs `:325`), clearing the packer edge-zero mask, so the returned `rms`
   tensor's tile padding holds `sqrt(dest-garbage + eps)` — possibly NaN. No consumer reads
   those columns.

4. **Blackhole L1 aliasing in `moe_group`'s `cb_scan`.**
   `moe_group_program_factory.cpp:37` hardcodes `kL1_ALIGN = 32` and computes
   `off_page_bytes_host = round_up(4(e_local+1), 32)` (`:154`), while the kernel derives it
   as `round_up(4(e_local+1), DRAM_ALIGNMENT)` (`moe_group_combined_kernel.cpp:115,184-185`)
   — and `DRAM_ALIGNMENT` is **64** on Blackhole. Whenever `4(e_local+1) > 128` and
   `4(e_local+1) mod 64 ∈ (0,32]`, the kernel's `stage` region is 32 B larger than the host
   assumed, shifting `leids_buf`/`counts`/`offsets`/`cursors` past
   `shared_tables_offset` (`:203-204`). At `e_local = 32` (exercised by
   `MoeGroupTest.LargeELocal`) `cursors[31]` aliases `shared_local_counts[0]`. Traced as
   **benign** — `shared_local_counts` is dead by the time `cursors` are written in phase 3
   (`:400-411`) — which is consistent with the test passing on BH. But it is accidental; any
   reordering or a larger delta would corrupt live `cursors` and produce a wrong `plan`.
   *Fix:* use `hal::get_dram_alignment()` host-side. **Unproven as a functional bug.**

5. **L1 destination alignment of CB-relative sub-buffers on Blackhole.** Both
   `moe_group_combined_kernel.cpp:233` and `moe_ungroup_rmw_writer.cpp:144` rely on their
   read destinations being page-aligned *relative to the CB base*, per their own comments
   ("BH requires the L1 destination start to be aligned to that page size"). CB bases are
   allocated with 16 B L1 alignment, not 64 B, so absolute alignment is not guaranteed by
   construction. Pre-existing in the forward path, which passes on BH. **Missing evidence:**
   the exact NOC constraint on the L1 side of a DRAM read, and the actual CB-base alignment
   guarantee.

6. **`polynorm_fw`'s reader aliases `cb_w0` as its weight-scalar scratch CB**
   (`reader_polynorm_fw_interleaved_start_id.cpp:43`, `cb_scratch = c_3 == cb_w0`), so
   `cb_w0`'s `received` counter is bumped 4× while the **raw** weight tile is resident, and
   the compute kernel's `cb_wait_front(cb_w0, 1)` can pass at that moment. Safe today only
   because compute also waits on `cb_bias`, which the reader pushes last. The BW reader uses
   a dedicated scratch CB (`c_23`). One reordering from producing `coeff = 0` for rows 1-31.

7. **`layernorm_fw`'s `return_mean_rstd == false` path has never run.**
   `layernorm_fw_program_factory.cpp:355-358` creates a `BufferConfig{device, 0, 0, DRAM}`
   dummy purely to synthesize `TensorAccessorArgs` for the unused accessors; `Buffer`
   validation short-circuits at `size == 0` so `page_size == 0` is never checked. No caller
   passes `false`. **Missing evidence:** whether `TensorAccessorArgs`/`CreateBuffer` tolerate
   `page_size == 0` on device.

8. **Mid-kernel `compute_kernel_hw_startup` inside `tile_regs_acquire` windows** —
   `polynorm_fw_kernel.cpp:202,215,225` (3× per output tile), `polynorm_bw_kernel.cpp:131`,
   `layernorm_bw_kernel.cpp:504,516`. Each re-runs the full HW startup including
   `llk_math_pack_sync_init` / `llk_pack_dest_init`. The kernels' own `TODO(#52395)` flags
   the API misuse; the pattern is repo-wide (`cross_entropy_bw_kernel.cpp` has 9), so it
   cannot be called wrong by inspection.

9. **Both norm kernels are only "accidentally" DEST-safe.** Correctness depends on two
   undocumented behaviours — `mul_tiles*` accumulating into DEST while `add/sub_tiles*`
   overwrite, and the packer ZEROACC-ing the DEST half on release. Under those rules I found
   no remaining hazard, but several sites are safe only by luck:
   `compute_dy_gamma_sum` never zeroes `sum_register`/`working_register`
   (`layernorm_bw_kernel.cpp:92-131, 242-291`); `compute_variance_reduced_to_one_tile` lets
   `mask_register` alias `mean_register` (`layernorm_fw_kernel.cpp:202-210`), safe only
   because it happens on the last column; and both kernels use DEST index 3 against a hard
   capacity of 4 (`fp32_dest_acc_en` + SyncHalf). Any change to `block_size`, `DstSync` or
   `fp32_dest_acc_en` silently breaks these. Polynorm has the same zero-headroom situation.

10. **`mul_init`'s `acc_to_dest` default is `true`** and both norm backwards rely on it being
    *discarded* for `ELWMUL` (hardcoded 0 on WH/BH). On Quasar the LLK computes
    `EN_DST_ACC = acc_to_dest ? 1 : (high_fidelity ? 1 : 0)`, which would accumulate into a
    never-zeroed register (`rmsnorm_bw_kernel.cpp:124`). Portability, not a current bug.
    Relatedly, the `NOTE(maciek)` premise at `rmsnorm_bw_kernel.cpp:53-56, 81-84` is
    factually wrong (`mul_tiles_bcast_*` overwrite DEST, they do not accumulate), costing 2
    wasted `copy_tile`s per output tile — correctness-neutral.

11. **Program hashes omit memory config / buffer type** in `rmsnorm_fw`, `rmsnorm_bw`,
    `variable_matmul` and `swiglu_elemwise_bw`, while `TensorAccessorArgs` bake DRAM-vs-L1
    into **compile-time** args and `validate`/`create` run only on a cache miss. An
    otherwise-identical tensor moved DRAM↔L1 would hit the cached program and be addressed in
    the wrong memory space. Unreachable in current ttml (everything is DRAM-interleaved) and
    a repo-wide pattern.

12. **Re-reading `tensor->get_value()` at backward time** (every op in scope does this) would
    silently change the gradient if the value were mutated in place between forward and
    backward. I found no in-place activation mutation under `sources/ttml/` — all optimizers
    use `set_value()`, which replaces the `AutocastTensor` slots — and `step()` runs after
    `backward()`. The related lazy-precision staleness is already tracked (issue #41657,
    `autocast_tensor.cpp:56-59`). **Unproven-benign**, generic to the whole framework.

13. **`swiglu_op.cpp:76-91` permits weights with leading dims > 1**, and
    `dL_dW1.reshape([2,1,H,D])` on a `[H,D]` result then produces a view claiming twice the
    buffer's volume (`view_device` has no volume check) — both wrong math (a per-batch weight
    needs per-batch gradients, but `flatten_leading` already summed over the batch) and an
    out-of-bounds read. No in-tree caller builds per-batch weights.

14. **Consumer-side reference deviations** (not op bugs, but they change model numerics):
    DeepSeek's `RMSNormLayer` defaults to `eps = 1e-5` (`deepseek/transformer.py:16`) while
    the DeepSeek-V3 reference uses `1e-6`, and `DeepSeekConfig` has no `norm_eps` field;
    LayerNorm hardcodes `1e-6` vs PyTorch's `1e-5`; `use_per_device_seed` defaults to `true`
    in `modules/llama_block.cpp:36` but is passed `false` in
    `modules/distributed/llama_block.cpp:71`, so the non-distributed path cannot express the
    TP case and the distributed path cannot express the DP case; `write_config` never
    serializes `use_composite_layernorm` (`models/gpt2.cpp:179-189`), so the flag is lost on
    a config round-trip.

15. **`SparseMoEEP` inherits its expert layout from `config.moe_type` rather than owning it**
    (`moe.py:154-155`), so direct construction with a mismatched config raises
    `AttributeError: e_local`. And `prepare_routing_weights` mutates `self._token_counts`
    inside the forward (`moe.py:283-284`), which `memory_efficient_runner` re-runs during
    backward — double-counting per step, benign today only because both consumers are
    scale-invariant.

16. **`moe_sparse_ep.py:180-181` calls `.deallocate(force=True)`** on
    `pre_add_output.get_value()` and `shared_out.get_value()`, which frees the device buffer
    even though the autograd `Tensor` still references it. The accompanying comment argues no
    backward reads those values, and I confirmed that for the three cited consumers
    (`binary.add`, `all_reduce(noop_backward)`, `ToLayout`). It is nonetheless a pattern that
    breaks silently the moment a consumer's backward starts reading its forward output.

---

## Method notes / what was explicitly ruled out

To keep the headline list free of false positives, these were investigated and **cleared**
with code evidence (details in the per-op sections):

* the `swiglu_elemwise_bw(x, y, z, x)` input/output aliasing, in **both** callers;
* the fused `silu'` expression and output ordering;
* dropout mask reproducibility across the forward/backward program pair, including
  `use_per_device_seed`, and the `TTML_SWIGLU_FORCE_COMPOSITE` equivalence;
* **every** explicit `.deallocate()` call in `swiglu` and `moe_ffn_swiglu` as a *correctness*
  matter — ground truth is `Tensor::deallocate(force=false)` requiring
  `tensor_attributes.use_count() == 1` **and** sole device-memory ownership
  (`ttnn/core/tensor/tensor.cpp:124-155`), so several are silent no-ops (a perf miss) and
  none is a use-after-free;
* `expected_M_tiles` as a possible source of dropped rows or OOB writes under skewed routing
  (the kernels re-derive the partition from the runtime offsets);
* `variable_matmul_k_sliced`'s returned rank/shape versus `add_grad`'s check (rank-4 and
  exact — the `std::logic_error` I initially suspected cannot fire);
* `ttnn::eq` on UINT32 with an outer-product broadcast (supported, integer-exact, unit-tested);
* the two-node primary/sync backward trick in `moe_group_op`;
* the `beta_val` temporary lifetime at `layernorm_op.cpp:86` (valid — lifetime extension);
* `ModuleBase::register_tensor` setting `requires_grad = true`, so parameters created via
  `create_tensor(value)` are not silently frozen;
* the `w1`/`w2`/`w3` ↔ Llama gate/down/up mapping at every call site (cross-checked against
  `tools/weight-utils/llama_export.py:176-178`);
* `rmsnorm_composite`'s backward math, including eps handling;
* `moe_group`'s plan determinism, `T_cap` sufficiency, and cross-expert RMW accumulation;
* the full uninitialized-DRAM → NaN chain through the MoE backward (contained by the plan
  `SENTINEL` checks);
* `moe_sparse_ep.py`'s MoE block versus the DeepSeek-V3 reference, operation by operation
  (sigmoid/softmax gate, biased selection with unbiased weights, group routing, top-k
  renormalization, `route_scale`, single score application, shared-expert placement, residual,
  and the aux-loss-free bias update) — **all correct**;
* the `(d, b, s)` argument threading between `moe_group_op`, `moe_ffn_swiglu_fw` and
  `moe_ungroup_op` at the one production call site.
