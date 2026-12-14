# AutoDebug — Proactive correctness audit of tt-train host autograd ops

**Scope of this run:** `unary_ops`, `binary_ops`, `matmul_op`, `linear_op`, `embedding_op`,
`dropout_op`, `reshape_op`, `losses` (mse / cross-entropy / nll), `rand_op`, `randn_op`,
`sampling_op`, `softmax_backward_op`, `newton_schulz_op`.

**Repo:** `/Users/jmalone/work/tt-metal`, branch `jmalone/async-rl` @ `4f221dfb62d`.
**Method:** static inspection only — no hardware was available and nothing was built or run.
Every finding below cites `file:line`. Claims that inspection could not settle are marked
UNCERTAIN and say what would settle them.

This was not a single failing repro. It is an audit, so the headline list is ordered by
*defect severity × reachability*, and I have been deliberately aggressive about demoting
attractive-but-unproven hypotheses to **Other Potential Issues**. Nine hypotheses I went in
with turned out to be false; they are recorded in §"Hypotheses tested and refuted" so the
same ground does not get re-plowed.

---

## Headline findings (severity-ranked)

| # | Op | Defect | Blast radius today |
|---|---|---|---|
| **H1** | `softmax_backward_op` | `num_rows` mixes padded volume with logical H/W and truncates `height_tiles` → skipped rows, hard fatal, or **out-of-bounds DRAM read/write** | Latent — no caller outside its own test |
| **H2** | `binary_ops` | `unbroadcast_grad` passes an **empty** dim list to `moreh_sum`, which means "reduce ALL dims" → silently collapses a gradient to a scalar | Python-reachable; no in-repo C++ trigger |
| **H3** | `losses::nll_loss` | Demands TILE + INT32 targets (tt-train produces ROW_MAJOR + UINT32); `prediction` is reshaped but `target` is not; zero validation | Dead code, but exported to Python |
| **H4** | `embedding_op` | No vocab-alignment guard; `ttnn::embedding_bw` leaves the last partial tile-row of the weight gradient **un-zeroed** | Guarded in C++ module + Python `VocabParallelEmbedding`; **not** guarded in Python `Embedding` |
| **H5** | `matmul_op` | `matmul_backward` reshapes `out_grad` using a row count derived from `a`; wrong whenever `transpose_a=true` and K≠M | Python-reachable; only test uses 2×2 (K==M) |
| **H6** | `reshape_op` | No volume validation; `ttnn::reshape` has two view doors that fire *before* the volume check → silent over-sized tensor aliasing a smaller allocation | Python-reachable |
| **H7** | `linear_op` | The tile-alignment guard that routed non-tile-multiple S to the padding-aware moreh backward was deleted; dead locals are its residue; no test | Correct today only via undocumented TTNN internals |
| **H8** | `unary_ops` | `dim=-1` **hard-fails** in both `log_softmax` variants (`ttnn::max` normalizes negative dims, `moreh_sum`/`moreh_softmax` do not) | Loud; Python-reachable, and it is the idiomatic call |
| **H9** | `unary_ops` | `broadcast_batch` silently produces batch `input_batch × new_batch_dim` when `shape[0] > 1`, then throws in backward | Python-reachable only |
| **H10** | `sampling_op` | A mismatched/out-of-range `seed_axes` silently degrades to **identical noise on every device** (`log_debug` only) | Live GRPO risk on caller error |
| **H11** | `losses::cross_entropy_loss` | The `grad` contract documented for `metal::cross_entropy_bw` is wrong, and the live production `NONE` + `loss_mask` path has **zero** tests | Doc + coverage |

The table is ordered by **defect severity**. Every headline was re-derived from source in the main
agent, not taken on a subagent's word; H7 is the only one where I explicitly do **not** claim a
wrong value today (it is a deleted guard whose safety now rests on undocumented TTNN internals).

**If you want an order to actually fix them in,** weight by reachability too:

1. **H4** (`embedding_op` vocab guard) — reachable *today* from Python `ttml.modules.Embedding`
   with a real vocab like 50257, and silently wrong. One-line guard; the deep fix is upstream.
2. **H2** (`unbroadcast_grad` empty dims) — silently wrong gradient, Python-reachable, three-line fix.
3. **H6** (`ops::reshape` volume check) — one assertion that converts three separate
   silent-corruption paths (H2's reshape, H5's grad view, and `ops::reshape` itself) into clean errors.
4. **H1** (`softmax_backward` `num_rows`) — most severe defect, zero callers. Fix before the op
   acquires one; the patch is five lines copied from the working forward.
5. **H10** (`seed_axes` validation) — silent duplicate GRPO completions on a caller typo.
6. **H8**, **H5**, **H9**, **H3**, **H7**, **H11** — loud failures, dead code, or docs/tests.

---

# Per-operation findings

## 1. `unary_ops` — `relu`, `gelu`, `silu`, `log_softmax`, `log_softmax_moreh`, `mean`, `broadcast_batch`, `exp`, `clip`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/unary_ops.cpp`

### H8 — `dim = -1` hard-fails in both `log_softmax` variants

* **`ops::log_softmax(t, -1)`** — `unary_ops.cpp:74`. The forward at
  `ttnn_fixed/trivial_ttnn_ops.cpp:51` calls `ttnn::max(t, dim, /*keepdim*/ true)`, which **does**
  normalize negative dims (`ttnn/cpp/ttnn/operations/reduction/generic/reduction_common.cpp:56-57`).
  Four lines later, `trivial_ttnn_ops.cpp:55` calls `sum_over_dim` → `ttnn::moreh_sum`, whose
  `get_dim` has **no** negative-dim branch (`ttnn/cpp/ttnn/operations/moreh/moreh_helper_functions.cpp:455-470`,
  verified) and whose validator is
  `TT_FATAL((dim >= 0 && dim <= MAX_NUM_DIMENSIONS), "dim must be between 0 and {}")`
  (`moreh_helper_functions.cpp:347`, verified). **Two reductions inside one function disagree on
  the dim convention.**
* **`ops::log_softmax_moreh(t, -1)`** — `unary_ops.cpp:87`. `ttnn::moreh_softmax`'s `dim`
  parameter is **`uint32_t`** (`ttnn/cpp/ttnn/operations/moreh/moreh_softmax/moreh_softmax.hpp:14`,
  verified), so `-1` becomes `4294967295` and trips `TT_FATAL(dim < input_rank)` with a
  misleading message.
* **Trigger:** any call with a negative dim. Both are exported to Python at
  `nanobind/nb_ops.cpp:591-592`, where `dim=-1` is the natural PyTorch idiom.
* **Behaviour:** loud `TT_FATAL` in the **forward**, not a wrong value. Severity is API
  usability, not silent corruption.
* Note the same constraint applies to `ttnn_fixed::sum_over_dim`'s other callers
  (`rmsnorm_op.cpp:172`, `polynorm_op.cpp:92`) — both pass non-negative dims today.
* Cosmetic contributor: `sum_over_dim(const ttnn::Tensor&, uint32_t dim)`
  (`ttnn_fixed/trivial_ttnn_ops.hpp:12`) takes an **unsigned** dim while every caller and callee
  uses `int`. The `int → uint32_t → int` round-trip is value-exact under C++20's modular
  conversion, so it is **not** itself a bug — but an `int` parameter would have surfaced the
  negative-dim problem to the type system.

### H9 — `broadcast_batch` is silently wrong for `shape[0] > 1`

* `unary_ops.cpp:143-159`. The guard at `:144` only catches `new_batch_dim == 1` and
  `shape[0] == new_batch_dim`. The `{1,X,Y,Z}` precondition exists **only as a comment** at `:149`.
* `ttnn::repeat` is *multiplicative* (torch `.repeat`, not `.expand`) — output dim
  = `input[i] * repeats[i]` (`ttnn/cpp/ttnn/operations/data_movement/repeat/device/repeat_device_operation.cpp:79`),
  and nothing requires the repeated dim to be 1.
* **Trigger:** `shape = [2,1,32,64]`, `new_batch_dim = 4`.
  **Forward produces batch 8**, not 4. Backward then calls `ttnn_fixed::sum_over_batch`, which
  reduces dim 0 fully to 1 (`trivial_ttnn_ops.cpp:45-47`), so `add_grad` compares `[1,1,32,64]`
  against the value shape `[2,1,32,64]` and throws
  `std::logic_error("Shapes of gradients are not equal…")` at `autograd/tensor.cpp:43-46`.
* **Reachability:** only `nb_ops.cpp:590` and `tests/autograd/autograd_test.cpp:97`, and the test
  uses `shape[0] == 1` — exactly the case that works. No production caller.

### `ops::mean` is rank-4-only (Medium-low, latent)

`unary_ops.cpp:115` hardcodes the output as `ttnn::Shape({1,1,1,1})`. For a rank-2 input the
forward only emits a `log_warning` (`moreh_helper_functions.cpp:372-379`, since `expand_to_max_dim`
pads both shapes with 1s), but the backward passes a rank-2 `input_grad_shape` alongside a
`dims = {0,1,2,3}` derived from the rank-4 grad
(`ttnn/cpp/ttnn/operations/moreh/moreh_mean_backward/moreh_mean_backward.cpp:20-32`), and
`get_output_grad_shape`'s `TT_FATAL(dim < rank)`
(`.../device/moreh_mean_backward_program_factory.cpp:47`) fires on `dim=2`. `mse_loss` inherits
this. All 26 `mse_loss` call sites pass rank 4, so it is latent.

### No issues found (verified)

* **`relu`** — `ttnn::relu_bw(grad, input)` argument order is correct
  (`ttnn/cpp/ttnn/operations/eltwise/unary_backward/unary_backward.cpp:518-519`), computes
  `grad * (input > 0)` via strictly-greater `gtz` (`:521`), giving **0** at `x == ±0.0` and at NaN
  (`ckernel_sfpu_comp.h:118-127`) — matches PyTorch exactly.
* **`gelu`** — forward/backward are **consistent**. `ttnn::gelu(x)` with one argument binds the
  `GeluVariant` overload defaulting to `ACCURATE`
  (`ttnn/cpp/ttnn/operations/eltwise/unary/unary.hpp:131-136`); GELU is deliberately excluded from
  the `fast_and_approximate_mode` macro list at `unary.hpp:114`. The backward's `approx_mode="none"`
  selects the erf-GELU derivative, matching. (Had they mismatched, max derivative error would be
  8.68e-4 at x ≈ ±2.02 — below bf16 resolution anyway.)
* **`silu`** — the asymmetric argument order is **correct and required**:
  `ttml::metal::silu_bw(input, dL_dout)` (`metal/ops/silu_bw/silu_bw.hpp:11-14`, verified) is
  input-first; `ttnn::silu_bw(grad, input)` (`unary_backward.hpp:392-396`) is grad-first.
  `unary_ops.cpp:62-64` uses each correctly. `res.front().value()` cannot throw (size is
  unconditionally 1 and `input_grad.value_or(empty_like(input))` guarantees engagement).
* **`log_softmax` math** — forward is the stable `(x−max) − log Σexp(x−max)`; backward computes
  `g − exp(y)·Σg`, and since `exp(log_softmax) = softmax` this is exactly the analytic JVP
  `g_i − p_i·Σ_j g_j`. Correct for any dim (binary_ng accepts per-dim broadcast up to rank 6,
  `binary_ng_device_operation.cpp:434-455`).
* **Tile padding in `log_softmax`** — safe. `ttnn::max`/`ttnn::sum` call
  `fill_implicit_tile_padding` with the reduction identity **before** reducing
  (`generic_reductions.cpp:576`, `get_pad_value` at `:94`, verified), and `moreh_sum`'s W-reduce
  masks padding from the *logical* shape (`moreh_sum_w_program_factory.cpp:39-43`). So `[2,1,1,4]`
  gets the true max over 4 elements and a sum over 4, not 32.
* **`log_softmax_moreh` LOGSOFTMAX variant** — the classic "expects `exp(logsoftmax)`" bug is
  **not** present: every backward kernel has an `#ifdef LOG` branch that applies `exp_tile` to the
  passed output and computes `dx = dy − exp(y)·Σdy` (`moreh_softmax_backward_w.cpp:30-80`), i.e.
  it *requires* the log-softmax output, which is what `out->get_value()` is. Numerically
  cross-checked against `unary_ops_test.cpp:116`'s expected gradients.
* **`mean`** — the fwd `keep_dim=true` / bwd `keep_dim=false` mismatch is **benign**, and I
  verified this independently of the subagent. With `dim=nullopt`, `keep_dim=false` hits an
  explicit `// do nothing` branch (`moreh_mean_backward.cpp:23-24`) and `get_output_grad_shape`
  reconstructs `[1,1,1,1]` (`moreh_mean_backward_program_factory.cpp:38-52`), so both flags emit an
  identical program. The divisor is `num_dim = Π logical input_grad_shape[dim]`
  (`:258-261`) → grad = `ones(input) * g / numel`. **Correct.** Forward likewise divides by the
  *logical* extent per axis (`scaler = 1.0f / origin_W`, `moreh_mean_w_program_factory.cpp:122`,
  verified) with padding masked, so `[1,1,3,5]` divides by **15, not 1024** — `mse_loss` does not
  inherit a scale bug.
* **`exp` / `clip`** — `exp_bw` is `(grad, input)` returning `grad * exp(input)`; `clip_bw`
  forwards to `clamp_bw` whose mask is `ge(input,lo) && le(input,hi)` — **inclusive at both ends**
  (`unary_backward.cpp:58-62`), matching `torch.clamp`. Index `res[0]` is in range for both.
* **Lifetime** — every lambda captures `TensorPtr` (shared_ptr) by value plus trivially-copyable
  scalars; `NodeId` holds only a raw `Graph*` so there is no shared_ptr cycle; `out` is guaranteed
  alive through backward. `gelu`'s `static const std::string approx_mode` (`:50`) has program
  lifetime. No dangling. Every `set_value` call site in `sources/` is on a *parameter*, never on an
  op output between forward and backward, so `log_softmax`'s backward read of `out->get_value()` is
  safe.

---

## 2. `binary_ops` — `operator+` ×3, `operator-`, `operator*` ×2, `operator/`, `min`, `max`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/binary_ops.cpp`

### H2 — `unbroadcast_grad` with an empty `broadcast_dims` reduces over ALL dims

* **Root cause:** `binary_ops.cpp:61-82` builds `broadcast_dims` by right-aligning the two shapes
  and pushing only the axes that *differ*, then hands the vector to
  `ttnn::moreh_sum(grad, broadcast_dims, keep_dim=true, …)` at `:70-76`. But
  `was_broadcasted` (`:32-48`) returns `true` as soon as the **ranks** differ (`:37-39`), even when
  every right-aligned dim matches — in which case `broadcast_dims` is **empty**.
* **And an empty `SmallVector` means "all dims" to moreh.** Verified directly at
  `/Users/jmalone/work/tt-metal/ttnn/cpp/ttnn/operations/moreh/moreh_helper_functions.cpp:466-468`:
  ```cpp
  dims = std::get<ttsl::SmallVector<int64_t>>(dim.value());
  if (dims.empty()) {
      initialize_dims_with_range(dims, input_rank);   // 0..rank-1
  }
  ```
  So the intended no-op becomes a **full reduction to a scalar**.
* **Exact triggering configuration and wrong value:**
  `a` value shape `[32,32]` (rank 2), `b` value shape `[1,1,32,32]` (rank 4), any of `+`, `-`, `*`.
  Forward output / grad shape is `[1,1,32,32]`. `was_broadcasted(a, grad)` → true (ranks differ).
  `unbroadcast_grad` → `broadcast_dims` empty → `moreh_sum` over `{0,1,2,3}` → `[1,1,1,1]`
  holding the **total sum** (1024 for a ones grad). Then `input_rank != grad_rank` triggers
  `ttnn::reshape(reduced, [32,32])` at `:81`, which satisfies every clause of
  `tile_tensor_view_reshape_possible` (TILE, rank ≥ 2, `32 % 32 == 0` both, padded last dims equal)
  and takes the metadata-only view at
  `ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp:632-634` — the branch whose own
  comment reads *"This is completely incorrect but it is due to issue 15137 or issue 15558"*.
  **`a`'s gradient becomes a `[32,32]` view of a single tile: element `[0,0] = 1024`, the rest tile
  padding — instead of all ones. No error is raised.**
* A rank-1 variant fails loudly instead: `a = [4]`, `b = [1,1,1,4]` → the rank-1 target fails the
  `rank() >= 2` gate at `reshape.cpp:628-630` → `TT_FATAL(false, "Attempting to reshape between two
  shapes with different volumes")` (`:637`).
* **Reachability:** all three affected overloads are exported to Python
  (`nb_ops.cpp:85-110`). I checked every production `TensorPtr` in `sources/ttml/modules/` and
  `sources/ttml/models/` — they are **all rank 4**, so no in-repo C++ path triggers it today. It is
  a live hazard for Python users and for any new C++ code that mixes ranks.
* **Fix:** in `unbroadcast_grad`, return `grad` (reshaped to `input_shape` if ranks differ) when
  `broadcast_dims.empty()`.

### Confirmed secondary defects

* **`min` / `max` have no broadcast handling at all** (`binary_ops.cpp:242-263`). Unlike
  `operator/` — which at least throws a clear message (`:202-204`) — they neither unbroadcast nor
  guard. `min_bw`'s outputs carry the broadcast output shape, so a broadcast operand feeds a
  wrong-shaped grad into `add_grad` → `std::logic_error` at `tensor.cpp:43-46`. Loud. No C++
  production callers; only the two tests.
* **`operator*(TensorPtr, float)` forward/backward approximation modes mismatch.** Forward
  `ttnn::multiply(a->get_value(), b)` (`:186`) leaves `fast_and_approximate_mode` unset →
  `value_or(false)` → accurate SFPU path (`binary.cpp:1304`). Backward
  `ttnn::multiply(out->get_grad(), b, true)` (`:188`) binds the 3-arg bool overload
  (`binary.hpp:442`) → truncating FPU path. For bf16 (tt-train's default) the gradient is computed
  on a different rounding path than the forward, ~2 ULP. Cheapest fix: drop the `true`.
* **`operator*(TensorPtr, TensorPtr)` opts *out* of the accurate kernel** (`:154-166`). The
  `fast_and_approximate_mode=true` comment is accurate — it resolves to
  `multiply(const Tensor&, const Tensor&, bool)` at `binary.hpp:441`, not to the `output_dtype`
  overload. The flag's only effect is FPU-vs-SFPU selection
  (`binary_ng_device_operation.cpp:60-61`), and it is a **no-op for FLOAT32×FLOAT32**; it bites
  **bf16** only, where `true` selects the truncating FPU instead of the SFPU's round-to-nearest-even.
  This is *not* the library default (`multiply` defaults to `value_or(false)`, `binary.cpp:1277`).
  `mse_loss`'s squaring path (`losses.cpp:26-28`) goes through it.
* **`operator+(TensorPtr, ttnn::Tensor)` and `(TensorPtr, AutocastTensor)` have no unbroadcast**
  (`:89-101`). If `b` is *larger* than `a` the grad shape exceeds `a`'s value shape and `add_grad`
  throws at `tensor.cpp:43-46`. It cannot silently pass, because `add_grad`'s early return only
  fires when `!requires_grad`, and the node only exists when `a` requires grad. I swept every
  call site: the two live users are `modules/positional_embeddings.cpp:66` (a = `[B,1,S,E]`,
  b = `[1,1,S,E]`, and `b` is non-trainable) and `models/nanogpt/pos_embedding.py:81` — `a >= b`
  in both, so **no live occurrence**. Both overloads are Python-exported.

### No issues found (verified)

* **Gradient accumulation with the same tensor twice.** `add_grad` aliases on first set
  (`tensor.cpp:48`) and accumulates *out-of-place* on subsequent calls (`:62`), with the rationale
  comment at `:59-60`. For `y = a + a`: alias then `g + g = 2g`. For `y = a * a`: `a_grad` and
  `b_grad` are computed as two distinct tensors *before* either `add_grad`
  (`binary_ops.cpp:159-166` then `:169-177`), giving `2·g·x` with no read-after-write hazard.
  Both correct — and load-bearing, since `mse_loss` relies on exactly this for its factor of 2.
* **No in-place mutation hazard** inside `binary_ops`: the only intervening op is the
  out-of-place `ttnn::neg` (`:138`).
* **`operator/`** — `ttnn::div_bw` returns `{grad/b, −grad·a/b²}` in that order
  (`binary_backward.cpp:679-681, 699-700, 713-722`); `res[0]`/`res[1]` map to `a`/`b` correctly and
  `.value()` cannot throw (`are_required_outputs = {true,true}`). `rounding_mode` defaults to
  `nullopt`, which is the only mode matching the forward's `ttnn::divide`.
* **`ttnn::add`'s 8 positional args** at `:108` and `tensor.cpp:62` map correctly onto the
  11-parameter declaration (`binary.hpp:46-58`, instantiated `:243`): three `nullopt` →
  output_dtype/memory_config/output, three empty spans → the three activation slots. I swept every
  `>3`-arg `ttnn::add/multiply/subtract/divide` in `tt-train/sources` — **no misplaced argument
  anywhere**; the non-empty-span uses (`swiglu_op.cpp:101`, `moe_ffn_swiglu_op.cpp:145,231`,
  `distributed/losses.cpp:34-40`) all put activations in the right slot.
* **`moreh_sum` supports multi-dim reduction**, including `{2,3}`, `{0,1}`, `{0,2}`: the wrapper
  sorts ascending and loops single-dim prim calls high→low (`moreh_sum.cpp:20-39`), with the only
  dim constraint `0 <= dim < rank`.
* `Shape::size()` and `Shape::rank()` are the **same function** (`shape.cpp:21` → `shape_base.cpp:32`),
  so the `size()`/`rank()` mix at `binary_ops.cpp:37` vs `:41` is style, not a bug.
* `min`/`max` **tie behaviour is correct**: the shared template uses *strict* `gtz`/`ltz` on
  `other − input` plus a separate `eqz` term scaled by `0.5·grad`
  (`binary_backward.cpp:55-69`), so `a == b` splits 50/50 exactly as PyTorch does. No double
  counting. `min_bw`/`max_bw` return `std::vector<Tensor>` (not optional), so the bare `res[0]`
  indexing compiles.

### Latent constraint worth knowing

`moreh_sum` accepts only **BFLOAT16 / INT32** and requires TILE layout
(`moreh_sum_device_operation.cpp:47-48` via `moreh_helper_functions.cpp:264-287`). tt-train defaults
to bf16 so this normally holds, but a FLOAT32 tensor is constructible
(`core/tt_tensor_utils.cpp:159`) and would make **any** broadcast `+`/`-`/`*` backward `TT_FATAL`.

---

## 3. `matmul_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/matmul_op.cpp`
`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ttnn_fixed/matmuls.cpp`

### H5 — `matmul_backward` is broken whenever `transpose_a = true` and K ≠ M

* **Root cause:** `ttnn_fixed/matmuls.cpp:41-45`.
  ```cpp
  auto volume_without_features_a = a.logical_volume() / a.logical_shape()[-1];   // :41
  auto reshaped_a    = ttnn::reshape(a,        {volume_without_features_a, a.logical_shape()[-1]});        // :42-43
  auto reshaped_grad = ttnn::reshape(out_grad, {volume_without_features_a, out_grad.logical_shape()[-1]}); // :44-45
  ```
  The row count is derived from **`a`** and then used to reshape **`out_grad`**. That is only valid
  when `a`'s leading volume equals `out_grad`'s leading volume — true for `transpose_a=false`,
  **false** for `transpose_a=true`.
* With `transpose_a=true` the forward is `out = Aᵀ·B`, so `A` is `[…,K,M]`,
  `A.logical_shape()[-1] == M`, and `volume_without_features_a == K` — but `out_grad` is `[…,M,N]`
  with `M` rows.
* **Exact triggering configuration:** `a = [1,1,64,32]` (K=64, M=32), `b = [1,1,64,96]` (N=96),
  `transpose_a=true`, `transpose_b=false`.
  * `reshaped_grad = ttnn::reshape(out_grad[1,1,32,96], {64,96})` — logical volumes 3072 vs 6144.
    The last dims match by construction (96 == 96) and both second-last dims are tile-aligned
    (64 % 32 == 0, 32 % 32 == 0), so `this_is_view` at `reshape.cpp:613-619` is **true** and the
    volume check at `:625` is **never reached** → `PerformView` returns a tensor whose spec claims
    `[64,96]` over a 32×96 allocation. Rows 32-63 read **past the end of the buffer**.
  * `reshaped_a_grad = matmul(b, reshaped_grad, false, true)` → `[1,1,64,64]` instead of the correct
    `[64,32]`.
  * `a_grad = ttnn::reshape([1,1,64,64], a_shape=[1,1,64,32])` — last dims differ (64 vs 32) so
    `this_is_view` is false, `tile_tensor_view_reshape_possible` is false → **`TT_FATAL`
    "Attempting to reshape between two shapes with different volumes"** at `reshape.cpp:637`.
  * I worked through `transpose_a=true, transpose_b=true` too: the same `[K,K]`-vs-`[K,M]` volume
    mismatch, plus a `matmul` inner-dimension mismatch at `matmuls.cpp:75`. **`matmul_backward` is
    correct only when `transpose_a == false`, or when K == M.**
* **Net behaviour:** a loud failure with a misleading message, preceded by a real out-of-bounds
  DRAM read. Not silent gradient corruption.
* **Reachability / why no test caught it:** `ops::matmul_op` has **zero C++ call sites** in all of
  `tt-train`; its only entry point is the Python binding at `nb_ops.cpp:251-256`
  (`transpose_a` defaults to `false` but is settable to `True`), and no Python model or test uses
  it. The only tests of `ttnn_fixed::matmul_backward` are
  `tests/ttnn_fixed/matmuls_test.cpp:156/179/203/227`, which cover all four transpose combinations
  — but **only on 2×2 matrices**, i.e. exactly the degenerate K == M case that masks the bug.
* **Fix:** derive the grad's row count from `out_grad` itself
  (`out_grad.logical_volume() / out_grad.logical_shape()[-1]`), and reshape `a` with its own.

### Batched `b` is unsupported and unvalidated (Medium, loud)

`matmuls.cpp:54` calls `ttnn_fixed::matmul(reshaped_grad /*rank 2*/, b /*rank 4, batch>1*/, …)`.
NumPy-style batch broadcasting of a rank-2 LHS against a batched RHS is a hard
`TT_FATAL(input_shape_b[index] == 1, "When in1 rank greater than in0 rank front dimensions need to
be 1")` at
`/Users/jmalone/work/tt-metal/ttnn/cpp/ttnn/operations/matmul/device/utilities/matmul_utilities.cpp:131`.
So `a = [4,1,M,K], b = [4,1,K,N]` throws in the backward. (Batched **a** with unbatched **b** is
fine and mathematically correct — `dB` correctly sums over the batch, since B is shared.)
The onward `ttnn::reshape(reshaped_b_grad, b_shape)` at `matmuls.cpp:78` would be a 4×-volume
silent view if it were ever reached; it is not, because `:54` throws first.

### No issues found (verified)

* All four transpose-algebra comments at `matmuls.cpp:50-76` are **mathematically correct** — I
  re-derived each gradient from index notation. The defect is in the flatten/reshape plumbing, not
  the algebra.
* `transpose_a=false` cases (both `transpose_b` values), rank 2 and rank 4 unbatched: fully
  correct, including the reshapes.
* `ttnn_fixed::matmul`'s 12 positional arguments (`matmuls.cpp:19-32`) match
  `ttnn::matmul`'s declaration exactly (`ttnn/cpp/ttnn/operations/matmul/matmul.hpp:32-46`,
  verified), and `ttnn::CoreGrid(x, y)`'s ctor order matches (`ttnn/api/ttnn/types.hpp:49-55`).
* An over-large `core_grid` is **silently clamped** to the device grid
  (`matmul_program_config.cpp:466-472`), not rejected — benign, but see Other Potential Issues for
  two behavioural side effects of always passing `core_grid`.
* `optional_output_tensor` **is** honoured as the real output buffer
  (`matmul_device_operation.cpp:2700-2708`, verified), which is what makes `newton_schulz`'s
  preallocated-buffer style work.

---

## 4. `linear_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/linear_op.cpp`

### H7 — the tile-alignment guard was deleted; correctness now rests on undocumented TTNN internals

* `linear_op.cpp:110-114`: the backward lambda computes `tensor_shape` and `grad_shape` and
  **never uses them**. `using namespace tt::constants;` at `:17` is likewise dead —
  `TILE_HEIGHT`/`TILE_WIDTH` were its only users.
* Commit `6944d3ec45e` ("[tt-train] Add KV cache support to tt-train's LLaMA", #33169) removed:
  ```cpp
  // for some reason, reshape produces wrong values when last dimensions not divisible by TILE
  if (tensor_shape[-2] % TILE_HEIGHT != 0 ||
      ((tensor_shape[-1] % TILE_WIDTH != 0) && (grad_shape[-1] % TILE_WIDTH != 0))) {
      moreh_linear_backward(tensor, weight, bias, out);
  } else {
      ttnn_linear_backward(tensor, weight, bias, out);
  }
  ```
  The dead locals are its residue. The removal shipped with **no test**.
* Corroborating evidence that the routed-away path was genuinely wrong: the test
  `TTNNBackwardBadShape_BROKEN` (`tests/ops/linear_op_test.cpp:106-146`) is commented out as
  *"Currently raises SEGFAULT"* for `tensor=[128,1,1,128]`, `weight=[1,1,256,128]` — a shape with
  `S = 1`, i.e. exactly `tensor_shape[-2] % 32 != 0` — and its assertion was
  **`EXPECT_FALSE(success)`**, i.e. the author expected the ttnn backward to *disagree* with the
  moreh one. That shape now takes the ttnn path unconditionally.
* **Is it wrong today?** Careful reading says **no, but accidentally**:
  * `ttnn::reshape([B,1,S,C] → [B*S,C])` with `S % 32 != 0` fails the view predicate
    (`S != B*S` and `S % 32 != 0`, `reshape.cpp:617-619`), volumes match, so it falls through to
    the real `reshape_tiled` device kernel, which builds its index map from **logical** strides
    (`reshape_tiled_program_factory.cpp:23-88, 285-286`). Logical values are correct.
  * When `B == 1` or `S % 32 == 0` it *is* a view, and that view is genuinely correct: `PerformView`
    is metadata-only (`reshape.cpp:318-336`) and tile-row order is preserved (each batch of a TILE
    `[B,1,S,C]` occupies a contiguous run of `S/32 × C/32` tiles). I verified this branch myself.
  * The reshaped output's **tile-padding rows are left as stale L1**, not zeroed
    (`reshape_tiled_program_factory.cpp:144-145`; `should_fill` is off by default at
    `reshape.cpp:545-546`, and the comment at `:536-544` names tt-train AdamW / ColumnParallel as
    callers that a default-on fill corrupted). That garbage does **not** reach the result, because
    `ttnn::matmul`'s in0 reader forcibly **zeroes** the K-padding —
    `in0_last_ktile_h` at `matmul_multicore_reuse_mcast_1d_program_factory.cpp:347-348` →
    `pad_last_transposed_ktile` at `reader_bmm_tile_layout_in0_sender_padding.cpp:288-294` →
    zeros at `pad_tile.hpp:402-418` — and because `moreh_sum`'s H-reduce masks pad rows from the
    logical shape (`moreh_sum_h_program_factory.cpp:37-41`), which protects the bias gradient.
* **Verdict:** not a wrong-value bug I can demonstrate; a **latent-correctness regression**. Two
  residual risks, both UNCERTAIN and only settleable on hardware: (i) `0 × NaN/Inf = NaN` if a
  stale padding lane holds a bf16 Inf/NaN pattern *and* the zeroing does not cover it;
  (ii) whether the commented-out SEGFAULT still reproduces.
* **Fix:** delete the dead locals and `using namespace tt::constants`, and record *why* the
  collapse is safe (or assert it).

### No issues found (verified)

* **Forward.** `ttnn::linear(x, W, b, transpose_a=false, transpose_b=true, …)` with
  `W = [1,1,out,in]` (`modules/linear_module.cpp:20`) computes `y = x·Wᵀ + b`, enforced by
  `TT_FATAL(a_shape[-1] == b_shape[-2])` on the transpose-swapped view
  (`matmul_device_operation.cpp:72-76`, `matmul_utilities.hpp:194-200`). Bias may be rank 1
  `[N]`, `[1,N]`, or `[1,1,1,N]` and **does** broadcast over leading dims via
  `add_tiles_bcast_rows` (`bmm_large_block_zm_fused_bias_activation.cpp:492-535`).
  Non-tile-multiple in/out features trip nothing (the `% TILE_SIZE` guard at
  `matmul_program_config.cpp:458-463` reads *padded* shapes and is vacuous).
* **Backward gradients are analytically correct** — no missing factor, no wrong operand order,
  no transposition error:
  * `dX = dY·W` → `matmul(reshaped_grad, weight, false, false)` = `[n,Cout]·[Cout,Cin]` (`:38`).
    The rank-2 × rank-4 mismatch is accepted because the weight's leading dims are 1
    (`matmul_utilities.cpp:131`) and `bcast_batch` is true.
  * `dW = dYᵀ·X` → `matmul(reshaped_grad, reshaped_tensor, true, false)` = `[Cout,n]·[n,Cin]` (`:36`).
  * `db = Σ_rows dY` → `sum_over_dim(reshaped_grad, 0)` → `[1,Cout]` (`:40`), then a legal
    zero-cost reshape to the bias's logical shape.
* **`add_grad` is additive** across multiple uses of one weight (`tensor.cpp:52-62`), which is what
  NanoGPT weight tying needs. The first-set alias is safe: every tensor handed to `add_grad` here is
  a fresh op output.
* **`bias == nullptr` is handled everywhere** — `graph_utils.hpp:23-25` (`get_links` skips nullptr)
  and `:51` (`any_requires_grad` skips nullptr), plus the guards at `linear_op.cpp:39` and `:100`.
  `ttnn::empty_like(bias->get_value())` at `:68` is short-circuited by the ternary, so no null deref.
* **`moreh_linear_backward`** (`:52-88`) is dead from the autograd graph (`:113` always calls the
  ttnn path) but reachable via `nb_ops.cpp:218-223`. The suspected bugs are false: bias grad is
  *not* silently dropped (with `are_required_outputs={true,true,true}` the op either fills the slot
  or `TT_FATAL`s — `moreh_linear_backward.cpp:169-174`); the preallocated outputs and `res` are the
  *same* aliased buffers; and the `empty_like` allocations are load-bearing (the op `TT_FATAL`s
  without them). Style nit: `:85` keys on `res[2]` rather than on `bias`.

### Nits

* `:39` checks `if (bias)` but not `bias->get_requires_grad()`, so a frozen bias still pays for the
  sum + reshape before `add_grad`'s early return discards it.

---

## 5. `embedding_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/embedding_op.cpp`

### H4 — no vocab-alignment guard, and `ttnn::embedding_bw` leaves the last partial tile-row un-zeroed

* **Sibling paths encode the contract; `ops::embedding_op` does not.**
  * C++ `modules::Embedding` throws when `num_embeddings % TILE_HEIGHT != 0` **and** when
    `embedding_dim % TILE_WIDTH != 0` (`modules/embedding_module.cpp:24-31`, verified).
  * Python `VocabParallelEmbedding` documents *"need `num_embeddings` to be a multiple of
    32 * tp_size … `embedding_dim` to be multiples of 32"* and validates
    (`sources/ttml/ttml/modules/embedding.py:71-73, 91-97, 121`).
  * Python models round the vocab up explicitly — `models/qwen3/__init__.py:126`
    `vocab_size_divisible_by_32 = (config.vocab_size + 31) // 32 * 32`,
    `models/deepseek/__init__.py:94` `padded_vocab_size`.
  * **The plain Python `Embedding` (`modules/embedding.py:23-47`) validates nothing** and calls
    `ttml.ops.embedding.embedding(x, self.weight.tensor)` at `:48`. `ops::embedding_op` itself
    (`embedding_op.cpp:16`) validates nothing either.
* **The underlying TTNN defect** (verified line by line):
  * `ttnn::embedding_bw` takes `num_embeddings = weight.logical_shape()[-2]`
    (`ttnn/cpp/ttnn/operations/embedding_backward/embedding_backward.cpp:23`), i.e. the **logical**
    vocab size.
  * The output is `{1,1,num_embeddings,embedding_dim}`
    (`.../device/embedding_backward_device_operation.cpp:75`) → `ceil(V/32)` tile-rows.
  * But `num_embeddings_tiles = operation_attributes.num_embeddings / TILE_HEIGHT` — a **floor**
    division (`.../device/embedding_backward_program_descriptor.cpp:61`) — is passed as
    compile-time arg 3 (`:155`) and used as the zero-fill loop bound
    (`.../kernels/dataflow/reader_embedding_backward.cpp:102, 140-148`). The constant is even
    *named* `num_embeddings` in the kernel while holding a tile count.
  * **None of the 11 `TT_FATAL`s in the validator constrains `num_embeddings % 32`** — I read all
    of them (`embedding_backward_device_operation.cpp:18-70`); they cover index layout/dtype/shape/
    tile-width, grad layout/dtype/shape/tile-width, and the row-count consistency.
* **Exact triggering configuration and wrong value:**
  `ttml.modules.Embedding(num_embeddings=50257, embedding_dim=768)`, `S = 1024`.
  Forward is correct (untilize unpads to exactly 50257 compact rows). Backward: `50257/32 = 1570`,
  so tile-rows 0-1569 (vocab rows 0-50239) are zeroed, and **tile-row 1570 (vocab rows
  50240-50271) is never zeroed** while `create_device_tensor` does not zero it either.
  Result: rows 50240-50256 of `weight->get_grad()` hold **uninitialized DRAM** if those tokens
  never appear, or `garbage + correct_delta` if they do (their `chunk_id = idx >> 5 = 1570` is
  still processed). Silent — no FATAL, no warning.
* **Contrast:** `vocab=100, embedding_dim=48, S=7` fails **loudly** instead —
  `TT_FATAL` "Number of columns in the index tensor must be divisible by tile width"
  (`embedding_backward_device_operation.cpp:36-38`), because S=7. The preferable failure mode.
* **Also unguarded anywhere: index bounds.** An out-of-range token reads OOB weight rows in the
  forward (`page_id = token`) and writes OOB in the backward
  (`chunk_idx * tiles_per_hidden`, `reader_embedding_backward.cpp:207`).
* **Fix:** add the module's `num_embeddings % 32` / `embedding_dim % 32` checks to
  `ops::embedding_op` (and to Python `Embedding`); fix the floor division upstream to `div_up`.

### No issues found (verified)

* **The suspected rank-4 bug is FALSE.** `ttnn::embedding` reshapes its own output before
  returning: `Shape({batch_size, sentence_size, hidden_embedding_dim})` — **rank 3** — at
  `ttnn/cpp/ttnn/operations/embedding/embedding.cpp:73`, for any input rank ≥ 2. So
  `embedding_op.cpp:24-26`'s `[0]=batch, [1]=sentence, [2]=embedding_dim` is **correct**, and the
  reshape to `{B,1,S,E}` at `:27` is volume-preserving and a legal view. (A *rank-1* index makes
  `ttnn::embedding` return rank 2, and `embeddings_shape[2]` at `:26` then throws cleanly.)
* **`embedding_bw` genuinely scatter-ADDs for duplicate indices.** The LLK implements
  `output[mask[i]] += input[i]` via `TT_SFPADD` inside a serial per-row loop that re-loads and
  re-stores the destination row each iteration (`ckernel_sfpu_reshuffle_rows.h`), and across
  chunks/tiles it is a read-modify-write against the real output buffer (reader loads the current
  tile at `reader_embedding_backward.cpp:205-218`, compute copies into DEST tile 1 and reshuffles
  into it, reader writes back at `:222-231`). Indices `[5,5]` correctly give `2·grad`.
* **The backward reshape is safe.** `{1,1,tensor_shape[0]*tensor_shape[-1],E}`
  (`embedding_op.cpp:33-34`) is exactly `{1,1,B*S,E}` for the real rank-4 index shape `[B,1,1,S]`,
  and is volume-preserving. B==1 → view via the "second-last equal" clause; B>1 with `S%32==0` →
  view via "both multiples of 32", which is **byte-identical**; B>1 with `S%32!=0` → correctly
  *not* a view, falling to the real relayout.
* **The weight is never passed to the backward device op** — `ttnn::embedding_bw` uses it only for
  `logical_shape()[-2]` (`embedding_backward.cpp:23`), so passing the TILED weight at
  `embedding_op.cpp:35` while the forward used an untilized copy is **not** a contract violation.
* `ttnn::untilize` at `:19` is **redundant** — `ttnn::embedding` already does
  `to_layout(ROW_MAJOR)` itself (`embedding.cpp:30-32`). A wasted op + allocation, not a bug.
* `weight->add_grad` accumulation is additive; the index tensor gets no grad and raises no
  exception (`graph_utils.hpp:21-33`).

---

## 6. `dropout_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/dropout_op.cpp`

### Confirmed: `use_per_device_seed` C++ and Python defaults disagree (Medium)

C++ default is **`true`** (`dropout_op.hpp:10`); the nanobind binding default is **`false`**
(`nb_ops.cpp:177`). Python and C++ callers therefore get different behaviour for the same call.
The C++ default is the right one: for DDP (distinct data per device) independent masks are
desirable, and the tensor-parallel modules that need *identical* masks pass `false` explicitly
(`distributed/gpt_block.cpp:21`, `distributed/llama_block.cpp:51`,
`distributed/multi_head_attention.cpp:30`, `distributed/grouped_query_attention.cpp:81`).
Forward and backward do agree — the flag is captured by value (`dropout_op.cpp:29`).

### Confirmed: the RNG is reset per core, so the mask repeats across cores (Medium; tt-metal #38149)

The mask is a pure function of **(seed, ordinal position within the owning core's tile sequence)**,
with the PRNG reset to the *same* seed on every core. Chain: every core receives the identical
`seed` runtime arg with **no per-core offset**
(`ttnn/cpp/ttnn/operations/experimental/dropout/device/dropout_program_factory.cpp:217, 220`); the
compute kernel calls `dropout_kernel_init(seed)` once before its tile loop
(`.../kernels/compute/dropout_kernel.cpp:25-26`); `_init_dropout_` just writes the hardware PRNG
seed register (`ckernel_sfpu_dropout.h:61-63` → `ckernel.h:604-615`). So core 0's k-th tile and
core 1's k-th tile get the identical mask. The repo already concedes this: the test
`DropoutTest.TestKeepRatioApproximatelyNormal` in `tests/ttnn_fixed/dropout_op_test.cpp` is skipped
with "distribution is not normal", citing tt-metal #38149.

### Forward/backward mask agreement — holds in the normal path

Because the work split derives **only** from `input.physical_volume()/TILE_HW` and the compute grid
(`dropout_program_factory.cpp:151-164`), and because `add_grad`/`set_grad` enforce equal *logical*
shape (`tensor.cpp:43, 121`) which for canonically-padded TILE tensors forces equal padded shape →
equal `num_tiles` → identical split → identical mask. Memory config (DRAM vs L1) and sharding do
**not** enter the split, so those cannot diverge the mask. A dtype mismatch fails loudly, not
silently: `ttnn::experimental::dropout` hardcodes `output_dtype = BFLOAT16` (`dropout.cpp:25`) and
validate requires `output_datatype == input.dtype()` (`dropout_device_operation.cpp:33-37`).
The one divergence condition is a grad whose *padded* shape is non-canonical (e.g. produced by a
`PerformView` with an explicit padded shape) so that tiles-per-core changes — see Other Potential
Issues.

### `probability == 1.0F` is not handled and not validated (Low)

`dropout_op.cpp:24` computes `scaler = 1/(1-1) = +inf`. The kernel multiplies every element by the
scaler *unconditionally first* (`ckernel_sfpu_dropout.h:33-36`), producing inf/NaN, then overwrites
dropped elements with 0 (`:49-52`). With `prob_int = INT_MAX` (`dropout_program_factory.cpp:296`)
and `rand` a sign-cleared uint32 in `[0, 2³¹−1]`, `rand < prob` holds for all but one value → an
essentially all-zeros output with a ~2⁻³¹ chance of an inf/NaN survivor. Also unvalidated:
`prob > 1` (all dropped) and `prob < 0` (`static_cast<uint32_t>` of a negative — UB).
`-0.0F == 0.0F` is true, so `-0.0` correctly early-returns.

### No issues found (verified)

* **Inverted dropout is correct and the scaler is applied exactly once.** One `SFPMUL` by `scale`
  per element (`ckernel_sfpu_dropout.h:36`), then a predicated overwrite with 0 for dropped
  elements (`:49-52`). So `out = (rand<p) ? 0 : x·s` ⇒ `∂out/∂x = mask·s`, and the backward computes
  `grad·mask·s` (`dropout_op.cpp:30-31`) — the exact adjoint, conditional on the same mask.
* **Seed handling.** `get_generator()()` is called at forward time (`:23`) and captured by value
  (`:29`), then re-cast identically in the backward (`:31`). mt19937 has `w = 32`, so
  `static_cast<uint32_t>` is lossless even where `result_type` is 64-bit.
* **The `probability == 0.0F` early return** (`:19-21`) returns the input `TensorPtr` itself. I
  checked every caller: none calls `set_node` on the result (`dropout_module.cpp:21`,
  `positional_embeddings.cpp:66-68`, `swiglu_op.cpp:53` all just return it), so the
  `tensor.cpp:102-105` "Graph node is already set" throw is not reachable. The same aliasing
  already happens in EVAL mode (`dropout_module.cpp:18-20`), so the pattern is intentional.
  Exercised by `positional_embedding_test.cpp:33`.

---

## 7. `reshape_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/reshape_op.cpp`

### H6 — no volume validation, and `ttnn::reshape` has two view doors that fire before the volume check

* `ops::reshape` (`reshape_op.cpp:13-38`) performs **zero** validation of its own — it copies the
  span into a `SmallVector` (`:18`), builds a `ttnn::Shape` (`:21`), and calls `ttnn::reshape` (`:27`).
* On the `ttnn::Shape` C++ overload, `this_is_view` is evaluated at
  `/Users/jmalone/work/tt-metal/ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp:612-623`
  and short-circuits to `PerformView` **before** the volume check at `:625` (verified — I read the
  code). The predicate is: last dim unchanged, sharded-ness and L1-ness unchanged, and
  (layout is ROW_MAJOR **or** second-last dims equal **or** both second-last dims are multiples of 32).
  `view_device` validates nothing but the zero-volume case
  (`ttnn/core/tensor/tensor_ops.cpp:321-325`) and re-points a new `MeshBuffer` at the same address
  with the new spec (`:401-419`).
* **Door 1 — `this_is_view`.** TILE `[1,1,32,64]` → `ops::reshape(t, {1,1,64,64})`: last dims equal
  (64 == 64), and `64 % 32 == 0 && 32 % 32 == 0` satisfies the third clause → **view taken with
  logical volume 2048 vs 4096**. Result: a tensor whose spec claims 4 tiles over a 2-tile
  allocation; reads run off the end. No throw. Simplest form: **any ROW_MAJOR tensor**, since
  `:616` short-circuits unconditionally — e.g. RM `[1,1,4,8]` → `[1,1,100,8]` (32 vs 800 elements).
* **Door 2 — `tile_tensor_view_reshape_possible`** (`reshape.cpp:628-635`). Even when `this_is_view`
  is false: TILE `[1,1,32,60]` (padded `[1,1,32,64]`) → `[1,1,64,64]` — logical last dims differ
  (60 ≠ 64), volumes are 1920 vs 4096, yet all three conditions hold → `experimental::view` at
  `:634`. The code flags itself: *"This is completely incorrect but it is due to issue 15137 or
  issue 15558"* (`:626`).
* This is the *same* hole that makes H5 (`matmul_backward`) silent and H2 (`unbroadcast_grad`)
  silent. Adding a volume assertion in `ops::reshape` would convert three silent-corruption paths
  into clean errors.

### No issues found (verified)

* The backward is the exact adjoint: `original_shape` is captured **by value** at forward time
  (`:24, :30`) and reshaped back at `:31`.
* Tile-layout data correctness, per case (branch conditions from `reshape.cpp:613-619, 625, 654`):
  | case | branch | data correct? |
  |---|---|---|
  | `[1,1,32,64] → [1,1,64,32]` | last dims 64≠32 → not a view; volumes equal → `reshape_tiled` | **Yes** |
  | `[2,1,48,64] → [96,64]` | last dims equal but `48%32≠0` → not a view → `reshape_tiled` | **Yes** — and correctly so; a view here *would* be wrong |
  | `[2,1,32,64] → [64,64]` | both second-last tile-aligned → view | **Yes** — byte-identical tile-major layout |
  | `[1,1,3,5] → [15]` | not a view; volumes equal → `reshape_tiled`, then rank-1 `PerformView` | Values yes; metadata UNCERTAIN |
  | `[4,1,32,64] → [128,64]` | view | **Yes** |

  General rule: collapsing leading dims of a TILE `[B,…,H,W]` is layout-identical **iff `H % 32 == 0`**,
  and the `:618-619` guard tracks that condition exactly. The guard is sound; the danger is purely
  the missing volume check.
* **No dangling-span hazard.** The only binding (`nb_ops.cpp:457-465`) builds a local
  `std::vector<uint32_t>` inside the lambda and the span is consumed synchronously by
  `ops::reshape`, which copies it immediately (`reshape_op.cpp:18`). The non-`const`
  `std::span<uint32_t>` is a const-correctness wart only.

### Nit

The binding narrows Python `int32_t` → `uint32_t` (`nb_ops.cpp:461`). A Python `-1` becomes
`0xFFFFFFFF`, which `shape_corrector` happens to recognize via
`static_cast<int>(logical_shape[i]) == -1` (`reshape.cpp:345`), so dim inference works **by
accident**. Any other negative (e.g. `-2`) becomes a literal ~4.29e9 dimension and is not caught.

---

## 8. `losses`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/losses.cpp`

### 8a. `mse_loss` (`:24-34`) — no issues found

* The composed chain produces exactly **`dL/dprediction = 2·(prediction − target)/N`**, matching
  `d/dp mean((t−p)²)`. The factor of 2 comes from `operator*`'s two `add_grad` calls on the *same*
  `TensorPtr` (`binary_ops.cpp:169-177` → alias then accumulate, `tensor.cpp:41-62`), and computing
  both grads before either `add_grad` (`binary_ops.cpp:159-166`) avoids a read-after-write hazard.
  `operator-`'s `ttnn::neg` (`binary_ops.cpp:138`) supplies the sign.
* **The divisor is the logical volume, not the padded volume**, in both directions — I verified
  this myself: forward `scaler = 1.0f / origin_W` from `logical_shape()[-1]`
  (`moreh_mean_w_program_factory.cpp:43, 122`) with padding masked by `mask_tile`; backward
  `num_dim = Π logical input_grad_shape[dim]` (`moreh_mean_backward_program_factory.cpp:258-261`).
  Numeric check, `[1,1,3,5]` with `(t−p) = −1`: loss = **1.0** (not sum/1024), grad = **+2/15**.
  Both correct.
* `target` receives no gradient in normal training — `add_grad` early-returns when
  `!m_requires_grad` (`tensor.cpp:36-39`) and `create_tensor` defaults it to false
  (`autograd/tensor.hpp:20, 29`). No wasted device work either.
* `SUM` and `NONE` are both rejected via the bare `else` (`:29-33`). **`losses.hpp` has no doc
  comments at all** (`:13-21`) — the MEAN-only restriction, the rank-4 requirement, and the
  per-function reduction matrix are undocumented.
* Inherits the rank-4-only limitation of `ops::mean` (see §1).

### 8b. `cross_entropy_loss` (`:36-104`)

**H11 — the documented `grad` contract is wrong, and the live NONE path is untested.**

`metal::cross_entropy_bw`'s header declares
`const ttnn::Tensor& grad,  // grad : support only  (1, 1, 1, 1)`
(`metal/ops/cross_entropy_bw/cross_entropy_bw.hpp:16`), but the device op takes **no grad tensor at
all** — `tensor_args_t` is `{input, target, preallocated_output}`
(`.../device/cross_entropy_bw_device_operation_types.hpp`) — and the grad is applied entirely in the
wrapper (`cross_entropy_bw.cpp:14`, verified):
```cpp
return ttnn::multiply(ttnn::prim::ttml_cross_entropy_bw(input_tensor, target_tensor, scaler), grad);
```
For `reduce == NONE`, `out` is the loss tensor `[B,1,S,1]`, so this is
`multiply([B,1,S,V], [B,1,S,1])`. That **is** supported and **is** correct: binary_ng classifies it
`SubtileBroadcastType::COL_B` (`binary_ng_device_operation.cpp:251-253`) and
`unary_bcast<BroadcastType::COL>` expands column 0 only
(`eltwise_binary_sfpu_col_bcast.cpp:72-75`), so `grad`'s garbage padding columns are never consumed.
The result `g[b,s]·(softmax − onehot)` is the correct chain rule.

This path is **live in production** — `sft_trainer.py:368-370` and the four GRPO completers do
`loss = ce(logits, labels, NONE); loss = loss * loss_mask; mean(loss)`, feeding a genuinely
non-uniform `[B,1,T,1]` grad. It works, but **every** direct `metal::cross_entropy_bw` call in the
tests passes `xt::ones({1,1,1,1})` (`cross_entropy_bw_op_test.cpp:82, 115, 148, 181, 214`), so the
entire SFT/GRPO gradient path has zero coverage, and the header actively says it is unsupported.
Fix: correct the comment to `(1,1,1,1) or (N,1,H,1)`, and add a non-uniform-grad test.

**No issues found (verified) — including the item I most suspected**

* **The MEAN divisor and the backward scaler are consistent.** I verified the loss tensor's exact
  shape myself: `compute_output_specs` copies the input's logical shape and sets `[-1] = 1`
  (`cross_entropy_fw_device_operation.cpp:92-97`) → `[B,1,S,1]`, logical volume `B·S`.
  `moreh_mean(dim=nullopt)` therefore divides by `1·S·1·B = B·S`, and `losses.cpp:94-95` uses
  `1.0F / target->get_value().logical_volume() = 1/(B·S)`. **Identical.** The feared `×V` or `×C`
  factor cannot arise, because the fw validator forces `C == 1` (see below).
* **The forward is numerically stable** with proper W masking — I read the compute kernel:
  `find_max_value_in_row()` → `reduce_tile<PoolType::MAX, REDUCE_ROW>` → `sub_binary_tile(x, max)`
  → `sdpa_exp_tile` → `log_tile`
  (`.../cross_entropy_fw/device/kernels/compute/cross_entropy_fw_kernel.cpp:59-105, 169-176, 215-216, 338-339`),
  with padding lanes given `-inf` via a dedicated `cb_max_mask` so they cannot win the max, and
  zeroed before the exp-sum. Row sums use `matmul_tiles` rather than `reduce_tile` deliberately for
  precision. The backward mirrors this and does the one-hot subtraction in the *writer*
  (`value -= scaler`, `writer_cross_entropy_bw…cpp:79-81`) → `(softmax − onehot)·scaler`.
* The dtype plumbing is right: the op requires TILE+BFLOAT16 input and **ROW_MAJOR+UINT32** target
  (`cross_entropy_bw_device_operation.cpp:52-53`), and `AutocastTensor` returns integer dtypes
  unchanged from the FULL slot (`autocast_tensor.cpp:44-47`) — exactly what that special case is for.
* `add_backward_node(grad, out, prediction, target)` handles a no-node / no-grad target correctly:
  `get_links` skips nullptr and node-less tensors (`graph_utils.hpp:22-30`), and
  `any_requires_grad` is an OR (`:78`), so the node is still created when only `prediction`
  requires grad.

**Contract gap (Low):** `prediction[1] == 1` is required but not checked in `losses.cpp`. With a
rank-2 target, `target_pages == input_nc_pages` (`cross_entropy_fw_device_operation.cpp:67-76`)
forces `N·C == N` ⇒ `C == 1`. A `[B,2,S,V]` prediction passes all four `losses.cpp` checks and then
dies on a confusing "page(s) per slice" `TT_FATAL`.

### 8c. `nll_loss` (`:106-149`)

**H3 — target contract mismatch, `target` not reshaped, zero validation, zero callers**

Three independent defects, and `losses.cpp` validates **nothing** for this function (contrast the
four checks it does for `cross_entropy_loss`):

1. **The target dtype must be exactly `INT32`, and the layout must be TILE.** Verified:
   `TT_FATAL(target_tensor.dtype() == DataType::INT32, "target tensor type must be int32")`
   (`ttnn/cpp/ttnn/operations/moreh/moreh_nll_loss/moreh_nll_loss_step2/device/moreh_nll_loss_step2_device_operation.cpp:28`)
   and `TT_FATAL((target_tensor.layout() == Layout::TILE), "target_tensor to nll_loss must be tilized")`
   (`:27`); the same INT32 check appears in
   `moreh_nll_loss_backward/device/moreh_nll_loss_backward_device_operation.cpp:22`.
   **tt-train's house target convention is ROW_MAJOR + UINT32** — that is exactly what
   `cross_entropy_fw` demands (`cross_entropy_bw_device_operation.cpp:53`). So the natural tt-train
   target is **rejected**.
2. **`prediction` is reshaped but `target` is not.** `losses.cpp:118` builds
   `reshaped_tensor = ttnn::reshape(prediction, {Ndim, Cdim})` with `Ndim = shape[0]*shape[1]*shape[2]`,
   then passes `target->get_value()` **unreshaped** at `:121`. The kernels require a flat vector
   along the tile width (`reader_moreh_nll_loss_step2_2d.cpp:76-93` reads page `nt = i`, element
   `get_tilized_idx(0, w)`), and **step2's validator checks storage/layout/dtype but no shape at
   all** (I read `validate_inputs`, `:20-52`). A `[B,S]` target with `B > 1` is silently accepted
   and then reads **out-of-bounds pages**: e.g. `[32,32]` (N=1024) holds 1 page while the reader
   requests pages 0-31.
3. **`reduction_mean` in the backward is dead code** — declared unnamed and unused in all three
   implementations (`moreh_nll_loss_backward_program_factory.cpp:76, 435, 799`). Correctness rests
   *entirely* on `divisor` being passed; `reduction_mean=true, divisor=nullopt` would silently
   compute **sum** gradients with no error.

**Reachability:** `nll_loss` has **zero callers** — only the definition, the declaration
(`losses.hpp:19`), and the nanobind export at `nb_ops.cpp:241-242`. Zero tests. So it is dead code
today, but the first user to call `ttml.ops.nll_loss` with the repo's own `[B,S]`/UINT32 convention
gets an out-of-bounds read or a confusing `TT_FATAL`. **Honest options: delete it, or
fix + validate + test it.**

**Two suspicions cleared (both were plausible):**

* **The uninitialized `divisor` is SAFE.** `core::empty({1,1})` (`losses.cpp:113`) genuinely is
  uninitialized memory, but `divisor_tensor` is an *output-then-input* scratch slot: it is passed as
  the `output` argument of a `moreh_sum` over the non-ignored-target mask
  (`moreh_nll_loss.cpp:42`) and only read by step2 (`:44-53`). `moreh_sum`'s writer does a
  full-tile write to page 0 (`writer_moreh_sum_w.cpp:24-30`); step2 consumes only `[0][0]`. All
  three programs go to the same mesh CQ in issue order, so ordering is guaranteed. It is also
  *required*: `TT_FATAL(divisor_tensor.has_value())` at `moreh_nll_loss.cpp:30`. Reuse in the
  backward lambda is likewise safe — captured by value (`losses.cpp:131`), which keeps the buffer
  alive.
* **The uninitialized `out_grad` passed as `input_grad_tensor` is SAFE (fully written).**
  Three independent confirmations: every tile is enumerated
  (`units_to_divide = input_grad.physical_volume()/32/32`,
  `moreh_nll_loss_backward_program_factory.cpp:92`); the reader zero-fills **whole** tiles via a
  full 32×32 nested loop where every position gets either the weight/`1.0f` or an explicit `0.0f`
  (`reader_moreh_nll_loss_backward_2d.cpp:62-82`, zero at `:80`, and `get_tilized_idx` is a
  bijection onto 0-1023); and the writer writes full tiles (`writer_…cpp:24-30`). Preallocation is
  also mandatory — the op `TT_FATAL`s "not support creating output tensors"
  (`moreh_nll_loss_backward_device_operation.cpp:80-88`).
* The `ttnn::reshape` at `:118` and `:143` is **correct** for `S % 32 != 0` — the view predicate is
  false (`S ≠ N` and `N % 32 != 0`), volumes match, so it takes the real `reshape_tiled` relayout
  which remaps *logical* elements (`reshape_tiled_program_factory.cpp:143-149, 285-286`).
* The forward/backward `memory_config` asymmetry (`prediction->memory_config()` vs `std::nullopt`)
  has **no consequence** — the backward's `memory_config` is never read
  (`moreh_nll_loss_backward_device_operation.cpp:80-88`); the preallocated tensor's own config wins.

---

## 9. `rand_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/rand_op.cpp`

### No issues found (verified); two low-severity notes

* **`avoid_zero_seed` collides two seeds.** `:18-20` maps both `0 → 1` and `UINT32_MAX → 1`, so two
  distinct user seeds give identical tensors. `ttnn::rand` really does treat `seed == 0` as host
  entropy: `return attrs.seed != 0 ? attrs.seed + i + device_seed_offset : get_random_seed();`
  (`ttnn/cpp/ttnn/operations/rand/device/rand_program_factory.cpp:97`). **Severity: low** — 1
  colliding pair in 2³². Note the collision is partly *inherent*: the kernel itself maps per-core
  seed `0xFFFFFFFF → 0xFFFFFFFE` to dodge the XNOR LFSR lock-up state
  (`ckernel_sfpu_rand.h:29-31`), so some seed pair always shares a stream.
* `ttnn::MemoryConfig{}` (`:32`) defaults to INTERLEAVED + DRAM
  (`memory_config_impl.hpp:38-39`, header comment at `memory_config.hpp:27`) — bit-for-bit
  equivalent to `ttnn::DRAM_MEMORY_CONFIG`. Benign.
* The interval is `[from, to)` — `to` is **excluded**
  (`uniform_range.hpp:110-124` `largest_supported_*_below(to)`); `a >= b` throws
  (`TT_FATAL(from < to, …)`, `uniform_range.hpp:113`, plus a redundant check at
  `rand_device_operation.cpp:15-18`).
* `ttnn::rand` **does** fill the TILE padding region with real random values (the factory splits
  `output.physical_volume()/tile_hw`, `rand_program_factory.cpp:51`, and the kernel writes every
  tile unmasked, `compute_uniform.cpp:36-47`). `ops::rand` and `ops::randn` have **zero C++
  callers**, so I can name no consumer that reduces over the padded region — a latent hazard for
  future TILE-layout consumers only. The ROW_MAJOR path is safe (`to_layout` strips padding).
* `create_tensor` defaults `requires_grad = false` (`autograd/tensor.hpp:20, 29`), so a rand tensor
  never joins the backward graph.

---

## 10. `randn_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/randn_op.cpp`

### The `seed_gap` comment rests on a false model of the RNG (Low; misleading, not incorrect)

`:44-45` claims *"ttnn::rand assigns seed + core_index per core, so offset u2's seed by at least
num_cores to avoid overlapping LFSR sequences."* Reading the actual kernel:

* The generator is the **Tensix hardware 32-bit XNOR-feedback LFSR** with a bijective nonlinear
  finalizer per output; the seed is loaded *directly* into a cfg register
  (`ckernel_sfpu_rand.h:29-32, 54-111`; `ckernel.h:612-618` `cfg[PRNG_SEED_Seed_Val_ADDR32] = seed`).
* A maximal-length 32-bit LFSR has a **single orbit**, so u1 and u2 traverse the *same* sequence;
  u2's state is `A^d` applied to u1's. The seed offset is added with **integer** arithmetic, which
  is not the LFSR's GF(2)-linear step, so `d` is effectively pseudorandom and has **no relation to
  the gap**. The mitigation is a no-op — neither helping nor hurting.
* **But the catastrophic case cannot occur.** The predicted "z values concentrated on a curve"
  requires `d = 0` (identical streams); `u2_seed = u1_seed + ncores + 1 (mod 2³²)` with
  `ncores ≥ 1`, and cross-core states additionally differ by `(t_i − t_j)·0x9E3779B9`
  (`hw/inc/api/compute/eltwise_unary/rand.h:45-48`). No exact state collision exists, so a
  histogram of `ops::randn` **will** look Gaussian to mean/variance/KS tests.
* Overlap between the two draws is probabilistic, not gap-governed: for `[1,1,4096,4096]` on 64
  cores (256 tiles/core × 36 reads/tile = 9216 reads/core) it is ≈1.8%, and even then it is a
  partial block correlation, not a distribution collapse. p reaches ~50% only around
  4.8×10⁸ elements.

### The real (already documented) limitation: LFSR entropy reuse (Moderate for higher moments)

All 32 lanes share **one** 32-bit LFSR word per read, differing only by a fixed salt
(`ckernel_sfpu_rand.h:44-45`), so a 32-element group of `z` carries only ~64 bits of entropy. The
repo concedes the consequence itself: `tests/python/test_randn.py:40-51` has the skew and kurtosis
z-tests **commented out** — *"ttnn::rand's hardware LFSR introduces systematic bias that fails
these checks. The device Box-Muller math itself is accurate (verified with CPU-generated
uniforms)."* Corroborating: `test_rand.py:122-129` tolerates adjacent-lane |corr| up to 0.06 (≈60σ
at 1M samples). Attributable to the generator, **not** to the Box-Muller code and not to the
seed-gap scheme. Fine for ordinary weight init; a concern for anything sensitive to 3rd/4th moments.

### No issues found (verified)

* **The Box-Muller transform is correct.** `z = sqrt(−2 ln u1)·cos(2π u2)` (`:73-80`); using only
  the cos branch is statistically valid (the marginal is exactly N(0,1)) and just discards the sin
  twin. Tail truncation from the `u1 ≥ 1e-6` clamp is at `sqrt(−2 ln 1e-6) = 5.2565σ`, where a true
  Gaussian has P ≈ 1.47e-7 — gentler than PyTorch's own `trunc_normal_` (2σ). **Negligible.**
* **All six positional-argument bindings are correct** — I had this checked one by one against the
  declarations: `ttnn::log(u1, false, mem_config)` → `(tensor, fast_and_approximate_mode,
  memory_config)` (`unary.hpp:106-112`); `ttnn::sqrt(neg2log, false, mem_config)` (same macro);
  `ttnn::cos(two_pi_u2, mem_config)` → `cos` uses the *plain* macro `(tensor, memory_config, …)`
  (`unary.hpp:40-45`); `ttnn::multiply(log_u1, −2.0f, std::nullopt, mem_config)` → scalar overload
  `(lhs, rhs, output_dtype, memory_config)` (`binary.hpp:429-438`);
  `ttnn::multiply(r, cos_u2, std::nullopt, mem_config)` → tensor-tensor, 3rd = output_dtype
  (`binary.hpp:417-426`); `ttnn::add(z, mean, std::nullopt, mem_config)` (`binary.hpp:61-73`).
  **No misplaced argument.**
* `stddev == 0` is handled correctly: `z` is provably finite, so `0 × z = 0` with no 0×inf → NaN
  risk, and `+ mean` gives the constant. Confirmed by `test_randn.py:114-125`.
* `mesh_mapper` is forwarded to both draws with the same shape, so both get the **same** per-device
  offset D (`rand_program_factory.cpp:70-81`) and the u1↔u2 seed difference stays `ncores+1` on
  every device — per-device behaviour is identical to single-device.
* typecast-then-relayout (`:89-94`) is exactly the order `ttnn::rand` itself uses
  (`rand.cpp:125-130`). Valid for BFLOAT16 + ROW_MAJOR.

---

## 11. `sampling_op` (and `ttnn_fixed::sample`)

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/sampling_op.cpp`
`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ttnn_fixed/trivial_ttnn_ops.cpp:105-249`

### H10 — a mismatched `seed_axes` silently degrades to identical noise on every device

`should_seed_axis` (`trivial_ttnn_ops.cpp:150-155`) is only evaluated for `i < mesh_shape.dims()`
and tests membership with `std::find`, so an axis index that does not exist on the mesh (e.g. `2`
on a 2-D mesh) **never matches**. `num_shard_axes` can then fall to 0, taking the
"no axis seeded" branch at `:216-228` → **every device draws identical noise → identical samples**
(duplicate GRPO completions). The only signal is `log_debug` at `:171-178`, which is off at default
log level. Silent correctness loss. **Fix:** hard-error on an out-of-range axis, and on
`num_shard_axes == 0` when the caller explicitly passed a non-empty `seed_axes`.

### Negative temperature silently becomes greedy (Low)

`:115` guards `temperature > 0.0F`, so `T == 0` correctly gives pure argmax, but a **negative** T
falls straight through to greedy with no warning or error. A negative temperature is a caller bug;
it should be rejected.

### `sample_op` runs with grad enabled in one example (Low-Medium)

`sampling_op.cpp:29-32`'s backward throws. `add_backward_node` (not `_always`) creates a node iff
some input requires grad, and `ctx().add_backward_node` returns `nullopt` under
`GradMode::DISABLED` (`auto_context.cpp:50-51`). All **production** sampling runs under no_grad —
`qwen3_completer.py:346`, `llama_completer.py:247`, `ttml/common/generate.py:88`,
`qwen3/generate.py:258`, `gsm8k_finetune.py:154`. The exception is
`sources/examples/train/train.py`, which I verified contains **no** `no_grad`/`GradMode` usage at
all and calls `sample_op(last_logits, temperature, seed, None)` at `:321`; in the branch where
top-k filtering does not apply, `last_logits` still carries `requires_grad = true`, so a node **is**
created and the whole generation forward graph is retained until `reset_graph()`. `backward()` is
never called on it, so the throw is not reached today — a latent crash plus real memory retention.
`logits_padding_mask == nullptr` is safe (`graph_utils.hpp:22-25, 51`).

### No issues found (verified)

* **The Gumbel-max trick is correct:** `argmax(logits/T + Gumbel)` samples exactly from
  `softmax(logits/T)` (`:230-240`).
* **Gumbel values are provably finite** — no ±inf, no NaN, and my initial sign analysis was
  inverted. `u` never reaches 1.0: the host converts `[2⁻³², 1.0)` to the inclusive
  `[2⁻³², 1−2⁻²⁴]` (`uniform_range.hpp:122-124`) and the kernel decrements scale if needed
  (`compute_uniform.cpp:23-26`). Note `−log(−log(u))` with `u → 1` gives **+inf**, not −inf, so
  such a token would be *always* sampled — moot, since `u ≠ 1`. And `log` does **not** underflow
  near 1: the SFPU reduces via `m −= 1.0f` (`ckernel_sfpu_log.h:58`), exact by Sterbenz, giving
  `log(1−2⁻²⁴) = −5.96e-8` at full relative accuracy. Range: **`[−3.0993, +16.6355]`**.
* **The multi-device seeding arithmetic is correct.** Mesh `[2,4]`, `seed_axes={0,1}`, `B_local=1`:
  `shard_product = 8` → global batch 8; `compute_shard_shape` divides dim 0 by 2 then 4 → 1 =
  `B_local`, so the per-device rand shape equals the local logits shape and `ttnn::add` is
  elementwise-compatible; the linear index `coord[0]*4 + coord[1]` gives 8 distinct offsets. The
  single-seeded-axis case is also right — the offset loop multiplies `shard_stride` only for
  *sharded* axes, so devices differing only along the replicated axis correctly get the same noise.
  A size-1 axis listed in `seed_axes` is correctly skipped by `mesh_shape[i] <= 1U` (`:151`), and
  `placements.size() == mesh_shape.dims()` holds by construction (`:197-204`).
* `logits_padding_mask` magnitude is adequate: the mask is `1e4` bf16
  (`ttml/common/utils.py:214-217`, `qwen3/generate.py:79-86`; bf16 truncates 1e4 → 9984), and with
  zero-filled padding a padded column can only win if `max_real_logit/T < −9964` — impossible at
  T=1, pathological at T=0.01. The historically real failure was a *caller* bug: the mask width was
  derived from `vocab_size` instead of the actual logits width, returning `None`
  (`tests/python/test_qwen3_sample_logits_mask.py:12-24`, regression test at `:137`).
* `ttnn::argmax` requires and produces UINT32 (`argmax_device_operation.cpp:125`), shape
  `[B,1,T,1]` for `keepdim=true`; V=50257 trips no size-related fatal; ties resolve to the
  **lowest** index (strict `>` at `argmax_common.hpp:131-137` plus explicit `std::min` at
  `:226-228, 263-270`).

---

## 12. `softmax_backward_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/softmax_backward_op.cpp`
`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/metal/ops/softmax_backward/`

### H1 — `num_rows` mixes the padded volume with logical H/W and truncates `height_tiles`

**This is the most clear-cut and most severe defect in the audit.** I verified it by reading the
code directly.

`device/softmax_backward_program_factory.cpp:137-147`:
```cpp
const uint32_t height = softmax_output.logical_shape()[-2];   // :137  LOGICAL
const uint32_t width  = softmax_output.logical_shape()[-1];   // :138  LOGICAL
const uint32_t height_tiles = height / tile_height;           // :142  TRUNCATES
width_tiles = tt::div_up(width, tile_width);                  // :143  div_up — inconsistent!
mask_w = logical_width % tile_width;                          // :145
const uint64_t num_outer_dims = softmax_output.physical_volume() / height / width;  // :146  PADDED vol / LOGICAL dims
num_rows = num_outer_dims * height_tiles;                     // :147
```
Two independent errors: `height_tiles` uses plain `/` while `width_tiles` on the very next line uses
`div_up`; and `num_outer_dims` divides `physical_volume()` (== `padded_shape().volume()`,
`ttnn/core/tensor/tensor.cpp:438`) by the **logical** H and W. The correct value is
`padded_vol / (32 · padded_W)`.

**The sibling forward gets this right**, using `padded_shape()` throughout — verified at
`metal/ops/softmax/device/softmax_program_factory.cpp:127-138`:
```cpp
auto padded_tensor_shape = input.padded_shape();
Wt = padded_tensor_shape[-1] / TILE_WIDTH;
Ht = padded_tensor_shape[-2] / TILE_HEIGHT;
NC = padded_tensor_shape[0] * padded_tensor_shape[1];
total_rows_to_process = NC * Ht;
```
It also asserts rank 4 and `padded_volume % TILE_HW == 0` (`:130-133`); the backward asserts neither.

**Concrete triggering configurations and the behaviour produced:**

| input shape | computed `num_rows` | correct | behaviour |
|---|---|---|---|
| `[1,1,37,96]` | **1** | 2 | tile-row 1 (output tiles 3-5 of 6) **never written** → the gradient for logical rows 32-36 is whatever was in DRAM |
| `[3,1,1000,50257]` | **93** | 96 | the last tile-row of each batch is skipped → logical rows 992-999 of every batch are garbage |
| `[1,1,4,64]` (any `H < 32`) | **0** | 1 | all cores skipped → **`TT_FATAL` "SoftmaxBackward: no cores have work"** (`:211`, verified). `[*,*,1,N]` is the most natural softmax shape and it hard-fails today |
| `[1,1,32,5]` | **6** | 1 | processes 6 tile-rows when 1 tile exists → **out-of-bounds DRAM read *and* write** |
| `[2,1,32,33]` | **3** | 2 | touches 6 tiles, 4 exist → **out-of-bounds read/write** |

Under-processing whenever `H % 32 != 0`; over-processing (OOB) whenever
`N·C·(W_padded − W)/W ≥ 1`.

**Why no test caught it:** all 15 shapes in `tests/ops/softmax_backward_op_test.cpp` have
`H % 32 == 0` (32, 64, 128, 256, 2048, 6400) and an `N·C` small enough that the mixed division
truncates to the right value. And the op has **no caller anywhere** —
`ops::softmax_backward` appears only in its own `.cpp`/`.hpp`, `metal::softmax_backward` only in
that test, there is no `ops::softmax` forward autograd op, SDPA uses `ttnn::moreh_softmax_backward`
instead (`scaled_dot_product_attention.cpp:197-203`), and it is not exported to nanobind (verified).
So it is **dead API surface** — which is precisely why this has gone unnoticed.

**Smallest correct fix** — mirror the forward:
```cpp
const auto padded = softmax_output.padded_shape();
width_tiles = padded[-1] / tile_width;
const uint32_t height_tiles = padded[-2] / tile_height;
const uint64_t num_outer   = padded.volume() / (padded[-2] * padded[-1]);
num_rows = num_outer * height_tiles;
mask_w = softmax_output.logical_shape()[-1] % tile_width;   // keep logical — masking is correct
```

### Reduction intermediates are bf16 while the forward's are fp32 (Medium)

`intermed_data_format = input_data_format` (`program_factory.cpp:151`), used for the
`ones`/`sum_reduce`/`partial` CBs (`:224-235`). So the fp32 DST accumulator is **rounded to bf16**
at `pack_and_push(DST, partial)` (compute kernel `:63`) *before* the matmul collapse, and the row
scalar is bf16 again. The forward deliberately keeps reduction intermediates in **Float32**
(`softmax_program_factory.cpp:184, 220-234`). This is the likely cause of the skipped bf16 test
`many_short_rows_non_streaming_5_tiles` with `max_abs_diff = 0.72` (tt-metal #41944,
`softmax_backward_op_test.cpp:231-238`) — **hypothesis, not hardware-verified.** Candidate fix:
force `intermed_data_format = Float32`.

### Validation is materially weaker than the sibling `cross_entropy_bw` (Low-Medium)

Present (`device/softmax_backward_device_operation.cpp:20-36`): identical logical shapes; dtype ∈
{BFLOAT16, FLOAT32}; dtype **equality** between the two inputs; TILE layout on both;
`dim == rank−1`. Missing, versus `cross_entropy_bw_device_operation.cpp:20-46` which checks all
five: `storage_type() == DEVICE`; `buffer() != nullptr`; `memory_layout() == INTERLEAVED` (a
**sharded** input is accepted and then handled as interleaved by `TensorAccessor`); equality of
`memory_config()` between the two inputs; `buffer_type() == DRAM` (which the *forward* does check).
No rank check and no `padded_volume % TILE_HW == 0` check either. An fp32 grad with a bf16 softmax
output **does** fail cleanly (`:26-28`).

### No issues found (verified) — everything else in the device-op contract is correct

* **Math is exactly `dx_i = y_i·(g_i − Σ_j y_j g_j)`.** Kernel sequence:
  `mul_tiles(y,g,i,i,0)` accumulating into fp32 DST (`:48, 55`) → `pack_and_push` giving 32 column
  partials (`:63`) → `matmul_tiles(partial, ones, 0,0,0)` collapsing to the row sum (`:74`) →
  `sub_tiles_bcast<COL>(g, sum, i, 0, 0)` (`:94`) → `mul_reuse_dest_tiles<DEST_TO_SRCA>(y, i, 0)`
  (`:101`). No missing `y` multiply, correct reduction axis, correct sign. The ones tile holds
  **1.0** (not 1/N) in column 0 of the left faces (`dataflow_utils.hpp:189-224`), so the matmul is
  a plain sum. `BroadcastType::COL` is the right axis (`llk_math_eltwise_binary.h:27, 226-239`).
* **`dim` is properly normalized and enforced.** `normalized_dim = dim >= 0 ? dim : rank + dim`
  (`softmax_backward.cpp:19`), bounds-checked (`:20-24`), then
  `TT_FATAL(attributes.dim == rank - 1, …)` (`device_operation.cpp:32-36`). `dim = 0` or `2` on a
  rank-4 tensor gives a clean `TT_FATAL`, **never** a silent wrong-axis reduce — the header's
  "last dimension only" claim (`softmax_backward_op.hpp:15`) is real.
* **W-padding masking IS implemented** — this hypothesis was false. The reader zeroes the width
  padding of the last tile of the row in **both** `y` and `grad`, on **every** pass
  (`reader:73-78` → `fill_pad_tile<T, mask_w, TILE_HEIGHT>`, `pad_tile.hpp:74-87, 138-157`), and
  the ragged tail slot of a block is separately zeroed (`reader:84-88`). So `Σ_j y_j g_j` excludes
  padding and padded output columns come out as `0·(0−sum) = 0`. W = 50257 (`mask_w=17`) and W = 5
  are both correctly masked; well covered by the tests.
* **All six CBs are correctly sized.** Concrete peak-live vs allocated, bf16 2048 B/tile:
  W=639 tiles → streaming, `tiles_per_block=4`, `buffering_multiplier=2` → src0/src1/out 8 pages vs
  8 peak; ones/sum_reduce/partial 1 vs 1. W=127 → non-streaming, 127 pages each (≈768 KB, matching
  the code comment at `:114-115`). Push/pop is exactly balanced in **both** modes; `ones` is pushed
  once and intentionally never popped. Two hang-avoiding invariants hold: CB pages are a multiple of
  the reserve quantum, and out-CB pages ≥ `tiles_per_block`.
* **Compile-time args: zero mismatches.** reader `{src0, src1, ones, width_tiles, tiles_per_block,
  mask_w}` + 2×`TensorAccessorArgs` (`:237-240`) ↔ indices 0-5 then `TensorAccessorArgs<6>`
  (`reader:12-20`); writer 3 + 1 (`:242-243`) ↔ (`writer:12-17`); compute 8 (`:245-253`) ↔ 0-7 in
  the same order (`compute:110-117`). `full_row_in_l1` is derived identically in reader (`:42`) and
  compute (`:118`).
* **Runtime args: correct**, including the remainder core — `end_row = std::min(start+rpc, num_rows)`
  (`:84`) clamps the tail core's count. `override_runtime_arguments` updates only the three
  addresses (`:288-292`), which is right because a cache hit implies an unchanged row assignment.
* **`sub_core_grids` is consistent everywhere.** `get_worker_cores_in_order` (`:47-69`) builds one
  ordered vector; `assign_rows_to_cores` (`:71-92`) derives **both** the core ranges and the row
  assignments from that same vector; and every consumer uses the resulting `worker_cores` — CB
  creation (`:220-235`), all three `CreateKernel` calls (`:259-263`), `SetCommonRuntimeArgs`
  (`:265-267`). **No `num_cores` appears in any index computation**, so there is no full-grid /
  sub-grid mismatch and no `corerange_to_cores` ordering hazard for non-rectangular sets. Verified
  against the L-shaped test (`softmax_backward_op_test.cpp:198-218`): 4 cores, 13 rows → 4/4/4/1.
* **Zero-work cores are `continue`d out** (`:82-87`) and so get no CoreRange, no CBs, no kernels,
  and no runtime args — no semaphore, no hang. (The split is `div_up`-based rather than
  `split_work_to_cores`, so it is load-imbalanced — e.g. 65 rows on 64 cores uses only 33 cores —
  but correct.)
* **Units agree** producer-to-consumer: addresses in bytes; `start_row`/`num_rows` in tile-rows,
  converted once device-side via `row_start_tile = (start_row+row_idx) * num_tiles_per_row`
  (`reader:46`, `writer:34`); `mask_w` in elements. No value is multiplied by tile size on one side
  only.
* **No semaphores exist** anywhere in the op — all cross-RISC sync is CB flow control. Nothing to
  mismatch.
* `ops::softmax_backward` (`softmax_backward_op.cpp:12-19`) is a **pure functional op** with no
  autograd node and no `add_grad`, matching its header contract.

### Minor

* `reconfig_data_format(ones_cb, partial_cb)` (compute `:70`) has its operands **swapped** relative
  to `matmul_tiles(partial, ones, …)` (`:74`). Harmless only because both CBs share
  `intermed_data_format`; a latent hazard if the formats ever diverge.
* The factory's `|| dim == static_cast<uint32_t>(-1)` (`program_factory.cpp:135`) is dead code.
* The header's "within each CoreRange, cores are traversed row-major (x then y)"
  (`softmax_backward_op.hpp:27`) does not describe the full-grid path, which is x-outer/y-inner
  (`:63-67`) — column-major. Cosmetic.

---

## 13. `newton_schulz_op`

`/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/newton_schulz_op.cpp`

### No issues found. I audited this one myself end to end.

* **Forward math matches the Muon reference.** Reference:
  `X = G/(‖X‖_F + eps)`; if `m > n` transpose; loop `A = X Xᵀ; B = bA + cA²; X = aX + BX`;
  transpose back. Code: `:17-23` normalizes by the per-matrix Frobenius norm
  (`ttnn::sum(square(X), {-2,-1}, keepdim=true)` then `sqrt`, then `+eps`), `:34-37` transposes when
  `m > n`, `:54-68` runs the iteration, `:70-72` transposes back. The reference transposes *before*
  normalizing; the Frobenius norm is transpose-invariant, so the reordering is equivalent.
* **`addalpha` semantics verified:** `addalpha(lhs, rhs, alpha, memcfg, out) = lhs + alpha·rhs`
  (implemented as an `ADD` with a `MUL_UNARY_SFPU alpha` rhs-activation,
  `ttnn/cpp/ttnn/operations/eltwise/binary/binary.cpp:1015-1035`, declaration at `binary.hpp:472-477`).
  So `:63` gives `B = b·A + c·A²` and `:67` gives `X_new = B@X + a·X`. **Both correct.**
* **`ttnn::multiply(buf_A, b, std::nullopt, std::nullopt, buf_A)`** (`:62`) maps onto the
  tensor-scalar overload `(lhs, rhs, output_dtype, memory_config, output)` (`binary.hpp:429-438`).
  Correct.
* **`ttnn::sum(squares, {-2,-1}, true, std::nullopt, precise())`** (`:19`) maps onto
  `(input, dim_arg, keepdim, memory_config, compute_kernel_config)`
  (`generic_reductions.hpp:32-45`). Multi-dim `SmallVector<int>` is supported, and `ttnn::sum`
  fills implicit tile padding with 0 before reducing (`generic_reductions.cpp:576`), so the norm is
  correct for non-tile-multiple matrices.
* **Buffer shapes are right in both branches.** `mm_dims.back() = mm_dims[rank-2]` (`:46`) gives
  `mm_shape = […, m_eff, m_eff]`, matching `A = X Xᵀ`; `buf_BX` uses `shape = […, m_eff, n_eff]`,
  matching `B@X`. I worked the transpose branch through concretely for `[1,1,3072,768]`: after
  transposing, `m_eff=768, n_eff=3072`, `mm_shape=[1,1,768,768]`, and all three matmuls type-check.
* **The preallocated-output style works.** `ttnn::matmul` passes `optional_output_tensor` into
  `ttnn::prim::matmul` and `create_output_tensors` returns it verbatim
  (`matmul_device_operation.cpp:2700-2708`, verified), so `buf_A`/`buf_A2`/`buf_BX` really are
  written and the ignored return values are fine. The shape/dtype/memory-config equality checks
  (`:180-195`) are satisfied because the buffers are allocated from `X`'s own dtype/layout/config.
* **`G` is never mutated.** `X = ttnn::divide(X, norm_plus_eps)` (`:23`) allocates a fresh tensor
  before the loop, so the in-place `addalpha(buf_BX, X, a, _, X)` at `:67` writes into that
  temporary, not into the caller's momentum buffer. Verified against the only caller,
  `optimizers/muon_composite.cpp:86`.
* **The in-place aliasing is safe.** `:62` and `:63` alias `lhs` (exactly what binary_ng's `_`
  in-place variants do); `:67` aliases `rhs`, which is also safe for a same-shape non-broadcast
  elementwise op — per tile, both operands are read into CBs before the output tile is written, and
  no tile is re-read.
* `steps <= 0` (`:30-32`) returns the normalized `X` with no transposes applied, which equals the
  reference's net result for zero iterations.

### Coverage gaps (see §Test coverage)

The only test (`tests/ops/newton_schulz_op_test.cpp`) uses `{1,1,32,128}` — `m < n`, so the
**`needs_transpose` branch is never exercised**, even though it is the common case for real Muon
parameters (any `[Cout, Cin]` with `Cout > Cin`, e.g. an MLP up-projection `[3072, 768]`). The
xtensor reference (`:19-56`) also only handles `[1,1,m,n]` via `xt::view(X, 0, 0, …)`, so batched
inputs are untested.

### Nits

* `mm_dims[rank - 2]` (`:46`) underflows for a rank-1 input; nothing validates `rank >= 2`.
* The precision note in Other Potential Issues about `ComputeKernelConfig::matmul()` applies here —
  every matmul in the iteration uses HiFi4 + `fp32_dest_acc_en`.

---

# Other Potential Issues (plausible but unproven, or demoted from the headlines)

These are recorded so they are not lost, but I could **not** complete a causal chain from the code
to a wrong value, or the wrong value is masked by every consumer I traced.

1. **`cross_entropy_bw` masks vocab (W) padding but not sequence (H) padding.**
   `metal/ops/cross_entropy_bw/device/cross_entropy_bw_program_factory.cpp:144-146` sets
   `Ht = padded_shape[-2]/32` and `total_rows_to_process = NC·Ht`, and the only mask is
   `mask_w = num_inner % 32` (`:162`) — grep confirms no `mask_h`/`DO_MASK_H`/`origin_H` anywhere in
   `cross_entropy_bw/` or `cross_entropy_fw/`. So for `S % 32 != 0`, the tile-padding rows of
   `∂L/∂logits` are written with `softmax(padding logits)·scaler` instead of zero, while the
   forward loss correctly excludes them (moreh_mean's H mask).
   **Why demoted:** those rows lie *outside* the logical shape, and I traced every consumer — the
   `[B,1,S,V] → [B*S,V]` flatten drops them (`reshape_tiled` remaps logical elements only, or the
   view path preserves them as padding); `ttnn::matmul` **zeroes** in0's K-padding via
   `pad_last_transposed_ktile` (`pad_tile.hpp:402-418`), so they contribute exactly 0 to `dW`;
   `moreh_sum`'s H-reduce masks them, protecting the bias gradient; and elementwise ops do not mix
   elements. I could not demonstrate contamination of any real parameter gradient. Residual risk
   (UNCERTAIN, needs hardware): a custom tt-train metal kernel further upstream that reads padding
   without masking, and the `0 × NaN` question if a padding lane ever holds Inf/NaN. Still worth
   fixing as padding hygiene: add a `mask_h` mirroring `mask_w`.
2. **`ttnn::argmax` reduces over `padded_shape` while `untilize` only strips padding
   conditionally.** `argmax_multi_core_program_factory.cpp:174-179` uses `input.padded_shape()`, and
   `untilize_native` routes to `untilize_with_unpadding` only when the tensor is non-sharded **and**
   in DRAM **and** logical ≠ padded (`untilize.cpp:51-60`); otherwise `prim::untilize` preserves the
   padded shape. So for **L1-resident or sharded** logits with non-tile-aligned V, `ttnn_fixed::sample`
   could return a token index ≥ vocab_size. **Why demoted:** the shipped logits come from
   `ttnn::linear` with `memory_config = nullopt` → DRAM, and `ttnn::rand` is explicitly
   `DRAM_MEMORY_CONFIG` (`trivial_ttnn_ops.cpp:211, 224`), so the reachable paths are safe. The
   invariant is undocumented and unasserted.
3. **Dropout forward/backward mask divergence.** The split depends on `physical_volume`, but
   `add_grad`/`set_grad` only check the **logical** shape. A grad whose padded shape is
   non-canonical (e.g. produced by a `PerformView` with an explicit padded shape) would change
   tiles-per-core and therefore the mask, silently masking different elements in backward than in
   forward. Concretely: forward 64 tiles on 8×8 → 1 tile/core → every tile gets mask `M0`; backward
   128 tiles → 2 tiles/core → tile `2i+1` gets `M1`. **Why demoted:** I found no path in tt-train
   that produces a non-canonically-padded gradient for a dropout output.
4. **`relu`'s default-constructed `MemoryConfig` forces the gradient to DRAM/INTERLEAVED.**
   `unary_ops.cpp:36-37`. `relu_bw`'s third parameter *is* `const std::optional<MemoryConfig>& =
   std::nullopt` (`unary_backward.hpp:70-73`), so passing a bare default-constructed value produces
   an **engaged** optional rather than the "unset" presumably intended, and the
   `.value_or(input.memory_config())` fallback (`unary.cpp:37-40`) never fires. Latent because
   tt-train never places activations in L1 (`ttnn_fixed::to_l1_interleaved` has no callers). Same
   pattern at `randn_op.cpp:40`, `rand_op.cpp:32`, `nb_util.cpp:134`. Fix: pass `std::nullopt`.
5. **`ComputeKernelConfig::precise()` / `matmul()` are HiFi4 + `fp32_dest_acc_en = true`**
   (`core/compute_kernel_config.cpp:9-16, 27-34`), which tt-metal's own
   `compute_kernel_config.cpp:43-67` flags as "can sometime produce incorrect results" on
   WORMHOLE_B0 (issue #38306), recommending HiFi3. No moreh op calls
   `verify_numerical_configuration`, so no warning is ever emitted. Affects every `precise()` /
   `matmul()` call site in tt-train. **UNCERTAIN** magnitude — needs hardware.
6. **Passing `core_grid` unconditionally changes matmul behaviour** in two non-obvious ways:
   math fidelity no longer gets the HiFi2 bump (`matmul_device_operation.cpp:2793-2799` —
   moot here, since tt-train forces HiFi4), and program-config selection takes the
   `create_matmul_program_config` path instead of `create_simple_matmul_program_config`, which
   enables the `% TILE_SIZE` checks at `matmul_program_config.cpp:458-463` (vacuous for 32×32 tiles,
   but would spuriously reject a small-tile tensor). Also: batched-B whose CBs do not fit in L1
   silently falls back to `MatmulMultiCoreProgramConfig`, which has no grid field at all, and
   `core_grid` is discarded with no warning.
7. **Stale-L1 tile padding in `reshape_tiled` outputs.** `should_fill` is off by default
   (`reshape.cpp:545-546`) and the writer never clears its L1 scratch
   (`writer_reshape_tiled.cpp:32-33, 67-68`), so `linear_op`'s `tensor_grad` has garbage padding
   rows when `S % 32 != 0`. Masked by every consumer traced (see H7). Note the default is
   *deliberate* and regression-tested — the comment at `reshape.cpp:536-544` names tt-train AdamW /
   ColumnParallel as callers that a default-on fill corrupted.
8. **32-aligned vocab padding columns are real trained outputs inside the softmax denominator.**
   `nano_gpt/main.cpp:642-658` rounds `vocab_size` up; `Llama` keeps `m_original_vocab_size` but
   only exposes it via a getter (`llama.hpp:73-75`) and never uses it to mask logits. Those columns
   are fully inside the cross-entropy loss. This is baked into the hardcoded golden losses at
   `tests/model/nano_gpt_test.cpp:329-333`, so it is a *design* choice rather than a regression, but
   it is undocumented. `cross_entropy_fw` has **no** `ignore_index` — self-documented at
   `cross_entropy_fw.hpp:15-16`. All pad/loss masking lives in Python as
   `NONE → * loss_mask → mean` (`ttml/datasets/dataloader.py:17-28`, `hf_dataloader.py:125-158`,
   which rewrites HF `labels == -100` → `pad_token_id` precisely because ttml has no ignore-index).
9. **The mean divisor reciprocal is materialized in bf16** (`moreh_mean_w_program_factory.cpp:123`,
   `reader_moreh_mean_nc.cpp:30-32`, `reader_moreh_mean_backward.cpp:85-87`), injecting an
   O(10⁻³) relative scale error into both loss and gradient for non-power-of-two N (e.g.
   1/15 → ≈0.0669). Invisible at the tests' 3e-2 tolerance. Exact rounding mode UNCERTAIN.
10. **fp32→bf16 rounding of the Gumbel noise plus lowest-index tie-breaking biases sampling toward
    low token ids.** `trivial_ttnn_ops.cpp:232-238` computes the noise in fp32 then casts to bf16
    (8 mantissa bits, ulp ≈ 0.0039 near 1 and 0.0625 near 16, against a Gumbel sd of 1.28). The
    *sum* is also bf16, so logit differences below one ulp are erased and argmax resolves the
    resulting exact ties to the lowest index (`argmax_common.hpp:226-228, 263-270`). Most pronounced
    with flat logits — which is exactly the regime `tests/python/test_sample_seeding.py` uses.
11. **`bfloat16_greater` has no NaN guard** (`hw/inc/api/numeric/bfloat16.h:66-95`) while
    `float32_greater` does (`float32.h:34-38`). Since bf16 NaN is `0x7FFF` (positive sign, maximal
    magnitude), a NaN in bf16 logits from anywhere upstream compares greater than everything and
    argmax deterministically returns that column. Not reachable from the Gumbel path. TTNN-side.
12. **`swiglu_op.cpp:31` uses unguarded `Tensor::reshape` for the same leading-dim collapse.**
    Out of this run's scope, but the same defect class as H5/H6: `Tensor::reshape` →
    `tt::tt_metal::view` (`ttnn/core/tensor/tensor.cpp:402`) is a pure metadata swap with **no**
    view predicate and **no** volume guard — precisely the operation `ttnn::reshape` refuses for
    this shape class. The comment calls it "Zero-copy flatten". It feeds the dW matmuls at
    `swiglu_op.cpp:153, 177, 183`. Latent only because production `S` is tile-aligned. **Worth
    filing separately.**
13. **`autocast_tensor`'s lazy precision cache can go stale** — the TODO at
    `autocast_tensor.cpp:56-59` (issue #41657) says so. Adjacent observation while auditing
    `newton_schulz`'s caller: `optimizers/muon_composite.cpp:86-89` does
    `set_value(subtract(get_value(HALF), …))`, i.e. it writes a **bf16** tensor back, so
    `set_tensor` (`autocast_tensor.cpp:20-23`) clears the FULL slot and the parameter permanently
    degrades to bf16 after the first Muon step. `MuonComposite` is outside this run's scope; flagging
    for a follow-up audit.
14. **`ops::mean` is rank-4-only** (see §1), so `mse_loss` requires rank-4 inputs and fails in the
    *backward* with an opaque moreh error for rank 3. `sources/examples/graph_capture/main.cpp:93`
    also passes a rank-4 target to `cross_entropy_loss`, which `losses.cpp:47-55` rejects with a
    `std::logic_error` at runtime — a **broken example still in the build**.
15. **`moreh_softmax_backward`'s `SMALL_W` L1-fit estimator ignores `fp32_dest_acc_en`** while the
    forward's equivalent reads it, yet the factory allocates intermediates at
    `intermed_data_format`. A genuine latent op bug triggered by `precise()`, but it would surface
    as an L1 allocation failure rather than a wrong number. **UNCERTAIN** — the in-repo test uses
    W=4.

---

# Hypotheses tested and refuted

Recorded so this ground is not re-plowed. Each was plausible; each is **false**.

1. `gelu`'s forward is the tanh approximation while its backward is the exact erf derivative —
   **false**; `ttnn::gelu(x)` defaults to `ACCURATE` (`unary.hpp:131-136`) and GELU is excluded
   from the fast-approx macro list (`:114`).
2. `metal::silu_bw` and `ttnn::silu_bw` have swapped argument orders — **false**; the asymmetry is
   real but each call site uses the right order.
3. `moreh_softmax_backward`'s LOGSOFTMAX variant expects `exp(logsoftmax)` — **false**; every
   backward kernel's `#ifdef LOG` branch applies `exp_tile` itself.
4. `ops::mean`'s fwd `keep_dim=true` / bwd `keep_dim=false` mismatch mis-scales the gradient —
   **false**; both emit a bit-identical program, and the divisor never consults `keep_dim`.
5. `moreh_mean` divides by the tile-padded volume for non-tile-multiple shapes — **false**; it
   divides by the *logical* extent per axis and masks padding. `mse_loss` inherits no scale bug.
6. `cross_entropy_loss`'s MEAN backward scaler `1/target.logical_volume()` disagrees with what
   `moreh_mean` divided by — **false**; both are `B·S`.
7. `nll_loss`'s uninitialized `divisor` is read before being written — **false**; it is an
   output-then-input scratch slot filled by `moreh_sum`.
8. `nll_loss`'s uninitialized `input_grad` is only partially written — **false**; every tile is
   enumerated and the reader zero-fills whole tiles.
9. `min`/`max` double-count the gradient at ties — **false**; the shared template uses strict
   comparisons plus a `0.5·grad` equality term, matching PyTorch's 50/50.
10. `Shape::size()` and `Shape::rank()` differ, so `was_broadcasted`'s loop over/under-reads —
    **false**; they are the same function.
11. `fast_and_approximate_mode=true` on `multiply` loses FLOAT32 precision — **false**; for
    FLOAT32×FLOAT32 the flag is a complete no-op. It bites bf16 only.
12. `ttnn::embedding` returns rank 4, so `embedding_op.cpp:24-26` loses `embedding_dim` — **false**;
    it reshapes its own output to rank 3 at `embedding.cpp:73`.
13. `ttnn::embedding_bw` overwrites rather than accumulates for duplicate indices — **false**; the
    LLK does a genuine `SFPADD` scatter-add with a read-modify-write against the output buffer.
14. Seeding `ttnn::rand` twice with states `s` and `s + ncores + 1` produces correlated u1/u2 and a
    non-Gaussian `randn` — **false in the catastrophic sense**; identical streams are impossible.
    The *comment's model* is wrong, but the outcome is fine (see §10).
15. `ttnn_fixed::sample`'s Gumbel transform can produce ±inf or NaN — **false**; `u` never reaches
    1.0, `log` does not underflow near 1, and the range is `[−3.0993, +16.6355]`.
16. `softmax_backward` does not mask W padding before the row reduction — **false**; the reader
    zeroes the last tile's padding columns in both inputs on every pass.
17. `softmax_backward` silently reduces along the wrong axis for `dim != -1` — **false**; it is
    enforced with a `TT_FATAL`.
18. `log_softmax`'s `int → uint32_t → int` dim round-trip through `sum_over_dim` corrupts negative
    dims — **false**; the round-trip is value-exact under C++20. (The negative-dim failure in H8
    has a different cause.)
19. `linear_op`'s `[B,1,S,C] → [B*S,C]` flatten silently mixes tile padding into the data for
    `S % 32 != 0` — **false**; the view predicate correctly refuses, and the real relayout is
    logical-element-correct.

---

# Test coverage gaps

Ordered by what they would have caught. `tests/CMakeLists.txt:39-84` registers the op tests.

**No test file exists at all for:** `ops::matmul_op`, `ops::reshape` (C++), `ops::rand`,
`ops::randn` (C++), `ops::dropout`, `nll_loss`, `mse_loss` (dedicated), `ops::gelu`, `ops::relu`
(numerical), `ops::clip`/`ops::exp` beyond `unary_ops_test.cpp`.

1. **`softmax_backward` with `H % 32 != 0`, and with `H < 32`.** All 15 test shapes use
   `H ∈ {32, 64, 128, 256, 2048, 6400}`. Adding `[1,1,37,96]` and `[1,1,1,128]` would have caught
   H1 immediately. Also missing: non-multiple-of-32 W with `N·C ≥ 2` (e.g. `[1,1,32,5]`,
   `[2,1,32,33]`) → the OOB case; `dim != -1/3` negative tests; mismatched-input negative tests;
   V = 50257 (max tested is 639 tiles); `num_rows < num_cores` with a sub-grid.
2. **`binary_ops` cross-rank broadcast where the trailing dims all match.** Every parametrized
   cross-rank case uses `a = [2,1,1,4]`, whose leading dim *differs* from `b`'s, guaranteeing a
   non-empty dim list — so H2 is structurally invisible. Add `a=[4]` vs `b=[1,1,1,4]` (loud) and
   `a=[32,32]` vs `b=[1,1,32,32]` (silent). Also: `a` is never the broadcast operand in any case,
   so the `a`-side branch (`binary_ops.cpp:111, 133, 169`) is never taken;
   `operator+(a, ttnn::Tensor)` and the AutocastTensor overload are **untested entirely**;
   min/max broadcast untested; division by zero/inf/nan untested; **same tensor twice** (`a+a`,
   `a*a`) untested despite `mse_loss` depending on it; FLOAT32 through any broadcast backward
   untested (would `TT_FATAL` in moreh_sum).
3. **`nll_loss`: zero tests and zero callers.** Nothing at all.
4. **`embedding_op`: only one numeric backward test** (`embedding_op_test.cpp:26-66`) with
   `B=1, S=32, V=32, E=32` and `indices = iota(0..31)` — **all distinct**. The other two tests
   (`:68`, `:89`) assert only `EXPECT_NO_THROW` on the *forward*, and their weights are built with
   `create_tensor(weight_tensor)` → `requires_grad = false`, so branch pruning means the backward
   **never runs**. Missing: duplicate indices (the scatter-add); `B > 1`; **non-tile-aligned vocab
   in backward** — exactly H4; out-of-range indices.
5. **`matmul_op` / `matmul_backward` with K ≠ M.** `tests/ttnn_fixed/matmuls_test.cpp` covers all
   four transpose combinations but only on 2×2 matrices, where `K == M` masks H5. Also missing:
   batch > 1, non-tile-multiple dims, rank 3, and any test of `ops::matmul_op` itself.
6. **`linear_op`: the only correctness test is disabled and no enabled test checks a gradient
   value.** `DISABLED_TTNNBackwardGoodShape` (`:51-86`) is disabled for non-deterministic accuracy
   (#46121); `TTNNLargeLinearOpWithBias` (`:87-104`) asserts only `EXPECT_NO_FATAL_FAILURE` on the
   forward; `TTNNBackwardBadShape_BROKEN` (`:106-146`) is commented out. Missing: the **no-bias**
   case (the majority of real call sites — `swiglu_op.cpp:50-52`, `distributed/linear.cpp:43`,
   gpt2/llama `last_fc`); non-tile-multiple S (all enabled tests use S ∈ {256, 1024}) even though
   `[16,1,1,5]` and `(1,1,8,32)` are live in Python tests; non-tile-multiple Cin/Cout despite
   `vocab_size: 50257` shipping; rank-3 inputs; fp32; gradient accumulation over two uses (weight
   tying is a supported option with no test).
7. **`cross_entropy_loss`: the MEAN-vs-NONE gradient test is vacuous.**
   `cross_entropy_bw_op_test.cpp:224` compares `result_mean->get_grad()` against
   `result_none_with_mean_after->get_grad()` — but those are the **loss-output** grads, which
   `Tensor::backward()` just seeded with `ones([1,1,1,1])` (`tensor.cpp:76`). It compares ones to
   ones; `input->get_grad()` is never inspected. And every direct `metal::cross_entropy_bw` call
   passes `xt::ones({1,1,1,1})`, so the live NONE + `loss_mask` path (H11) has zero coverage.
   Separately: the shape checks in these tests use `assert()` from `<cassert>`
   (e.g. `cross_entropy_fw_op_test.cpp:75`), which **compiles out under `NDEBUG`**. The one genuine
   forward+backward check of `ops::cross_entropy_loss` against closed-form `(softmax − onehot)/N`
   is `tests/ops/distributed/vocab_parallel_cross_entropy_loss_test.cpp:364, 415` — but the whole
   file `GTEST_SKIP()`s unless the board is an N300 (`:144-152`), so it never runs on single-chip CI.
8. **`newton_schulz`: the `m > n` transpose branch is never exercised** (test uses `{1,1,32,128}`),
   even though it is the common case for real Muon parameters. Batched inputs untested (the xtensor
   reference only handles `[1,1,m,n]`).
9. **`unary_ops`: `relu` and `gelu` have zero numerical coverage**, and both are production code
   (`multi_layer_perceptron.cpp:36`, `mnist_mlp/model.cpp:21`; `gpt_block.cpp:26`,
   `distributed/gpt_block.cpp:31`). `ops::log_softmax` (the `ttnn_fixed` variant) has zero coverage
   — the one test covers `log_softmax_moreh` instead, so the `ttnn::max`/`moreh_sum` dim asymmetry
   (H8) is untested, as is `dim != 3` for either variant. `broadcast_batch` is tested only with
   `shape[0] == 1`. `clip` has no `lo > hi` and no `x == lo` test. No test anywhere uses a
   non-DRAM/sharded memory config, which is why the `relu` MemoryConfig issue is invisible.
10. **`reshape_op`: no volume-mismatch test**, so both H6 doors are uncovered. And **every backward
    assertion in `tests/python/test_reshape_op.py` is on `shape` only** (`:80-89, 130-139, 185-202,
    243-251, 300-308`), with the loss always `ops::unary::mean`, whose gradient is a *constant*
    tensor — so a backward reshape that scrambled element order would pass all five tests. Only
    `:285-287` verifies forward data through a genuine relayout.
11. **`dropout`: no test of `ttml::ops::dropout` at all.** `tests/ttnn_fixed/dropout_op_test.cpp`
    tests `ttnn::experimental::dropout` directly, and its iid-ness test is **skipped**. Missing: a
    forward/backward mask-agreement test, an inverted-dropout scaling check, `p = 1.0` / `p = 0.0`,
    per-device seed.
12. **`randn`: no KS / goodness-of-fit test**; only 1st/2nd moments at a **15σ** tolerance
    (`test_randn.py`), with skew and kurtosis deliberately disabled. No test of u1/u2 independence
    — the one thing that would have validated the `seed_gap` design. No multi-device `randn` test.
13. **`sample`: no test with a non-tile-multiple V and no mask** (the §Other-2 path — the C++ mask
    test always supplies a mask and `test_sample_seeding.py` uses V=64); no L1/sharded-logits test;
    no negative-temperature test; no out-of-range-`seed_axes` test; and **no test that `sample_op`
    under `GradMode::ENABLED` creates a node or that its backward throws.**
14. **No finite-difference / gradcheck utility exists anywhere in tt-train.** Greps for
    `finite_diff`, `numerical_grad`, `gradcheck`, `jacobian`, `central_difference` return nothing.
    For an autograd framework this is the single highest-leverage piece of missing test
    infrastructure: one generic `gradcheck(op, shape)` helper would have caught H2, H5, H9, and the
    `mse_loss` factor-of-2 class of bugs in a single sweep.

---

# Constraints and honest limits of this audit

* **No hardware.** Every finding is from source. The claims marked UNCERTAIN — the Wormhole
  HiFi4 + `fp32_dest_acc_en` magnitude (#38306), the softmax_backward bf16-intermediates hypothesis
  for #41944, whether padding lanes can hold Inf/NaN, and whether the commented-out linear_op
  SEGFAULT still reproduces — all need a device run.
* **Concurrency / async completion.** All ops audited here are host-side wrappers that enqueue work
  to the default mesh command queue in issue order, so the one ordering dependency I found
  (`nll_loss`'s `divisor` written by program *k* and read by program *k+1*) is safe without an
  explicit barrier. I found no place where a host-side assertion is mistaken for device completion.
* **Where I stopped.** `layernorm`, `rmsnorm`, `polynorm`, `rope`, `swiglu`, `sdpa`, `moe_*`,
  `mla_*`, `multi_head_utils`, `frobenius_normalize`, `select_target_logit`,
  `subtract_at_target`, `variable_matmul`, `k_split_gram_matmul`, and everything under
  `ops/distributed/` and `ttnn_fixed/distributed/` are **out of scope for this run**. Two
  out-of-scope items surfaced anyway and are worth separate tickets: `swiglu_op.cpp:31`
  (Other-12) and `MuonComposite`'s bf16 write-back (Other-13).
