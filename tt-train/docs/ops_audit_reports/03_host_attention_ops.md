# AutoDebug — tt-train host attention ops correctness audit

**Scope for this run:** `scaled_dot_product_attention`, `rope_op`, `mla_q_rope`, `mla_qkv_assemble_op`,
`multi_head_utils` (all under `/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/`), together with
their autograd wiring, their lowered `ttml::metal::*` device ops, their in-tree callers under
`sources/ttml/modules/` and `sources/ttml/ttml/models/`, and their tests under `tt-train/tests/`.

**Method:** static inspection only (no hardware). Repo root `/Users/jmalone/work/tt-metal`, branch
`jmalone/async-rl` at `4f221dfb62d`. Every headline claim below was re-derived from source after the
first draft; anything I could not prove from code is in *Other Potential Issues*.

---

## Headline findings (severity ranked)

| # | Severity | Op | One-line |
|---|----------|-----|----------|
| S1 | **High — live** | `scaled_dot_product_attention` | GQA KV-cache decode calls the fused kernel with `S_q != S_kv` and a non-square mask, which `sdpa_fw` hard-rejects. Generation aborts once total tokens exceed 32. |
| S2 | **High — latent** | `mla_qkv_assemble_op` | Backward DST-capacity guard is off by 2×; `qk_rope_dim >= 128` writes an out-of-range dest register index. |
| S3 | Medium | `scaled_dot_product_attention` | The "fallback" composite and the fused op have **opposite** semantics when no mask is passed (none vs. causal). |
| S4 | Medium — latent | `multi_head_utils` | `grouped_heads_creation` omits `out_q` from its sync-node links, so the ordering its own comment promises is not actually enforced. |
| S5 | Medium | `mla_qkv_assemble_op`, `mla_q_rope` | Sequence-length tile-alignment `TT_FATAL`s are tautologies (checked against `padded_shape()`), so they can never fire. |
| S6 | Low | `scaled_dot_product_attention` | `dropout_probability` is a public parameter that both `sdpa_fw` and `sdpa_bw` reject as unimplemented. |
| S7 | Low | `rope_op` | `build_rope_params` never assigns `.theta`; the struct field silently disagrees with the caches it ships with. |
| S8 | Low | `rope_op` | `token_position + seq_len` is never bounded against `params.sequence_length` before slicing the caches. |
| S9 | Low | `multi_head_utils`, `mla_qkv_assemble_op` | The multi-output backward unconditionally reads `out_k`/`out_v` gradients; if K or V is unconsumed, the grad tensor is uninitialized. |

---

## 1. `scaled_dot_product_attention` (`ops/scaled_dot_product_attention.cpp`)

The file contains three public functions. The forward/backward math of all three was checked against the
standard definition and found correct; the defects are at the wrapper/contract boundary.

### S1 — [HIGH, confirmed] GQA KV-cache decode passes shapes the fused kernel rejects

**Where the wrong call is made**

* `sources/ttml/modules/grouped_query_attention.cpp:94-104` (C++)
* `sources/ttml/ttml/models/llama/gqattn.py:156-171` (Python mirror)

```cpp
// modules/grouped_query_attention.cpp:94
const ttsl::SmallVector<uint32_t> token_end = {
    cache_shape[0], cache_shape[1], mask->get_value().logical_shape()[-1], cache_shape[3]};
const ttnn::Tensor& k_cache_slice = ttnn::slice(k_cache, token_start, token_end, step);   // :97
...
auto attention =
    ttml::ops::scaled_dot_product_attention(query_with_heads, k_cache_to_process, v_cache_to_process, mask); // :104
```

So `S_kv = mask.shape[-1] = padded_whole_len` while `S_q` stays at the padded new-token length.

**The contract that is violated** — `sources/ttml/metal/ops/sdpa_fw/device/sdpa_fw_device_operation.cpp`:

```cpp
:102  TT_FATAL(qBt == kBt && qBt == vBt && qSt == kSt && qSt == vSt && qEt == kEt,
:104      "Query and Key must have the same batch size, sequence length, and inner dimension. " ...);
...
:136  TT_FATAL(mS1 == qSt && mS2 == qSt,
:138      "Attention mask sequence dimensions must match query sequence length. " ...);
```

`ttml::ops::scaled_dot_product_attention` (`ops/scaled_dot_product_attention.cpp:241-300`) routes
unconditionally to `ttml::metal::sdpa_fw`/`sdpa_bw`; there is no composite fallback inside it.

**Exact triggering configuration** — `sources/examples/nano_gpt/llama_inference.cpp` with
`use_kv_cache = true` (the default, `:26`):

* `create_causal_mask(device, query_seq_len, prompt_len)` (`:30-49`) returns
  `[1, 1, round_up_to_tile(query_seq_len), round_up_to_tile(prompt_len + query_seq_len)]`.
* `tokens_to_tensor` (`:70-83`) pads the token tensor to a tile, so after the embedding
  `S_q = round_up_to_tile(query_seq_len)`.
* Decode step: `input_tokens = {1 token}`, `processed_tokens = N-1` (`:137-138`), then
  `create_causal_mask(device, 1, N-1)` (`:147`).

| total tokens `N` | `S_q` (padded query) | `mask.shape[-1]` = `S_kv` | result |
|---|---|---|---|
| prefill, `N <= 32` | 32 | 32 | passes |
| decode, `N <= 32` | 32 | 32 | passes |
| decode, `33 <= N <= 64` | 32 | **64** | `TT_FATAL` at `sdpa_fw_device_operation.cpp:102` |

**Full dispatch chain (all links verified):** `llama_inference` is a real build target
(`sources/examples/nano_gpt/CMakeLists.txt:28-29`) → `llama_inference.cpp:149`
`(*model)(token_tensor, mask, kv_cache, new_tokens)` → `models/llama.cpp:235`
`(*llama_block)(out, mask.value(), kv_cache, block_idx, new_tokens)` → `modules/llama_block.cpp:88`
`(*m_attention)(h, mask, kv_cache, layer_idx, new_tokens)` →
`modules/grouped_query_attention.cpp:104` → `ttml::metal::sdpa_fw` → `TT_FATAL`.

**Wrong behaviour produced:** a hard `TT_FATAL` abort (`"Query and Key must have the same batch size,
sequence length, and inner dimension. Got shapes: Query=[1,H,32,D], Key=[1,G,64,D], ..."`) — not a
silent numerical error. With the demo's default prompt (~9 tokens) and `max_new_tokens = 50`,
generation dies roughly at step 24. The identical Python path
(`ttml/common/generate.py:112-133` → `llama/gqattn.py:170`) fails the same way.

**Why this is a regression, not a never-worked path.** Git history:

* `6944d3ec45e  [tt-train] Add KV cache support to tt-train's LLaMA (#33169)` — added the decode path,
  back when `scaled_dot_product_attention` was the composite (which *does* support `S_q != S_kv`; see
  the shape derivation in §1.4).
* `b970d9d2701  [tt-train] Switch training to fused SDPA kernel by default (#38664)` — repointed the
  same symbol at `sdpa_fw`/`sdpa_bw` without updating the KV-cache callers.

Two independent in-tree workarounds corroborate this and show the problem was hit downstream but never
fixed at the source:

* `ttml/models/qwen3/attention.py:122-128` — `# TODO: #39558` then
  `sdpa_fn = fused if q_seq == k_seq else composite`.
* `sources/examples/grpo/utils/llama_overrides.py:14-109` (and the `grpo_remote_rollout` twin) —
  `class GroupedQueryAttentionCompositeKV(GroupedQueryAttention)` overriding *both* `forward_no_kv` and
  `forward_kv` to call the composite, with the comment
  `# Composite SDPA supports non-broadcast masks like (B, 1, S, S)` (`:26`).

**Smallest fix consistent with the failing/passing boundary:** apply the qwen3 predicate inside
`ttml::ops::scaled_dot_product_attention` itself (dispatch to the composite when
`S_q != S_kv` or the mask is not `(1,1,S_q,S_q)`), rather than at each of the four call sites.

### S3 — [MEDIUM, confirmed contract defect] `_composite` is not a drop-in fallback

`ops/scaled_dot_product_attention.hpp:20` documents the composite as
`// Composite implementation using individual TTNN ops (fallback)`. It is not equivalent:

```cpp
// fused, :249-255
ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal;   // <- default!
if (mask.has_value() && mask.value()) { mask_tensor = ...; mask_type = Arbitrary; }

// composite, :159
if (mask.has_value() && mask.value()) { /* apply mask */ }                            // <- else: none
```

With `mask == nullopt` the fused path attends **causally**; the composite attends **bidirectionally**.
`ttml::metal::AttentionMaskType::None` exists (`metal/common/const_utils.hpp:20`) and is exercised by
tests, but is unreachable from this API.

This matters because callers switch between the two at runtime
(`ttml/models/qwen3/attention.py:122-128`, `examples/qwen3/model_qwen3_distributed.py:285-292`) and
because `ttml/models/deepseek/mla.py:151` *depends* on the implicit causality
(`scaled_dot_product_attention(q_full, k_full, v, None)`).

**Is it a live wrong-value bug today? No** — I checked every switching caller. qwen3's KV cache always
supplies a mask (`ttml/models/qwen3/kv_cache.py:65-82`: prefill `[1,1,S,S]`, decode `[1,1,1,max_seq_len]`),
and the GRPO overrides take the mask as a required positional argument. So this is a latent trap plus a
misleading doc comment, not a reproducible miscomputation. It is ranked medium because the failure mode
(silently non-causal attention → the model can see the future during training) is severe and silent.

### S6 — [LOW, confirmed] `dropout_probability` is accepted but unimplemented

`ops/scaled_dot_product_attention.hpp:18` exposes `float dropout_probability = 0.0F` and
`:246/:264/:290` forwards it to both kernels. Both reject it:

* `metal/ops/sdpa_fw/device/sdpa_fw_device_operation.cpp:186-191` — `TT_FATAL(dropout_probability == 0.0F, ...)`
* `metal/ops/sdpa_bw/device/sdpa_bw_q_device_operation.cpp:131-134` and
  `sdpa_bw_kv_device_operation.cpp:147-150` — same, with the explicit rationale that accepting it
  *"would silently return gradients of the dropout-free forward"*.

There is no seed/RNG plumbing in either device op, so there is no fw/bw mask-mismatch bug — the API
simply promises something it cannot do. No in-tree caller passes a non-zero value. The composite has
`// TODO: add dropout here` at `:182` and no dropout parameter at all.

### 1.4 — What was verified clean

* **Fused-path argument alignment.** `sdpa_fw` (7 args) and `sdpa_bw` (9 args) declarations
  (`metal/ops/sdpa_fw/sdpa_fw.hpp:12-19`, `metal/ops/sdpa_bw/sdpa_bw.hpp:13-22`) match the call sites at
  `:258-265` and `:281-290` exactly — no swapped/misaligned argument.
* **`fw_result[1].value()` is safe.** `metal/ops/sdpa_fw/sdpa_fw.cpp:19-26` always returns a length-2
  vector; index 1 is `nullopt` only when `return_intermediates == false`, and the wrapper passes `true`.
* **Composite forward math.** `q_scaled = Q/sqrt(D_qk)`; `qk = (σQ)Kᵀ`; mask applied as
  `m*qk + (m-1)*1e9` with `m ∈ {0,1}` — matches the 1 = attend convention used everywhere in tt-train
  (`ttml/common/utils.py:220-229`, `qwen3/kv_cache.py:63`, `tests/ops/sdpa_fw_op_test.cpp:46-58`) and
  matches the kernel's own transform (`sdpa_fw/.../sdpa_compute_utils.hpp:85-99`,
  `sdpa_fw_program_factory.cpp:303`).
* **Composite backward math, including GQA and `S_q != S_kv`.** Working through
  `group_shared_matmul` (`:34-68`) and `sum_over_groups` (`:72-89`) with
  Q `[B,H,S_q,E]`, K `[B,G,S_k,E]`, V `[B,G,S_k,E_v]`:
  `dL_dA = dO ⊗ Vᵀ → [B,H,S_q,S_k]`; `dL_dS = softmax_bw(A, dL_dA) · scale`;
  `dQ = dL_dS ⊗ K → [B,H,S_q,E]`; `dK = dL_dSᵀ ⊗ Q → [B,H,S_k,E]` then summed over groups →
  `[B,G,S_k,E]`; `dV = Aᵀ ⊗ dO → [B,H,S_k,E_v]` summed → `[B,G,S_k,E_v]`. All shapes match their
  primals and the scale is applied exactly once to each of dQ/dK and not to dV. Correct.
* **GQA head→group mapping is consistent across all three implementations.** The composite's
  `reshape([B,H,...] → [B*G, H/G, ...])` (`:59-61`) implies `g = h / (H/G)` (repeat-interleave); the
  kernel computes `kv_group_idx = q_head_idx / heads_per_group`
  (`sdpa_fw/device/kernels/dataflow/sdpa_fw_reader_kernel.cpp:125-135`); the test golden uses
  `(h * kv_heads) / q_heads` (`tests/ops/sdpa_fw_op_test.cpp:144-147`). All three agree.
* **`moreh_softmax_backward` operand order.** Declared `(output_tensor, output_grad_tensor, …)`
  (`ttnn/cpp/ttnn/operations/moreh/moreh_softmax_backward/moreh_softmax_backward.hpp:13-14`); the call
  at `:197-205` passes `(attention_weights, dL_dattention_weights)`. Correct.
* **Missing mask re-application in the composite backward is harmless.** The forward multiplies by the
  0/1 mask, so strictly `dL/d(qk) = m ⊙ dL/d(qk_masked)`. Masked scores become `-1e9`, softmax outputs
  exactly `0` there, and `moreh_softmax_backward` computes `(dy - Σ dy·y)·y`, which is `0` wherever
  `y == 0`. The omitted multiply is a no-op.
* **`sum_over_groups` reduction axis.** `reshape([B,H,S,E] → [B*G,H/G,S,E])` then
  `sum_moreh(dim=1, keep_dim=true)` then `reshape(→[B,G,S,E])` — the flattened index algebra
  `b*H + h = (b*G + h/(H/G))*(H/G) + h%(H/G)` confirms the reduction is over the correct axis.
* **Tensor lifetime in the grad lambdas.** Both wrappers capture `attention_weights` / `attn_output` /
  `intermediates` **by value** (`ttnn::Tensor` is a shared handle), so no buffer is freed before
  backward. `dL_dattention_weights.deallocate()` at `:206` is on a fresh matmul output already consumed
  by the preceding op on the same queue. The `const ttnn::Tensor&` bindings to `ttnn::slice` temporaries
  at `modules/grouped_query_attention.cpp:97-98` are lifetime-extended prvalue bindings — legal.
* **Gradient accumulation.** All three functions use `Tensor::add_grad` (`autograd/tensor.cpp:35-63`),
  which accumulates out-of-place via `ttnn::add` and never overwrites an existing gradient.

### 1.5 — `scaled_sigmoid_dot_product_attention` (`:302-366`)

Forward `σ(QKᵀ/√d − log S)` and backward (`sigmoid_bw`, mask re-applied as `where(mask, g, 0)`,
`grad_q`/`grad_k` each scaled once) are **mathematically correct**. However:

* It has **zero callers** anywhere in the repo — not bound to Python, not tested. Dead code.
* It does not call `validate_qkv_shapes` and uses raw `ttnn_fixed::matmul`, so GQA shapes
  (`H != G`) would produce a matmul shape error instead of the grouped broadcast.
* `if (mask.has_value())` at `:313` and `:340` lacks the `&& mask.value()` null-`TensorPtr` guard its
  two siblings use (`:159`, `:252`). `models/gpt2.cpp:126` constructs
  `std::optional<TensorPtr>(mask)` from a raw pointer, which can be an engaged optional holding
  `nullptr`; that would be a null dereference here. Not reachable today because nothing calls this
  function.

---

## 2. `rope_op` (`ops/rope_op.cpp`)

### Forward and backward math: **no issues found**

* **Frequency layout.** `gen_freqs` (`:198-205`) uses `pair_idx = arange(D)/2` (integer divide), so
  `freq[2m] == freq[2m+1]` — the interleaved (GPT-J) convention.
* **Rotation matrix.** `gen_trans_mat` (`:237-248`) sets `T[i][i+1] = 1` for even `i` and
  `T[j][j-1] = -1` for odd `j`, giving `x @ T = [-x1, x0, -x3, x2, …]`. Confirmed element-by-element
  against the golden array in `tests/ops/rope_test.cpp:280-392`, and consistent with tt-metal's own
  `get_rot_transformation_mat`.
* **Forward result.** `y = x·cos + rot(x)·sin` ⟹ `y[2m] = x[2m]c − x[2m+1]s`,
  `y[2m+1] = x[2m]s + x[2m+1]c`. Spot-checked against the golden at `tests/ops/rope_test.cpp:413`:
  position 1, `x = 1` gives `cos(1) − sin(1) = −0.3012` (expected `−0.30078`) and
  `cos(1) + sin(1) = 1.3818` (expected `1.38281`). ✓
* **Backward adjoint — proven.** Forward is the linear map `M = diag(c) + diag(s)·J` with `Jᵀ = −J`.
  The backward applies `N = diag(c) − diag(s)·J`. `Mᵀ = diag(c) − J·diag(s)`, and
  `J·diag(s) == diag(s)·J` **iff `s[2m] == s[2m+1]`**, which `gen_freqs` guarantees by construction.
  So `N == Mᵀ` exactly. `build_rope_params` sets `neg_cos_cache = cos_cache` and
  `neg_sin_cache = neg(sin_cache)` (`:290-291`), which realises exactly `N`. Correct.
* **Llama-3.1 NTK scaling.** `apply_rope_scaling` (`:67-108`) reproduces the HF reference
  (`low_wl = N/low_freq_factor`, `high_wl = N/high_freq_factor`, `smooth = (N/λ − low)/(high − low)`,
  `f_mid = (1−smooth)·f/factor + smooth·f`, `λ > low_wl → f/factor`, `λ ≤ high_wl → f`). Boundary
  strictness differs from HF (`<` vs `<=`) but `smooth` is 0 or 1 there, so the result is identical.
  The degenerate `low_freq_factor == high_freq_factor` case is caught by a real `throw` at `:83-85`
  (the `assert`s at `:72-74` are compiled out in release, but the throw is not).
* **`squish_batch`/`unsquish_batch`** (`:122-133`) merge/split dims 0 and 1 only — metadata-only for a
  TILE tensor, safe. Both are captured **by value** in the grad lambda along with the already-sliced
  `neg_cos_cache_to_use`/`neg_sin_cache_to_use` (`:171`), so forward and backward see the same
  positions. No dangling capture.

### S7 — [LOW, confirmed] `build_rope_params` never sets `.theta`

`ops/rope_op.hpp:32` declares `float theta = 10000.0F;`. The designated-initializer list at
`ops/rope_op.cpp:287-298` sets `cos_cache`, `sin_cache`, `neg_cos_cache`, `neg_sin_cache`, `trans_mat`,
`sequence_length`, `head_dim`, `rope_scaling_params` — but **not** `.theta`. So a caller that passes
`theta = 500000.0F` (e.g. `models/llama.cpp:159-165`, or `deepseek/__init__.py:108`) gets a params
struct that reports `theta == 10000.0`.

Exhaustive grep for reads of this field: the only consumer is the read/write nanobind property at
`nanobind/nb_ops.cpp:448`. Nothing in C++ or Python reads it, and the frequencies baked into the caches
*are* computed from the correct argument (`gen_freqs(head_dim, sequence_length, theta, …)`, `:285`).
**Dead today**, but a live trap for any Python user who inspects `rope_params.theta`.

### S8 — [LOW, confirmed] `token_position + seq_len` is not bounded

`ops/rope_op.cpp:141-151`:

```cpp
ttsl::SmallVector<uint32_t> end = {1, 1, pos + seq_len, head_dim};
cos_cache_to_use = ttnn::slice(params.cos_cache, start, end, step);
```

Nothing checks `pos + seq_len <= params.sequence_length`. `validate_rope_input_and_params` (`:23-65`)
runs *before* the slice and only checks the unsliced cache shape. On the unsigned path
`ttnn::slice` does not clamp `ends` (`ttnn/cpp/ttnn/operations/data_movement/slice/slice.cpp:225-227`,
and the only bound check at `:344-348` is `ends >= begins`).

Reachable in the KV-decode loop: `rope`'s input is the tile-padded token tensor, so `seq_len = 32`,
and `pos` runs up to `max_seq_len - 1`. Any `pos > params.sequence_length - 32` over-runs. In practice
this sits behind S1, which aborts earlier. The consequence is either a `TT_FATAL` deeper in slice or a
short cache — and a short cache is silently dangerous, see *Other Potential Issues*.

### 2.4 — Non-issue I checked and cleared

`token_position == 0` with `input_S < params.sequence_length` (the normal Qwen3/DeepSeek prefill case)
hands an over-long cos/sin to `rotary_embedding_llama`. The prefill validator does **not** check the
sequence dimension (`ttnn/.../rotary_embedding_llama_device_operation.cpp:145-157` checks only
`cos.shape[0]==1`, `cos.shape[-1]==head_dim`, `cos.shape[1] ∈ {1, n_heads}`), and the program factory
uses `rotary_seq_len_t = min(seq_len_t, cos_seq_len_t, sin_seq_len_t)`
(`rotary_embedding_llama_multi_core_program_factory.cpp:52`). Since cos is the *longer* one, every
input tile is covered and rows `0..S-1` are used — **correct output**, at the cost of a
`log_warning` on every call (`:54-62`).

---

## 3. `mla_q_rope` (`ops/mla_q_rope.cpp`)

### **No issues found** in the host wrapper

The suspicion worth checking here was that the backward re-feeds `dL_dout` into the *same* op, which
would be broken if the forward changed shape. It does not:

* `metal/ops/mla_q_rope/device/mla_q_rope_device_operation.cpp:113-119` —
  `compute_output_specs` returns `q_in.logical_shape()` with `q_in.dtype()`, `Layout::TILE`,
  `q_in.memory_config()`. No head split, no reshape, no transpose, no concat.
* Signature match: `metal/ops/mla_q_rope/mla_q_rope.hpp:20-26` vs the two calls at
  `ops/mla_q_rope.cpp:18-24` and `:32-38` — positional and type-exact.
* Semantics: `out[..., :Dn] = in[..., :Dn]` (bit-exact copy — the nope slice bypasses the compute
  kernel entirely, reader CB `c_4` → writer) and `out[..., Dn:] = rope(in[..., Dn:])`, interleaved
  pairs, same 32×32 `trans_mat` applied to every width tile so no pair straddles a tile boundary.
* Backward adjoint: identity on the nope slice; `R(θ)ᵀ = R(−θ)` on the rope slice by the same argument
  as §2. `mla_q_rope(dY, cos, −sin, T) == dX` holds exactly.
* Cache contract is strict, not silent: `cos_shape[3] == qk_rope_dim` and
  `cos_shape[2] == q_shape[2]` are hard `TT_FATAL`s (`device_operation.cpp:88-97`). Both real callers
  build the caches with `head_dim = qk_rope_head_dim` (`deepseek/__init__.py:108`,
  `tests/ops/mla_q_rope_op_test.cpp:41`), which is right.
* `qk_rope_dim` needs only to be a multiple of 32 (not 64) — correct for the interleaved convention.
  `qk_rope_dim <= 128` is enforced at `device_operation.cpp:107-110`.

Two contract notes (not defects, but undocumented asymmetries):

* `mla_q_rope` has **no `token_position` path**, and `cos_shape[2] == q_shape[2]` is exact — so
  DeepSeek MLA can only run with `S == max_seq_len`, and has no KV-cache/decode story. Its sibling
  `rope(k_pe, …)` at `deepseek/mla.py:140` tolerates `S < max_seq_len`. A DeepSeek run with a shorter
  sequence fails loudly at `mla_q_rope`, not silently.
* `ops::mla_q_rope` deliberately does **not** call `validate_rope_input_and_params` — it would fail,
  because `params.head_dim == qk_rope_dim` while `q_full`'s last dim is `qk_nope + qk_rope`.

### S5 (part) — vacuous tile-alignment guard

`device_operation.cpp:56` reads `q_in.padded_shape()`, then `:78-82` asserts
`q_shape[2] % TILE_HEIGHT == 0`. A TILE tensor's padded shape is *always* tile-aligned, so this
`TT_FATAL` can never fire; same for the width check at `:61-65` (logical dim3 = 190 → padded 192 passes
a `== 128+64` check). Behaviour stays correct downstream (everything is padded-shape based and tile
padding is zero), so this is a misleading guard rather than a live miscomputation.

---

## 4. `mla_qkv_assemble_op` (`ops/mla_qkv_assemble_op.cpp`)

### S2 — [HIGH, confirmed code defect; outside the current config envelope] backward DST guard is off by 2×

`metal/ops/mla_qkv_assemble_bw/device/mla_qkv_assemble_bw_program_factory.cpp:175-181`:

```cpp
// Compute kernel uses Tr persistent dst-register slots as the head-axis accumulator, plus 1 temp
// slot. With fp32 dest accumulation the DST holds 8 fp32 tiles, so the bound is Tr + 1 ≤ 8.
TT_FATAL(Tr + 1U <= 8U,
    "MLAQKVAssembleBw: qk_rope_dim ({}) / TILE_W = {} too large for in-register accumulator (max 7).", ...);
```

The comment and the bound are both wrong. Chain, verified end to end:

1. `metal/common/program_utils.hpp:100-109` builds `ComputeConfig{}` and never sets
   `dst_full_sync_en`, which defaults to `false` (`tt_metal/api/tt-metalium/kernel_types.hpp:108`).
2. `tt_metal/jit_build/genfiles.cpp:941-945` therefore emits
   `DST_SYNC_MODE = DstSync::SyncHalf` and `DST_ACCUM_MODE = true` (the factory passes
   `fp32_dest_acc_en = true` at `:242-243`).
3. `tt_metal/third_party/tt_llk/tt_llk_wormhole_b0/common/inc/ckernel.h:643-650`:
   `SyncHalf && ACCUM ⇒ DEST_REGISTER_HALF_SIZE >> 1`, then `>> DstTileSizeLog2[32x32]` ⇒ **4 tiles**.
   This is the standard convention across ttnn — e.g.
   `ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp:413`
   `const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;` and
   `ttnn/cpp/ttnn/operations/experimental/indexer_score/device/indexer_score_program_factory.cpp:118`
   (`// half-sync, as in sdpa_program_factory`). The sibling `mla_q_rope` factory gets this right
   (`mla_q_rope_program_factory.cpp:168`, `max_dst_tiles = 4`).
4. The compute kernel uses dst index `Tr` as its scratch slot —
   `metal/ops/mla_qkv_assemble_bw/device/kernels/compute/mla_qkv_assemble_bw_kernel.cpp:44-47`:
   ```cpp
   constexpr uint32_t tmp_dst = Tr;
   copy_tile(cb_dkpe_in, w, /* dst_idx */ tmp_dst);
   add_binary_tile(/* dst_a */ w, /* dst_b */ tmp_dst, /* dst_dest */ w);
   ```
5. The decisive evidence is internal: the sibling op in the same family, built with the *same*
   `create_compute_kernel(..., /*fp32_dest_acc_en=*/true)` helper, gets it right —
   `mla_q_rope_program_factory.cpp:166-167`:
   ```cpp
   // fp32_dest_acc_en=true -> DST holds 4 tiles.
   constexpr uint32_t max_dst_tiles = 4U;
   ```
   Two ttml ops sharing one config helper disagree about the DST size by 2×; the ttnn-wide convention
   agrees with `mla_q_rope`.

**Exact triggering configuration:** `qk_rope_dim = 128` ⇒ `Tr = 4`. The host guard passes (`5 <= 8`),
the kernel then addresses dst index 4 while only indices 0..3 exist in the half. `tile_regs_acquire()`
is held across the whole head loop (`:29-30`), so index 4 spills into the other DST half.

**Wrong behaviour produced:** with LLK asserts enabled, an assert in
`_sfpu_binary_check_`; with them disabled, silently corrupted `dk_pe` (the k_pe gradient) — which then
propagates through `rope(k_pe)` into `wkv_a`'s weight gradient. **The correct bound is
`Tr + 1U <= 4U`, i.e. `qk_rope_dim <= 96`.**

**Reachability:** every shipped config uses `qk_rope_head_dim ∈ {32, 64}` (`nano_deepseek_char.yaml`,
`tiny_deepseek_*.yaml`, `deepseek_16B.yaml`), and every test/benchmark shape uses `Tr <= 2`. Nothing
in `mla_qkv_assemble`'s validation caps `qk_rope_dim` (only `% 32 == 0`), and `mla_q_rope` explicitly
permits up to 128 — so this is one config edit away from firing. Ranked high on correctness, but it is
**not** a currently-reproducing failure.

### S5 (part) — [MEDIUM, confirmed] sequence-length guards are tautologies

`metal/ops/mla_qkv_assemble_fw/device/mla_qkv_assemble_fw_device_operation.cpp:56` takes
`kv_up.padded_shape()`, and `:114-118` then asserts `kv_up_shape[2] % TILE_HEIGHT == 0` — always true
for a TILE tensor. Same pattern in
`mla_qkv_assemble_bw_device_operation.cpp:55` / `:112-116` (from `dQ.padded_shape()`).

A logical `S = 48` therefore passes a check whose message claims to reject it. The same padded-vs-logical
confusion applies to the width checks at fw `:83-97`: a logical width in `(expected−32, expected]` pads
up to `expected` and is accepted, silently treating pad columns as data. Impact is limited (the tile
counts still line up and `compute_output_specs` uses `logical_shape()` at `:128-130`), but in the
backward the pad rows of `dk_pe` become the sum of `H` unconstrained pad tiles. Fix: use
`logical_shape()` in the alignment assertions.

### 4.3 — What was verified clean

* **Signature and argument order.** `mla_qkv_assemble_bw` really is declared
  `(dQ, dK, dV, n_heads, qk_nope_dim, qk_rope_dim, v_dim)`
  (`metal/ops/mla_qkv_assemble_bw/mla_qkv_assemble_bw.hpp:32-39`) — not `(dQ, dV, dK)` — and the chain
  through `mla_qkv_assemble_bw.cpp:19` → `..._bw_device_operation.cpp:192`
  (`tensor_args_t{.dQ=dQ, .dK=dK, .dV=dV}`) → `..._bw_program_factory.cpp:148-150` preserves it. The
  wrapper's call at `ops/mla_qkv_assemble_op.cpp:36-37` matches.
* **`k_pe` broadcast and its adjoint.** Forward re-issues the *same L1 source* for every head
  (`writer_...fw.cpp:70-72`), so `k[b,h,:,Dn:] = k_pe[b,0,:,:]` for all `h`. The backward correctly
  **accumulates** over heads rather than taking head 0: head 0 seeds DST via `copy_tile`
  (`..._bw_kernel.cpp:32-37`), heads 1..H−1 do `copy_tile → add_binary_tile(w, tmp, w)` (`:40-50`) with
  `tile_regs_acquire()` held across the loop, and the pack happens once after (`:55-60`). Accumulation
  dtype is fp32. This is exactly the adjoint of the broadcast, and
  `tests/ops/mla_qkv_assemble_op_test.cpp:126-128` (`ref.dk_pe = xt::sum(dK_rope, {1})` against
  independently random per-head `dK`) would catch a head-0-only or overwrite bug.
* **`dkv_up` assembly and `dq_pre` copy.** `writer_...bw.cpp:49-51` writes `[dK_nope | dV]` in the same
  stripe order the forward reads `[k_nope | v]`; `dq_pre` is a straight copy of all of `dQ`.
* **Autograd wiring.** `ops/mla_qkv_assemble_op.cpp:43-49` *does* include `out_q` in the sync-node
  links (`add_backward_node_always([]{}, out_k, q_pre, kv_up, k_pe, out_q)`), which is the correct
  pattern — see S4.
* CB reserve/push/wait/pop counts balance on every pair; compile-time and runtime arg lists agree with
  all four kernels; `split_work_to_cores` core indexing matches the `row_wise=false` default; the
  end-of-batch tile jump `((H-1)*Ts + 1)*Th` is algebraically correct; neither op mutates its inputs.

---

## 5. `multi_head_utils` (`ops/multi_head_utils.cpp`)

### S4 — [MEDIUM, latent] `grouped_heads_creation` sync nodes omit `out_q`

This is a multi-output op: one grad lambda (attached to `out_q`) consumes the gradients of *all three*
outputs. Correctness therefore requires that everything that writes into `out_k`/`out_v` runs **before**
that lambda. The two sibling ops encode that with a link to `out_q`; `grouped_heads_creation` does not:

```cpp
// heads_creation, :54-57                       — has the out_q link
out_k->set_node(autograd::add_backward_node_always([]() {}, out_k, qkv, out_q));
out_v->set_node(autograd::add_backward_node_always([]() {}, out_v, qkv, out_q));

// mla_qkv_assemble_op.cpp:47-48                — has the out_q link
out_k->set_node(autograd::add_backward_node_always([]() {}, out_k, q_pre, kv_up, k_pe, out_q));

// grouped_heads_creation, :125-130             — comment says the same thing, link is MISSING
// this needs to be added to make sure that gradients for k and v are computed before we run backward for q
out_k->set_node(autograd::add_backward_node_always([]() {}, out_k, qs, kvs));
out_v->set_node(autograd::add_backward_node_always([]() {}, out_v, qs, kvs));
```

**Why the link matters.** `Graph::add_node` (`autograd/graph.cpp:30-57`) stores each node's inputs as
its edge list; `Tensor::backward` (`autograd/tensor.cpp:65-88`) does a DFS post-order and reverses it.
With `edges[N_k] = [qs_node, kvs_node]` there is no path from `N_k` to `N_q`, so nothing forces `N_q`
to be scheduled after `N_k`'s consumers.

**Concrete failing order.** Build `loss = mean(k) + mean(q)` (k listed first):
`edges[N_add] = [N_lk, N_lq]` ⟹ post-order `[N_k, N_lk, N_q, N_lq, N_add]` ⟹ execution order
`N_add, N_lq, N_q, N_lk, N_k`. `N_q` (the real grad function, `:109-120`) runs first and calls
`nlp_concat_heads(out_k->get_grad())` while `out_k`'s gradient is still the default-constructed,
uninitialized `ttnn::Tensor` — a crash or garbage. With the `out_q` link,
`edges[N_k] = [qs, kvs, N_q]` forces `N_q` to be pushed first in post-order and therefore last in
execution order, in every traversal.

**Is it firing today? No.** I enumerated every in-tree consumer. All of them list `q` first
(`ops::scaled_dot_product_attention(query, key, value, …)` ⟹
`get_links(query, key, value)` in that order, `autograd/graph_utils.hpp:88`), which makes the DFS
descend the q branch first and pushes `N_q` earliest in post-order. I traced this explicitly through
`modules/grouped_query_attention.cpp:42-50` (grouped_heads → rope → sdpa),
`ttml/models/qwen3/attention.py:103-128` (grouped_heads → qk-norm → rope → sdpa), and
`tests/python/test_custom_operations.py:891-908` (`mean(q)+mean(k)+mean(v)`) — all schedule correctly
by accident. So: a real defect and an inconsistency with two sibling ops, currently masked by call-site
argument ordering.

### S9 — [LOW, latent] multi-output backward assumes all three outputs are consumed

`heads_creation:38-40`, `grouped_heads_creation:110-112`, and `mla_qkv_assemble_op.cpp:37` all read
`out_k->get_grad()` / `out_v->get_grad()` unconditionally. `Tensor::get_grad` returns the raw `m_grad`
member (`autograd/tensor.cpp:143-145`), which is a default-constructed `ttnn::Tensor` if nothing ever
called `add_grad`. Passing that to `nlp_concat_heads` / `mla_qkv_assemble_bw` fails.

The GQA KV-cache path builds exactly such a graph: `k_heads`/`v_heads` are consumed only via
`.get_value()` (`modules/grouped_query_attention.cpp:83`), so their nodes are unreachable from the
loss. It is inference-only today, so no backward is run — but the pattern is one refactor away from
biting. A guard (`is_grad_initialized()` → `zeros_like`) would make it robust.

### 5.3 — What was verified clean

* **`heads_creation` layout convention.** With `input_tensor_kv = nullopt` and `kv_tied = false`,
  `nlp_create_qkv_heads` infers `head_dim = W / (H + 2H) = E/H`
  (`ttnn/.../nlp_create_qkv_heads/nlp_create_qkv_heads.cpp:48-50`), and the reader consumes the row as
  `[Q | K | V]` contiguous blocks (`reader_tm_tile_layout_nlp_create_qkv_heads.cpp:50-73`: `q_num_tiles`
  then `kv_num_tiles` then `kv_num_tiles`, sequential page ids). The backward's
  `concat({concat_heads(gq), concat_heads(gk), concat_heads(gv)}, dim=3)` (`:42-45`) is the exact
  adjoint. Same for `grouped_heads_creation` with the separate `kvs = [K | V]` tensor (`:114-119`).
* **`heads_fusion` backward is the exact adjoint of `nlp_concat_heads`.** Derived index-by-index:
  `transpose(g,-2,-1)` gives `t1[b,0,e,s] = g[b,0,s,e]`; the reshape to `(B,H,E/H,S)` maps
  `t2[b,h,d,s] = t1[b,0,h·(E/H)+d,s]`; the final transpose gives
  `t3[b,h,s,d] = g[b,0,s,h·(E/H)+d]`, which is exactly `dx[b,h,s,d]`. ✓ (`:73-82`)
* **Gradient accumulation** uses `add_grad` everywhere — no overwrite.
* **Branch pruning.** `add_backward_node` sets `requires_grad` before the `GradMode::DISABLED` check
  (`graph_utils.hpp:74-90`, `autograd/auto_context.cpp:50-55`); under `memory_efficient_runner`'s
  no-grad forward (`models/common/transformer_common.hpp:46-51`) all three ops return `nullopt` nodes
  and skip the sync nodes consistently. No issue.

### S-doc — [LOW] the `grouped_heads_creation` comment states wrong shapes

`ops/multi_head_utils.cpp:92-94` says `kvs shape is (B, 1, S, E*2)` and
`k, v shapes are (B, num_groups, S, E / num_groups)`. The actual layout, per
`modules/grouped_query_attention.cpp:21` (`concat_kv_dim = 2*G*(E/H)`), is
`kvs = [B,1,S, 2·G·(E/H)]` and `k/v = [B,G,S,E/H]`. The two coincide only when `G == H`. The Python
docstring at `tests/python/test_custom_operations.py:189-205` has it right.

---

## 6. Test coverage gaps (`tt-train/tests/`)

Ordered by how much risk they leave uncovered:

1. **Nothing tests `ttml::ops::scaled_dot_product_attention`'s autograd wrapper end to end.**
   `tests/ops/sdpa_{fw,bw}_op_test.cpp` call `ttml::metal::sdpa_fw`/`sdpa_bw` directly.
   `tests/utils/memory_utils_test.cpp:182` calls the wrapper forward-only for DRAM accounting. A test
   that builds `q/k/v → sdpa → loss → backward()` and compares against the composite would have caught
   S1 the moment the default flipped in #38664.
2. **No test anywhere uses `S_q != S_kv`.** `run_sdpa_test` (`tests/ops/sdpa_fw_op_test.cpp:474-…`)
   builds Q and K/V from the same `config.sequence_length`. This is the exact dimension S1 lives in.
3. **Every true-GQA backward test is disabled**: `sdpa_bw_op_test.cpp:742` (GroupedQueryAttention),
   `:759` (TinyLlama 32:4), `:805` (CausalMask_GQA), `:914` (DiffVDim_GQA_Causal). All enabled backward
   tests have `H == G`, so the `heads_per_group` accumulation in `sdpa_bw_kv_compute_kernel.cpp` is
   untested. (Also disabled: `:696`, `:786`, `:860`, `:878`, `:896`, `:949`.)
4. **`ttml::ops::mla_q_rope` has no test at all.** `tests/ops/mla_q_rope_op_test.cpp:125` and the
   benchmark exercise `ttml::metal::mla_q_rope` (forward only). The cheapest useful addition is the
   round-trip `mla_q_rope(mla_q_rope(x, c, s), c, −s) == x`, which validates the whole backward in one
   line. Currently the wrapper is covered only indirectly by
   `tests/python/test_deepseek_mla_sdpa.py`.
5. **`mla_qkv_assemble` never runs more than one block per core.** `num_blocks = B·Ts` is 2/4/4/3 for
   the four cases at `tests/ops/mla_qkv_assemble_op_test.cpp:193-196`, so the sequence-advance and
   end-of-batch-jump branches in `writer_...fw.cpp:86-100` and `reader_...bw.cpp:64-72` never execute
   past loop entry. The only thing that reaches them is
   `tests/benchmark/mla_qkv_assemble_benchmark.cpp`, which has **no correctness assertions**.
   Similarly `mla_q_rope`'s remainder-core branch is never exercised (max `B·Ts` = 8).
6. **`Tr >= 3` is untested** for both MLA ops — exactly where S2 lives.
7. **No C++ gradient test for `heads_creation` or `heads_fusion`.** Only `grouped_heads_creation` has a
   backward comparison, and only in Python
   (`tests/python/test_custom_operations.py:861-931`), which happens to schedule in the safe order and
   so cannot expose S4. A test with `loss = mean(k) + mean(q)` (k first) would.
8. **No mask other than a causal `tril`** is ever passed as `Arbitrary`, so neither a `(B,1,S,S)` mask
   nor a fully-masked query row is covered.
9. **No non-tile-multiple logical shapes** anywhere — which is what makes the S5 tautologies invisible.
10. **`scaled_sigmoid_dot_product_attention` has no test and no caller.**

---

## Other Potential Issues (unproven or not reachable from current code)

These are real code observations I could not tie to a reproducing configuration, or that need hardware
to settle. Listed so they are not lost, but explicitly *not* headline claims.

* **fw/bw disagree on a fully-masked query row.** `sdpa_fw` transforms masked entries with
  `custom_inf = 1e9F` (`sdpa_fw_program_factory.cpp:303`) while both backward factories use
  `hal::get_inf()` ≈ 1.7014e38 (`sdpa_bw_q_program_factory.cpp:279`,
  `sdpa_bw_kv_program_factory.cpp:267`). For a row where *every* entry is masked, fw gets
  `row_max = -1e9`, `exp(0) = 1` for all columns ⟹ uniform `P = 1/S` and `O = mean(V)`, whereas bw gets
  `P = exp(-1.7e38 - lse) = 0` ⟹ no gradient. Such rows are produced by the tile-padded decode masks
  (`llama_inference.cpp:37-43` leaves rows `i >= query_seq_len` all zero), but that path already aborts
  via S1, and training masks (`np.tril`) always keep the diagonal. Unreached today.
* **Wormhole: bf16-rounded softmax scale in fw vs fp32 scale in the exported LSE and in bw.**
  `metal/common/sdpa_compute_utils_common.hpp:104-110` pre-multiplies by a bfloat16 scale on Wormhole,
  while `compute_and_pack_lse` (`sdpa_compute_utils.hpp:463`) and the backward
  (`sdpa_bw_compute_utils.hpp:107-129`) use the fp32 scale. Exact when `1/sqrt(D)` is a power of two
  (`D ∈ {16,64,256}`), ~0.1–0.4 % on `P` otherwise (`D ∈ {32,128,512}` — 128 is the Qwen3 head dim).
  The host comment at `sdpa_fw_program_factory.cpp:296-301` acknowledges the gap. Would need hardware
  to quantify the training impact.
* **`rope` under context parallelism with `token_position != 0`.** `build_rope_params:267-283` shards
  the caches on dim 2 and sets `sequence_length = local_seq_len`, so a *global* `token_position` would
  index into a *local* shard. Not exercised (CP is training-only; the CP branch in
  `modules/distributed/grouped_query_attention.cpp:106-118` routes to `ring_attention_sdpa` and never
  passes a token position).
* **`compute_program_hash` omits memory config** in `mla_q_rope_device_operation.cpp:127-131`,
  `mla_qkv_assemble_fw_device_operation.cpp:159-167` and the bw twin, while `TensorAccessorArgs` are
  compile-time. Two calls with identical shapes but different buffer types would reuse a stale program.
  This is a repo-wide ttml convention, not specific to these ops.
* **`sdpa_fw` balanced-mode core-set ordering.** `sdpa_fw_program_factory.cpp:337` builds the core set
  with `row_wise=true` while `assign_per_core_runtime_args_balanced` enumerates
  `{i / num_cores_y, i % num_cores_y}` (`:217`, column-major). Currently harmless only because the
  balanced branch requires a full rectangle (`:322-323`). Both backward factories pass `row_wise=false`.
* **`mla_qkv_assemble_bw` kernel hoists `copy_tile_init` above an in-loop `add_binary_tile_init`**
  (`..._bw_kernel.cpp:42-48`), unlike every other ttml kernel
  (`frobenius_normalize_compute.cpp:72-78`, `rmsnorm_bw_kernel.cpp:100-108`). `add_binary_tile_init`
  only programs SFPU state, so this is probably benign, and `Tr = 2` is tested — but it deviates from
  the repo's safe pattern.
* **`mla_q_rope` `cb_nope` L1 growth is unbounded.** `nope_cb_num_tiles = 2·min(dst_batch_heads,H)·round_up(Tn,4)`
  (`mla_q_rope_program_factory.cpp:179-185`) with no upper bound on `qk_nope_dim` in validate. At
  `qk_nope_dim = 1120, qk_rope_dim = 32, H >= 4` that is 288 tiles ≈ 576 KiB for one CB. The factory's
  own budget comment (`:16-26`, "total worst 105 tiles ~210 KiB", "`Tr <= 8`") is stale on both counts.
* **`mla_qkv_assemble` comments claim memory-config equality is validated** (fw `:138-139`,
  bw `:135-136`); only `INTERLEAVED` is checked. CB `data_format` is derived from a single tensor
  (fw `:189` kv_up, bw `:193` dQ) — safe today only because all three inputs are gated to BFLOAT16.
* **`group_shared_matmul` materialises the broadcast.** `ttnn::repeat(kv, {1, H/G, 1, 1})`
  (`ops/scaled_dot_product_attention.cpp:64`) allocates a full `[B·G, H/G, S, E]` copy. For
  `B=16, H=32, G=8, S=1024, E=64` that is ~512 MB per call. A memory/perf issue in the composite path,
  not a correctness one — but S1's fix would route decode traffic through it.
* **`ttnn::slice` upper-bound behaviour.** On the unsigned path, `ends` is used verbatim
  (`slice.cpp:225-227`) and the only check is `ends >= begins` (`:344-348`). Whether an over-long end
  throws in `ttnn::prim::slice` or silently produces a short/garbage tensor was not established; the
  latter would turn S8 into a silent zero-fill via `rotary_seq_len_t = min(...)`
  (`rotary_embedding_llama_multi_core_program_factory.cpp:52`, *"Tiles beyond rotary_Ht will be
  zero-filled in the output"*).
