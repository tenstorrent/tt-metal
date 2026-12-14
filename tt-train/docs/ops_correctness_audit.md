# tt-train operations correctness audit

**Date:** 2026-09-07 · **Repo:** `/Users/jmalone/work/tt-metal`, branch `jmalone/async-rl` @ `4f221dfb62d`
**Scope:** all 29 host autograd operations under `tt-train/sources/ttml/ops/` (including
`ops/distributed/`) and all 27 custom TT-Metal device operations under
`tt-train/sources/ttml/metal/ops/` — 56 operations total.

**Method.** Static inspection only; no hardware was used and nothing was built or executed.
Nine isolated AutoDebug investigations (Tenstorrent AutoDebug plugin, `xhigh` effort, each with
its own subagent fan-out) audited a disjoint partition of the op set. Every op was checked for:

* forward math against the standard reference definition;
* the backward gradient formula against the analytic derivative of that forward, including
  bias/scale/shift parameters and accumulate-vs-overwrite semantics;
* shape / dtype / layout / memory-config assumptions, padding, and validation, at
  non-tile-multiple and non-power-of-two sizes;
* tensor lifetime inside autograd node lambdas (captures, deallocation, in-place clobber);
* for device ops: CB sizing and page counts, host↔kernel compile-time/runtime arg agreement,
  per-core work partitioning and remainder cores, tile/face coordinate and index-unit contracts,
  boundary iterations, semaphore and reader/writer handshakes, and
  `fp32_dest_acc` / math fidelity / accumulation dtype;
* test coverage under `tt-train/tests/`.

**No code was changed.** This document and the raw reports under `ops_audit_reports/` are the
only artifacts.

**Confidence markers used throughout:**

| Marker | Meaning |
|---|---|
| **[V]** | Re-verified directly against the source in the calling session, independent of the AutoDebug child. |
| **[VV]** | Additionally found independently by two AutoDebug partitions that did not share context. |
| **[R]** | Reported by one AutoDebug partition with `file:line` evidence; not independently re-read here. |
| **[HW]** | Mechanism proven from code, but the magnitude or the link to an observed symptom needs a device run. |

Detailed per-partition reports (each 40–100 KB, with full derivations, refuted hypotheses, and
suggested regression cases) are in `ops_audit_reports/01..09`.

---

## 1. Executive summary

**No defect was found that makes a default-configured tt-train training run numerically wrong.**
Every shipped config avoids the trigger conditions of the high-severity findings — but in most
cases by accident of an unrelated layer, not by a contract the op enforces.

Two findings are unambiguously wrong-answer bugs on paths that exist and are used or tested today:

1. **`ring_attention_sdpa` backward is mathematically wrong** for any `ring_size ≥ 2`. **[V][VV]**
2. **`k_split_gram_matmul` combines K-split partials against the wrong sub-block** for `M ≳ 4160`. **[R]**

The rest fall into four recurring classes, which is the more useful way to read this audit:

| Class | Count | What it looks like |
|---|---|---|
| **A. Wrong math / wrong values** | 6 | Ring SDPA backward; k_split_gram partner mapping; composite LayerNorm variance; `unbroadcast_grad` empty-dim reduce; `matmul_backward` under `transpose_a`; `frobenius_normalize` reduction axes |
| **B. Raw `Tensor::reshape` / padded-vs-logical extent confusion** | 5 | `swiglu` `flatten_leading`; `softmax_backward` `num_rows`; `ops::reshape` volume; `k_split_gram` K-parity; `matmul_backward` grad view |
| **C. Missing validation → silent OOB DRAM/L1 access instead of a clean error** | 14 | `moe_ungroup` unbounded `plan`; norm `gamma`/`beta` width; `silu_bw` shapes; `preallocated_*` shapes; `local_V`; `moe_group` duplicate expert ids; ring-SDPA validation bypass; … |
| **D. Vacuous or tautological guards, and vacuous tests** | 9 | `padded_shape()` used in `S % 32` checks; `variable_matmul` K check; `silu_bw` test tolerance ≥ signal; ring-SDPA suite aborting before any kernel |

Cross-cutting mechanisms worth naming, because each one produced multiple independent findings:

* **`Tensor::reshape` (a raw metadata view) vs `ttnn::reshape` (guarded).** `Tensor::reshape` →
  `view_device` has no volume check and no tile-padding check for interleaved TILE tensors. Three
  separate ops reach for it. Class B.
* **`padded_shape()` inside a `% 32` alignment assertion** is a tautology — the padded extent is
  tile-aligned by construction. Four ops ship such a guard, so their advertised alignment
  requirement is unenforced. Class D.
* **`compute_program_hash` overrides that omit memory config / buffer type** while
  `TensorAccessorArgs` bakes `IsDram` into compile-time args. Nine ops. Latent today because every
  tt-train caller uses DRAM.
* **Fused-vs-composite variants that are not numerically or dtype-interchangeable**, despite a
  toggle that implies they are (LayerNorm variance form; PolyNorm gradient dtype; SDPA mask
  default).
* **`pack_two_bfloat16_to_uint32` truncates instead of rounding**, giving every reduction scaler
  `1/C` a one-sided −0.39 % error for non-power-of-two `C`.

---

## 2. Findings ranked by severity

| # | Severity | Operation | Finding | Conf. |
|---|---|---|---|---|
| 1 | **Critical** | `ring_attention_sdpa` | Backward passes **per-chunk** `O_j`/`lse_j` to `ring_sdpa_bw`, so the softmax-backward `D` term is local. `dQ`/`dK` systematically wrong (~50 % rel.) for every `ring_size ≥ 2`; `dV` and the forward are exact | [V][VV] |
| 2 | **Critical** | `k_split_gram_matmul` | Reduction partner mapping transposes grid coords; K-split partials reduced against the wrong sub-block when `Mpc > M_block`. ~Half of every off-diagonal block of `G = X·Xᵀ` wrong for `M ≳ 4160` | [R] |
| 3 | **High** | `layernorm_op::composite_layernorm` | `Var = E[x²] − E[x]²` (one-pass) computed in **bf16** → catastrophic cancellation; a hand-checked 32-lane input yields `Var = −64` → `rsqrt` → **NaN** | [V] |
| 4 | **High** | `softmax_backward` (host + device) | `num_rows = (physical_volume / logical_H / logical_W) × floor(logical_H / 32)` mixes padded and logical extents → skipped rows, or OOB DRAM read **and** write | [V][VV] |
| 5 | **High** | `swiglu_op` (+ `moe_ffn_swiglu`) | `flatten_leading` uses raw `Tensor::reshape`; for `S % 32 ≠ 0` **and** `B·N > 1` the weight gradients drop the last `S mod 32` rows of every batch after the first and ingest nonzero pad rows | [V][VV] |
| 6 | **High** | `variable_matmul` | `write_block_sync_granular` pops the output CB slot **before** flushing the row's async writes (WAR on the CB source). Upstream `minimal_matmul` fixed exactly this in `c64e86282a9` (#50363) — not carried over. Live MoE FFN path | [V] |
| 7 | **High** | `scaled_dot_product_attention` | GQA KV-cache decode calls the fused kernel with `S_q ≠ S_kv` and a non-square mask, which `sdpa_fw` hard-rejects. Generation aborts once total tokens exceed 32 | [V] |
| 8 | **High** | `polynorm_op` / `polynorm_bw` | Fused backward returns **FLOAT32** `dL_dw`/`dL_db` (composite returns bf16); `add_grad` checks only shape, so the fp32 grad reaches the optimizer, which requires bf16 | [V][VV] |
| 9 | **High** | `ring_sdpa_fw` / `ring_sdpa_bw` | All 9 `GalaxyRingSDPATest` cases pass a non-null mask into `ring_attention_sdpa`, which `TT_FATAL`s on exactly that. **The ring path has never had a passing end-to-end numeric test** | [V][VV] |
| 10 | **High** | `binary_ops` | `unbroadcast_grad` can pass an **empty** dim list to `moreh_sum`, which means "reduce ALL dims" → a gradient silently collapses to a scalar | [V] |
| 11 | **High (latent)** | `mla_q_rope` (device) | Variable-size group reserves drift the `cb_q_pe`/`cb_rotated_in` FIFO pointers when `n_heads % dst_batch_heads ≠ 0`; the next full-group access runs past `fifo_limit` → OOB L1 read *and* write | [R] |
| 12 | **High (latent)** | `mla_qkv_assemble_bw` | DST guard is `Tr + 1 ≤ 8`, but fp32-dest + half-sync DEST holds **4** tiles. `qk_rope_dim ≥ 128` writes an out-of-range dest register index → silently corrupt `dk_pe` | [V][VV] |
| 13 | **High (latent)** | `layernorm_fw` | The compute kernel configures unpacker data formats **once**, for the matmul-reduce phase only; its three eltwise/broadcast phases inherit that configuration. Correct today only because all 13 CBs are bf16. Concrete candidate root cause for the undiagnosed nanogpt divergence recorded in revert `be7e3e2584e` (loss 2.5 → 10) | [R][HW] |
| 14 | **High** | `k_split_gram_matmul` | K-parity validated on the **logical** shape (floor-div) while the program is built from the **padded** shape (ceil-div) → deterministic deadlock for `K % 32 ≠ 0` with even `floor(K/32)` | [R] |
| 15 | **High** | `k_split_gram_matmul` | Multicast sender resets its model of receivers' CB write pointers every pass; receivers do not → desync from pass 2 for odd `K_num_blocks` (unconditional at `K_tiles == 2`) | [R] |
| 16 | **High** | `k_split_gram_matmul` | Reduce-partial destination is the sender's *frozen* CB base, and several CB capacities are not integer multiples of their push granularity → CB pointer walks past `fifo_limit` when `Mpc % M_block ≠ 0` | [R] |
| 17 | **High** | `variable_matmul` | `compute_program_hash` omits every value reaching a `TensorAccessorArgs` compile-time arg (buffer type, page size) and omits the offsets tensor entirely → wrong values on a cache hit if `num_experts` or buffer type varies in one process. Regression vs the `minimal_matmul` ancestor | [R] |
| 18 | **High** | `distributed/losses` | `select_target_logit` / `subtract_at_target` readers override the target buffer's DRAM page stride with the *unaligned* logical row size → corrupt target reads when `batch > DRAM banks` and `S % 8 ≠ 0` | [R] |
| 19 | **High** | `distributed/losses` | `ttnn::max(logits, 3)` **mutates the caller's logits in place** (TTNN reduce pre-fills tile padding). With `S % 32 ≠ 0` the backward's logits gradient becomes NaN in the padded rows | [R][HW] |
| 20 | **High** | `softmax_backward` (device) | Row-reduction intermediates (`partial`, `sum_reduce`) are BF16 for BF16 activations, discarding the FP32 DST accumulation the forward deliberately keeps. Already failing — tracked as #41944, `max_abs_diff = 0.72` | [R] |
| 21 | Med-High | `moe_ungroup_op` | Validates every shape *relative to* `t_cap`/`h`/`e_local` but never checks `d·b·s` against the index range `plan` contains; the writer dereferences `plan` unbounded → OOB DRAM read **and write** | [R] |
| 22 | Med-High | `layernorm_fw`, `rmsnorm_fw` | Neither fused forward validates that `gamma`/`beta`'s `C` matches the input's `C`; readers fetch `Wt` gamma pages derived from the **input** width → neighbouring DRAM consumed as gain/shift. For LayerNorm nothing catches it in either direction | [R] |
| 23 | Med-High | `distributed/comm_ops::ring_shift` | The `ring_size <= 1` early-return is dead code — the even-size `TT_FATAL` fires first, so any axis of size 1 aborts instead of no-op'ing. Compounded by `nullopt` selecting axis **0** while the header documents axis **1** | [R] |
| 24 | Medium | `embedding_op` | No vocab-alignment guard, and `ttnn::embedding_bw` leaves the last partial tile-row of the weight gradient **un-zeroed**. Guarded in the C++ module and in Python `VocabParallelEmbedding`; **not** in Python `Embedding` | [R] |
| 25 | Medium | `matmul_op` | `matmul_backward` reshapes `out_grad` using a row count derived from `a`; wrong whenever `transpose_a = true` and `K ≠ M`. Only test uses 2×2 (`K == M`) | [R] |
| 26 | Medium | `ops::reshape` | No volume validation, and `ttnn::reshape` has two view doors that fire *before* its volume check → silent over-sized tensor aliasing a smaller allocation | [R] |
| 27 | Medium | `polynorm_op` | Fused **backward** has no `C % 32` guard although the fused forward rejects it, and the BW kernel has no tail masking → `composite-fwd + fused-bwd` (a first-class benchmark mode) silently corrupts `dL_db`, `dL_dw`, `dL_dx` | [V] |
| 28 | Medium | `moe_ffn_swiglu_op` | Only `w_gate[0]`'s inner dim is validated; `variable_matmul` accepts `K_w ≤ K_in` and silently truncates the reduction → wrong forward and gradients with **no error** | [R] |
| 29 | Medium | `ring_sdpa_fw`/`_bw` | The ring ops call `SDPA*ProgramFactory::create()` directly; their own validate checks only "on a device" + ring bounds. **All dtype/layout/rank/tile-alignment/head-divisibility validation is bypassed** — a non-tile-multiple `S_local` turns zero-pad K/V rows into real attention keys | [R] |
| 30 | Medium | `unary_ops` | `dim = -1` **hard-fails** in both `log_softmax` variants: `ttnn::max` normalizes negative dims, `moreh_sum`/`moreh_softmax` do not. Two reductions inside one function disagree on the dim convention | [R] |
| 31 | Medium | `distributed/comm_ops::all_reduce` | The **default** `noop_backward = false` all-reduces the incoming grad; composed with `scatter` in `RowParallelLinear(input_is_parallel=false)` this yields gradients `tp_size×` too large. The existing test compensates for it rather than fixing it | [R] |
| 32 | Medium | `pipeline_parallel_comm_ops` | No cross-rank size/dtype agreement check anywhere; on the MPI path an under-length send **silently succeeds**, leaving uninitialized DRAM in the tail. Zero test coverage | [R] |
| 33 | Medium | `frobenius_normalize` | Reduces over the **whole tensor** while both in-tree statements of intent (benchmark reference, `newton_schulz_op`) reduce per-matrix over `{-2,-1}`; nothing rejects `N·C > 1` | [R] |
| 34 | Medium | `silu_bw` | Neither `dL_dout`'s shape nor `preallocated_da`'s shape is validated against the input; all geometry comes from the input alone → OOB reads/writes. Sibling `swiglu_elemwise_bw` validates both | [R] |
| 35 | Medium | `moe_group` | `local_expert_ids` uniqueness is never validated; duplicates blow past the `T_cap` bound into OOB DRAM writes (and double a token's contribution both directions) | [R] |
| 36 | Medium | `layernorm_op::layernorm_moreh` | **Throws on every call** — passes rank-4 `[B,N,S,1]` stats where `moreh_layer_norm` now requires rank-3 `[B,N,S]` (validation added downstream in #46068). Also the only op in scope that omits `gamma`/`beta` from its autograd links. Dead code; recommend deletion | [R] |
| 37 | Medium | `multi_head_utils` | `grouped_heads_creation` omits `out_q` from its sync-node links, so the ordering its own comment promises is not enforced | [R] |
| 38 | Medium | `sampling_op` | A mismatched/out-of-range `seed_axes` silently degrades to **identical noise on every device** (`log_debug` only) — a live GRPO duplicate-completion risk on caller error | [R] |
| 39 | Medium | `swiglu_op`, `moe_ffn_swiglu_op`, `ring_attention_sdpa` | Grad lambdas are not re-runnable (moved-from / deallocated / in-place-clobbered captures; the ring closure is `mutable` and mutates `k_current`). `retain_graph=true` is a first-class API; no in-tree caller passes it | [R] |
| 40 | Medium | `moe_ungroup`, `variable_matmul`, `frobenius_normalize`, +6 | `compute_program_hash` overrides drop memory configs / buffer type / whole input tensors while `IsDram` is a compile-time arg | [R] |
| 41 | Med-Low | `mla_q_rope`, `mla_qkv_assemble_fw`/`_bw`, `moe_ungroup` | Extent validation uses `padded_shape()`, making every `S % 32` / `offsets % 32` guard **vacuous** and admitting short logical widths | [V] |
| 42 | Med-Low | `softmax` (device) | Streaming (non-L1) path never masks the vocab-padding lanes of the *output*; the L1 path does. Output padding holds `exp(x_pad − max)/Σ` or NaN instead of 0 | [R] |
| 43 | Med-Low | `cross_entropy_fw` | The loss tensor's 31 padded columns are written as `−inf` (from `log(0)`) plus uninitialised L1. Wrong bytes every call; every in-tree consumer masks, so no wrong user-visible result today | [R] |
| 44 | Med-Low | all four norm kernels | `1/C` is packed to bf16 by **truncation** → a one-sided **−0.39 %** scaler error for every non-power-of-two `C` (384, 768, 1536, 3072, 5120). ttnn's own `moreh_mean` rounds, so fused and composite are systematically offset | [R] |
| 45 | Med-Low | `frobenius_normalize` | `cb_norm` has two producers and two consumers on the origin core — a documented tt-metal contract violation with a concrete (narrow) deadlock window | [R] |
| 46 | Med-Low | `variable_matmul` | `dst_full_sync_en` is consumed by DST-capacity validation but never applied to the compute kernel, so validation credits twice the DST the kernel has | [R] |
| 47 | Low | `rope_op` | `build_rope_params` never assigns `.theta`; the struct field silently disagrees with the caches it ships with. `token_position + seq_len` is never bounded against `params.sequence_length` before slicing | [R] |
| 48 | Low | `cross_entropy_bw`, `subtract_at_target` | `float_to_bfloat16()` truncates instead of round-to-nearest-even on the target-element read-modify-write → a systematic ≤1 ULP bias on every target-position gradient | [R] |
| 49 | Low | `profiler_no_op` | The reader never reads its input; the returned tensor is filled with the loop index reinterpreted as bfloat16. The only caller discards it, but the test comment claims the opposite | [R] |
| 50 | Low | `dropout_op` | `use_per_device_seed` C++ and Python defaults disagree; RNG is reset per core so the mask repeats across cores (tt-metal #38149); `probability == 1.0F` unhandled and unvalidated | [R] |

---

## 3. Per-operation results — host autograd ops (`sources/ttml/ops/`)

### 3.1 `unary_ops.cpp` — `relu`, `gelu`, `silu`, `log_softmax`, `log_softmax_moreh`, `mean`, `broadcast_batch`, `exp`, `clip`

* **#30 [R] `dim = -1` hard-fails in both `log_softmax` variants.** `unary_ops.cpp:74` →
  `ttnn_fixed/trivial_ttnn_ops.cpp:51` calls `ttnn::max(t, dim, keepdim)`, which normalizes
  negative dims (`reduction_common.cpp:56`). Four lines later `trivial_ttnn_ops.cpp:55` calls
  `sum_over_dim` → `ttnn::moreh_sum`, whose `get_dim` has no negative-dim branch and whose
  validator is `TT_FATAL(dim >= 0 && dim <= MAX_NUM_DIMENSIONS)`. Two reductions inside one
  function disagree on the dim convention. Loud, Python-reachable, and `-1` is the idiomatic call.
* **[R] `broadcast_batch` silently produces batch `input_batch × new_batch_dim`** when
  `shape[0] > 1` (`unary_ops.cpp:143` → `repeat`), then throws in backward.
* **[R] `ops::mean` is rank-4-only** (`unary_ops.cpp:115`); latent, medium-low.
* **Verified clean:** `relu`/`gelu`/`silu`/`exp`/`clip` forward and backward formulas against the
  analytic derivatives, including the `clip` boundary convention; `log_softmax`'s
  max-subtraction stabilization; gradient accumulation via `add_grad`; lambda captures.

### 3.2 `binary_ops.cpp` — `operator+` (×3), `operator-`, `operator*` (×2), `operator/`, `min`, `max`

* **#10 [V] `unbroadcast_grad` can reduce over ALL dims.** `binary_ops.cpp:61-76`: the
  `broadcast_dims` vector is filled only where `input_dim != grad_dim`, but `was_broadcasted`
  (`:32-44`) returns `true` **whenever the ranks differ**, even if every aligned dim matches.
  In that case `broadcast_dims` is empty, and `ttnn::moreh_sum` with an empty dim list means
  "reduce all dims" (`moreh_helper_functions.cpp:466`) → the gradient silently collapses to a
  scalar and is then reshaped back to the input shape. I confirmed both halves of this
  (the empty-list path and the rank-only `true`) in the source. Python-reachable; no in-tree C++
  trigger.
* **[R] Secondary defects** at `binary_ops.cpp:242` and interaction with `add_grad`'s
  shape-only check (`tensor.cpp:43`).
* **Verified clean:** all nine forward/backward pairs, including the `div` quotient rule and the
  `min`/`max` subgradient tie handling; accumulation semantics.

### 3.3 `matmul_op.cpp`

* **#25 [R] `matmul_backward` is wrong whenever `transpose_a = true` and `K ≠ M`.**
  `ttnn_fixed/matmuls.cpp:41` reshapes `out_grad` using a row count derived from `a`, which is
  the contraction dim rather than the output row dim under `transpose_a`. Python-reachable; the
  only test uses 2×2 where `K == M`, so it cannot fail.
* **[R] Batched `b` is unsupported and unvalidated** (`matmuls.cpp:54`); loud failure.
* **Verified clean:** `dA = dC·Bᵀ`, `dB = Aᵀ·dC` for all four transpose combinations except the
  case above; accumulation.

### 3.4 `linear_op.cpp`

* **#[R] The tile-alignment guard that routed non-tile-multiple `S` to the padding-aware moreh
  backward was deleted** (`linear_op.cpp:110`); dead locals are its residue and there is no test.
  Correct today only via undocumented TTNN internals — a latent-correctness regression, not a
  demonstrable wrong value.
* **Verified clean:** forward `xWᵀ + b`; `dx`, `dW`, `db` formulas; bias-broadcast reduction axes;
  the `[1,1,out,in]` weight convention against `modules/linear_module.cpp:20`.

### 3.5 `embedding_op.cpp`

* **#24 [R] No vocab-alignment guard, and `ttnn::embedding_bw` leaves the last partial tile-row
  of the weight gradient un-zeroed.** With a real vocab like 50257 (`% 32 ≠ 0`) the tail rows of
  `dW` hold stale values. Guarded in the C++ module (`modules/embedding_module.cpp:24`) and in
  Python `VocabParallelEmbedding`; **not** guarded in Python `Embedding`
  (`sources/ttml/ttml/modules/embedding.py:71`), which is reachable today.
* **Verified clean:** the gather forward; the scatter-add backward's index handling; UINT32
  ROW_MAJOR index contract.

### 3.6 `dropout_op.cpp`

* **#50 [R]** `use_per_device_seed` C++ default (`dropout_op.hpp:10`) and Python default
  (`nb_ops.cpp:177`) disagree; the tt-metal dropout RNG is reset per core
  (`dropout_program_factory.cpp:217`) so the **mask repeats across cores** (tt-metal #38149);
  `probability == 1.0F` is neither handled nor validated (`dropout_op.cpp:24`).
* **Verified clean:** forward/backward mask agreement in the normal path (the mask is a pure
  function of `(seed, tile index, position)`, and the per-core split depends only on
  `physical_volume` and the grid, which are equal for `out` and `dL_dout`); `1/(1-p)` scaling
  applied once.

### 3.7 `reshape_op.cpp`

* **#26 [R] No volume validation.** `reshape_op.cpp:13` calls `ttnn::reshape` with an unchecked
  target shape, and `ttnn::reshape` has two *view* doors (`reshape.cpp:612`) that fire **before**
  its volume check → a silent over-sized tensor aliasing a smaller allocation.
  One assertion here would also convert the `binary_ops` and `matmul_op` grad-view paths into
  clean errors.
* **Verified clean:** the backward (reshape back to the input shape) and accumulation.

### 3.8 `losses.cpp` — `mse_loss`, `cross_entropy_loss`, `nll_loss`

* **`mse_loss` — no issues found.** Forward, `2(y−ŷ)/n` backward, and reduction mode all verified.
* **`cross_entropy_loss`** — no wrong-value bug. **[R]** But the `grad` contract documented for
  `metal::cross_entropy_bw` (`cross_entropy_bw.hpp:16`) is **wrong**, and the live production
  `Reduction::NONE` + `loss_mask` path has **zero** tests.
* **`nll_loss`** — **[R]** effectively broken dead code: it demands TILE + INT32 targets while
  tt-train produces ROW_MAJOR + UINT32; `prediction` is reshaped but `target` is not; there is no
  validation at all. Exported to Python.

### 3.9 `rand_op.cpp`, `randn_op.cpp`

* **No issues found** in either. Both verified against the tt-metal RNG contract.
* **[R] Notes:** `randn_op`'s `seed_gap` comment rests on a false model of the LFSR (misleading,
  not incorrect); the real, already-documented limitation is LFSR entropy reuse, which degrades
  higher moments.

### 3.10 `sampling_op.cpp`

* **#38 [R] A mismatched or out-of-range `seed_axes` silently degrades to identical noise on
  every device** — `ttnn_fixed/trivial_ttnn_ops.cpp:150` logs at `log_debug` and continues. In a
  GRPO rollout this produces duplicate completions across devices with no diagnostic.
* **[R]** Negative temperature silently becomes greedy; `sample_op` runs with grad enabled in one
  example (`sampling_op.cpp:29`).
* **Verified clean:** the top-k/top-p filtering order, the temperature division, and the
  Gumbel/uniform draw.

### 3.11 `softmax_backward_op.cpp`

Wraps the `softmax_backward` device op; see §4.6. The host wrapper itself is clean, and the math
`dL/dx = y ⊙ (dy − Σ_j dy_j y_j)` is correct.

### 3.12 `newton_schulz_op.cpp`

* **No issues found.** Iteration coefficients, the `frobenius_normalize` pre-scaling, and the
  transpose-symmetry handling all verified end to end. Note the reduction-axis mismatch with
  `frobenius_normalize` (#33) is on the *device op* side, and `newton_schulz` is the caller whose
  intent (`{-2,-1}`) the device op does not implement.

### 3.13 `layernorm_op.cpp` — `layernorm` (fused), `composite_layernorm`, `layernorm_moreh`

* **#3 [V] `composite_layernorm` uses the unstable one-pass variance in bf16.**
  `layernorm_op.cpp:123-147`: `mean` and `mean_squared` are allocated with
  `tensor->get_value().dtype()`, which is **always BFLOAT16** (`get_value()` defaults to
  `PreferredPrecision::HALF`), and `variance = mean_squared − square(mean)`. The `precise()`
  compute config makes the *accumulation* fp32, but both operands are rounded to bf16 **before**
  the subtraction, which is exactly where the cancellation happens. Relative error in the
  variance is `≈ 3r²/256` with `r = |mean|/std`: ~1 % at `r=1`, ~10 % at `r=3`, and ≥100 % at
  `r ≥ 9.2`, where the variance can round to zero or go negative. There is no `abs`/`clamp`
  before the `rsqrt` at `:147`. The report's hand-worked 32-lane example (15 lanes `100.0`, 17
  lanes `100.5`) gives `variance = −64 → rsqrt → NaN`, which then propagates through `dx`,
  `dgamma`, `dbeta` (the backward reuses the captured `rstd`) into the optimizer state.
  The fused kernel uses the stable two-pass form, so the `use_composite_layernorm` toggle
  silently changes numerics. The existing test draws `uniform(-1,1)` → `r ≈ 0`, so it cannot see
  this; and the one assertion that *would* fail (`var ≈ 1`) is only ever run on zero-mean input.
  Every shipped config sets `use_composite_layernorm: false`, so this is an opt-in path.
* **#13 [R][HW] The fused forward configures unpacker data formats exactly once.** Only two
  format-configuration points exist, both before the row loop
  (`layernorm_fw_kernel.cpp:506,508`), and they are tuned for the matmul-reduce; the three
  eltwise/broadcast phases in `compute_output()` inherit that configuration. The **backward**
  kernel does the opposite — `reconfig_data_format` at 18 sites, one before every phase, with the
  contract spelled out in a comment. Latent because all 13 forward CBs are `Float16_b`. This
  predicts the documented, still-unexplained divergence in revert `be7e3e2584e` ("End-to-end
  nanogpt training diverges (loss 2.5 -> 10) with the fp32 stats-CB format while every unit suite
  stays green"): promoting `cb_sum`/`cb_variance_sum` to Float32 makes the single `reconfig` set
  `SrcB = Float32` for the whole kernel, so `compute_output()` then unpacks bf16 data through an
  fp32 SrcB descriptor. Any attempt to raise the forward's stats precision must add per-phase
  `reconfig_data_format` calls first.
* **#22 [R] Neither fused forward validates `gamma`/`beta` width** — see §4.3.
* **#36 [R] `layernorm_moreh` throws on every call** (rank-4 vs rank-3 stats,
  `layernorm_op.cpp:32-47`) and **omits `gamma`/`beta` from its autograd links** (`:79`), so
  applied to a frozen input it creates no node at all and both parameters receive zero gradient.
  Zero callers, zero tests, not bound to Python — recommend deleting it.
* **[R] Perf:** `layernorm_op.cpp:89-93` allocates `mean` and `rstd` that `metal::layernorm_fw`
  never takes — pure DRAM churn twice per call. Epsilon is hardcoded `1e-6` (torch/GPT-2 use
  `1e-5`) and not exposed; `LayerNormLayer` has no `has_bias` flag, so the C++ GPT-2 path cannot
  express the `bias=False` variant the Python model supports.
* **Verified clean:** the fused forward math (two-pass variance, eps inside the sqrt, biased
  variance, last-dim-only reduction); `1/C` uses the **logical** `C` with `mask_w` tail masking;
  `composite_layernorm`'s backward formula
  `dx = (dnorm − mean(dnorm) − norm·mean(dnorm·norm))·rstd`; the `beta_val` temporary's lifetime
  (extended, not dangling); all grad-lambda captures.

### 3.14 `rmsnorm_op.cpp` — `rmsnorm` (fused), `rmsnorm_composite`

* **#22 [R] The fused forward performs no shape checks at all**
  (`rmsnorm_fw_device_operation.cpp:14-60` checks only storage/layout/dtype/memory), and the only
  forward-side shape check in the host op (`rmsnorm_op.cpp:36`, `:79`) is a bare `assert` —
  under `-DNDEBUG` the expression is not even evaluated. The mismatch surfaces at the first
  `backward()` (`rmsnorm_bw` does validate), so **inference-only use is silently incorrect**.
* **#44 [R]** `1/C` truncation bias (see §5.5).
* **[R][HW] Precision asymmetry:** the forward computes `mean(x²)` with `reduce_tile`, which this
  repo treats as precision-buggy and works around everywhere else — *including this op's own
  backward* (`rmsnorm_bw_kernel.cpp:217`: "there is a bug in reduce_tile that causes precision
  issues… we use a workaround of matmul"). Since `rms` feeds both directions, it sets the accuracy
  floor of the whole op.
* **Verified clean (extensively):** forward math; squares accumulate in fp32 DEST; the tail tile
  is masked *before* squaring (correct order); the scaler is `1/logical_C`; the saved intermediate
  is `rms`, not `1/rms`, consistently end to end; epsilon is plumbed, used, and hashed; the
  backward formula `dL/da_i = g_i·dL_i/r − a_i·Σ_j(a_j·gained_j)/(C·r²)`; `dgamma` reduced by the
  *identical* padding-aware `ttnn::sum({0,1,2}, precise())` in both fused and composite paths;
  output ordering; non-tile-multiple `C` in both directions (well tested); `N > 1` correctness
  (untested, but verified by inspection); the apparently operand-reversed
  `reconfig_data_format(cb_scaler, cb_rms_before_reduction)` is **required**, not a bug.

### 3.15 `polynorm_op.cpp`

* **#8 [V] The fused backward returns FLOAT32 `dL_dw`/`dL_db`.**
  `polynorm_bw_device_operation.cpp:117-120` hardcodes the packed-partials output spec to
  `DataType::FLOAT32`; `polynorm_bw.cpp:37-54` derives `dL_dw`/`dL_db` from it through
  `ttnn::sum` → `slice` → `concat` with **no typecast back**, and every one of those preserves the
  input dtype. `dL_dx` (spec 0) correctly uses `input.dtype()`, so the three returned gradients
  are not dtype-consistent. `ops::polynorm_op.cpp:264-266` then calls `weight->add_grad(dL_dw)`,
  and I confirmed `Tensor::add_grad` (`autograd/tensor.cpp:35-63`) checks **only the logical
  shape** — so `weight->m_grad` becomes FLOAT32. The composite path returns bf16, so the gradient
  dtype is silently path-dependent. `rmsnorm_bw` gets this right (it builds `dgamma` with
  `gamma.dtype()`).
  *One caveat on the child report's phrasing:* it quoted the failure as
  `TT_FATAL: Tensor 'Gradient' must have data type 'BFLOAT16', but got 'FLOAT32'` from
  `metal/optimizers/{sgd,adamw}/device/*_device_operation.cpp`. That exact string is not present
  in `tt-train/sources/ttml/`; I did not locate the optimizer-side `check_tensor(grad, …,
  BFLOAT16)` call. Treat "the fused backward produces a dtype-inconsistent gradient that the
  composite does not" as proven, and "the first `optimizer.step()` hard-fails with that message"
  as **unverified**.
* **#27 [V] The fused backward has no `C % 32` guard although the fused forward rejects it.**
  `polynorm_op.cpp:230-240` calls `metal::polynorm3_bw` unconditionally; the forward rejects
  `C % 32 ≠ 0` at `:152-158` ("no tail-channel masking yet"); the BW device op's validate has no
  such check; and the BW kernel has **no tail masking anywhere** — all seven per-row reductions
  run over the full padded row while the divisor is `1/logical_C`. Correct divisor, unmasked
  numerator. Reachable via
  `ForwardVariant::CompositeComparisonOnly + BackwardVariant::Fused`, a first-class benchmark mode
  and two independent kwargs in Python. Because PolyNorm is affine, the composite forward writes
  `bias` into the padding, so the padding is *guaranteed* nonzero — the report's worked example
  (`x = [1,1,32,100]`, `b = 0.1`, MSE) puts ≈0.056 of pure error into `dL_db`, and if `x`'s
  padding is also nonzero, `Σx²/Σx⁴/Σx⁶` are corrupted and `dL_dx` plus all three `dL_dw` are
  wrong for every channel of the affected row.
* **[R] Low:** the FW reader aliases `cb_w0` (`c_3`) as its weight-scalar scratch CB, so `cb_w0`
  briefly holds the raw weight tile and its `received` counter is bumped 4× before the real
  uniform tile is written. Safe today only because compute also waits on `cb_bias`, which the
  reader pushes last. The BW reader uses a dedicated scratch CB.
* **Verified clean:** forward math vs the PolyNorm reference — critically, the fused kernel uses
  each branch's *own* mean-of-powers, not a shared `mean(x²)`; the Horner evaluation and
  weight pairing; bias added exactly once; epsilon plumbed as a bit-cast fp32 runtime arg and
  added to the mean; the fused backward's
  `dL/dx_i = Σ_k α_k(dout_i − γ_k x_i^k)·k·x_i^{k−1}`; `dL_dw` component ordering (covered by a
  test with distinct weights); the composite path's padding-safety for any `C`; the `concat` of
  three TILE `[1,1,1,1]`; autograd wiring (all three inputs registered); all CT/RT arg indices,
  CB balance, per-core partitioning, and `fp32_dest_acc_en`/`HiFi4` on both factories. The `x⁶`
  overflow concern was investigated and refuted — the fused path is the *more* robust one.

### 3.16 `swiglu_op.cpp` — `swiglu` (fused), `swiglu_composite`

* **#5 [V][VV] `flatten_leading` uses the unchecked raw view.** `swiglu_op.cpp:29-32` calls
  `t.reshape(...)` — the **member** function, i.e. `Tensor::reshape` → `view_device`, which has no
  volume check and no tile-padding check for interleaved TILE tensors. The sibling path in the
  same tree does the identical flatten with **`ttnn::reshape`** (`ttnn_fixed/matmuls.cpp:44-47`),
  which gates on tile alignment and otherwise falls through to a real data-movement reshape.
  For a TILE `[B,N,S,D]` the physical extent is `(B·N·round32(S)) × round32(D)` while the view
  claims `round32(B·N·S) × round32(D)` — equal **iff `S % 32 == 0` or `B·N == 1`**. Worked
  example `[2,1,48,128]`: the view covers b0 s0-47, then **b0's 16 tile-padding rows as data**,
  then b1 s0-31 — and **b1 s32-47 is never read**. So `dL_dW1`, `dL_dW2`, `dL_dW3` omit the last
  `S mod 32` rows of every batch element after the first and add spurious pad-row contributions.
  Those pad rows are not zero: the only production path producing a non-tile-multiple `S`
  (`models/llama.cpp:187-223`) un-pads with the 4-argument `ttnn::slice`, which skips
  `fill_implicit_tile_padding`, so the padding holds the embeddings of the pad tokens.
  `dL_dtensor` is computed *without* `flatten_leading` and stays correct — which is exactly what
  hides the bug. `[4,1,16,D]` drops two of four batch elements entirely. Not triggered in-tree
  today, but by accident of two independent layers (`llama.cpp` validates
  `max_sequence_length % 32`, GRPO pads `T` to 32), not by any contract this op enforces.
* **[R] Weight leading dims are unchecked** (`:76-91`): with `w1 = [2,1,H,D]` the forward
  succeeds but `dL_dW1` comes out `[H,D]` and is then *viewed* as `[2,1,H,D]` — twice the
  buffer's volume, reading past the allocation, and `add_grad` passes because the logical shape
  matches.
* **#39 [R] The grad lambda is not re-runnable** — it is `mutable` and `std::move`s its three
  saved tensors, leaving `tensor_attributes == nullptr`; a second invocation segfaults.
  Unreachable in C++ (`backward(retain_graph=false)` replaces the grad fn with a throw), reachable
  from Python, where no caller passes `true`. `swiglu_composite` *is* re-entrant, so the two paths
  are not behaviourally equivalent under `retain_graph=true`.
* **Verified clean (notable):** the `swiglu_elemwise_bw(linear1, gate, dL_dprod, linear1)`
  input/output **aliasing is safe**, proven two ways (strict per-tile read→compute→write
  serialization with disjoint per-core row ranges; and the last read of `cb_linear1` precedes the
  pack of `cb_dL_dlinear1` into a *different* L1 CB); the fused backward math is the correct SiLU
  derivative and byte-identical to `silu_bw_kernel.cpp`; no output swap; dropout mask
  reproducibility across the fwd/bwd program pair; every explicit `.deallocate()` is a safe
  no-op rather than a use-after-free; the `w1`/`w2`/`w3` ↔ Llama gate/down/up mapping at every
  call site, cross-checked against `llama_export.py`; `TTML_SWIGLU_FORCE_COMPOSITE` cannot
  desync the RNG stream; non-multiple-of-32 `H`/`D` are fine (the finding is purely about `S`).

### 3.17 `moe_ffn_swiglu_op.cpp`

* **#28 [R] A per-expert weight with a short contraction dim silently truncates the reduction.**
  Only `w_gate[0]`'s inner dim is validated (`:63-66`); nothing checks `w_gate[e>0]`, `w_up[e]`,
  or `w_down[e]`. `variable_matmul`'s K validation is deliberately asymmetric to support
  parent-K slicing, and `K_tiles = min(...)`. Trigger: `w_gate[1] = [1,1,512,128]` against
  `H = 256` — expert 1 computes `grouped[:, 0:128] @ w_gate[1]ᵀ`, silently ignoring hidden dims
  128-255. `matmul_N` still matches, so no `TT_FATAL` fires: wrong forward, wrong `dW_gate[1]`,
  wrong `dX`.
* **[R] Accepts dtypes its own backward cannot execute.** `dtype` is taken from `grouped` with no
  check; `variable_matmul` accepts FLOAT32/BFLOAT8_B/BFLOAT4_B but `swiglu_elemwise_bw` accepts
  BFLOAT16 only — so an fp32 `grouped` completes an entire forward and then hard-fails at `:249`.
* **#39 [R] Grad lambda not re-runnable** (`up_proj` really is freed at `:250`; `gate_proj` is
  overwritten in place at `:249`).
* **[R] Low, watcher-only:** skewed routing trips a stale-argument assert
  (`TensorShape2D`'s `_d0 <= _padded_d0`) because `padded_M_tiles` is a host value never
  overridden while `M_tiles` is runtime. Symptom: turning on `TT_METAL_WATCHER=1` to debug a
  skewed MoE run produces a spurious hang.
* **The pad-row contract question is resolved and the design is correct:** within-slot pad rows of
  `grouped` are exactly `0.0` (the reader substitutes hardware zeros for every `plan[r] ==
  SENTINEL`), while the trailing slack `≥ offsets[E_local]` is raw DRAM, deliberately. Every
  stage is zero-in/zero-out, all six weight gradients are clean, and every trailing-garbage
  carrier was traced to a consumer that slices it away — **no NaN escapes to a caller.**
* **#[R] But `moe_ungroup_op.cpp:61-63` documents the opposite** ("the moe_group kernel doesn't
  zero pad rows of `grouped` … by-design"), which is true only of the trailing slack. That comment
  misstates precisely the invariant all six MoE weight gradients depend on. If someone acted on it
  and removed the SENTINEL zero-fill as dead work, one NaN bf16 word in a pad row would poison
  `w_gate[0]`/`w_up[0]`/`w_down[0]` on the first step via the H-reduction. Load-bearing and
  entirely unenforced.
* **Verified clean:** `expected_M_tiles` really is only a grid-orientation hint (all three
  kernels override the host's `M` partitioning from the runtime offsets, and `per_core ·
  kAxisCores ≥ actual_eff_M` by construction, so a skewed expert neither drops rows nor writes out
  of bounds); `variable_matmul_k_sliced` returns rank-4 exact shapes matching the weights;
  K-slicing composes with `transpose_a=true`; all matmul-N == output-N constraints; the offsets
  ABI; program-cache reuse across varying `M`/`K`; empty experts on both paths;
  `make_var_mm_config` satisfies every `TT_FATAL`; gradient accumulation is accumulate, never
  overwrite (weight tying included); no `.deallocate()` frees anything read later.

### 3.18 `moe_group_op.cpp`

* **No correctness bug found.** This was the highest-suspicion op going in (newest code, exotic
  uint32 one-hot backward) and every specific suspicion cleared.
* **#35 [R]** duplicate ids in `local_expert_ids` are unvalidated → **2× the value, forward and
  backward** (the inter-expert RMW barrier correctly *sums* both slots).
* **[R] Perf, backward hot path:** `ones_gs` uses `ttnn::full` on a raw shape, which resolves to
  the **host-side** `full_impl` — `std::vector` + `std::fill` + H2D copy every backward step
  (~223 KB at the nightly shape), which also makes the backward **non-trace-capturable**. It is
  built at `:51`, *before* both early-return guards at `:61` and `:72`. Step B does ~6 full-tensor
  passes and ~50 MB of transient DRAM. Both steps run even when the target has
  `requires_grad == false`.
* **Verified clean (extensively):** forward semantics from the kernels
  (`grouped[i] = dispatched[plan[i]]`; `grouped_scores[i] = scores[plan[i], k_slot[i]]` with a
  `break` so a token is recorded at most once per expert; `offsets[e+1] = round_up(running, 32)`);
  pad-row values exactly as consumers assume (kernel evidence, not comments); the two-node sync
  trick at `:112-121` is sound (two auditors failed to build a counterexample); the whole uint32
  one-hot `d(scores)` pipeline — `typecast(uint16→uint32)` zero-extends,
  `to_layout(uint32→TILE)` pads deterministically with 0, `transpose(uint32 TILE)` is supported,
  `ttnn::eq([1,1,T_cap,1], [1,1,1,K])` is a supported `ROW_B_COL_A` outer-product broadcast
  lowering to the integer path, and the chain rule is exact; `moe_ungroup` with `H = K < 32`;
  `T_cap` is not under-allocated (one slot of slack per expert); all four factory↔kernel arg-index
  pairs agree, with `static_assert`s pinning three CT counts.

### 3.19 `moe_ungroup_op.cpp`

* **#21 [R] Missing validation → out-of-bounds DRAM read *and* write.** The device op validates
  every shape *relative to* `attrs.t_cap`/`h`/`e_local` (`moe_ungroup_device_operation.cpp:51-84`)
  but never cross-checks `attrs.d · attrs.b · attrs.s` against the index range `plan` actually
  contains, and the writer dereferences `plan` with no bound check
  (`moe_ungroup_rmw_writer.cpp:222-234`, `:266-273`). Worked trigger: run `moe_group` on
  `dispatched = [2,1,32,64]` (so `plan` spans `[0,64)`), then call `moe_ungroup_op(..., d=1, b=1,
  s=32)` — `t_cap` comes from `expert_out` so every shape `TT_FATAL` passes, the output is 32
  pages, and rows whose `plan[i] ∈ [32,64)` are read from and **written to DRAM pages 32-63 of a
  32-page buffer** → silent corruption of whatever was allocated next. This is the worst
  consequence of any finding in the norm/MoE partition, and it matters because the op's signature
  ends in five bare positional `uint32_t`s and the wrapper validates nothing.
* **#[R] Contract drift** — `moe_ungroup_op.cpp:61-63`, see §3.17.
* **[R] Design fragility (currently correct):** the backward re-derives `plan`/`offsets` by
  re-running `metal::moe_group` and **discards the caller's**. That equality was flagged as a
  prime suspect and **proven clean** — `plan` is a pure function of
  `(metadata, local_expert_ids, e_local, k, T_total, num_total_cores)`, the reservation prefix-sum
  is serial on the lead core, `H` does not appear in the grid derivation, and a CPU model in
  `moe_group_op_test.cpp` asserts element-wise equality. But nothing asserts it, and the recompute
  allocates a full `[1,1,T_cap,H]` tensor plus five discarded side tensors every step.
* **Verified clean:** the cross-expert RMW accumulation is correct and globally barriered (local
  BRISC↔NCRISC handshake, then a grid-wide fan-in/mcast barrier per expert, with balanced
  handshake counts and writes ACKed before signalling; a token in two local experts gets the
  **sum**); the output is pre-zeroed by the kernel; `d_ungrouped` really is ROW_MAJOR bf16 in
  production; Steps B and C are padding-safe; **the NaN chain is complete and stopped** by the
  sentinel skip at writeback — but that containment rests on a single check.

### 3.20 `scaled_dot_product_attention.cpp`

* **#7 [V] GQA KV-cache decode passes shapes the fused kernel rejects.**
  `modules/grouped_query_attention.cpp:89-104` slices the K/V caches to
  `mask->get_value().logical_shape()[-1]` (= `padded_whole_len`) while the query stays at the
  padded new-token length, then calls `ttml::ops::scaled_dot_product_attention`, which routes
  unconditionally to `metal::sdpa_fw` with no composite fallback. I confirmed both sides:
  `sdpa_fw_device_operation.cpp:102-104` is
  `TT_FATAL(qBt == kBt && … && qSt == kSt && qSt == vSt && …)` and `:136-138` is
  `TT_FATAL(mS1 == qSt && mS2 == qSt)`. Trigger: `examples/nano_gpt/llama_inference.cpp` with
  `use_kv_cache = true` (the default) — generation aborts once total tokens exceed 32. Mirrored in
  `ttml/models/llama/gqattn.py:156-171`.
* **#[R] `_composite` is not a drop-in fallback:** the composite and the fused op have **opposite**
  semantics when no mask is passed (none vs. causal).
* **#[R] `dropout_probability` is a public parameter that both `sdpa_fw` and `sdpa_bw` reject as
  unimplemented.**
* **Verified clean:** the forward/backward math of all three public functions against the standard
  definition (the defects are all at the wrapper/contract boundary);
  `scaled_sigmoid_dot_product_attention`.

### 3.21 `rope_op.cpp`

* **Forward and backward math: no issues found.**
* **#47 [R]** `build_rope_params` never assigns `.theta` (`rope_op.cpp:287`), so the struct field
  silently disagrees with the caches it ships with; and `token_position + seq_len` is never
  bounded against `params.sequence_length` before slicing the caches (`:141`).

### 3.22 `mla_q_rope.cpp` (host wrapper)

* **No issues found in the host wrapper** itself.
* **#41 [V]** the tile-alignment guard is vacuous (checked against `padded_shape()`).
* **[R]** No validation and no `token_position`, diverging from the sibling `ops::rope`.

### 3.23 `mla_qkv_assemble_op.cpp`

* **#12 [V][VV] Backward DST-capacity guard is 2× too permissive.**
  `mla_qkv_assemble_bw_program_factory.cpp:175-176` reads, verbatim: *"With fp32 dest accumulation
  the DST holds 8 fp32 tiles, so the bound is Tr + 1 ≤ 8."* With `fp32_dest_acc_en = true` and
  `DstSync::SyncHalf` the DEST holds **4** tiles (max legal `idst` = 3), so `qk_rope_dim ≥ 128`
  writes an out-of-range dest register index and silently corrupts `dk_pe`. Both the metal-ops
  partition and the host-attention partition found this independently.
* **#41 [V]** sequence-length `TT_FATAL`s are tautologies (`padded_shape()`).
* **#[R] The multi-output backward dereferences all three output grads unconditionally**
  (`mla_qkv_assemble_op.cpp:36-37`) — an undocumented "all three outputs must be consumed"
  precondition; if K or V is unconsumed the grad tensor is uninitialized.
* **Verified clean:** `mla_qkv_assemble_fw` semantics match the DeepSeek reference exactly; the
  backward is the exact analytic adjoint of the forward.

### 3.24 `multi_head_utils.cpp`

* **#37 [R] `grouped_heads_creation` omits `out_q` from its sync-node links**
  (`mla_qkv_assemble_op.cpp:47` pattern), so the ordering its own comment promises is not enforced.
* **#[R]** Same unconditional multi-output grad dereference as §3.23; and the
  `grouped_heads_creation` comment states wrong shapes.
* **Verified clean:** the head split/fuse index arithmetic against
  `nlp_create_qkv_heads`; `heads_fusion`.

### 3.25 `ops/distributed/comm_ops.cpp`

Per-collective verdicts:

* **`reduce_scatter` — no issues found.** Forward `y_d = slice_d(Σ_r x_r)`; backward
  `all_gather(dy, dim)` is the exact adjoint; accumulation out-of-place; all captures by value.
  *Contract gaps (not bugs):* it is the only wrapper without a `num_devices == 1` guard, and
  nothing in the header documents that for `dim ∈ {2,3}` the **tile count**, not the element
  count, must be divisible by the ring size.
* **`scatter`, `all_gather`, `broadcast` — no issues found.**
* **`all_reduce` — #31 [R]:** the **default** `noop_backward = false` all-reduces the incoming
  grad. Composed with `scatter` in `RowParallelLinear(input_is_parallel=false)`
  (`modules/distributed/linear.cpp:45-50`) this yields gradients `tp_size×` too large. The
  existing test (`tests/modules/distributed/linear_test.cpp:476`) **compensates for it rather
  than fixing it**. Caller-side; no C++ production model hits it, but the Python default does.
* **`ring_shift` — #23 [R]:** the `ring_size <= 1` early-return at
  `ttnn_fixed/distributed/ttnn_ops.cpp:213` is dead code — the even-size `TT_FATAL` fires first,
  so any mesh/axis combination with an axis of size 1 aborts instead of no-op'ing. Compounded by
  the `nullopt` default selecting axis **0** while the header documents axis **1**.

### 3.26 `ops/distributed/losses.cpp` — `vocab_parallel_cross_entropy_loss`

* **Forward math: correct. Backward math: correct.** The two most likely-looking bugs were
  investigated and **refuted**.
* **#19 [R][HW] `ttnn::max` mutates the caller's `logits` in place.** TTNN's reduce pre-fills tile
  padding (`fill_pad_device_operation.cpp:39`, reached from `losses.cpp:98`), and this was proven,
  not assumed. With `S % 32 ≠ 0` this makes the backward's logits gradient `NaN` in the padded
  rows. High confidence, with one hardware-dependent link (`-inf − (-inf)`).
* **#18 [R] Target-index reads use an unaligned DRAM page stride, forward and backward.**
  `select_target_logit_reader.cpp:43` and `subtract_at_target_reader.cpp:40` override the target
  buffer's DRAM page stride with the *unaligned* logical row size, corrupting target reads when
  `batch > DRAM banks` and `S % 8 ≠ 0`.
* **[R] Other proven defects** at `losses.cpp:48`, `select_target_logit_reader.cpp:68`,
  `subtract_at_target_reader.cpp:74`.

### 3.27 `ops/distributed/pipeline_parallel_comm_ops.cpp` — `intermesh_send` / `intermesh_recv`

* **Adjoint math correct for `send`; `recv` drops a registered parent** (`[R]`).
* **#32 [R] No cross-rank size/dtype agreement check anywhere.** On the MPI path an under-length
  send **silently succeeds** (`mpi_distributed_context.cpp:409`), leaving uninitialized DRAM in
  the tail. Zero test coverage.

### 3.28 `ops/distributed/ring_attention_sdpa.cpp`

* **#1 [V][VV] CRITICAL — the backward uses the per-chunk normalizer, so `dQ` and `dK` are
  wrong.** I read the backward loop directly (`ring_attention_sdpa.cpp:196-283`). Each step
  recomputes the forward for its chunk and then calls:

  ```cpp
  auto [grad_Q_result, grad_K_result, grad_V_result] = ttml::metal::ring_sdpa_bw(
      scaled_grad_output,
      step_output,        // ← per-chunk O_j
      query_tensor, k_current, v_current,
      step_intermediate,  // ← per-chunk lse_j
      ...);
  ```

  The loop does correctly scale `grad_output` by `step_weight = exp(lse_j − final_lse)`, which
  handles the output-weighting term. But the softmax backward's `D = rowsum(dO ⊙ O)` term inside
  the kernel is then computed from the **local** `O_j` and **local** `lse_j` rather than the
  global ones, so `dQ` and `dK` are systematically wrong (~50 % relative) for every
  `ring_size ≥ 2`. `dV` stays exact (it does not involve `D`), and the forward is exact.
  Two partitions derived this independently.
* **#9 [V][VV] The entire ring-SDPA test suite aborts before reaching a kernel.**
  `ring_attention_sdpa.cpp:55-57` is
  `TT_FATAL(!mask.has_value(), "Non-causal mask is not supported in CP mode for now, pass nullopt
  if you want to use causal mask")` — and all 9 `GalaxyRingSDPATest` cases pass a non-null mask.
  True since the feature landed (2026-03-03). **The ring path has never had a passing end-to-end
  numeric test**, which is why #1 survived.
* **#29 [R] The ring ops bypass all `sdpa_fw`/`sdpa_bw` validation** (~30 checks) by calling the
  program factories directly; their own `validate_on_program_cache_miss` checks only "tensor is on
  a device" + ring bounds. A non-tile-multiple `S_local` is accepted and the zero-padded K/V rows
  become real attention keys.
* **[R] The backward loop reads uninitialised device memory:** `recomputed_output` /
  `recomputed_intermediate` are allocated with `ttnn::empty*` and never re-initialised, so
  skipped devices compute `step_weight = exp(uninitialised FP32)`. Contained today only by a
  duplicated skip predicate.
* **[R]** Nothing validates `ring_size == mesh_shape[ring_axis]`; the backward closure is
  `mutable` and mutates the captured `k_current`/`v_current`, so a second `backward()` starts the
  ring at the wrong offset.
* **Forward: verified exact.** The logaddexp accumulation, the `old_weight`/`new_weight`
  combination, and the `no_contrib_intermediate` (`lse = -inf`) initialization are all correct.

---

## 4. Per-operation results — custom device ops (`sources/ttml/metal/ops/`)

### 4.1 `cross_entropy_fw`

* **#43 [R]** The loss tensor's 31 padded columns are written as `−inf` (from `log(0)`) plus
  uninitialised L1. Wrong bytes on every call; **wrong result: no** — every in-tree consumer
  masks, verified by adjudication.
* **[R] Coverage hole:** the production configuration is untested.
* **[R]** `preallocated_output` is validated for layout/dtype but **not shape** → OOB DRAM writes
  via the public `ttnn::prim::ttml_*` entry point.

### 4.2 `cross_entropy_bw`

* **#48 [R]** `float_to_bfloat16()` (`metal/common/dataflow_utils.hpp:302`) truncates instead of
  round-to-nearest-even on the target-element read-modify-write → a systematic ≤1 ULP bias on
  every target-position gradient.
* **Verified clean** otherwise, including the matmul-reduce precision workaround.

### 4.3 `select_target_logit`, `subtract_at_target`

* **#18 [R]** Unaligned DRAM page stride on target reads (see §3.26).
* **[R]** `local_V` is never bounds-checked against the tensor width → OOB tile read or silently
  dropped subtraction. Current callers pass a consistent value.
* **[R]** `preallocated_output` shape unvalidated.
* **#48 [R]** Same truncating bf16 round-trip.
* **[R]** Doc mismatch on the `cluster_axis = nullopt` fallback.

### 4.4 `softmax`

* **#42 [R]** The streaming (non-L1) path never masks the vocab-padding lanes of the **output**;
  the L1 path does. Output padding holds `exp(x_pad − max)/Σ` or NaN instead of 0. Wrong bytes on
  every `W > ~10 500` with `W % 32 ≠ 0`; wrong user-visible result only via the SDPA-composite
  matmul at those sizes.

### 4.5 `softmax_backward`

* **#4 [V][VV] `num_rows` mixes the padded volume with logical H and W.** Confirmed directly at
  `softmax_backward_program_factory.cpp:137-147`:

  ```cpp
  const uint32_t height = softmax_output.logical_shape()[-2];   // LOGICAL
  const uint32_t width  = softmax_output.logical_shape()[-1];   // LOGICAL
  const uint32_t height_tiles = height / tile_height;           // floor, on LOGICAL height
  width_tiles = tt::div_up(width, tile_width);
  const uint64_t num_outer_dims =
      softmax_output.physical_volume() / height / width;        // PADDED numerator
  num_rows = num_outer_dims * height_tiles;
  ```

  The numerator is the padded volume while the divisors are logical, and `height_tiles` truncates
  instead of rounding up. Depending on the shape this yields skipped output rows, a hard fatal, or
  **out-of-bounds DRAM read and write**. The working forward (`softmax_program_factory.cpp:127`)
  computes this correctly — the patch is five lines copied from it. Latent: no caller outside its
  own test.
* **#20 [R]** Row-reduction intermediates (`partial`, `sum_reduce`) are BF16 for BF16 activations
  (`program_factory.cpp:150`), discarding the FP32 DST accumulation that the forward deliberately
  keeps (`softmax_program_factory.cpp:184`). **Already failing** — tracked as #41944,
  `max_abs_diff = 0.72`.
* **[R]** Validation is materially weaker than the sibling `cross_entropy_bw`.
* **Math verified correct:** `dL/dx = y ⊙ (dy − Σ_j dy_j y_j)`, with the `mul_tiles`-accumulates-
  into-DST assumption confirmed real on WH/BH and DST guaranteed zero at each
  `tile_regs_acquire()` (`ZEROACC` on the packed half). The op consumes the softmax **output**,
  not the pre-softmax input — confirmed at three levels.

### 4.6 `rmsnorm_fw`, `rmsnorm_bw`

* **No functional bug found in either.** The gradient math was re-derived analytically and
  compared term-by-term against both the kernel and the pure-TTNN composite reference, at
  non-tile-multiple `C`, non-tile-multiple `S`, multi-tile rows, and both L1-fits variants.
* **#22 [R]** `rmsnorm_fw` performs no shape validation at all (see §3.14).
* **#44 [R]** `1/C` truncation.
* **[R] L1a:** `compute_dL_da` hard-codes DEST registers 2 and 3 — safe only because
  `block_size ≤ 2`.
* **[R] L4a:** the caller's `epsilon` is silently dropped on the backward path
  (`rmsnorm_bw.cpp:12`); `RMSNormBackwardParams::epsilon` is dead state that is nonetheless hashed.
* **[R] L4b:** reader/writer pass raw `block_size` as the transfer count.

### 4.7 `layernorm_fw`, `layernorm_bw`

* **No functional bug found in the current tree** in either.
* **#13 [R][HW]** The forward's single format-configuration point (see §3.13) — the highest-value
  latent finding in the norm family, and a concrete candidate root cause for the `be7e3e2584e`
  revert.
* **#22 [R]** `gamma`/`beta` width unvalidated in **both** directions, so a mismatch is silently
  wrong forever.
* **#44 [R]** `1/C` truncation.
* **[R] L3:** two stats CBs are declared `Float16_b` but sized `float32_single_tile_size_bytes` —
  2× oversized (~4 KB L1/core) while the row partial sums stay at bf16 precision. The backward's
  twin CBs use `precise_data_format` correctly.
* **[R] L4c:** the `compute_dx` header comment inverts the `rstd` relation.
* **Coverage:** the **production** `layernorm_bw` branch (`mask_w == 0`, i.e. every real GPT-2
  width 768/1024/1600) is **never compiled by a test** — all five cases use `C ∈ {20,33,8462,
  8191,213}`. Those untested `else` branches are also the least defensive code in the kernel.

### 4.8 `polynorm_fw`, `polynorm_bw`

* **`polynorm_fw` — no functional bug found.**
* **`polynorm_bw` — the gradient math is correct; two contract-level defects**: #8 (FLOAT32
  `dL_dw`/`dL_db`) and #27 (no `C % 32` guard). Both detailed in §3.15.
* **[R] L5:** `dL/db` uniquely round-trips through a bfloat16 CB.

### 4.9 `sdpa_fw`

* **Verdict: no issues found.** Verified: the online (flash) softmax recurrence, including the
  `k_chunk > 0` guard and the `prev`/`cur` alias swap; the scaler `1/sqrt(qEmbd)` computed once
  from the padded Q head dim, with validation forcing padded == logical, applied exactly once
  and fused into the exp *after* the max subtraction; the logsumexp output
  `lse = scale·max + log(sum_exp) = log Σ exp(scale·x)` — the bf16 storage of `max` **cancels
  out** across three uses, which looked like a precision bug and is not; the pre-transformed
  causal mask stamped via `pack_reconfig_l1_acc(1)`, with the diagonal-chunk arithmetic and
  `num_kv_tiles_to_process = round_up(q_row_tile + 1, Sk_chunk_t)` never overrunning because
  `pick_sk_chunk_t` returns an asserted divisor of `St`; GQA group handling; CB ledgers;
  host↔kernel arg agreement; work partitioning.
* **[R] Low:** `SDPAForwardKernels kernels;` is default-initialised and `compute_group_2` is read
  while indeterminate whenever there is no second core group. UB, benign in practice.

### 4.10 `sdpa_bw`

* **Verdict: no issues found in either the Q kernel or the KV kernel.** Backward formulas,
  accumulation-vs-overwrite, scaling applied exactly once, causal index arithmetic, and the GQA
  group-sums all verify.
* **The serious problem here is coverage:** **GQA backward has zero executing coverage** — every
  `num_query_heads != num_kv_heads` backward config is `DISABLED_`, so the `dK`/`dV` group-sum is
  untested.

### 4.11 `ring_sdpa_fw`, `ring_sdpa_bw`

* **The ring forward algorithm is correct**; the defects are in the op wrapper and the caller.
* **#29 [R]** All dtype/layout/rank/tile-alignment/head-divisibility validation is bypassed.
* **[R]** The custom `compute_program_hash` omits `value`'s spec, all memory configs/layouts, and
  the preallocated output/intermediate specs — and defining it at all opts the op out of
  canonical-key collision resolution.
* **[R]** `tensor_coords` is ignored (shared by both ring ops).
* The critical wrong-math finding (#1) and the never-passing test suite (#9) live in the **caller**
  — see §3.28.

### 4.12 `mla_q_rope` (device)

* **#11 [R] High, latent — CB pointer drift → OOB L1 read and write.** The compute kernel
  processes heads in groups and calls `process_rope_group` with a **variable** tile count —
  `kFullBatchTiles = kDstBatchHeads·Tr` for full groups, `kTailBatchTiles = (n_heads %
  kDstBatchHeads)·Tr` for the tail — while both `cb_q_pe` (c_0) and `cb_rotated_in` (c_24) are
  sized to **exactly** `max_chunk_tiles = dst_batch_heads·Tr`
  (`mla_q_rope_program_factory.cpp:172,186,189`). tt-metal circular buffers require the capacity
  to be an integer multiple of every reserve/wait block size, because a block is accessed
  **linearly with no wrap**: the pack address is `fifo_wr_ptr + fifo_wr_tile_ptr − 1` with no
  modulo against `fifo_limit`, and the matmul unpack address is `fifo_rd_ptr − 1 + index ·
  fifo_page_size`. The wrap happens only *after* the push. So when `n_heads % dst_batch_heads ≠ 0`
  the tail group's short reserve drifts the pointers and the **next** block's full-group access
  runs past `fifo_limit`.
* **Forward and backward math verified correct** (the obvious suspicion does not apply).
* **#41 [V]** Extent validation uses `padded_shape()`, so the `S % 32` check is vacuous.
* **Most consequential test gap in this family:** **no test of `mla_q_rope` or
  `mla_qkv_assemble_*` ever runs more than one block per core** (max `B·Ts` is 8 against a ~64-core
  grid), so the entire multi-block loop, the batch-boundary jump, and finding #11 are invisible to
  CI.

### 4.13 `mla_qkv_assemble_fw`

* **Verdict: no correctness bug found.** Semantics match the DeepSeek reference exactly
  (cross-checked against `ttml/models/deepseek/torch_baseline.py:107`).
* **#41 [V]** Vacuous `padded_shape()` extent guard, shared with the bw op.

### 4.14 `mla_qkv_assemble_bw`

* **#12 [V][VV]** The 2×-too-permissive DST guard — see §3.23.
* **Otherwise verified clean**, including the SFPU binary and unary primitive contracts.

### 4.15 `moe_group` (device)

* **Verdict: semantics, the `T_cap` bound, the four-phase semaphore protocol, and the
  group/ungroup ABI are all correct.** Three defects, all missing-guard or alignment class.
* **#35 [R]** `local_expert_ids` uniqueness unvalidated → duplicates overflow `T_cap` into OOB
  DRAM writes.
* **[R] Low-Med, shared with `moe_ungroup`:** the last-chunk zero-pad uses an L1 destination whose
  low 4 bits are `2·(H % 8)`; mismatched NoC alignment → Watcher failure when `H % 8 ≠ 0`.
* **[R] Low, Blackhole-only:** the host uses a literal `kL1_ALIGN = 32` for `off_page_bytes` where
  the kernel uses the DRAM-aligned page (64 on Blackhole), so `cursors[]` overlaps
  `shared_local_counts[]`.
* **Coverage:** no correctness test of `moe_group`/`moe_ungroup` ever runs `num_chunks > 1` (needs
  `H > 2048`, while production uses `H = 7168`).

### 4.16 `moe_ungroup` (device)

* **The read-modify-write race hypothesis is DISPROVED for the in-tree pipeline.** Four real
  findings, none of them a live miscompute.
* **#21 [R]** Unbounded `plan` dereference → OOB DRAM read and write (see §3.19).
* **#40 [R]** `compute_program_hash` omits all memory configs and **three of four** inputs; a
  DRAM→L1 change silently reuses a program compiled for the wrong address space.
* **#41 [R]** The documented `offsets[e] % 32 == 0` ABI invariant is never enforced; violating it
  drops rows *and* breaks the no-atomics precondition.
* **[R] Low-Med:** scaled accumulation is bf16-through-DRAM with an avoidable extra DST rounding
  (`fp32_dest_acc_en = false`).

### 4.17 `swiglu_elemwise_bw`

* **Kernel and device op: no issues found.** The math is the correct SiLU derivative, and both
  `dL_dout`'s and the preallocated output's shapes **are** validated (unlike `silu_bw`).
* **#5 [V][VV]** The high-severity finding attributed to this op lives in its **caller**,
  `ops::swiglu`'s `flatten_leading` — see §3.16.

### 4.18 `silu_bw`

* **Math and kernel: no issues found.**
* **#34 [R]** No shape agreement check between `input` and `dL_dout`
  (`silu_bw_device_operation.cpp:52`), and `preallocated_da`'s shape is never validated (`:64`);
  all geometry comes from the input alone → OOB reads/writes. The sibling
  `swiglu_elemwise_bw` validates both.
* **[R] Medium — the test cannot fail.** The backward assertion in `silu_op_test.cpp:126` uses
  `atol = 3e-2` against gradients whose maximum magnitude is `< 3e-2` for **9 of 10 shapes**, so it
  passes for any output, including all zeros. CI is not testing what it claims.

### 4.19 `frobenius_normalize`

* **#33 [R] Medium — wrong reduction axes.** `frobenius_normalize_program_factory.cpp:62` reduces
  over the **whole tensor**, while both in-tree statements of intent (the benchmark reference and
  `newton_schulz_op`) reduce per-matrix over `{-2,-1}`. Nothing rejects `N·C > 1`. No production
  caller yet.
* **#45 [R]** `cb_norm` has two producers and two consumers on the origin core — a documented
  tt-metal contract violation, with a concrete if narrow deadlock mechanism.
* **[R]** The sum includes tile padding with no mask and no alignment validation (correct only if
  padding is bit-exact zero); `compute_program_hash` omits the memory config, so a cache hit
  bypasses the DRAM assert.

### 4.20 `k_split_gram_matmul`

Computes `G = X·Xᵀ` on a `grid_dim × grid_dim` grid plus a helper column, splitting the K
reduction by column parity. On Blackhole `grid_dim = 10`. All four kernel-level bugs live in the
same `num_m_blocks > 1` regime. No production caller yet — tests and benchmark only.

* **#2 [R] Critical — K-split partials are combined with the wrong sub-block when
  `Mpc > M_block`.** The reduction partner mapping at
  `k_split_gram_matmul_program_factory.cpp:655-662` transposes the *grid* coordinates, while the
  streaming order (`mcast_sender.cpp:103-106`) and the receiver's per-iteration FIFO
  (`mcast_receiver_writer.cpp:68-108`) do not. Roughly half of every off-diagonal block of `G` is
  wrong for `M ≳ 4160`. Derived independently by two auditors and re-derived a third time by the
  partition lead.
* **#14 [R] High — deterministic hang.** K-parity is validated on the **logical** shape
  (floor-div, `device_operation.cpp:35`) while the program is built from the **padded** shape
  (ceil-div, `program_factory.cpp:38`). Any `K` with `K % 32 ≠ 0` and `floor(K/32)` even passes
  validation, then deadlocks.
* **#16 [R] High — CB pointer walks past `fifo_limit`.** The reduce-partial destination is the
  sender's *frozen* CB base, and several CB capacities are not integer multiples of their push
  granularity. Triggers whenever `Mpc % M_block ≠ 0`.
* **#15 [R] High — multicast pointer-model desync.** The sender resets its model of the receivers'
  CB write pointers every pass while the receivers do not → desync from pass 2 onward whenever
  `K_num_blocks` is odd (unconditional for `K_tiles == 2`).
* **[R] Medium:** `OutputMode::Full` mirror writes land at the wrong location when
  `num_m_blocks > 1`.

### 4.21 `variable_matmul`

Live op — this is the MoE FFN matmul path.

* **#6 [V] High — `write_block_sync_granular` releases the output CB slot before draining its
  writes.** Confirmed directly at
  `variable_matmul/device/kernels/dataflow/matmul_dataflow_common.hpp:260-283`: the per-`m_id`
  loop issues `noc.async_write(...)` from `out_read_ptr` and then calls
  `cb_out.pop_front(N_block_tiles)` at `:281` — **inside** the loop — while
  `noc.async_writes_flushed()` is only reached at `:283`, after the whole loop. The popped slot is
  immediately reusable by the compute kernel while the NoC is still reading it: a
  write-after-read hazard on the output CB source. Upstream `minimal_matmul` fixed exactly this in
  `c64e86282a9` (#50363), one month *after* the tt-train fork, and the fix was not carried over.
* **#17 [R] High — `compute_program_hash` omits everything reaching a `TensorAccessorArgs`
  compile-time arg** (buffer type, page size) and omits the offsets tensor entirely → silent wrong
  values on a cache hit if `num_experts` or buffer type varies within one process. A regression
  versus the `minimal_matmul` ancestor.
* **#28 [R] Medium — the K-compatibility check is two tautologies** (`device_operation.cpp:78-85`),
  so a genuine K mismatch is accepted and silently truncates the reduction. The ancestor has a
  real `TT_FATAL(K == K_w)`.
* **#46 [R] Medium — `dst_full_sync_en` gates validation but never reaches the kernel**, so
  validation credits twice the DST the kernel actually has. Only with an explicit
  `dst_full_sync_en=true` config.
* **[R] Low, debug builds only:** `TensorShape2D`'s padded-shape assertion is violated by every
  skewed expert (see §3.17).
* **Verified correct:** the compute kernel's subblock and accumulation handling; the host's
  work-split, block sizing, and `override_runtime_arguments` patching.

### 4.22 `profiler_no_op`

* **#49 [R] Low — the reader never reads its input**
  (`reader_profiler_no_op_interleaved_id.cpp:28`); the returned tensor is filled with the loop
  index reinterpreted as bfloat16. The only caller discards the result, but this is undocumented
  and the test comment claims the opposite.

---

## 5. Cross-cutting root causes

### 5.1 `Tensor::reshape` vs `ttnn::reshape`

`Tensor::reshape` → `tt::tt_metal::view` → `view_device` (`ttnn/core/tensor/tensor_ops.cpp:321`)
has **no volume check and no tile-padding check** for interleaved TILE tensors — only a
`logical_volume() == 0` guard. It mints a new `MeshBuffer` at the same address with the new spec
and returns. `ttnn::reshape` gates on tile alignment
(`reshape.cpp:613-619`) and otherwise falls through to `reshape_tiled`, which performs real data
movement. Findings #5 (`swiglu`), #25 (`matmul_backward` grad view), #26 (`ops::reshape`), and the
`swiglu` weight-leading-dim case all trace back to this distinction. A single volume assertion in
`ops::reshape` converts three separate silent-corruption paths into clean errors.

### 5.2 `padded_shape()` inside a `% 32` guard is a tautology

The padded extent is tile-aligned by construction, so `TT_FATAL(padded_shape()[-2] % 32 == 0)`
can never fire. Four ops ship such a guard — `mla_q_rope`, `mla_qkv_assemble_fw`,
`mla_qkv_assemble_bw`, `moe_ungroup` (`offsets % 32`) — so each advertises an alignment
requirement it does not enforce, and each admits short logical widths.

### 5.3 Padded vs logical extent in work-partition arithmetic

`softmax_backward` (#4) divides a **padded** volume by **logical** H and W and floors the
tile count; `k_split_gram_matmul` (#14) validates on the logical shape and builds from the padded
one. Both are the same class of error and both are reachable through the op's public API.

### 5.4 `compute_program_hash` overrides that under-specify the key

Nine ops define a custom `compute_program_hash` that drops memory config, buffer type, or whole
input tensors, while `TensorAccessorArgs` bakes `IsDram` and page size into **compile-time** args.
A cache hit then reuses a program compiled for the wrong address space. Latent today only because
every tt-train caller uses DRAM. Defining the override at all also opts the op out of canonical-key
collision resolution.

### 5.5 `pack_two_bfloat16_to_uint32` truncates instead of rounding

`metal/common/program_utils.hpp:21-25` does `bit_cast<uint32_t>(value) >> 16`, i.e. truncation
toward zero, not round-to-nearest. It supplies the `1/C` reduction scaler in all four norm program
factories, so the error is **one-sided (always low)** for every `C` whose reciprocal is not exactly
representable: −0.390 % for 384, 768, 1536, 3072; −0.391 % for 5120; exact for 1024/2048/4096.
RMSNorm output is uniformly 0.195 % high; LayerNorm additionally picks up a DC bias of
`≈0.0039·(mean/std)`, so its output mean is not exactly zero. Forward and backward use the same
constant, so they stay mutually consistent and no parity test can see it — but ttnn's own
`moreh_mean` rounds, so the fused and composite paths are systematically offset from each other.
It is a bias, not noise, so it does not average out across layers. One-line fix.

### 5.6 Fused and composite variants are not interchangeable

Three toggles imply numerical equivalence and do not deliver it:
`use_composite_layernorm` (one-pass bf16 variance vs stable two-pass, #3); PolyNorm's
`BackwardVariant` (FLOAT32 vs BFLOAT16 gradients, #8, plus a missing `C % 32` guard on one side,
#27); and `scaled_dot_product_attention_composite` vs the fused op (no mask vs causal mask when
none is passed).

### 5.7 `compute_kernel_hw_startup` called mid-kernel

Called inside acquired DEST windows in `softmax`, `cross_entropy_fw`, `cross_entropy_bw`, and up to
**3× per output tile** in the norm kernels — each a documented-unsafe MMIO reconfig plus a
math↔pack pipeline drain. Two partitions investigated this and both **declined to headline it**:
it is a real, in-tree-acknowledged violation of the API's documented contract and it correlates
with two disabled non-deterministic tests, but neither could establish a corruption mechanism from
the code (both MATH and PACK reset their DST half pointers inside the same call). Treat it as a
performance defect and a contract violation, with the correctness question open.

---

## 6. Test coverage gaps that matter

Ranked by the risk each leaves uncovered.

1. **The ring-SDPA suite has never executed a kernel.** All 9 `GalaxyRingSDPATest` cases abort on
   the non-null-mask `TT_FATAL`. This is why the critical `dQ`/`dK` bug survived. (#9)
2. **No distributed test in scope runs in CI.** Every one is gated behind an N300-only or
   exactly-32-chip guard while the CI SKUs are single-card Blackhole, and all `NIGHTLY_*` tests
   are disabled by a hard-coded `constexpr bool = false`.
3. **`silu_bw`'s backward assertion cannot fail** — `atol = 3e-2` exceeds the gradient magnitude
   for 9 of 10 shapes.
4. **The only autograd-level cross-entropy backward test compares two root-output gradients that
   `backward()` seeds with `ones_like`** — it passes for any backward implementation, including a
   no-op.
5. **GQA backward has zero executing coverage** in `sdpa_bw` — every mismatched-head config is
   `DISABLED_`.
6. **`sdpa_fw`/`sdpa_bw` tests generate Q, K, V and `grad_output` from one shared RNG seed**, so in
   most configs `Q ≡ K ≡ V` (and `dO ≡ V`) element-for-element. Whole classes of operand-aliasing
   bugs are invisible.
7. **The production `layernorm_bw` branch (`mask_w == 0`, every real GPT-2 width) is never
   compiled by a test**, and there is no test of the fused fw→bw stats handoff at all — the bw
   tests feed host-computed fp32 stats. This is precisely the hole the `be7e3e2584e` revert message
   calls out.
8. **Both MoE autograd wrappers are dead code as far as CI is concerned** — the tests call
   `ttml::metal::moe_group`/`moe_ungroup` directly, so the uint32 one-hot `d(scores)` pipeline, the
   two-node sync trick, and the plan re-derivation are never exercised. `moe_ffn_swiglu` is
   additionally Blackhole-gated, so on Wormhole the MoE FFN has zero coverage in either direction.
9. **No test runs `mla_q_rope` or `mla_qkv_assemble_*` with more than one block per core**, hiding
   the entire multi-block loop and finding #11.
10. **No gradient-accumulation test for any op** — no test calls `backward()` twice into one
    parameter, and none uses `retain_graph=True`. So `add_grad`'s accumulate branch is hit only
    incidentally, and it is where the PolyNorm fp32/bf16 mix would first surface.
11. **No finite-difference gradcheck harness exists anywhere in `tests/`** (two independent
    full-text sweeps).
12. **No running golden-loss E2E.** `tests/model/nano_gpt_test.cpp` has a golden-loss table but is
    force-disabled; `gpt2s_test.cpp` runs no training step, so LayerNorm has zero E2E coverage in
    C++.
13. **SwiGLU and MoE-FFN backwards are exercised only with an all-ones output gradient**, which is
    invariant under exactly the row/column permutations and transposed `dW` accumulations those
    ops are most exposed to.
14. **`S % 32 ≠ 0` with `B > 1` is never tested for SwiGLU** — the exact trigger for #5. The one
    `S=48` case uses `B=1`, where the view is coincidentally correct.
15. **Test-quality bugs worth fixing in passing:** `rmsnorm_op_test.cpp:327` copies the RNG (`auto`
    instead of `auto&`) so repeated comparisons reuse identical data;
    `polynorm_op_test.cpp:207-211` has a single-valued enum driving a one-iteration loop;
    `silu_op_test.cpp:84` computes `allclose_strict` and never asserts it;
    the rmsnorm fused-vs-composite **backward** parity check is numerically vacuous at realistic
    shapes (`atol` is 100×–6000× the signal).

---

## 7. Suggested fix order

Weighted by severity × reachability, not severity alone.

1. **#1 ring SDPA backward** — thread the global `O`/`lse` into `ring_sdpa_bw`, or restructure so
   the `D` term is computed once from the final output. Then fix **#9** (drop the mask from the
   tests, or support it) so the fix is verifiable at all.
2. **#7 GQA KV-cache decode** — either give `ops::scaled_dot_product_attention` a real composite
   fallback for `S_q ≠ S_kv`, or teach `sdpa_fw` the decode shape. Breaks generation today.
3. **#6 `variable_matmul` WAR hazard** — port `c64e86282a9`. Live MoE FFN path.
4. **#8 PolyNorm gradient dtype** — one `ttnn::typecast` in `polynorm_bw.cpp`; and **#27**, hoist
   the existing `C % 32` check into the backward.
5. **#5 `swiglu` `flatten_leading`** — switch to `ttnn::reshape` (degrades gracefully) or
   `TT_FATAL` on `S % 32`. Same change guards `moe_ffn_swiglu`.
6. **#24 embedding vocab guard** and **#10 `unbroadcast_grad`** — both silently wrong, both
   Python-reachable today, both a few lines.
7. **#26 `ops::reshape` volume assertion** — one check that closes three silent-corruption paths.
8. **#4 `softmax_backward` `num_rows`** — the most severe defect with zero callers; five lines
   copied from the working forward. Fix before it acquires a caller.
9. **#3 composite LayerNorm variance** — allocate the stats as FLOAT32, or better, switch to
   `Var = mean((x − mean)²)` to match the fused kernel.
10. **#13 `layernorm_fw` per-phase `reconfig_data_format`** — a prerequisite for ever raising the
    forward's stats precision, and the standing explanation for the `be7e3e2584e` revert.
11. **Class C validation gaps** (#21, #22, #34, #35, and the `preallocated_*` / `local_V` family) —
    each converts a caller mistake from silent DRAM corruption into a clean `TT_FATAL`.
12. **#41 the four vacuous `padded_shape()` guards** — change to `logical_shape()`; expect
    previously-silent misuse to start failing loudly, which is the point.
13. **#44 `pack_two_bfloat16_to_uint32`** — round-to-nearest-even. One line, four ops.
14. **#36 delete `layernorm_moreh`** rather than fixing it.

---

## 8. Appendices

Full per-partition reports, with complete derivations, worked numeric examples, the hypotheses
each partition tested and **refuted**, and suggested regression cases:

| File | Partition |
|---|---|
| `ops_audit_reports/01_host_core_ops.md` | unary, binary, matmul, linear, embedding, dropout, reshape, losses, rand, randn, sampling, softmax_backward, newton_schulz |
| `ops_audit_reports/02_host_norm_moe_ops.md` | layernorm, rmsnorm, polynorm, swiglu, moe_ffn_swiglu, moe_group, moe_ungroup |
| `ops_audit_reports/03_host_attention_ops.md` | scaled_dot_product_attention, rope, mla_q_rope, mla_qkv_assemble, multi_head_utils |
| `ops_audit_reports/04_distributed_ops.md` | comm_ops, distributed/losses, pipeline_parallel_comm_ops, ring_attention_sdpa |
| `ops_audit_reports/05_metal_softmax_crossentropy.md` | cross_entropy_fw/bw, select_target_logit, subtract_at_target, softmax, softmax_backward |
| `ops_audit_reports/06_metal_norms.md` | rmsnorm_fw/bw, layernorm_fw/bw, polynorm_fw/bw |
| `ops_audit_reports/07_metal_sdpa.md` | sdpa_fw/bw, ring_sdpa_fw/bw |
| `ops_audit_reports/08_metal_mla_moe.md` | mla_q_rope, mla_qkv_assemble_fw/bw, moe_group, moe_ungroup |
| `ops_audit_reports/09_metal_matmul_activations.md` | swiglu_elemwise_bw, silu_bw, frobenius_normalize, k_split_gram_matmul, variable_matmul, profiler_no_op |

### Limits of this audit

* **Nothing was executed.** Every finding is a code-level claim. Items marked **[HW]** have a
  proven mechanism but an unproven magnitude or an unproven link to an observed symptom.
* **Findings marked [R] were not independently re-read in the calling session.** Each carries
  `file:line` evidence from its partition report and each partition ran its own adjudication pass
  to demote unproven claims, but the [V] items are the ones I confirmed myself.
* **One child-report claim was found to overreach** and is corrected in §3.15: the PolyNorm
  FLOAT32-gradient finding is real, but the quoted optimizer error string does not exist in
  `tt-train/sources/ttml/`, so "the first `optimizer.step()` hard-fails" is unverified.
* Roughly 25 attractive-looking hypotheses were tested and **refuted** across the nine partitions
  (MoE read-modify-write races, ring backward program-cache reuse, `mask_tile` turning `-inf` into
  NaN, `0 × inf` in the SDPA backward mask transform, `u_scaler` collapsing under a dropped
  `acc_to_dest`, several CB-ledger imbalances, the `x⁶` overflow concern, and more). They are
  recorded in the appendices specifically so the same ground is not re-plowed.
