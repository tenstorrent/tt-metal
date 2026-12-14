# AutoDebug — tt-train custom METAL SDPA ops correctness audit

**Scope for this run:** `metal/ops/sdpa_fw`, `metal/ops/sdpa_bw`, `metal/ops/ring_sdpa_fw`, `metal/ops/ring_sdpa_bw`
(host op + device operation + program factory + reader/writer/compute kernels), their autograd wrappers, and their tests.

**Repo:** `/Users/jmalone/work/tt-metal` @ `4f221dfb62d` — **inspection only, no hardware.** Every claim below is
derived from source; anything that would need a device to settle is flagged where it is used.

**Bottom line.** The two non-distributed ops (`sdpa_fw`, `sdpa_bw`) came through clean — I could not find a
correctness defect in either, and the specific things this audit was asked to check (forward math, backward
gradient formulas, accumulation-vs-overwrite, scaling applied exactly once, causal index arithmetic, GQA
group-sums, CB ledgers, host↔kernel argument agreement, work partitioning) all verify. **The problems are all
on the ring / context-parallel path**, headed by a mathematically wrong backward.

---

## Headline findings (severity ranked)

| # | Severity | Op | Finding |
|---|---|---|---|
| 1 | **Critical** | `ring_sdpa_bw` (caller) | Ring backward feeds each step the **per-chunk** output `O_j` and **per-chunk** logsumexp `L_j`, so the softmax-backward `D` term is local instead of global. `dV` stays exact; **`dQ` and `dK` are systematically wrong for `ring_size > 1`.** |
| 2 | **High** | `ring_sdpa_fw` / `ring_sdpa_bw` | **Every ring attention test aborts before reaching a kernel** — all 9 `GalaxyRingSDPATest` cases pass a non-null mask into `ring_attention_sdpa`, which `TT_FATAL`s on exactly that. True since the feature landed (2026-03-03). The ring path has never had a passing end-to-end numeric test. |
| 3 | **High** | `ring_sdpa_fw` / `ring_sdpa_bw` | The ring ops call `SDPA*ProgramFactory::create()` directly, and their own `validate_on_program_cache_miss` checks only "tensor is on a device" + ring bounds. **All dtype / layout / rank / tile-alignment / head-divisibility validation is bypassed.** Concretely: a non-tile-multiple `S_local` is accepted and the zero-padded K/V rows become real attention keys. |
| 4 | **Medium** | `sdpa_fw` / `sdpa_bw` (tests) | `run_sdpa_test` and `run_sdpa_backward_test` generate Q, K, V (and `grad_output`) from **one shared RNG seed**, so in most configs `Q ≡ K ≡ V` (and `dO ≡ V`) element-for-element. Whole classes of operand-aliasing bugs are invisible. |
| 5 | **Medium** | `sdpa_bw` (tests) | **GQA backward has zero executing coverage** — every `num_query_heads != num_kv_heads` backward config is `DISABLED_`. The `dK`/`dV` group-sum is untested. |
| 6 | **Medium** | `ring_sdpa_bw` (caller) | The backward ring loop never re-initialises `recomputed_output` / `recomputed_intermediate` (allocated with `ttnn::empty*`), so skipped devices compute `step_weight = exp(uninitialised FP32)`. Contained today only by a duplicated skip predicate. |
| 7 | **Medium** | `ring_sdpa_*` | Nothing validates `ring_size == mesh_shape[ring_axis]`; `ring_shift` independently derives the ring size from the mesh. Mismatch silently produces the wrong causal schedule (or an empty `MeshWorkload` → `TT_FATAL`). |
| 8 | **Low** | `ring_sdpa_bw` (caller) | The backward closure is `mutable` and mutates the captured `k_current`/`v_current`. A second `backward()` on the same graph starts the ring at the wrong offset. |
| 9 | **Low** | `ring_sdpa_fw` | Custom `compute_program_hash` omits `value`'s spec, all memory configs/layouts, and the preallocated output/intermediate specs — and defining it at all opts the op out of canonical-key collision resolution. |
| 10 | **Low** | `sdpa_fw` | `SDPAForwardKernels kernels;` is default-initialised; `compute_group_2` is read while indeterminate whenever there is no second core group. UB, benign in practice. |

Explicitly **ruled out** after investigation (details at the end): ring backward program-cache reuse across
steps; forward-loop NaN from a stale `output_tensor`; `mask_tile` turning `-inf` into NaN; `0 × inf` NaN in the
backward mask transform; `u_scaler` collapsing to the last head-dim tile because the LLK drops `acc_to_dest`;
unbalanced circular-buffer ledgers in any of the four ops; a hang from mesh coordinates with no program; and
the two `UnpackToDestFp32` omissions (both are documented LLK-constraint workarounds, not oversights).

---

## 1. `metal/ops/sdpa_fw`

**Verdict: no issues found.** What was verified:

**Forward math** (`device/kernels/compute/sdpa_fw_compute_kernel.cpp`, `.../sdpa_compute_utils.hpp`)

* Online (flash) softmax recurrence is correct: per-chunk row max
  (`update_cur_row_max_value`, utils:110) folded against the running max with `binary_max_tile`
  (utils:140); `exp(scale·(x − max))` and the chunk partial sum built by packer L1-accumulate
  (`apply_exp_inplace_and_find_exp_sum`, utils:162); `PV` accumulated per chunk
  (`matmul_qk_by_v`, utils:226); previous accumulator rescaled by `exp(scale·(prev_max − cur_max))`
  (`update_exp_max_diff` + `update_cur_mm_out`, utils:271/347). The `k_chunk > 0` guard
  (kernel:253) correctly skips the correction on the first chunk, and the `prev`/`cur` alias swap
  (kernel:266-268) leaves exactly one live entry in the `prev` CBs at the end of each row.
* **Scaler.** `scale = 1/sqrt(qEmbd)` is computed once on the host from the *padded* Q head dim
  (`sdpa_fw_program_factory.cpp:294`) — and validation forces padded == logical for Q/K
  (`sdpa_fw_device_operation.cpp:81-82`), so it is the true head dim. Applied exactly once, fused into
  the exp *after* the max subtraction. Since the max is the max of the *unscaled* scores and
  `scale > 0`, `max(scale·x) = scale·max(x)` and the recurrence stays valid.
* **Logsumexp output.** `compute_and_pack_lse` (utils:442) emits `lse = scale·max + log(sum_exp)` where
  `sum_exp = Σ exp(scale·x − scale·max)`, i.e. `lse = log Σ exp(scale·x)` — exactly what the backward
  needs. BF16 storage of `max` (CBs c_8/c_9 are BF16) cancels out because the *same* value appears in
  `exp(scale·(x − m))`, in the cross-chunk correction `exp(scale·(m_prev − m_cur))`, and in
  `scale·m + log Σ`. This looked like a precision bug and is not one.
* **Causal mask.** The writer emits a *pre-transformed* tile (`0.0` on/below the diagonal, `-1e9`
  above — `dataflow_utils.hpp:270`, `fill_causal_mask_tile` uses `col <= row`), stamped onto the
  already-packed FP32 scores via `pack_reconfig_l1_acc(1)` (kernel:178-192). Diagonal chunk and
  position are `q_row_tile / Sk_chunk_t` and `q_row_tile % Sk_chunk_t` (kernel:99-100); tiles strictly
  past the diagonal inside that chunk get the all-`-1e9` tile[1]; tiles before it are left unmasked.
  `num_kv_tiles_to_process = round_up(q_row_tile + 1, Sk_chunk_t)` never overruns because
  `pick_sk_chunk_t` returns a divisor of `St` and this is asserted (`program_factory:377`). Every row
  always retains at least the tile diagonal unmasked, so no row max is `-1e9`.
* **Balanced pairing stays balanced under chunking** — non-obvious and worth recording: row `i`
  processes `ceil((i+1)/Sk)` chunks, and for `Sk | St` the pair total
  `ceil(a/Sk) + ceil((St+1−a)/Sk)` is constant `= St/Sk + 1` for every `a ∈ [1, St]`.
* **Arbitrary mask semantics match the composite reference.** `apply_mask_on_reg` (utils:69) zeroes
  masked entries then adds `(mask − 1)·1e9`, i.e. keep on `1.0`, drop on `0.0` — the same convention as
  `scaled_dot_product_attention_composite`'s `mask*qk + (mask−1)*1e9`
  (`ops/scaled_dot_product_attention.cpp:162-178`).
* **No NaN from the column-0 masking of the LSE tile.** `mask_tile` lowers to a *select*
  (`v_if(is_fp16_zero(mask)) { dst_reg[0] = 0.0f; }`,
  `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_mask.h:21-30`), not a multiply,
  so the `log(0) = −inf` in the non-column-0 lanes is replaced by `0`, not turned into NaN.
* **GQA index arithmetic.** `kv_group_idx = q_head_idx / heads_per_group`,
  `key_offset = (batch·num_of_groups + kv_group_idx)·qWt·Ht`
  (`sdpa_fw_reader_kernel.cpp:130-135`), with `num_of_groups ≡ kNH` — correct for `K` of shape
  `(B, G, S, E)`. The writer's output index `((b·qNH + h)·Ht + s)·vWt` is the exact inverse of the
  same `global_row` mapping.
* **Balanced parallelism covers every row exactly once.** `use_balanced_parallelism` requires
  `St % 2 == 0` (`program_factory:322-323`); with `pairs_per_seq = St/2`, `light = pair_in_seq` and
  `heavy = St − 1 − pair_in_seq` sweep `{0..St/2−1}` and `{St/2..St−1}`. Reader (`:106-113`), writer
  (`:100-107`) and compute (`:370-377`) compute the identical mapping in the identical heavy-then-light
  order. *(Had the `St % 2 == 0` guard been missing, odd `St` would silently drop the middle row —
  `S = 96` → `St = 3` → row 1 never processed. The guard is present in `sdpa_fw`, `sdpa_bw_q` and
  `sdpa_bw_kv`.)*
* **Compile-time and runtime arg agreement, index by index.** Reader host `:545-556` ↔ kernel `:30-44`;
  writer `:565-571` ↔ `:22-34`; compute `:594-606`/`:623-635`/`:651-663` ↔ `get_compile_time_arg_val(0..10)`
  — all three compute lists byte-identical. `TensorAccessorArgs(nullptr)` for an absent mask emits two
  zero words (`tensor_accessor_args.hpp:23-24`, `.cpp:108-110`), so the downstream chained offsets stay
  aligned in `None`/`Causal` mode and the kernel never constructs the accessor. Runtime arg slots match
  in both standard and balanced modes; `override_runtime_arguments` (`:750-774`) refreshes all six
  mutable addresses and correctly leaves the shape-derived counts alone.
* **Circular-buffer ledger balances on every path, including boundaries.** Per row `cb_query`
  ±qWt; per chunk `cb_key` ±`Sk·qWt`, `cb_value` ±`Sk·vWt`, `cb_attn_mask` ±`Sk` (Arbitrary only — the
  two causal tiles stay fronted for the whole kernel and are popped once at `:387-390`).
  `cb_attention_weights` is deliberately single-buffered at *exactly* `Sk_chunk_t` so the `pop +
  reserve` idiom (utils:181-182, kernel:172-174) aliases back onto the same L1 slots — the L1-accumulate
  mask stamp and the in-place exp depend on that, and the factory sizes it correctly (`:439-440`).
  Same for `cb_cur_mm_out` at exactly `vWt` (`:461-462`). No CB tile index can walk off the end:
  every CB's page count is an exact multiple of its pop granularity.
* **Precision config.** `fp32_dest_acc_en = true` (⇒ DST = 4 tiles, `dst_full_sync_en` defaulting to
  false), `math_approx_mode = false`, `block_size = get_block_size(vWt, dst_size−1)` for the SFPU
  sites that need a broadcast scratch register and `pv_block_size = get_block_size(vWt, dst_size)` for
  `matmul_block` which needs none — both guaranteed divisors of `vWt`. `Sk_chunk_t ≤ 4` bounds the
  live DST registers in the chunked exp. HiFi3 on Wormhole to dodge the documented HiFi4 +
  fp32_dest_acc + `matmul_block` hardware bug TT #38306 (`:537-540`), HiFi4 elsewhere.
* **No semaphores, no multicast, no cross-core communication** — each core is fully independent.
* **Program hash** covers everything shape-derived: no custom hash, so the default
  `hash_objects_with_default_seed(type_hash, attrs, tensor_args)` applies and `mask_type` (which is
  baked into kernel `defines` *and* selects the core-split algorithm) is part of the key.
* **Validation** (`device/sdpa_fw_device_operation.cpp`): DEVICE storage, non-null buffer, rank 4,
  TILE, BFLOAT16 (FP32 for intermediates), INTERLEAVED, `S` and Q/K head-dim tile-aligned,
  `q_heads % kv_heads == 0`, `qE == kE`, matching B/S across Q/K/V, mask `(1,1,S,S)`, mask-type/tensor
  consistency, `dropout == 0`. `V`'s inner dim is deliberately free ("DiffVDim") and is correctly
  plumbed end-to-end (separate `vWt` for `cb_value`/`mm_out`/`cb_output`, the reader's `value_offset`,
  the PV in1 index `k·vWt + tile_idx`, the writer's `tiles_per_head`, and the output spec). There is
  **no upper bound on head_dim** in any of the four ops; a head_dim large enough to overflow L1 fails
  loudly at CB creation rather than corrupting (e.g. `d = 1024, Sk_chunk_t = 4` → ~1.55 MB of CBs →
  `TT_FATAL`).

Robustness items that are *not* bugs are in *Other Potential Issues* (#1 Wormhole BF16 scale split,
#3 preallocated-output validation, #10 default-init `kernels`, #14 mask wait-count, #17 row-max headroom).

---

## 2. `metal/ops/sdpa_bw` (Q kernel and KV kernel)

**Verdict: no issues found in either half.** The most serious problem in this area is a *test-coverage*
one (GQA backward is entirely disabled), not a code defect.

The kernels implement the standard flash-attention backward:

```
P  = exp(scale·QKᵀ + mask − lse)     recomputed from the saved FP32 lse
u  = rowsum(dO ⊙ O)                  ("u_scaler", computed once in the Q pass, flushed to DRAM)
dP = dO Vᵀ
dS = P ⊙ (dP − u) · scale
dQ = dS K ,  dK = dSᵀ Q ,  dV = Pᵀ dO
```

### What was verified

* **`P` recompute is consistent with what the forward actually wrote.** `apply_softmax_statistics_on_dst`
  (utils:107-129) computes `exp(scores − lse)` on DST with the lse column-broadcast; the backward scales
  the raw scores by `scale` *before* subtracting `lse` (`sdpa_bw_q_compute_kernel.cpp:146-154`,
  `sdpa_bw_kv_compute_kernel.cpp:145-153`). Given the forward's `lse = scale·max + log Σ exp(scale·(x−max))`,
  this reduces to `exp(scale·x − scale·max)/Σ` — identical to the forward's `P`. The forward writes the
  lse into column 0 only (masked with the ones-column tile) and the backward reads it with
  `unary_bcast<BroadcastType::COL>` — the right pairing.
* **`u = rowsum(dO ⊙ O)` over the correct axis and extent.** `compute_u_scalar_row`
  (utils:159-217) accumulates the elementwise product of all `vWt` head-dim tiles into one DST tile,
  then matmuls against the ones-column tile from `fill_matmul_row_reduce_tile`
  (`dataflow_utils.hpp:189-201`, `B[k][0] = 1 ∀k`) to get a true row sum. Written to both the local CB
  and the DRAM `u_scaler`.
* **Scale applied exactly once.** It appears on the recomputed score (required to match the forward's
  `lse`) and once on `dS` (`compute_grad_scores`, utils:288 `mul_unary_tile(grad_reg, scaler_bits)`).
  `update_grad_key` applies none — it multiplies `dSᵀ` by the raw `cb_query`. `update_grad_value`
  contains no scaler at all, and `cb_attention_weights` already holds the normalised `P`. So
  **`dK` is scaled once, `dV` not at all** — matching the reference
  `dL_dK = (dS·scale)ᵀ @ query`, `dL_dV = Pᵀ @ dO` (`scaled_dot_product_attention.cpp:208-229`).
  The `scaler_bits` parameters threaded into `compute_u_scalar_row` and `compute_grad_attn_weights` are
  *dead parameters*, verified by full-body read — not extra multiplications. `scale` is derived from
  the **Q/K** head dim, not V's, which is correct under DiffVDim.
* **Transposes are on the right operand.** `dV = Pᵀ dO`: `transpose_tile_fpu(cb_attention_weights, …)`
  then `matmul_tiles(cb_transpose_wh, cb_grad_output, …)`. `dK = dSᵀ Q`:
  `transpose_tile_fpu(cb_grad_scores, …)` then `matmul_tiles(cb_transpose_wh, cb_query, …)`.
  `S = QKᵀ` and `dP = dO Vᵀ` use `matmul_init(..., /*transpose*/1)`, which transposes `in1`
  (`matmul.h:97`) — the right operand in both cases, and `matmul_tiles` itself takes no transpose
  argument so there is no conflicting default.
* **Accumulation vs overwrite.** `update_grad_query`/`_value`/`_key` use packer L1-accumulate with
  `do_accumulate = (h > 0)` in the Q pass and `do_accumulate = (q_idx > 0 || head_idx > 0)` in the KV
  pass. `h = 0` / `(head 0, q 0)` always executes, so the accumulator is always initialised before use;
  `pack_reconfig_l1_acc(true/false)` is strictly paired and provably off by the time
  `pack_tiles_to_output` runs, so the final write is a **store**. Every `(b, g, s_tile)` output row is
  written exactly once, so a preallocated gradient tensor is **overwritten, not accumulated into** —
  which is what the ring caller relies on.
  The L1-accumulate idiom depends on an *undocumented* invariant: `cb_grad_query_accum`,
  `cb_grad_value_accum` and `cb_grad_key_accum` must be sized *exactly* `qWt`/`vWt`/`kWt` pages so that
  `cb_push_back` wraps `fifo_wr_ptr` back to the buffer base
  (`tt_metal/hw/ckernels/wormhole_b0/metal/llk_io/llk_io_pack.h:84-89`). They are
  (`sdpa_bw_q_program_factory.cpp:384-386`, `sdpa_bw_kv_program_factory.cpp:352-356`). Double-buffering
  any of them would silently reduce `dQ` to the last K/V block's contribution.
* **GQA group-sum.** In the KV pass `heads_per_group` is the *outer* loop, so all query heads sharing a
  K/V head land in one accumulator; output specs are `key/value.logical_shape()` = `(B, G, S, D)`,
  matching `sum_over_groups` in the composite reference. Reader Q/dO/lse/u_scaler offsets are all
  `(batch·qH + group·hpg + q_head_idx)`-consistent, and the reader streams **head-outer, q-inner**
  (`sdpa_bw_kv_reader_kernel.cpp:166-196`) exactly matching the compute kernel's loop nesting
  (`sdpa_bw_kv_compute_kernel.cpp:119-122`). *(This is the code path with zero executing test coverage
  — see Finding 5.)*
* **Causal bounds, both directions, no off-by-one.** Q pass:
  `num_kv_tiles_to_process = q_row_tile + 1`, diagonal at `h == q_row_tile`
  (`sdpa_bw_q_compute_kernel.cpp:117-118, 142-143`). KV pass: `q_start_tile = k_row_tile`,
  `num_q_tiles = Ht − k_row_tile`, diagonal at `h == k_row_tile`
  (`sdpa_bw_kv_compute_kernel.cpp:109-117, 141-143`) — exactly the `q_idx ≥ k_idx` half, with
  `1 ≤ num_q ≤ Ht` at both ends. **Mask orientation** is the same in both passes because the score tile
  is (query rows × key cols) either way, and `fill_causal_mask_tile` emits `mask[row,col] = 1 iff
  col ≤ row` — so no mask transpose is needed. Self-attention on the diagonal is kept, matching the
  test reference's `xt::tril`.
* **Mask convention matches the forward.** The bw writers emit a *1/0* causal tile
  (`generate_causal_mask_tile`, `sdpa_bw_q_writer_kernel.cpp:32`, `sdpa_bw_kv_writer_kernel.cpp:31`),
  which is what the bw `apply_mask_on_reg` expects (utils:39-70: `mask_tile` → scale →
  `+(mask−1)·INF`). Masked entries end at `−1.7014e38`, then `exp(−1.7e38 − lse) = 0`, numerically
  identical to the forward's `exp(scale·(−1e9 − max)) = 0`.
  **No `0 × inf` NaN:** `hal::get_inf()` is a *large finite* float `1.7014e+38`
  (`tt_metal/llrt/hal/tt-1xx/wormhole/wh_hal.cpp:83`), not IEEE infinity, so the `0.0 × INF` that
  `apply_mask_on_reg` performs on every *kept* lane yields `0.0`. (This is a latent landmine — see
  Other Potential Issues #12.)
* **Arbitrary-mask indexing.** Q pass reads `mask[q_row_tile·Ht + h]`
  (`sdpa_bw_q_reader_kernel.cpp:152,173`); KV pass reads `mask[h·Ht + k_row_tile]`
  (`sdpa_bw_kv_reader_kernel.cpp:163,178`) — both address mask tile `(query, key)`, correct for the
  transposed iteration order.
* **`u_scaler` handoff, producer to consumer.** Producer: FLOAT32, TILE, DRAM-interleaved,
  `(1,1,B·qNH·S,32)`, one page per q row-tile at index `(b·qNH + head)·St + s_tile`
  (`sdpa_bw_q_writer_kernel.cpp:50`). Consumer: the KV reader reads the *identical* index
  (`sdpa_bw_kv_reader_kernel.cpp:94,114/193`) into an FP32 CB, and the KV device op re-validates
  FLOAT32/TILE/shape. The value lives in **column 0 only**, and both sides consume it via
  `sub_tiles_bcast_cols` — `BroadcastType::COL` replicates column 0 across the k-columns, which is the
  correct axis since `u` is a per-*query-row* scalar and `dP` is (q-rows × k-cols). The Q→KV dependency
  is safe because `sdpa_bw.cpp:23-27` enqueues them in order on the same command queue.
* **CB ledgers balance on every iteration and boundary** in both halves, and every CB's page count is
  ≥ the maximum simultaneously-live tile count. I traced the balanced-parallelism prefetch pattern
  (`read_row(heavy)` then `read_row(light)`, identical in reader/compute/writer) and found no circular
  wait. `pack_tiles_to_output` (`metal/common/compute_utils.hpp:209-227`) both pushes the output and
  pops the accumulator, so the ledger closes across rows.
* **Compile-time and runtime arg indices match one-by-one** in both halves, for group 1, group 2 and the
  balanced variant, including the `TensorAccessorArgs` chaining with a null mask buffer.
  `override_runtime_arguments` patches every mutable address (Q half: 7 reader + 2 writer, including
  `grad_query` and `u_scaler`; KV half: including `u_scaler`, `grad_key`, `grad_value`).
* **Work partitioning.** `split_work_to_cores` (default `row_wise = false` = column-major) matches the
  factories' `core = {i / num_cores_y, i % num_cores_y}` enumeration exactly, including the group-1 /
  group-2 continuation. `work_units < num_cores` yields one row per core with an empty group 2 (and
  `compute_group_2` is only created when non-empty). `work_units ≥ num_cores` with a remainder gives
  group 1 = `units % cores` cores at `floor+1` and group 2 at `floor ≥ 1` — never zero. Note the KV
  pass partitions over `NC = kB·kNH`, so under GQA it has `heads_per_group`× fewer work units than the
  Q pass (e.g. `B=1, q_heads=8, kv_heads=1, S=512` → 16 units vs 128) — correct, but the most likely
  under-utilisation case.
* **Validation** (both ops): shape agreement across `grad_output`/`attn_output`/Q/K/V, BFLOAT16 inputs,
  FP32 TILE INTERLEAVED `intermediates` of shape `(B, q_heads, S, 32)`, FP32 `u_scaler` of shape
  `(*, B·qH·S, 32)`, tile-alignment of `S` and Q/K head dim (V free), `q_heads % kv_heads == 0`,
  `kH == vH`, `qE == kE`, mask shape/type consistency, `dropout == 0`. Negative tests exist for most of
  these (`tests/ops/sdpa_bw_op_test.cpp:968-1125`).

---

## 3. `metal/ops/ring_sdpa_fw`

`ring_sdpa_fw` owns **no kernels**. It is a mesh-workload wrapper that, per mesh coordinate, decides
whether that device participates at this ring step and with which effective mask, then calls
`sdpa_fw::device::SDPAForwardProgramFactory::create()`.

**Verdict: the ring *forward* algorithm is correct; the *op wrapper* has a real validation hole
(Finding 3) plus two lower-severity issues.**

### Verified correct

* **Ring schedule.** `get_device_execution_info` (`device/ring_sdpa_fw_program_factory.cpp:25-58`):
  for Backward rotation `src = (d + step) % ring_size`; `src == d` → Causal (diagonal chunk),
  `src < d` → None (fully-visible earlier chunk), `src > d` → skip. This matches `ring_shift`'s actual
  data movement — a Backward shift sends device `idx`'s data to `idx − 1`
  (`ttnn_fixed/distributed/ttnn_ops.cpp`, `target_idx = forward ? (idx+1)%R : (idx+R−1)%R`), so after
  `s` shifts device `d` holds the chunk originally owned by `(d + s) % R`. ✔
* **The online-softmax merge in the caller is correct.** `ops/distributed/ring_attention_sdpa.cpp:135-147`
  implements the standard stable logaddexp merge and
  `output_accum = output_accum·w_old + O_j·w_new`, which telescopes to `O = (Σ_all exp(s_k) v_k)/Z_total`
  — exactly full-sequence attention. The `ttnn::copy(no_contrib_intermediate, intermediate_tensor)` at
  `:110-112` gives skipped devices `lse = −inf` so their (stale but finite) `output_tensor` is
  multiplied by `exp(−inf − x) = 0`.
* **`step` is part of the program cache key**, so each ring step gets its own cached `MeshWorkload`
  with its own device-participation set and its own `CAUSAL_MASK`/`None` defines
  (`ring_sdpa_fw_device_operation.cpp:66-78`).
* **A mesh coordinate with no program does not hang.** `fd_mesh_command_queue.cpp:562-569` →
  `write_go_signal_sequences_to_unused_sub_grids` (`:1226-1255`) emits a bare go-signal for every
  device not covered by a program.

### Finding 3 (High) — the ring ops bypass all `sdpa_*` validation

`device/ring_sdpa_fw_device_operation.cpp:14-22` is the *entire* validation:

```cpp
TT_FATAL(tensor_args.query.device() != nullptr, "Query tensor must be on device");
TT_FATAL(tensor_args.key.device()   != nullptr, ...);
TT_FATAL(tensor_args.value.device() != nullptr, ...);
TT_FATAL(attrs.ring_size > 0, "Ring size must be > 0");
TT_FATAL(attrs.step < attrs.ring_size, "Step must be < ring_size");
```

and `device/ring_sdpa_fw_program_factory.cpp:119` calls `SDPAForwardProgramFactory::create(...)`
**directly**, never `SDPAForwardDeviceOperation::validate_on_program_cache_miss`. The ring backward ops
are worse still — `ring_sdpa_bw_q_device_operation.cpp:18-23` and `..._kv_...:18-23` check only
*query is on a device* plus the two ring bounds, and neither bw factory even bounds-checks `ring_axis`
(only the fw factory does, at `ring_sdpa_fw_program_factory.cpp:85`).

So none of: dtype, TILE layout, rank 4, INTERLEAVED, `S % 32`, Q/K head-dim tile alignment,
`q_heads % kv_heads == 0`, `qE == kE`, or the FP32 `intermediates`/`u_scaler` shape checks apply on the
ring path. The only surviving guards are the ones physically inside the sdpa program factories
(`physical_volume % TILE_WIDTH`, `St % Sk_chunk_t`, buffers-must-be-DRAM).

**Concrete consequence — non-tile-multiple `S_local`.** `ParallelismContext` sets
`cp_size = mesh_shape[cp_axis]` (`autograd/auto_context.cpp:189-191`), so with the in-tree test mesh
`MeshShape(8,4)` + `enable_cp` on axis 0, `ring_size = 8` and `S_local = seq_len / 8`. For
`seq_len = 128` (used by 5 of the 9 ring tests) that is **`S_local = 16` — half a tile.**
`sdpa_fw` would have rejected this (`check_tile_aligned`, `sdpa_fw_device_operation.cpp:69-83`);
the ring path accepts it, `St = padded_S/32 = 1`, and the kernel processes a full 32-row tile.
For the *diagonal* chunk the causal mask hides the padded columns (row `i < 16` only attends columns
`≤ i`), but for every `src < d` chunk the effective mask is `None`, so all 32 key columns participate —
**the 16 zero-filled padding rows of K become 16 extra attention keys** with score `q · 0 = 0`. They
contribute nothing to the numerator (V's padding is also zero) but they *do* inflate `Z_j` and hence
`lse_j`, scaling the chunk output and its merge weight down. The error is
`Σ_pad exp(−(max − 0)·scale) / Z_real`: negligible for the tests' `U[0,2]` inputs (scores ≈ 8, so
≈ 1e-4 relative) but **order-unity for zero-mean activations**, where a zero key scores right in the
middle of the score distribution — i.e. exactly the regime real training runs in.
*Residual uncertainty:* this rests on tile padding being zero-filled on host upload, which is the
standard tt-metal tilization behaviour but which I did not trace to the byte level.

**Fix direction:** have the ring ops call the wrapped op's `validate_on_program_cache_miss` (or
replicate the checks), and add `TT_FATAL(ring_size == mesh_shape[ring_axis])`.

### Finding 9 (Low) — the custom program hash is narrower than the default it replaces

`ring_sdpa_fw_device_operation.cpp:66-78` hashes `ring_size, ring_axis, step, mask_type,
ring_direction, query.logical_shape(), query.dtype(), key.logical_shape()`. The default reflection hash
it replaces would also have covered `value`'s spec, every tensor's memory config/layout, and the
preallocated output/intermediate specs. `vWt` drives CB sizes and compute compile-time args, so two
calls differing only in V's inner dim (the supported DiffVDim case) or in memory config collide onto one
cached program. Separately, *defining* a custom hash makes `compute_mesh_workload_canonical_key` return
only the op-name prefix (`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:1024-1028`), so this op opts
out of the 64-bit-collision → rebuild safety net that issue #45821 added. Not reachable from
`ring_attention_sdpa` today (shapes are constant across the loop).

### Shared with `ring_sdpa_bw` (Medium) — `tensor_coords` ignored

All three ring factories iterate `ttnn::MeshCoordinateRange(mesh_shape)` and never look at the
`tensor_coords` parameter (`ring_sdpa_fw_program_factory.cpp:91`, `ring_sdpa_bw_q_program_factory.cpp:49`,
`ring_sdpa_bw_kv_program_factory.cpp:48`). Benign today because every ttml ring tensor is full-mesh, so
the framework's `tensor_coords` *is* the whole mesh (`ttnn/api/ttnn/device_operation.hpp:316-327`). If a
sub-mesh tensor ever reaches these ops, `MeshWorkloadImpl::add_program` accepts the over-coverage
silently and programs would be dispatched to devices holding unrelated memory. Sibling ttml ops in the
same directory do this correctly — `select_target_logit_program_factory.cpp:211,225` and
`subtract_at_target_program_factory.cpp:218,233` intersect with `tensor_coords.ranges()`.

---

## 4. `metal/ops/ring_sdpa_bw`

Like the forward, `ring_sdpa_bw` owns no kernels; `ring_sdpa_bw_q` / `ring_sdpa_bw_kv` wrap
`SDPABackwardQProgramFactory` / `SDPABackwardKVProgramFactory` per mesh coordinate.

### Finding 1 (Critical) — the ring backward's `D` term is per-chunk instead of global ⇒ wrong `dQ`, `dK`

**Where:** `/Users/jmalone/work/tt-metal/tt-train/sources/ttml/ops/distributed/ring_attention_sdpa.cpp:213-248`
(the caller that drives `ring_sdpa_bw`).

**What the code does.** For each ring step `j`, in reverse order, it re-runs the *per-chunk* forward, then:

```cpp
// :227-232
ttnn::Tensor lse_j       = ttnn::slice(step_intermediate, lse_start, lse_end, slice_step);
ttnn::Tensor step_weight = ttnn::exp(ttnn::subtract(lse_j, final_lse));       // = w_j = Z_j / Z_total
ttnn::Tensor scaled_grad_output = ttnn::multiply(grad_output, step_weight);   // = w_j · dO
// :234-248
ring_sdpa_bw(scaled_grad_output,
             step_output,        // = O_j   (per-chunk output)
             query_tensor, k_current, v_current,
             step_intermediate,  // = L_j   (per-chunk logsumexp)
             ...);
```

**Root cause.** The flash/ring backward requires `dS_k = p_k · (dO·v_k − D)` with
**`D = rowsum(dO ⊙ O_global)`**. Because `sdpa_bw` derives `u_scaler` from *its own arguments* —
`u = rowsum(grad_output ⊙ attn_output)`, `sdpa_bw_compute_utils.hpp:159-217`, consumed at
`sdpa_bw_q_compute_kernel.cpp:106-113` — feeding it `(w_j·dO, O_j)` yields
`u_j = w_j·rowsum(dO ⊙ O_j)`, which is only the **j-th term** of
`D_global = Σ_i w_i·rowsum(dO ⊙ O_i)`. Equivalently: scaling `dO` by `w_j` and treating `w_j` as a
constant drops the gradient path through the online-softmax merge weights, and that dropped path *is*
exactly the missing `D` correction.

Working the algebra through (the `P_local · w_j = p_k` factor cancels the local normaliser):

| quantity | code produces | truth | error |
|---|---|---|---|
| `dV_k` | `p_k · dO` | `p_k · dO` | **0 — exact** |
| `dS_k` | `scale·p_k·(dO·v_k − dO·O_j)` | `scale·p_k·(dO·v_k − dO·O)` | `scale·p_k·(dO·(O − O_j))` |
| `dQ`, `dK` | ← wrong `dS` | | non-zero |

A useful invariant that breaks: `Σ_k dS_k = 0` holds per row for the true gradient; for the computed one
it does not.

**Trigger.** Any `ring_size > 1` where a device's Q rows draw on more than one K/V chunk. Under the
causal schedule that is every device except ring id 0 (which only ever executes step 0, so
`O_global == O_0` and the bug vanishes there — confirmed in simulation: device-0 `dQ` error is exactly
`0.000e+00`). `ring_size == 1` is exactly correct, which is why the non-ring path is unaffected.

**Concrete wrong value.** Minimal case `ring_size = 2, B = H = 1, d = 1`, two keys (one per chunk),
non-causal: `q = [1]`, `k = [[0],[ln2]]`, `v = [[1],[0]]`, `dO = [1]`. Then `p = (1/3, 2/3)`,
`O = 1/3`, `D_global = 1/3`. Truth: `dS = (+2/9, −2/9)`, `dQ = −0.154033` (confirmed by central finite
difference of `Σ dO⊙O`). Code: `O_0 = v_1`, `O_1 = v_2`, so `dP − u ≡ 0` and it produces
`dS = (0, 0)`, **`dQ = 0`, `dK = (0, 0)`**; `dV = (1/3, 2/3)` is exact.
Non-degenerate float64 simulation of the exact code path: at `ring_size = 2, d = 4, 4 keys/chunk`,
`max|dQ err| = 1.19e-1` against `‖dQ‖∞ = 0.85`; at `ring_size = 4`, `4.2e-1`; `dV` error `1.1e-16` at
every ring size; at `ring_size = 1` the error is exactly `0`. Causal, `ring_size = 2, S = 8, d = 4`:
device-1 `dQ` max error `5.89e-1` against `‖dQ‖∞ = 0.79` (~74 %).

**Magnitude in practice.** There is a partial first-order cancellation in `dQ` but **not** in `dK`.
Writing `a_j = dO·(O − O_j)`, the identity `Σ_j w_j a_j = 0` holds exactly, so the `dQ` error reduces to
a covariance `scale · Σ_j w_j a_j (K̄_j − K̄)` that shrinks when chunk mean-keys are similar. The `dK`
error, `scale · p_k · a_{j(k)} · q`, is summed over query rows with no such constraint and accumulates
coherently. **This predicts precisely the asymmetry the test author documented and attributed to
precision** — `tests/ops/distributed/ring_sdpa_test.cpp:408-413`:

```cpp
// K is much less accurate than dQ and dV. Relative error is better though.
// ...
auto katol = 3.5;
EXPECT_TRUE(xt::allclose(ref_grads.dK, gathered_dK, rtol, katol))
```

A `dV` that is exact, a `dQ` that is close, and a `dK` that needs a 7× looser tolerance is the exact
signature of this defect.

**Why no test catches it.** Simulating each backward test's exact configuration (causal,
`ring_size = 8`, `d = 64`, `U[0,2]` inputs) in exact arithmetic, the systematic error is 2–15 % but
`xt::allclose(a, b, rtol, atol)` passes at `rtol = 1e-2, atol = 5e-1` / `katol = 3.5` in every case —
*before* any hardware noise. For `seq_len = 128` the `dQ` assertion is outright vacuous:
`xt::allclose(ref_dQ, zeros, 1e-2, 5e-1)` also returns true, i.e. it would pass if the kernel returned
all-zero query gradients. (And per Finding 2 those tests abort before they get that far anyway.) The one
test with tight tolerances that *would* catch it, `SDPABackwardTest.NIGHTLY_RingAttentionMergeSimulation`
(`tests/ops/sdpa_bw_op_test.cpp:1141`), reproduces this exact algorithm on a single device with
`atol = rtol = 3e-2` and compares `ring_dQ/dK/dV` against full-sequence `sdpa_bw` — but it opens with an
unconditional `GTEST_SKIP()` at `:1142-1143`.

**Fix direction (not applied — this is an inspection-only run).** Pass the *global* quantities and an
*unscaled* `dO`: `attn_output = out->get_value()` (the merged `output_accum`), `intermediates` =
`final_lse` broadcast into a `(B,H,S,32)` FP32 tile, `grad_output` unscaled. Then inside `sdpa_bw`:
`P = exp(s_j − L_global) = p_k` — which already carries the `w_j` factor, so `dV = Pᵀ dO` stays exact —
`dP = dO·v_k`, and `u = rowsum(dO ⊙ O_global) = D_global`. All four gradients then come out correct with
no new plumbing. Validate by un-skipping `NIGHTLY_RingAttentionMergeSimulation`, which needs only a
single chip.

**Residual uncertainty.** The algebra and the numeric counterexample are exact and derived from the
kernel source; what I cannot do without hardware is confirm the *observed* on-device magnitude, which
will also carry bf16/TF32 noise on top of the systematic term. I also could not confirm whether the
Galaxy ring tests currently pass or fail — only that this defect alone would not make them fail.

### Finding 6 (Medium) — the backward loop reads uninitialised device memory

`ring_attention_sdpa.cpp:181-187` allocates the recompute buffers with `ttnn::empty_like` / `ttnn::empty`
and — unlike the forward loop, which re-seeds `intermediate_tensor` with a `−inf` "no contribution" tile
every step (`:110-112`) — **never re-initialises them inside the loop**. Under the causal schedule device
`d` skips step `s` whenever `s > 0 && d + s < ring_size`, so on the `MeshShape(8,4)` config device 0
never executes the recompute for 7 of the 8 backward steps. On those devices `lse_j` at `:227` is
uninitialised FP32 DRAM, `step_weight = exp(garbage)` can be `inf`/`NaN`, and `scaled_grad_output` is
`NaN`. It is inert *only* because the very same predicate makes `ring_sdpa_bw_q`/`_kv` emit no program
there and `grad_{Q,K,V}_step` are explicitly re-zeroed at `:202-207`. That safety rests on two
byte-identical copies of `get_device_execution_info` (`ring_sdpa_fw_program_factory.cpp:25-58` and
`ring_sdpa_bw_factory_utils.hpp:14-47`) staying in sync, and would break the moment anything downstream
(a gradient all-reduce, say) consumed `scaled_grad_output`. Mirror `:110-112` into the backward loop.

### Finding 7 (Medium) — `ring_size` vs `mesh_shape[ring_axis]` is never validated

Only `ring_size > 0` and `step < ring_size` are checked. `ring_shift` derives its own ring size
independently from the mesh (`ttnn_fixed/distributed/ttnn_ops.cpp`,
`ring_size = mesh_shape[cluster_axis]`), so the two can disagree.

* `ring_size < mesh_shape[axis]` (e.g. axis of 4, `ring_size = 2`): device 2 at step 0 computes
  `src = (2+0) % 2 = 0 < 2` → `{execute, None}` — **full attention on its own diagonal chunk**, where it
  should have been causal. Devices 2 and 3 never skip and double-count. Silently wrong, no assert.
  Meanwhile K/V rotate with period 4 while the mask schedule assumes 2.
* `ring_size > mesh_shape[axis]` (axis of 2, `ring_size = 4`, step 2): both devices skip → empty
  `MeshWorkload` → `TT_FATAL` at `tt_metal/distributed/fd_mesh_command_queue.cpp:389`.

Not reachable through `ring_attention_sdpa` (where `cp_size == mesh_shape[cp_axis]` by construction), but
fully reachable through the public `ttnn::prim::ttml_ring_sdpa_fw` / `_bw_q` / `_bw_kv` entry points.

### Finding 8 (Low) — the backward closure is not re-entrant

`ring_attention_sdpa.cpp:160-170` declares the grad function `mutable` and captures `k_current` /
`v_current` **by value**, then rotates them Forward inside the loop (`:257-268`). After the loop they sit
at the step-0 position, but the loop *begins* at step `ring_size − 1` and expects them at the
step-`R−1` position. A second `backward()` on the same graph — gradient accumulation over a retained
graph — would pair every step with the wrong K/V chunk. Untested; no in-tree caller does this today.

### Verified correct in the ring backward

* **K/V and gradient ring alignment.** Forward performs `R − 1` Backward shifts, leaving `k_current` at
  the step-`R−1` position — exactly where the reverse loop starts. Each Forward shift then walks it back
  one step. `grad_K_accum`/`grad_V_accum` are shifted Forward alongside, so after step `s` the
  accumulator on device `d` holds gradient for chunk `(d + s − 1) % R`, matching the K/V that arrive for
  step `s − 1`; after step 0 (no shift) it holds chunk `d` — the device's own K/V. ✔
* **Skipped devices contribute zero**, because `grad_{Q,K,V}_step` are re-zeroed each iteration
  (`:202-207`) and the skipped device's program is absent, so the preallocated buffers keep those zeros.
* **`step` is in the program hash** for both bw ops. They define no `compute_program_hash`, so the default
  reflection hash applies (`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:997-1002` →
  `tt_stl/tt_stl/reflection.hpp:1418-1424`, gated by `ttsl::concepts::Reflectable`,
  `tt_stl/tt_stl/concepts.hpp:15-17`), and `RingSDPABwQParams`/`RingSDPABwKVParams` are plain aggregates
  whose five fields — including `step` — are all hashed member-by-member. Enums hash via `std::hash<E>`
  (`reflection.hpp:1309-1313`). A non-reflectable struct would be a `static_assert`, not a silent
  constant. **The "cached step-N workload silently reused at step M" scenario cannot happen.**
* **Every volatile buffer address is refreshed on a cache hit**, including the freshly-allocated per-step
  `u_scaler` (`ring_sdpa_bw_q_device_operation.cpp:57`) and the per-iteration `scaled_grad_output` /
  `step_output` / `step_intermediate` (`sdpa_bw_q_program_factory.cpp:670-705`,
  `sdpa_bw_kv_program_factory.cpp:649-682`).
* **`MeshCoordinateRange{c}` (fw) and `{c, c}` (bw) are equivalent** —
  `tt_metal/common/mesh_coord.cpp:254`, the single-argument constructor sets `start_ = end_ = coord`.

---

## 5. Test coverage

### Finding 2 (High) — every ring test aborts before it reaches a kernel

`ring_attention_sdpa` refuses any non-null mask once CP is enabled:

```cpp
// sources/ttml/ops/distributed/ring_attention_sdpa.cpp:56-58
TT_FATAL(!mask.has_value(),
         "Non-causal mask is not supported in CP mode for now, pass nullopt if you want to use causal mask");
```

but `TestRingAttention` builds a mask whenever `use_mask` is set and passes it in:

```cpp
// tests/ops/distributed/ring_sdpa_test.cpp:330-340
if (use_mask) { ... mask_tensor = autograd::create_tensor(mask_tt); }
auto output_tensor = ops::distributed::ring_attention_sdpa(
    query_tensor, key_tensor, value_tensor, mask_tensor, ttml::metal::AttentionMaskType::Causal);
```

All 9 tests pass `use_mask = true` (`:421-517`), and the fixture enables CP with `cp_size = 8`
(`:41-47`), so the early fallback at `:45-48` is not taken. `git show ff1cad60ce9` confirms **both the
`TT_FATAL` and the mask-passing test helper landed in the same commit** ("[tt-train] ring attention
(#36659)", 2026-03-03) — these tests have never been able to pass. They are additionally gated on
`check_32_chips()` (`:29-33, 56-60`) and no tt-train CI job targets a 32-chip SKU, so they report as
SKIPPED rather than failing, which is why nobody has noticed.

Combined with the unconditional `GTEST_SKIP()` on the single-device ring simulation
(`tests/ops/sdpa_bw_op_test.cpp:1142`), **the ring attention path currently has zero executing numeric
coverage anywhere.**

### Finding 4 (Medium) — Q, K, V and `dO` are the same random data

`run_sdpa_test` (`tests/ops/sdpa_fw_op_test.cpp:493-508`) and `run_sdpa_backward_test`
(`tests/ops/sdpa_bw_op_test.cpp:547-567`) draw **one** `seed = rng()` and reuse it for Q, K, V and
(backward) `grad_output`. `make_uniform_xarray` → `fill_uniform` → `parallel_generate`
(`sources/ttml/test_utils/random_data.hpp:20-50`, `core/random_parallel.hpp`) is deterministic per
`(seed, flat index)` — the chunk seed is `base_seed + chunk_id·CHUNK_SIZE` with a *fixed* `CHUNK_SIZE`,
explicitly so the output is independent of thread count — so two arrays built from the same seed agree
element-for-element at every flat index. Where the shapes match (which is most configs, including every
PR-CI one), that means **`Q ≡ K ≡ V` exactly**, and in the backward **`dO ≡ V` exactly**.
Consequences: `QKᵀ` is symmetric; the `PV` matmul cannot distinguish K from V; `dP = dO Vᵀ` becomes
`V Vᵀ`. Any operand-swap or aliasing bug is invisible, and the float reference consumes the same aliased
inputs so it cannot separate them either. One-line fix: draw a fresh `rng()` per tensor (expect some
tolerances to need re-tuning once the operands actually differ).

### Finding 5 (Medium) — GQA backward has no executing coverage

Every backward config with `num_query_heads != num_kv_heads` is `DISABLED_`:
`sdpa_bw_op_test.cpp:742` (8/2), `:759` (32/4), `:805` (8/2), `:914` (8/2). GQA *forward* is covered
(`sdpa_fw_op_test.cpp:702, 715, 728, 937`), which makes the asymmetry easy to miss. The `heads_per_group`
accumulation in `sdpa_bw_kv` — the `dK`/`dV` group-sum — is therefore exercised by nothing, in PR CI or
nightly.

### Other gaps

* **What actually runs in PR CI.** `--gtest_filter="-*NIGHTLY*"` on `bh_p100`
  (`tests/pipeline_reorg/train_unit_tests.yaml`, `train_merge_gate_tests.yaml`). After removing
  `DISABLED_`, `NIGHTLY_`, and the skipped suites, **the only backward-numerics test that executes in PR
  CI is `SDPABackwardTest.DiffVDim_SingleTile` (B=1, H=2, S=32)** — which is also a config where
  `Q ≡ K` and `dO ≡ V`.
* **Balanced parallelism is never exercised in PR CI.** It needs
  `Causal && St%2==0 && NC·St/2 >= num_cores`; the largest PR-CI config yields 8 pairs against ≥64 cores.
  Likewise `core_group_2` (the remainder-core path in `split_work_to_cores`) is never hit — every PR-CI
  config has fewer work units than cores, so there is a single core group with no remainder.
* **No non-tile-multiple `S`, no non-power-of-2 `S` or head_dim** anywhere; `S ∈ {32,64,128,256,512,1024}`
  and head_dim `∈ {16,32,64,128}`. Non-tile-aligned head_dim appears only as a *negative* test
  (`Validation_RejectsPaddedQK`, `sdpa_bw_op_test.cpp:1108`). head_dim > 128 is never tested; head_dim
  < 32 only for V.
* **No program-cache reuse test** for SDPA — nothing calls the ops twice with a different `mask_type`,
  head_dim, or ring step in one process and checks the second result. `ring_sdpa_test.cpp:498
  CacheTestBackward` is named for it but duplicates another config with no cache assertion.
* **No gradient-accumulation test.** No test calls `backward()` twice or uses a tensor in two attention
  calls, so `Tensor::add_grad`'s accumulate branch is never exercised through SDPA — and Finding 8 (the
  non-re-entrant ring closure) is exactly what such a test would catch. No C++ test anywhere calls
  `ttml::ops::scaled_dot_product_attention` and checks numerics; the only enabled test that goes through
  the autograd wrapper at all is `tests/python/test_deepseek_mla_sdpa.py:138`.
* **Only lower-triangular masks are ever constructed**, including for the "Arbitrary" path — so a kernel
  that ignored the mask tensor and generated causal on-chip would pass every Arbitrary test. No
  fully-masked row, no sliding-window / padding / random mask. Arbitrary-mask *backward* numerics never
  run in PR CI at all.
* **Assertion strength.** `xt::allclose(a,b,rtol,atol)` in this xtensor build is
  `|d| <= atol || |d| <= rtol·max(|a|,|b|)` — an **OR**, strictly looser than numpy's
  `atol + rtol·|b|`. The forward test also *skips* its float ground-truth comparison entirely when the
  bf16 composite drifts more than 10× tolerance (`sdpa_fw_op_test.cpp:572-593`), degrading to
  kernel-vs-composite — and both share the same mask convention, so a shared convention error is
  invisible. `sdpa_fw_op_test.cpp:567,573,577,581,586,591` also pass `(atol, rtol)` into the
  `(rtol, atol)` parameter slots; benign only because no config sets them differently. The backward
  test's composite cross-checks are computed but commented out (`sdpa_bw_op_test.cpp:688-690`).
  On the plus side, the backward test *does* compare `dQ`, `dK`, `dV` separately and elementwise against
  an independent pure-float xtensor reference (`:669-671, 680-682`) with NaN/Inf guards — that part is
  sound; the problem is which configs reach it.

---

## Other Potential Issues (plausible / latent, not proven defects)

1. **Wormhole forward/backward scale mismatch.** On Wormhole the forward's fused scale+exp multiplies by
   a **BF16** copy of `1/sqrt(d)` (`sdpa_exp_tile_scaled` → `mul_then_sfpi_exp`,
   `metal/common/sdpa_compute_utils_common.hpp:172-185`), while the emitted LSE
   (`sdpa_compute_utils.hpp:463`) and the entire backward (`sdpa_bw_q_compute_kernel.cpp:147`,
   `sdpa_bw_q_program_factory.cpp:277`) use the **FP32** scale. So the backward reconstructs
   `P_bw = exp(scale_fp32·(S−m))/Σ` where the forward produced `P_fw = exp(scale_bf16·(S−m))/Σ`; the
   ratio `exp(Δ·(S−m))` with `|Δ|/scale ≤ 2⁻⁹` depends on `S−m` and therefore does **not** cancel in the
   gradient. Zero when `1/sqrt(d)` is exactly BF16-representable (`d ∈ {16, 64, 256, 1024}`), non-zero
   for `d ∈ {32, 96, 128, ...}`. Blackhole folds the full FP32 scale into LREG12 and is unaffected.
   The code documents and deliberately mitigates this (`sdpa_fw_program_factory.cpp:296-301` — RNE
   instead of truncation), and the project's own docs state the rule that forward and backward exp paths
   must match (`metal/ops/SDPA_OPTIMIZATION_PROPOSALS.md:830-836`). A deterministic fix would be to make
   the host emit `scaler = bf16→fp32(scaler_bf16)` on Wormhole so both paths use bit-identical values.
   I could not bound the training impact without hardware.
2. **Non-tile-aligned V head dim silently requires V's tile padding to be numerically zero.**
   `check_tile_aligned(value, …, /*check_last_dim=*/false)` deliberately permits `vE % 32 != 0`, and both
   `compute_u_scalar_row` (`u = rowsum(dO ⊙ O)`) and `compute_grad_attn_weights` (`dP = dO Vᵀ`) contract
   over the **full padded** width. Both are safe iff V's pad columns are zero — which also forces `O`'s
   pad columns to zero, making `dO`'s padding irrelevant. Host-tilized tensors are zero-padded, so
   `DiffVDim_SingleTile` passes; a V produced by a *device* op that leaves garbage in padding would
   corrupt `dP`, `u`, and hence both `dQ` and `dK`, with no diagnostic. `dataflow_utils.hpp:484` already
   has `pad_last_tile_with_zeroes<>` for exactly this; no sdpa reader calls it. I did not enumerate which
   TTNN ops preserve zero padding, so I cannot say this is reachable in the real training graph.
3. **`sdpa_fw` rejects its own output as a preallocated output under DiffVDim.**
   `sdpa_fw_device_operation.cpp:166-181` compares `preallocated_output->padded_shape()[3]` against the
   *logical* `vEt`. With a non-tile-multiple V head dim (e.g. 48) the padded output width is 64 and the
   check fails, even though `compute_output_specs` (`:222-229`) would have produced exactly that tensor.
   Only reachable via `ttnn::prim::ttml_sdpa_fw` directly; the public wrapper never passes one.
4. **`sdpa_bw` balanced-parallelism gate differs from `sdpa_fw`'s.** fw uses
   `total_pairs >= num_available_cores` (`sdpa_fw_program_factory.cpp:322-323`); bw uses
   `total_rows_to_process > num_available_cores` (`sdpa_bw_q_program_factory.cpp:290`,
   `sdpa_bw_kv_program_factory.cpp:278`). The bw form can enable balanced mode when
   `total_pairs < num_available_cores`, in which case `num_cores = min(num_available_cores, total_pairs)`
   leaves up to half the grid idle (64 cores, `St = 66`, `NC = 1` → 33 cores). Work coverage is still
   complete — throughput, not correctness.
5. **`sdpa_fw` balanced mode builds its core set row-wise but assigns runtime args column-wise.**
   `num_cores_to_corerangeset(num_cores, grid, /*row_wise=*/true)` (`sdpa_fw_program_factory.cpp:337`)
   vs `core = {i / num_cores_y, i % num_cores_y}` (`:217`). Benign *only* because the balanced gate
   guarantees `num_cores == num_available_cores`, so both orderings enumerate the same set and only the
   pair→core assignment differs. The bw factories use `row_wise=false`, which matches. Relaxing the fw
   gate (item 4 above suggests someone might) would immediately mis-map: `SetRuntimeArgs` would target
   cores outside `all_cores`.
6. **`ring_sdpa_bw_factory_utils.hpp` injects `RingDirection`, `AttentionMaskType` and
   `get_device_execution_info` into the *global* namespace** (`:10-14`), and duplicates the fw's
   scheduling predicate byte-for-byte. Finding 6's containment argument depends on those two copies never
   diverging, and nothing enforces that.
7. **One `Program` per mesh coordinate rather than per ring slab.** The program depends only on
   `mesh_coord[ring_axis]`, but all three factories emit `mesh_size` programs. On the 8×4 test mesh that
   is 32 programs where 8 range-slabs would do; with `step` (correctly) in the hash the ring path can
   cache ~768 programs instead of ~192. `select_target_logit_program_factory.cpp:189-219` shows the slab
   pattern in this same directory. Host-memory / compile-time cost only.
8. **`ring_attention_sdpa`'s non-CP fallback drops `mask_type`** (`:45-48` forwards only `mask`).
   Harmless today because the only caller passes `Causal`, which is also
   `scaled_dot_product_attention`'s default, but the two would diverge for any other value.
9. **`scaled_dot_product_attention` and `scaled_dot_product_attention_composite` disagree on the no-mask
   default.** With `mask == nullopt` the fused path selects `AttentionMaskType::Causal`
   (`ops/scaled_dot_product_attention.cpp:251`) while the composite applies **no** mask at all (`:159`).
   Both are reachable from the Python bindings (`nanobind/nb_ops.cpp:351, 382`).
10. **`SDPAForwardKernels kernels;` is default-initialised** (`sdpa_fw_program_factory.cpp:130-135`,
    `:542`) and `kernels.compute_group_2` is read at `:720` while indeterminate whenever there is no
    second core group — i.e. balanced mode, or standard mode with `total_rows % num_cores == 0`, or
    `total_rows < num_cores`. Formally UB; benign because the garbage handle is copied into
    `shared_variables` (and, on the ring path, copied again) but never used. `SDPAForwardKernels kernels{};`
    fixes it. The `sdpa_bw` equivalents already use `{}` initialisers.
11. **`compute_grad_scores` reads `cb_attention_weights` without a `cb_wait_front`**
    (`sdpa_bw_compute_utils.hpp:265-282`). It is safe only transitively: PACK pushes
    `cb_attention_weights` strictly before `cb_grad_attn_weights`, and `llk_push_tiles` issues
    `TTI_STALLWAIT(STALL_THCON, PACK)` before bumping `tiles_received`
    (`llk_io_pack.h:66`), so waiting on the latter guarantees the former is in L1. Reordering the two
    pushes, or hoisting the `copy_tile`, silently yields a stale `P`.
12. **The backward uses `hal::get_inf()` where the forward hardcodes `1e9F`**
    (`sdpa_bw_q_program_factory.cpp:279` / `sdpa_bw_kv_program_factory.cpp:267` vs
    `sdpa_fw_program_factory.cpp:303`). Today `get_inf()` is the finite `1.7014e+38`, so
    `apply_mask_on_reg`'s `mul_unary_tile(mask_register, custom_inf_bits)` maps `{0.0, −1.0}` to
    `{0.0, −1.7014e38}` and both fw and bw masked scores `exp` to exactly `0`. If `get_inf()` were ever
    changed to a true IEEE infinity — which its name invites — `0.0f × inf = NaN` would be added to
    **every kept score** and the whole backward would go NaN. The forward is immune because it hardcodes
    the literal.
13. **`reconfig_data_format(in0, in1)` operand order is inverted at four matmul sites.** matmul maps
    `in1 → SrcA, in0 → SrcB` (`matmul.h:104`, and the forward's own `reconfig_data_format(cb_value,
    cb_attention_weights)` at `sdpa_compute_utils.hpp:233` follows that), but
    `sdpa_fw_compute_kernel.cpp:114`, `sdpa_bw_q_compute_kernel.cpp:130`, and
    `sdpa_bw_compute_utils.hpp:192,229` pass `(in0, in1)`. Harmless today because each pair has identical
    data formats (BF16/BF16 or FP32/FP32) and the following `matmul_*_init` re-establishes state anyway;
    becomes a silent mis-unpack the moment Q and K (or dO and V) differ in dtype.
14. **`apply_mask_on_reg` waits for 1 tile but indexes up to `Sk_chunk_t − 1`**
    (`sdpa_compute_utils.hpp:74-81`), contradicting its own documented precondition at `:63-64`. Safe only
    because the reader pushes the whole chunk atomically
    (`read_tiles_by_row(cb_attn_mask, …, Sk_chunk_t, …, Sk_chunk_t)` = one `cb_push_back`) and the CB is
    `2·Sk_chunk_t` pages so `rd_ptr + n·page` cannot run off the end. Breaks on any future move to
    per-tile pushes.
15. **Preallocated output / gradient / `u_scaler` tensors are accepted with no dtype validation.**
    `compute_output_specs` adopts the caller's spec verbatim while the CBs and the writer's
    `TensorAccessor` page size are fixed at BF16 (gradients) / FP32 (`u_scaler`). A preallocated FP32
    `grad_key` would get 2048-byte writes into 4096-byte pages. Unreachable via the public
    `ttml::metal::sdpa_bw` (which never passes preallocated tensors), but the ring path *does* pass them —
    it just happens to pass correctly-typed ones. API-surface hardening.
16. **Dead code worth deleting** (each is currently harmless but is a trap):
    `apply_statistics_inplace` (`sdpa_bw_compute_utils.hpp:75-100`) is unreferenced and calls the
    call-once `compute_kernel_hw_startup` mid-kernel; `cb_mat_mul_reduction` (c_7) is generated and waited
    on but never used in the KV pipeline (`sdpa_bw_kv_reader_kernel.cpp:65`,
    `sdpa_bw_kv_compute_kernel.cpp:228`); the `scaler_bits` parameters of `compute_u_scalar_row` and
    `compute_grad_attn_weights` are unused — exactly the shape of a double-scaling bug, so removing them
    would make "scaled exactly once" locally provable; `u_scaler_tile_bytes`
    (`sdpa_bw_q_writer_kernel.cpp:36`) is computed and discarded; `num_rows_per_core_group_1` is dead in
    the fw balanced path (`sdpa_fw_program_factory.cpp:345`); the CB-index comments at
    `sdpa_bw_kv_program_factory.cpp:382,391` name the wrong CBs.
17. **The row-max shift may be `max(0, row_max)` rather than `row_max`.** `update_cur_row_max_value`
    (`sdpa_compute_utils.hpp:122-130`) accumulates `reduce_tile<MAX>` across `Sk_chunk_t` tiles into one
    DST register without pre-zeroing, and DST *is* zeroed by the packer at the previous
    `tile_regs_release` (`TTI_ZEROACC` in `_llk_pack_dest_section_done_`,
    `tt_llk_wormhole_b0/llk_lib/llk_pack_common.h:56-71`). Both the softmax output and the emitted LSE are
    *exactly* invariant to the choice of shift, so this is a headroom question, not a correctness one:
    it only bites if every score in a row would underflow `exp` at the un-shifted magnitude
    (`scale·s ≲ −80`), which realistic transformer logits do not reach. Flagged because it is a place
    where the outward reading of the code and its behaviour differ.
18. **`unpack_to_dest_mode` covers only the two `mm_out` CBs (fw) / the two accumulators (bw).** The FP32
    `exp_max_diff`, `sum_exp`, `intermediates` and (in the KV kernel) `attention_weights` CBs therefore
    reach DST through the ~11-bit-mantissa SrcA/SrcB path. **This is deliberate and documented, not an
    oversight** — `metal/ops/SDPA_OPTIMIZATION_PROPOSALS.md:64-66` records that `UnpackToDestFp32` is
    incompatible with `unary_bcast` (produces NaN/Inf, confirmed with the LLK team) and that SFPU
    `transpose_dest` is broken on Blackhole, forcing the KV kernel onto the FPU transpose path. Recorded
    here only so it is not mistaken for a free precision win. The forward's max-subtraction takes the same
    path, so fw and bw stay mutually consistent.

---

## Ruled out (investigated, disproven)

| Hypothesis | Why it fails |
|---|---|
| Ring backward ops omit `step` from the program hash, so a cached workload (wrong device-participation set, wrong causal/None defines) is reused across steps | The default hash reflects the whole aggregate `operation_attributes_t`: `ttnn/api/ttnn/mesh_device_operation_adapter.hpp:997-1002` → `tt_stl/tt_stl/reflection.hpp:1418-1424` + `tt_stl/tt_stl/concepts.hpp:15-17`. `step` is a `uint32_t` and hashes by identity. A non-reflectable struct would `static_assert`, not silently hash a constant. |
| Non-ring `sdpa_fw`/`sdpa_bw` don't hash `mask_type`, which is baked into kernel defines and selects the core split | Same default path; `SDPAForwardParams` / `SDPABackward*Params` are aggregates, so `mask_type` and `dropout_probability` are both in the key. |
| Forward ring loop multiplies a stale/uninitialised `output_tensor` by `new_weight` → NaN | At `step == 0` no device skips (`src == d` → `{true, Causal}`), so `output_tensor` is fully written everywhere before the first possible skip; later skips multiply a *finite* stale value by `exp(−inf − finite) == 0`. |
| `mask_tile(lse_reg, mask_reg)` turns the `log(0) = −inf` lanes into NaN | `calculate_mask` is a select (`v_if(is_fp16_zero(mask)) { dst_reg[0] = 0.0f; }`), not a multiply — `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_mask.h:21-30`. |
| `apply_mask_on_reg` in the backward computes `0.0 × inf = NaN` on every kept lane | `hal::get_inf()` returns the **finite** `1.7014e+38` (`tt_metal/llrt/hal/tt-1xx/wormhole/wh_hal.cpp:83`), so the product is `0.0`. (Latent — see Other Potential Issues #12.) |
| `binary_tiles_init<…ELWMUL…, acc_to_dest=true>` is silently dropped by the LLK (`llk_math_eltwise_binary.h:160-181` hardcodes `0` for every ELWMUL branch), so `u = rowsum(dO ⊙ O)` collapses to only the last head-dim tile whenever `vWt > 1` | On WH/BH `ELWMUL` accumulates into DEST **unconditionally** (`tt_metal/hw/inc/api/compute/eltwise_binary.h:530`: "acc_to_dest is unused for WH/BH and accumulation is default behaviour"), corroborated by `tests/tt_metal/tt_metal/llk/test_single_core_binary_compute.cpp:1064` whose golden is `input2 + lhs*rhs` for a kernel that calls plain `mul_tiles`. DEST is zeroed at the previous `tile_regs_release`, so the loop yields exactly `Σ_t dO_t ⊙ O_t`. |
| Balanced parallelism drops the middle row for odd `St` (`pairs_per_seq = Ht/2`) | All three factories gate on `St % 2 == 0` (`sdpa_fw_program_factory.cpp:323`, `sdpa_bw_q_program_factory.cpp:290`, `sdpa_bw_kv_program_factory.cpp:278`). |
| L1-accumulate gradient accumulators write into the wrong CB half after `cb_push_back` | The accumulator CBs are sized *exactly* `qWt`/`vWt`/`kWt`, single-buffered, so `fifo_wr_ptr` wraps back onto the same tiles — which is what the idiom requires (`llk_io_pack.h:84-89`). |
| A mesh coordinate with no program hangs or asserts during `MeshWorkload` dispatch | `fd_mesh_command_queue.cpp:562-569` → `write_go_signal_sequences_to_unused_sub_grids` (`:1226-1255`) emits a bare go-signal for every uncovered device. |
| The two `UnpackToDestFp32` omissions (fw c_10/c_11/c_12, bw-KV c_10) are oversights costing FP32 precision | Both are documented LLK-constraint workarounds — `UnpackToDestFp32` is incompatible with `unary_bcast`, and SFPU `transpose_dest` is broken on Blackhole (`metal/ops/SDPA_OPTIMIZATION_PROPOSALS.md:64-66`). |
| The BF16 running-max CBs (c_8/c_9) lose precision in the LSE | The same `m` appears in `exp(scale·(x−m))`, in `exp(scale·(m_prev−m_cur))`, and in `scale·m + log Σ`, so it cancels exactly. Softmax and LSE are shift-invariant. |
| `matmul_init` called inside `tile_regs_acquire` while `pack_reconfig_l1_acc(true)` is live clobbers the packer state | `matmul_init` touches MATH and UNPACK only (`matmul.h:100-112`), never PACK. |
| The bw writers' `TensorAccessor` built without a page size mis-strides | The default is `TensorAccessorArgs<…>::AlignedPageSize` read from the compile-time args (`tensor_accessor.h:80-84`), which `append_to` emitted. |
| `.mask = std::nullopt` bound to the `const std::optional<ttnn::Tensor>&` member of the aggregate `SDPAForwardInputs` dangles | Aggregate-initialisation of a *local* object extends the temporary's lifetime to the aggregate's ([class.temporary]p6). Not UB — though it is one refactor-into-a-helper away from becoming so. |
| `MeshCoordinateRange{c}` (fw) and `{c, c}` (bw) build different ranges | `tt_metal/common/mesh_coord.cpp:254` — the single-argument constructor sets `start_ = end_ = coord`. |

---

## Method and limits

Everything above was derived by reading source under `/Users/jmalone/work/tt-metal`. No kernel was compiled
or executed and no device was available. The Finding 1 algebra was additionally checked with an
exact-arithmetic float64 simulation of the code path (the counterexample and the per-test error magnitudes
quoted in §4 come from that), which validates the *mathematics the kernels express* — not their on-device
behaviour. Where a claim depends on LLK/hardware semantics I could only read (SFPU broadcast axes, packer
L1-accumulate and DEST zeroing, `UnpackToDestFp32`, SrcA/SrcB width, tile-padding fill), I have said so at
the point of use.

Four things I could not settle from source: whether the `GalaxyRingSDPATest` suite has ever been run on
real 32-chip hardware; whether `ttnn::empty*` DRAM is genuinely uninitialised at the allocator level
(bounds Finding 6); whether any ttml caller can hand the ring ops a sub-mesh tensor (bounds the
`tensor_coords` issue); and which TTNN producers preserve zero tile-padding (bounds Other Potential
Issues #2).
