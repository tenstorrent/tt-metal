# AUTODEBUG — tt-train custom METAL device ops: proactive correctness audit

Inspection-only. **No hardware was available and nothing was executed.** Every claim is backed by
source at `file:line`. Repo root `/Users/jmalone/work/tt-metal`, branch `jmalone/async-rl`
@ `4f221dfb62d`.

**Ops in scope** (host op + device operation + program factory + reader/writer/compute kernels),
plus their autograd wrappers under `tt-train/sources/ttml/ops/` and tests under
`tt-train/tests/ops/`:

`metal/ops/mla_q_rope` · `mla_qkv_assemble_fw` · `mla_qkv_assemble_bw` · `moe_group` · `moe_ungroup`

**Bottom line:** the forward math of all five ops is correct, and every backward gradient formula
is the exact analytic adjoint of its forward. The defects are all in the *mechanics* — circular
buffer pointer arithmetic, a register-capacity guard, NoC alignment, and missing input validation.
Two are high-severity and latent: both produce **silently wrong numbers with no runtime error**,
and both are invisible to the current test suite by construction.

---

## Severity-ranked findings

| # | Severity | Op | Finding |
|---|---|---|---|
| **1** | **High (latent)** | `mla_q_rope` | Variable-size group reserves drift the `cb_q_pe`/`cb_rotated_in` FIFO pointers when `n_heads % dst_batch_heads != 0`; the next block's full-group access runs **past `fifo_limit`** — silent out-of-bounds L1 read *and* write. |
| **2** | **High (latent)** | `mla_qkv_assemble_bw` | DST-register guard `Tr + 1 <= 8` is **2× too permissive** (half-sync fp32 DEST holds 4 tiles). `qk_rope_dim >= 128` silently corrupts `dk_pe`. |
| 3 | Medium | `moe_group` | `local_expert_ids` uniqueness is never validated; duplicates blow past the `T_cap` bound into out-of-bounds DRAM writes. |
| 4 | Medium | `moe_ungroup` | `compute_program_hash` omits all memory configs and three of four inputs; a DRAM→L1 change silently reuses a program compiled for the wrong address space. |
| 5 | Medium | `moe_ungroup` | The documented `offsets[e] % 32 == 0` ABI invariant is never enforced; violating it drops rows *and* breaks the no-atomics precondition. |
| 6 | Medium | `mla_qkv_assemble_*` (wrapper) | Backward dereferences all three output grads unconditionally — undocumented "all three outputs must be consumed" precondition. |
| 7 | Medium | `mla_q_rope` (wrapper) | No validation and no `token_position`, diverging from the sibling `ops::rope`. |
| 8 | Low–Med | `moe_group` **and** `moe_ungroup` | Last-chunk zero-pad uses an L1 destination whose low 4 bits are `2·(H % 8)`; mismatched NoC alignment → Watcher failure when `H % 8 != 0`. |
| 9 | Low–Med | `mla_q_rope`, `mla_qkv_assemble_*` | Extent validation uses `padded_shape()`, making the `S % 32` check **vacuous** and admitting short logical widths. |
| 10 | Low–Med | `moe_ungroup` | Scaled accumulation is bf16-through-DRAM with an avoidable extra DST rounding (`fp32_dest_acc_en = false`). |
| 11 | Low (BH only) | `moe_group` | Host uses a literal `kL1_ALIGN = 32` for `off_page_bytes` where the kernel uses the DRAM-aligned page (64 on Blackhole); `cursors[]` overlaps `shared_local_counts[]`. |

**Most consequential test gap:** **no test of `mla_q_rope` or `mla_qkv_assemble_*` ever runs more
than one block per core** (max `B·Ts` is 8 against a ~64-core grid), so the entire multi-block loop,
the batch-boundary jump, and finding #1 are invisible to CI. Second: no correctness test of
`moe_group`/`moe_ungroup` ever runs `num_chunks > 1` (needs `H > 2048`, while production uses
`H = 7168`). Third: the autograd wrappers for `mla_q_rope`, `moe_group_op`, and `moe_ungroup_op`
have **zero** test coverage.

---

## 1. `mla_q_rope`

### 1.1 FINDING (High, latent) — CB pointer drift → out-of-bounds L1 access on `cb_q_pe` (c_0) and `cb_rotated_in` (c_24)

**Files.**
`tt-train/sources/ttml/metal/ops/mla_q_rope/device/kernels/compute/mla_q_rope_kernel.cpp:39-40,45,54-55,80,125-130`
with CB sizing at
`tt-train/sources/ttml/metal/ops/mla_q_rope/device/mla_q_rope_program_factory.cpp:170-189`.

**Root cause.** The compute kernel processes heads in groups and calls `process_rope_group` with a
**variable** tile count — `kFullBatchTiles = kDstBatchHeads*Tr` for full groups (kernel:126) but
`kTailBatchTiles = (n_heads % kDstBatchHeads)*Tr` for the tail group (kernel:129) — while both
`cb_q_pe` and `cb_rotated_in` are sized to **exactly** `max_chunk_tiles = dst_batch_heads*Tr`
(factory:172, 186, 189).

tt-metal circular buffers require the capacity to be an integer multiple of every reserve/wait
block size, because a block is accessed **linearly with no wrap**:

- Pack address: `pack_tile_addr = fifo_wr_ptr + fifo_wr_tile_ptr − 1`, with
  `fifo_wr_tile_ptr += fifo_page_size` per tile — no modulo against `fifo_limit`
  (`tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_pack_common_api.h:99-102`; the out-of-order
  branch at `:76-77` is equally linear).
- Matmul unpack address: `base_address_a/b = fifo_rd_ptr − 1`, plus `index * fifo_page_size`
  (`tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_unpack_AB_matmul_api.h:87-90`).
- The wrap happens only **after** the push, and the only guard is an assert
  (`tt_metal/hw/ckernels/wormhole_b0/metal/llk_io/llk_io_pack.h:71-92`):
  ```cpp
  std::uint32_t remaining = cb.fifo_limit - cb.fifo_wr_ptr;
  LLK_ASSERT(remaining >= num_words, "CB push_back: fifo_wr_ptr would exceed fifo_limit");
  cb.fifo_wr_ptr += num_words;
  if (cb.fifo_wr_ptr >= cb.fifo_limit) { cb.fifo_wr_ptr -= cb.fifo_size; }
  ```
- `cb_reserve_back` blocks on a free **page count** only, never on contiguity
  (`llk_io_pack.h:20-41`: `free_tiles = fifo_num_pages − (tiles_received − tiles_acked)`), so it
  does not stop the bad reserve.

Per block both CBs' pointers advance by `H·Tr (mod C)` = `(H mod G)·Tr`, where `G = dst_batch_heads`
and `C = G·Tr`. When `H % G != 0` this leaves a **non-zero residual at the end of every block**, and
the next block's full-group access of `C` tiles straddles `fifo_limit`.

**Exact triggering configuration.** `Tr ∈ {1,2}` (the only values with `G > 1`), `H % G != 0`, and
≥2 blocks per core (`B·S/32 > num_cores`, ≈64):

```
mla_q_rope(q_in[64, 3, 64, 192], cos[1,1,64,64], sin[1,1,64,64], trans[1,1,32,32],
           qk_nope_dim = 128, qk_rope_dim = 64)      // Tr=2, G=2, H=3, C=4
num_blocks = B*Ts = 64*2 = 128  >  64 cores  →  2 blocks/core
```

Trace on one core, `cb_rotated_in` (capacity 4 tiles):

| step | action | `wr_ptr` after |
|---|---|---|
| block 1, full group | reserve 4 at 0, pack tiles 0-3, push 4 | `4 = fifo_limit` → wraps to **0** |
| block 1, tail group | reserve 2 at 0, pack 2, push 2 | **2** |
| block 2, full group | `cb_reserve_back(rotated_in, 4)` **succeeds** (4 pages free), `pack_tile(j,…,j)` for `j = 0..3` writes offsets 2, 3, **4, 5** | — |

That is **4096 bytes past the end of c_24**, clobbering whatever CB the allocator placed next.
Simultaneously on `cb_q_pe` (capacity 4, `rd_ptr` drifted to 2), `cb_wait_front(q_pe_cb, 4)` passes
on page count and `matmul_tiles(q_pe_cb, trans_mat_cb, j, 0, j)` for `j = 2,3` reads 4096 bytes
**past the end of c_0**.

**Wrong behavior produced — and it is silent.** `LLK_ASSERT` compiles to `((void)sizeof(condition))`
unless `ENABLE_LLK_ASSERT` is defined (`tt_metal/tt-llk/common/llk_assert.h:38-41`), which comes from
`rtoptions.get_llk_asserts()` — default **false** (`tt_metal/llrt/rtoptions.hpp:212`; only
`TT_METAL_LLK_ASSERTS=1` enables it, `tt_metal/jit_build/build.cpp:303-305`). So the overrun is not
caught: the rotated-Q tiles for the affected heads are garbage (wrong RoPE output for those heads),
and an adjacent circular buffer's L1 contents are corrupted — which can additionally poison
`cb_cos_interm` / `cb_sin_interm` / `cb_rope_out` depending on allocator placement.

**Full trigger set.**
- `Tr ∈ {3,4}` never triggers: `G = max(1, 4/Tr) = 1` → `kTailHeads = H % 1 = 0`, and the
  non-`dst_batch` sizing (`2·Tr` for `cb_q_pe`, `Tr` for `cb_rotated_in`) divides evenly.
- `Tr = 2` (`G = 2`, `C = 4`): any **odd `n_heads >= 3`**.
- `Tr = 1` (`G = 4`, `C = 4`): `n_heads ∈ {3, 5, 6, 7, 9, 10, 11, …}` — not in `{1,2}` and not a
  multiple of 4. (`H = 1, 2` are benign because `H·Tr` divides `C`; `H % G == 0` is benign because
  full groups advance by exactly one capacity.)

**Why it is not firing today.** Every current caller has `H % G == 0` or a benign small `H`:
`ttml/models/deepseek/__init__.py:41,60-61` gives `n_heads = 8`, `qk_rope_head_dim = 32` →
`Tr = 1, G = 4, 8 % 4 == 0`; the TP path `n_heads // tp_size` (`mla.py:47`) is guarded to divide
evenly (`__init__.py:123-124`); the benchmarks use `H ∈ {16, 8, 8, 4}`. Note the *other*
precondition — ≥2 blocks/core — is satisfied by essentially any real training shape (`B=8, S=2048`
→ 512 blocks), so **`n_heads` is the only thing standing between this code and silent corruption.**

**Fix direction.** Size `cb_q_pe` and `cb_rotated_in` to `2 * max_chunk_tiles`, or make every group
reserve/push the constant `kFullBatchTiles` (zero-padding the tail), so the block size always
divides the capacity. Upstream avoids this by construction — its reserve size is the constant
`num_interm_tiles = Wt`, equal to the CB capacity
(`ttnn/.../rotary_embedding_llama/device/rotary_embedding_llama_multi_core_program_factory.cpp:107`).

**Residual uncertainty.** The overrun is proven from the LLK sources. Which neighbouring CB is hit,
and whether a Watcher-enabled build would flag it, needs hardware.

### 1.2 Forward and backward math — VERIFIED CORRECT (the obvious suspicion does not apply)

I chased the natural trap: can a per-32-column-tile `matmul(q_pe_tile, trans_mat)` implement
`rotate_half` when `qk_rope_dim > 32`? It can, because tt-train's convention is the **adjacent-pair
(GPT-J / Meta-complex) rotation**, not Llama/HF's split-half. `ops/rope_op.cpp:237-248` builds
`M[2i, 2i+1] = +1`, `M[2i+1, 2i] = −1`, so `x @ M = (−x1, x0, −x3, x2, …)`. Pairs never cross a tile
boundary, so applying the same 32×32 tile to each of the `Tr` tiles is **exact for any
`qk_rope_dim` that is a multiple of 32** — there is no cross-tile term to lose. The caches match:
`gen_freqs` uses `pair_idx = arange(head_dim)/2` (`rope_op.cpp:197-205`), so
`inv_freq[2k] == inv_freq[2k+1]`, giving `out[2k] = q[2k]·cos_k − q[2k+1]·sin_k` and
`out[2k+1] = q[2k+1]·cos_k + q[2k]·sin_k`.

This is bit-for-bit the upstream matrix (`models/common/tensor_utils.py:74-95`), and upstream's
compute kernel does the identical per-tile `matmul_tiles(in, trans_mat, j, 0, j)`
(`ttnn/.../rotary_embedding_llama/device/kernels/compute/rotary_embedding_llama.cpp:98-104`) with
`head_dim` up to 256 in its tests — empirical proof that per-tile independence is intended
semantics, not a `head_dim <= 32` restriction. The test (`tests/ops/mla_q_rope_op_test.cpp:68-77`)
compares against that TTNN op with the same `trans_mat`/`cos`/`sin`, a valid equivalence check; Q
and K stay consistent in production because `mla.py:140` and `mla.py:145` share one `rope_params`.

**Backward is the correct adjoint.** `ops/mla_q_rope.cpp:29-41` re-runs the forward kernel with
`neg_cos_cache` / `neg_sin_cache`. Despite the names, `neg_cos_cache = cos_freqs` (**not** negated)
and `neg_sin_cache = ttnn::neg(sin_freqs)` (`ops/rope_op.cpp:290-291`), i.e. `R(−θ) = Rᵀ(θ)`.
Formally the true gradient is `g_i·cos_i + sin_i·Σ_j M_ij g_j` while the computed value is
`g_i·cos_i − sin_i·Σ_k M_ki g_k`; these are equal because `M` is skew-symmetric **and** `sin` is
pair-duplicated. The nope slice is identity forward → identity backward. Gradient applied with
`add_grad` (accumulating, `autograd/tensor.cpp:35-63`).

### 1.3 Other verified-clean items

DST budget is exactly at the limit and never over: `fp32_dest_acc_en = true` (factory:243) → 4
tiles, and `dst_batch_heads = max(1, 4/Tr)` (factory:170) keeps every acquire block at `G·Tr <= 4`
for all `Tr ∈ {1,2,3,4}`; the mul/add loops index `j < Tr <= 4`. Compile-time and runtime arg
indices agree kernel-for-kernel. Per-core partitioning is correct, including the
`end_of_batch_jump = ((H−1)·Ts + 1)·Th` closed form (reader:68, writer:33), verified by hand for a
batch-straddling core, and the `sb` wrap that keeps `cos/sin` tile ids inside the cache
(reader:95-101). `split_work_to_cores` defaults to `row_wise = false`
(`tt_metal/api/tt-metalium/work_split.hpp:46-47`), matching the factory's
`{i / num_cores_y, i % num_cores_y}` enumeration in both `assign_per_core_runtime_args` and
`override_runtime_arguments`. `read_full_row_tiles`/`write_full_row_tiles` push and pop identical
`block_size` units even for `Tn % 4 != 0` tails (`dataflow_utils.hpp:534-561`). `cb_nope`'s sizing
`2·min(G,H)·round_up(Tn,4)` does satisfy the `(G−1)·round_up(Tn,4)` in-flight requirement that head
batching imposes, so there is no deadlock. Omitting upstream's unpack-side `reconfig_data_format`
calls is sound **only** because all nine CBs share one `data_format` derived from `q_in.dtype()`
(factory:164) and validation pins all four inputs to BFLOAT16 — correct today, brittle by
construction.

### 1.4 Lower-severity findings

- **(Medium) `ops::mla_q_rope` performs no validation and has no `token_position`.**
  `ops/mla_q_rope.cpp:13-45`. The sibling `ops::rope` calls `validate_rope_input_and_params`
  (`rope_op.cpp:114`) and slices the caches for `token_position > 0` (`:141-151`). `mla_q_rope`
  does neither, so a mismatched `RotaryEmbeddingParams` (wrong sequence length, or built with
  `head_dim = qk_nope+qk_rope` instead of `qk_rope`) fails with a kernel-level `TT_FATAL` instead of
  a useful message, and the op is training-only by construction — undocumented.
- **(Medium) `cb_nope` L1 footprint is unbounded and unvalidated.** factory:179-185 gives
  `2·min(G,H)·round_up(Tn,4)` tiles. The checked-in test `chunked_nope_tn35` already allocates 144
  tiles ≈ 288 KiB; `qk_nope_dim = 4096` with `Tr=2, H>=2` would need 1 MiB and OOM at program
  creation. There is no upper bound on `qk_nope_dim` (`device_operation.cpp:67-71` checks only
  `% 32 == 0`). The sizing comment at factory:16-26 ("total worst 105 tiles at Tr=8") is stale and
  wrong — the code enforces `Tr <= 4`.
- **(Low) `qk_nope_dim = 0` is accepted and yields a zero-capacity `cb_nope`.** `Tn = 0` →
  `round_up(0,4) = 0` → `create_circular_buffer(..., 0)`; `set_page_size` does not reject it
  (`tt_metal/impl/buffers/circular_buffer_config.cpp:169-190` checks only
  `total_size_ % page_size != 0`, and `0 % 2048 == 0`). The dataflow side is a no-op, but
  `writer_mla_q_rope.cpp:31` derives `tile_bytes` from `get_tile_size(cb_nope)` and then uses it as
  the **rope** write stride at `:39` — a live stride taken from a possibly-degenerate CB.
- **(Low) The `S % TILE_HEIGHT == 0` validation is vacuous** — `device_operation.cpp:78-82` tests
  `padded_shape()[2] % 32`, which is a multiple of 32 by construction for any TILE tensor. A logical
  `S = 40` sails through. Same for the width check at `:61-65`: logical width 90 with
  `qk_nope_dim = 64, qk_rope_dim = 32` passes (padded 96).
  Note that `compute_output_specs` using `logical_shape` while the factory uses `padded_shape` is
  **not** a mismatch: with both channel dims multiples of 32, padded is a deterministic function of
  logical for interleaved TILE bf16.
- **(Info)** `assign_per_core_runtime_args`'s `Tr` parameter (factory:87) is never used in the body.

### 1.5 Test gaps

1. **No test runs more than one block per core.** Max `num_blocks = B·Ts` across all ten cases is 8
   (`batch4_st2`) against ~64 cores, so `split_work_to_cores` always gives 1 block/core. The comment
   at test:163 claiming `batch4_st2` "exercises … repeated batch-boundary jumps" is **false** — the
   `q_block_base += end_of_batch_jump` branch is never taken. This one gap hides finding 1.1 *and*
   leaves the batch-advance arithmetic untested. Fix: add `B=64, S=64`.
2. **No case has `n_heads % dst_batch_heads != 0` with `kFullBatchHeads > 0`.** Head counts are
   2, 4, 8 — no 3, 5, 6, 7. Combined with (1), finding 1.1 is invisible to CI.
3. `Tr = 3` (`qk_rope_dim = 96`), `H = 1`, and `qk_nope_dim = 0` are all untested.
4. **No backward/autograd test at all.** A round-trip
   `mla_q_rope(mla_q_rope(x, cos, sin), neg_cos, neg_sin) == x` would cover it in three lines.
5. No non-tile-multiple logical `S`/`D`; no program-cache-reuse test (so
   `override_runtime_arguments` is never exercised); no DRAM-vs-L1 variation.

---

## 2. `mla_qkv_assemble_fw`

### Verdict: no correctness bug found. Semantics match the DeepSeek reference exactly.

Derived independently from the kernels and cross-checked against the test's `reference_fw`
(`tests/ops/mla_qkv_assemble_op_test.cpp:67-91`) and the in-repo PyTorch baseline
(`ttml/models/deepseek/torch_baseline.py:107-122`):

```
q[b,h,s,:]     = q_pre [b,0,s, h*Th : (h+1)*Th]      (1:1, not yet RoPE'd)
k[b,h,s,0:Tn]  = kv_up [b,0,s, h*(Tn+Tv) : +Tn]      (k_nope stripe)
k[b,h,s,Tn:Th] = k_pe  [b,0,s,:]                     (broadcast over h)
v[b,h,s,:]     = kv_up [b,0,s, h*(Tn+Tv)+Tn : +Tv]
```

— exactly `torch.cat([k_nope, k_pe.expand(-1,-1,n_heads,-1)], dim=-1)` plus the
`view(B,S,H,D) → transpose` head split.

Also verified: head-major output tile ids and the batch jump
(`writer_mla_qkv_assemble_fw.cpp:49-50, 86-100`); every output tile written exactly once; the k_pe
broadcast peeks `cb_kpe` via `get_read_ptr` and pops only after `noc_async_write_barrier`
(`writer:54-55, 70-72, 83-84`) — and, relevant to finding 1.1, **`cb_kpe`'s capacity `2·Tr` is an
exact multiple of its `Tr` reserve granularity**, so no pointer drift is possible here. All
compile-time and runtime arg indices agree; `override_runtime_arguments` updates all six buffer
addresses.

**Maintenance trap (not a bug):** the fw reader's CT args are ordered `{Tn, Tv, Tr, …}`
(`program_factory:218`) while the fw writer's are `{Tn, Tr, Tv, …}` (`:223`). Each is internally
consistent with its own kernel, so it is correct today.

---

## 3. `mla_qkv_assemble_bw`

### 3.1 FINDING (High, latent) — DST guard is 2× too permissive; `qk_rope_dim >= 128` silently corrupts `dk_pe`

**File.** `tt-train/sources/ttml/metal/ops/mla_qkv_assemble_bw/device/mla_qkv_assemble_bw_program_factory.cpp:175-181`

```cpp
// Compute kernel uses Tr persistent dst-register slots as the head-axis accumulator, plus 1 temp
// slot. With fp32 dest accumulation the DST holds 8 fp32 tiles, so the bound is Tr + 1 ≤ 8.
TT_FATAL(Tr + 1U <= 8U, "...too large for in-register accumulator (max 7).", ...);
```

**Root cause.** The comment's premise is wrong. The kernel is created with `fp32_dest_acc_en = true`
(`:239-240`) and `ComputeConfig::dst_full_sync_en` defaults to `false`
(`tt_metal/api/tt-metalium/kernel_types.hpp:105-111`) — i.e. half-sync. Then:

```
get_dest_max_tiles<SyncHalf, ACCUM_MODE=true, Tile32x32>()
  = (DEST_REGISTER_HALF_SIZE >> 1) >> DstTileSizeLog2[Tile32x32]
  = (512 >> 1) >> 6  =  4
```
(`tt_metal/third_party/tt_llk/tt_llk_wormhole_b0/common/inc/ckernel.h:643-651`; identical on
Blackhole). Corroborated four more ways inside this repo:
`tt_metal/hw/inc/api/compute/tilize.h:395` (`dest_size = is_fp32_dest_acc_en ? 4 : 8`);
`tt_metal/third_party/tt_llk/tests/sources/*_perf.cpp`
(`MAX_TILES_DEST = is_fp32_dest_acc_en ? 4 : 8`);
`ttnn/cpp/ttnn/operations/core/compute_kernel/compute_kernel_config.cpp:152-159`; and **tt-train's
own sibling ops** — `metal/ops/sdpa_fw/device/sdpa_fw_program_factory.cpp:357-370`
(`dst_size = fp32_dest_acc_en ? 4U : 8U`) and
`metal/ops/mla_q_rope/device/mla_q_rope_program_factory.cpp:167-168`
(`// fp32_dest_acc_en=true -> DST holds 4 tiles`). `mla_q_rope` got this right and
`mla_qkv_assemble_bw` got it wrong, in the same directory.

The kernel really does use `Tr + 1` slots:
`.../kernels/compute/mla_qkv_assemble_bw_kernel.cpp:34-36` fills dst `0..Tr−1` with head 0, and
`:44-47` uses `constexpr uint32_t tmp_dst = Tr;` as scratch for heads `1..H−1`. The correct bound is
`Tr + 1 <= 4`, i.e. **`qk_rope_dim <= 96`**.

**Exact triggering configuration.** Any `qk_rope_dim ∈ {128, 160, 192, 224}` → `Tr ∈ {4,5,6,7}`:

```
mla_qkv_assemble_bw(dQ[1,2,32,192], dK[1,2,32,192], dV[1,2,32,64],
                    n_heads=2, qk_nope_dim=64, qk_rope_dim=128, v_dim=64)
```

All dims are multiples of 32, so host validation passes
(`mla_qkv_assemble_bw_device_operation.cpp:97-116`); the guard passes (`5 <= 8`); the kernel then
issues `copy_tile(cb_dkpe_in, w, 4)` and `add_binary_tile(3, 4, 3)` against a 4-tile DEST window.

**Wrong value produced.** `dk_pe` — the gradient of the shared post-RoPE key `k_pe`, and hence
(through `ops::rope`) of `wkv_a` — is silently wrong. Index 4 resolves to `tile_index << 6 = 256`
fp32-mode rows past the acquired half-bank base
(`tt_llk_wormhole_b0/common/inc/cmath_common.h:143-163`), i.e. into the DEST half the packer is
concurrently draining for the previous acquire. No runtime error: the LLK range checks are
`LLK_ASSERT`, compiled out by default (see 1.1). `dq_pre` and `dkv_up` are pure data movement and
stay correct, so the symptom is "MLA trains, but the KV-A projection's gradient is garbage."

**Not currently reachable.** The DeepSeek default is `qk_rope_head_dim = 32`
(`ttml/models/deepseek/__init__.py:61`), DeepSeek-V3 uses 64, and the tests max out at 64
(`tests/ops/mla_qkv_assemble_op_test.cpp:191-198`). But the guard exists precisely to prevent this,
and `mla_q_rope` in the same pipeline accepts `qk_rope_dim` up to 128 — the two ops disagree about
what is legal.

**Fix.** `TT_FATAL(Tr + 1U <= 4U, ...)` and correct the comment; or set `dst_full_sync_en = true` on
the compute kernel, which raises the budget to 8 fp32 tiles and makes the existing bound correct.

**Residual uncertainty.** That index 4 is out of range is proven from source; the precise corruption
pattern (which prior tile is clobbered, timing dependence) needs hardware.

### 3.2 Otherwise verified clean

**Backward is the exact adjoint of the forward.** The only broadcast component in fw (`k_pe` → all
heads) is the only one summed in bw (head-axis reduction, `compute kernel:40-50`); `q`, `k_nope`,
`v` are copied 1:1. Gradients are produced for all three inputs. Output coverage is exact by tile
count: `dq_pre` `B·Ts·H·Th`, `dkv_up` `B·Ts·H·(Tn+Tv)`, `dk_pe` `B·Ts·Tr` tiles, each written once —
no uninitialized output tiles.

**Compute-kernel API contracts.** `add_binary_tile(idst0, idst1, odst)` is the only form
(`tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h:268-270`) and `odst == idst0` is the standard
accumulate idiom. Interleaving `copy_tile` with `add_binary_tile_init()` **without** re-calling
`copy_tile_init` is safe: the SFPU init is `MATH(...)`-only and uses a disjoint addr-mod, and the
source CB never changes — matching the house pattern in
`metal/optimizers/adamw/device/kernels/compute/adamw_kernel.cpp:63-108`, which hoists both inits out
of the loop and documents the redundancy at `:101`. `compute_kernel_hw_startup` + `copy_tile_init`
is exactly what `init_sfpu` expands to
(`tt_metal/hw/inc/api/compute/eltwise_unary/eltwise_unary.h:56-58`), so no init is missing.
`pack_tile(w, cb_dkpe_out)` with the default `out_of_order_output = false` packs sequentially from
index 0 (`tt_metal/hw/inc/api/compute/pack.h:66-70`), the intended `0..Tr−1` ordering.

**No CB pointer drift here** (contrast 1.1): every CB's capacity is an exact multiple of its reserve
granularity — `2·block_size` vs `block_size` for `cb_dq`/`cb_dknope`/`cb_dv`, `2·Tr` vs `Tr` for
`cb_dkpe_in`/`cb_dkpe_out`. Deadlock freedom for the three-way `reader → compute → writer` cycle was
proven by contradiction (compute finishing block *b* implies the reader pushed block *b*'s `dq`,
which with `cb_dq`'s 2-chunk capacity bounds how far behind the writer can be). Arg indices,
partitioning, and `override_runtime_arguments` (all three gradient inputs **and** all three gradient
outputs) all check out.

### 3.3 Shared validation gap (fw + bw)

Both ops validate extents on `padded_shape()` (`fw device_operation.cpp:55-57, 83-118`;
`bw:55-57, 84-116`), so the `S % TILE_HEIGHT == 0` check is **vacuous** and width checks accept any
logical width in `(expected−32, expected]`. Concrete: with `n_heads=2, qk_nope_dim=32,
qk_rope_dim=32` (expected 128), a `q_pre` of logical width 100 pads to 128 and passes; the op then
copies padded tile columns as if they were data, so `q[:,1,:,36:64]` is silently filled from
`q_pre`'s pad region. Likewise a `k_pe` of logical width 20 is broadcast, pad columns and all, into
every head's rope suffix.

Relatedly, the comment at `fw:138-139` / `bw:135-136` ("Validation requires all three inputs share
dtype + memory_config") is false — validation checks BFLOAT16 and INTERLEAVED per tensor but never
that the memory configs are equal. Harmless today, but it is the stated justification for taking one
input's `data_format` for all CBs.

---

## 4. `moe_group`

### Verdict: semantics, the `T_cap` bound, the four-phase semaphore protocol, and the group/ungroup ABI are all correct. Three defects, all missing-guard or alignment class.

### 4.1 FINDING (Medium) — `local_expert_ids` uniqueness is unvalidated; duplicates overflow `T_cap` into out-of-bounds DRAM writes

`moe_group_device_operation.cpp:85-91` validates the rank and size of `local_expert_ids` but not
that its entries are distinct.

The capacity budget (`moe_group_device_operation.cpp:170-172`) uses `min(e_local, k)·D·B·S` as the
active-row bound. That is only valid because each token contributes at most one row per *expert
slot* and has at most `k` slots. With duplicate ids the counting loop
(`moe_group_combined_kernel.cpp:256-262`) matches the **same** metadata entry once per duplicated
slot, so active rows rise to as much as `e_local·T`.

Concrete: `e_local = 4`, `local_expert_ids = [7,7,7,7]`, `k = 1`, `D·B·S = 100000` →
`t_cap = 1·100000 + 4·(32 + 7·64) = 101920`, but the actual `offsets[4] = 400000`. `cursors[e]`
(`moe_group_combined_kernel.cpp:447, 451, 455`) then writes past the end of the `plan` /
`grouped_scores` / `k_slot` DRAM buffers — silent corruption of whatever the allocator placed next.
No loop bound, semaphore, or CB depends on the overflowing value, so it corrupts rather than hangs.

The production caller builds `leids` from `torch.arange(n_routed_experts)` sharded on the EP axis
(`ttml/models/deepseek/moe.py:241-248`), so ids are distinct today. Out-of-range values *in
metadata* are handled correctly (unmatched → the token is simply not routed to a local expert), so
only the `leids` side needs a `TT_FATAL`.

### 4.2 FINDING (Low–Medium, shared with `moe_ungroup`) — last-chunk zero-pad uses a mis-aligned NoC L1 destination when `H % 8 != 0`

`moe_group_combined_kernel.cpp:589-591`:

```cpp
noc_async_read(row_noc, dst + row_off, read_bytes);
if (pad_bytes > 0U) {
    noc.async_write_zeros(src0_cb, pad_bytes, {.offset_bytes = row_off + read_bytes});
}
```

`Noc::async_write_zeros` is a NoC **loopback read** from `MEM_ZEROS_BASE`
(`tt_metal/hw/inc/internal/tt-1xx/noc_zero_l1.inl:12-39`) whose destination is
`cb.get_write_ptr() + offset_bytes` (`fill_zeros_async` → `dataflow_utils.hpp:173-176`). The
Wormhole NoC contract is explicit: *"the alignment of source and destination start addresses (i.e.
bits [3:0]) must be identical. If the alignment is not identical, the one from destination address
is assumed"* (`tt_metal/hw/inc/internal/tt-1xx/wormhole/noc/noc.h:54-58`).

Derivation: `hidden_chunk_bytes = tiles_per_chunk·64` and `row_off = r·hidden_chunk_bytes` are both
multiples of 16, and `read_bytes = last_chunk_bytes = H·2 − prior_chunks_bytes`, so
`dst % 16 == (2H) % 16 == 2·(H % 8)`. With `MEM_ZEROS_BASE % 16 == 0`, the two alignments differ
whenever `H % 8 != 0`.

Concrete trigger: `H = 33, D=1, B=1, S=32, E_local=2, K=2` → `Wt=2, num_chunks=1,
tiles_per_chunk=2, hidden_chunk_bytes=128, last_chunk_bytes=66, pad_bytes=62`, so
`dst % 16 == 2`.

**Impact.** With Watcher enabled this trips `DebugSanitizeNocAlignment`
(`tt_metal/hw/inc/internal/debug/sanitize.h:606-616`, which fires when
`(worker_addr & alignment_mask) != (noc_addr & alignment_mask)`) — reported as a hang/abort, not a
warning. Without Watcher the *payload is still zeros*: the hardware substitutes the destination's
low bits on the source side, and `MEM_ZEROS_BASE + (dst & 0xF)` remains inside the zero region
(`pad_bytes <= 2·(Wt·32 − H) + (num_chunks−1)·64 <= 254` for all reachable configs). So it is
benign-but-technically-invalid on release runs and a hard failure under Watcher.

**`moe_ungroup` has the identical pattern** at
`moe_ungroup/device/kernels/dataflow/moe_ungroup_rmw_writer.cpp:246`:
`fill_zeros_async(noc, cb_existing_rm, pad_bytes, r*hidden_chunk_bytes + chunk_bytes)` with
`chunk_bytes = last_chunk_bytes`. Every other zero-fill in both ops uses a 64-byte-multiple offset
and is fine. Fix shape: round the pad offset down to a 16 B boundary and start the fill there (the
re-zeroed bytes are harmless), or zero the whole row before the data read.

### 4.3 FINDING (Low, Blackhole-only) — host/kernel disagreement on `off_page_bytes` overlaps `cursors[]` with `shared_local_counts[]`

`moe_group_program_factory.cpp:154`:

```cpp
const uint32_t off_page_bytes_host = tt::round_up((e_local + 1U) * sizeof(uint32_t), kL1_ALIGN);
```

`kL1_ALIGN` is the literal `32` (line 37). The kernel takes the same quantity from the
TensorAccessor (`moe_group_combined_kernel.cpp:115`), which is
`round_up(page_size, DRAM_ALIGNMENT)` — 32 on Wormhole but **64 on Blackhole**. Every other page
size in the factory correctly uses `hal::get_dram_alignment()` (lines 159, 167), and the comment at
lines 156-158 explicitly calls out this exact hazard for `leids_buf` — line 154 is the one that was
missed.

Concrete, Blackhole + `e_local = 32`: host `kStageBytes = max(round_up(132,32), 128) = 160`; kernel
`STAGE_U32·4 = round_up(132,64) = 192`. The kernel's private header then lays out `counts` at +256,
`offsets` at +384, `cursors` at [516, 644), while the host's `shared_tables_offset` (CT arg) is
`round_up(160 + 64 + 388, 32) = 640`. So `cursors[31]` aliases `shared_local_counts[core 0][expert 0]`.
Divergence occurs whenever `round_up((e_local+1)·4, 32)` is an odd multiple of 32 — i.e.
`e_local ∈ {32..39, 48..55, 64..71, …}`.

**Currently benign**, and I checked why: `shared_local_counts` is fully consumed by the lead in the
phase-2 reduce (`moe_group_combined_kernel.cpp:299-323`), which the phase-1 semaphore fan-in orders
strictly before the first `cursors[]` write at line 401; the overlap is bounded at 32 bytes so it
can never reach `shared_per_core_start`; and non-lead cores never read their own copy of the table.
It is a real host/kernel contract violation and a landmine for any reordering. One-line fix: use
`dram_align_bytes` at line 154.

### 4.4 Verified clean

**Semantics.** For each token `t` and each local expert slot `e`, the *first* `ki` with
`metadata[t,ki] == local_expert_ids[e]` produces one grouped row; the `break`
(`moe_group_combined_kernel.cpp:261, 461`) guarantees at most one row per `(token, expert)` —
exactly the invariant `moe_ungroup` documents as its no-atomics precondition. Unrouted tokens are
simply absent. **There is no capacity-drop path at all**, because `T_cap` is a proven upper bound.

**`grouped` pad rows ARE zeroed.** `moe_group_combined_kernel.cpp:584-585`:
`if (src == SENTINEL) noc.async_write_zeros(src0_cb, hidden_chunk_bytes, {.offset_bytes = row_off});`
Only the **tail** beyond `offsets[E_local]` is left as allocator garbage, deliberately and
documented (`moe_group_worker_writer.cpp:6-15`). `plan`, `grouped_scores`, and `k_slot` are
pre-filled across the **whole** `T_cap` (`combined_kernel.cpp:325-368`: plan → `SENTINEL`,
grouped_scores → zeros from `MEM_ZEROS_BASE`, k_slot → `K_SLOT_SENTINEL`). This matters — see Other
Potential Issues #1.

**`T_cap` sufficiency.** For distinct `leids`,
`offsets[E_local] = Σ_e round_up(Σ_c round_up(cnt[c][e], 8), 32) <= active + e_local·(7·num_workers + 31)`,
against a budget of `min(e_local,k)·T + e_local·(32 + 7·num_total_cores)` with
`num_workers <= num_total_cores` (the host uses the full grid at
`moe_group_device_operation.cpp:166-172` while the factory may use fewer workers at
`moe_group_program_factory.cpp:107-110` — erring on the safe side). Kernel
`CURSOR_ALIGN = L1_ALIGN_U32·2 = 8` matches host `cursor_align = l1_align/2 = 8` on both arches.

**Semaphore ledger.** `phase1_sem` and `phase3_sem` take exactly `num_workers−1` increments, one per
non-lead core, each issued after its `noc_async_write_barrier`; the lead waits for exactly that, and
`noc_semaphore_wait` uses `!=`, so exactness matters and is satisfied. `phase2_sem` and
`plan_ready_sem` are *set* (not incremented) to 1 via `mcast_sender_signal_receivers_loopback`
(`dataflow_utils.hpp:652-657`), which is idempotent and safe for multiple waiters — and, because it
sets rather than accumulates, the lead's own copy does not drift across rounds. The lead's prefill
barrier (line 379) precedes the phase-2 broadcast, so no real plan entry can be overwritten by a
late sentinel. `noc_async_writes_flushed()` at line 376 is the correct primitive for restaging
`stage[]` between the counts and offsets writes. The mcast rectangle and
`mcast_num_dests_including_self` are both derived from the full compute grid (factory:234-240) and
semaphores are created on `all_cores` (`:207-210`), so every core in the rectangle has the L1 slot,
while the fan-in waits use `num_total_cores = num_workers` matched to the cores that actually run
kernels. The `if (my_slice_size > 0U)` guards (lines 242, 418) are load-bearing: without them a
zero-slice core would spin forever on `block_start += block_rows` with `block_rows == 0`.

**CB accounting.** Reader pushes `my_active_count · num_chunks` blocks of `tiles_per_chunk` to
`cb_src0`; compute waits/pops exactly `tiles_per_chunk` per block for `active_blocks` blocks; writer
does the same. Reader and writer compute `my_active_count` **independently** from identical inputs
(same `offsets[E_local]` from DRAM, same `my_start`/`my_count`/`stride`) using verified-identical
formulas. Zero-work cores publish 0 and all three kernels do zero iterations without hanging. No
single reserve exceeds capacity (`cb_src0`/`cb_out` are `2·tiles_per_chunk`, reserved
`tiles_per_chunk` at a time). Row-major stick bytes match tile bytes exactly:
`32 rows × hidden_chunk_bytes == tiles_per_chunk × 2048`.

**`async_write_zeros` / read interleaving.** Safe on WH/BH: `ncrisc_noc_read_set_state` writes only
`NOC_TARG_ADDR_COORDINATE` (+`NOC_AT_LEN_BE`) while plain `noc_async_read` fully reprograms all four
registers plus `CMD_CTRL`, so no stale state leaks; both paths increment the same read counter, and
`write_zeros_l1_barrier()` *is* `noc_async_read_barrier()`. The kernel calls both (lines 594-595) —
redundant on WH/BH but the correct portable form for Quasar.

**Args and partitioning.** Combined kernel: 25 scalars + 9 `TensorAccessorArgs` in the order plan,
dispatched, metadata, counts, offsets, leids, scores, grouped_scores, k_slot — exact host↔kernel
match, guarded by a `static_assert` on the total count. Writer: 7 scalars + 2 accessors, same guard.
Compute: 6 args. `override_runtime_arguments` updates all 9 reader and both writer buffer addresses;
the non-updated args derive only from `(d,b,s,h,e_local,k,t_cap)` and the device grid, all in the
program hash. The factory assigns the uniform `tiles_group_1` to every core and lets the runtime
`my_active_count` clip, which never loses a tile row since `ceil((max_active − ws)/N) <= tiles_group_1`
for all `ws`. `worker_idx == 0` maps to logical `(0,0)` = `lead_coord`. The `row_wise=false` default
in `split_work_to_cores` vs `row_wise=true` in `corerange_to_cores` is a cosmetic ordering difference
only — the index assignment is a bijection and `is_g1` is a membership test, not an index.

**`compute_program_hash` (deliberately absent) is the *most* complete of the five.** `moe_group`
takes the framework default (`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:991-1009`), which
hashes the full `MoeGroupAttributes` aggregate by reflection **plus every input tensor's
`TensorSpec`** (logical shape, dtype, page config, memory config, alignment) plus mesh coordinates —
strictly more than the narrowed custom hashes its siblings use, and it keeps the canonical-key
collision-resolution safety net that custom-hash ops opt out of.

**Group/ungroup ABI.** All four invariants `moe_ungroup.hpp` declares hold: `offsets[0] == 0`, every
`offsets[i]` is a multiple of 32 (`combined_kernel.cpp:313-323`,
`offsets[e+1] = round_up(running, 32)`), `T_cap` is a multiple of 32,
`offsets[E_local] <= T_cap`, and `plan` is SENTINEL over the entire `[0, T_cap)` before any real
entry lands.

### 4.5 Test gaps

1. **`num_chunks >= 2` is never exercised.** Tested `H` are 64/256/80; `num_chunks > 1` needs
   `H > 2048`, and production uses `H = 7168` (`num_chunks = 4`). The entire non-last-chunk path,
   `chunk_off_bytes` stepping, and `last_chunk_tiles < tiles_per_chunk` in the writer are untested.
2. **The multi-block metadata/scores streaming loop is never exercised**
   (`combined_kernel.cpp:243, 419`) — it needs a per-core slice > 1024 rows, i.e. ≈65 K tokens.
3. **The `fill[e] == PLAN_CHUNK` full-chunk flush (lines 444-460) is never exercised** — tested
   slices are 1–2 rows per core, so `fill` never reaches 32. Only the tail-flush path is covered.
4. **`H % 8 != 0` is untested** — `NonTileAlignedH` uses `H = 80`, a multiple of 8, so it misses
   finding 4.2 entirely. `H = 33` or `H = 68` would surface it under Watcher.
5. No `E_local = 1`, no `K = 1`, no `K = 3`; only `K ∈ {2,4}` and `E_local ∈ {2,32}`.
6. No duplicate-`leids` test (finding 4.1) and no negative/validation tests at all.
7. **`grouped` pad rows are explicitly skipped by the comparison**
   (`moe_group_op_test.cpp:291-294`), so the "SENTINEL rows are zeroed" property that
   `moe_ffn_swiglu` depends on is never asserted.
8. No autograd/backward test for `moe_group_op`, and nothing pins the forward-plan ≡
   backward-recomputed-plan invariant that `moe_ungroup_op`'s backward silently relies on.
9. Program-cache reuse *is* incidentally covered — `BasicShape`, `ExpertZeroActive` and
   `AllTokensActiveForAllExperts` share attributes, so runs 2 and 3 hit
   `override_runtime_arguments` with fresh buffer addresses.

The reference model itself is strong: it reproduces the exact per-core slicing, `CURSOR_ALIGN`
padding and 32-row rounding, and compares `plan`, `k_slot`, `counts`, `offsets`, `grouped_scores`
and active `grouped` rows. The problem is shape coverage, not reference quality.

---

## 5. `moe_ungroup`

### Verdict: the read-modify-write race hypothesis is DISPROVED for the in-tree pipeline. Four real findings, none of them a live miscompute.

### 5.1 The RMW-race question — disproved

Ownership is **by grouped tile-row within one expert**, and within an expert `plan` is injective:
`moe_group` breaks after the first matching k-slot (`moe_group_combined_kernel.cpp:461`), so a token
appears at most once in an expert's segment, and `slice_for_core`
(`moe_ungroup/device/kernels/moe_ungroup_utils.hpp:22-29`) hands out disjoint half-open ranges
covering `[0, total)` exactly. Two cores in the same expert phase therefore always target disjoint
output rows.

Worked example (`AllTokensActive`, the maximal-collision case): `D=2, B=1, S=32` → 64 tokens,
`E=2, top_k=2, E_local=2`, grid 8×8. Every token gets a contribution from **both** local experts, so
every output row is RMW'd twice. `offsets = [0, 64, 128]` → 2 tile-rows per expert;
`slice_for_core(2, 64, i)` gives core 0 tile-row 0 (rows 0-31) and core 1 tile-row 1 (rows 32-63),
disjoint by injectivity. The two contributions to a given token land in **different barrier phases**.

Cross-expert ordering is correctly enforced: the writer's `noc_async_write_barrier()`
(`moe_ungroup_rmw_writer.cpp:274`) flushes expert *e* before `brisc_signal_done_wait_release()`
(`:292-294`), and the reader's `handshake_then_barrier_then_release` (`moe_ungroup_reader.cpp:81-93`)
waits for the local `brisc_done`, runs the global fan-in + loopback mcast, then releases BRISC. So no
core can issue an expert-*(e+1)* RMW read until every core has flushed expert *e*.

The handshake ledger balances on every path: the writer does 1 (post-pre-zero, `:138`) +
`(e_local−1)` = `e_local`; the reader does `e_local` (one at the top of each expert). Zero-work cores
and zero-row experts still traverse both loops. The fan-in resets `up_sem` to 0 *before* the mcast
(`reader:64-70`), and a core's round-*n+1* increment provably follows its round-*n* `down_sem` reset,
so the equality-wait cannot over- or under-count. Deadlock freedom comes from placing the handshake
*before* the reader pushes expert *e*'s tiles (`reader:139-146`), which breaks the
reader→`cb_src0`→compute→`cb_out0`→BRISC→`brisc_release`→reader cycle.

Semantics are the exact inverse of `moe_group` with the router probability folded in:
`ungrouped[plan[i]] += grouped_scores[i] · expert_out[i]`, where
`grouped_scores[i] = scores[plan[i], k_slot[i]]`. Sentinel rows carry `grouped_scores == 0` **and**
are skipped in `write_chunk` (`writer:226-231, 268-270`), so they are doubly harmless — even if
`expert_out` held NaN there. Tokens with no local expert stay zero via the pre-zero
(`writer:130-137`), whose per-core slices union to exactly `[0, total_rows)`, followed by a global
barrier.

### 5.2 FINDING (Medium) — `compute_program_hash` omits memory configs and three of four input tensors

`moe_ungroup_device_operation.cpp:103-107` hashes only `attrs`, `expert_out.dtype()`, and
`expert_out.logical_shape()`. But the writer's `TensorAccessorArgs` (CT args 11+,
`moe_ungroup_program_factory.cpp:251-254`) bake `IsDram` and the DRAM aligned page size for
`ungrouped`, `plan`, `offsets`, and `grouped_scores`.

Trigger: call once with everything DRAM-interleaved, then again with identical
`(e_local, d, b, s, h, t_cap)` and identical `expert_out` but `plan` moved to `L1_INTERLEAVED`. The
hash matches → cache hit → validation is skipped → `plan_addrgen` still decodes `is_dram = true`, so
`plan_addrgen.get_noc_addr(0, tr*128)` (`writer:172-174`) forms a DRAM NoC address from an L1 base.
`plan_buf` fills with unrelated DRAM contents and rows are scattered to arbitrary `flat` indices —
including out-of-range DRAM writes at `:271`. Silent, no fatal.

### 5.3 FINDING (Medium) — the `offsets[e] % 32 == 0` ABI invariant is documented but never enforced

`moe_ungroup.hpp:25-27` states it; validation checks only `t_cap % 32 == 0`
(`device_operation.cpp:83`). `expert_slice_for_core` truncates: `expert_start_tr = offsets[e]/32`,
`expert_total_tr = (offsets[e+1] − offsets[e])/32` (`moe_ungroup_utils.hpp:43-44`).

Concrete trigger for a direct caller: `e_local=2`, `offsets=[0, 40, 72]`, `T_cap=96`. Expert 0 →
`start_tr=0, total_tr=1` (rows 0-31; **rows 32-39 silently dropped**). Expert 1 →
`start_tr = 40/32 = 1, total_tr = (72−40)/32 = 1` → tile-row 1 = rows 32-63, which *includes expert
0's rows 32-39* and drops expert 1's rows 64-71. Beyond the dropped rows, the two experts' tile-row
ranges now overlap — so the "distinct tokens within one expert" premise that makes the parallel
scatter safe **no longer holds**, and the disproof in 5.1 stops applying. Not reachable from the
in-tree producer (`moe_group` does `round_up(running, 32)`), so this is a missing guard rather than a
live bug — but `moe_ungroup` is a public op with a documented direct-caller contract.

### 5.4 FINDING (Low–Medium) — accumulation dtype: bf16 DRAM round-trip plus an avoidable DST rounding

`create_compute_kernel(..., /*fp32_dest_acc_en=*/false)` (`moe_ungroup_program_factory.cpp:266-272`).
Per expert touching a token the compute kernel does `mul_tiles_bcast_cols` → DST (16-bit mode, so
`w·x` is rounded to bf16) → `add_reuse_dest_tiles` → `pack_tile` → untilize → bf16 → DRAM. A token
with `top_k = 8` local hits therefore takes **8 sequential bf16 roundings of the running sum**,
against an fp32 reference (`tests/ops/moe_ungroup_op_test.cpp:56-80`). Bound ≈ `k·2⁻⁸` ≈ 3 %
relative, versus the test's `rtol = 5e-2` — passing, but with little margin at
`NIGHTLY_RealShapeLargeE` (`D=8, S=1024, H=2048, E=96, K=8, E_local=96`). Enabling
`fp32_dest_acc_en` would remove the mul-result rounding for free: only `DST[0]` is used, so DST
capacity is not a constraint.

### 5.5 Lower-severity findings

- **(Low–Medium) The `H % 8 != 0` zero-pad alignment issue of finding 4.2 applies here too**, at
  `moe_ungroup_rmw_writer.cpp:246`.
- **(Low) Barrier comments name the wrong NoC.** `moe_ungroup_reader.cpp:9-11` and
  `moe_ungroup_rmw_writer.cpp:10-11` claim the mcast runs "on NOC_0" and justify the corner placement
  with NOC_0 routing. The reader is a `ReaderDataMovementConfig` → RISCV_1 (NCRISC) →
  `NOC::RISCV_1_default` = **NOC_1**. The code is still correct (`get_noc_addr` /
  `get_noc_multicast_addr` apply the `DYNAMIC_NOC_X/Y` mirroring for the active noc), but the stated
  reasoning is false and would mislead a future edit.
- **(Low) `worker_group_2` is unconditionally empty** (`program_factory.cpp:89-90`), so all `is_g1`
  branches and the four `*_kernel_g2` shared variables are dead. `reader_kernel_g2` /
  `writer_kernel_g2` default to `KernelHandle{}` == 0, which is a **valid** handle (the first kernel
  created); if group 2 ever becomes non-empty without the matching `CreateKernel`,
  `SetRuntimeArgs(program, 0, ...)` silently targets the wrong kernel instead of erroring.
- **(Low) Missing validation:** `d*b*s > 0`, `offsets[e_local] <= t_cap`, and `plan[i] < d*b*s` are
  all unchecked. An out-of-range `plan[i]` becomes an unguarded out-of-bounds DRAM write at
  `writer:232` / `:271`.
- **(Low, fragility) `fill_zeros_async` on an already-pushed CB.** `writer:123` pushes `cb_scratch`,
  then `:130` calls `fill_zeros_async(noc, cb_scratch, h*2U)`, which resolves to
  `get_write_ptr(cb_scratch)`. This lands on `zero_buf_addr` **only because** `cb_scratch` has
  exactly one page, so `cb_push_back` wraps `fifo_wr_ptr` back to the CB base. Making `cb_scratch`
  multi-page would zero the *next* CB and leave `zero_buf` uninitialized — which the pre-zero would
  then broadcast into every output row.

### 5.6 Verified clean

COL-broadcast weight tile: `mul_tiles_bcast_cols` is a per-row scalar broadcast across columns
(`bcast.h:398-401`), and the writer populates column 0 of faces 0 and 2 (`writer:205-209`) — exactly
the face layout a `REDUCE_ROW` result occupies. I chased the "mul_tiles_bcast_cols accumulates into
dst" comment in `rmsnorm_bw_kernel.cpp:81-82` to the LLK: `eltwise_binary_configure_mop_standard`
hardcodes `acc_to_dest = 0` for `ELWMUL`
(`tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_binary.h:160-181`) — ELWMUL **overwrites** DST, so
there is no stale-DST accumulation bug. `add_reuse_dest_tiles<DEST_TO_SRCA>(cb, in_idx, dst_idx)`
argument order matches `eltwise_binary.h:440`. `pack_tile(0, cb_combined, i)` with the default
in-order mode packs sequentially, coinciding with the intended index. Only `DST[0]` is used.

Chunk arithmetic proven symbolically: with `n = ceil(Wt/64)` and `tpc = ceil(Wt/n)`,
`last_chunk_bytes = h·2 − (n−1)·tpc·64` satisfies `0 < last_chunk_bytes <= hidden_chunk_bytes`
(from `h·2 <= Wt·64` and `Wt − (n−1)·ceil(Wt/n) <= ceil(Wt/n)`), so `pad_bytes` never underflows and
chunk byte ranges tile `[0, h·2)` with no gap or overlap. **No CB pointer drift**: `cb_existing_rm`
is 64 pages reserved 32 at a time; `cb_w` is 2 pages reserved 1 at a time; `cb_src0`/`cb_out` are
`2·tpc` reserved `tpc` at a time — every capacity is an exact multiple of its granularity.
`32 · tpc · 64 == tpc · 2048` makes the row-major view of the tile-paged `cb_out` exact. L1 is
bounded: `tiles_per_chunk <= 64` for all `h`, so total CB use ≈ 1 MiB regardless of hidden size.
Every CB base is aligned to the **DRAM** alignment (`program.cpp:1729`) and all other in-CB offsets
are multiples of 64 (the single exception is finding 4.2/5.5). CT/RT arg agreement is index-exact
and both kernels carry a `static_assert` on the accessor chain consuming the full CT-arg stream.
`override_runtime_arguments` covers all six buffer addresses; the only other RT value
(`worker_idx`) is invariant across cache hits.

### 5.7 Test gaps

1. **No correctness test ever runs `num_chunks > 1`** — that requires `H > 2048`, and every
   correctness test uses `H ∈ {64, 80, 256, 2048}`. Dead in test: the `enqueue_chunk(chunk+1)`
   prefetch (`writer:279-281`), `cb_existing_rm` double-buffering across chunks,
   `prior_chunks_bytes != 0`, `last_chunk_bytes != hidden_chunk_bytes`, and the reader's
   partial-chunk zero-fill (`reader:165-172`). `moe_profile_sweep_test.cpp` does hit
   `H = 4096/7168/8192` but **validates nothing** (0 assertions, all four tests `DISABLED_` and
   double-gated behind `TTML_RUN_PROFILE_TESTS=1`).
2. **No backward/gradient test for `moe_ungroup_op` anywhere.** Its backward
   (`ops/moe_ungroup_op.cpp:41-86`) re-runs `moe_group` with `dummy_scores` to *recompute* the plan
   rather than reusing the forward's, so correctness rests on bit-identical plan recomputation
   (grid-size-dependent via `t_cap`). Untested, and nothing asserts the invariant.
3. **The `H = K` regime is entirely untested.** `moe_group_op.cpp:108` calls `moe_ungroup` with
   `H = K` (typically 2–8); every `moe_ungroup` test uses `H >= 64`.
4. `rtol = 5e-2` (`moe_ungroup_op_test.cpp:25-26`) is ~12× looser than bf16's ~0.4 % relative
   precision — wide enough to hide several-percent mis-scaling in what is mostly data movement plus
   one multiply. (`moe_group_op_test.cpp:27-28` at 1e-3 is appropriate.)
5. `moe_ungroup_reference` (`moe_ungroup_op_test.cpp:56-80`) consumes `plan`/`grouped_scores` read
   back **from the implementation**, so a wrong `moe_group` still passes. Only
   `check_group_ungroup_roundtrip` (`:172-196`) uses an independent closed form.
6. Only one `H` tail value (80, tail 16); no `H < 32`, no odd tail, no `H % 8 != 0`. No test feeds
   `offsets` from anything but `moe_group`, so finding 5.3 is never negatively tested. No
   program-cache-reuse test with different buffers.

---

## 6. Autograd wrappers (all five ops)

### 6.1 FINDING (Medium) — `mla_qkv_assemble`'s backward dereferences all three output grads unconditionally

`tt-train/sources/ttml/ops/mla_qkv_assemble_op.cpp:36-37`:

```cpp
auto [dq_pre, dkv_up, dk_pe] = ttml::metal::mla_qkv_assemble_bw(
    out_q->get_grad(), out_k->get_grad(), out_v->get_grad(), ...);
```

`Tensor::get_grad()` returns `m_grad` verbatim (`autograd/tensor.cpp:143-149`); when no consumer ever
called `add_grad`, that is a **default-constructed `ttnn::Tensor`**. Nothing checks
`is_grad_initialized()`. Because the sync nodes at `:47-48` make `out_q`'s lambda run whenever the op
is reached at all, consuming only a subset of `{q, k, v}` — a K/V-cache path, or a test that
backprops through `q` alone — hands an unallocated tensor to the device op.

This deviates from the sibling `ops/moe_group_op.cpp:61, 72-74`, which **does** guard with
`is_grad_initialized()`. It fails loudly (validation immediately calls `tensor.storage_type()`), so
the impact is a crash rather than wrong numbers. Not hit by the shipping MLA module, which consumes
all three (`ttml/models/deepseek/mla.py:144-150`).

### 6.2 Verified clean

- **Lifetime:** every capture in all four wrappers (`mla_q_rope.cpp:29`,
  `mla_qkv_assemble_op.cpp:35`, `moe_group_op.cpp:48`, `moe_ungroup_op.cpp:41`) is **by value**.
  `TensorPtr` is a `shared_ptr` and `ttnn::Tensor` is a refcounted handle, so nothing dangles. No
  captured references to locals, loop variables, or temporaries; no raw `ttnn::Tensor&`. No
  `shared_ptr` cycle: `Tensor` holds a `NodeId` (index + `Graph*`), not a `shared_ptr` to its node.
  `moe_group_op.cpp:126-129`'s `std::move` of `plan`/`offsets`/`k_slot` happens *after* the lambda
  copy-captured them at `:48` — safe.
- **Accumulation, not overwrite:** every input gradient goes through `add_grad`
  (`mla_q_rope.cpp:40`; `mla_qkv_assemble_op.cpp:38-40`; `moe_group_op.cpp:64,109`;
  `moe_ungroup_op.cpp:67,85`), which accumulates with a non-in-place `ttnn::add`
  (`autograd/tensor.cpp:52-62`). This matters concretely: `x` feeds both the MoE and the shared
  experts in `moe_sparse_ep.py`.
- **Gradient completeness:** every differentiable input receives a gradient, including the router
  `scores` (`moe_group_op.cpp:109`) and `grouped_scores` (`moe_ungroup_op.cpp:85`).
  `metadata`/`local_expert_ids`/`plan`/`offsets` are integer routing data — correctly
  non-differentiable. The analytic adjoints are correct as written, including the K-wide one-hot
  expansion for `d(scores)` (`moe_group_op.cpp:97-108`), the broadcast-sum for `d(k_pe)`, and the
  `Σ_h` dot product for `d(grouped_scores)` (`moe_ungroup_op.cpp:69-82`).
- **Sync-node ordering is provably correct.** `Tensor::backward` does a DFS post-order then reverses
  (`autograd/tensor.cpp:65-88`) — a valid topological sort — so for every edge `u→v`, `u` runs first.
  `out_k`/`out_v` linking to `out_q` therefore forces `dK`/`dV` to be accumulated before the mla grad
  lambda runs. `out_q->set_node()` at `:45` correctly precedes the `get_links` reads at `:47-48`; no
  cycle is created.
- **No in-place reuse hazards** in any wrapper.
- **`ones_gs` (`moe_group_op.cpp:51-56`) is safe** despite discarding the `grouped_scores == 0` pad
  defence, because the `moe_ungroup` writer skips SENTINEL rows outright at both read and write
  (`moe_ungroup_rmw_writer.cpp:226-231, 268-270`).
- **Build/registration is complete.** All five metal ops
  (`tt-train/sources/ttml/CMakeLists.txt:172-178, 224-234`), all four wrappers (`:64, 78-79, 84`),
  and all four tests (`tt-train/tests/CMakeLists.txt:76, 77, 82, 84`) are in the build. No
  dead-code-out-of-build issue.
- **No C++ model calls any of these wrappers** — the only consumers are the nanobind bindings
  (`nanobind/nb_ops.cpp:271, 286, 337, 400`) and Python (`ttml/models/deepseek/mla.py:143-145`,
  `moe_sparse_ep.py:123, 140`), plus one C++ test. Worth knowing when judging blast radius.

---

## Other Potential Issues (unproven, demoted, or out of scope)

1. **`d(expert_out)` can contain NaN in `expert_out`'s tail rows — but nothing reads them.**
   `moe_ungroup_op.cpp:66` computes `d_expert_out = multiply(grad_grouped, gs_col_tile)` over all
   `T_cap` rows. Beyond `offsets[E_local]`, `grad_grouped` is unwritten allocator memory
   (`moe_group_worker_writer.cpp:6-15`), and `garbage × 0` is **NaN** whenever the bf16 pattern has
   exponent `0xFF`. I initially ranked this as a headline finding (poisoning expert weight
   gradients) and then **disproved it**: (a) *interior* pad rows within `[offsets[e], offsets[e+1])`
   ARE zeroed by the kernel (`moe_group_combined_kernel.cpp:584-585`), so the in-comment
   justification at `moe_ungroup_op.cpp:61-63` is correct for them; and (b) `moe_ffn_swiglu`'s
   backward K-slices strictly to `[offsets[e], offsets[e+1])` via
   `variable_matmul_k_sliced(..., offsets_tensor=offsets, offsets_start_index=e, ...)`
   (`moe_ffn_swiglu_op.cpp:235-243, 258-275`), which excludes the tail. It remains a latent trap: any
   future dense consumer of `expert_out`'s gradient over `T_cap` inherits NaNs, and the cost of
   zeroing is one extra `moreh_full_like`.
2. **Program hash omits buffer type in four of the five ops.** `mla_q_rope`,
   `mla_qkv_assemble_fw/bw`, and `moe_ungroup` all hash only `(args, dtype, logical_shape)`, while
   `TensorAccessorArgs` bakes `IsDram` into compile-time args. Reported concretely for `moe_ungroup`
   (5.2) because it is the worst case there (three unhashed tensors). This is a **codebase-wide
   tt-train convention** (`softmax`, `rmsnorm_fw`, `layernorm_*` etc. do the same), not specific to
   these ops. `moe_group` is the exception and is *more* correct for omitting a custom hash entirely.
   Note that the related "missing `validate_on_program_cache_hit`" concern is a **non-issue**: the
   framework falls back to `validate_on_program_cache_miss` on a hit
   (`ttnn/api/ttnn/device_operation.hpp:263-267`,
   `ttnn/api/ttnn/mesh_device_operation_adapter.hpp:229-235`), so dtype/layout/INTERLEAVED gaps are
   caught every dispatch — buffer type is the only program-affecting property that escapes.
3. **`mla_q_rope` with `qk_nope_dim = 0` creating a zero-size CB** — `set_page_size` accepts it, but
   the L1 allocator path and the kernel-side CB config write for `num_pages == 0` were not traced,
   nor was it confirmed that `get_tile_size(cb_nope)` still returns 2048 (the writer uses that value
   as the *rope* write stride). Needs a run.
4. **`LLK_ASSERT` build gating for finding 1.1** — the default is off (`rtoptions.hpp:212`), so the
   overrun is silent in normal runs. Whether any CI configuration in this repo sets
   `TT_METAL_LLK_ASSERTS` was not checked.
5. **Cross-RISC store ordering in `moe_ungroup`'s local handshake.** NCRISC does `*brisc_done = 0`
   then `*brisc_release = 1` (`reader:87,92`) while BRISC does `*brisc_release = 0` then later
   `*brisc_done = 1` (`writer:72-76`). Correctness needs the two RISCs' L1 stores to retire in
   program order at the L1 port. Almost certainly safe on in-order Tensix RISC-Vs, but no
   architectural guarantee was found in-tree.
6. **`ComputeKernelSentinel` reaction to `mla_q_rope`'s double `compute_kernel_hw_startup`**
   (`mla_q_rope_kernel.cpp:115-117`). The double call is an accepted idiom — the identical
   `TODO(#52395)` pattern is verbatim upstream (`ttnn/.../compute/rotary_embedding_llama.cpp:60-63`)
   — and is safe here only because all nine CBs share one data format. Whether a sentinel-enabled
   build would flag the subsequent `matmul_init` state change was not determined.
7. **`moe_group`'s `last_chunk_tiles` underflow for absurd hidden sizes.**
   `moe_group_program_factory.cpp:81` computes `Wt − (num_chunks−1)·tiles_per_chunk`; this stays
   positive for all `num_chunks <= 65`, i.e. `H <= ~133 000`. Beyond that it wraps. Not reachable for
   any plausible model.
8. **`moe_group`'s serial prefill cost.** The lead core alone writes all `3 × T_cap` sentinel/zero
   entries (`combined_kernel.cpp:360-368`) — ~9 400 outstanding writes for a 100 K-row `T_cap`.
   Correct (throttled by command-buffer readiness) but a likely latency floor. Needs profiling.
9. **Non-canonical input padding.** If a caller passes a TILE tensor whose `padded_shape` is not
   `round_up(logical_shape, 32)` (e.g. extra padding from a slice), the MLA ops' factories (which
   read `padded_shape`) and `compute_output_specs` (which reads `logical_shape`) would disagree on
   the tile width, and the writer would address a differently-shaped buffer. Exotic; not shown to be
   reachable through any in-tree path.
10. **`moe_group`'s multicast rectangle vs. the virtual worker grid.** `program_factory.cpp:234-240`
    assumes `worker_core_from_logical_core` maps the logical grid onto a contiguous virtual rectangle
    of exactly `grid.x·grid.y` cores, so `mcast_num_dests_including_self` matches the rectangle. This
    holds for the virtual coordinate scheme, but the harvesting path was not traced.

---

## Appendix — method

- Every op's full source was read line by line (host op, device operation, program factory, all
  kernels), plus `metal/common/dataflow_utils.hpp`, `metal/common/program_utils.hpp`, the autograd
  wrappers, `autograd/tensor.cpp`, and the five test files.
- Helper semantics were taken from source, never assumed: `read_tiles_by_row` /
  `read_full_row_tiles` / `write_*` (`dataflow_utils.hpp:376-561`), `fill_zeros_async` /
  `Noc::async_write_zeros` (`dataflow_utils.hpp:173-176`, `noc_zero_l1.inl`), `pack_tile`
  (`tt_metal/hw/inc/api/compute/pack.h`), `llk_push_tiles` / `llk_wait_for_free_tiles`
  (`llk_io_pack.h`), `get_output_tile_address` (`llk_pack_common_api.h`), the matmul unpack base
  address (`llk_unpack_AB_matmul_api.h`), `get_dest_max_tiles` (`ckernel.h`), `set_dst_write_addr`
  (`cmath_common.h`), `split_work_to_cores` (`work_split.hpp`), `CircularBufferConfig::set_page_size`
  (`circular_buffer_config.cpp`), the NoC alignment contract (`wormhole/noc/noc.h:54-58` and
  `debug/sanitize.h:606-616`), and the cache-hit validation path (`device_operation.hpp`).
- The two high-severity findings were each derived **twice independently** and reconciled, and their
  load-bearing LLK facts were re-verified directly against the sources.
- Reference implementations used for cross-checking: upstream
  `ttnn/.../rotary_embedding_llama`, the in-repo PyTorch baseline
  `ttml/models/deepseek/torch_baseline.py`, `models/common/tensor_utils.py`, and the tests' own
  xtensor references.
- One candidate headline finding (NaN pad rows poisoning MoE expert weight gradients) was
  investigated, disproved against the kernel source, and demoted to Other Potential Issues #1.
