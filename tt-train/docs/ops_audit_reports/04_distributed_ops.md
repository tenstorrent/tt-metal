# AutoDebug — tt-train distributed ops correctness audit

**Scope for this run:** `tt-train/sources/ttml/ops/distributed/` — `comm_ops` (all_reduce, all_gather,
scatter, reduce_scatter, broadcast, ring_shift), `losses` (vocab_parallel_cross_entropy_loss),
`pipeline_parallel_comm_ops` (intermesh_send/recv), `ring_attention_sdpa` — plus the device ops and
`ttnn_fixed`/`core/distributed` layers they lower through, and `tt-train/tests`.

**Method:** static reading only, no hardware. Repo root `/Users/jmalone/work/tt-metal`, branch
`jmalone/async-rl` @ `4f221dfb62d`. Every claim below is anchored to `file:line`. Findings that could
not be proven from source are quarantined in *Other Potential Issues*.

---

## Headline findings (severity-ranked)

| # | Severity | Op | Finding |
|---|---|---|---|
| **H1** | **Critical** | `ring_attention_sdpa` | Backward feeds the **per-chunk** output/lse to `ring_sdpa_bw` instead of the **global** ones. `dQ` and `dK` are systematically wrong (~50 % relative) for every `ring_size ≥ 2`. `dV` and the forward are exact. |
| **H2** | **High** | `ring_attention_sdpa` | All 9 tests in `ring_sdpa_test.cpp` abort on a `TT_FATAL` on their first op call. The op has **never** been tested. |
| **H3** | **High** | `losses` (device op) | `select_target_logit` / `subtract_at_target` readers override the target buffer's DRAM page stride with the *unaligned* logical row size, corrupting target reads when `batch > DRAM banks` and `S % 8 != 0`. |
| **H4** | **High** | `losses` | `ttnn::max(logits, 3)` **mutates the caller's logits tensor in place** (TTNN reduce pre-fills tile padding — proven). With `S % 32 != 0` this makes the backward's logits gradient `NaN` in the padded rows — high-confidence, one hardware-dependent link (`-inf − (-inf)`). |
| **H5** | **Medium-High** | `comm_ops` | `ring_shift`'s `ring_size <= 1` early-return is dead code — the even-size `TT_FATAL` fires first. Any mesh/axis combination with an axis of size 1 aborts instead of no-op'ing. Compounded by the `nullopt` default selecting axis **0** while the header documents axis **1**. |
| **H6** | **Medium** | `ring_attention_sdpa` | The ring ops call `sdpa_bw`/`sdpa_fw` program factories directly, bypassing ~30 validations — including the tile-alignment check. A non-tile-multiple `S_local` silently corrupts off-diagonal chunks. |
| **H7** | **Medium** | `comm_ops` | `all_reduce`'s **default** `noop_backward=false` all-reduces the incoming grad. Composed with `scatter` in `RowParallelLinear(input_is_parallel=false)` this yields gradients `tp_size×` too large. The existing test compensates for it rather than fixing it. Caller-side; no C++ production model hits it, but the Python default does. |
| **H8** | **Medium** | `pipeline_parallel_comm_ops` | No cross-rank size/dtype agreement check anywhere; on the MPI path an under-length send **silently succeeds**, leaving uninitialized DRAM in the tail. Zero test coverage. |
| **H9** | **Medium** | all | **No test in scope runs in CI.** Every distributed test is gated behind an N300-only or exactly-32-chip guard, while the CI SKUs are single-card Blackhole; all `NIGHTLY_*` tests are disabled by a hard-coded `constexpr bool = false`. |

---

# Per-operation findings

## 1. `ops/distributed/comm_ops.cpp` — `reduce_scatter`

**No issues found in the op itself.**

Verified:
* Forward `y_d = slice_d(Σ_r x_r)` matches `ttnn::experimental::reduce_scatter_minimal_async`
  (`ttnn_fixed/distributed/ttnn_ops.cpp:166-187`); argument order/arity checked against the real
  declaration.
* Backward (`comm_ops.cpp:21`) is `all_gather(dy, dim)`, the exact adjoint: `∂L/∂x_r = concat_d(dy_d)`,
  identical on every `r`. Test `tests/ops/distributed/comm_ops_test.cpp:358` asserts both devices'
  grads are equal and **unscaled** — consistent.
* Accumulation uses `add_grad` (`autograd/tensor.cpp:35-63`), which accumulates out-of-place.
* Lambda captures (`comm_ops.cpp:19`) are all by value (`shared_ptr` + scalars). No dangling refs.

Contract gap (not a bug in this op): `reduce_scatter` is the only wrapper in `ttnn_ops.cpp` **without**
a `num_devices == 1` guard (compare `:89-91` and `:117-119`), so a size-1 axis dies with ttnn's opaque
message instead of a tt-train one.

Shape contract worth documenting: for `dim ∈ {2,3}` the backing op requires the **tile count**, not the
element count, to be divisible by the ring size
(`ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/.../reduce_scatter_validate_utils.cpp:40-48`).
Nothing in `comm_ops.hpp` says so.

## 2. `ops/distributed/comm_ops.cpp` — `scatter`

**No correctness issue found. Two secondary observations.**

Verified: with a replicated input, `reduce_scatter(x)_d = R·slice_d(x)`, and `× 1/R`
(`comm_ops.cpp:37`) gives `y_d = slice_d(x)`. Backward `all_gather(dy)` (`:42`) is the exact adjoint and
is the mutual inverse of `all_gather(GradOutputType::REPLICATED)`.

* **Implementation is wasteful and lossy for non-power-of-2 `R`.** It burns a full ring reduce-scatter
  plus an elementwise multiply to compute what `ttnn::mesh_partition` does locally with zero
  communication. For `R ∈ {2,4,8}` the BF16 `R·x → ÷R` round trip is exact (pure exponent shifts); for
  `R ∈ {3,5,6,…}` it is not. Note the conjugate op already uses `mesh_partition` for exactly this
  reason (`comm_ops.cpp:68`), so the two halves of one adjoint pair are implemented inconsistently.
* **`ops::distributed::scatter` has zero test coverage.** `comm_ops_test.cpp:312` and `:363` are named
  `TestScatterNotFullyTiled` / `TestScatterFullyTiled` but call `reduce_scatter` (`:328`, `:384`).

## 3. `ops/distributed/comm_ops.cpp` — `all_gather`

**No issue in either backward branch taken on its own.** Both are correct adjoints — for *different*
assumptions about the incoming gradient, and the caller picks:

* `GradOutputType::SHARDED` (**default**, `comm_ops.hpp:28`) → `reduce_scatter(dy)` = `slice_d(Σ_r dy_r)`.
  Correct when `dy` is a per-device **partial**.
* `GradOutputType::REPLICATED` → `mesh_partition(dy)` = `slice_d(dy)`, a pure local slice with no
  collective (verified: `ttnn/cpp/ttnn/operations/ccl/mesh_partition/device/mesh_partition_program_factory.cpp:50-68`).
  Correct when `dy` is the **full** replicated gradient.

The two differ by exactly a factor of `R`; `comm_ops_test.cpp:240-261` injects a *replicated* grad and
asserts `grad × num_devices`, i.e. it pins the SHARDED semantics. The production LM-head path correctly
selects `REPLICATED` (`modules/distributed/linear.cpp:117-118`).

**Undocumented divergence between the two branches** (`comm_ops.hpp` says nothing):

| branch | requirement | source |
|---|---|---|
| SHARDED | `padded_tiles(dim) % R == 0` | `reduce_scatter_validate_utils.cpp:40-48` |
| REPLICATED | `logical(dim) % R == 0` **and** the resulting slice is 32-aligned for `dim ∈ {-1,-2}` | `mesh_partition_device_operation.cpp:52-56`, `slice_device_operation.cpp:163-168` |
| SHARDED, `R == 1` | hard error | `reduce_scatter_minimal_async.cpp:41-42` |
| REPLICATED, `R == 1` | silent no-op | `mesh_partition.cpp:17-19` |

Concretely, on a 1×8 mesh with `dim=3, width=64`, the SHARDED backward **aborts** (`2 % 8 != 0`) where
the REPLICATED backward would have run.

`all_gather` also has no rank check where `all_reduce` requires rank 4 (`ttnn_ops.cpp:121-124`) — the
`all_reduce` check is in fact stricter than the backing op needs (`all_reduce_async.cpp:314-329`
unsqueezes rank < 2 itself).

## 4. `ops/distributed/comm_ops.cpp` — `all_reduce`

**The op is correct for both flag values. `H7`: the default value is the dangerous one, and one caller
gets it wrong.**

* `noop_backward = true` → identity backward. This is Megatron/fairscale's `g` operator and is the
  correct adjoint when `dy` is the full replicated gradient. Used by every production TP block.
* `noop_backward = false` (**default**, `comm_ops.hpp:22`) → `all_reduce(dy)`. Correct only when `dy` is
  a per-device partial. `comm_ops_test.cpp:76-98` injects a replicated grad and asserts
  `grad × num_devices`, pinning that semantics.

### H7 — `RowParallelLinear(input_is_parallel=false)` yields `tp_size×` gradients

`modules/distributed/linear.cpp:50`
```cpp
x = ops::distributed::all_reduce(x, /* noop_backward */ m_input_is_parallel, m_shard_dim);
```
`noop_backward` is tied to `m_input_is_parallel`, but the two are unrelated. The forward is
`y = Σ_d (slice_d(x) @ A_d)` in **both** cases, so `∂L/∂partial_d = dy` (identity) in both cases. The
`input_is_parallel=false` case only *additionally* prepends a `scatter`, whose own backward already
all-gathers and thus already produces a full gradient. fairscale — the reference cited in the comment at
`linear.cpp:45-48` — uses `reduce_from_model_parallel_region` (identity backward) unconditionally.

Effect: input, weight and bias gradients are all `R×` too large.

**The repo already knows.** `tests/modules/distributed/linear_test.cpp:476-477`:
> *"Use unscaled ones_grad for replicate layer because row parallel's all_reduce backward does
> all_reduce on grad (noop_backward=false), effectively multiplying by num_devices"*

and `:453-455` divides the TP layer's injected gradient by `num_devices` to compensate. CI stays green
while the layer is wrong.

Reachability: no C++ production model uses `input_is_parallel=false` (`gpt_block.cpp:19`,
`llama_block.cpp:42`, `grouped_query_attention.cpp:72` all pass `true`). It **is** reachable from Python
— `ttml/modules/linear.py:170` defaults it to `False`, and `ttml/modules/lora.py:196-208` and
`examples/qwen3/model_qwen3_distributed.py:177-180` both propagate it.

### Coverage
`comm_ops.cpp:81-82` (the `noop_backward == true` branch) is executed by **zero** tests.

## 5. `ops/distributed/comm_ops.cpp` — `broadcast`

**No correctness issue for its actual use. Two latent hazards, no test.**

Forward is identity (`comm_ops.cpp:93`), backward is `all_reduce(dy)` — Megatron's `f`. Correct exactly
when the replicated output is consumed by TP-**sharded** compute so each device's `dy` is a genuine
partial. That is its only production use (`modules/distributed/linear.cpp:112`, `ColumnParallelLinear`).
Unlike `all_reduce` it has no flag, so it hard-codes the partial assumption.

* **`create_tensor(tensor->get_value())` aliases the input's device buffer.** Confirmed:
  `Tensor::get_value()` defaults to `PreferredPrecision::HALF`, and for a BF16 tensor
  `AutocastTensor::get_tensor` returns the stored handle directly
  (`autograd/autocast_tensor.cpp:20-23, 61-65`); a `ttnn::Tensor` copy is shallow. No proven corruption
  — the only in-place ttnn writes in `sources/ttml/ops/` target locally-allocated scratch — but any
  future in-place write to the output silently corrupts the input.
* **FP32 input → BF16 output.** Because of the `HALF` default, `broadcast` of an FP32 tensor returns the
  cached BF16 *view*, not the FP32 master (the stale-cache hazard already flagged at
  `autocast_tensor.cpp:56-59`, issue #41657).
* **No direct test.** Only covered indirectly through `ColumnParallelLinear`, whose forward is identity
  so the forward tests prove nothing.

## 6. `ops/distributed/comm_ops.cpp` + `ttnn_fixed` — `ring_shift`

The autograd layer is **correct**: the adjoint of a ±1 ring permutation is the ∓1 permutation, and
`comm_ops.cpp:112-114` selects the opposite direction. The even/odd two-phase socket handshake is also
correct, including `ring_size == 2` — each device sends exactly once and receives exactly once, the two
phases build *different* connection vectors so `SocketManager::get_socket`
(`core/distributed/socket_manager.cpp:98-110`, keyed on the connection vector) allocates two distinct
sockets, and `send`/`recv` are enqueued device programs
(`ttnn/core/distributed/bidirectional_fabric_socket.cpp:16-20`), not blocking host calls — so no
deadlock and no double transfer. Rejecting odd `R` is correct: the parity partition genuinely breaks
(devices `R-1` and `0` are both even).

### H5a — `ring_size <= 1` early-return is dead code

`ttnn_fixed/distributed/ttnn_ops.cpp:213-217`
```cpp
TT_FATAL(ring_size % 2 == 0, "ring_shift requires an even number of devices in the ring, got {}", ring_size);
if (ring_size <= 1U) { return tensor; }     // unreachable: 1 % 2 == 1
```
Any configuration with `ring_size == 1` **aborts** where the code plainly intends a no-op. Triggers:
1×8 mesh with `cluster_axis=0`; 8×1 mesh with `cluster_axis=1`; a 1×1 mesh. Fix: swap the two
statements.

### H5b — `nullopt` cluster axis contradicts the documented behaviour

`ttnn_ops.cpp:211` uses axis **0**; `ttnn_ops.hpp:41` documents axis **1** for a 1-D fabric. On the
canonical 1×8 layout, axis 0 has size 1 → combined with H5a, a hard abort where the doc promises an
8-device ring. It works only by accident on an 8×1 mesh. (`cluster_axis.value() >= 0` at `:204` is a
tautology on `uint32_t`.)

Mitigating: the guard at `:203-209` requires `FABRIC_1D`/`FABRIC_1D_RING`, and tt-train's own
`enable_fabric()` only sets `FABRIC_2D*` (`ttnn_fixed/distributed/tt_metal.cpp:104,107`), so the nullopt
path is currently unreachable through tt-train's setup. Every test passes an explicit axis on an 8×4
mesh (`tests/ops/distributed/ring_shift_test.cpp:44,168-208`).

---

## 7. `ops/distributed/losses.cpp` — `vocab_parallel_cross_entropy_loss`

### Forward math: correct

With `m` = global max and `Z = Σ_v exp(x_v − m)`:
`:98` local max → `:101-102` all-gather + max → `m` → `:106-108` `exp(x−m)`, local sum, all-reduce → `Z`
→ `:112` `log_normalizer = m + log Z = logsumexp` → `:124-128` `target_logit = x_t` → `:134`
`per_pos = logsumexp − x_t`. That is exactly `L = log Σ_v exp(x_v) − x_target`. Matches the xtensor
golden (`tests/.../vocab_parallel_cross_entropy_loss_test.cpp:28-51`) and
`F.cross_entropy(reduction="mean")`. `inv_N = 1/(B·S)` (`:95`) is right — the reduction at `:137-138` is
over dims 0 and 2 only.

### Backward math: correct
`dL/dx_k = (softmax_k − onehot_k) · scale · dL/dout`, with `scale = inv_N` folded into both the softmax
multiply (`:176`) and the `subtract_value` (`:187`). Broadcasting is valid: `[B,1,S,V] × [B,1,S,1]` →
`SubtileBroadcastType::COL_B`, `× [1,1,1,1]` → `SCALAR_B`
(`binary_ng_device_operation.cpp:226-256`), and the broadcast operand's tile padding is never read.
Accumulation via `add_grad` is correct. Not registering `targets` as a graph parent is correct (integer
indices carry no gradient).

### REFUTED — the two most likely-looking bugs are not bugs

1. **`global_max` divergence across TP devices.** `ttnn`'s reduce unconditionally calls
   `fill_implicit_tile_padding` on every TILE input before reducing, with `-inf` for Max and `0` for Sum
   (`ttnn/cpp/ttnn/operations/reduction/generic/generic_reductions.cpp:115-117, 569-576`). So
   `ttnn::max(all_max_val, 3)` reduces only the logical `tp_size` columns, and `global_max` is provably
   identical on every device.
2. **Non-tile-multiple `local_V` inflating `global_sum`.** Same mechanism: `ttnn::sum(local_exp, 3)`
   zero-fills columns `[local_V, 32)` first.

Also refuted: the `all_gather` of a logically-1-wide tile along dim 3 is not garbage — it is routed to
`composite_all_gather` (`ttnn/cpp/ttnn/operations/experimental/ccl/composite_common.cpp:285-305,
345-413`), which untilizes/concats/re-tilizes with an explicit `0.0f` pad.

### H4 — `ttnn::max` mutates the caller's `logits`, producing NaN gradients when `S % 32 != 0`

`FillPadDeviceOperation::create_output_tensors` **returns the input tensor**
(`ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp:39-43`), so the
pre-fill is **in place**. `losses.cpp:98` therefore writes `-inf` into `logits->get_value()`'s own DRAM
buffer whenever `local_V % 32 != 0` **or** `S % 32 != 0`
(`fill_pad.cpp:17-23` early-returns otherwise).

Consequence chain for `S % 32 != 0`:
1. `:98` fills logits rows `[S,32)` with `-inf`.
2. `:102` `global_max` rows `[S,32)` = `-inf`.
3. `:106` / `:173` `subtract` with `COL_B` broadcast computes `-inf − (-inf)` = **NaN** in those rows,
   then `exp(NaN)`.
4. **Forward survives** — every downstream `ttnn::sum` (`:107,137,138`) re-fills those rows with 0.
5. **Backward does not** — `:173 → 175 → 176 → 180 → 189` contains no reduction, so
   `logits->add_grad()` receives NaN in rows `[S,32)`.

Trigger: `S % 32 != 0`, which `BackwardSmall` (B=1, **S=1**) hits. `xt::allclose` inspects only the
logical region, so the test cannot see it. Not reachable from the C++ models — `models/distributed/gpt2.cpp:72`
and `llama.cpp:76` both `throw` unless `max_sequence_length % 32 == 0` — but reachable from the nanobind
binding (`nanobind/nb_ops.cpp:162-167`).

Remaining uncertainty: whether the FPU with `fp32_dest_acc_en` really yields NaN for `-inf − (-inf)`
rather than saturating to `-inf`. If it saturates, `exp` gives 0 and the issue vanishes. Whether the NaN
then reaches `dW` through the linear backward's contraction over the padded `S` dim is **unproven**.

### H3 — target-index reads use an unaligned DRAM page stride (forward **and** backward)

`metal/ops/select_target_logit/device/kernels/dataflow/select_target_logit_reader.cpp:43`
```cpp
const auto target_addr_gen = TensorAccessor(target_accessor_args, target_address, target_page_size);
```
and the identical construct in
`metal/ops/subtract_at_target/device/kernels/dataflow/subtract_at_target_reader.cpp:40`.

The 3-argument `TensorAccessor` ctor's third parameter **overrides** `AlignedPageSize`
(`tt_metal/hw/inc/api/tensor/tensor_accessor.h:79-84`), and that value is used as the **inter-page
stride**:
```cpp
return bank_start + bank_base_address + (page_mapping.bank_page_offset * aligned_page_size) + offset;
```
(`tensor_accessor.h:307`). But `target_page_size` is the *unaligned logical row length*
`target.logical_shape()[-1] * element_size() == S*4`
(`select_target_logit_program_factory.cpp:99`, `subtract_at_target_program_factory.cpp:105`), whereas the
allocator's real stride is `align(page_size, alignment)`
(`tt_metal/impl/buffers/buffer.cpp:754-764`) — and that aligned value is exactly what the host already
baked into the compile-time args (`tensor_accessor_args.cpp:196-205`).

The sibling non-distributed op does it correctly, with the 2-argument ctor:
`metal/ops/cross_entropy_fw/device/kernels/dataflow/reader_cross_entropy_fw_interleaved_start_id.cpp:88-89`.

**Trigger:** the target buffer is ROW_MAJOR interleaved with one page per batch row, and
`read_target_indices_page_clamped` addresses page `n = tiled_row / Ht`
(`metal/common/dataflow_utils.hpp:414-432`). `bank_page_offset = n / num_banks`, so the stride is only
multiplied once `n ≥ num_banks` — **12 on Wormhole, 8 on Blackhole**. Combined with
`S*4 % DRAM_ALIGNMENT != 0`:

> **B > 12 and S % 8 != 0** (Wormhole) / **B > 8 and S % 16 != 0** (Blackhole).

Concrete (Wormhole): logits `[16,1,91,128]` BF16, targets `[16,91]` UINT32. Real
`aligned_page_size = 384`, kernel uses `364`. Batch element 12 is read 20 bytes early, landing in page
11's inter-page padding: 5 words of allocator garbage followed by page 12's indices shifted by 5. Garbage
indices fail `c >= first_v && c < last_v` (`select_target_logit_reader.cpp:68`), so those rows emit
`0.0`; after the all-reduce at `losses.cpp:128` the per-position loss becomes `log_normalizer − 0` — a
large, silently wrong loss — and the backward subtracts no one-hot, so the gradient pushes every logit
down uniformly. The shifted rows select the wrong token's logit.

Because forward and backward share the same defect and the same page arithmetic they stay *mutually*
consistent, so no fw/bw mismatch would surface — only a wrong loss.

Practical reach today is narrow: the C++ models require `S % 32 == 0`, and typical sequence lengths are
powers of two. Blast radius is nonetheless a silent training corruption, and the fix is one character
per file (drop the third ctor argument; `target_page_size` is still needed as the clamp argument).

**Why the tests miss it:** the only non-aligned-`S` case is `BatchedNonAlignedShape`
(`tests/ops/select_target_logit_op_test.cpp:101`, N=2, S=91) — with 2 pages both have
`bank_page_offset == 0`, so the stride is never multiplied. `NIGHTLY_LargeBatchLargeVocab` (`:198`) has
N=64 but S=32 (aligned).

### Other proven defects in this op

* **Out-of-range targets are silently wrong.** `losses.cpp:48-95` never bounds-checks target values, and
  both kernels gate purely on the half-open window (`select_target_logit_reader.cpp:68`,
  `subtract_at_target_reader.cpp:74`). A target ≥ `tp_size·local_V` — e.g. PyTorch's `ignore_index=-100`
  reinterpreted as `4294967196` — fails on **every** device: the loss for that position becomes
  `log_normalizer` alone (≈ `log V` ≈ 10.8 at init) and the gradient becomes pure `softmax_k · inv_N`
  with no one-hot. No fatal, no warning.
* **Unsharded logits give `loss + log(tp_size)`.** Nothing validates that `logits` is actually vocab-
  sharded on `cluster_axis`. With a replicated `[B,1,S,V]`, `all_reduce` produces `tp_size·Z`, so
  `per_pos = CE + log(tp_size)` (+0.693 for tp=2), and the backward is correspondingly wrong.
* **`first_v = 0` (`:125`, `:186`) assumes equal, ascending shards.** `first_v` is an additive base:
  `first_v = attrs.first_v + tp_rank * local_V`
  (`subtract_at_target_program_factory.cpp:63-73`, textually identical to
  `select_target_logit_program_factory.cpp:54-64`). With unequal shards — e.g. `tp=3, V=100` →
  34/33/33 — device 0 owns `[0,34)` and device 1 owns `[33,66)`, so global target 33 is counted on
  **both**. `ColumnParallelLinear` enforces divisibility (`modules/distributed/linear.cpp:137-142`), so
  production is safe; direct callers are not.
* **`preallocated_output`'s shape is unvalidated** in both device ops
  (`subtract_at_target_device_operation.cpp:99-105`, `select_target_logit_device_operation.cpp:114-116`):
  `compute_output_specs` adopts the preallocated spec while the writer derives its tile count from the
  *input's* padded shape. A smaller output ⇒ out-of-bounds DRAM writes, no diagnostic. No current caller
  passes one.

### Verified correct in the backward's device ops

* **In-place aliasing at `losses.cpp:180-187` is safe by construction.** The reader streams **every**
  input tile into the output CB, patches the target element in L1, and pushes
  (`subtract_at_target_reader.cpp:59-87`); `noc_async_read_barrier()` precedes `cb_push_back`, so
  read(T) strictly precedes write(T); the reader runs at most 2 tiles ahead
  (`subtract_at_target_program_factory.cpp:38`) into *distinct* addresses; reader and writer walk tiles
  in the same order; cores own disjoint row ranges. Passing a *distinct* output tensor would also work.
  It is neither documented nor validated, though.
* **Forward and backward can never disagree on target ownership.** The two `compute_shard_window`
  implementations are textually identical, the mesh-workload slab loops are identical, and
  `override_runtime_arguments` re-derives from `coord_range.start_coord()` identically in both. The
  caller passes the same `local_V` and `cluster_axis` to each.
* **`subtract_value` marshalling is exact.** Host `memcpy`s the fp32 bits, kernel `bit_cast`s them back,
  the subtraction runs in fp32 on the RISC-V dataflow core. `inv_N = 3.05e-5` survives bit-exactly.
* **Precision is at parity with the non-distributed reference.** Both compute
  `round_bf16(softmax·inv_N)` then subtract `inv_N` with a truncating `float_to_bfloat16`
  (`metal/common/dataflow_utils.hpp:302-306`). Absolute error ≤ `inv_N·2⁻⁸`. Same structure as
  `cross_entropy_bw`'s writer.
* Compile-time / runtime arg orderings, CB page sizes and page counts, tile/face index arithmetic, and
  per-core partitioning (including the remainder path) were checked index-by-index in both device ops
  and all agree.

---

## 8. `ops/distributed/pipeline_parallel_comm_ops.cpp` — `intermesh_send` / `intermesh_recv`

Only caller in the repo: `models/distributed/pipeline_parallel_llama.cpp:219` (recv) and `:244` (send).
No test, no nanobind binding for the ops themselves.

### Adjoint math: correct for `send`; `recv` drops a registered parent

`intermesh_send`'s backward (`:18-20`) — `empty_like` → `recv` → `tensor->add_grad(grad)` — is exactly
"receive `dL/dy` from the downstream rank and accumulate". Correct.

`intermesh_recv` registers `tensor` as a graph parent (`:36`) but its lambda (`:32-35`) never gives it a
gradient. **Currently harmless**: the sole caller passes a nodeless shape template built with
`ttml::core::empty(...)` (`pipeline_parallel_llama.cpp:216-218`), so `get_links` returns empty. It is a
latent API trap — the signature and the parent registration both imply otherwise.

`add_backward_node_always` (`autograd/graph_utils.hpp:136-146`) is the **right** choice here: both sides
of a pipeline boundary must participate regardless of local `requires_grad`, or the peer's matching
`recv` hangs.

### H8 — no cross-rank size/dtype agreement, and MPI under-fill is silent

There is no size check at any layer: `SocketManager::send`/`recv` (`socket_manager.cpp:52-61`) do none;
the MPI path calls `MPI_Recv(buf.data(), buf.size(), MPI_CHAR, src, tag, comm_, MPI_STATUS_IGNORE)`
(`tt_metal/distributed/multihost/mpi_distributed_context.cpp:409`) — the count is the **local** buffer's
size and `MPI_STATUS_IGNORE` **discards the received count**, making a mismatch structurally
undetectable; the fabric path's `validate_fifo_size` is computed locally on each side
(`ttnn/cpp/ttnn/operations/experimental/ccl/send_recv_async/send_recv_utils.cpp:36-44`).

* Sender sends **fewer** bytes → `MPI_Recv` **succeeds**, and the tail of the buffer keeps the
  uninitialized DRAM contents of `ttnn::empty_like`. Silent corruption.
* Sender sends **more** → `MPI_ERR_TRUNCATE` → exception. Loud.

This matters because `ttnn::empty_like` sizes the receive buffer from the activation's **BF16 half-
precision view** (`get_value()`'s `HALF` default) while the peer sends `out->get_grad()` at whatever
dtype the grad happens to be, and `Tensor::add_grad`/`set_grad` validate **shape only** — never dtype
(`autograd/tensor.cpp:41-57, 117-129`). I could not construct an FP32 grad in the current model (the
chain is BF16 throughout), so: **the absence of the check is proven; a live trigger is not.**

### Other proven defects

* **`Tag` is dead code.** `core/distributed/distributed.hpp:14` aliases it; zero uses tree-wide. Every
  MPI transfer hardcodes `Tag{0}` (`ttnn/core/distributed/mpi_socket.cpp:51,62`), and sockets are cached
  only by `(peer rank, distributed_ctx)` (`socket_manager.cpp:63-74`). Ordering is safe today only
  because the schedule is strictly sequential (`examples/nano_gpt/main.cpp:810-849`, gradient
  accumulation with no microbatch pipelining) and MPI is non-overtaking for a fixed
  `(src,dst,tag,comm)`. A 1F1B or interleaved schedule would cross messages undetectably. Note that at
  **N == 2** the target broadcast (`main.cpp:324-341`) shares the *same* socket and the same
  `(dest, Tag{0}, comm)` channel as the forward activations.
* **GIL held across blocking transfers.** The `SocketManager.send`/`recv` nanobind bindings
  (`nanobind/nb_core.cpp:277-321`) hold the GIL for the whole transfer, while the `DistributedContext`
  bindings 20 lines above release it (`:246, :257, :266`). Since the MPI path does a device→host
  `tensor.cpu()` plus a blocking `MPI_Send`, a pipeline stall freezes every other Python thread. The
  recent "release GIL during distributed byte transfers" work covered `DistributedContext` but missed
  `SocketManager`. Exercised by `examples/python/multihost/pipeline_parallel_training/trainer.py:125-127`.
* **`nb_core.cpp:287` calls `tensor.get_grad()` unguarded** under `use_grad=true`, while the sibling
  `recv` binding at `:306-308` guards and lazily allocates. `get_grad()` on an uninitialized grad
  returns a tensor with null `tensor_attributes` (`autograd/tensor.cpp:143-149`,
  `core/tt_tensor_utils.cpp:184-186`), which `MPISocket::send` → `tensor.cpu()` dereferences.
* **Redundant full-size DRAM allocation** per forward on every non-first rank: the dummy is allocated by
  `ttml::core::empty` (`pipeline_parallel_llama.cpp:216`) and again by `ttnn::empty_like`
  (`pipeline_parallel_comm_ops.cpp:29`).

### Latent
`intermesh_recv`'s lambda calls `out->get_grad()` **unconditionally** (`:34`), unlike every op in
`comm_ops.cpp`, which guards with `if (out->is_grad_initialized())`. I traced every rank role
(first/middle/last, zero-block, `MemoryEfficient`, `GradMode::DISABLED`) and could not reach it — the
downstream consumer always sets the grad first because `always` set `requires_grad = true`. It would be
a null dereference, not silent garbage.

### Refuted
No send-buffer use-after-free (MPI snapshots to host via `tensor.cpu()` first at `mpi_socket.cpp:45`;
the fabric path holds the tensor on an ordered CQ). `recv` does fill and return the caller's buffer.
No autograd graph leak — `NodeId` holds `{index, raw Graph*}`, not a refcount
(`autograd/graph.cpp:59-60`), and `reset_graph()` runs unconditionally each iteration
(`main.cpp:845`). No socket-creation deadlock — `MPI_Comm_create_group` is sub-group-collective
(`mpi_distributed_context.cpp:633`) and fabric handshakes are rank-ordered
(`bidirectional_fabric_socket.cpp:56-64`). `ttnn::empty_like` **does** preserve dtype, layout, memory
config and mesh topology (`ttnn/cpp/ttnn/operations/creation/creation.cpp:388-402`).

---

## 9. `ops/distributed/ring_attention_sdpa.cpp` — `ring_attention_sdpa`

### Forward: verified exact

The incremental online-softmax combination (`:135-147`) provably equals the batch formula
`O = Σ_j w_j O_j`, `w_j = exp(lse_j − L)`, by induction — base case `t=0` gives
`m = lse_0, old_weight = 0, new_weight = 1`; the step reproduces `old_weight = S_{t-1}/S_t`,
`new_weight = Z_t/S_t`. A standalone FP64 simulation of the exact code path reproduced the reference
output and lse to 5.6e-16.

The `-inf` initialization **never** produces NaN. `ttnn::full(..., -inf, FLOAT32, ...)` stores exact IEEE
`0xFF800000` (`ttnn/cpp/ttnn/operations/creation/creation.cpp:51-74, 200`), FP32 eltwise routes to the
SFPU which is IEEE and does not saturate, and — decisively — at **step 0 every device executes**
(`src = (d+0)%R = d`, the diagonal branch), so `global_lse` is finite from step 0 onward and
`-inf`/`-inf` never co-occur. For device 0 at `s>0` under causal masking:
`m = global_lse`, `old_weight = 1`, `new_weight = exp(-inf) = 0` → `output_accum` unchanged. Correct.

**Causal skip predicate is correct.** `ring_sdpa_fw_program_factory.cpp:25-58`: with
`src = (d+s) mod R` under `RingDirection::Backward`, execute-with-causal-mask iff `src == d`,
execute-unmasked iff `src < d`, skip iff `src > d`. Device `d` therefore covers exactly chunks `0..d`
over `d+1` steps — precisely causal. (Cost note: this is contiguous, not zig-zag, sharding, so device 0
does `1/R` of device `R-1`'s work while every step is a global barrier.)

**Ring bookkeeping is correct.** Forward performs `R-1` Backward shifts (`:149`), so at step `s` device
`d` holds `K_{(d+s)%R}`, matching the factory's `src`. Backward starts at `step = R-1` with exactly the
end-of-forward `k_current` and performs `R-1` Forward shifts (`:257`), matching forward at every step;
`grad_K/V_accum` travel with the block and land on the owning device.

### H1 — CRITICAL: backward uses the per-chunk normalizer, so `dQ` and `dK` are wrong

`ring_attention_sdpa.cpp:227-248` passes, per ring step `j`:
* `scaled_grad_output = dO · w_j` where `w_j = exp(lse_j − final_lse)` (`:228`, `:232`)
* `step_output` = the **per-chunk** output `O_j` — **not** the final `O` (`:236`)
* `step_intermediate` = the **per-chunk** `lse_j` — **not** `final_lse` (`:240`)

The kernel (`metal/ops/sdpa_bw/device/kernels/compute/sdpa_bw_compute_utils.hpp`) then computes:

| quantity | line | value |
|---|---|---|
| `P = exp(S − intermediates)` | `:107-129` | `p^j_n = exp(s_n − lse_j)` (chunk-local softmax) |
| `u = rowsum(grad_output ⊙ attn_output)` | `:159-217` | `w_j · (dO·O_j)` |
| `dP = grad_output @ Vᵀ` | `:222-251` | `w_j (dO·v_n)` |
| `dS = P ⊙ (dP − u) · scale` | `:259-299` | |
| `dQ += dS @ K`, `dK = dSᵀ @ Q`, `dV = Pᵀ @ grad_output` | `:304`, `:413`, `:358` | |

Using `w_j · p^j_n = exp(lse_j − L)·exp(s_n − lse_j) = exp(s_n − L) = p_n`:

```
dS_n (computed) = p_n · (dO·v_n − D_j) · scale       D_j = dO·O_j        (per chunk)
dS_n (true)     = p_n · (dO·v_n − D  ) · scale       D   = dO·O_final = Σ_k w_k D_k
```

The residual `Σ_{n∈j} p_n (D_j − D) = w_j (D_j − D)` is **exactly `∂L/∂lse_j`** — the
`dw_j/d(lse_j)` path. It is not absorbed inside `ring_sdpa_bw`; the host's `grad_fn` treats
`step_weight` as a constant (`:228`) and never differentiates through it. Since
`Σ_j w_j (D − D_j) = 0` but the residual multiplies the *chunk-dependent* vector
`k̄_j = p^j K_j`, the error is a weighted covariance `−scale · Cov_w(D_j, k̄_j)` — it does **not**
telescope away.

`dV` is exact: `dV_j = P_jᵀ(w_j dO) = P̃_jᵀ dO`, and `lse_j` does not depend on `V`.

**Numerical confirmation** (independent FP64 simulation of the exact code path, S=12, D=5, R=4):
```
fwd  O   max abs err  5.6e-16      forward is exact
AS CODED   dQ  max abs err 5.39e-01   rel 0.476
AS CODED   dK  max abs err 5.06e-01   rel 0.501
AS CODED   dV  max abs err 5.00e-16   rel 0.000     dV is exact
FIXED      dQ / dK / dV             ~1e-15
R=1        dQ  max abs err 0.0e+00                  single chunk ⇒ no error
CAUSAL, per-device dQ error:  d=0 rel 0.000 | d=1 rel 0.825 | d=2 rel 0.510 | d=3 rel 0.476
```

A minimal closed-form counterexample (d=1, one query row, two 1-key chunks, `q=1`, `K=[1,-1]`,
`V=[1,0]`, `dO=1`): the truth is `dQ = 2σ(2)(1−σ(2)) = 0.20998`; the kernel returns **0** for both `dQ`
and `dK`, and the exact `dV`.

**Triggering configuration**
* `mask_type == None`, any `ring_size ≥ 2`: every device's `dQ` and every chunk's `dK` are wrong.
* `mask_type == Causal`, `ring_size ≥ 2`: device 0's `dQ` is exact (it owns one chunk, so `D_0 = D`);
  devices `d ≥ 1` are wrong. `dK_c` is wrong for **every** chunk, since it sums contributions from all
  `d ≥ c` and every `d ≥ 1` contributes a wrong term.
* `ring_size == 1`: exact (degenerate).
* Independent of B/H/S/head_dim/dtype.

**Fix** (standard ring-attention backward; verified exact to ~1e-15 in simulation): pass the *final*
quantities and drop the reweighting — `attn_output = out->get_value()`, `grad_output = out->get_grad()`
unscaled, `intermediates = final_lse` padded to `[B,H,S,32]` (the `ttnn::pad` trick already at `:105`).
Then `P = exp(s − L) = p_n`, `u = dO·O = D`, and all three gradients are exact. Lines 227-232 and the
whole per-step forward recompute become unnecessary. A strictly smaller edit — `step_output` →
`out->get_value()` at `:236` alone — is also sufficient, because `w_j` factors out of `u`:
`u = rowsum(w_j dO ⊙ O) = w_j·D`, giving `dS = scale · P̃_j ⊙ (dO·v_n − D)`. No kernel change either way.

**Corroborating smell in-tree:** `tests/ops/distributed/ring_sdpa_test.cpp:408-413` relaxes the `dK`
tolerance to `atol = 3.5` with the comment *"K is much less accurate than dQ and dV"* — exactly the
pattern the derivation predicts (dV exact, dQ/dK biased). And
`tests/ops/sdpa_bw_op_test.cpp:1141-1412` (`NIGHTLY_RingAttentionMergeSimulation`) is a single-device
ring_size=4 test that reproduces this *same wrong* formulation and asserts against a full-sequence
reference at 3e-2 — it is unconditionally `GTEST_SKIP`ped on its first line (`:1142-1143`).

### H2 — the entire ring-SDPA test suite aborts

All 9 `TEST_F` cases pass `use_mask=true` (`ring_sdpa_test.cpp:421, 432, 443, 454, 465, 476, 487, 498,
509`), which builds a real mask tensor (`:330-337`) and passes it (`:339-340`). The fixture enables CP
(`:46-47`, 8×4 mesh, `enable_cp=true` → `cp_axis=0`, `cp_size=8`), so the non-CP early return at
`ring_attention_sdpa.cpp:45-48` does **not** fire and
`TT_FATAL(!mask.has_value(), "Non-causal mask is not supported in CP mode...")` (`:56-58`) throws
immediately. `git show` of the introducing commit (`ff1cad60ce9`) confirms the `TT_FATAL` was present
from day one; the exactly-32-chips gate (`:29-33, 56-60`) has kept CI from ever noticing.

There is no `use_mask=false` case, so **the only supported input path is untested.**

### H6 — the ring ops bypass `sdpa_fw`/`sdpa_bw` validation

Both ring program factories call `SDPABackward{Q,KV}ProgramFactory::create` /
`SDPAForwardProgramFactory::create` **directly** (`ring_sdpa_bw_q_program_factory.cpp:78`,
`ring_sdpa_bw_kv_program_factory.cpp:74`, `ring_sdpa_fw_program_factory.cpp:113`) rather than through
`ttnn::prim::…`, so the ~30 checks in `sdpa_bw_q_device_operation.cpp:17-219` never run. The ring ops
carry three `TT_FATAL`s each (`ring_sdpa_bw_q_device_operation.cpp:18-23`). Notably missing:

| check | non-ring | ring |
|---|---|---|
| all inputs BFLOAT16 (CB pages are hard-coded `bfloat16_single_tile_size_bytes`, `sdpa_bw_q_program_factory.cpp:327-333`) | `sdpa_bw_q_device_operation.cpp:52-62` | ✗ |
| tile alignment of `S` and head_dim | `:80-94` | ✗ |
| `intermediates` FP32/TILE/interleaved, shape `(B,qH,S,32)` | `:103-127` | ✗ |
| `qH % kH == 0`, `kH == vH`, `qE == kE` (the last is load-bearing for CB sizing) | `:143-151` | ✗ |
| `ring_axis < mesh_shape.dims()` | — | present in **fw** (`ring_sdpa_fw_program_factory.cpp:85`), **absent** in both bw factories → unchecked `MeshCoordinate::operator[]` |
| `ring_size == mesh_shape[ring_axis]` | — | ✗ anywhere |

**Concrete consequence — non-tile-multiple `S_local`.** `St` comes from the *padded* shape
(`sdpa_fw_program_factory.cpp:272,284`; `sdpa_bw_q_program_factory.cpp:257,262`) and the kernels iterate
full tiles. The `mask=None` (off-diagonal) path processes **all** `Ht` K/V tiles unconditionally
(`sdpa_fw_reader_kernel.cpp:144`, `sdpa_fw_compute_kernel.cpp:92`), and nothing masks the padded
columns — `pad_last_tile_with_zeroes` is defined but **never called anywhere in sdpa_fw**.

On the **diagonal** chunk this is harmless: the `c ≤ r` triangular mask prevents real query rows from
seeing padded key columns. On **off-diagonal** chunks each real query row attends `32 − S_local` phantom
keys whose score is `q·0 = 0`. The softmax denominator gains `(32−S_local)·exp(scale·(0 − max))` per
off-diagonal chunk while the numerator gains nothing (padded V rows are zero) — **output biased low,
`lse_chunk` biased high**. fw and bw are self-consistent in this error, so only a true reference exposes
it. The non-ring op refuses this input outright (`sdpa_fw_device_operation.cpp:69-83`, never reached).

*Trigger:* `B=1, H=4, S=128, D=64, ring_size=8, Causal` → `S_local = 16`, padded to 32 — which is
5 of the 9 shipped ring tests (`ring_sdpa_test.cpp:421, 432, 443, 465, 498`). With zero-mean training
activations the error is O(50 %); with the tests' `U[0,2]` inputs the real scores are large and positive,
so the phantoms are exponentially suppressed — another reason it would have gone unnoticed even if the
tests ran.

### Other proven issues

* **The online-softmax accumulator runs in BFLOAT16.** `ttnn` binary ops take the **LHS** dtype as
  output dtype with no float promotion (`ttnn/cpp/ttnn/operations/eltwise/binary/binary.cpp:674`).
  `output_accum = zeros_like(query_tensor)` (`:69`) is BF16, so `:145` is BF16-in/BF16-out at every one
  of the `ring_size` steps — 8 mantissa bits for the rescale-and-accumulate loop that is the entire
  point of online softmax, while the `lse` bookkeeping (`:135-142`) is correctly FP32. Same for
  `grad_{Q,K,V}_accum` (`:177-179, 250-252`). Cheap fix: build `output_accum` FP32 and typecast once at
  `:157`.
* **The backward never pre-fills its recompute buffers** — a real asymmetry with the forward. Forward
  pre-fills `intermediate_tensor` with the `-inf` sentinel before every call (`:110-112`); backward's
  `recomputed_output` (`:181`) and `recomputed_intermediate` (`:182-187`) are never pre-filled. A
  skipped device really does leave them unwritten — `ring_sdpa_fw_program_factory.cpp:98-100` does
  `if (!should_execute) continue;`, so no program is added for that coordinate at all, and preallocated
  buffers are returned verbatim (`ring_sdpa_fw_device_operation.cpp:54-63`). So `lse_j` is uninitialized
  DRAM and `step_weight = exp(garbage − final_lse)` can be inf/NaN.
  **Proven harmless today**: both bw factories `#include "ring_sdpa_bw_factory_utils.hpp"` and call a
  helper (`:14-47`) that is line-for-line identical to the forward's copy, invoked with the same
  `(step_idx, mask_type, RingDirection::Backward)` — so a device skipped in fw is skipped in bw, and
  `grad_{Q,K,V}_step` stay at the zeros written at `:202-207`. This is a duplicated invariant across
  three files with no assertion tying them together; if either copy is edited independently, gradients
  become garbage silently.
* **The non-CP fallback silently drops `mask_type`.** `:47` calls
  `ttml::ops::scaled_dot_product_attention(query, key, value, mask)`, which has no `mask_type` parameter
  and hard-codes `AttentionMaskType::Causal` (`ops/scaled_dot_product_attention.cpp:251`). A
  `mask_type = None` request with CP disabled silently becomes causal. Dead in practice — the only
  production caller pre-checks CP and routes the non-CP case directly
  (`modules/distributed/grouped_query_attention.cpp:110, 120`).
* **`AttentionMaskType::Arbitrary` is silently downgraded to unmasked full attention** in both the
  forward and backward predicates (`ring_sdpa_fw_program_factory.cpp:31-34`,
  `ring_sdpa_bw_factory_utils.hpp:20-23`) — `{execute, None}` for any non-Causal type, no error. The
  ring ops expose no mask-tensor input at all. Unreachable from `ring_attention_sdpa` (which fatals on a
  mask tensor) but reachable from the public `ttml::metal::ring_sdpa_{fw,bw}`.
* **`ring_sdpa_fw`'s program hash omits the value tensor's shape**
  (`ring_sdpa_fw_device_operation.cpp:66-78` hashes query shape/dtype and key shape only). `vWt` — which
  sizes `cb_value`/`cb_prev_mm_out`/`cb_cur_mm_out`/`cb_output` and the writer's stride — derives from
  V's padded last dim (`sdpa_fw_program_factory.cpp:292`). Two calls with identical Q/K but a different
  V head dim (the supported DiffVDim configuration) reuse a program built for the wrong `vWt`. Not
  reachable through `ring_attention_sdpa` (V matches K there); reachable through
  `ttml::metal::ring_sdpa_fw`. Relatedly, `ring_sdpa_fw_device_operation.cpp:27-33` builds the
  non-preallocated output spec from **Q's** last dim where `sdpa_fw` uses **V's**
  (`sdpa_fw_device_operation.cpp:222-224`).
* **Performance: one `Program` per mesh coordinate, over the whole mesh.**
  `ring_sdpa_fw_program_factory.cpp:91` iterates all of `mesh_shape`, so on an 8×4 Galaxy with
  `cp_axis=0` the 4 TP-replica devices in a CP row each get a separately-built identical program;
  step 0 builds 32. Across `R` steps that is up to `R × mesh_size` program builds per forward, where a
  handful of `MeshCoordinateRange`s would do.

### Latent
The `mutable` grad lambda (`:160-170`) mutates its by-value `k_current`/`v_current` captures at
`:259-262`, and `GradFunction` is stored by value and invoked on a non-const lvalue
(`autograd/graph.hpp:16,19,35`, `autograd/tensor.cpp:78`), so the mutation persists. A second backward
would start at `step = R-1` holding `K_d` instead of `K_{(d+R-1)%R}`. Unreachable today:
`Tensor::backward(retain_graph=false)` poisons each lambda after invoking it (`tensor.cpp:79-86`), and
no call site anywhere in tt-train passes `retain_graph=true`. The concern is that if it is ever enabled,
this op yields *wrong numbers* rather than an error.

### Refuted (checked, not bugs — do not report these)
* **No async hazards on any reused preallocated buffer.** TTNN uses a single command queue by default
  (`ttnn/api/ttnn/device_operation.hpp:211`), host dispatch is single-threaded
  (`tt_metal/distributed/fd_mesh_command_queue.cpp:1212-1222`), and successive programs are separated by
  a hardware worker-completion barrier (`tt_metal/impl/program/dispatch.cpp:2934`). `output_tensor`,
  `intermediate_tensor`, `recomputed_*` and `grad_*_step` are all safe across iterations. The two
  `Synchronize` calls (`:59`, `:171`) are in fact **redundant** — `ring_shift` already brackets its
  socket traffic with its own `Synchronize` (`ttnn_ops.cpp:248, 259`) — and each is a host-blocking
  finish of all CQs across all mesh devices, twice per layer per step.
* **Mesh topology is preserved where it matters.** `ttnn::zeros_like` / `empty_like` inherit the input's
  placements (`ttnn/cpp/ttnn/operations/creation/creation.cpp:240-245, 382-403`), so
  `grad_K_accum = zeros_like(key->get_value())` keeps `key`'s sharded placement and `ring_shift` works.
* fw/bw causal predicates byte-identical; Q→KV op ordering and the shared `u_scaler` indexing correct
  (Q writer page `global_row_idx` vs KV reader `(b·qNH+qh)·St+h` — same formula); all compile-time and
  runtime arg orderings agree index-by-index across all six kernels; `step` is in the program-cache hash
  so per-step device sets cannot be reused; scale is applied exactly once to `dQ`/`dK` and never to
  `dV`, taken from Q's head dim; the lse column-0 / `unary_bcast<COL>` contract matches between the fw
  writer and the bw reader; `c_8`/`c_9` being sized to exactly `qWt`/`vWt` is *required* by the
  `pack_reconfig_l1_acc` wraparound and is not an undersized CB.

---

# Test coverage

**H9 — nothing in scope runs in CI.** All tests build into one unconditional binary
(`tests/CMakeLists.txt:87`); the gating is at runtime and fires everywhere:

| guard | where | blocks |
|---|---|---|
| `check_board_is_n300()` (exact N300) | `comm_ops_test.cpp:22/32`, `vocab_parallel_cross_entropy_loss_test.cpp:21/148`, `linear_test.cpp:26/45`, `n300_utils_test.cpp:27/35` | all of comm_ops, vocab-CE, module TP |
| `check_32_chips()` (exactly 32) | `ring_shift_test.cpp:32/57`, `ring_sdpa_test.cpp:29/58` | ring attention, ring_shift |
| `constexpr bool is_nigthly_tt_train_tests_enabled = false` | `nano_gpt_test.cpp:33` | **every** `NIGHTLY_*` test, at compile time |
| CI SKUs `bh_p100`, `bh_p150b_civ2` (single-card Blackhole) | `tests/pipeline_reorg/train_unit_tests.yaml:19-22,32-34,41-44` | makes both board guards false |

So the nightly job filters to `*NIGHTLY_*` in a suite where every such test skips on line 33, and the
non-nightly job runs where every distributed test skips on the board check.

### Per-op coverage

| op | tests | backward tested? | oracle |
|---|---|---|---|
| `reduce_scatter` | `comm_ops_test.cpp:312, :363`; `tests/ttnn_fixed/distributed/distributed_ttnn_ops_test.cpp:42,71,100,129` | yes | analytic |
| `scatter` | **none** (the `TestScatter*` tests call `reduce_scatter`) | — | — |
| `all_gather` SHARDED | `comm_ops_test.cpp:214, :264` | yes | analytic |
| `all_gather` REPLICATED | none direct; via `ColumnParallelLinear` at `linear_test.cpp:505, :596` | partially | replicated `LinearLayer` (does discriminate a factor of 2) |
| `all_reduce` noop=false | `comm_ops_test.cpp:44, :101, :158` | yes | analytic |
| `all_reduce` noop=**true** | forward only | **never** | — |
| `broadcast` | none direct; forward is identity so forward tests prove nothing | only via linear | — |
| `ring_shift` | `ring_shift_test.cpp:166-206` | yes | analytic inverse permutation, tight (`rtol 1e-3`) |
| `vocab_parallel_cross_entropy_loss` | 10 cases, `vocab_parallel_cross_entropy_loss_test.cpp:160-766` | yes, MEAN **and** NONE | genuine independent xtensor goldens (`:28, :54, :86, :114`) — **best-covered op in scope** |
| `intermesh_send` / `intermesh_recv` | **none** | — | — |
| `ring_attention_sdpa` | 9 cases, all abort (H2) | — | — |
| `synchronize_tensor` / `synchronize_gradients` | one call site, `nano_gpt_test.cpp:284`, reachable only via disabled `NIGHTLY_DDP` | — | — |

### Tests that look like coverage but are not
1. `comm_ops_test.cpp:312/:363` — named `TestScatter*`, call `reduce_scatter`.
2. `ring_sdpa_test.cpp` — all 9 abort (H2). Secondary: even if they ran, the gather loop
   (`:346-360`, `:388-404`) computes `cp_idx = dev / mesh_cols`, so all 4 TP replicas in a row write the
   same slice — only 8 of the 32 devices are ever compared.
3. `ring_sdpa_test.cpp:412` — `dK` tolerance `atol = 3.5` against `U[0,2]` data. A factor-of-R error
   would pass. `dQ`'s `atol = 5e-1` (`:280`) is nearly as loose.
4. `subtract_at_target_op_test.cpp:191-216` — `CustomSubtractValuePartialVocab` uses
   `subtract_value = 1/128 ≈ 7.8e-3` with `atol = 1e-2`; the assertion would pass if the subtraction
   never happened.
5. `linear_regression_ddp_test.cpp:57` — a "DDP" test that never calls `synchronize_gradients`,
   replicates identical data to both devices (`:90`), and asserts `EXPECT_EQ(loss_0, loss_1)` (`:119`),
   which is trivially true.
6. `tests/python/test_vocab_parallel_loss.py` — the **only** PyTorch golden for the distributed loss and
   the only non-tile-aligned vocab (240 → `local_V` 120) and `tp ∈ {4,8}` coverage. Every `test_*` is a
   nested closure inside `run_test`, so **pytest collects zero tests**; checks `print` rather than
   `assert`, and `try_op` swallows exceptions into a printed "FAIL (crashed)".
7. `tests/python/test_ccl_topology.py` — asserts tensor-topology placements only. A collective returning
   numerically garbage data with correct placements passes all 10 tests.
8. `linear_test.cpp:453-455, 476-479` — compensates for H7 rather than catching it.
9. `sdpa_bw_op_test.cpp:1141` `NIGHTLY_RingAttentionMergeSimulation` — the one purpose-built test for
   H1, unconditionally `GTEST_SKIP`ped on its first line.

### Highest-value missing tests
* **P0-1** — Fix `ring_sdpa_test` to pass `std::nullopt` for `mask` (keeping `mask_type = Causal`), add
  a `ring_size == 1` control, and replace `katol = 3.5` with a relative/PCC check. This alone surfaces
  **H1**.
* **P0-2** — A 2×4 mesh (DP=2 × TP=4) vocab-parallel CE test with explicit `cluster_axis=1`, MEAN and
  NONE, forward and backward, against the xtensor golden. Catches shard-window derivation errors that
  the 1×2 mesh cannot distinguish (`vocab_parallel_cross_entropy_loss_test.cpp:502-506` concedes this).
* **P0-3** — `all_reduce(noop_backward=true)` backward, analytic: replicate the input, set a replicated
  grad `g`, assert the input grad is `g` and not `num_devices·g`. `comm_ops.cpp:81-82` currently has
  zero executions.
* **P0-4** — Add one multi-device CI SKU (`wh_n300` exists in `.github/sku_config.yaml`) and remove the
  `is_nigthly_tt_train_tests_enabled = false` gate. Without this every test below is written but never
  run.
* **P0-5** — Make `test_vocab_parallel_loss.py` pytest-collectable (module-level `test_*`, `assert`),
  recovering the only torch golden and the only non-tile vocab.
* **P1** — direct `scatter` and `all_gather(REPLICATED)` op-level backward tests; vocab-CE target edge
  cases (0, `V-1`, exactly `local_V`, tile boundaries, out-of-range); gradient accumulation
  (one tensor feeding two collectives, and `backward(retain_graph=true)`); `synchronize_gradients` on a
  2×4 CP+DDP mesh with mixed sharded/replicated params; `intermesh_send`/`recv` two-rank loopback;
  `S_local` not tile-aligned for ring attention; non-causal ring attention.

---

# Other Potential Issues (unproven or not demonstrated to bite)

These did not survive the verification pass as headline claims.

1. **`ccl_resources` semaphore rotation depth.** `kNumSemaphoresPairs = 2`
   (`core/distributed/ccl_resources.hpp:23`). CCL kernels reset their semaphores on **exit**, not entry
   (`ring_reduce_scatter_minimal_async_reader.cpp:481-483`), and increments arrive from remote devices,
   so an address must be quiescent mesh-wide before reuse. With depth 2, a device two same-kind
   collectives ahead of a straggler could reuse a set still draining. I could not demonstrate that a
   device can get two full collectives ahead given the internal barriers, and found no tt-metal doc
   stating the exclusivity requirement explicitly. Note `all_reduce` draws from the *same*
   `all_gather`/`reduce_scatter` pools as the standalone ops (`ttnn_ops.cpp:104, 127-129, 179`).
   Raising the depth is cheap insurance. (`all_reduce_barrier_semaphores` is also the only vector not
   `reserve()`d, `ccl_resources.cpp:20-22` — cosmetic.)
2. **`FABRIC_1D_RING` misclassified.** `get_fabric_type_from_config` (`ttnn_ops.cpp:31-38`) has no case
   for it and falls through to `FabricType::MESH`, so tt-train always passes `Topology::Linear` on a 1D
   ring fabric and `get_usable_topology` does not upgrade Linear→Ring. **Performance only**, not
   correctness. ttnn handles this explicitly at `ccl_common.cpp:182`.
3. **`is_cluster_axis_ring` missing size/wiring gate.** It never checks `is_genuine_torus_dim` or
   `is_axis_wrap_wired`, so a 2×4 mesh with `FABRIC_2D_TORUS_XY` and `cluster_axis=0` reports Ring where
   tt-metal says Linear. Harmless: all three CCL ops call `get_usable_topology`, which silently
   downgrades an unwired Ring. **The `cluster_axis → TORUS_Y/TORUS_X` mapping itself is correct, not
   inverted** — it matches `tt_metal/api/tt-metalium/experimental/fabric/fabric_types.hpp:66-67,79-82`.
   Only the inline comment's "0 = Y axis (rows)" wording is loose.
4. **`cluster_axis = nullopt` on a 2-D mesh mis-derives the vocab shard window.**
   `subtract_at_target_program_factory.cpp:63-73` uses `mesh_coord.to_linear_index(mesh_shape)` — the
   flat row-major index over the whole mesh. On a 2×4 DP×TP mesh, device (1,0) would claim
   `[4·local_V, 5·local_V)`. **Not reachable from `losses.cpp`**: the preceding `all_gather` calls
   `get_topology(nullopt)`, which `TT_FATAL`s on a non-line mesh (`ttnn_ops.cpp:64-68`). Reachable only
   through the metal ops' public entry points. Related: `select_target_logit.hpp:23` and
   `select_target_logit_device_operation.hpp:39` document this fallback as `tp_rank = 0`, contradicting
   the implementation.
5. **`local_V` unvalidated against the logit width** in `select_target_logit`
   (`select_target_logit_device_operation.cpp:77` only asserts `local_V > 0`). A caller passing
   `local_V = 128` for a 64-wide logit tensor computes an out-of-range tile id
   (`select_target_logit_reader.cpp:74`) — `ASSERT` in debug, an out-of-bounds bank read in release. Not
   reachable from `losses.cpp:124-125`, which passes `logits_shape[3]`.
6. **Program-cache hashes omit memory config, buffer type and the target tensor's dtype** in both
   `select_target_logit` (`device_operation.cpp:141-144`) and `subtract_at_target` (`:123-126`), while
   `TensorAccessorArgs` and `target_page_size` are compile-time-baked and `validate` only runs on a cache
   *miss*. A same-shape call with a different target dtype or buffer type would reuse a stale program. I
   found no exploiting call site, and did not confirm whether the ttnn framework injects memory config
   elsewhere.
7. **Padded-vocab columns are included in the softmax denominator.** The Python Llama pads vocab to
   `32·tp_size` and comments that "the trailing padded columns are handled by
   vocab_parallel_cross_entropy_loss" (`ttml/models/llama/__init__.py:141-155, 293-295`). The loss does
   **not** special-case them — `full_V` is never passed — so `L = log Σ_{V_padded} exp(x_v) − x_target`.
   This matches Megatron's behaviour (the padded rows learn to be strongly negative) and the gradient is
   self-consistent, so it is not a bug; but the code comment overstates what the loss does, and reported
   loss/perplexity will differ slightly from a reference early in training.
8. **`transpose_tile_fpu` truncation as the cause of `dK`'s accuracy loss.** `dV = Pᵀ dO` and
   `dK = dSᵀ Q` both go through the FPU `transpose_wh` path
   (`sdpa_bw_compute_utils.hpp:132-149`), which reads via SrcA and truncates FP32 to TF32-class
   precision. A plausible contributor to `ring_sdpa_test.cpp:408-414`'s widened `dK` tolerance, but H1
   is a far larger and fully-proven contributor.
9. **Wormhole mixes a BF16 and an FP32 copy of the softmax scale, for `head_dim` whose `1/√D` is not a
   power of two.** Two related aspects: (a) *within* `sdpa_fw`, the exp path multiplies by the **BF16**
   scale (`metal/common/sdpa_compute_utils_common.hpp:103-115, 172-180`, compile arg 10) while
   `compute_and_pack_lse` multiplies `max` by the **FP32** scale
   (`metal/ops/sdpa_fw/device/kernels/compute/sdpa_compute_utils.hpp:463`, arg 5), so the emitted LSE is
   off by `(scale_fp32 − scale_bf16)·max_raw`; (b) `sdpa_bw` applies the FP32 scaler to the scores via
   `mul_unary_tile`, so its recomputed `P` does not exactly match the forward's. Exactly zero when
   `1/√D` is a power of two (D = 64, 256) — which is every shipped test. For D = 32, 96, 128 the
   relative gap is ≈1.07e-4, giving ≈0.1 % error in the cross-chunk combination weights
   `exp(lse_i − lse_total)`. This matters more in the ring path than in single-device SDPA because the
   host math consumes the LSE directly. Blackhole is unaffected (full FP32 scale folded into LREG12,
   `sdpa_compute_utils_common.hpp:181-184`). Worth measuring before shipping `head_dim ≠ 64`.
10. **`exp(-inf)` on Wormhole with `fp32_dest_acc_en`.** The `convert<vSMag16>` step in
    `_sfpu_exp_fp32_accurate_` (`ckernel_sfpu_exp.h:206`) has ISA-level behaviour not visible in-tree.
    Blackhole is unambiguous (`y = 0.0f`) and `tests/ttnn/unit_tests/operations/eltwise/test_exp.py:97-134`
    asserts the correct result, but this is empirical, not proven statically. The same uncertainty
    applies to the `-inf − (-inf) → NaN` link in **H4**.
11. **Ring-attention CB dtype sizing.** `data_format` follows `grad_output.dtype()` but the page size is
    hard-coded `bfloat16_single_tile_size_bytes` (`sdpa_bw_q_program_factory.cpp:327-333`). An FP32 input
    would yield a `Float32` CB with a 2048-byte page. Not currently hit —
    `ttnn::multiply(bf16, fp32)` returns BFLOAT16 (LHS wins), so `scaled_grad_output` is BF16 — but it is
    one caller edit away, and the guard that would catch it is one of the validations H6 bypasses.
12. **`ring_size == mesh_shape[ring_axis]` is never asserted.** The fw/bw factories derive
    `device_ring_id` from the mesh coordinate (`ring_sdpa_fw_program_factory.cpp:92`) but take
    `ring_size` from op attributes (`:46, :48`). It holds today because `m_num_cp_devices` is set from
    `mesh_shape[axis]` (`autograd/auto_context.cpp:211-213`, `:247`), and the op is public API. If
    `ring_size < mesh_shape[ring_axis]`, devices with index ≥ `ring_size` get `src < d` at `s = 0` →
    `None` instead of `Causal`, i.e. **no causal mask on the diagonal**, silently wrong. If
    `ring_size > mesh_shape[ring_axis]` (e.g. `ring_size=8`, axis extent 2, `step=1`), *no* coordinate
    executes → an empty `MeshWorkload` → `TT_FATAL(sub_device_ids.size() == 1)` at
    `tt_metal/distributed/fd_mesh_command_queue.cpp:389`.
13. **`ring_sdpa_fw_program_factory.cpp:203` binds `cached_program_t::proxy(program, sdpa_shared_vars)`
    to a loop-local copy** (`:192-200`), unlike the framework adapter which binds into the cache
    (`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:294`). Any mutation SDPA's
    `override_runtime_arguments` made to `shared_variables` would be silently discarded. Latent, not
    live: SDPA's override currently only reads it (`sdpa_fw_program_factory.cpp:732-774`).
14. **`tensor_coords` is accepted and never read** by the ring factories
    (`ring_sdpa_fw_program_factory.cpp:62-91`); they iterate the full `mesh_shape` instead. Equivalent
    under uniform storage, but would emit programs on coordinates the framework deliberately excluded
    under non-uniform storage (`ttnn/api/ttnn/device_operation.hpp:316-327, :506-509`).
15. **With a sub-tile `S_local`, the host-side `-inf` arithmetic operates on tile padding too.**
    `ring_attention_sdpa.cpp:135-142` would compute `max(-inf,-inf)` → `exp(-inf − (-inf))` = NaN in the
    padded rows of `global_lse` / `output_accum`. Whether that escapes depends on how downstream ops
    treat padding — not traced. Same underlying hardware uncertainty as **H4**.
16. **Structurally different programs inside one `MeshWorkload`.** Causal coordinates get
    `cb_attn_mask` and possibly a balanced-parallelism core grid; `None` coordinates get neither, yet
    `tt_metal/distributed/mesh_workload.cpp:305-318` asserts identical program-config sizes across
    programs. `finalize_offsets` (`:404-436`) computes a common layout over the union, so this *should*
    hold — but it is an untested interaction on this path.
17. **Performance, not correctness:** `losses.cpp:101` gathers `tp_size` scalars per row via
    `composite_all_gather` — all-broadcast of `tp_size` full tensor copies, untilize, `tp_size`
    transposes, concat, transpose, re-tilize — every training step; gathering along dim 2 or padding
    `local_max` to tile width would take the native path.
    `select_target_logit_reader.cpp:71-77` issues one full 2 KB DRAM tile read plus a blocking barrier
    per in-window `(row, h)` — up to 32 serialized round-trips per output tile.
    `subtract_at_target` reads and rewrites the whole `[B,1,S,local_V]` tensor to modify `B·S` elements.
    `ring_sdpa_bw` re-allocates `u_scaler` every ring step
    (`ring_sdpa_bw_q_device_operation.cpp:55-57`, TODO acknowledged).
18. **`examples/linear_regression_tp_dp/linear_regression_tp_dp.py:211-214`** calls `all_gather` with the
    default `SHARDED` where the C++ `ColumnParallelLinear` and the Python library module both use
    `REPLICATED`, so that example's gradients are `R×` the C++ example's. Example file only.
19. **`autograd::Tensor::add_grad`/`set_grad` validate `logical_shape` only** — never dtype, layout or
    memory config (`autograd/tensor.cpp:41-57, 117-129`). Also, the first write **aliases**
    (`:48`, `m_grad = grad;` is a shallow handle copy), so after `all_reduce(noop_backward=true)`,
    `tensor->m_grad` and `out->m_grad` are the same buffer. Safe today only because accumulation is
    non-in-place (the comment at `:59-61` shows this is deliberate) and reverse-topological order
    guarantees `out`'s grad is final first.

---

# Appendix — what was verified and found correct

Recorded so a future audit does not re-litigate these:

* `reduce_scatter` forward and backward; `scatter`'s algebra; `all_gather(REPLICATED)`;
  `all_reduce(noop_backward=true)`; `broadcast` for its actual use; `ring_shift`'s autograd adjoint.
* The `ring_shift` even/odd handshake including `ring_size == 2` — no deadlock, no double transfer.
* The `cluster_axis → TORUS_Y/TORUS_X` mapping (**not** inverted).
* All three CCL wrapper argument lists in `ttnn_ops.cpp` against the real ttnn declarations; all
  semaphore counts against what each op requires.
* Every lambda capture in `comm_ops.cpp`, `losses.cpp` and `ring_attention_sdpa.cpp` — all by value, no
  dangling references, no tensor freed before backward.
* `vocab_parallel_cross_entropy_loss`'s forward algebra, backward formula, `inv_N` normalizer,
  broadcast modes, and precision parity with the non-distributed reference.
* TTNN reductions pre-fill implicit tile padding with the reduction identity — so neither `global_max`
  divergence nor padded-lane pollution of `global_sum` occurs.
* `subtract_at_target`'s in-place aliasing safety; forward/backward shard-window agreement; fp32
  `subtract_value` marshalling; tile/face index arithmetic in both device ops.
* `select_target_logit`'s mesh-coordinate → shard-index mapping against ttnn CCL's ring index and the
  mesh mapper's placement; explicit zeroing of non-owning rows; full output coverage; CB double-buffering
  with `fill_zeros_async`.
* Ring attention's forward online-softmax combination (exact to 5.6e-16 in simulation); the `-inf`
  initialization producing no NaN; the causal skip predicate (host-side, correct for every `(d,s,R)`
  including the diagonal, which gets a genuine within-chunk triangular stamp rather than a skip or a
  full block); K/V and gradient-accumulator ring routing.
* The device-index ↔ ring-position ↔ sequence-chunk chain: CP sharding really does assign sequence chunk
  `i` to `mesh_coord[cp_axis] == i` (`ttnn/core/distributed/distributed_tensor.cpp:307-320` +
  `ttnn/core/tensor/xtensor/partition.cpp:80-111`, identity remap absent a `mesh_shape_override`), which
  is the same index `ring_shift` and both SDPA factories use.
* The attention mask constant is `-1e9` in BF16 (`metal/common/dataflow_utils.hpp:46`), not `-inf`, so
  masked lanes underflow to exactly 0 with **no NaN**, and a fully-masked row cannot occur under causal
  masking. `mask_tile` is a conditional assignment, not a multiply
  (`tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_mask.h:22-30`), so the
  `log(0) = -inf` that `log_tile` leaves in LSE columns 1-31 is overwritten with exact `0.0f`.
* Legality of partial-coverage `MeshWorkload`s: uncovered coordinates get a bare go-signal so the
  completion barrier stays sound (`tt_metal/distributed/fd_mesh_command_queue.cpp:562-569`), and
  `mesh_workload.cpp:89-99` only rejects *overlapping* ranges.
* fw and bw causal predicates being the same source construct; compile-time/runtime arg agreement across
  all six SDPA kernels; scale applied exactly once to `dQ`/`dK` and never to `dV`; the lse column-0
  contract between the fw writer and bw reader; `fp32_dest_acc_en` on every compute kernel.
* Single-command-queue in-order dispatch with worker-completion barriers — so no read-after-write hazard
  exists on any reused preallocated buffer in the ring loop.
* No autograd graph leak across steps; `MPI_Comm_create_group` sub-group collectivity; fabric handshake
  rank ordering; `ttnn::empty_like` preserving mesh topology.

---

# Confidence and limits

Inspection-only; no hardware was used and no reproduction was run. Every headline claim was verified
twice — once by a dedicated deep-dive pass and once by re-opening the load-bearing lines directly. The
specific second-pass checks:

* **H1** — three independent derivations reached the same closed form, plus an FP64 simulation of the
  exact code path (forward exact to 5.6e-16; `dQ` rel. error 0.476, `dK` 0.501, `dV` exact; the proposed
  fix restores ~1e-15) and a hand-checkable 2-key counterexample. I separately confirmed
  `compute_u_scalar_row` reads only `cb_grad_output ⊙ cb_attn_output`
  (`sdpa_bw_compute_utils.hpp:159-217`) and that the caller supplies `step_output` / `step_intermediate`
  at `ring_attention_sdpa.cpp:236, 240`.
* **H2** — read the fixture's `enable_cp=true` on an 8×4 mesh (`ring_sdpa_test.cpp:36-48`), all nine
  `use_mask=true` call sites, the mask construction at `:328-340`, and the `TT_FATAL` at
  `ring_attention_sdpa.cpp:56-58`. `git show ff1cad60ce9` confirms the fatal predates nothing — it
  landed with the tests.
* **H3** — read all six links in the chain first-hand: the 3-arg ctor's default
  (`tensor_accessor.h:79-84`), the stride use (`:307`), the host bake
  (`tensor_accessor_args.cpp:196-205`), the allocator's real stride (`buffer.cpp:754-764`), the sibling
  op's correct 2-arg form (`reader_cross_entropy_fw_interleaved_start_id.cpp:88-89`), and the page/offset
  arithmetic (`dataflow_utils.hpp:414-432`). `DRAM_ALIGNMENT` = 32 (Wormhole) / 64 (Blackhole),
  confirmed at `noc_parameters.h:307` / `:391`; 12 DRAM channels on `wormhole_b0_80_arch.yaml`.
* **H4** — read `FillPadDeviceOperation::create_output_tensors` returning `input_tensor`
  (`fill_pad_device_operation.cpp:39-43`) and the unconditional pre-fill in `reduce()`
  (`generic_reductions.cpp:569-576`). The mutation is proven; the NaN consequence is not, and is flagged
  as such.
* **H5** — read `ttnn_ops.cpp:213-217` directly.
* **H9** — read `nano_gpt_test.cpp:33` (`constexpr bool is_nigthly_tt_train_tests_enabled = false`, with
  a TODO citing issue #37337), the N300/32-chip fixture guards, and
  `MPI_Recv(..., MPI_STATUS_IGNORE)` at `mpi_distributed_context.cpp:409`.

Claims that would need hardware to settle are named explicitly in *Other Potential Issues* (items 9, 10,
15 in particular) rather than folded into the headlines.
