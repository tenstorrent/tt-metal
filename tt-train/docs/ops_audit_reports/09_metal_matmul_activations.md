# AUTODEBUG — Proactive correctness audit of tt-train custom Metal device ops

**Scope for this run (6 ops):** `swiglu_elemwise_bw`, `silu_bw`, `frobenius_normalize`,
`k_split_gram_matmul`, `variable_matmul`, `profiler_no_op` — host op + device operation +
program factory + reader/writer/compute kernels, plus their autograd callers and tests.

**Method.** Inspection only; no hardware was used and no repro was run. Eight parallel auditors
read the ops (two each for the two large ones, split host/kernel so their conclusions could be
cross-checked). **Every row in the headline table was then re-derived from the source by the lead
agent before promotion** — including reading the relevant tt-metal LLK/dataflow/CB implementations
and, where a claim referenced upstream, the upstream file and the git history. Several
attractive-looking claims were demoted in that pass; they are recorded under
**Other Potential Issues → Demoted after adjudication** so they are not re-reported later.
Anything that could not be closed from code is in **Other Potential Issues**, never in the
headline list.

**Repo state:** `/Users/jmalone/work/tt-metal` @ `4f221dfb62d`.

---

## Headline findings, severity-ranked

Each row links to the numbered finding in the per-operation section below. "Reachable today"
means: can a caller that exists in this repo right now hit it?

| Op | ID | Severity | Reachable today | Finding |
|----|----|----------|-----------------|---------|
| `k_split_gram_matmul` | BUG 1 | **Critical — silent wrong values** | Only via tests/benchmark (no production caller yet) | K-split partials are reduced against the **wrong sub-block** whenever `Mpc > M_block`. Roughly half of every off-diagonal block of `G = X·Xᵀ` is wrong for `M ≳ 4160`. Derived independently by two auditors and re-derived a third time by me. |
| `variable_matmul` | BUG 4b | **High — known upstream data-corruption fix not carried over** | **Yes — live MoE FFN path** | `write_block_sync_granular` pops the output CB slot **before** flushing the row's async writes (WAR on the output CB source). Upstream `minimal_matmul` fixed exactly this in `c64e86282a9` (#50363), one month *after* the tt-train fork. |
| `k_split_gram_matmul` | BUG 17 | **High — stale/garbage tiles** | Tests only | In the same `num_m_blocks > 1` regime, the multicast sender **resets its model of the receivers' CB write pointers every pass while the receivers do not** — desync from pass 2 onward whenever `K_num_blocks` is odd (unconditional for `K_tiles == 2`). |
| `k_split_gram_matmul` | BUG 16 | **High — CB pointer walks past `fifo_limit`** | Tests only | The reduce-partial destination is the sender's *frozen* CB base, and several CB capacities are not integer multiples of their push granularity. Triggers whenever `Mpc % M_block ≠ 0`. |
| `k_split_gram_matmul` | BUG 2 | **High — deterministic hang** | Tests only | K-parity is validated on the **logical** shape (floor-div) but the program is built from the **padded** shape (ceil-div). Any `K` with `K%32≠0` and `floor(K/32)` even passes validation, then deadlocks. |
| `variable_matmul` | BUG 4 | **High — silent wrong values on cache hit** | Yes, if `num_experts` or buffer type varies in one process | `compute_program_hash` omits every value that reaches a `TensorAccessorArgs` compile-time arg (buffer type, page size) and omits the offsets tensor entirely. Regression vs. the `minimal_matmul` ancestor. |
| `swiglu_elemwise_bw` (caller) | BUG 7 | **High — silent wrong weight grads** | Latent — every shipped config uses `S % 32 == 0` | `ops::swiglu`'s `flatten_leading` uses `Tensor::reshape` (a metadata-only *view*), not `ttnn::reshape`. Wrong `dL/dW1,W2,W3` when `B·N > 1` and `S % 32 ≠ 0`. |
| `frobenius_normalize` | BUG 12 | **Medium — wrong reduction axes** | No production caller yet | Reduces over the **whole tensor**, while both in-tree statements of intent (the benchmark reference and `newton_schulz_op`) reduce per-matrix over `{-2,-1}`. Nothing rejects `N*C > 1`. |
| `variable_matmul` | BUG 5 | **Medium — lost guardrail** | Latent (production K always matches) | The K-compatibility check is two tautologies; a genuine K mismatch is accepted and silently truncates the reduction. The ancestor has a real `TT_FATAL(K == K_w)`. |
| `silu_bw` | BUG 8/9 | **Medium — OOB reads/writes** | Latent (only caller passes matching shapes) | Neither `dL_dout`'s shape nor `preallocated_da`'s shape is validated against the input; all geometry comes from the input alone. The sibling `swiglu_elemwise_bw` validates both. |
| `silu_bw` | BUG 10 | **Medium — test cannot fail** | **Yes — CI is not testing what it claims** | The backward assertion in `silu_op_test.cpp` uses `atol = 3e-2` against gradients whose maximum magnitude is `< 3e-2` for 9 of 10 shapes. It passes for any output, including all zeros. |
| `frobenius_normalize` | BUG 13 | **Medium — deadlock window** | No production caller yet | `cb_norm` has two producers and two consumers on the origin core — a documented tt-metal contract violation, with a concrete (if narrow) deadlock mechanism. |
| `variable_matmul` | BUG 6 | **Medium** | Only with an explicit `dst_full_sync_en=true` config | `dst_full_sync_en` is consumed by the DST-capacity validation but never applied to the compute kernel, so validation credits twice the DST the kernel actually has. |
| `k_split_gram_matmul` | BUG 3 | **Medium** | Tests only | `OutputMode::Full` mirror writes land at the wrong location when `num_m_blocks > 1`. |
| `frobenius_normalize` | BUG 14/15 | **Low-medium** | No production caller yet | The sum includes tile padding with no mask (correct only if padding is bit-exact zero), and the program hash omits the memory config so a cache hit bypasses the DRAM assert. |
| `profiler_no_op` | BUG 11 | **Low** | Yes, but impact is nil | The reader never reads its input; the returned tensor is filled with the loop index reinterpreted as bfloat16. The only caller discards the result — but this is undocumented and the test comment claims the opposite. |

---

## 1. `k_split_gram_matmul`

Computes `G = X · Xᵀ` on a `grid_dim × grid_dim` compute grid plus a helper column, splitting
the K reduction by column parity: even-K columns go to the lower triangle + diagonal, odd-K to
the upper triangle + diagonal helpers. Each lower core NOC-writes its (transposed) partial to its
upper partner, which adds the two halves and writes the result to DRAM.

On Blackhole `compute_with_storage_grid_size()` is 13×10, so
`grid_dim = min(13-1, 10) = 10` (`k_split_gram_matmul_program_factory.cpp:33`).

> Two further kernel-level defects in this op (BUG 16, BUG 17) are in **section 7**, since they came
> from a separate kernel-focused pass. All of BUG 1, BUG 3, BUG 16 and BUG 17 live in the same
> `num_m_blocks > 1` regime.

### BUG 1 — K-split partials are combined with the wrong sub-block when `Mpc > M_block` (CONFIRMED, critical)

**Files:** `k_split_gram_matmul_program_factory.cpp:655-662` (partner mapping),
`kernels/mcast_sender.cpp:103-106` (streaming order),
`kernels/mcast_receiver_writer.cpp:68-75, 87-108` (per-iteration FIFO),
`kernels/compute_matmul.cpp:106-124` (`REDUCE_SENDER_TRANSPOSE`).

**Root cause.** The reduction partner mapping transposes the *grid* coordinates:

```cpp
// k_split_gram_matmul_program_factory.cpp:655-657
if (x < y) {
    // Lower off-diagonal: REDUCE_SEND to upper core (y, x)
    auto partner_p = device->worker_core_from_logical_core({y, x});
```

but the per-core streaming loop over sub-blocks is **not** transposed. Both partners walk
`(m_sub, n_sub)` in the same `m_sub`-outer order, and each core's operands are chosen by the
shared injectors from its *own* grid position:

```cpp
// kernels/mcast_sender.cpp:105-106
// Row sender (c_0): reads rows m_sub*M_block+m; col sender (c_1): reads rows n_sub*N_block+n
const uint32_t row_base = (cb_id == 0) ? m_sub * rows_per_block : n_sub * rows_per_block;
```

with `tile_offset_row = y * Mpc` for the row injector at `(0,y)` and `x * Mpc` for the column
injector at `(x,0)` (`program_factory.cpp:599-604` and `:643`). So core `(x, y)` at iteration
`(m_sub, n_sub)` always produces the sub-block

> `G[ y·Mpc + m_sub·mb … ][ x·Mpc + n_sub·mb … ]`.

Instantiate a partner pair `U = (x=b, y=a)`, `L = (x=a, y=b)` with `a < b`:

* `U` at `(m_sub, n_sub)` computes the **odd-K** partial of `G[a·Mpc + m_sub·mb][b·Mpc + n_sub·mb]`
  and writes it at exactly that position (`mcast_receiver_writer.cpp:115-119`, with
  `M_start_tile = y*Mpc = a*Mpc`, `N_start_tile = x*Mpc = b*Mpc`, `program_factory.cpp:673-674`).
* `L` at `(m_sub, n_sub)` computes the **even-K** partial of `G[b·Mpc + m_sub·mb][a·Mpc + n_sub·mb]`
  and transposes it (`compute_matmul.cpp:113-124`: `in_tile = m*current_N + n` → `out_tile = n*current_M + m`,
  plus `transpose_tile` on the content), i.e. it produces the partial for
  `G[a·Mpc + n_sub·mb][b·Mpc + m_sub·mb]`.

So `U`'s iteration `(m_sub, n_sub)` needs `L`'s iteration `(n_sub, m_sub)`. But the reduce
channel is a strict per-iteration FIFO — one `noc_async_write` + one `noc_semaphore_inc` per
`(m_sub, n_sub)` on the sender, one `noc_semaphore_wait(sem, 1)` on the receiver
(`mcast_receiver_writer.cpp:87-108`) — so `U`'s `k`-th receive is always `L`'s `k`-th send.
With `m_sub` outer and `n_sub` inner over identical bounds, iteration `k` is `(k / N, k % N)`
on both sides. The two agree **only when `m_sub == n_sub`**, i.e. only when `num_m_blocks == 1`.

`add_reduce_block` then adds `own_cb[i] + recv_cb[i]` at the same row-major index
(`compute_matmul.cpp:152-165`), so the mismatch is a silent numeric error, not a shape error —
both blocks are `mb × mb` when `Mpc % mb == 0`.

**Reachability.** `find_max_mb` (`program_factory.cpp:76-104`) requires
`mb²·(4096 + 2048) ≤ L1_BUDGET < 1,572,864`, so `mb ≤ 15` unconditionally (in practice the
search picks `mb = 13` with `kb = 2`). `Mpc = round_up(ceil(M/32), 10) / 10`, so
`num_m_blocks = ceil(Mpc / mb) ≥ 2` as soon as `Mpc > mb`, i.e. **`M ≳ 4160`**.

**Exact triggering input:** `ttml::metal::gram_matmul(X)` with `X = [1, 1, 8192, 28672]`
(the in-tree `Llama70B_8192x28672` case) or `[1, 1, 8192, 8192]` (`SmokeAllShapes`).
Here `M_tiles = 256`, `padded_M_tiles = 260`, `Mpc = 26`, `mb = 13`,
`num_m_blocks = num_n_blocks = 2`.

**Wrong value produced.** Output tile `(row_tile = 78, col_tile = 202)`: grid row
`a = 78/26 = 3` (local `m = 0` → `m_sub = 0`), grid col `b = 202/26 = 7` (local `n = 20` →
`n_sub = 1`). The upper core `(7,3)` emits

```
G_out[78][202] = G_odd[78][202] + G_even[row 3·26+13 …][col 7·26+0 …]ᵀ    ← wrong region
```

instead of `G_odd[78][202] + G_even[78][202]`. The injected term is an uncorrelated Gram entry
of magnitude `≈ sqrt(K/9) ≈ 56` for `K = 28672`, against a test tolerance of
`atol 0.5 + rtol·|ref| ≈ 1.1`. Every sub-block with `m_sub ≠ n_sub` — about half of each
off-diagonal `Mpc × Mpc` block — is wrong.

Diagonal blocks are unaffected: the diagonal core → helper path uses `REDUCE_SENDER`
(no transpose, `program_factory.cpp:515-520`) and both sides index the same `(m_sub, n_sub)`
region, so they pair correctly.

**Why the tests miss it.** The only value-checked 8192 case is `{8192, 28672, 100, 200}`
(`k_split_gram_matmul_op_test.cpp:126`). Tile `(100,200)` decodes to local `m = 22 → m_sub = 1`
and local `n = 18 → n_sub = 1` — the one sub-block class that *is* paired correctly. Every
other value-checked shape (`2048`, `4096`, `640`, `333`, `2049`, `320`) has `Mpc ≤ 13 ≤ mb`,
so `num_m_blocks == 1` and the bug is invisible. `SmokeAllShapes` and
`NIGHTLY_StressTest8192x8192` run the multi-block path but assert nothing (`SUCCEED()`).

> Adding `{8192, 8192, 78, 202}` to `kVerifyCases` should fail today.

### BUG 2 — K-parity validated on the logical shape, program built from the padded shape → deadlock (CONFIRMED, high)

**Files:** `k_split_gram_matmul_device_operation.cpp:35-37` vs
`k_split_gram_matmul_program_factory.cpp:38-40`.

```cpp
// device_operation.cpp:36-37   — FLOOR division on the LOGICAL shape
const uint32_t K_tiles = input.logical_shape()[-1] / tile_width;
TT_FATAL(K_tiles % 2 == 0, "K dimension ({} tiles) must be even for K-split", K_tiles);
```
```cpp
// program_factory.cpp:39-40    — the PADDED shape (ceil), opposite parity when K%32 != 0
const uint32_t K_tiles = input.padded_shape()[-1] / tile_width;
const uint32_t K_half  = K_tiles / 2;
```

When `K % 32 ≠ 0`, `floor(K/32)` and `ceil(K/32)` differ by one and therefore have **opposite
parity** — so exactly the `K` values the guard admits are the ones that give an **odd** padded
`K_tiles`.

**Exact triggering input:** `X = [1, 1, 2048, 80]` (any `K ∈ [65,95] ∪ [129,159] ∪ …`).
Validation sees `80/32 = 2`, even → passes. The factory sees `padded_shape()[-1] = 96` →
`K_tiles = 3`, `K_half = 1`, and the `kb` search yields `kb = 1`.

**Ledger with `K_tiles = 3, K_half = 1`:**

* Sender: `num_blocks = num_tiles / block_size = (mb·3)/(1·mb) = 3` (`mcast_sender.cpp:94`).
  Parity split (`:112-115`): `blk 0` even (`k_col 0`), `blk 1` odd (`k_col 1`),
  `blk 2` even (`k_col 2`) → **2 even-parity multicasts emitted**.
* Receivers: `num_tiles = recv_tiles = K_half·M_block = mb` → `num_blocks = 1`
  (`mcast_receiver.cpp:43`, `mcast_receiver_writer.cpp:65`) → **1 even block consumed**.
* Compute: `K_num_blocks = K_half / K_block_tiles = 1` (`compute_matmul.cpp:228`).

**Behaviour produced:** deterministic **hang**, not a silent drop. At `blk = 2` every row/column
sender blocks in `noc_semaphore_wait(sender_sem_ptr, lower_num_dests …)`
(`mcast_sender.cpp:152, 169`), but every lower receiver has already exited its `blk` loop and
moved to the reduce phase, so the semaphore is never incremented again.

**Related, same root cause:** `K < 32` (e.g. `[1,1,64,16]`) gives `floor(16/32) = 0`, which is
even, so it passes validation; then `K_half = 0`, the `kb` loop body never runs, `best_mb == 0`,
and the user gets the misleading `TT_FATAL("Cannot fit mcast gram matmul in L1 …")`
(`program_factory.cpp:120-126`) instead of a shape error.

The header comment claims "K must be a multiple of 64 … enforced by TT_FATAL"
(`k_split_gram_matmul.hpp:19-20`); the `TT_FATAL` enforces neither multiple-of-64 nor even
*padded* tiles.

### BUG 3 — `OutputMode::Full` mirror writes go to the wrong place when `num_m_blocks > 1` (CONFIRMED, medium)

The host correctly swaps the *block* bases:

```cpp
// program_factory.cpp:677-680
rt.push_back(N_start_tile);  // mirror_M_start = N_start (swapped)
rt.push_back(M_start_tile);  // mirror_N_start = M_start (swapped)
```

but the kernel does not swap the *intra-block* offsets:

```cpp
// kernels/mcast_receiver_writer.cpp:130-132
const uint32_t col = mirror_N_start_tile + N_start + n;
for (uint32_t m = 0; m < current_M_block; m++) {
    const uint32_t row = mirror_M_start_tile + M_start + m;
```

`row` should use `N_start + n` and `col` should use `M_start + m`. Equivalently,
`add_transpose_block(..., src_stride = current_M_block)` (`compute_matmul.cpp:188`) indexes
`c_2` as `n*current_M_block + m`, whereas `matmul_blocks` packed `c_2` row-major with stride
`current_N` (`compute_matmul.cpp:88`); the two agree only when
`current_M_block == current_N` **and** `M_start == N_start`.

**Trigger:** `gram_matmul(X, OutputMode::Full)` with `X = [1,1,8192,8192]`
(`Mpc = 26, mb = 13, num_m_blocks = 2`). The mirror of sub-block `(0,1)` lands where
sub-block `(1,0)`'s mirror belongs and vice versa. The only mirror test uses `M = 640`
(`Mpc = 2, mb = 2, num_m_blocks = 1`), where it is invisible.

### Verified correct in `k_split_gram_matmul`

* **Product and symmetry.** `matmul_block(in0, in1, …, kTransposeIn1 = true)` with in0 from the
  row injector and in1 from the column injector gives `A_y · A_xᵀ`; `row_upper_recv`
  (`program_factory.cpp:202-210`) plus the diagonal helpers cover all
  `grid_dim(grid_dim+1)/2` blocks `x ≥ y` exactly once, and diagonal blocks are written in full.
* **K-parity accounting when padded `K_tiles` is even.** For `M=4096, K=4096`
  (`K_tiles=128, K_half=64, kb=2, mb=13`): the sender emits 64 blocks covering each K column
  exactly once; receivers/compute consume `K_half/kb = 32` blocks of one parity; the helper's
  `first_k_col = blk*kb*2 + 1` (`helper_dram_reader.cpp:57`) walks the odd set in the same block
  order as the row injector's odd multicast. Every output block sums a full 128-term reduction.
* **Multicast group sizes.** Every sender's `num_dests` matches its actual acking core count,
  including the `num_dests == 1` local-copy special case at `(0,0)`
  (`mcast_sender.cpp:146-150`) that avoids the 1-destination loopback hang, and
  `col_upper_num = 0` correctly suppressing an empty rectangle for `x ∈ {0,1}`.
* **NOC direction.** Column multicasts run on NOC_1 and swap start/end
  (`program_factory.cpp:615, 623`); row multicasts on NOC_0 do not need it.
* **One reduction sender per receiver.** Despite all cores sharing one `reduce_sem` id, no
  semaphore is incremented by two producers.
* **Compile-time / runtime arg indices match one-for-one for all five kernels**, in every
  `#ifdef` variant, and `override_runtime_arguments` patches every address-bearing arg
  (`in_addr` idx 0 on the four reader kernels, `out_addr` idx 2 / idx 3) on exactly the right
  core lists (`program_factory.cpp:770-788`). No stale-address bug on a cache hit.
* **CB dtypes and page sizes** are consistent (`c_2` FP32 @ 4096 B, the rest BF16 @ 2048 B),
  and `subblock_h * subblock_w ≤ 4` fits the fp32 DST budget.
* **M has no logical-vs-padded issue:** `M_tiles = padded_shape()[-2]/32` is used consistently
  as the DRAM row stride, the read bound, the output row stride and the write bound, and the
  grid padding rows are zero-filled (`mcast_sender.cpp:127-129`) and never written back.

### Test gaps — `k_split_gram_matmul`

* Only **one 32×32 tile is value-checked per shape**, and no shape with `num_m_blocks > 1` is
  value-checked at a sub-block where `m_sub ≠ n_sub` (this is exactly why BUG 1 escaped).
* Ragged `Mpc` (`Mpc % M_block ≠ 0`, needs `M ≈ 8448`) is never exercised.
* Every `K` is a multiple of 64. No `K % 32 ≠ 0`, no `K < 32`, no `K = 64` minimum case.
* `OutputMode::Full` is tested at one shape (`M = 640`, `num_m_blocks == 1`) and one tile pair.
* Program-cache reuse with **different** input buffers is never value-checked
  (`NIGHTLY_StressTest8192x8192` re-runs the same input; `PreallocatedOutput` runs once).
* No negative tests for any validation predicate; `math_fidelity` is never varied.

---

## 2. `variable_matmul`

The only production caller is `tt-train/sources/ttml/ops/moe_ffn_swiglu_op.cpp` (MoE FFN,
forward and backward). Two entry points: `variable_matmul_into_rows` (`InputAndOutputRow`) and
`variable_matmul_k_sliced` (`InputAndWeightK`). The upstream ancestor is
`ttnn::experimental::minimal_matmul`.

### BUG 4 — `compute_program_hash` omits everything that reaches a `TensorAccessorArgs` compile-time arg (CONFIRMED, high)

**File:** `variable_matmul_device_operation.cpp:271-291`, vs
`variable_matmul_program_factory.cpp:68-71, 315-318`.

The factory bakes four tensor accessors into kernel **compile-time** args:

```cpp
// variable_matmul_program_factory.cpp:68-71
void append_accessors(std::vector<uint32_t>& args, const Tensor& main_tensor, const Tensor& output_tensor) {
    tt::tt_metal::TensorAccessorArgs(*main_tensor.buffer()).append_to(args);
    tt::tt_metal::TensorAccessorArgs(*output_tensor.buffer()).append_to(args);
}
```

and `append_to` emits `args_config_.raw()` — which carries the **IsDram** and **Sharded**
bits — plus `aligned_page_size`
(`tt_metal/impl/buffers/tensor_accessor_args.cpp:188-205`, verified).

The hash keys only on dtypes, `N`, the transpose/offset flags and the block config; it contains
**no memory config, no buffer type, and no reference to `tensor_args.offsets_tensor` at all**.
And because a custom `compute_program_hash` exists, the framework's collision-resolving
companion key degenerates to the op name alone, so this hash is the *sole* cache key:

```cpp
// ttnn/api/ttnn/mesh_device_operation_adapter.hpp:1026-1027
if constexpr (requires { DeviceOperation::compute_program_hash(attrs, tensor_args); }) {
    return key;  // custom hash -> opt out beyond the op-identity prefix
}
```

This is a **regression vs. the ancestor**: `minimal_matmul` defines no `compute_program_hash`,
so it falls through to the default reflection hash over `attrs + tensor_args`, and
`Tensor::attribute_values()` includes the full `tensor_spec` (memory config, layout, shape, tile).

`validate_on_program_cache_miss` cannot save you — it does not run on a hit.

**Trigger A — offsets-tensor page size (reachable from the production caller).** Two
`moe_ffn_swiglu_fw` graphs on one device with `T_cap = 2048`, `H = 1024`, identical dtype/grid/
block config, differing only in expert count:

* `E = 8` → offsets shape `[9]`, DRAM page 36 B → `aligned_page_size = 64`.
* `E = 16` → offsets shape `[17]`, page 68 B → `aligned_page_size = 128`.

`per_expert_M_tiles` differs (8 vs 4) but only feeds `transpose_core_grid`, which is `false`
in both cases — so the hashes are identical and the second call is a **cache hit**. The kernel's
offsets read length is the compiled-in page size:

```cpp
// kernels/dataflow/dm_in0_sender.cpp:100-105  (same at dm_in1_sender_out.cpp:95-100)
noc.async_read(offsets_acc, CoreLocalMem<uint32_t>(offsets_l1_addr),
               offsets_acc.get_aligned_page_size(), {.page_id = 0}, {});
```

Only 64 B (16 `uint32`) are staged, but `E = 16` needs 17. At `offsets_start_index = 15`,
`offsets_stage[16]` is stale in0-CB L1 (`offsets_l1_addr` is `CircularBuffer(c_0).get_write_ptr()`),
so `row_end` is garbage → `K_tiles = (garbage - row_start)/32` → out-of-bounds DRAM reads and a
wrong/NaN `dW_down_e`. No error is raised.

**Trigger B — buffer type.** `variable_matmul_k_sliced(in0 [512,128] BF16 **DRAM**, in1 [512,256]
BF16 DRAM, …)` followed by the identical call with `in0` in `L1_MEMORY_CONFIG`. Same hash →
cache hit; `override_runtime_arguments` patches only the address. The cached kernel's in0
`TensorAccessor` still has `IsDram` set, so it resolves an L1 address through DRAM bank
arithmetic. Validation permits L1 — it only checks `storage_type() == DEVICE`
(`variable_matmul_device_operation.cpp:26-34`).

**Fix shape:** add `a.memory_config()`, `w.memory_config()`, the output tensor's memory config,
and the offsets tensor's `memory_config()` + `logical_shape()` (or its buffer's
`aligned_page_size()`) to the hash.

### BUG 5 — the K-compatibility validation is two tautologies (CONFIRMED, medium)

```cpp
// variable_matmul_device_operation.cpp:78-85
const bool in1_parent_mode = K_w_tiles > K_in_tiles;
if (in1_parent_mode) {
    TT_FATAL(K_in_tiles <= K_w_tiles, "...");   // implied by the condition
} else {
    TT_FATAL(K_w_tiles <= K_in_tiles, "...");   // implied by its negation
}
```

`in1_parent_mode` is *defined* as `K_w_tiles > K_in_tiles`, so neither branch can ever fire.
There is no other K check anywhere. The ancestor has a real one:

```cpp
// ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/minimal_matmul_device_operation.cpp:128
TT_FATAL(K == K_w, "minimal_matmul inner dimensions must match, got K={} and K_w={}", K, K_w);
```

**Trigger:** `variable_matmul_into_rows(input=[320,128] (K=128), weight=[96,64] (K_w=96),
output=[320,64], offsets={0,32,96,160,224,288}, offsets_start_index=2, expected_M_tiles=10,
transpose_a=false, transpose_b=false)`. Validation passes. The factory then takes
`K_tiles = parent_K_tiles_in1 = 3` (`program_factory.cpp:117`) and enables `use_offset_in0`
because `parent_K_tiles_in0 (4) > K_tiles (3)` (`:258`). Because the role is
`InputAndOutputRow`, `in0_k_offset_tiles` stays 0, so the op computes
`input[96:160, 0:96] @ weight` — **the last 32 columns of K are silently dropped**, wrong values
in every output element, no diagnostic. The mirror case (`K_in=96, K_w=128`) truncates the
weight instead.

The "parent-K" reinterpretation is intentional for the offsets roles, but nothing distinguishes
it from a plain shape bug. Minimum fix: require `K_in_tiles == K_w_tiles` (on **padded** shapes)
unless `offsets_role == InputAndWeightK`.

### BUG 6 — `dst_full_sync_en` gates validation but never reaches the kernel (CONFIRMED, medium)

```cpp
// variable_matmul_program_factory.cpp:98-99
const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
    get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);
```
```cpp
// variable_matmul_program_factory.cpp:459-465
tt::tt_metal::ComputeConfig{
    .math_fidelity = math_fidelity,
    .fp32_dest_acc_en = fp32_dest_acc_en,
    .math_approx_mode = math_approx_mode,
    .compile_args = compute_compile_time_args,
    .defines = compute_defines});          // <-- .dst_full_sync_en never set
```

`ComputeConfig::dst_full_sync_en` defaults to `false`
(`tt_metal/api/tt-metalium/kernel_types.hpp:108`, verified), so the kernel is always built
half-sync. But validation credits the user's value:

```cpp
// ttnn/cpp/ttnn/operations/core/compute_kernel/compute_kernel_config.cpp:152-159 (verified)
uint32_t available_reg_count = (DEST_REGISTER_FULL_SIZE * DATUMS_PER_ROW) / (tile_width * tile_height); // 16
if (!compute_kernel_config.dst_full_sync_en) { available_reg_count /= 2; }
if (compute_kernel_config.fp32_dest_acc_en)  { available_reg_count /= 2; }
```

and `init_device_compute_kernel_config` returns a user-supplied config verbatim.

**Trigger:** `variable_matmul_k_sliced(..., compute_kernel_config = WormholeComputeKernelConfig{
.math_fidelity=HiFi4, .fp32_dest_acc_en=true, .dst_full_sync_en=true})` with
`config.subblock_h=4, subblock_w=2`. Validation computes `max_dest_volume = 16/1/2 = 8` and
accepts `4*2 = 8`; the kernel actually has 4 fp32 DST tiles, and `matmul_blocks`
(`kernels/compute/compute.cpp:98-135`) writes `dst_index` 0..7 → DST overflow, silently wrong
results.

Not reachable from the production caller (`moe_ffn` passes `compute_kernel_config = nullopt`,
and the default `dst_full_sync_en` is `false`). Also present upstream in `minimal_matmul`
(`minimal_matmul_program_factory.cpp:706-712`), so it is inherited rather than introduced.

### BUG 4b — `write_block_sync_granular` releases the output CB slot before draining its writes (CONFIRMED, high; upstream fix not carried over)

**File:** `variable_matmul/device/kernels/dataflow/matmul_dataflow_common.hpp:271-284`.

```cpp
            for (uint32_t n_tile_id = d1_start; n_tile_id < d1_end; n_tile_id++) {
                ...
                noc.async_write(CoreLocalMem<uint32_t>(out_read_ptr), tensor_accessor, tile_size_bytes, {}, {.page_id = tile_id});
                out_read_ptr += tile_size_bytes;
            }
        }
        cb_out.pop_front(N_block_tiles);          // <-- frees the slot back to the packer
    }
    noc.async_writes_flushed();                   // <-- drains only AFTER every pop
```

The upstream ancestor has the two statements in the opposite order, with a comment naming the
hazard (verified by reading
`ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/kernels/matmul_dataflow_common.hpp:376-380`):

```cpp
        // Drain this row's outstanding write-source reads out of the cb_out L1 slot BEFORE pop_front
        // releases it back to the compute producer. Otherwise the producer can repack the freed slot while
        // the async writes are still in flight (WAR on the output CB source) -> corrupt output.
        noc.async_writes_flushed();
        cb_out.pop_front(N_block_tiles);
```

**Root cause.** `cb_pop_front` hands the `c_2` L1 pages back to the compute packer while that row's
`noc_async_write`s are still *sourcing* from them — a write-after-read hazard on the output CB.

**This is a fork-timing gap, verified from git:**

```
6cc9292f033  Wed Jun 24 2026  [tt-train] MoE training matmul variant (#44263)      <- fork
c64e86282a9  Tue Jul 21 2026  [minimal_matmul] Flush granular output writes
                              before releasing the CB slot (#50363) (#50364)        <- fix, 1 month later
```

The upstream commit message describes the same code shape verbatim and notes it is "*Latent on
WormholeB0 because the output write normally departs before the compute producer catches up and
repacks the slot*", reproducing it deterministically only via a forced perturbation. The
non-granular `write_block_sync` path is safe — it never pops inside the loop and its caller
(`do_deferred_block_write`) pops only after the helper's own flush.

**Which cores take the unfixed path.** `defer_write` is forced false for injector cores
(`dm_in0_sender.cpp:291-292`: `defer_write = defer_write && !is_injector_core;`) and the
`!defer_write` branch calls `write_block_sync_granular` (`dm_in0_sender.cpp:299-311`, verified).
So **the entire injector row/column writes every one of its output blocks through the unfixed
helper.** With `transpose_core_grid == false` — moe_ffn's usual orientation, since
`per_expert_M_tiles` is small relative to `N_tiles` — the in0 kernel is the writer and the
injectors are the `core.x == 0` column.

**Triggering configuration.** Any call where an injector core produces `B ≥ 3` output blocks, so
that `c_2`'s 2-deep page set is recycled (block *b*'s pages are re-reserved for block *b+2*). With
the production config `M_block=4, N_block=8` on an 8×8 grid that is e.g. `intermediate_dim = 8192`
(`N_tiles = 256 → N_tiles_per_core = 32 → N_blocks_per_core = 4`), or any expert skewed to
`actual_eff_M ≥ 68` tiles (`per_core = 9 → M_blocks_per_core = 3`).

**Wrong value produced.** Output tiles written to DRAM contain packer output from block *b+2*
instead of block *b*. Upstream measured `relative_rmse = inf` without the fix versus PCC 0.9999915
with it. Timing-latent on WormholeB0; exposure widens under NoC/DRAM back-pressure, which is
exactly the regime a 110-core MoE matmul runs in.

**Remaining uncertainty (inspection-only):** whether the race actually fires on current hardware
cannot be settled without a device. The code-level evidence is that this is the identical helper
upstream diagnosed and fixed.

### BUG 4c — `TensorShape2D`'s padded-shape assertion is violated by every skewed expert (CONFIRMED, low; debug builds only)

`M_tiles` is overridden at runtime from the on-device offsets (`actual_eff_M`,
`dm_in0_sender.cpp:119`) but `padded_M_tiles` is still the host RT arg computed from the
*hint* `expected_M_tiles` (`program_factory.cpp:159`), so
`TensorShape2D`'s `ASSERT(_d0 <= _padded_d0)` (`matmul_dataflow_common.hpp:27`) can fail.

`moe_ffn_swiglu_op.cpp:68-72` explicitly documents `expected_M_tiles` as "*NOT a cap: … a skewed
expert may exceed it*", so this is a normal runtime state. With `T_cap = 2048` (64 tiles),
`num_experts = 8` → `per_expert_M_tiles = 8`, and an 8×8 grid → `padded_M_tiles = 8`; any expert
receiving more than 256 tokens gives `actual_eff_M = 9 > 8` and the assert fires.

Under `WATCHER_ENABLED` this is `assert_and_hang` → kernel hang on the first skewed batch. In
release builds `ASSERT` compiles away and `padded_d0`/`padded_d1` are never read anywhere in the
file (they are write-only fields), so results are unaffected — but the op becomes un-debuggable
under watcher, which is exactly when you would want to run it.

### Verified correct in `variable_matmul` (kernels)

* **Full CB ledger balances in every boundary iteration.** With the production config
  (c_0 = 64 pages, c_1 = 128, c_2 = 64, c_3 = 32, c_7 = 64, c_8 = 1): per m-block, in0 pushes
  `Kb + (Nb−1)(Kb−1)` and the matmul pops `Nb·Kb − (Nb−1)` — algebraically equal; peak in flight
  is the retained block + 1 new = exactly the declared depth. Verified for `Kb == 1` (k=0 is
  simultaneously first and last) and `Kb == 0`. The compute-side reuse skip
  (`compute.cpp:299`) exactly mirrors the dataflow skip, so `c_0` reads and `c_7` pushes stay 1:1.
  `c_8` gets exactly one push per core against exactly one wait/pop.
* **Matmul accumulation and DST.** `tile_regs_acquire()` is outside the within-K-block loop, so no
  partial is dropped. Cross-K-block accumulation uses the packer L1 accumulator, correctly
  sequenced (off before k=0, on at the end of k=0, off after the K loop), and
  `pack_reconfig_data_format` does not clobber the L1-acc bit on Blackhole, so the interleaved
  format reconfigs are safe. `current_subblock_h · current_subblock_w ≤ 4 ≤ max_dest_volume`.
* **Both transposes do both halves of a real matrix transpose** (tile-index swap *and* intra-tile
  transpose), verified with worked 2×3- and 3×2-tile examples. Crucially, **transposed padding does
  not migrate into the reduction**: for `transpose_a` the stored row axis is K and the column axis
  is M, so after `transpose_wh_tile` the K padding stays in K and the M padding stays in M; whole
  padded K *tiles* are explicitly zero-filled and contribute 0.
* **There is no multicast** — in0/in1 travel linear per-axis unicast chains, so the "sender waits
  for N receivers" off-by-one class does not apply. Each link has exactly one receiver; the
  receiver clears its own semaphore to INVALID *before* requesting, so a fast sender cannot bump a
  not-yet-reset receiver, and the protocol is correct for iterations 2..N. Degenerate 1-core axes
  are impossible (grid ≥ 2×2 is validated host-side).
* **Zero-work paths do not hang.** `M_blocks_per_core` is re-derived identically and *uniformly* on
  all cores, so an empty expert makes every core skip together — no orphaned handshake. With
  `K_tiles == 0`, `defer_write` is forced false, compute zero-fills the block, and the writer
  flushes it; pushes and pops still balance.
* **K-block reversal** (`k_forward` flipping per N-iter) is correct: it exists precisely so the
  reused in0 block lines up with in1, and the two sequences match for every N-iter.
* **Deferred-write scheduling** reproduces upstream's formula for both grid orientations and is
  clamped to `K_num_blocks−1`, so the trigger fires exactly once per K loop.



### Verified correct in `variable_matmul` (host / program factory)

* **Batch/broadcast is moot** — `validate_on_program_cache_miss:53-59` rejects any leading-dims
  volume ≠ 1 for both operands, so there is no batch-offset arithmetic to get wrong.
* **Host↔kernel arg agreement, counted index by index** for all four dm-kernel instances and the
  compute kernel, including the differing sender/receiver runtime-arg layouts and the shifted
  `IN1_OFFSETS_ADDR_IDX = 17` used by `override_runtime_arguments`.
* **`offsets_start_index` and `logical_M_tiles` are runtime args** (`program_factory.cpp:570, 625`)
  and are correctly patched on a cache hit (`:778, 794`), so per-expert calls legitimately share
  one cached program. Their omission from the hash is right.
* **Row/K windowing confines reads to written rows.** Both dm kernels derive the window from the
  *same* `offsets[start], offsets[start+1]` at `/32U`
  (`dm_in0_sender.cpp:144-152`, `dm_in1_sender_out.cpp:130-134`); the transposed in0 uses
  `(j + k_off) * parent_M_tiles_stride + i` and the non-transposed in1 uses
  `(i + k_off) * N_tiles + j` (`matmul_dataflow_common.hpp:82, 178`) — both correct. The last
  partial K-block is **zero-filled**, not read past the window (`:97-99, 161-163`), so the
  uninitialised slack rows `[offsets.back(), T_cap)` that `moe_ffn` leaves in `ttnn::empty`
  tensors are never read into a reduction.
* **Row-stride semantics.** I specifically checked whether `TensorShape2D::logical_d1` (used as
  the DRAM row stride at `matmul_dataflow_common.hpp:84, 92, 178, 232`) could diverge from the
  physical tile stride for non-tile-multiple shapes. It cannot: every tile count is derived from
  `padded_shape()` (`program_factory.cpp:104-126`), and `padded_d0/d1` in that struct mean
  "padded **to the core grid**", not "padded to tiles". **This is not a bug** — recording it so
  the naming trap is not re-reported.
* **Work partitioning, zero-work cores and partial blocks** are handled: tail cores get
  `M_start_tile ≥ M_tiles`, whose reads short-circuit (`matmul_dataflow_common.hpp:71-73`) and
  whose writes are clipped (`:218-219`); `current_M_block_tiles` cannot underflow because
  validation forces `M_block % subblock_h == 0`.
* **CB sizing and the deferred-write scheme** hold at most 2 output blocks live;
  `compute_defer_write_k_block` clamps to `K_num_blocks-1` so the trigger cannot be skipped.
* **`use_offset` flag mirroring** between the factory (`:257-259`) and the hash (`:244-257`)
  agrees in all three K-relationship cases.

### Test gaps — `variable_matmul`

* No test exercises two **different** configurations against one program cache — both cache
  tests vary only `offsets_start_index` within a single variant (BUG 4 unguarded).
* No non-BF16 dtype, no L1/sharded tensor, no non-tile-multiple `K` or `N`.
* `transpose_a` on the `into_rows` path is untested — the one variant combination the production
  caller does not use, and where a stride bug would go unnoticed.
* Empty expert is tested for K-mode but not for row-mode.

---

## 3. `swiglu_elemwise_bw`

### Kernel and device op: no issues found

The gradient math is exactly right. Forward is `prod = silu(linear1) * gate`; the kernel computes
`dL/dgate = dL/dprod · silu(U)` and `dL/dlinear1 = dL/dprod · gate · silu'(U)` with
`silu'(U) = s·(1 + U·(1 − s))`, `s = sigmoid(U)`
(`kernels/compute/swiglu_elemwise_bw_kernel.cpp:32-130`). I verified from the SFPU source that
`rsub_unary_tile(i, param)` is `parameter − val` (not `val − parameter`), so line 79 really is
`1 − s`; `0x3F800000` is the correct **fp32** bit pattern for the scalar parameter.

Also verified:

* **CB ledger balances in every branch.** All 8 CBs are `2 * block_size = 8` pages
  (`program_factory.cpp:122-130`). The self-feeding pattern on `cb_silu_grad` (wait → mul → pop →
  re-push into the *same* CB, `kernel.cpp:96-104`) is safe: with 8 pages the packer's
  `cb_reserve_back` lands on pages 4-7 while the unpacker is still reading pages 0-3, and the
  halves alternate across iterations.
* **In-place output aliasing is safe.** Both production callers pass `linear1` as
  `preallocated_dL_dlinear1` (`ops/swiglu_op.cpp:161`, `ops/moe_ffn_swiglu_op.cpp:249`), so the op
  writes `dL_dlinear1` over its own input buffer. Each core owns a disjoint, monotonically
  increasing tile range; the read of tile *t* strictly precedes the compute of tile *t*, which
  strictly precedes the write of tile *t*, and the reader can only run *ahead* (CB depth 8 /
  block 4), never behind. Cross-core ranges are disjoint. No read-after-write hazard.
* **Compile-time / runtime arg indices agree exactly** for all three kernels, and
  `override_runtime_arguments` patches the right indices on the right cores.
* **Tail block when `Wt % 4 ≠ 0`** is contained: stale slots are computed on but never written to
  DRAM, and tile-level ops do not cross tiles.
* **DST budget:** `fp32_dest_acc_en = true` → 4 fp32 DST tiles; `block_size = 4` uses indices
  0..3, exactly at the limit.
* **Autograd wiring:** all four inputs get grads, `add_grad` accumulates
  (`autograd/tensor.cpp:35-63`), every tensor is captured by value/moved into the lambda, and the
  dropout backward re-applies the forward's saved seed and scaler.
* **Zero-padding of the last width tile is benign:** `sigmoid(0)=0.5`, `silu(0)=0`, so both output
  gradients are 0 in the pad region.

### BUG 7 — `ops::swiglu`'s `flatten_leading` uses a metadata-only view (CONFIRMED, high; in the autograd caller)

**File:** `tt-train/sources/ttml/ops/swiglu_op.cpp:28-32`.

```cpp
// Zero-copy flatten of all dims except the last into a single leading dim: [B,N,S,D] -> [B*N*S, D]
ttnn::Tensor flatten_leading(const ttnn::Tensor& t) {
    const auto vol = t.logical_volume() / static_cast<uint64_t>(t.logical_shape()[-1]);
    return t.reshape(ttnn::Shape({static_cast<uint32_t>(vol), t.logical_shape()[-1]}));
}
```

`Tensor::reshape` is **not** `ttnn::reshape`. It is a pure metadata reinterpret:

```cpp
// ttnn/core/tensor/tensor.cpp:402 (verified)
Tensor Tensor::reshape(const tt::tt_metal::Shape& new_shape) const { return tt::tt_metal::view(*this, new_shape); }
```

and for a TILE-layout interleaved tensor `view_device` takes the branch at
`ttnn/core/tensor/tensor_ops.cpp:398-411`, which re-wraps the **same buffer address** with a new
`TensorSpec` and performs **no physical-volume check** (verified by reading the whole function).
Folding `B·N·S` into one dim is only layout-preserving when `S % TILE_HEIGHT == 0` or `B·N == 1`;
otherwise each batch carries its own intra-tile row padding, which the flat view reinterprets as
real data.

**Sibling contract evidence:** the equivalent code in `ops/linear_op.cpp:28-33` uses
`ttnn::reshape(...)` — the real op, which relayouts when needed.

**Exact triggering input:** `ops::swiglu(x, w1, w2, w3)` with `x` of shape `{2, 1, 48, 64}`,
`hidden_dim = 64`, BFLOAT16/TILE/DRAM-interleaved.

* `dL_dlinear1` is `[2,1,48,64]`, padded `[2,1,64,64]` → 4 tile-rows in DRAM order
  `(n0,ht0) (n0,ht1) (n1,ht0) (n1,ht1)`.
* `flatten_leading` → `vol = 96` → view `[96,64]`, padded `[96,64]` → **3** tile-rows, i.e. only
  the first 3 of the 4 buffer tile-rows.
* Resulting row map: view rows 0-47 = batch 0 rows 0-47 (correct); **view rows 48-63 = batch 0's
  16 zero pad rows** (should be batch 1 rows 0-15); view rows 64-95 = batch 1 rows 0-31 (should be
  batch 1 rows 16-47); **batch 1 rows 32-47 are dropped entirely**.

**Wrong value produced:** `dL_dW1` (`:176`), `dL_dW2` (`:152`) and `dL_dW3` (`:182`) are
reductions over that mis-mapped row set — they include 16 all-zero rows and omit 16 real rows per
extra batch element. Shapes still line up (`[H,N]@[N,D] → [H,D]`), so `add_grad`'s shape check
passes and **no error is raised**; the weight gradients are silently wrong. `dL/dx` is unaffected
(it never flattens). With `B = 8, S = 48`, 7 of 8 batch elements are mis-attributed.

**Reachability:** every shipped model config uses `max_sequence_length ∈ {128, 256, 1024, 2048}`
(all multiples of 32), so this is **latent in production today**. But nothing in `ops::swiglu`
(which only checks `rank() == 4`, `:70-91`) rejects the bad shape, and every shape in
`swiglu_op_test.cpp` either has `S % 32 == 0` or `B·N == 1` — `{1,1,48,64}` is the only
non-multiple-of-32 height and it has `B·N = 1` — so the test suite cannot catch it.

### Test gaps — `swiglu_elemwise_bw`

* The **in-place path used by both production callers is never directly validated**: the only
  direct kernel-vs-reference comparison calls the op with no preallocated outputs
  (`swiglu_op_test.cpp:314`).
* **`B·N > 1` with `S % 32 ≠ 0` is never tested** — exactly the BUG 7 configuration.
* The uneven core split (`core_group_2`) is never exercised in backward: `total_rows` values are
  1, 2, 4, 8, 12, 32, 256 — all ≤ grid size or an exact multiple of 64.
* Only BFLOAT16 / TILE / interleaved DRAM; no negative test asserts that the validation rejects
  anything.
* No gradient-accumulation test (e.g. weight tying `w1 == w3`), no dropout-enabled backward test,
  and no `TTML_SWIGLU_FORCE_COMPOSITE` A/B against `swiglu_composite` — which would be the
  cheapest way to catch BUG 7.
* Tolerance is a single whole-tensor relative-L2 at 1e-2 (`:318`), so a systematically wrong
  minority of tiles (one tail block, one core group) contributes little to the global norm.
  There is no element-wise `allclose`, no max-abs-error, and no NaN/Inf check on backward.

---

## 4. `silu_bw`

### Math and kernel: no issues found

With `s = sigmoid(x)`, the kernel stages
`s` → `1 − s` → `x(1−s) + 1` → `s(1 + x(1−s))` → `× dL_dout`
(`kernels/compute/silu_bw_kernel.cpp:37-137`), and
`s·(1 + x(1−s)) = s + x·s·(1−s) = silu'(x)`. Verified:

* Non-commutative operand order is right (`RSUB` is `parameter − val`, `ADD` is `val + parameter`,
  confirmed in `ckernel_sfpu_binop_with_unary.h:34-49`); the incoming gradient is multiplied in
  exactly once; no extra/missing `+1`; no sign error.
* **DST-reuse hazard cleared:** every stage writes into a freshly acquired DST without zeroing it,
  which is safe because the ELWMUL MOP hardcodes `acc_to_dest = 0` regardless of `mul_init`'s
  `acc_to_dest = true` default (`llk_math_eltwise_binary.h:123-125`).
* **CB ledger balances** — all seven CBs are 8 pages, 4 pushed and 4 popped per iteration, and the
  reader's split barrier is correct (the `UseBarrier=false` read for `c_0` is covered by the
  barrier inside the `c_1` read, which is issued after both read batches).
* **Compile-time / runtime arg indices agree exactly**; `override_runtime_arguments` patches the
  right indices.
* **Per-core partitioning:** `{i / num_cores_y, i % num_cores_y}` matches
  `split_work_to_cores(..., row_wise=false)`'s column-major fill; no core gets zero work.
* **Tail block garbage is contained** (computed on, never written to DRAM; elementwise ops do not
  cross tiles).
* **Autograd wiring:** `unary_ops.cpp:59-72` passes the arguments in the op's order (note this is
  the *opposite* of the composite `ttnn::silu_bw(grad, input)`, and the call site gets both right),
  accumulates via `add_grad`, and captures `tensor`/`out` by value.
* All seven CBs share one data format, so the missing explicit `reconfig_data_format` cannot bite
  (and `copy_tile_init` explicitly does not reconfigure unpacker dtypes — `tile_move_copy.h:22-23`).

### BUG 8 — no shape agreement check between `input` and `dL_dout` (CONFIRMED, medium)

`validate_on_program_cache_miss` checks each tensor **in isolation** and never compares them
(`silu_bw_device_operation.cpp:52-56`), while the program factory derives **all** geometry from
`input` alone (`silu_bw_program_factory.cpp:111-114`) and the reader then walks `dL_dout` with
`input`'s tile indices (`reader_silu_bw_interleaved_start_id.cpp:45-51`).

**Trigger:** `ttml::metal::silu_bw(input=[1,1,32,4096], dL_dout=[1,1,32,32])`, both
bf16/TILE/DRAM/interleaved. Every `TT_FATAL` passes. `Wt = 128`, so the reader issues
`noc_async_read_page(0..127)` against a buffer that holds exactly **1** page; pages
≥ `num_dram_banks` resolve past the allocation into whatever else occupies that DRAM region.

**Wrong value:** the returned `[1,1,32,4096]` gradient is correct only in tile 0; tiles 1..127 are
`foreign_dram_bytes × silu'(x)`. No exception, no assert.

**This is an omission, not a design choice:** the structurally identical sibling validates exactly
this, on both logical and padded shapes (`swiglu_elemwise_bw_device_operation.cpp:51-65`).

### BUG 9 — `preallocated_da` shape is never validated (CONFIRMED, medium)

The output spec is taken verbatim from the preallocated tensor
(`silu_bw_device_operation.cpp:64-71, 80-81`) while the writer's page indices come from `input`'s
geometry (`writer_silu_bw_interleaved_start_id.cpp:36-40`).

**Trigger:** `silu_bw(input=[1,1,4096,4096], dL_dout=[1,1,4096,4096], preallocated_output=[1,1,32,32])`.
All `TT_FATAL`s pass. `Wt = 128, Ht = 128, total_rows = 128` ⇒ the writers collectively
`noc_async_write_page` to page ids `0 … 16383` on a **1-page** buffer: ~32 MB of writes past the
end of a 2 KB allocation, overwriting unrelated tensors.

Currently unreachable from tt-train itself (the only caller, `unary_ops.cpp:64`, passes no
preallocated tensor, and the nanobind binding exposes only `ttml::ops::silu`), so this is a
live-but-unexercised public-API bug.

### BUG 10 — the backward assertions in `silu_op_test.cpp` are arithmetically vacuous (CONFIRMED, medium — test integrity)

`CompareKernelVsReference` drives backward through `mse_loss(result, zeros)`, and `mse_loss` uses
`ReduceType::MEAN` (`ops/losses.cpp:24-34`, verified), so `dL/dout = 2·silu(x)/N` and
`dL/dx = 2·silu(x)·silu'(x)/N`. With `x ~ U(−2,2)`: `|silu(x)| ≤ 1.76`, `|silu'(x)| ≤ 1.1`, so
`max|dL/dx| ≤ 3.9/N`. The assertion is

```cpp
// silu_op_test.cpp:126
EXPECT_TRUE(xt::allclose(input_grad_kernel, input_grad_reference, 1.0e-3F, 3e-2F));
```

i.e. `|a−b| ≤ 3e-2 + 1e-3·|b|`. **For every shape with `N > 130` the entire gradient tensor is
smaller in absolute value than `atol`, so the check passes for any output — including all zeros
or a completely wrong formula.** Affected: `Remainder0` (N=128, borderline), `Remainder1` (160),
`Remainder2` (192), `Remainder3` (224), `Large` (32768), `VeryLarge` (1048576), `NanoLlama`
(65536), `MultiBatch` (98304), `SmallModel_Unaligned` (6400). Only `SiLU_Compare_Small` (N=8,
max grad ≈ 0.49) is non-vacuous. The same defect affects `unary_ops_test.cpp:201`.

`allclose_strict` is computed at `:84` and **never asserted**; only `allclose_loose` (the same
vacuous 3e-2) is checked at `:322-323`. The only assertion with teeth is
`EXPECT_LT(kernel_mean_rmse, 1e-5f)` (`:335`), but the signal RMS for `{2,1,64,512}` is itself
≈ 9e-6, so it catches gross errors while tolerating ~100% relative error.

**Contrast:** `swiglu_op_test.cpp` validates with a scale-invariant **relative L2** error
(`:136, :319-325`), which does not have this problem. The fix is to do the same here, or to use
a `sum` loss so the gradients are O(1).

### Other test gaps — `silu_bw`

* `num_rows_per_core > 1` is never exercised — every test's `total_rows = NC·Ht` is ≤ 16, so on
  any ≥ 7×8 grid the outer loop `for (row = 0; row < num_rows_per_core; ++row)` never iterates
  twice. Add e.g. `{1,1,4096,64}` (`total_rows = 128`).
* `core_group_2` (uneven split) is never non-empty, so the second compute kernel is never compiled.
* The tail block (`Wt % 4 ≠ 0`) is never combined with multi-row/multi-core (`Remainder1/2/3` are
  all `{1,1,1,X}`).
* No negative tests for the FLOAT32 / ROW_MAJOR / sharded / rank-4 rejections.
* No grad-accumulation test; no program-cache reuse test.
* Input range is always `U(−2,2)` — the saturation regime (where `1 − s` underflows to exactly 0
  in bf16 and the `x·(1−s)` term must still round correctly) is untested.

---

## 5. `profiler_no_op`

A profiler-marker op. The only production call site is
`core/tt_profiler.cpp:57-60`, which passes a `[1,1,1,1]` ROW_MAJOR dummy tensor and **discards the
result** (`[[maybe_unused]] auto _ = ttml::metal::profiler_no_op(fake_tensor, noop_identifier);`).
That context matters for every finding below.

### BUG 11 — the reader never reads its input (CONFIRMED, low impact)

```cpp
// kernels/dataflow/reader_profiler_no_op_interleaved_id.cpp:28-34
for (uint32_t i = 0; i < num_rows_to_process; ++i) {
    for (uint32_t j = 0; j < Wt; j += block_size) {
        for (uint32_t b = 0; b < block_size; ++b) {
            generate_tile_with_bfloat16_value(cb_dataflow_idx, j);
        }
    }
}
```

`generate_tile_with_bfloat16_value(cb_id, uint16_t bf16_value)`
(`metal/common/dataflow_utils.hpp:180-185`) treats its second argument as a **bf16 bit pattern**,
but `j` is the tile-column block offset. `input_address` (`:16`), `start_row` (`:18`),
`tile_bytes` (`:26`) and the host-side `TensorAccessorArgs(input_buffer)` are all present and all
dead — the `TensorAccessor` + `read_full_row_tiles(...)` that the sibling softmax reader has were
removed.

**Behaviour:** for any call, the returned tensor — spec'd as the input's shape/dtype in TILE
layout (`profiler_no_op_device_operation.cpp:66-70`) — contains constants, not the input. For the
test's `(2,1,91,187)`, `Wt = 6 → block_size = 3 → j ∈ {0,3}`: tile-columns 0-2 are bf16 `0x0000`
(0.0) and columns 3-5 are bf16 `0x0003` (subnormal ≈ 2.75e-40).

**Assessment.** This cannot corrupt training: the only caller discards the result and passes a 1×1
dummy. The op is best understood as a synthetic *write-only* workload, and the missing DRAM read is
consistent with its ROW_MAJOR input requirement (a tiled read of a ROW_MAJOR buffer would be wrong
anyway). What is genuinely defective is that (a) using the loop variable `j` as a fill *value* is
plainly a slip rather than a deliberate constant, and (b) nothing in `profiler_no_op.hpp` documents
that the returned tensor is meaningless — the test even asserts the opposite in a comment
("ProfilerNoOp does not change the input"). Ranked low because impact today is nil.

### Lower-severity `profiler_no_op` findings

* **Input must be ROW_MAJOR** (`profiler_no_op_device_operation.cpp:51`) — a copy-paste from
  `cross_entropy_fw_device_operation.cpp:52-53`, where `ROW_MAJOR` belongs to the uint32 *target*
  tensor, not the bf16 input. Across all 24 sibling ops, `ROW_MAJOR` is required only for
  index/metadata tensors. Both existing call sites work around it by passing ROW_MAJOR explicitly.
  The op is also self-inconsistent: input must be ROW_MAJOR while the output is always TILE.
* **DRAM-only is enforced in `create()` rather than `validate`**
  (`profiler_no_op_program_factory.cpp:135-144`), so it is skipped on a cache hit, and the hash
  omits memory config (`device_operation.cpp:92-93`). Calling once with a DRAM tensor and again
  with an L1-interleaved tensor of the same dtype/shape/identifier is a cache hit whose
  DRAM-configured accessor then resolves an L1 address through DRAM banking. House idiom puts this
  check in `validate` (`layernorm_fw`, `layernorm_bw`, `moe_group`, `k_split_gram_matmul`).
* **`preallocated_output`'s shape is never validated** and never hashed, while all work sizing
  comes from the *input* — e.g. `input=(1,1,64,64)` with `preallocated_output=(1,1,32,32)` gives 3
  pages (6 KB) of out-of-bounds DRAM writes. Unreachable from the public API (`profiler_no_op.hpp`
  exposes no preallocated parameter); reachable only via `ttnn::prim::ttml_profiler_no_op`.

### Verified correct in `profiler_no_op`

* **The program-cache override is right** — `create()` and `override_runtime_arguments` use the
  identical core expression and patch buffer-address index 0 for both kernels; the non-patched
  `num_rows_per_core`/`start_row` are pure functions of the logical shape, which *is* hashed.
* **Validation does run on cache hits** — `ttnn/api/ttnn/device_operation.hpp:262-267` falls back
  to `validate_on_program_cache_miss` when `validate_on_program_cache_hit` is absent. (This also
  applies to the other ops in this report.)
* **CB ledger balances and output coverage is complete.** `get_block_size(Wt, 4)` only ever
  returns a divisor of `Wt`, so every block is full; writer tile ids `r*Wt + c` cover
  `[0, NC·Ht·Wt)` exactly, matching the output's page count. Non-tile-multiple sizes are fine —
  the test's `(2,1,91,187)` gives `Ht=3, Wt=6`, matching padded `(2,1,96,192)`.
* **Putting `identifier` in the program hash is required, not a bug** — on a cache hit the
  profiler's fast path does not re-serialise op attributes
  (`ttnn/api/tools/profiler/op_profiler_serialize.hpp:377-380`), so without it every marker would
  report the first identifier. The cost is one JIT compile and one permanent cache entry per
  distinct identifier, which for `nano_gpt/main.cpp:896` (`iteration_{}`) is one per training step.

### Test gaps — `profiler_no_op`

`tests/ops/profiler_no_op_test.cpp` is a single 16-line test that never inspects `result`. No
output verification, no second invocation, no `preallocated_output` coverage, no memory-config
coverage, no negative tests, and neither the remainder-core path nor the full-grid path is reached
(`total_rows = 6`).

---

## 6. `frobenius_normalize`

Forward-only; there is no backward. `grep -rni frobenius` finds **no production caller** — only the
op, `tests/ops/frobenius_normalize_test.cpp`, `tests/benchmark/frobenius_normalize_benchmark.cpp`
and `metal/operations.hpp`. In particular `optimizers/muon_composite.cpp` still calls the composite
`ops::newtonschulz5`, so everything below is latent until this op is adopted.

Structure: 4 phases — (1) square+accumulate all local tiles into one fp32 DST tile;
(2) `sfpu_reduce` to a scalar, written as a 4-byte `noc_inline_dw_write` into the origin core's
`cb_recv` at `core_index*4`; (3) origin reduces the whole tile, `sqrt` + `eps` + `recip`;
(4) the reciprocal is multicast to all cores and every tile is scaled.

### BUG 12 — the reduction covers the whole tensor, not the last two dims (CONFIRMED, medium)

```cpp
// frobenius_normalize_program_factory.cpp:62
uint32_t total_tiles = input.physical_volume() / tt::constants::TILE_HW;
```

`total_tiles` is every tile in the tensor, including all leading `(N, C)` dims, so the all-to-origin
reduction produces **one** scalar for the entire tensor and every core scales by that one
reciprocal (`kernels/compute/frobenius_normalize_compute.cpp:147, 161`).

Both in-tree statements of intent reduce **per-matrix over `{-2,-1}`** (verified by reading both):

```cpp
// tests/benchmark/frobenius_normalize_benchmark.cpp:36-38 — the reference it is benchmarked against
const auto sum_squares = ttnn::sum(squares, ttsl::SmallVector<int>{-2, -1}, true);
```
```cpp
// sources/ttml/ops/newton_schulz_op.cpp:18-19 — the composite this op would replace
ttnn::Tensor sum_squares = ttnn::sum(squares, ttsl::SmallVector<int>{-2, -1}, true, ...);
```

`validate_on_program_cache_miss` (`frobenius_normalize_device_operation.cpp:14-52`) checks
storage/layout/dtype/memory-layout only — **nothing rejects `N*C > 1`**, and
`frobenius_normalize.hpp:11` carries no doc comment.

**Trigger and wrong value:** input `[2, 1, 32, 32]` BF16/TILE/DRAM with `X[0] ≡ 1.0`, `X[1] ≡ 2.0`,
`eps = 1e-7`.
* Per-matrix (both references): `‖X[0]‖ = 32 → out[0] = 0.031250`; `‖X[1]‖ = 64 → out[1] = 0.031250`.
* This op: `S = 1024·1 + 1024·4 = 5120`, `sqrt(S) = 71.5542` → `out[0] = 0.013975`
  (**2.236× too small**), `out[1] = 0.027951` (**1.118× too small**).

All six test shapes are `{1,1,H,W}`, where whole-tensor and per-matrix coincide, so the divergence
is invisible today — and note the test's own reference (`xt::sum(squares)()`,
`frobenius_normalize_test.cpp:23`) reduces over *all* dims, matching the kernel rather than the
`{-2,-1}` semantics its two consumers use. **The test cannot detect this by construction.**

### BUG 13 — `cb_norm` has two producers and two consumers on the origin core (CONFIRMED, medium; timing-dependent)

On the origin, `cb_norm` (`c_4`) is pushed by the *compute* kernel (Phase 3) and by the *reader*,
and popped by the *reader* and by the *compute* kernel (Phase 4):

```cpp
pack_and_push(0, cb_norm);                          // compute PRODUCER #1  (compute:137)
cb_wait_front(cb_norm, 1); ... cb_pop_front(cb_norm, 1);   // reader CONSUMER #1 (reader:119,123)
generate_tile_with_uint32_value(cb_norm, norm_val); // reader PRODUCER #2  (reader:144)
cb_wait_front(cb_norm, 1); ... cb_pop_front(cb_norm, 1);   // compute CONSUMER #2 (compute:146,148)
```

tt-metal states this is illegal (`tt_metal/hw/inc/api/compute/cb_api.h:63-67, 117-121`: *"Per
circular buffer index, only have one thread pop tiles"*).

The concrete mechanism is that the two consumers use **different** acked counters. The compute
side's `cb_wait_front` uses a thread-private counter (`llk_io_unpack.h:76-80`), so the origin's
Phase-4 wait is satisfied **by its own Phase-3 push** before the reader ever sees the tile. The
dataflow side, by contrast, **snapshots the shared L1 acked counter once, before its poll loop**
(verified in `tt_metal/hw/inc/api/dataflow/dataflow_api.h`):

```cpp
void cb_wait_front(int32_t operand, int32_t num_pages) {
    uint32_t pages_acked = get_cb_tiles_acked_ptr(operand)[0];   // snapshot, taken ONCE
    ...
    do { pages_received = ((uint16_t)reg_read(pages_received_ptr)) - pages_acked; } while (pages_received < num_pages);
}
```

If the origin's UNPACK thread reaches `compute:148`'s `cb_pop_front` (writing `acked = 1` to L1)
**before** the origin's NCRISC executes `reader:119`, the reader snapshots `pages_acked = 1` and
then waits for `received >= 2`, which never happens — the compute pushes `cb_norm` exactly once.
The reader hangs at `reader:119`, never runs Pass 2, and the compute then hangs at `compute:157`.
**Whole-program deadlock on the origin core, shape-independent.**

**Honest caveat:** the window is narrow — the NCRISC has been spinning since
`cb_push_back(cb_recv, 1)` (`reader:99`) while the TRISC still has to do a full tile reduce +
`sqrt`/`add`/`recip`/pack — which is why the tests pass. This is a proven contract violation with
a proven deadlock mechanism, but it has not been observed and confirming it would need hardware.
Fix direction: give the reader-generated broadcast tile a **separate CB index** so each CB has one
producer and one consumer. (Note also that on the "good" path the origin's compute reads the norm
from its *own* Phase-3 tile rather than the reader-regenerated one; the value at word 0 is the
same, so the result is correct by coincidence.)

### BUG 14 — the sum includes tile padding, with no mask and no alignment validation (CONFIRMED, low-medium)

`physical_volume()` is the padded volume, the reader reads whole tiles and never zeroes anything
(`reader_frobenius_normalize.cpp:70-73`), and the compute squares/accumulates the full 32×32 tile
with no mask (`compute:69-81`). There is no `mask_w`, no `pad_last_tile_with_zeroes`, no
`generate_mask_tile` — even though `metal/common/dataflow_utils.hpp:483-496` provides
`pad_last_tile_with_zeroes` for exactly this, and sibling reduction ops do use it
(`cross_entropy_bw_program_factory.cpp:162`, `reader_silu_bw_interleaved_start_id.cpp:23`).
`validate_on_program_cache_miss` does not require `H % 32 == 0 || W % 32 == 0`.

**Scope of the defect (stated precisely).** If the input's tile padding is bit-exact **zero**, the
result is *correct* — zeros contribute nothing to `Σx²`. So this is not a wrong answer for
well-formed inputs; it is an **unchecked invariant**. It becomes a wrong answer as soon as the
input's pad region is non-zero, e.g. a bias-shaped `[1,1,1,64]` (padded `[1,1,32,64]`, 2048
physical vs 64 logical elements) produced by a device op rather than by `core::from_xtensor`
(which zero-pads). With logical data `≡ 1.0` and pad rows also `1.0`, `S_kernel = 2048` vs
`S_true = 64` → every output element is `sqrt(32) = 5.657×` too small.

### BUG 15 — `compute_program_hash` omits the memory config, so a cache hit bypasses the DRAM assert (CONFIRMED, low-medium)

```cpp
// frobenius_normalize_device_operation.cpp:79-80
return tt::tt_metal::operation::hash_operation<FrobeniusNormalizeDeviceOperation>(
    input_tensor.dtype(), input_tensor.logical_shape());
```

The reader/writer bake buffer-type-dependent `TensorAccessorArgs` into compile-time args
(`program_factory.cpp:142, 148`) and `create()` asserts DRAM (`:114-121`) — but `create()` and
`validate_on_program_cache_miss` only run on a cache **miss**. `compute_output_specs` propagates
the input's memory config (`:63`), so an L1 input yields an L1 output.

**Trigger:** with the program cache enabled (the benchmark does `device->enable_program_cache()`),
call `frobenius_normalize(t_dram)` with `[1,1,32,32]` BF16/TILE/DRAM, then the same logical
shape/dtype with `MemoryConfig{INTERLEAVED, BufferType::L1}`. Identical hash → cache hit → no
`TT_FATAL("Input buffer must be in DRAM")`, and `override_runtime_arguments` writes the L1 address
into a DRAM-configured `TensorAccessor`.

This is the same class as BUG 4 (`variable_matmul`) and the `silu_bw` / `swiglu_elemwise_bw` /
`profiler_no_op` hashes — see **Cross-cutting** below.

### Verified correct in `frobenius_normalize`

* **Formula and epsilon placement:** `1/(sqrt(Σx²) + ε)` (`compute:125-134`), matching both
  references. **No spurious 1/N** — `PoolType::SUM`, not `AVG`. The host passes
  `std::bit_cast<uint32_t>(args.epsilon)` (`:226`), which is the encoding `add_unary_tile` expects.
* **COL-then-ROW `sfpu_reduce` really produces the grand tile sum at element (0,0):** `REDUCE_COL`
  stores per-column sums into tile row 0 (`ckernel_sfpu_reduce.h:317`), then `REDUCE_ROW` writes
  each row's 32-column sum into column 0 (`:682-691`). Rows 1-31 keep garbage, but only word 0 is
  ever read, so a `sqrt`/`recip` of garbage elsewhere in the tile is harmless.
* **FP32 accumulation is genuinely fp32 end-to-end** — `fp32_dest_acc_en = true`, HiFi4, all
  intermediates `Float32`, `unpack_to_dest` set on exactly the fp32 CBs that are unpacked, and
  `pack_and_push` uses the *unconditional* 1-arg `pack_reconfig_data_format`, so the accumulator is
  not truncated to bf16 on the way to `c_1`.
* **CB ledger balances in every branch including the tail block.** The reader pushes
  `ceil(n/bs)·bs` tiles per pass; compute consumes `n` and then `drain_padding_tiles()`
  (`compute:38-44`) pops exactly `(bs − n % bs) % bs`. Crucially the drained tail tiles are
  **never squared or accumulated**, so the stale L1 in those slots does not enter the sum.
* **The cross-core global reduction is implemented and correctly sized** — 4-byte
  `noc_inline_dw_write` per core into 1024 fp32 slots, semaphore counted to `num_cores − 1`, and
  `mcast_num_dests = bb.size()` **includes self**, which is what
  `noc_async_write_multicast_loopback_src` requires. `noc_async_write_barrier()` sits between the
  data multicast and the semaphore multicast, so receivers cannot see the flag before the payload.
* **All CBs, including `cb_recv`, are created on `all_cores`** (`program_factory.cpp:78-87`), so
  every core has an identical L1 layout and the origin's `cb_recv`/`cb_norm` base addresses are
  valid on every remote core. (I checked this specifically — a CB created only on the origin would
  have made the cross-core address arithmetic wrong.)
* **`epsilon` is correctly omitted from the hash** because it is a runtime arg that
  `override_runtime_arguments` rewrites on every cache hit (`:226`, `:277`).
* **DST budget** exactly at the limit (4 fp32 tiles half-sync, `block_size ≤ 4`); `tile_regs_*`
  pairing is 1:1 in all four phases; the single-core path (`num_active_cores == 1`) is handled by
  the `else` branch at `reader:135-136`.
* **Zero tensor** is safe with the default eps: `1/(0+1e-7) = 1e7`, `0·1e7 = 0`, no NaN.
* **Explicitly checked and NOT bugs:** kernels are created on empty `CoreRangeSet`s in common cases
  (`non_origin_cores` when `num_cores == 1`); neither `CreateKernel` nor `Program::add_kernel`
  rejects an empty set, so this costs a wasted compile, not a crash. `block_size` may exceed
  `tiles_per_core_g2` (it is derived from group 1) but `drain_padding_tiles` absorbs it correctly.

### Test gaps — `frobenius_normalize`

1. **No batch / leading dims > 1** — BUG 12 is completely untested, and the test's own reference
   matches the kernel's whole-tensor semantics rather than the `{-2,-1}` semantics its consumers
   use. Highest-value gap.
2. **No non-tile-multiple shapes** (`{1,1,48,80}`, `{1,1,1,64}`, `{1,1,33,33}`). And because
   `core::from_xtensor` zero-pads, adding one would only catch BUG 14 if the input were built
   **on device** (e.g. `ttnn::empty` + partial fill) so the pad region is not guaranteed zero.
3. **No core-partitioning boundaries** — nothing forces `total_tiles % num_cores != 0` in an
   interesting way, nothing has `total_tiles < num_cores` (single-core path), and all six cases
   give `block_size` 1 or 4 (never 2 or 3).
4. **No large magnitudes** — data is only `U(−1,1)`; nothing tests `Σx²` overflowing fp32 to `Inf`
   (→ `recip(Inf) = 0` → all-zero output).
5. **`eps = 0` on a zero tensor** is untested (`recip(0) = Inf`, `0·Inf = NaN`).
6. **`preallocated_output` is never exercised** from the test or the public wrapper
   (`frobenius_normalize.cpp:12` always passes `nullopt`). Its aliasing case
   (`preallocated_output == input`) is unvalidated — and note the op **re-reads the input in
   Pass 2** after the writer may have begun overwriting it, so in-place would be incorrect and
   there is no `TT_FATAL` forbidding it.
7. **No program-cache reuse test** across differing `epsilon` or memory config (BUG 15).
8. **Tolerance is vacuous at scale** — `rtol = atol = 1e-2` on `ProductionSize` outputs of
   magnitude `~1/sqrt(1.15e7) ≈ 3e-4` means the assertion is effectively "the output is small".
   A relative-error or PCC metric would be far more sensitive.

---

## 7. `k_split_gram_matmul` — additional kernel-level findings

Two independent auditors reconstructed the sub-block protocol separately and converged on BUG 1
above; a second kernel-focused pass found two further defects **in the same regime**
(`num_m_blocks > 1`, i.e. `Mpc > M_block`, i.e. `M ≳ 4160`). Taken together:

> **The multi-sub-block path of `k_split_gram_matmul` is broken in at least three independent ways,
> and no test value-checks it.**

### BUG 16 — reduce-partial destination address is the sender's frozen CB base (CONFIRMED, high; needs `Mpc % M_block ≠ 0`)

```cpp
// kernels/mcast_receiver_writer.cpp:89  (and the same at mcast_sender.cpp:223)
const uint32_t partner_reduce_addr = get_write_ptr(reduce_cb);   // reduce_cb == c_5
uint64_t partner_noc_addr = get_noc_addr(partner_noc_x, partner_noc_y, partner_reduce_addr);
```

`cb_interface[]` is **per-RISC**, and `fifo_wr_ptr` only moves on `cb_push_back`. The REDUCE_SEND
core's DM RISC only ever does `cb_wait_front` / `cb_pop_front` on `c_5`, so
`get_write_ptr(c_5)` there is **always the CB base**. The receiver's DM RISC, by contrast, advances
its own `c_5` write pointer by `block_tiles` per pass. The two agree only when the receiver's push
is exactly one full capacity — i.e. only when `block_tiles == c5_tiles = M_block · N_block`, i.e.
only when `Mpc % M_block == 0`.

The underlying rule is stricter than it looks. `cb_push_back` wraps **only on exact equality**
(verified at `tt_metal/hw/inc/api/dataflow/dataflow_api.h:216-222`):

```cpp
    // this will basically reset fifo_wr_ptr to fifo_addr -- no other wrap is legal
    // producer always writes into contiguous memory, it cannot wrap
    ASSERT(get_local_cb_interface(operand).fifo_wr_ptr <= get_local_cb_interface(operand).fifo_limit);
    if (get_local_cb_interface(operand).fifo_wr_ptr == get_local_cb_interface(operand).fifo_limit) { ... }
```

So **any CB whose capacity is not an integer multiple of its push granularity walks past
`fifo_limit`.** In this op that is `c_5` and `c_2` (capacity `M_block·N_block`, pushed
`current_M_block · current_N`), `c_6` (capacity `M_block`, pushed `current_N` per row), and in
`Full` mode `c_4`/`c_7` (capacity `M_block`, pushed `current_M_block`). `find_max_mb`
(`program_factory.cpp:76-104`) has **no divisibility constraint** — it just returns the largest
`mb` that fits L1.

**Triggering input:** `X = [1, 1, 6720, 256]` → `M_tiles = 210`, `grid_dim = 10`, `Mpc = 21`,
`K_tiles = 8`, `K_half = 4`; the host picks `kb = 4, M_block = 12`, so passes have
`block_tiles = 144, 108, 108, 81` against `c5_tiles = 144`.

**Behaviour:** `c_6` fails first — pass `(0,1)` has `current_N = 9` on a 12-page CB, so after two
row pushes `fifo_wr_ptr = 18 > fifo_limit = 12`; the writer reads output rows from outside the CB,
and the `ASSERT` fires under watcher. For `c_5`, on pass `(1,0)` the compute reads at
`fifo_rd_ptr = 108` while the partner is still writing at page 0, so the stale pass-`(0,1)` partial
is added instead of the correct one.

Note `Mpc % M_block ≠ 0` implies `M_block < Mpc` implies `num_m_blocks ≥ 2`, so this configuration
is already wrong via BUG 1 — but fixing BUG 1 would not fix this.

### BUG 17 — the sender resets its model of the receivers' CB write pointers every pass; the receivers do not (CONFIRMED, high; needs odd `K_num_blocks`)

```cpp
// kernels/mcast_sender.cpp:103-109
for (uint32_t m_sub = 0; m_sub < num_m_blocks; m_sub++) {
    for (uint32_t n_sub = 0; n_sub < num_n_blocks; n_sub++) {
        const uint32_t row_base = ...;
        uint32_t lower_recv_offset = 0;     // <-- reset every pass
        uint32_t upper_recv_offset = 0;
```

The sender does not push into the receivers' CBs; it *models* each receiver's write pointer with a
byte offset that cycles `0, block_bytes, 0, …` (capacity is
`cb_size = input_cb_num_blocks · block_sz = 2 · block_sz`, `program_factory.cpp:74, 133-134`, so the
period is exactly 2) and multicasts to `recv_cb_base + offset`
(`mcast_sender.cpp:144, 184-186, 190, 206-208`).

The receivers' actual pointers advance monotonically via `cb_push_back` and are **never reset**
between passes (`mcast_receiver.cpp:45-56`, `mcast_receiver_writer.cpp:68-84`). Each parity gets
`K_num_blocks = K_half / K_block_tiles` blocks per pass, so at the end of a pass the receiver's
pointer sits at `(K_num_blocks mod 2) · block_bytes` while the sender restarts at `0`.

**If `K_num_blocks` is odd, the two desynchronise from pass 2 onward.** The sender writes into the
slot the receiver has already consumed, and the receiver's `cb_push_back` marks a slot that was
never written in this pass. The loopback senders corrupt their own L1 the same way: their own `c_0`
pointer also carries over, so `base_addr != recv_dst` and the loopback multicast overwrites the
other slot — possibly the block their own compute is still unpacking.

**Triggering input:** `K_tiles = 2` forces `K_half = 1`, and the host's
`for (kb = 1; kb <= min(K_half, 8); ++kb)` can only pick `kb = 1`, so `K_num_blocks = 1` (odd)
unconditionally. Combined with `num_m_blocks ≥ 2`: **`X = [1, 1, 8192, 64]` bf16** →
`Mpc = 26`, `M_block ≤ 15`, `num_m_blocks = num_n_blocks = 2`, `K_num_blocks = 1`. From pass `(0,1)`
onward every receiver's compute consumes stale K-block tiles → wrong `G` everywhere, plus a live
write/read race on the sender's own `c_0`. Any `K_half / kb` that is odd reproduces it (e.g.
`K_half = 6, kb = 2 → 3`).

### Additionally verified correct in the kernels

* **Matmul accumulation.** `tile_regs_acquire()` is *outside* the K loop
  (`compute_matmul.cpp:65-80`) and `matmul_block` is `DST += A·B`, so no partial is dropped.
  Cross-K-block accumulation uses packer L1 accumulate with `cb_reserve_back` before the loop and
  `cb_push_back` after, so the accumulate target address is stable across `kb`.
* **DST index ↔ pack index match.** `_llk_math_matmul_` writes DST tile `dst_index + ct_dim·t + rut`
  (row-major, stride `ct_dim`); the pack loop walks `dst = h·current_sw + w`.
* **Operand layout matches `matmul_block`'s addressing.** With `kt_dim = 1`, the LLK needs
  consecutive tiles for both operands; the dataflow lays out `c_0`/`c_1` K-outer/M-inner
  (`mcast_sender.cpp:122`, `helper_dram_reader.cpp:64`) and compute indexes
  `in0_index = k·M_block + ms`, `in1_index = k·N_block + ns`. Consistent.
* **The `kTransposeIn1 = true` contract is right for a Gram product** — `C = A·Bᵀ` at tile
  granularity, with `c_0` holding the grid-row block and `c_1` the grid-column block. No tile-index
  swap is needed here (unlike a true matrix transpose), and none is done.
* **The diagonal ↔ helper reduction is index-correct for all `(m_sub, n_sub)`**, which is exactly
  why that path correctly uses the *non*-transposing `REDUCE_SENDER`.
* **Multicast ordering and reset discipline.** Data multicast precedes the semaphore multicast with
  `noc_async_writes_flushed()` in between under `ARCH_BLACKHOLE`; receivers clear their own
  semaphore *before* signalling readiness, so a sender can never set VALID before the receiver's
  reset. No round-2 reset race in the row/column handshake itself.
* **Out-of-range helper reads are harmless** — `helper_dram_reader.cpp:63` can spill into the next
  grid row's X rows on the tail `n_sub`, but `matmul_blocks` only walks `ns < current_N`, so those
  tiles are never consumed.
* **Math config.** Max DST usage is `subblock_h × subblock_w = 4` — exactly the fp32/half-sync
  capacity. `compute_kernel_hw_startup<SrcOrder::Reverse>` is right for matmul, and
  `reconfig_data_format(in1_cb, in0_cb)` correctly uses reversed order for matmul while
  `reconfig_data_format(own_cb, recv_cb)` uses natural order for `add_tiles`.



## Cross-cutting observations

These are patterns rather than single bugs; each one produced at least two findings above.

**1. Program-hash under-specification is systemic across tt-train metal ops.** Every op in scope
defines a custom `compute_program_hash` that keys on `{dtype, shape}` (plus op-specific flags) and
omits `memory_config()` / buffer type — while the reader and writer bake `TensorAccessorArgs` into
kernel **compile-time** args, and those args encode the `IsDram` and `Sharded` bits plus
`aligned_page_size` (`tt_metal/impl/buffers/tensor_accessor_args.cpp:188-205`). Worse, *defining* a
custom hash opts the op out of the framework's collision-resolving canonical key
(`ttnn/api/ttnn/mesh_device_operation_adapter.hpp:1026-1027`), so the custom hash becomes the sole
cache key. Affects `variable_matmul` (BUG 4), `frobenius_normalize` (BUG 15), `profiler_no_op`,
`silu_bw` and `swiglu_elemwise_bw`. Two possible house fixes: add memory config to every hash, or
delete the custom hash wherever the default reflection hash (which includes the full `tensor_spec`)
would suffice — `minimal_matmul` takes the latter route.

**2. DRAM-only assertions live in `create()`, which is skipped on a cache hit.** `silu_bw`,
`frobenius_normalize` and `profiler_no_op` all assert `buffer_type() == DRAM` inside the program
factory rather than in `validate_on_program_cache_miss` (which *does* run on hits — verified at
`ttnn/api/ttnn/device_operation.hpp:262-267`). Combined with #1, an L1 tensor silently reaches a
DRAM-configured accessor instead of hitting a hard error. The house idiom elsewhere
(`layernorm_fw`, `layernorm_bw`, `moe_group`, `k_split_gram_matmul`) puts the check in `validate`.

**3. Cross-tensor shape validation is inconsistent between structurally identical siblings.**
`swiglu_elemwise_bw` validates that every input and every preallocated output matches the reference
logical *and* padded shape (`swiglu_elemwise_bw_device_operation.cpp:44-94`); the structurally
identical `silu_bw` validates none of it (BUGs 8 and 9). `frobenius_normalize` validates its
preallocated output's shape; `profiler_no_op` does not. A shared `check_shapes_match` helper would
close all four.

**4. Logical-vs-padded shape divergence between validation and the program factory.** In
`k_split_gram_matmul` this is a deterministic hang (BUG 2: validation floor-divides the logical
shape, the factory ceil-divides the padded one). `variable_matmul` has the same divergence
(`variable_matmul_device_operation.cpp:71-72` logical/floor vs `program_factory.cpp:114-115`
padded), currently harmless only because BUG 5 makes both branches vacuous — so **fixing BUG 5
without also switching to `padded_shape()` would introduce a new wrong-reject/wrong-accept.**
Suggested house rule: derive every tile count from `padded_shape()`, including in validation.

**5. Test tolerance methodology varies, and two ops chose one that cannot fail.**
`swiglu_op_test.cpp` validates with a scale-invariant **relative L2** error, which is robust.
`silu_op_test.cpp` (BUG 10) and `frobenius_normalize_test.cpp` (gap 9) use absolute tolerances that
exceed the magnitude of the quantity under test, so the assertions are satisfied by any output.
Any new op test should either normalise by the signal magnitude or scale the loss so gradients are
O(1).

**6. Single-tile / single-shape spot checks hide block-structure bugs.** `k_split_gram_matmul`'s
most severe defect (BUG 1) survived precisely because the one large shape that is value-checked
samples the one tile class that happens to be paired correctly. Reduction and blocked-matmul ops
need either a full-tensor comparison or a sweep over `(m_sub, n_sub)` classes.

**7. Fork drift from `minimal_matmul`.** `variable_matmul` forked on 2026-06-24 and has since
missed at least one upstream correctness fix (BUG 4b) and one defensive barrier (see Other
Potential Issues). A periodic diff of
`tt-train/.../variable_matmul/device/kernels/` against
`ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/kernels/` would be cheap insurance.

---

## Other Potential Issues (unproven — deliberately **not** headlined)

Everything in this section is either (a) demoted because an invariant makes it harmless today,
(b) real but requiring hardware to confirm, or (c) plausible but not closed from code. None of it
should be treated as a confirmed defect.

### Demoted after adjudication (looked like bugs, are not)

* **`TensorShape2D::logical_d1` used as a DRAM row stride** (`variable_matmul`,
  `matmul_dataflow_common.hpp:84, 92, 178, 232`). This *looks* like a classic logical-vs-padded
  stride bug, especially since `padded_d0`/`padded_d1` are stored and never read. It is not: every
  tile count is derived from `padded_shape()` (`program_factory.cpp:104-126`), and `padded_*` in
  that struct means "padded **to the core grid**", not "padded to tiles". Recorded so it is not
  re-reported.
* **Missing `reconfig_data_format` after switching op families** in the elementwise kernels. In
  this tt-metal revision `copy_tile_init` explicitly does *not* reconfigure unpacker dtypes
  (`tile_move_copy.h:22-23`) and the auto-reconfiguring `state_configure` path is compiled out
  unless `TT_METAL_COMPUTE_KERNEL_SENTINEL_ENABLED` is set (it is set only by one LLK test). But in
  `silu_bw`, `swiglu_elemwise_bw` and `profiler_no_op` **all CBs share a single data format**, so
  there is nothing to reconfigure. Not a bug in these ops — but it means the ops are relying on an
  invariant no assertion states.
* **`mul_init(..., acc_to_dest = true)` default.** The default is `true`, which reads like an
  accumulate-into-DST bug. It is documented as unused on WH/BH
  (`api/compute/eltwise_binary.h:166-168`), and the ELWMUL MOP hardcodes `acc_to_dest = 0`
  regardless (`llk_math_eltwise_binary.h:123-125`). Not a bug.
* **`CreateKernel` on an empty `CoreRangeSet`** (`frobenius_normalize` when `num_cores == 1`, and
  `non_origin_g1` whenever `total_tiles % num_cores == 1`). Neither `CreateKernel` nor
  `Program::add_kernel` rejects an empty set; this costs a wasted compile, not a crash.
* **`k_split_gram_matmul`: `pack_subblock_pernsb` transposes straight out of the FP32 `c_2`,
  apparently through the path the same file calls broken.** `transpose_tile(icb, …)` dispatches on
  the CB's dest format (verified at `api/compute/transpose.h:109-127`): a **Float32** CB takes the
  `unpack-to-dest` branch ending in `llk_math_transpose_dest<false, true>(idst)`, while a BF16 CB
  takes the unpacker-transpose branch. `REDUCE_SENDER_TRANSPOSE` calls it on `c_2`, which is FP32
  (`compute_matmul.cpp:113-124`) — yet `add_transpose_block` twenty lines below deliberately stages
  through the BF16 `c_7` with the comment "*transpose_dest() is buggy on Blackhole (PCC≈0.2)*"
  (`compute_matmul.cpp:172`). If that comment applied here, every off-diagonal output would be
  garbage. **Demoted** because the existing tests *do* value-check off-diagonal tiles that go
  through this exact path (`Square2048` at tile `(2,15)`, `kOffDiagAtol = 0.5`), which is evidence
  the `<false,true>` instantiation is fine and the comment refers to a different one. Settled by a
  single-core unit test comparing the FP32-CB `transpose_tile` against the c_7-staged BF16 route on
  Blackhole.
* **`k_split_gram_matmul`: unbarriered final `noc_semaphore_inc`** —
  `mcast_receiver_writer.cpp:97` and `mcast_sender.cpp:231` issue the reduce increment with no
  trailing `noc_async_atomic_barrier()`, while `mcast_receiver.cpp:76` has one. On the last
  `(m_sub, n_sub)` the increment is never flushed by kernel code; whether the firmware epilogue
  flushes outstanding atomics is arch/version-dependent. Cheap to fix regardless.
* **`KernelHandle compute_g2{}` defaults to 0, aliasing the first-created kernel**
  (`frobenius_normalize_program_factory.cpp:181`, and the same shape in `silu_bw`). The aliased
  runtime-arg table is fetched but never indexed, because any core reaching the `compute_g2` branch
  implies a non-empty `core_group_2`. A live footgun, not a live bug.

### Real but needing hardware to confirm

* **`compute_kernel_hw_startup` called after `init_sfpu`** — `swiglu_elemwise_bw_kernel.cpp:143-145`,
  `silu_bw_kernel.cpp:140-142`, `frobenius_normalize_compute.cpp:59-61`. All three carry an in-repo
  `TODO(#52395)`. The API doc says it must be the kernel's first Tensix call. Reading both bodies,
  the net register state ends up correct (startup runs last and programs identical formats, and no
  tile op has been issued yet), so I could not construct a failure. Settled by the resolution of
  tt-metal #52395.
* **`variable_matmul`: missing `noc.write_zeros_l1_barrier()` after the padding zero-fills**
  (`matmul_dataflow_common.hpp:105, 193`). Upstream has both this and the read barrier, *and had
  them at fork time*. On WH/BH `write_zeros_l1_barrier()` **is** `noc_async_read_barrier()`
  (`noc_zero_l1.inl:41`), so the omission is provably benign there. On Quasar the L1 zero borrows a
  command buffer that only the barrier restores, so the next NoC write would ship zeros — but I
  could not establish that this op is ever built for Quasar (its `transpose_b` path already trips a
  Quasar `LLK_ASSERT`). One-line, zero-cost restoration of the upstream idiom either way.
* **`frobenius_normalize`: the origin's `cb_recv` zero-fill is unsynchronised against remote partial
  writes** (`reader_frobenius_normalize.cpp:56-64`). Nothing orders the fill against a non-origin
  core's `noc_inline_dw_write`; a partial that landed first would be zeroed, making `Σ` too small.
  I could not prove it can happen — the fill is the origin's first instruction and is barriered,
  while a remote core must complete TRISC startup + a DRAM round trip + two phases first. Settled
  by adding a "recv buffer ready" semaphore, or by profiling both events across many launches.
* **`k_split_gram_matmul`: no back-pressure on the reduce channel.** `c_5` holds exactly one block
  and the REDUCE_SEND core has nothing telling it the partner consumed iteration *i* before it
  writes *i+1* (`mcast_receiver_writer.cpp:87-98`). If the sender gets a full `(m_sub, n_sub)`
  iteration ahead it would both overwrite an unconsumed partial and drive `reduce_sem` to 2, after
  which the receiver's exact-equality `noc_semaphore_wait(sem, 1)` never matches. Settled by a
  bounded-drift argument over the injector dependency graph, or by a watcher run with
  `num_m_blocks · num_n_blocks > 1`.
* **`k_split_gram_matmul`: loopback semaphore-value race** (`mcast_sender.cpp:164-167`). The sender
  multicasts the value *at* `receiver_sem_addr`, then does `wait(VALID); set(INVALID)`. The wait is
  satisfied immediately by the pre-existing `VALID`, so the local value is restored only by the
  in-flight loopback write landing *after* the `set(INVALID)`. If it landed first, the next block
  would multicast `INVALID` and every lower receiver would hang. Works today only because the NOC
  round trip is slower than two instructions.
* **`frobenius_normalize`: the multicast rectangle covers cores outside `all_cores`**
  (`program_factory.cpp:103-106` uses `all_cores.bounding_box()`). For a non-rectangular core set
  the mcast writes 4 bytes at `cb_norm`'s base and at the semaphore address on cores that run no
  kernel. `num_dests` matches the rectangle so there is no ack-count hang, and CB addresses sit
  below any L1 buffer, so I could not prove corruption. Settled by a watcher/NOC-sanitizer run on
  e.g. `[1,1,32,320]` (10 tiles).
* **`frobenius_normalize`: origin's `bcast_sem` may be left at 1** (`reader:131-141`) — unlike the
  repo's own `mcast_sender_signal_receivers_loopback` helper, there is no trailing
  `noc_async_atomic_barrier()`. Harmless within a launch; depends on semaphores being re-initialised
  on every program launch.

### Plausible but not closed from code

* **`k_split_gram_matmul`: ragged `Mpc` (`Mpc % M_block ≠ 0`) may drift the reduce CB pointers.**
  The CBs are sized for the *maximum* block (`program_factory.cpp:143-156`) while the kernels push
  `current_M_block * current_N`, and the REDUCE_SEND core computes the partner's landing address
  from its own frozen `get_write_ptr(reduce_cb)` (`mcast_receiver_writer.cpp:89`), which is only
  the CB base as long as the receiver's push is exactly one full capacity. Needs `M ≈ 8448`.
  I did not independently verify tt-metal's CB wrap semantics for a non-integer-multiple capacity,
  so this stays unproven — and note that every configuration that reaches it also has
  `num_m_blocks > 1`, i.e. is already wrong via BUG 1.
* **`variable_matmul`: within-tile K padding is never masked.** `K_tiles` comes from the padded
  shape and the reader only zero-fills *whole* tiles beyond `k_bound`. With `K = 100` (padded 128)
  the reduction includes in0 cols 100-127 × in1 rows 100-127, which corrupts **real** output values
  if either pad region is non-zero. Nothing validates zero padding — and this op can itself
  *produce* non-zero N-padding, so chaining two of them is the risk. Same behaviour as
  `ttnn::matmul`, so possibly an accepted convention.
* **`variable_matmul`: stale `AlignedPageSize` for the offsets accessor** — the kernels build
  `TensorAccessor(offsets_args, offsets_addr)` without the runtime page-size override that upstream
  added for exactly this reason. This is the mechanism behind BUG 4's trigger A; listed separately
  because whether it is reachable depends on whether `num_experts` can vary within one process.
* **`variable_matmul`: `packer_l1_acc` is destructured and discarded** (`program_factory.cpp:98`)
  while the kernel unconditionally enables L1 accumulation. Numerically this is *better*, so
  probably harmless — but the flag is a lie. Similarly, `verify_numerical_configuration` is never
  called even though the op's default (`HiFi4 + fp32_acc`) is exactly the Wormhole hardware-bug
  combination that call warns about, and there is no L1 budget check for the FP32 dtype the op
  advertises (~1.4 MB/core with the production block config).
* **`swiglu_elemwise_bw`: a second `backward()` with `retain_graph = true` is broken.** The grad
  lambda is `mutable` and `std::move`s the saved tensors out on first invocation
  (`swiglu_op.cpp:146-148`), *and* the fused BW destroys `linear1`'s contents in place. A second
  call would read moved-from / overwritten tensors. `Tensor::backward` only guards the
  `retain_graph == false` case.
* **`k_split_gram_matmul`: `OutputMode::UpperTriangle` leaves the strict lower triangle
  uninitialised.** Documented in `const_utils.hpp:39-41`, but with a `preallocated_output` the
  caller sees *stale* values there rather than zeros. No consumer exists yet.
* **`silu_bw`: dead `DO_MASK_W` scaffolding** (`reader_silu_bw_interleaved_start_id.cpp:22-26`) —
  `do_mask_w` is never read and the host passes no defines, so width padding inside the last tile
  is never zeroed. Benign for an elementwise op; it does mean the op propagates whatever the
  producer left in the padding lanes.
* **`silu_bw`: `dL_dout` is forced to BFLOAT16** while the composite path accepts FLOAT32. Every
  path I traced produces a bf16 grad, but a graph whose consumer emits an fp32 grad would
  `TT_FATAL` on the metal path and silently work on `use_composite_bw = true`.
* **Precision, not correctness:** `swiglu_elemwise_bw` round-trips `s`, `1−s`, `1+U(1−s)` and
  `silu'` through bf16 CBs despite `fp32_dest_acc_en = true`; `k_split_gram_matmul` truncates the
  lower-triangle partial to bf16 before the NOC hop (acknowledged in a comment at
  `program_factory.cpp:84-93`).

---

## What would need hardware

Everything in the **Confirmed** lists is derived from source and re-derived independently; none of
it required a device. The following claims carry residual hardware uncertainty and are marked as
such above:

* whether `variable_matmul` BUG 4b's WAR race actually fires on current silicon (upstream reports
  it is timing-masked on WormholeB0 and needed a forced perturbation to reproduce);
* whether `frobenius_normalize` BUG 13's `cb_norm` deadlock window is ever hit;
* every item under "Real but needing hardware to confirm".

The two most valuable *code-only* next steps, both of which should fail today:

1. Add `{8192, 8192, 78, 202}` to `kVerifyCases` in `k_split_gram_matmul_op_test.cpp` — this
   samples an `m_sub ≠ n_sub` tile and should expose BUG 1.
2. Replace `silu_op_test.cpp`'s absolute-tolerance backward assertion with the relative-L2 metric
   `swiglu_op_test.cpp` already uses — this makes the existing silu backward tests meaningful.
