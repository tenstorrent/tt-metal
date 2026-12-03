# Operation Design: gen_dit_minimal_matmul_addcmul_fused

> Written for this op's own API: stock `ttnn.experimental.dit_minimal_matmul_addcmul_fused`'s signature
> (tt-metal #66960, Phase 1). The seed is gen_minimal_matmul (copied into this directory). Its measured
> history stays in `changelog.md`. Its matmul regimes (R1, R1a, R1b, R1b-bank, R1e, R1g, parked R1f), the split cost
> model, STREAM_GUARD, the L1 solve and the raw K-walk are kept. This design adds one fused epilogue,
> `residual + scalar · (A @ B + bias) · gate`, and drops what this API cannot reach. The **Seed port map** at the end
> lists every keep / change / remove.

## Overview

| Field | Value |
|-------|-------|
| Classification | fused: a tiled matmul plus a per-element ternary epilogue, in one device program |
| Goal | Replace stock `dit_minimal_matmul_addcmul_fused` on Blackhole (FLUX.2-dev / klein, Wan2.2, Qwen-Image 2.1 attention-out and MLP-down projections). One public entry point and one `ttnn.generic_op` dispatch per call. The op picks its own work split, blocking and data movement from the shapes, dtypes, placements and device grid. |
| Math | `Y[s, m, n] = Σ_k A[s, m, k] · B[k, n]` for every folded leading slice `s`. Then `Z = Y + bias[n]` (bias optional). Then `out[s, m, n] = R[s, m, n] + scalar · Z[s, m, n] · G`, where `G = gate[n]` (broadcast) or `gate[s, m, n]` (full). `R` (the residual) and a full gate are indexed by **folded tile row**: their own leading dims may differ from A's. The order is fixed: bias first, then the gate and the scalar, then the residual. Every padded element of A, B, R and the gate is zero. |
| References | `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template}.md`; `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers.hpp, eltwise/api/chain.hpp, eltwise/broadcast/bcast.hpp, eltwise/ternary/ternary.hpp, mcast/}`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_addcmul.h`; `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/{feature_spec,helpers,axes,test_translated}.py`; `eval/op_template.py`; the seed's `changelog.md`; the ancestor genify_matmul addcmul epilogue (`git show adcb7687fa7:ttnn/ttnn/operations/genify_matmul/kernels/genify_matmul_compute.cpp`, the `is_addcmul` chain); catalog `ttnn/ttnn/operations/examples/master.md` |

### Catalog entries that set knobs

| Entry | Finding used | Knob it sets |
|-------|--------------|--------------|
| `matmul_output_subblock` | 8-tile subblocks are 1.46× faster than 1×1. Under fp32 DEST (4 tiles), 1×4 or 2×2 gets about 1.40×. Only the area matters. | `q_n` on `core_n_tiles` (≤ `Q_N_MAX` = 4) |
| `compute_block_size` | ~320 ns fixed cost per phase pass. Coarser blocks give up to 1.65×. | `block_m × block_n` defaults to the whole per-core region; the epilogue runs once per block |
| `double_buffer` | Flat from 4 to 64 tiles per batch at depth 2×block; 1-tile blocks are bad | `DEPTH_ACT` = `DEPTH_WEIGHT` = `DEPTH_OUT` = 2; `BLOCK_K_FLOOR` = 8; the residual stream's minimum `ADDCMUL_MIN_ROWS` = `DEPTH_ADDCMUL · sb_h` with `DEPTH_ADDCMUL` = 2 |
| `trid_double_issue` | Depth 3–4 in flight pays when DRAM binds | `R1A_PREFETCH_DEPTH` = 3, `ACT_STREAM_DEPTH` = 4 |
| `mcast_topology` | A 2-D split wants A multicast along rows and B down columns: 1.9× on BH | R1a |
| `shared_input_reuse` | One injector plus a broadcast: 1.7× | R1b, R1e (and the R1e row tail that carries the bias and gate rows) |
| `noc_placement`, `split_reader` | Row-wise enumeration; reads on NoC0, writes on NoC1; a second DM RISC pays when one RISC is issue-bound | the residual / full-gate stream is the **reader's** (NoC0) while the writer drains the output on NoC1 |
| `read_coalescing`, `bank_stagger` | Bank-contiguous runs and staggered start banks | residual rows are read as contiguous `block_n`-page runs; R1b-bank placement |
| `compute_fusion` | Fuse in DEST when the consumer is an SFPU op; FPU dest-reuse loses; a plain multiply on the SFPU instead of the FPU loses 0.58× | the epilogue is FPU bias add → **one SFPU ternary** (`Addcmul`) that consumes DEST directly; no dest-reuse. The SFPU multiply is taken for precision (the gate at fp32, as the task prefers); its cost is a perf lamp. |
| `width_split` | When Mt is small, split along N | the 1-D N candidates (R1b; FLUX / klein prompt M = 256) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `matmul_input_tensor` (A) | `ttnn.Tensor` | yes (positional or keyword) | TILE, rank ≥ 2, `(..., M, K)`; bf16 / bfp8 / bfp4 / fp32; DRAM or L1, interleaved or sharded | — | address RT |
| `matmul_weight_tensor` (B) | `ttnn.Tensor` | yes | TILE, `(..., K, N)`, every leading dim 1; same four dtypes; any placement (incl. DRAM width-sharded) | — | address RT |
| `scalar` | `float` | yes (positional, 3rd) | any finite float (0 and negatives included) | — | **compute RT arg**: `scalar_bits` = the fp32 bit pattern (`struct.unpack("<I", struct.pack("<f", float(scalar)))`). Never a CT arg or a define: the program hash does not change with the value, and a program-cache hit re-patches it. |
| `addcmul_input_tensor1` (residual R) | `ttnn.Tensor` | yes | TILE, last dim N, dim −2 == A's M, `prod(R[:-2]) == prod(A[:-2])` (same folded rows), dtype == B's dtype | — | address RT |
| `addcmul_input_tensor2` (gate G) | `ttnn.Tensor` | yes | TILE, last dim N; **broadcast**: rank 1, or dim −2 == 1 with every dim before it 1; **full**: dim −2 == A's M and `prod(G[:-2]) == prod(A[:-2])`; bf16 / bfp8 / bfp4 / fp32 | — | address RT; kind CT (`gate_full`) |
| `bias_tensor` | `ttnn.Tensor` | no (positional 6th or keyword) | TILE, `(..., N)`, every dim but the last 1; any of the four dtypes (independent of B) | `None` | address RT; presence CT (`has_bias`) |
| `config` | `None` / `ttnn.MinimalMatmulConfig` | no (keyword) | anything; **never read** | `None` | — |
| `memory_config` | `ttnn.MemoryConfig` | no (keyword) | any; a sharded one must carry a shard spec (`shard_spec` or `nd_shard_spec`) | A's memory config | — |
| `dtype` | `ttnn.DataType` | no (keyword) | bf16, bfp8, bfp4, fp32, int32, uint32, uint16, uint8, int8 (packed raw from DEST, as stock) | A's dtype | `cb_output_tiles` format |
| `compute_kernel_config` | `ttnn.DeviceComputeKernelConfig` or `ttnn.ComputeConfigDescriptor` | no (keyword) | any fidelity / approx / dst_full_sync; `fp32_dest_acc_en` bool; `packer_l1_acc`, `throttle_level` accepted and ignored | `default_compute_kernel_config()` = HiFi2, `fp32_dest_acc_en=True`, `math_approx_mode=False` | compute config (via the seed's `_resolve_compute_config`) |

Every argument may be passed by name. The positional / keyword split is stock's: `(A, B, scalar, residual, gate, bias_tensor=None, *, config, memory_config, dtype, compute_kernel_config)`.

**Exports from `ttnn.operations.gen_dit_minimal_matmul_addcmul_fused`:** `gen_dit_minimal_matmul_addcmul_fused`, `default_compute_kernel_config`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate`. `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/axes.py` imports `INPUT_TAGGERS` and `default_compute_kernel_config`.

**`config` is never read.** The split, blocking and data movement come only from shapes, dtypes, placements and the device grid. "A call without it runs as fast as with it" holds by construction.

### Validation order (entry point)

| Step | Check | Raises |
|------|-------|--------|
| 1 | **Contract** (all before any device work): A or B rank < 2; B has a leading dim ≠ 1; `A[-1] != B[-2]`. Residual: rank < 2, last dim ≠ N, dim −2 ≠ A's M, `prod(R[:-2]) != prod(A[:-2])`, dtype ≠ B's dtype. Gate: last dim ≠ N; tagged `per_batch` (dim −2 == 1, a dim before it > 1); rank ≥ 2 with dim −2 ≠ 1 and (dim −2 ≠ A's M or `prod(G[:-2]) != prod(A[:-2])`). Bias: last dim ≠ N or a leading dim ≠ 1. Any operand (A, B, residual, gate, bias) not in TILE_LAYOUT. Any input dtype (A, B, residual, gate, bias) outside {bf16, bfp8, bfp4, fp32}. A sharded `memory_config` with neither `shard_spec` nor `nd_shard_spec`. An output `dtype` with no TILE format (float8_e4m3, the MX formats; any dtype outside the Parameters row). `scalar` not convertible by `float()`. | `ValueError` (the per-batch gate: `RuntimeError`, stock's) |
| 2 | **`validate()`** builds the axes (table below), checks SUPPORTED per axis, then EXCLUSIONS. | `UnsupportedAxisValue` / `ExcludedCell` (both `NotImplementedError`) |
| 3 | Resolve the output: `dtype or A.dtype`, `memory_config or A.memory_config()`, shape `A.shape[:-1] + [N]`. Allocate, build the descriptor, dispatch once. | — |

Every `ValueError` and refusal message starts with `gen_dit_minimal_matmul_addcmul_fused:`. The per-batch gate is refused at step 1 with stock's refusal — a `RuntimeError` whose message carries stock's sentence `fused_ternary_input_b broadcasts over the rows only when every upper dim is 1` (stock's `test_fused_ternary_per_batch_gate_refused` matches it; the translated test accepts `ValueError` or `RuntimeError`) — so `validate()` never sees `gate = "per_batch"`. Every other step-1 refusal stays a `ValueError`.

### Registry axes (names exactly as in feature_spec TARGET)

| Axis | Derived from | Phase 0 SUPPORTED | TARGET extra |
|------|--------------|-------------------|--------------|
| `dtype` | A's dtype | bf16, bfp8, bfp4, fp32 | — |
| `weight_dtype` | B's dtype (the residual's, by contract) | bf16, bfp8, bfp4, fp32 | — |
| `gate_dtype` | the gate's dtype | bf16 | bfp8, bfp4, fp32 |
| `layout` | A's layout | TILE | — |
| `fp32_dest_acc_en` | resolved compute config (None → `default_compute_kernel_config()`) | True, False | — |
| `bias` | `"bias"` if `bias_tensor` is given, else `"none"` | none, bias | — |
| `addcmul_memory` | `"sharded"` if the residual or the gate has a memory layout ≠ INTERLEAVED, else `"interleaved"` | interleaved | sharded |
| `gate` | `tag_gate` | broadcast, full | — |
| `alignment` | `tag_alignment` | tile_aligned, k_non_aligned, n_non_aligned, m_non_aligned | — |
| `a_batch` | `tag_a_batch` | single, folded | — |

**INPUT_TAGGERS.** `inputs` is `(A_shape, B_shape, gate_shape)`, the logical shapes.
- `tag_gate`: a gate of rank 1, or whose dim −2 is 1, is `"broadcast"` when every dim before dim −2 is 1 (always for rank 1 and 2), else `"per_batch"`. Any other gate is `"full"`.
- `tag_alignment`: `K = A[-1]`, `N = B[-1]`, `M = A[-2]`; the first of K, N, M that is not a multiple of 32 gives `k_non_aligned` / `n_non_aligned` / `m_non_aligned`; else `tile_aligned`.
- `tag_a_batch`: `"folded"` if any of `A[:-2]` > 1, else `"single"`.

**EXCLUSIONS:** none. Stock runs every input dtype with 16-bit DEST, float32 included.

`INVALID` (feature_spec): `{"gate": "per_batch"}`. **Structural impossibilities:** none to add.

## Tensors

### Input

| Property | A | B | residual R | gate G | bias |
|----------|---|---|------------|--------|------|
| Shape | `(..., M, K)`, rank ≥ 2 | `(..., K, N)`, leading 1s | `(..., M, N)`, folded rows = A's | broadcast `(N,)` / `[1.., 1, N]`; full `(..., M, N)`, folded rows = A's | `(..., N)`, leading 1s |
| Dtype | bf16 / bfp8 / bfp4 / fp32 | same four | B's dtype | four (Phase 0: bf16) | four |
| Layout | TILE | TILE | TILE | TILE | TILE |
| Memory | DRAM / L1, interleaved / sharded | same (+ DRAM width-sharded) | same (+ L1 height / width / block sharded, Refinement 2) | same (+ L1 sharded, Refinement 2) | same |
| Padding | zero (relied on: padded K contributes 0) | zero | zero; padded rows / columns feed only discarded output tiles | zero | zero |

### Output

| Property | Value |
|----------|-------|
| Shape | `A.shape[:-1] + [N]` (A's leading dims, whatever the residual's are) |
| Dtype | `dtype`, else A's dtype |
| Layout | TILE |
| Memory | `memory_config`, else A's memory config (an L1 A gives an L1 output; a sharded explicit config's shard spec is used as given) |

Allocation: `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)`. Dispatch: `ttnn.generic_op([A, B, R, G, bias?, out], program_descriptor)`, the output last. Exactly one dispatch; the entry point runs no other device op.

---

## Blocking Model

### Tile geometry (alignment-aware, every regime)

| Symbol | Definition |
|--------|-----------|
| `lead` | `prod(A.shape[:-2])` (1 for rank 2) |
| `img_m_tiles` | `ceil(M / 32)` per image: each leading slice is tile-padded on its own |
| `tensor_m_tiles` | `lead · img_m_tiles` (leading dims fold into the rows; B is shared) |
| `tensor_k_tiles` | `ceil(K / 32)` |
| `tensor_n_tiles` | `ceil(N / 32)` (= `out_n_tiles`; there is no swiglu halving any more) |
| page indices | A: `r · tensor_k_tiles + k`. B: `k · tensor_n_tiles + n`. Output, residual, full gate: `r · tensor_n_tiles + n` for folded tile row `r` (the residual's and full gate's own leading dims never enter: the contract makes their folded row count `tensor_m_tiles`, and TILE pages are row-major over the folded tile grid). Broadcast gate and bias: page `n` (their single tile row; a rank-1 gate is one padded row). |

No `floor` and no `//` on element counts. A non-aligned K, N or M changes only these `ceil`s.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| lead (`s`) | **independent**: output slice s uses only A[s], R[s], G[s] (B, bias, a broadcast gate shared) | folded into m (`tensor_m_tiles = lead · img_m_tiles`) | folded | host `_geometry()` | through m | — (final: no operand varies along s that does not also vary along m) |
| m (rows of A / R / G / out) | **independent** (a row uses only its own A, R, G rows). **Reuse-shared for B, the bias row and a broadcast gate row** under any split that cuts m: none of them varies along m. | `block_m_tiles` | `core_m_tiles` (whole per-core range) unless the L1 solve shrinks it | `choose_blocking()` → `Blocking.block_m_tiles` → compute CT | `grid_m` row lines (rectangle) or a flat list | knob-turn (extent); B column multicast is R1a (built) |
| n (cols of B / R / G / out) | **independent**. **Reuse-shared for A** under any split that cuts n. | `block_n_tiles` | `core_n_tiles` (whole range, quantized to `q_n`) | `choose_blocking()` → `Blocking.block_n_tiles` | `grid_n` column lines | knob-turn; A row / broadcast multicast is R1a / R1b (built) |
| k (reduction) | **dependent**: every output element sums over all of K | `block_k_tiles` (derived `num_k_blocks`, `last_block_k_tiles`, ramp schedule) | `tensor_k_tiles` if it fits (one K-block), else the largest that fits with `block_k ≥ min(tensor_k_tiles, BLOCK_K_FLOOR)` | `choose_blocking()` → `Blocking.block_k_tiles` | **not split across cores**: one core owns all of K for its tiles (deterministic, no combine) | scheme-change (R1c, deferred) |
| epilogue row (rows of R / full G streamed within a block) | **independent** along m (no reuse: each R / G tile is used by exactly one output tile) | `residual_rows` (tile rows of the block held in `cb_residual_tiles` / `cb_gate_tiles` at once) | `ADDCMUL_MIN_ROWS = DEPTH_ADDCMUL · sb_h` raised by L1 solve step S5 into the leftover budget, up to `max(ADDCMUL_MIN_ROWS, block_m_tiles)` | `choose_blocking()` S5 → `Blocking.residual_rows` | the core that owns the output tile reads its R and G tiles (no multicast) | knob-turn (depth) |
| out-subblock | not a blocking axis: the K-walk's DEST decomposition | derived `sb_h`, `sb_w` | operand-aware choice with `sb_h·sb_w ≤ dest_limit` | `choose_subblock()` from the block and `fp32_dest_acc_en` | — | none (tuning) |

**The epilogue's own data is re-tabled.** The accumulated block, the biased block, and the gated / residual-added output all carry the output's (m, n) axes. They are produced and consumed **on the core that owns the block**, in the same pass. No stage computes on one core while others wait: every core runs its own epilogue on its own block, and every injector (R1a, R1b, R1e) is a communication role that also computes its own block.

### Step-1 knob table (one row per axis, no blanks)

| Axis | Character | Block factor (Phase 0) | Core assignment | Buffer depth | Why |
|------|-----------|------------------------|-----------------|--------------|-----|
| lead | independent | folded into m | through m | through m's CBs | B, bias and a broadcast gate never vary along s; a separate batch axis would only re-read them |
| m | independent; reuse-shared for B / bias row / gate row | `block_m = core_m` (whole region) | across `grid_m` rows of the grid (Phase 0 multi-core, split chosen by `split_cost`) | `cb_act_tiles` `depth_act` K-blocks; `cb_output_tiles` `DEPTH_OUT` row groups; `cb_residual_tiles` `residual_rows` rows | the coarsest block amortizes the per-block matmul init, the K-walk drain and the epilogue's chain init; the grid already spreads m |
| n | independent; reuse-shared for A | `block_n = core_n` (whole region) | across `grid_n` columns | `cb_weight_tiles` `depth_weight` K-blocks; `cb_bias_row` / `cb_gate_row` one row | same; the row operands are read once per block |
| k | dependent | `block_k = tensor_k_tiles` when it fits, else the largest that fits | **not assigned across cores** (decision): one core walks all of K | `depth_act` / `depth_weight` (2; 3 for R1a prefetch; 3–4 for R1b) | no cross-core combine keeps results bit-identical (test_regression.py); the split-K combine is R1c, deferred |
| epilogue row | independent | `residual_rows` (≥ `DEPTH_ADDCMUL · sb_h`, ≤ block) | the owning core | `residual_rows` rows of R (and of a full G) | the R stream must keep up with the epilogue and be prefetchable during the K-walk |

### Work-split rule (core-assignment knob, host `choose_split()`)

Kept from the seed, with the epilogue priced. `grid = device.compute_with_storage_grid_size()`, `C = grid.x · grid.y`; DRAM bank count and bank-to-worker map from the device. Nothing hardcoded to one board.

- **Candidates, per-core extents, placements, STREAM_GUARD, the memo**: unchanged (seed `grid_candidates`, `bank_candidates`, `_search_split`, `stream_guard`, `_split_memo`). The memo key must include the new geometry fields below.
- **Ranking (`SPLIT_COST_MODEL`)**: `split_cost` = max of the seed's four terms, each extended:

| Term | Seed | Added by the epilogue (host `split_cost_terms`) |
|------|------|-----------------------------------------------|
| walk | padded blocks × K × tile-K cost | `+ padded output tiles per core · EPILOGUE_CYCLES_PER_TILE` (new knob; calibrated by the implementer from one epilogue-only ablation, `CKL_ELTWISE_CHAIN_SKIP_COMPUTE` vs on), and the **trailing epilogue traffic** (below) is always priced (`price_trailing_output = True` for every call of this op) |
| DRAM | operand reads + output writes | `+ R bytes (tensor_m_tiles · tensor_n_tiles · r_tile)` `+ full G bytes` (same count, `g_tile`) or the row reads `grid_m' · tensor_n_tiles · g_tile` for a broadcast gate (like the bias row); an L1-placed tensor at `L1_READ_COST` |
| busiest core reads | A + B per core | `+ core_m · core_n · (r_tile + gate_full · g_tile)` |
| busiest core writes | output per core | unchanged |

  **Trailing epilogue traffic** (added to the walk term): the last block's output `block_m · block_n · o_tile` **plus the rows of its residual (and full gate) not prefetched during the walk**, `max(0, block_m − residual_rows) · block_n · (r_tile + gate_full · g_tile)`, summed over the used cores, divided by the DRAM rate. It depends on `residual_rows`, so it is evaluated after `choose_blocking()` (S5) for each candidate.

- A new regime still enters as more candidates in the same ranking, never as a separate selector.

### L1 solve (extent knob values, host `choose_blocking()`)

The inventory comes first (Circular Buffers, `l1_ledger.md`). `F` (closed form in the ledger) is fitted under

`l1_cb_budget = min(lowest allocated L1 block offset, bank_size − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES`

`l1_tensor_bytes_per_core` counts every L1 tensor of the call: A, B, bias, **the residual, the gate**, and the output when it lands in L1 (interleaved: `ceil(pages / C) · page_size`; sharded: the largest per-core shard).

| Step | Rule |
|------|------|
| S1–S4 | The seed's steps, unchanged, with `F` including the epilogue terms at their **minimum**: `cb_partials` always (the epilogue always reads the accumulated block), `cb_residual_tiles` and (full gate) `cb_gate_tiles` at `ADDCMUL_MIN_ROWS · block_n`, `cb_gate_row` (broadcast) at `block_n`. S1 whole region + all of K; S2 grow `block_k`; S3 shrink the output block; S4 `RuntimeError` naming the budget (unreachable for INPUTS / LOOSE / FEATURE cases: the minimum footprint is < 150 KB). |
| **S5 (new)** | `residual_rows = clamp(floor(leftover / (block_n · (r_tile + gate_full · g_tile))), ADDCMUL_MIN_ROWS, max(ADDCMUL_MIN_ROWS, block_m))`, with `leftover = l1_cb_budget − F(S1–S4)`. S5 only spends L1 the matmul's blocking left unused: it never shrinks `block_m`, `block_n` or `block_k`. `residual_rows == block_m` means the whole block's R (and full G) is read during the K-walk. |

**Every knob is a parameter.** Kernel loops run `for (block_idx = 0; block_idx < num_blocks_this_core; ++block_idx)`, `for (kb = 0; kb < num_k_blocks; ++kb)` over CT / RT values; the epilogue runs over `IterationShape::grid(block_m_tiles, block_n_tiles)`. Every CB page count is computed on the host from `Blocking` fields that are also passed as CT args. Single sources: module constants in `gen_dit_minimal_matmul_addcmul_fused_program_descriptor.py` (`DEPTH_*`, `DEPTH_ADDCMUL`, `EPILOGUE_CYCLES_PER_TILE`, `BLOCK_K_FLOOR`, …) and the `Blocking` / `GridChoice` fields (`residual_rows` is a new `Blocking` field).

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_act_tiles` | `Blocking.depth_act` | 2 (R1a prefetch 3, R1b 3–4) | next A K-block lands while compute multiplies the current one |
| `cb_weight_tiles` | `Blocking.depth_weight` | 2 (R1e / R1g: 1, B resident) | same for B |
| `cb_output_tiles` | `Blocking.out_depth` (`DEPTH_OUT`) × `OUT_WRITE_BATCH_ROW_GROUPS` | 2 × 1; Refinement 7 (`OVERLAP_EPILOGUE`): the whole block's row groups on a multi-M-block walk | compute packs row group r+1 while the writer drains r; overlapped: the whole block's epilogue packs without waiting on DRAM, and its output drains under the next block's walk |
| `cb_residual_tiles`, `cb_gate_tiles` | `Blocking.residual_rows` (tile rows; one knob for both: they stream in lockstep) | `ADDCMUL_MIN_ROWS` = 2·`sb_h`, raised by S5 up to the whole block | at the minimum: the epilogue consumes row r while the reader lands row r+1; at the whole block: R (and G) are read during the K-walk instead of after it |
| `cb_bias_row`, `cb_gate_row` | none: one N-block row, held across the epilogue | 1 row | — (one read per block; re-pushed without re-reading when `nb_n == 1`) |
| `cb_act_stage`, `cb_weight_stage` | none: one K-block | 1 | — |
| `cb_partials` | none: exactly one block (mechanism cap) | 1 block | — |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST capacity (K-walk subblock) | `sb_h · sb_w ≤ dest_limit` (`DEST_AUTO_LIMIT`, `dest_helpers.hpp:103`: 4 under fp32 half-sync, 8 under 16-bit, ×2 with `dst_full_sync_en`) | `choose_subblock()` | ASSERT under `--dev`, otherwise corrupt tiles |
| DEST capacity (epilogue) | the epilogue keeps **3 tiles live per lane** (D0 = Z, D1 = gate, D2 = residual): `lanes · 3 ≤ DEST_AUTO_LIMIT` | the chain clamps `block_size · chain_lane_width` to DEST (`chain.hpp:505-507`) and clamps streaming chains to 1 lane; the host passes `EPILOGUE_BLOCK_TILES` as an upper bound only | slots overlap: the gate or residual overwrites another lane's Z |
| Subblock grid tiles the block | `sb_h ∣ block_m`, `sb_w ∣ block_n` | `q_n` quantization, divisor search | missing / duplicated output tiles |
| Packer L1 accumulation (TileRowMajor) | `cb_partials` capacity == `block_m · block_n` exactly | allocate exactly one block | wrong sums |
| L1 acc off before the epilogue | the epilogue pack must not accumulate | `pack_reconfig_l1_acc(0)` after each Interm walk (seed) | output = previous L1 contents + result |
| 16-bit DEST running sum | `block_k ≤ DEST16_BLOCK_K_MAX` (8) when `fp32_dest_acc_en` is False | S2 cap; `DEST16_NO_RELOAD` walk (seed) | precision loss beyond tolerance |
| `Addcmul` data format | the LLK accepts only Float32 / Float16_b / Bfp8_b (`ckernel_sfpu_addcmul.h:21-24`) | template `DF = Float32` when `fp32_dest_acc_en`, else `Float16_b` (the DEST width, not the output dtype) | compile error |
| Scalar transport | one fp32 value | `scalar_bits` compute RT arg (uint32 bit pattern), read once per kernel | a CT / define scalar recompiles per value and breaks program-cache reuse (`test_program_cache_hit_*`) |
| Ragged K | `last_block_k_tiles ≤ block_k_tiles` | `LastKBlockInnerDim` / `KS::kv` (seed) | garbage K tiles summed |
| Ragged edge regions (nominal counts) | the residual / full-gate reader pushes **nominal** `block_n` pages per row and `block_m` rows per block, reading only tiles with `row < tensor_m_tiles` and `col < tensor_n_tiles` | `rows_valid`, `cols_valid` RT args (seed) | a page id past the tensor (NoC error) or a push-count mismatch (hang) |
| Epilogue column map | R, a full G, the bias row and a broadcast gate row must use **the block's output column order** (R1b-bank: columns `GM_OUT_STRIDE` apart; `bank_perm` permutations; R1f zone offset `n0`) | one host / kernel function maps a block column position to a tensor column; the output writer, the bias / gate row reads and the R / G reads all call it | the gate or residual of column c lands on column c' |
| Line multicast lockstep (R1a, R1b, R1e) | every core of a line walks the same nominal block / K sequence | grid-uniform `nb_m`, `nb_n`; padded-tail blocks push nominal counts | data race or hang |
| R1b rotating injectors | `ACT_STREAM_INJECTORS < depth_act` | host clamp | deadlock |
| Mcast irregular receiver set | ≤ 3 rectangles per channel (`mcast/host/mcast.hpp:96`) | flat splits take at most 2 | channel build fails |
| R1e row tail | the bias row and the broadcast gate row ride B's one-shot multicast tail: `row_tail = ceil(block_n · (has_bias · bias_tile + gate_bcast · g_tile) / b_tile)` | the host sizes the tail from both rows | a row is truncated |

### Regimes

Selection: every built regime is a candidate (or a mode of one) in `choose_split()` / `choose_blocking()`; the winner by `split_cost` is the regime, and its mode predicates (`operand_mode()`, `r1a_split()`, `r1_b_mcast()`, `grid.placement`, `Blocking.r1g`) pin the data movement. The epilogue is **the same in every regime** (one pass per block on the owning core), so it adds no regime of its own; it changes the ranking only through the added cost terms. **Minimum against the DRAM boundary:** A once, B once, R once, the output once, a full gate once (a broadcast gate's and the bias's single row once).

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1 `interleaved_out_split`** | **built** (seed; the stepping stone every row below layers on) | the winner has `operand_mode() == 0` (K-blocks below `MCAST_MIN_KBLOCK_BYTES`, or single-core lines); residency variants `act_resident` / `weight_resident` | `block_m × block_n`, K-walk `num_k_blocks × block_k` | A crosses DRAM `grid_n'·nb_n` times, B `grid_m'·nb_m` times. R, G, out once. Rows once per core (`grid_m'` crossings of a one-row tensor). | per K-block: one handshake + barrier per operand, one partial pack of the block; per block: one matmul init, one epilogue chain init, one bias / gate row read |
| **R1a `interleaved_2d_mcast`** (fixed injectors + prefetch; split lines + head ramp) | **built** (seed) | rectangle placement, `grid_m' > 1`, `grid_n' > 1`, `block_k · max(block_m·a, block_n·b) ≥ 32 KB`; sub-modes `r1a_prefetch()` / `r1a_split()` | as R1 | A once per row line, B once per column line: **the minimum when `nb = 1`** (rows: `grid_m'` crossings, ≤ 3 % of any LOOSE case's bytes) | per K-block: one multicast + handshake per line |
| **R1b `interleaved_stream_mcast_a`** | **built** (seed) | 1-D N split (`grid_m' == 1`), `block_k · block_m · a ≥ 32 KB`, B bytes ≥ output bytes | `block_m = tensor_m_tiles`, `block_n = core_n` | **minimum** (A broadcast once, B once; rows once per core = once, `grid_m' = 1`) | per K-block: one broadcast round |
| R1b-bank (placement `"bank"`) | **built** (seed; swiglu exchange removed) | R1b where `bank_eligible()` | R1b's; columns `GM_OUT_STRIDE` apart | minimum; bank-local B; R / G / out / rows follow the bank column map | as R1b |
| **R1e `interleaved_tall_m_split`** | **built** (seed) | `grid_n' == 1` (M-only flat split), ≥ `R1_A_INFLIGHT_MIN_CORES` cores | `block_m = ceil(core_m / RESIDENT_SPLIT_BLOCKS)`, `block_k = K`, `block_n = N` | A once; B + bias row + broadcast gate row once per rectangle (≤ 2) by one handshake-free multicast; R, G, out once | fewer M-blocks: fewer epilogue / row-group pipelines; B resident regardless |
| **R1g `interleaved_b_resident_stream_out`** | **built** (seed) | the one-K-block region does not fit (S1 fails) and the B slab fits (`_r1g_blocking`); rect placement | `block_m` row groups × `core_n`, `block_k = tensor_k_tiles` | **minimum**; the output **and the residual** stream across the walk (one M-block's R read while the previous M-block's output is written) | fewer M-blocks: fewer A rounds; slab resident regardless |
| R1f `interleaved_two_zone_mcast` | **built, parked** (`R1F_TWO_ZONE = False`; seed measured it losing on every cell it was handed) | wins `split_cost` among the two-zone candidates | per zone, R1a's | A once **per zone**; R, G, out once (each zone reads its own columns through its `n0` offset) | as R1a |
| R1c `interleaved_split_k` (fixed-order combine) | **deferred**: every LOOSE case fills ≥ 80 of 110 cores with the independent M × N split (smallest: FLUX / klein prompt M = 256, 8 tile rows → R1a 8 × 11 or R1b on 110), so the combine would buy occupancy on no model call; the regression suite's deep-K probe has no perf target. Reachable: K is already a per-core walk with `num_k_blocks`; a slice is a K range of it, and `cb_partials` is the combine's local operand. | `grid_m'·grid_n' < C/2` and `tensor_k_tiles ≥ 2·BLOCK_K_FLOOR` | R1 block × K-slice | A, B once; NoC adds `(grid_k−1) · block_m · block_n · p_tile` per block; the epilogue runs on slice 0 only (R, G read by slice 0) | fewer slices, fewer partial transfers |
| Row operands on B's column line (bias + broadcast gate rows multicast by the column injector) | **deferred**: saves `(grid_m' − 1) · tensor_n_tiles · (bias_tile + g_tile)` of DRAM reads, at most 2 × 10 × 256 KB = 5 MB on Qwen wo (3.8 % of its 134 MB), and the rows are read once per block off the K-walk's critical path (issued with the first K-delivery). R1e already does it (row tail). Reachable: the R1a column injector's first delivery gains the same tail R1e uses. | R1a / R1 with `grid_m' > 1` | — | minimum for the rows | — |
| Shard-backed zero-copy CBs (a sharded A / R / G / out consumed in place) | **deferred**: the task mandates tensor-accessor reads for every placement, no model call is sharded (FEATURE_CASES only, no perf target), and a caller's shard grid rarely equals the op's chosen split. Reachable: every CB is already sized per block; a shard-backed CB replaces the reader's fill when the shard equals the core's region. | shard grid == split, shard == region | the shard | removes the NoC read of a local shard | — |
| R1d `interleaved_batched` | **rejected**: unreachable (B's leading dims are 1; batch folds into m) | — | — | — | — |
| R5 `k_split_full` | **rejected**: superseded by R1 / R1c (combine traffic `C·M·N·4 B`) | — | — | — | — |
| R6 `per_tile_dot` | **rejected** dead end: superseded everywhere by R1's coarse region | — | 1×1 | A re-read `tensor_n_tiles` times, B `tensor_m_tiles` times | — |
| E2 `unfused_second_pass` (pack Y + bias, re-read it with R and G in a later pass) | **rejected** dead end: the output crosses DRAM 3× instead of once and the task rule forbids a second pass over the output; superseded by the fused per-block epilogue | — | — | +2 × output bytes | — |
| E3 `prescaled_b` / `residual_seeded_accumulator` (fold `scalar·gate` into B's columns, start the K-sum from R) | **rejected**: changes the evaluation order the task fixes (bias first, then gate·scalar, then residual), quantizes `B·g` to B's dtype, and cannot express a full gate; superseded by the fused epilogue | — | — | — | — |

### Traffic ranking (all candidate splits)

The epilogue operands are **split-invariant**: R, a full G and the output cross DRAM once under every split (each tile is used by exactly one output tile, read by its owner). Only the rows (`grid_m'` crossings) vary, and they are ≤ 4 % of any LOOSE case. So the seed's ranking stands; the epilogue adds the trailing-traffic term (occupancy-independent, priced in `split_cost`).

| Rank | Split | DRAM crossings (A, B, R / G, out) | Cross-core traffic | Verdict |
|------|-------|-----------------------------------|--------------------|---------|
| 1 | 2-D M×N with row / column line multicast (R1a; R1g its B-resident walk) | 1, 1, 1, 1 | A to `grid_n'−1` per row line, B to `grid_m'−1` per column line | cheapest; **built** |
| 1' | 1-D N with A broadcast (R1b / R1b-bank), small M | 1, 1, 1, 1 | A broadcast to the split | cheapest for small M (prompt-stream M = 256); **built** |
| 1'' | 1-D M with B per rectangle (R1e), tall narrow | 1, ≤ 2, 1, 1 | B to each rectangle | cheapest when B is tiny; **built** |
| 2 | two-zone 2-D (R1f) | 2, 1, 1, 1 | as R1a per zone | +1× A for occupancy; **built, parked** |
| 3 | split-K + fixed-order combine (R1c) | 1, 1, 1, 1 | `(grid_k−1) · out_block · 4 B` per block | occupancy only; **deferred** |
| 4 | per-core reads, no multicast (R1) | `grid_n'`, `grid_m'`, 1, 1 | none | stepping stone; **built**, selected where K-blocks are too small to multicast |
| 5 | K-only split (R5) | 1, 1, 1, 1 | `C·M·N·4 B` | rejected |

**Primary split: the independent M×N output split.** No combine, the DRAM minimum under line multicast, and it fills ≥ 80 of 110 cores on every LOOSE case.

### Block schedule (per core; logical schedule across reader / compute / writer)

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // (m-block, n-block), n fastest
    load_kblocks(block_idx);             // reader (+ writer A line / stream): K deliveries; bias + gate rows with the first
    prefetch_epilogue_rows(block_idx);   // reader: R (+ full G) rows into free slots, interleaved with the K deliveries
    matmul_accumulate_block(block_idx);  // compute: the whole K-walk into cb_partials (always)
    stream_epilogue_rows(block_idx);     // reader: the block's remaining R (+ full G) rows, row order
    addcmul_epilogue_block(block_idx);   // compute: ONE pass: (partials + bias) -> R + scalar * Z * G -> pack
    store_block(block_idx);              // writer (+ reader tail share): output rows
}
```

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_kblocks` | per delivery: A `block_m × kv`, B `kv × block_n`; rows `block_n` tiles each | resident operand (R1 residency, R1e B, R1g slab) | one barrier per delivery per operand; one multicast + handshake per delivery per line; bias row and broadcast gate row read once per block, issued with the block's first delivery (re-pushed without re-reading when `nb_n == 1`); R1e: rows ride B's tail |
| `prefetch_epilogue_rows` | one tile row `1 × block_n` of R (and of a full G) per issue | — | after each K-delivery's barrier, the reader issues at most `PREFETCH_ROWS_PER_DELIVERY` (= 1) R row if `cb_residual_tiles` has a free row (non-blocking `cb_pages_reservable_at_back`): a K-delivery never waits on residual space. One barrier per row, shared with the next delivery's barrier. |
| `matmul_accumulate_block` | `block_m × block_n × (num_k_blocks × block_k)` | block partial sums in `cb_partials` across K-blocks (Float32 under fp32 DEST) | `compute_kernel_hw_startup` once per kernel; matmul init + reconfig once per block; one partial pack of the block per K-block (L1 acc); the last K-block lands in `cb_partials` (`LastBlockTarget::Interm` / raw `matmul_accumulate_interm`) |
| `stream_epilogue_rows` | tile rows `1 × block_n` | — | blocking reserve per row; one barrier per row (or per `OUT_WRITE_BATCH_ROW_GROUPS · sb_h` rows) |
| `addcmul_epilogue_block` | `block_m × block_n` in, same out | `cb_partials` (whole block, fronted), `cb_bias_row`, `cb_gate_row` (fronted across the block) | `pack_reconfig_l1_acc(0)` once per block; chain element inits and data-format reconfigs once per DEST window as the chain emits them (3 unpack sources + 1 SFPU op); `scalar_bits` read once per kernel; one pack per output tile, pushed per tile row (`PerOuter`) |
| `store_block` | row groups `sb_h × block_n` (× `OUT_WRITE_BATCH_ROW_GROUPS`) | — | one write barrier per batch; the last block's rows split between writer (NoC1) and reader (NoC0) per the tail policy |

**Stall-shadow.**
- **The residual and a full gate do not depend on the K-sum** (they enter only after it), so their reads commute with the entire K-walk and are lifted into it (`prefetch_epilogue_rows`): while compute waits on K deliveries, the reader lands R rows into free slots. How much of the block is prefetched is `residual_rows` (S5); the rest trails the walk. This reorders data movement only: no floating-point order changes.
- **The bias and broadcast-gate rows** are likewise independent of the K-sum and are read with the block's first K-delivery, never on the epilogue's critical path.
- **The output write of block b overlaps the K-walk of block b+1** when a core has more than one block (S3 shrinks, R1e, R1g): the writer drains b while compute walks b+1, and the reader lands b+1's R rows as b's epilogue frees them. **Refinement 7 (`OVERLAP_EPILOGUE`, `_overlap_epilogue`)** makes this hold for a raw K-walk of several M-blocks: with a `DEPTH_OUT`-row-group output CB and only part of the residual prefetched, every block's epilogue was paced by a chip-wide burst of output writes and trailing residual reads (all 110 cores finish a block together; Wan2.2 480p: output writes stubbed 1819 -> 1610 µs). The chosen split is re-blocked along M so each block's whole residual and whole output fit L1 (`residual_rows = block_m`, `out_depth = block_m / sb_h`, `block_k >= OVERLAP_BLOCK_K_MIN`), `block_m` by `_overlap_estimate` (padded walk + one B line per M-block + trailing epilogue traffic), kept only when it beats the solved blocking: Wan2.2 480p 1888 -> 1721 µs (4 × 12 rows, block_k 7), 720p 4207 -> 3840 (9 × 12). Pacing the non-last blocks' drain over the next walk (`OUT_PACE_SHARE`, writer `GM_OUT_PACE_CYCLES`) measured flat to worse and is parked at 0.
- **The epilogue's compute cannot hide under the K-walk on the same core**: both run on the same three TRISCs, and nothing in the epilogue is independent of the last K-block. It is made cheap instead (one FPU add + one SFPU ternary per tile, no L1 round trip).
- **Perf 2: the epilogue rides the last K-block** (raw walk; `kw::matmul_accumulate_interm`'s last-row-group hook): row group m's epilogue runs right after its last-K-block passes make its partials final, so its output reaches the writers about one K-block before the walk ends and the DRAM-write tail starts earlier (FLUX.2 to_out −3.9 %, klein to_out −4.3 %; Qwen wo flat: its tail is bound by the top-row readers' residual-then-output chain). Bit-identical. The `matmul_block` helper walk (operand residency, multi-column column walks) has no such hook and keeps the epilogue after the walk.
- **The epilogue's evaluation order is fixed by the task** (bias, then gate·scalar, then residual); no algebraic reordering is used.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Overlap (epilogue tail)** — PERF FOCUS 1 | One-block regions (Qwen wo 4096³: ~13 × 12 tiles per core, `block_k` < K) finish their walks together; the output (33.5 MB) and the non-prefetched residual (up to 33.5 MB) then cross DRAM with no compute to hide under. S5 only spends leftover L1, and S2 leaves little. | (a) give the residual the whole block by shrinking `block_k` (S5 before S2: trades K-block pack cost for 33.5 MB of tail); (b) `nb_m = 2` M-blocks (B re-delivered once more, +33.5 MB of B reads, but block 0's output + residual hide under block 1's walk); (c) R1g wherever the slab fits (FLUX klein). **Refinement 3 (measured)**: (a) is knob `RESIDUAL_FIRST_K_FLOOR` and (b) knob `MIN_M_BLOCKS`, both parked (0 / 1): on Qwen wo (a) at `block_k` 3 is −1.8 % (noise band; the walk loses what the tail gains), all of R needs `block_k` 2 (+17 %); (b) +20 % (B's second crossing). What moved Qwen wo was the walk, not the tail: the split lines (`R1A_SPLIT_MIN_RATIO` 0.4, `R1A_SPLIT_A_LINE_MAX` 5) take the fixed lines' serialized A → B round alternation off the walk, 526 → 459 µs. The tail (~135 µs) is DRAM-bound (output + 8/13 of R, ~55 MB at ~400 GB/s); the structural lever is Refinement 5's output-streaming walk. **Refinement 5 (measured)**: the output-streaming walk (block b's output under block b + 1's walk) is `MIN_M_BLOCKS` = 2 on this shape: 535 µs vs 450 (B's second crossing: 167 MB of DRAM vs 134, a ~404 µs DRAM floor above the one-block regime's ~395), so it is not built. The tail is DRAM-byte-bound (ablations: both epilogue operands stubbed 351 µs, residual stubbed 400, output stubbed 388; the SFPU epilogue alone is 46 µs), so the lever is moving R's bytes into the walk: the B line's staging aliased into `cb_output_tiles` (`STAGE_IN_OUTPUT_CB`, +2 residual rows) and the prefetch paced evenly over the walk (`RESIDUAL_PREFETCH_SPREAD`: the one-row-per-delivery burst after the fill cost the walk ~7 µs, spread it costs nothing): 450 → 431 µs. Measured flat, parked: rows in flight in the trailing stream, eager tail-batch serving, a row-gradient tail split. |
| Epilogue DEST lanes | `Addcmul` needs 3 live slots, so fp32 half-sync DEST (4) runs **1 lane** per window | a 2-slot chain: `MulBinary<D0, D1>` (gate) [+ `MulUnary` when scalar ≠ 1] → reload R into D1 → `AddBinary` (2 lanes, one more SFPU pass), or `dst_full_sync_en`-style 8-slot DEST |
| Gate multiply engine | The SFPU multiply is exact at fp32 but the catalog (`compute_fusion`) measured an SFPU multiply at 0.58× of the FPU's | stock's path: FPU `BinaryFpu<Mul, …, BroadcastDim::Row>` for the gate at the kernel's fidelity (lossier below HiFi3: stock's LoFi RMS 0.037 vs the 0.094 limit), then SFPU add of R |
| Residual stream RISC | The reader (NoC0) streams R during the epilogue while also serving its tail share of output writes (`TAIL_NC_PCT`) | `TAIL_NC_PCT = 0` under addcmul (reader streams R only); or the writer reads R on NoC1 between its output batches |
| `EPILOGUE_CYCLES_PER_TILE` | A calibrated constant in the split ranking; a wrong value tilts occupancy decisions | re-calibrate per fidelity / DEST width from the `cmp_epilogue` zone |
| Grid synchronization (R1a at small M) | FLUX / klein prompt M = 256 (8 tile rows): line handshakes may dominate ~8 × 9-tile regions | R1b-bank on 110 cores (the ranking's other candidate) or fewer, larger regions |
| Subblock quantum `q_n` | pads `core_n` to a multiple of 4 | `q_n = 2` |
| `BLOCK_K_FLOOR = 8` | per-K-block partial pack at LoFi (Qwen) can bind | 12, 16 |
| Bias / gate row single slot | the next block's rows wait for this block's epilogue pop | depth 2 when `nb_n > 1` |
| K-walk stagger | every core starts at kb = 0 on the same banks | start each line at `line_idx % num_k_blocks` (changes fp32 order per core; deterministic; gated on tolerance) |

---

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A → `cb_act_tiles` | A dtype | reader (NCRISC, NoC0) `TensorAccessor(A)`; R1a split lines / R1b: the writer (BRISC, NoC1) produces it (A line / stream) | single tensor (the seed's two-segment path is removed); rows ≥ `tensor_m_tiles` and K tiles past the delivery not read; nominal pushes |
| B → `cb_weight_tiles` | B dtype | reader; R1a column injector (staging → multicast); R1e rectangle injector (one shot, + row tail) | bank runs under R1b-bank |
| bias row → `cb_bias_row` | bias dtype | reader, `block_n` tiles of page row 0, in the block's output column order, with the first K-delivery; R1e: B's tail | — |
| broadcast gate row → `cb_gate_row` | gate dtype | reader, same as the bias row (same column map, same timing; R1e: B's tail after the bias) | allocated iff `gate_full == 0` |
| residual → `cb_residual_tiles` | B dtype (the residual's) | reader, `TensorAccessor(R)`, one tile row (`block_n` consecutive pages `r·tensor_n_tiles + col(c)`) per push, in the block's row order; prefetched during the walk, then streamed | nominal pushes on ragged edges; unpacked straight to DEST in fp32 when `fp32_dest_acc_en` and R is float32 (`unpack_to_dest_mode[cb_residual_tiles] = UnpackToDestFp32`) |
| full gate → `cb_gate_tiles` | gate dtype | reader, in lockstep with R (same rows, same pages, same pushes) | allocated iff `gate_full`; unpack-to-DEST fp32 under the same rule as R (TARGET fp32 gate) |
| compute K-walk: `cb_act_tiles` × `cb_weight_tiles` → `cb_partials` | Float32 (fp32 DEST) / Float16_b | `kw::matmul_accumulate_interm` (raw walk, where `kwalk_expressible`) or `matmul_block<…, LastBlockTarget::Interm, …>` | always lands in `cb_partials`: the epilogue always runs |
| compute epilogue: `cb_partials` (+ `cb_bias_row`) + gate + `cb_residual_tiles` → `cb_output_tiles` | output dtype | Block Operation Realization #4 | one pass |
| `cb_output_tiles` → output | output dtype | writer (BRISC, NoC1) `TensorAccessor(out)`; tail share on the reader (NoC0) | skips rows ≥ `tensor_m_tiles`, columns ≥ `tensor_n_tiles`; integer dtypes packed raw from DEST (the packer's own conversion, as stock) |

Every tensor — A, B, R, G, bias, output — is addressed through a `TensorAccessor` built from the tensor (`TensorAccessorArgs` CT + address RT), so DRAM / L1 and interleaved / sharded placements share one code path; the interleaved-DRAM-only choices (bank runs, bank-local placement, the tail-write policy) stay gated off for any other layout, as in the seed.

### Inter-Tensix contracts (built regimes, kept from the seed)

| Regime | Contract |
|--------|----------|
| R1a fixed | Row injector multicasts each A delivery into its row line's `cb_act_tiles` slot; the column injector does the same for B; staggered so no core injects both; separate semaphore ids. Receivers reserve → ack → wait → push. |
| R1a split lines | A row lines on the writer, B column lines on the reader; rotating senders (`line_stream.hpp`); one-K-block staging; loopback into the sender's slot. |
| R1b / R1b-bank | One `ttnn.Mcast` group over the split; the writer produces `cb_act_tiles` everywhere; rotating injectors with split ack / wait (`rx_split.hpp`). The swiglu partner exchange is removed. |
| R1e | One fixed injector per rectangle reads B (+ bias row + broadcast gate row in the tail) and multicasts handshake-free once; every receiver copies the rows out of the tail into `cb_bias_row` / `cb_gate_row` exactly as the seed does for the bias. |
| R1g | R1a's fixed channels; the B slab delivered once; the reader serves its NoC0 share of block b − 1's rows after pushing block b's operands, and lands block b's R rows in the same loop. |
| R1f (parked) | per zone, R1a's channels on the zone's core set; R / G / rows read through the zone's column offset `n0`. |
| R1c (deferred) | slice s ≠ 0 packs its fp32 block and unicasts it to slice 0's `cb_partials_in` (semaphore-gated); slice 0 adds the partials in slice order, then runs the epilogue (R and G read by slice 0 only). |

### TARGET values as regimes / unlock class

| TARGET axis value | Unlock class | Why (axis character) |
|---|---|---|
| gate_dtype `bfloat8_b`, `bfloat4_b` | knob-turn | `cb_gate_row` / `cb_gate_tiles` take the gate's format; `UnaryBcast` (srcB) and `CopyTile` unpack block-float exactly; the chain owns the reconfig |
| gate_dtype `float32` | knob-turn (+ one mechanism) | full gate: `cb_gate_tiles` unpacked to DEST in fp32 (`UnpackToDestFp32`), the SFPU `Addcmul` multiplies at fp32. Broadcast gate under fp32 DEST: the srcB row broadcast truncates to tf32, so the reader materializes the broadcast tile (row 0 of each face pair replicated into all 32 rows by local L1 copies, `block_n` tiles once per block) into `cb_gate_row`, and the compute reads it with `CopyTile<…, InputTileMapping::Row>` unpacked to DEST. Under 16-bit DEST `UnaryBcast` is exact enough (DEST is bf16). |
| addcmul_memory `sharded` (R and / or G height / width / block sharded) | knob-turn | the cuts are along the independent m / n axes, so every core's epilogue stays self-contained; the accessor already maps page ids to shard cores; the only changes are the accessor args and `l1_tensor_bytes_per_core` counting the shards |
| A, B, bias, output in any placement (incl. a sharded output with its shard spec, DRAM width-sharded B) | built (seed) | accessor path; L1 budget counts L1 tensors |
| every output dtype (fp32, bfp8, bfp4, int32, uint32, uint16, uint8, int8) | built | `cb_output_tiles` format = the requested dtype; the packer converts from DEST (raw for integers, as stock) |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_m × block_n` output tiles with the full K-walk and its epilogue |
| Grid | `device.compute_with_storage_grid_size()`; logical `(grid_m', grid_n')` (or bank layout) from `choose_split()`, enumerated row-wise |
| Per-core work | region `core_m × core_n`; `num_blocks_this_core = nb_m · nb_n` (grid-uniform under multicast); walk order m-block then n-block |
| Remainder | `rows_valid = min(core_m, tensor_m_tiles − i·core_m)`, `cols_valid = min(core_n, tensor_n_tiles − j·core_n)` (RT); every count uses `ceil` per image; compute runs the nominal block; the R / G reader and the writer skip invalid tiles but push / pop nominal counts |
| Unused cores | no kernels, except landing-zone cores inside a multicast rectangle (receiving kernel only) |
| Regime selection | `choose_split()` + mode predicates (Regimes table); one public entry point |
| Regime-pinned tests | the implementer's plan tests assert `plan()` (grid / blocking / mode / `residual_rows`) for: R1a fixed and split lines (2-D, multi-K-block, broadcast gate + bias); R1b and R1b-bank (one tile row, wide N, full gate); R1e (tall, N ≤ 4 tiles, bias + broadcast gate rows in the tail); R1g (short K, output-heavy); S1 one-K-block; S5 at both ends (`residual_rows == block_m` on a small region, `== ADDCMUL_MIN_ROWS` on a region with no leftover). Shapes chosen so the plans hold on any grid ≥ 8×8; the acceptance test covers the same shapes numerically. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_act_tiles` | 0 | A tile bytes | `depth_act · block_m · block_k` | spans m, k; streams n | A dtype | reader (R1a split lines, R1b: writer) | compute | kernel |
| `cb_weight_tiles` | 1 | B tile bytes | `depth_weight · block_k · block_n` (+ `row_tail` under R1e) | spans k, n; streams m (resident under weight_resident / R1e / R1g) | B dtype | reader | compute | kernel |
| `cb_bias_row` | 2 | bias tile bytes | `block_n` (iff `has_bias`) | spans n; streams m, k | bias dtype | reader | compute | one block |
| `cb_gate_row` | 3 | gate tile bytes | `block_n` (iff broadcast gate) | spans n; streams m, k | gate dtype | reader | compute | one block |
| `cb_residual_tiles` | 4 | R tile bytes | `residual_rows · block_n` | spans n and `residual_rows` of m; streams the rest of m, k | B dtype | reader | compute | kernel |
| `cb_gate_tiles` | 5 | gate tile bytes | `residual_rows · block_n` (iff full gate) | as `cb_residual_tiles` | gate dtype | reader | compute | kernel |
| `cb_act_stage` | 6 | A tile bytes | `block_m · block_k` (R1a split lines only) | spans m, k | A dtype | writer | writer (multicast source) | kernel |
| `cb_weight_stage` | 7 | B tile bytes | `block_k · block_n` (R1a split lines only) | spans k, n | B dtype | reader | reader (multicast source) | kernel |
| `cb_output_tiles` | 16 | out tile bytes | `out_depth · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · block_n` (`out_depth` = `DEPTH_OUT`, or `block_m / sb_h` overlapped) | spans n; streams m (row groups), k | output dtype | compute | writer (the reader's tail share reads its L1 under the post / done handshake, never popping) | kernel |
| `cb_partials` | 24 | 4096 (fp32 DEST) / 2048 | `block_m · block_n` exactly; **always allocated** | spans m, n; streams k | Float32 if `fp32_dest_acc_en` else Float16_b | compute | compute | one block |

`cb_xchg` (25) and the swiglu column permutation are removed. Indices 17–23 stay free.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_kblocks` | per delivery: A `block_m × kv`, B `kv × block_n`; rows `block_n` | dataflow (`TensorAccessor`, Mcast) | A, B, bias, gate (broadcast) | `cb_act_tiles` (+`block_m·block_k` nominal per push), `cb_weight_tiles` (+`block_k·block_n`), `cb_bias_row` (+`block_n` per block), `cb_gate_row` (+`block_n` per block) | pushed `num_k_blocks` times per block |
| 2 | `prefetch_epilogue_rows` | `1 × block_n` per push | dataflow | R (+ full G) | `cb_residual_tiles` (+`block_n`), `cb_gate_tiles` (+`block_n`) | up to `residual_rows` rows fronted before the epilogue starts |
| 3 | `matmul_accumulate_block` | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k, num_k_blocks, 1)` | `kw::matmul_accumulate_interm` (raw, seed-measured) where `kwalk_expressible`; else `matmul_block<…, LastBlockTarget::Interm, TileRowMajor, …, LastKBlockInnerDim>` | `cb_act_tiles`, `cb_weight_tiles` (wait / pop per K-block; residency: retain) | `cb_partials`: the whole block fronted | full block in `cb_partials`; L1 acc turned off |
| 4 | `stream_epilogue_rows` | `1 × block_n` per push | dataflow | R (+ full G) | `cb_residual_tiles`, `cb_gate_tiles` | `block_m` rows pushed per block in total |
| 5 | `addcmul_epilogue_block` | `IterationShape::grid(block_m, block_n).block_size(EPILOGUE_BLOCK_TILES)` (the chain clamps to 1 lane under fp32 half-sync DEST and for its streaming inputs) | `eltwise_chain` with: **(Z → D0)** bias: `BinaryFpu<Add, input(cb_partials, None, None, Block), input(cb_bias_row, BroadcastDim::Row, None, None, Row), D0>`; no bias: `CopyTile<input(cb_partials, None, None, Block), D0>`. **(gate → D1)** broadcast: `UnaryBcast<BroadcastDim::Row, input(cb_gate_row, None, None, Row), D1>`; full: `CopyTile<input(cb_gate_tiles), D1>` (PerTile / PerTile). **(R → D2)** `CopyTile<input(cb_residual_tiles), D2>` (PerTile / PerTile). **(addcmul)** `Addcmul<DF, D2, D0, D1, D0>{scalar_bits}` (`D0 = D2 + scalar · D0 · D1`). **(pack)** `PackTile<output(cb_output_tiles, PerOuter, PerOuter), D0>`. | `cb_partials` (caller `wait_front(block_m·block_n)` before, `pop_front` after), `cb_bias_row` / `cb_gate_row` (caller waits `block_n` before, pops after), `cb_residual_tiles` / `cb_gate_tiles` (chain, per tile) | `cb_output_tiles` (`block_n` per tile row) | `cb_partials`, rows, R / G for this block all consumed |
| 5 (Perf 1) | `addcmul_epilogue_block` — **as implemented since Perf 1** | raw per-tile loop over `block_m × block_n` (one DEST tile set per output tile) | `addcmul_epilogue_fast` (compute kernel, raw LLK, justified at the site): gate → slot 2 (srcB row broadcast; full / fp32-to-DEST gate: copy), Z (+ bias: FPU row-broadcast add) → slot 0, R → slot 1 (reuses Z's copy init unless a bias or an UnpackToDestFp32 residual), SFPU `epi::addcmul_macro` (fp32 DEST: gate in LREGs, SFPLOADMACRO) / `addcmul_bcast_lreg2` (16-bit DEST) / `addcmul_full_imm` / `addcmul_macro_full` (full gate), pack slot 1. Replaces the eltwise_chain row above on every path (bit-identical outputs). | as above | as above | as above |
| 6 | `store_block` | row groups `sb_h × block_n` | dataflow | `cb_output_tiles` (wait / pop per batch) | output | — |

`Addcmul`'s `DF` is `DataFormat::Float32` when `fp32_dest_acc_en`, else `DataFormat::Float16_b` (it selects the DEST rounding of the result, `ckernel_sfpu_addcmul.h:54-60`). The 16-bit-DEST multi-K-block walk keeps the seed's `DEST16_NO_RELOAD` K-walk; its last K-block lands in `cb_partials` like every other walk.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | helper prerequisite | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles)` | `matmul_block_helpers.hpp:100-106` (Reverse mandatory: in0 → SrcB); chain caller-init contract `eltwise/api/chain.hpp:24-38` | — | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `matmul_block_helpers.hpp:358` (shape `:139`; `LastBlockTarget` `:62`; `OutputCBLayout` `:47`; interm `:307`) | `Interm`, `TileRowMajor`, `packer_l1_acc = true`, `KBlockInnerDimFn` | `cb_act_tiles`, `cb_weight_tiles`, `cb_partials` | `cb_partials` | `MatmulBlockShape` `in0_block_k`, `num_k_blocks`; subblocks via `sb_*` |
| `matmul_accumulate_block` (raw walk) | raw_api | `kw::matmul_accumulate_interm` | `kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:228` | seed, measured | same | `cb_partials` | same extents |
| `addcmul_epilogue_block` | helper | `compute_kernel_lib::eltwise_chain` | `eltwise/api/chain.hpp:620`; `IterationShape` `:146`; `InputTileMapping` `:257`; `BroadcastDim` `:330`; `input()` `:385`; `CopyTile` `:554`; `BinaryFpu` `:568`; `PackTile` `:588`; lane clamp `:505-507` | per Realization #5 | `cb_partials`, `cb_bias_row`, `cb_gate_row` / `cb_gate_tiles`, `cb_residual_tiles` | `cb_output_tiles` | `IterationShape::grid(block_m, block_n)`; `EPILOGUE_BLOCK_TILES` lanes |
| (gate row broadcast) | helper | `UnaryBcast<BroadcastDim::Row, …>` | `eltwise/broadcast/bcast.hpp:26` | Row | `cb_gate_row` | DEST D1 | — |
| (ternary) | helper | `Addcmul<DF, In0, In1, In2, Out>{value}` | `eltwise/ternary/ternary.hpp:26`; `ternary.inl:39-52` (calls `addcmul_tile<DF>`, `tt_metal/hw/inc/api/compute/eltwise_unary/addcmul.h:41`; SFPU body `ckernel_sfpu_addcmul.h:14-60`: `in0 + (value · in1) · in2` in fp32) | `In0 = D2` (R), `In1 = D0` (Z), `In2 = D1` (gate), `Out = D0` | DEST | DEST | — |
| line / stream multicast | helper | `McastArgs<>`, `sender().send()`, `receiver().receive()`; host `ttnn.Mcast` + configs | `mcast/kernel/mcast_args.hpp`; `mcast/host/mcast.hpp:96`, `:108`, `:115`, `:131` | — | — | receivers' `cb_act_tiles` / `cb_weight_tiles` | payload = one delivery |
| `load_kblocks`, `prefetch_epilogue_rows`, `stream_epilogue_rows`, `store_block` | raw dataflow API (no compute helper applies) | `TensorAccessor` + `noc_async_read_tile` / `noc_async_write_tile` + barriers / trids; `cb_pages_reservable_at_back` for the non-blocking prefetch | `tech_reports/tensor_accessor/tensor_accessor.md` | — | — | — | pages per delivery / row |

**Helpers considered and rejected for the epilogue.**

| Candidate | Mismatch (file:line) | Why it cannot express the epilogue |
|-----------|----------------------|------------------------------------|
| `add_bias_bcast_rows` (seed's bias epilogue) + `PostBiasFn` | `bias_add_helpers.hpp:59-64` (`NoPostBias::operator()(uint32_t out_subblock_num_tiles)`, MATH thread, tiles already in `DST[0..n-1]`); `Activation` is a packer-thread SFPU unary (`:116-120`) | the gate and residual tiles must be **unpacked** into other DEST slots inside the same window; the hook has no CB access and no unpack thread. The chain carries the whole epilogue (bias add included), so the bias helper is no longer used. |
| `matmul_block`'s `Activation` / `PostComputeFn` slots (fold into the last K-block's pack) | `matmul_block_helpers.hpp:296-300` (packer-thread unary; `PostComputeFn` is a MATH-thread hook on tiles already in DEST) | same: a unary on DEST cannot read R or G; and the K-walk subblock fills DEST (`sb_h·sb_w` up to 4 = all of fp32 DEST) |
| convenience `addcmul`-style one-liners (`eltwise/api/convenience.hpp`) | no ternary convenience with a row-broadcast operand and an FPU bias pre-add | the chain is the documented composition surface for this |

Raw-API entries kept from the seed (each measured; see `changelog.md`): `kw::matmul_accumulate_interm` (helper `matmul_block<…, Interm>` writes the DEST offset per output tile: ~1 FPU cycle per 16-cycle LoFi tile-K; 466 → 441 µs), `rx_split.hpp` split ack / wait (`ReceiverPipe::receive()` fuses ack with wait). Removed with their features: `SwiGluMul`, `SiluExact` / `GeluExact`, `unary_sfpu_act.hpp`.

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| bias | add (FPU) | `cb_partials`: All | `cb_bias_row`: Row0 (bias `(…, N)`: row 0 of each tile) | Row |
| gate load (broadcast) | copy with broadcast (`UnaryBcast`) | — | `cb_gate_row`: Row0 (gate `(N,)` / `[1.., 1, N]`) | Row |
| gate load (full) | copy | `cb_gate_tiles`: All | — | None |
| addcmul | ternary (SFPU, DEST) | Z (D0): All; R (D2): All | gate (D1): All after the broadcast | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Scalar in the program hash | a CT / define scalar gives a cache miss per value, and a cached program would keep the first call's scalar if it were not re-patched | `scalar_bits` is a runtime arg (count hashed, value re-patched every dispatch: `generic_op_device_operation.cpp` hashes `runtime_args.size()` only) |
| Residual / gate leading dims ≠ A's | `(6, 64, N)` for A `(2, 3, 64, K)`; a reader that recomputed pages from R's own shape would still be right, but one that used A's leading dims for a full gate's *shape checks* would refuse legal calls | contract compares folded rows (`prod(leading) · pad32(M)`), pages use the folded tile row only |
| Broadcast vs full gate at M = 1 / one tile row | a `(1, N)` gate with A `(1, K)` is "broadcast" (dim −2 == 1) — the same math as full; an `(8, 1, 32, N)` A with a full `(8, 1, 32, N)` gate must not be treated as broadcast | `tag_gate` keys on dim −2 == 1 *and* leading dims; the translated `rank4_batch8_one_tile_row` cache test pins it |
| Epilogue column order under bank placements | R1b-bank strides columns 8 apart and `bank_perm` permutes them; the seed reads the bias in that order | one column-map function used by every per-column read (Mechanism caps) |
| Epilogue DEST slot overflow | 3 slots × lanes; with `dst_full_sync_en` / 16-bit DEST more lanes are legal | rely on the chain's clamp; never hand-size `EPILOGUE_BLOCK_TILES` past `DEST_AUTO_LIMIT / 3` |
| fp32 partials / fp32 residual through srcA | srcA is tf32: the partials (bias FPU add / copy) and an fp32 residual lose mantissa | partials: as the seed (within the `(float32, True)` row); fp32 residual / gate: `UnpackToDestFp32` on their CBs (only CopyTile consumes them). If the chain's CopyTile mis-handles unpack-to-dest, drop it for R: tf32 R costs ≈ 4e-4 relative RMS, inside 0.0038 |
| Reader space starvation | the non-blocking prefetch must never block a K-delivery; the blocking stream after the last delivery must not run before the deliveries are pushed (compute needs them first) | prefetch uses `cb_pages_reservable_at_back` only; blocking reserves only after the block's last K-delivery |
| Tail split vs R stream on NoC0 | the reader both writes its output share and reads R during the epilogue | keep the tail split (measured on the seed); lamp `TAIL_NC_PCT = 0` |
| L1 budget with L1 residual / gate / output | L1-placed R or G consume per-core L1 before the solve | `l1_tensor_bytes_per_core` counts them (sharded: the largest shard) |
| Default output placement | must follow A (L1 A → L1 output), and a sharded A with K ≠ N gives an unusable default | `out_mc = memory_config or A.memory_config()`, as stock (stock refuses that call too) |
| Integer output dtypes | the packer converts DEST raw; int32 / uint32 under fp32 DEST must hold the result's fp32 bits | output CB format = the dtype; no conversion code; golden grades int32 / uint32 as float32 bits and the rest on spec only |
| Determinism | `test_regression.py` requires bit-identical repeats | no cross-core K combine; fixed per-core K order; the epilogue is per tile |
| Grid-dependent plans | 11×10 on p300c; other grids pick other regimes | everything derived from the device; plan-pinned tests use shapes stable on grids ≥ 8×8 |

## Seed port map (Phase 0)

| Seed item | Action | Reason |
|-----------|--------|--------|
| Signature `gen_minimal_matmul(input_tensor, weight_tensor, bias_tensor=None, *, fused_activation, config, memory_config, dtype, compute_kernel_config, fuse_swiglu)` | **Replace** with `(matmul_input_tensor, matmul_weight_tensor, scalar, addcmul_input_tensor1, addcmul_input_tensor2, bias_tensor=None, *, config, memory_config, dtype, compute_kernel_config)` | stock dit API |
| `default_compute_kernel_config()`, `_resolve_compute_config` | **Keep** (HiFi2, fp32 DEST, approx off; native config mapped) | same default as stock |
| axes `activation`, `a_input`; taggers `tag_a_input`, `classify_activation`, `unary_of` | **Remove** | not in this API |
| axes `gate_dtype`, `addcmul_memory`, `gate`; tagger `tag_gate`; `tag_alignment` on (A, B, gate) | **Add** | new TARGET |
| fused_activation: tuned silu / gelu, generic unary (`unary_sfpu.py`, `check_unary_sfpu.py`, `kernels/unary_sfpu_act.hpp`, `SiluExact` / `GeluExact`, packer-thread `Activation` init) | **Remove** | stock refuses an activation with the addcmul |
| swiglu (`kernels/…_swiglu_sfpu.hpp`, B column permutation, R1b-bank partner exchange, `cb_xchg`, `xchg_plan`, `BANK_LOCAL_SWIGLU_*`, swiglu `q_n_min`) | **Remove** | `fuse_swiglu` gone |
| A as `[prefix, suffix]` (`a_segments.hpp` two-segment path, `GM_A_SEG_OWN_ACC`, segment table) | **Remove** (keep a single-tensor A read) | A is one tensor |
| epilogue-none paths (identity drain, `NONE_RAW_WALK` drain, chunked finish `chunk_finish*`, the R1a stream_out tail walk, `cmp_finish` / `cmp_chunk_copy` / `cmp_out_tail` zones) | **Remove** | every call has an epilogue pass now |
| bias epilogue `add_bias_bcast_rows` | **Replace** by the bias element inside the addcmul chain (#5) | the bias must share the epilogue's DEST window |
| `make_epilogue` / act codes | **Replace** with CT flags `has_bias`, `gate_full` and RT `scalar_bits` | — |
| `cb_partials` allocation `use_partials` | **Change**: always allocated | always an epilogue pass |
| `_footprint`, `split_cost_terms`, `l1_cb_budget`, `_split_memo` key | **Extend** (R / G / row terms, `EPILOGUE_CYCLES_PER_TILE`, trailing epilogue traffic, S5, L1 R / G tensors, gate kind + R / G tile bytes in the memo key) | Blocking Model |
| reader: bias row read (+ R1e tail) | **Extend** to the broadcast gate row (same function, same column map) and add the R / full-G prefetch + stream | Dataflow |
| R1, R1a (fixed, prefetch, split lines, ramp), R1b, R1b-bank (sans exchange), R1e, R1g, R1f (parked), STREAM_GUARD, tail split, split cost model, L1 solve, operand-aware subblocks, raw K-walk, `DEST16_NO_RELOAD`, sharded / L1 placements through accessors | **Keep** | measured perf work; every one applies |
| `perf_instrumentation` zones | **Keep** `cmp_matmul`, `cmp_epilogue`; add `rd_residual` (reader R stream) | profiling the PERF FOCUS cases |
