# Operation Design: g1_linear

> Rewritten for g1_linear's own API (tt-metal #66960, Phase 1 of #65058). The seed was genify_matmul (#65149 / #65150). The Blocking Model, regimes and measured perf work below are the seed's wherever this op's API can reach them. Rows the API cannot reach are listed as `rejected` in the regime table, and their code is removed (see "Seed code removed"). `changelog.md` holds the seed's measurement history; the refinement numbers quoted here ("Refinement 15", "Perf 2 (t2)") refer to its entries.

## Overview

| Field | Value |
|-------|-------|
| Classification | fused: tiled matmul plus a per-element epilogue (row bias, then activation), in one device program |
| Goal | Replace stock `ttnn.linear` for one chip's share of Qwen3.8-27B (decode projections and LM head in `dram_sharded`; prefill at M = 128 in `interleaved`, A in L1 or DRAM) and FLUX.2-dev (timestep / guidance MLPs). There is one public entry point. The op picks its own work split, blocking and data movement from the shapes, dtypes, placement and device grid. Each call is exactly one `ttnn.generic_op` dispatch. |
| Math | `A' = transpose_a ? A^T(last two dims) : A` with shape (..., M, K). `B' = transpose_b ? B^T : B`, either shared (K, N) or batched (..., K, N). `Y[..., m, n] = Σ_k A'[..., m, k] · B'[(...,) k, n]`. `Z = Y + bias[n]` (bias optional). `out = act(Z)`, where act ∈ {identity, relu = max(z, 0), silu = z·σ(z), gelu = z·Φ(z), the exact erf form} |
| References | `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template,ttnn-cb-memory-fundamentals}.md`; `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers.hpp,bias_add_helpers.hpp,sfpu_activation_helpers.hpp,dest_helpers.hpp,mcast/}`; `tt_metal/hw/inc/api/compute/transpose.h`; `eval/golden_tests/g1_linear/{feature_spec,helpers,axes}.py`; `eval/op_template.py`; catalog `ttnn/ttnn/operations/examples/master.md` (entries below) |

### Catalog entries that set knobs

| Entry | Finding used | Knob it sets |
|-------|--------------|--------------|
| `matmul_output_subblock` | An 8-tile subblock runs 1.46× faster than 1×1. Under fp32 DEST (4 tiles), 1×4 or 2×2 gets ≈1.40×. Only the area matters. | Subblock quantum `q_n ≤ Q_N_MAX = 4` on `core_n_tiles` |
| `double_buffer` | Throughput is flat from 4 to 64 tiles per batch at buffer depth 2× block. 1-tile blocks are bad. | `depth_act` = `depth_weight` = 2 (R1/R1a); `BLOCK_K_FLOOR = 8` |
| `trid_double_issue` | A depth of 3–4 blocks in flight pays when DRAM binds; ×2 only ties. | R1b rings `ACT_STREAM_DEPTH = 4`; R4 `DS_B_AHEAD` lamp |
| `compute_block_size` | Fixed cost is ≈320 ns per pass; coarser blocks give up to 1.65×. | Block = whole per-core region by default |
| `mcast_topology` | A 2-D split multicasts A along rows and B down columns: 1.9× on BH. | R1a |
| `shared_input_reuse` | One injector plus a broadcast gives 1.7×. | R1b (A broadcast), R1e (B broadcast) |
| `noc_placement` | Use row-wise core lines; reads on NoC0, writes on NoC1. | Core enumeration; reader/writer NoC |
| `split_reader` | A second DM RISC helps when one is issue-bound. | A rounds on the writer RISC (R1b, R4, R1a split lines) |
| `read_coalescing`, `bank_stagger` | Contiguous same-bank pages read in one call: 3.2×. Staggering the start bank: 1.0–1.3×. | R1b-bank runs, R4 coalesced bank reads; K-walk stagger lamp |
| `compute_fusion` | Fuse SFPU epilogues on the matmul output; no DEST-reuse ahead of an FPU op. | Activation fused into the final pack (packer thread), never a second pass |
| `width_split` | When Mt is small, split along N. | `grid_m = 1` factorizations for M ≤ 128 |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor_a` (A) | ttnn.Tensor | yes | rank ≥ 2, TILE. Stored as (..., M, K), or (..., K, M) with `transpose_a` | — | address RT |
| `input_tensor_b` (B) | ttnn.Tensor | yes | rank ≥ 2, TILE. Stored as (K, N), or (N, K) with `transpose_b`. Shared (2-D, or every leading dim 1) or batched (leading dims, left-padded with 1s to A's rank, equal to A's leading dims) | — | address RT; `weight_batch_stride` RT |
| `bias` | ttnn.Tensor \| None | no | shape (N,), (1, N), (1, 1, N) or (1, 1, 1, N); interleaved in DRAM or L1; its own dtype | None | address RT; presence CT (`has_bias`) |
| `transpose_a` | bool | no | — | False | reader page map CT + compute `transpose_act` CT |
| `transpose_b` | bool | no | — | False | reader page map CT + compute matmul `transpose` CT |
| `memory_config` | ttnn.MemoryConfig \| None | no | interleaved: DRAM or L1 interleaved. dram_sharded: L1 WIDTH_SHARDED, with or without a shard spec | None → DRAM interleaved (interleaved); the op's own spec (dram_sharded) | — |
| `dtype` | ttnn.DataType \| None | no | bfloat16 / bfloat8_b / float32 | A's dtype | output CB format |
| `program_config` | any ttnn matmul program config \| None | no | accepted. Only `.fused_activation` is read; it is the activation when set | None | — (never an input to the plan) |
| `activation` | None \| str \| ttnn.UnaryWithParam | no | canonical names below | None | compute CT `activation` |
| `compute_kernel_config` | ttnn.ComputeConfigDescriptor \| None | no | any fidelity / approx mode; `fp32_dest_acc_en` bool | `default_compute_kernel_config()` = (HiFi4, fp32_dest_acc_en=True, math_approx_mode=False) | compute kernel config |
| `core_grid` | ttnn.CoreGrid \| None | no | accepted, ignored | None | — |

**Exports from `ttnn.operations.g1_linear`:** `g1_linear`, `default_compute_kernel_config`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate`. `eval/golden_tests/g1_linear/axes.py` imports `INPUT_TAGGERS` and `default_compute_kernel_config`. Both the op and the golden tagger resolve `None` through that one factory.

### Activation canonicalization (mirrors `axes.py::canonical_activation`)

| Given | Canonical name |
|-------|----------------|
| `None` | `"none"` |
| a string | `s.lower()`: `"relu"`, `"silu"`, `"gelu"` are in TARGET. Any other string (`"gelu_approx"`, `"relu6"`, …) keeps its own name, which is outside TARGET. |
| `UnaryWithParam(RELU)` / `(SILU)` | `"relu"` / `"silu"` |
| `UnaryWithParam(GELU, 0.0)` (parameter present and == 0) | `"gelu"` (exact erf GELU) |
| `UnaryWithParam(GELU)` with no parameter, or a non-zero one | `"gelu_approx"` (outside TARGET) |
| any other `UnaryOpType` | `op_type.name.lower()` (outside TARGET) |

The effective activation is `program_config.fused_activation` when that is set, else `activation=`. If both are set, that is a contract `ValueError`.

### Validation order (entry point)

| Step | Check | Raises |
|------|-------|--------|
| 1 | Contract checks, in this order: A or B has rank < 2. `A'[-1] != B'[-2]` (transposes applied). B is neither shared nor batched-equal. `bias.shape[-1] != N`. An activation is given both as `activation=` and as `program_config.fused_activation`. | `ValueError` |
| 2 | `validate()` builds the axes (table below), runs the SUPPORTED per-axis check, then EXCLUSIONS | `UnsupportedAxisValue` / `ExcludedCell` (both `NotImplementedError`) |
| 3 | Placement layout gates, after `validate()`: dram_sharded shard geometry (A all rows per shard, B one column shard per bank, a requested output spec as in Output). A sharded `memory_config` on the interleaved placement. A `dtype` outside {bf16, bf8b, fp32}. B or bias not in TILE layout. | `UnsupportedAxisValue` |

The contract checks come **before** the support gate. A bias of the wrong width must raise `ValueError`, not `NotImplementedError`. A value outside SUPPORTED is always a support refusal, never a `ValueError`. That includes an unknown activation name, a non-row bias, and a sharded A over an interleaved B.

### Registry axes (names exactly as in feature_spec TARGET)

| Axis | Derived from | TARGET | Phase 0 SUPPORTED |
|------|--------------|--------|-------------------|
| `dtype` | A's dtype | bf16, bf8b, fp32 | bf16, bf8b, fp32 |
| `weight_dtype` | B's dtype | bf16, bf8b, bf4b | bf16, bf8b, bf4b |
| `layout` | A's layout | TILE | TILE |
| `fp32_dest_acc_en` | resolved compute config | True, False | True, False |
| `placement` | `"interleaved"` if A and B are both INTERLEAVED (DRAM or L1). `"dram_sharded"` if A is L1 WIDTH_SHARDED and B is DRAM WIDTH_SHARDED. Otherwise `"other"`. | interleaved, dram_sharded | interleaved, dram_sharded |
| `bias` | `"none"`; `"row"` if the bias is interleaved and has shape (N,) / (1, …, 1, N) with rank ≤ 4; otherwise `"other"` | none, row | none, row |
| `activation` | the canonical name above | none, relu, silu, gelu | none |
| `transpose` | `tag_transpose`: `inputs[2]` if present, else `"none"` (`"a"`, `"b"`, `"ab"`) | none, a, b | none |
| `alignment` | `tag_alignment` on the logical M, K, N (transposes applied). `"tile_aligned"` if all are % 32 == 0; otherwise the first non-aligned of K, N, M | tile_aligned, m_non_aligned | tile_aligned, m_non_aligned |
| `weight_batch` | `tag_weight_batch`: `"batched"` if any of B[:-2] > 1 | single, batched | single, batched |

`validate()` builds the tagger input as `(list(A.shape), list(B.shape), transpose_tag)`, using the stored shapes. With transpose "a": M = A[-1] and K = A[-2]. With "b": N = B[-2].

| EXCLUSIONS (op-side) | Reason |
|---|---|
| `{"dtype": ttnn.float32, "fp32_dest_acc_en": False}` | Precision convention. Permanent. |
| `{"placement": "dram_sharded", "weight_batch": "batched"}` | No model uses it. Permanent. |

INVALID (feature_spec, informational): `{dram_sharded, transpose a}` and `{dram_sharded, transpose b}`. **Structural impossibilities:** none to add.

## Tensors

### Input

| Property | A | B | bias |
|----------|---|---|------|
| Shape | (..., M, K); (..., K, M) when `transpose_a` | (K, N) / (N, K) when `transpose_b`; batched (..., K, N) / (..., N, K) | (N,) / (1, N) / (1, 1, N) / (1, 1, 1, N) |
| Dtype | bf16 / bf8b / fp32 | bf16 / bf8b / bf4b | any of bf16 / bf8b / fp32 (its own CB format) |
| Layout | TILE | TILE | TILE |
| Memory | interleaved DRAM or L1; L1 WIDTH_SHARDED over K (dram_sharded, untransposed only) | interleaved DRAM or L1; DRAM WIDTH_SHARDED, one column shard per bank (dram_sharded, untransposed only) | interleaved DRAM or L1 |

### Output

| Property | Value |
|----------|-------|
| Shape | `torch.broadcast_shapes(A'.shape[:-1] + (N,), bias.shape)`. A bias of higher rank only prepends 1s. The pages are identical; only the logical shape gains leading 1s, with no data movement. |
| Dtype | `dtype`, or A's dtype when `dtype` is None |
| Layout | TILE |
| Memory | Interleaved placement: `memory_config` (DRAM or L1 interleaved), default DRAM interleaved. dram_sharded: L1 WIDTH_SHARDED. With no spec (None, or `L1_WIDTH_SHARDED_MEMORY_CONFIG`), the op builds `ShardSpec(bank workers in bank order, [M_pad_total, out_sw·32], ROW_MAJOR)`. With a spec, it uses **exactly that spec**: it must be L1 WIDTH_SHARDED with shard height == `M_pad_total` (all rows per shard) and shard width % 32 == 0, else `UnsupportedAxisValue`. |

`M_pad_total = prod(lead) · img_m_tiles · 32`. Allocation: `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, TILE_LAYOUT, device, out_mc)`. Dispatch: `ttnn.generic_op([A, B, (bias), out], descriptor)`, with the output last. This is exactly one dispatch on every path.

### Seed code removed (unreachable by this API)

| Seed feature | Why it goes |
|---|---|
| `swiglu` and `addcmul` epilogues; `g1_linear_swiglu_sfpu.hpp`; the swiglu partner exchange (`GM_SWX`, `CB_XCHG`, `xchg_*`); `cb_gate_row`, `cb_residual_tiles` | No swiglu / gate / residual in the signature |
| Split output (`chunks`, `out_chunks.hpp`) and A as K segments (`a_segments.hpp`) | Not in the signature |
| R2 / R2a `height_sharded`, R3 / R3a `block_sharded`, `cb_act_shard`, the sharded-B channels (`sharded_b_*`, `BS_*`) | Sharded A over interleaved B is placement `"other"`, outside TARGET (a support refusal) |

Everything else in the seed is kept: R1, R1a (+ split lines), R1b (+ bank-local), R1d, R1e, R4, the split cost model, the raw K-walk, the head ramp, and the tail-write policy.

### Phase 0 delta from the seed (what the implementer changes)

| Item | Change |
|------|--------|
| Signature | exactly stock `ttnn.linear`'s parameters (Parameters table). `program_config` / `core_grid` are accepted; only `fused_activation` is read. |
| Contract + axes | the new contract checks, activation canonicalization, `tag_transpose`, logical-dim `tag_alignment`, the A-and-B placement rule, the `bias` axis |
| Epilogue CT args | `has_bias` + `activation` replace the seed's `epilogue` enum. Phase 0 exercises `(0, none)` and `(1, none)`. `(1, relu)` is the seed's bias_relu code path. |
| Bias | (N,) / (1, …, N) rows of rank ≤ 4; the output's logical shape is `broadcast_shapes(...)` |
| dram_sharded output | honor a requested shard spec through the accessor-write path |
| Removal | the "Seed code removed" table |
| Not in Phase 0 (refinements, designed below) | activations relu / silu / gelu (the epilogue table), transposes (page maps + `transpose_act_kblock`) |

---

## Blocking Model

### Tile geometry (alignment-aware, per image)

| Symbol | Definition |
|--------|-----------|
| `lead` | `A'.shape[:-2]`; empty for rank 2 |
| `img_m_tiles` | `ceil(M / 32)`, per image. Each image is tile-padded on its own; with `transpose_a` the stored image is (K, M), padded per image on both dims. |
| `tensor_k_tiles` | `ceil(K / 32)` (K % 32 == 0 in TARGET) |
| `tensor_n_tiles` | `ceil(N / 32)` |
| `tensor_batches` | `prod(lead)` for a batched B; **1** for a shared B (the leading dims fold into m) |
| `tensor_m_tiles` | `prod(lead) · img_m_tiles` for a shared B (folded); `img_m_tiles` for a batched B |
| logical → page maps (reader CT `transpose_a` / `transpose_b`) | A, untransposed: `page_A(b, r, k) = (b·tensor_m_tiles + r)·tensor_k_tiles + k`. A, transposed: for logical row r = (image i, row-tile m), `page_A = (i·tensor_k_tiles + k)·img_m_tiles + m`. B, untransposed: `b·weight_batch_stride + k·tensor_n_tiles + n`. B, transposed: `b·weight_batch_stride + n·tensor_k_tiles + k`. Output: `(b·tensor_m_tiles + r)·tensor_n_tiles + n`. Here `weight_batch_stride = tensor_k_tiles·tensor_n_tiles` for a batched B and 0 for a shared B. |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| batch `b` | **independent**: out[b] depends only on A[b] and B[b]. Under a shared B it folds into `m`, because B does not vary along it. | `block_batches` | `core_batches` (the whole per-core batch range). For a shared B the extent is 1: the axis is folded, not collapsed. | `choose_blocking()` → compute CT `block_batches` (= `MatmulBlockShape.batch`) | `grid_b` (R1d) | knob-turn (built: R1d) |
| m (rows of A' / out) | **independent**: an output row uses only its own A' row. **Reuse-shared w.r.t. an N split**: B does not vary along m. | `block_m_tiles` | `core_m_tiles` (whole per-core range) unless the L1 solve shrinks it | `choose_blocking()` → CT `block_m_tiles` | `grid_m` | knob-turn (extent). The B column multicast is a scheme-change (built: R1a; R1e for M-only splits) |
| n (cols of B' / out) | **independent**: an output column uses only its own B' column. **Reuse-shared w.r.t. an M split**: A does not vary along n. | `block_n_tiles` | `core_n_tiles` (whole per-core range, quantized to `q_n`) unless the solve shrinks it | `choose_blocking()` → CT `block_n_tiles` | `grid_n`; on R1b-bank, bank-run units; on R4, bank slices | knob-turn (extent). The A broadcast is a scheme-change (built: R1a rows, R1b, R4) |
| k (reduction) | **dependent**: every output element sums over all of K | `block_k_tiles` (derived `num_k_blocks`, `last_block_k_tiles`) | `tensor_k_tiles` (one resident K-block) if it fits. Otherwise the largest that fits with `block_k_tiles ≥ BLOCK_K_FLOOR` (clamped to `tensor_k_tiles`), balanced over `num_k_blocks`. R1b/R4 cut K into rounds for the A broadcast (see their rows). | `choose_blocking()` / `choose_dram_sharded_blocking()` → CT `block_k_tiles`, `num_k_blocks`, `last_block_k_tiles` | **not split across cores**. This is a decision: every output tile's K-sum stays on one core, so repeated calls are bit-identical without a combine (`test_regression.py`). | scheme-change (R1c, deferred) |
| out-subblock (inside a block) | not a blocking axis: the helper's DEST decomposition | derived `sb_h`, `sb_w` | `choose_subblock()`: the largest legal area ≤ `dest_limit` (4 for fp32 DEST, 8 for 16-bit, matching `DEST_AUTO_LIMIT`), operand-unpack aware (`SUBBLOCK_UNPACK_AWARE`) | host, from `block_*` + `fp32_dest_acc_en` | — | none (tuning) |

**Intermediate data, re-tabled.** The K-accumulated block (`cb_partials`), the biased block and the activated output have the same (b, m, n) axes as the output. Each is produced and consumed **on the core that owns the block**. With `transpose_a`, the transposed A K-block (`cb_act_transposed`) has the same (m, k) axes as `cb_act_tiles` and is likewise produced and consumed on the core that owns the block. No stage runs on one core while the rest wait. The injectors of R1a/R1b/R1e/R4 are a **communication role**: they compute their own block like every other core, and the role rotates (R1b-bank, R1a split lines, R4) or is staggered (R1a fixed).

### Epilogue (bias then activation, on the accumulated block, before the pack)

Two compute CT args: `has_bias` ∈ {0, 1} and `activation` ∈ {none, relu, silu, gelu}. Every activation runs on the **final pack** of the accumulated block (the packer thread). It never runs on a spilled partial, and there is never a second pass over the output.

| bias | activation | Last-K-block target | Epilogue block op | Where the nonlinearity is applied |
|------|-----------|--------------------|-------------------|-----------------------------------|
| none | none | `Out` | — | — |
| none | relu | `OutWithRelu` + a `PostKBlockFn` disarm (raw walk: PACK_RELU around the streamed copy) | — | PACK_RELU on the final pack (`matmul_block_helpers.inl:129`) |
| none | silu / gelu | `Out` + `Activation = SiluActivation` / `GeluActivation<0>` (raw walk: the same Activation on the streamed copy) | — | packer-thread SFPU on the last K-block only (`matmul_block_helpers.inl:397-402`) |
| row | none | `Interm` | `add_bias_bcast_rows<RowBroadcast, TileRowMajor>` | — |
| row | relu | `Interm` | same, with `pack_relu_config(ReluConfig::zero())` before and `::none()` after (the seed's bias_relu) | PACK_RELU on the biased pack |
| row | silu / gelu | `Interm` | `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, SiluActivation / GeluActivation<0>>` | packer-thread SFPU after the bias add |

**As built (Refinement 2).** The raw bias-free walk (`NONE_RAW_WALK`) carries the activation on its streamed identity copy of the last K-block, which *is* the accumulated block's final pack: `kw::copy_tiles<…, Activation>` swaps `tile_regs_wait` for `apply_activation_from_pack` (silu / gelu), and `out_relu` arms PACK_RELU around each row group's copy only. So the host gate no longer looks at the activation; a no-bias activation takes whichever walk `none` would. On the helper walk, `OutWithRelu` arms PACK_RELU at the last K-block and never disarms it, so a `PostKBlockFn` disarms it after the last K-block (else the next block's / batch's spills are clamped); under transpose_a the `transpose_act_kblock` PreKBlockFn runs *after* the arm, so it disarms around its own packs and re-arms. Measured (4096×3072×3072, bf16 × bfp8, HiFi2, 110 cores): relu raw 341.3 vs helper 359.1 µs (= none: 341.8 / 360.7); silu 434.6 / 429.3; gelu 543.7 / 538.9 — silu / gelu are bound by the packer-thread SFPU payload (exact-erf GELU on fp32 DEST: a degree-16 rational + reciprocal), not by the walk. A bias cell keeps the seed's raw Interm walk (`kw::matmul_accumulate_interm`) followed by the bias helper. `ActivationInitHelper<…>::init()` is called once at boot, after `compute_kernel_hw_startup` (the caller's job, `matmul_block_helpers.hpp:106`).

### Transposes (reader page map + compute in-tile transpose)

| Operand | Tile order | In-tile transpose | Blocking change |
|---------|------------|-------------------|-----------------|
| B (`transpose_b`) | The reader reads logical tile (k, n) from stored page `n·tensor_k_tiles + k` (+ batch stride). The R1a/R1b/R1e injectors use the same page map. | `matmul_block<transpose=true>` transposes in1 in the unpacker (`matmul_block_helpers.hpp:277, 340`). The raw K-walk passes the same flag to its `matmul_block_init` / LLK call. | none |
| A (`transpose_a`) | The reader (or the A injector) reads logical tile (r, k) from `page_A` transposed (above). | Compute block op `transpose_act_kblock`: per K-block, `cb_act_tiles` → `cb_act_transposed` through `transpose_init` / `transpose_block` (`api/compute/transpose.h:37, 188`). It runs as the matmul's `PreKBlockFn` with `InitMode::ShortAfterPreKBlock`, so the helper restores matmul state (`matmul_block_helpers.hpp:183-193`). in0 is bound to `cb_act_transposed`. | One extra CB (Circular Buffers). It is a phase addition: the loop nest is unchanged. |

**Built (Refinement 1).** The page maps live in one header (`kernels/operand_pages.hpp`, host defines `GM_TRANSPOSE_A` / `GM_A_IMG_M_TILES` / `GM_TRANSPOSE_B`; absent when untransposed, so untransposed plans compile the Phase 0 kernels). The raw K-walk carries `transpose_b` (its inits take the flag; the replayed MVMUL sequence is the same) but not `transpose_a`: it has no PreKBlockFn hook, so `kwalk_expressible` is false under `transpose_a` and the helper walk carries those cells (bias included), with `compact_a` off.

**R4 with a batched weight (Refinement 1).** The batch axis is independent, so R4 walks it as an outer loop: `nb_b = tensor_batches` batches of `nb_m = img_m_tiles / block_m` row blocks (block_m divides one image's rows, so no block straddles two batches' B). The A round for (batch, row block) multicasts shard row block `bb·nb_m + mb`; the B ring's K-block j reads batch `j / (nb_m·num_k_blocks)` at `+ batch·weight_batch_stride` pages.

A transposed B is never bank-local: R1b-bank's units are runs of consecutive same-bank pages of one K row, which only exist for an untransposed B. A transposed A keeps the bank-local split, because A is broadcast either way. Both transposes are INVALID for dram_sharded. Every other interleaved regime expresses them through its page map. Transposes appear only in stock tests, not in model calls, so their perf is not a target.

### Work-split rule (core-assignment, host `choose_split()`, the seed's cost model)

`grid = device.compute_with_storage_grid_size()` and `C = grid.x · grid.y`. The DRAM bank count is `device.dram_grid_size().x`, and the bank workers come from `get_optimal_dram_bank_to_logical_worker_assignment(device, NOC_0)`. Nothing is hardcoded to a board.

- **Candidates.** `(grid_b, grid_m, grid_n)` with `grid_b·grid_m·grid_n ≤ C`, each factor ≤ its extent. A 2-D split must map onto a physical rectangle (either orientation), which keeps the line multicasts expressible. A 1-D split may be a flat list of up to C cores. On top of these, the **bank** candidates (`bank_candidates()`, R1b-bank) apply when `bank_eligible()` holds.
- **Per candidate.** `core_* = ceil(extent / grid_*)`, with `core_n_tiles` rounded up to `q_n = min(Q_N_MAX, pow2_floor(ceil(tensor_n_tiles/grid_n)))` (row-aware on 1-D splits, `Q_N_ROW_AWARE`). Every candidate is blocked (`choose_blocking()`).
- **Ranking.** Candidates are ranked by `split_cost` = max(padded K-walk at `tile_k_cycles` × fidelity passes, aggregate operand + output bytes / DRAM rate, busiest core's reads / one core's read rate, busiest core's writes / one core's write rate), including the regime's own terms: injector throughput, the per-round A floor (`BANK_LOCAL_ROUND_CYCLES`), and multicast groups. Ties go to traffic, then W, then core count. The traffic terms include the block re-reads (`nb_n`, `nb_m`) that the L1 solve adds, so the split ranking sees the extent decision (`blocking-model.md` §4).
- **Exclusions.** `program_config` and `core_grid` are not inputs to this rule.

Cores are enumerated row-wise (`row_wise=True`, `noc_placement`). On the edges, ragged regions run the **nominal** block. The reader skips out-of-range pages and the writer skips out-of-range tiles.

### L1 solve (extent values, host `choose_blocking()`)

The inventory comes first (`l1_ledger.md`). The R1 family has four irreducible streaming CBs: A, B, `cb_partials` (only when `num_k_blocks > 1` or `has_bias`), and the output. Epilogue and transpose cells add `cb_bias_row` and `cb_act_transposed`. A solve is still unavoidable: `tensor_k_tiles` spans 1…≈200 in the model set (more in stock tests), and per-core regions span 1…≈300 tiles, so no fixed extent is both legal and coarse. The solve keeps the seed's order:

| Step | Rule |
|------|------|
| S1 | Whole region, `block_k_tiles = tensor_k_tiles`. Accept if `F ≤ budget`. A one-block walk that K can split takes `SINGLE_WALK_K_BLOCKS = 2` K-blocks, so the depth-2 operand CBs overlap the read with compute. |
| S2 | Whole region with `cb_partials`: `block_k_tiles` is the largest that fits, ≥ `BLOCK_K_FLOOR`, balanced over `num_k_blocks`. Under 16-bit DEST, `block_k_tiles ≤ DEST16_BLOCK_K_MAX = 8` (precision cap: a bf16 in-DEST running sum swamps small addends, so the cross-K sum goes to `cb_partials`). |
| S3 | Shrink the output block `(nb_m, nb_n)` to minimize re-read bytes (ties go to the larger block), then grow `block_k` as in S2. |
| S4 | If not even the minimum block fits, raise `RuntimeError` naming the budget. No INPUTS / LOOSE_CASES shape reaches it: the minimum footprint is < 100 KB. |

`budget = min(lowest allocated L1 block offset, bank − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES`, where `l1_tensor_bytes_per_core` covers this op's L1-resident tensors: an L1-interleaved A, B, bias or output costs `ceil(pages / C)·page`, and the dram_sharded A shard and output shard cost their shard bytes. The lowest-allocated-block rule is the seed's verifier fix: a freed tensor above a live one leaves a hole. A dram_sharded A already occupies L1, so its shard is deducted before any CB is sized.

**Every knob is a parameter, each defined once.** All `block_*`, `depth_*`, `num_k_blocks`, `sb_*`, the grid and the injector count are computed once on the host (`Blocking`, `GridChoice`, `DramShardedTopology`). CB page counts and kernel CT/RT args derive from those same fields. Kernel loops run over CT/RT trip counts (`for (block_idx = 0; block_idx < num_blocks_this_core; ++block_idx)`, `for (kb = 0; kb < num_k_blocks; ++kb)`). No tensor dimension is baked into a kernel.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_act_tiles` | `depth_act` | 2 (R1/R1a); `ACT_STREAM_DEPTH = 4` on R1b K-walks (≥ `ACT_STREAM_MIN_DEPTH = 3`); `ACT_STREAM_HEAVY_A_DEPTH = 3` (both rings, same blocking) on an A-heavy, B-bound R1b-bank walk (`act_heavy`, Refinement 3); `DEPTH_ACT = 2` on R4, `DS_TAIL_DEPTH_ACT = 3` on a tail-bound R4 walk under the K tail split (Refinement 4) | Read/multicast of K-block kb+1 overlaps the multiply of kb. On R1b, three K-blocks of slack between the slowest core's B read and the next broadcast. |
| `cb_weight_tiles` | `depth_weight` | 2; 4 on R1b K-walks; R4 `DS_DEPTH_WEIGHT = 2` with `DS_B_AHEAD = 1` trid in flight | B stream overlap. This is the binding stream on every PERF FOCUS shape. |
| `cb_output_tiles` | `depth_out` × `OUT_WRITE_BATCH_ROW_GROUPS` | 2 × 1 row group | Compute packs row group r+1 while the writer drains r |
| `cb_partials` | none: exactly one block (mechanism cap) | 1 block | — |
| `cb_bias_row` | none: one N-block row per block | 1 row | — |
| `cb_act_transposed` | none: one K-block, written and read by compute within the same K-block | 1 K-block | — (producer and consumer are the same thread sequence; a second slot buys nothing) |
| `cb_act_stage` / `cb_weight_stage` (R1a split lines) | none: one K-block of private staging per injector | 1 | — |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST half-sync capacity (fp32 DEST halves it) | `sb_h·sb_w ≤ DEST_AUTO_LIMIT` (`dest_helpers.hpp:103`) | `choose_subblock()` with `dest_limit` 4 / 8 | DEST overflow: corrupt tiles (ASSERT under `--dev`) |
| Subblock grid tiles the block | `sb_h ∣ block_m_tiles`, `sb_w ∣ block_n_tiles` | `block_n_tiles` quantized to `q_n`; subblocks chosen among divisors | missing or duplicated output tiles |
| Packer L1 accumulation, TileRowMajor | `cb_partials` capacity == `block_m_tiles·block_n_tiles` **exactly** | allocate exactly one block | accumulation lands at shifting addresses: wrong sums |
| Ragged last K-block | `last_block_k_tiles ≤ block_k_tiles` | `LastKBlockInnerDim` returns the valid width; the reader pushes the nominal count | stale K tiles summed into every output |
| `matmul_block` `transpose` flag | transposes **in1 only** (`matmul_block_helpers.hpp:277`) | `transpose_a` gets its own pre-pass (`transpose_act_kblock`) | A' silently used untransposed |
| In-tile transpose of a block-float tile | `cb_act_transposed` page format ≠ bfp. A bfp8 tile shares one exponent per 16-element face row; transposing regroups the rows, so repacking would re-quantize. | `cb_act_transposed` format = Float16_b for bf16 / bf8b A, Float32 for fp32 A | extra quantization error on bf8b A |
| `In0SourceFn` same-format invariant (`matmul_block_helpers.hpp:214-218`) | the A source cannot switch to a CB of another format | with `transpose_a`, in0 is **bound** to `cb_act_transposed` (no source switching) | wrong unpack format |
| Packer activation set (`sfpu_activation_helpers.hpp:77-81`) | contains SILU and GELU, but no RELU | relu via `OutWithRelu` / `pack_relu_config` | static_assert |
| Chain `Gelu<>` element is the **fast** GELU (`eltwise/unary/activations.inl:43-46` → `gelu_tile_init()` with default `fast_and_approx = true`, `api/compute/eltwise_unary/gelu.h:17`) | gelu must be the exact erf form | `GeluActivation<0>` (accurate: `gelu_tile_pack<false>`, erf-based, `ckernel_sfpu_gelu.h:299-308`); never the chain `Gelu<>` | the approximate GELU (a different activation) |
| Bank-local runs (R1b-bank) | units = consecutive same-bank pages of one K row | `bank_eligible()` also requires an untransposed B in DRAM interleaved with a shared B | wrong B columns per core |
| R4 A K-block contiguity | a shard core's K-block is one contiguous run of its row-major shard; `block_k = a_shard_k_tiles / s` | `s > 1` only with `block_m_tiles == 1` | wrong A operand |
| R4 in-place output | zero-copy `cb_output_shard` only when the core owns that output shard and `block_n == out shard width` (the op's own spec, C = 1) | otherwise `cb_output_tiles` + writes through the output's sharded `TensorAccessor` (C > 1, or a requested spec) | row groups corrupt the shard |
| `matmul_block` interm placeholder | `num_k_blocks == 1` without bias: pass `cb_output_tiles` as `interm_buf` (`matmul_block_helpers.hpp:307-314`) | host omits `cb_partials` | packer configured for the wrong format |

### Regimes

Selection order: placement (from the tensors) → `choose_split()` outcome → sub-mode predicates. Every built row shares one compute kernel family (matmul walk + epilogue) and one reader/writer pair. They differ only in the operand **source** and the core set.

| Regime | Status | Predicate | Block | Data movement vs. minimum (DRAM: A, B, bias once; out once) | What a bigger block buys |
|--------|--------|-----------|-------|-------------------------------------------------------------|--------------------------|
| **R1 `interleaved_out_split`** | **built** (stepping stone; every interleaved cell falls back to it) | `placement == "interleaved"` and no sub-mode below applies | `block_batches × block_m_tiles × block_n_tiles`, K-walk `num_k_blocks × block_k_tiles` | A crosses DRAM `grid_n'·nb_n` times and B `grid_m'·nb_m` times (per-core reads, no cross-core reuse). Out once. | Fewer re-reads (`nb_*` → 1). Per K-block: one handshake and one barrier per operand, one partial pack. Per block: one `matmul_block_init`. |
| R1a `interleaved_2d_mcast` (+ split lines) | **built** | R1 split with `grid_b' == 1`, `grid_m' > 1`, `grid_n' > 1`, rectangle placement, and `block_k·max(block_m·a, block_n·b) ≥ MCAST_MIN_KBLOCK_BYTES` (`uses_operand_mcast`). Split lines when `r1a_split()` holds. | as R1 | A once, B once from DRAM. NoC: A to `grid_n'−1` per row, B to `grid_m'−1` per column. | Per K-block: one multicast + two semaphore round trips per line; a larger `block_k` amortizes them |
| R1b `interleaved_stream_mcast_a` (flat) | **built** | R1 split with `grid_m' == 1`, `grid_n' > 1`, single batch, A K-block ≥ `ACT_STREAM_MIN_KBLOCK_BYTES` (32 KB; relaxed to `ACT_STREAM_WIDE_MIN_KBLOCK_BYTES` = 16 KB when `grid_n' ≥ ACT_STREAM_WIDE_MIN_CORES` = 48, verifier-measured), B bytes ≥ out bytes (`uses_act_stream`), and not bank-local | `block_m = tensor_m_tiles`, `block_n = core_n_tiles` | A once from DRAM/L1 plus a NoC broadcast to all `grid_n'` cores; B once; out once | Per K-block: one broadcast + one handshake with every core |
| **R1b-bank** (bank-local 1-D split) — PERF FOCUS 1 path | **built** | R1b and `bank_eligible()` (shared B, DRAM interleaved, untransposed, `b_banks > 0`) and the bank candidate wins `split_cost` | as R1b. A core's units are runs of one bank's columns, placed on the bank's NoC0 home row plus fill rows. | A once plus a broadcast from 3 rotating injectors; B once, each bank streamed by its home-row cores; out once (bank-strided) | Per K-block: one A round (≈`BANK_LOCAL_ROUND_CYCLES`); a larger `block_k` means fewer rounds, against ring depth |
| R1c `interleaved_split_k` | **deferred**: every INPUTS / LOOSE_CASES interleaved shape fills ≥ C/2 cores with the independent split, and on the PERF FOCUS shapes the split ranking is DRAM-bound on B, which split-K does not reduce. The case it would serve is the deep-K, few-output-tile shape (32 output tiles, K = 16384 in `test_regression.py`). Reachable: a K-slice index is one more outer axis on R1's K-walk, and the combine is a fixed-order gather of fp32 partials to slice 0 (bit-identical repeats). | `grid_b'·grid_m'·grid_n' < C/2` and `tensor_k_tiles ≥ 2·BLOCK_K_FLOOR` | R1 block × K-slice `ceil(tensor_k_tiles / grid_k)` | A, B once. NoC adds `(grid_k−1)·block_m·block_n·4 KB` per block. | Fewer slices, fewer partial transfers |
| R1d `interleaved_batched` | **built** (knob-turn of R1) | `weight_batch == "batched"` (interleaved) | `block_batches × block_m × block_n` | Same as R1 per batch | One `matmul_block` call spans `block_batches` |
| R1e `interleaved_tall_m_split` | **built** | `grid_b' == grid_n' == 1`, `tensor_batches == 1`, ≥ `R1_A_INFLIGHT_MIN_CORES` cores (`r1_b_mcast`) | `block_m = ceil(core_m / RESIDENT_SPLIT_BLOCKS)`, `block_k = K`, `block_n = N`; B resident | A once; B once per multicast rectangle (≈2); bias row once per rectangle | Fewer M-blocks: fewer row-group pipelines |
| **R4 `dram_sharded`** — PERF FOCUS 2 path | **built** | `placement == "dram_sharded"` | per bank-slice worker: `block_m = tensor_m_tiles` (≤ 1 for decode), `block_n = cw = ceil(sw / C)`, `block_k = a_shard_k_tiles / s` | B once, bank-local (C slice readers per bank on its home-row segment, coalesced reads). A shards cross the NoC once (rotating senders = A's shard cores → bank workers). Out: in place (C = 1, the op's spec) or one NoC write per tile through the sharded accessor (C > 1, or a requested spec). | Per K-block: one A round. A larger `block_k` means fewer rounds; `s` is bounded by L1 beside the resident A shard. |
| R2/R2a `height_sharded`, R3/R3a `block_sharded` | **rejected**: unreachable. A sharded A over an interleaved B is placement `"other"`, which is outside this op's TARGET (a support refusal). Their code is removed. | — | — | — | — |
| R5 `k_split_full` (K across all cores, full M×N per core) | **rejected**: superseded by R1/R1c. The combine `C·M·N·4 B` dwarfs any A/B saving. | — | — | — | — |
| R6 `per_tile_dot` (1×1 blocks, operands re-fetched per tile) | **rejected**: dead end, superseded everywhere by R1's coarse region | — | 1×1 | A re-read `tensor_n_tiles` times, B `tensor_m_tiles` times | — |
| R7 `reshard_then_R1` | **rejected**: violates "read A where it lives" and the one-dispatch rule | — | — | an extra full copy of A | — |

**Regime-selection function.** `select_regime(placement, geom, grid, blk)`:
1. `placement == "dram_sharded"` → R4.
2. Otherwise `choose_split()`, then: `weight_batch` batched → R1d. Else the bank candidate chosen → R1b-bank. Else `uses_operand_mcast` → R1a (split lines if `r1a_split`). Else `uses_act_stream` → R1b. Else `r1_b_mcast` → R1e. Else R1.

`transpose_b` forces `bank_eligible() == False`. A no-bias activation forces the helper Out walk (`NONE_RAW_WALK` off).

### Traffic ranking (interleaved, all candidate splits)

| Rank | Split | DRAM crossings (A, B, out) | Cross-core traffic | Verdict |
|------|-------|---------------------------|--------------------|---------|
| 1 | 1-D N split + A broadcast, bank-local B (R1b-bank) | 1, 1, 1 (A 0 when in L1) | A to all C cores | Cheapest for M ≤ 128: B is the dominant tensor (5–25 MB vs A ≤ 1.3 MB), and only the bank-local split streams it at bank-local NoC0 rates. **Built**; the PERF FOCUS 1 path. |
| 2 | 2-D M×N + row/column multicast (R1a) | 1, 1, 1 | A to `grid_n'−1` per row, B to `grid_m'−1` per column | Cheapest when M is large (A and B comparable). **Built.** For M = 128, `grid_m ≤ 4` puts B on the NoC 4× without bank locality, so it loses to rank 1. |
| 3 | 1-D N split + flat A broadcast (R1b) | 1, 1, 1 | A to all cores | **Built**: the fallback when bank runs are inexpressible (transpose_b, B in L1, batched B) |
| 4 | 1-D M split + B broadcast (R1e) | 1, ≈2, 1 | B to every core of its rectangle | **Built**: tall, narrow shapes |
| 5 | 2-D, per-core reads (R1) | `grid_n'`, `grid_m'`, 1 | none | **Built**: the stepping stone below ranks 1–4 |
| 6 | split K + combine on top of R1 (R1c) | 1, 1, 1 | `(grid_k−1)·out_block·4 B` per block | **Deferred.** Its other lever, residency, does not apply: A at M = 128 is 1.3 MB of all-K rows, and halving K per core halves the A broadcast to each core (≈15 µs ingress → 7.5), but that stream is not the binding one (B is). |
| 7 | K-only split (R5) | 1, 1, 1 | `C·M·N·4 B` | rejected |

For dram_sharded the split is fixed by placement: K is already cut across A's cores, and N across the banks. The only choices left are `C` (slice readers per bank) and `s` (K-blocks per A shard), which `ds_cores_per_bank()` / `choose_dram_sharded_blocking()` pick with the compute-hiding rule (`DS_COMPUTE_SHARE`).

### Block schedule (per core; logical, across reader / compute / writer)

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {  // (b, m-block, n-block), n fastest
    load_kblocks(block_idx);              // reader (+ writer A rounds on R1b / R4 / R1a lines): per K-block A, B
    transpose_act_kblock(block_idx);      // compute, transpose_a only: per K-block, in-tile transpose of A
    matmul_accumulate_block(block_idx);   // compute: whole K-walk, partials accumulated in L1
    epilogue_block(block_idx);            // compute: bias (row broadcast) then activation, fused into the final pack
    store_block(block_idx);               // writer: row groups -> output (interleaved / sharded accessor / in place)
}
```

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_kblocks` | per K-block: A `block_m × block_k`, B `block_k × block_n` (B' tile order by page map); bias row `block_n` once per block | nothing (streams); R1e: B resident for the whole walk | One read barrier per operand per K-block (R1b-bank / R4: one coalesced bank read per K row per run). One A round per K-block (broadcast + handshake). Bias: one read per block. |
| `transpose_act_kblock` (transpose_a) | `block_m × block_k` tiles | — | `transpose_init` once per K-block (the PreKBlockFn), matmul re-init by the helper once per K-block (`ShortAfterPreKBlock`); one reserve/push of `cb_act_transposed` per K-block |
| `matmul_accumulate_block` | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k, num_k_blocks, block_batches)` | the whole block's partial sums in `cb_partials` (Float32 under fp32 DEST) | `compute_kernel_hw_startup<SrcOrder::Reverse>` + `ActivationInitHelper::init()` once per kernel; `matmul_block_init` + reconfig once per block; one partial pack of the block per K-block (L1 acc) |
| `epilogue_block` | `block_m × block_n` (bias) or none (fused into the final pack) | bias row (`block_n` tiles) for the whole block | Bias helper once per block; PACK_RELU set and reset once per block; the packer activation runs per subblock on the final pack only |
| `store_block` | row groups of `sb_h × block_n` | — | One write barrier per row group; `depth_out = 2` in flight. R1b-bank: tail split NoC0/NoC1 by `bank_tail_policy`. |

**Stall-shadow.**
- **What waits.** Compute waits on B K-blocks (DRAM: the binding stream on both PERF FOCUS shapes) and on A rounds.
- **Work independent of that wait.**
  - The previous block's epilogue and store: already overlapped by the writer kernel and `depth_out`.
  - The next K-block's reads: the injectors issue their reads for round r+1 before sending r. R4 workers issue B reads for K-block kb before waiting for A round kb.
  - **The bias.** Addition associates with the K-sum, so the bias row can be folded into the accumulator *before* K-block 0 (pack the row-broadcast bias into `cb_partials` while waiting for the first B K-block, then L1-accumulate on top). This removes the Interm bias pass from the tail. It changes the fp32 summation order (bias first, not last), so it is gated on the precision baseline. Recorded as a lamp; no model call passes a bias.
  - **The activation** is nonlinear and cannot be lifted ahead of the sum. It stays fused into the final pack, which is already off the math thread.
- **Tail on R1b-bank.** With `nb_n = 1` the output write (2.2 MB on PERF FOCUS 1) starts only after the last B K-block, and nothing independent is left to fill that window. The lamp below names the re-order that creates independent work: two N-blocks, so N-block 0 is written while N-block 1's B streams. (Refinement 5 measured the write tail at ~0.3 µs, so the tail is compute, not the write; see the lamp.)

### Perf lamps

Ordered by model time × distance to the roofline.

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Tail overlap (PERF FOCUS 1)** — Refinement 5: premise measured false, not built | Refinement 5 measured the output write tail at ~0.3 µs after the last matmul (`wr_write` − `cmp_matmul`): the writes of cores that end early overlap the stragglers' walk. The tail is the last K-block's compute (~5.7 µs at 4×3×32). A second A sweep would also cost ≈ 2 × 5 × 5.8 µs of multicast (each 256 KB round sends at ~44 GB/s), more than the B floor. | The tail that is left is the last bank member's last K-block of compute after its B ends: an R1b K tail split (`GM_K_TAIL`, as on R4) would shorten it. |
| **Bank placement / fill (PERF FOCUS 1)** — Refinement 5: taken (`BANK_LOCAL_REQ_AWARE = "p"`, `BANK_LOCAL_FILL_MIN = "auto"`) | The A rounds are a grid-wide handshake at ring depth 3, so round r waits for the slowest core to consume K-block r − 3. On PERF FOCUS 1 that core was a fill core one row above banks 0 / 4's home row: its NoC0 responses wrap the +y seam, and its first K-block landed after 35 µs. Every A round waited on it (round 3 at 45 µs, round 4 at 56 µs). | Taken: rank a class's cores by NoC0 response hops (+x, then +y on the torus) instead of Manhattan, and fill only the cores that lower the busiest core's units. Focus 67.6 → 58.0 µs; the whole bank family moves 0–14 %. Parked: `BANK_B_PACE` (home-row B request pacing), which moves the median core but not the wall. |
| **Fill-row placement (PERF FOCUS 1)** — Refinement 3: a request-hop-aware layout (`BANK_LOCAL_REQ_AWARE`) measured worse (fill 87.8, shared row 76.7 µs) or flat (runs); parked | Seed Perf 2 (t2): the fill-row cores (rows home to no bank) stream banks homed on other rows; their K-walk ends at 58–64 µs against 48.5 for the median core. NoC0 responses that wrap the +y seam deliver ≈26 B/cycle. | Seam-aware fill-row assignment: weight each fill core's unit count by its measured path rate, or keep seam-crossing banks off the fill rows (`BANK_LOCAL_ROW_FILL` variants) |
| **A rounds vs ring depth (M = 128 family)** — Refinement 3: depth 3 taken where B binds (`act_heavy`); `block_k` ×1.25 / caps / front-loaded last K-block measured flat or worse (knobs `ACT_STREAM_BLOCK_K_MAX`, `ACT_STREAM_K_FRONT_LOAD`, parked) | Every M = 128 projection is 1.5–2.3× its roofline in stock; seed R15 measured a ≈10 µs sync floor. Each A round costs ≈`BANK_LOCAL_ROUND_CYCLES` (2700 cycles); out_proj (B 4.4 MB, roofline 12.4 µs) is round-bound, not stream-bound. | Fewer, larger K-blocks (`block_k` ×2) at ring depth 3, against the default depth-4 rings; and for small-B shapes the grid-synchronization alternative: fewer participating cores (e.g. 2–3 rows per bank) so each round has fewer acks |
| **Decode compute tail (PERF FOCUS 2)** — Refinement 4: taken (`ds_tail_bound`: raw bias-free walk, K tail split `DS_K_TAIL = 2`, A ring depth 3), down 29.25 → 27.9 µs | Refinement 4 measured: the B bank stream runs at ~96 % of the bank peak and ends at ~26.2 µs; the A rounds are off the critical path (stubbed: −0.2 µs); the wall was the stream + the last 17-tile K-block's compute (1×1 subblocks at `cw = 5`, ~1.95 µs) + finalize + write. | Remaining ~1.5 µs: the last piece's compute + output write. `cores_per_bank` C = 7 (`cw = 3`, 1×3 subblocks) ties; more pieces (3, 4) tie or lose (per-piece B round trip at `DS_B_AHEAD = 1` + a round). |
| **Last-delivery tail + A-round latency (PERF FOCUS 1)** — Perf 1: taken (raw partials reload `kw::matmul_reload_out` on every helper-Out walk the raw walk expresses; R1b K tail split with whole A rounds, `bank_k_tail`, B ring ≥ 3; posted A-round payload on rotating injectors), focus 58.0 → 56.8 µs (within noise), down / qkvg / R1a mid-M −4…−6 % | The whole-K-block tail after the last delivery, plus the finalize's per-subblock re-init, plus 256 KB non-posted rounds | Now: the late-B cores (4th B K-block at ≈45 µs, then compute-bound). Next: B fairness, or less compute after a late delivery |
| Overlap (K-block size) | S1/S2 take the coarsest `block_k`; compute cannot start until a whole K-block lands | `block_k` capped at 32 with depth 3 |
| Split reader | One NCRISC issues both A and B on R1/R1a | B reads on the writer RISC (`split_reader`) |
| `BLOCK_K_FLOOR = 8` | The per-K-block partial pack (`block_m·block_n` fp32 packs per `block_k` multiplies) matters at LoFi | floors 4 / 16 on the M = 128 shapes |
| Matmul re-init per block | Epilogue none needs no re-init between blocks | `InitMode::None` after the first block |
| K-walk stagger | All cores start at kb = 0 on the same banks (R1/R1a) | start at `core_idx % num_k_blocks` (`bank_stagger`); this changes the fp32 order per core, so it is gated on the precision baseline |
| Bias folded into the accumulator | The Interm bias pass sits on the tail | pre-load the bias into `cb_partials` before K-block 0 (see Stall-shadow) |
| `transpose_act_kblock` duplication on R1b | Every core of a 1-D split transposes the same broadcast A K-block (`block_m·block_k` tiles per core per K-block; 1/`block_n` of the matmul work) | transpose on the injector before the broadcast (the receivers then get A' tiles; this needs the transposed format on the wire) |

---

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A interleaved (DRAM or L1) → `cb_act_tiles` | A dtype | R1/R1e: reader (NCRISC, NoC0), `TensorAccessor(A)`, page map `page_A`. R1a: row-line injectors. R1b / R1b-bank: the writer-RISC injector(s) multicast each K-block into every core's slot (lockstep pointers). | Out-of-range rows and K tiles are not read; the nominal count is pushed |
| A dram_sharded (L1 width shards over K) → workers' `cb_act_tiles` | A dtype | `ttnn.Mcast` `act` channel: rotating senders = A's shard cores (shard order from A's shard spec and orientation), receivers = bank workers (bounding rectangle, `handshake_cores` = workers). Rounds run on the writer RISC (`DS_ACT_ON_WRITER`). | A is read where it lives. The K mapping comes from A's shard spec (8, 10, or a 10×4 rectangle). |
| B interleaved → `cb_weight_tiles` | B dtype | reader, page map (`transpose_b` aware). R1b-bank: one coalesced read per K row per bank run. R1a: column-line injectors. R1e: one injector multicasts the whole B (+ bias row) once per rectangle. | Columns ≥ `tensor_n_tiles` are not read |
| B dram_sharded → `cb_weight_tiles` | B dtype | bank-slice workers, one coalesced read per K-block row slice through the sharded accessor; trid ring `DS_B_AHEAD` | B reads for kb are issued before A round kb |
| bias → `cb_bias_row` | bias dtype | reader, `block_n` tiles of the single bias tile row per block (bank-strided on R1b-bank). A rank-1 (N,) bias has the same pages. | pushed after the block's K-walk is issued (single slot; see ledger) |
| transpose_a: `cb_act_tiles` → `cb_act_transposed` | Float16_b (bf16/bf8b A) / Float32 (fp32 A) | compute `transpose_block` per K-block | — |
| compute → `cb_partials` → (bias) → `cb_output_tiles` / `cb_output_shard` | partials: Float32 (fp32 DEST) / Float16_b; out: output dtype | `matmul_block` (or the seed's raw K-walk) + `add_bias_bcast_rows`; activation on the packer thread | — |
| `cb_output_tiles` → out interleaved (DRAM or L1) | output dtype | writer (BRISC, NoC1), `TensorAccessor(out)`; R1b-bank tail split by `bank_tail_policy` | skips out-of-range tiles |
| R4 output | output dtype | C = 1 and the op's spec: in place (`cb_output_shard`). C > 1 or a requested spec: `cb_output_tiles` → writer → the output's sharded `TensorAccessor` (NoC write to the owning core) | a requested spec is honored exactly |

### Inter-Tensix contracts (built; kept for the implementer)

| Regime | Contract |
|--------|----------|
| R1a | Row injector `(x=0, y=i)` multicasts A K-block kb into row i's `cb_act_tiles` slot; column injector `(x=j, y=0)` does the same for B (`ttnn.Mcast` RowMajor / ColumnMajor groups, separate semaphores, staggered so that no core injects both). Split lines: A lines on the writer (NoC1), B lines on the reader (NoC0), with rotating injectors and private staging (`cb_act_stage` / `cb_weight_stage`). |
| R1b / R1b-bank | The writer is `cb_act_tiles`' producer on every core: reserve → ack → wait → push. The injector reads round r into its own slot and multicasts it to the same slot address. R1b-bank has 3 rotating injectors (`McastRotatingSenderConfig`) on one rectangle (the whole grid). The receive is split into ack / wait (`g1_linear_rx_split.hpp`). |
| R1e | One fixed injector reads B (+ bias row) into the tail of `cb_weight_tiles` and multicasts it handshake-free once per rectangle (`rect_groups`). |
| R1c (deferred) | Slice s ≠ 0 packs its fp32 block into `cb_partials_out` and unicasts it to slice 0's `cb_partials_in` (semaphore-gated). Slice 0 adds the partials in slice order before the epilogue. |
| R4 | Senders = A's shard cores; receivers = bank workers; round r = A shard r (or a 1/s part). Workers own B slices; the output is in place (C = 1) or written through the sharded accessor. |

### TARGET values as regimes / unlock class

| TARGET axis value | Unlock class | Why (axis character) |
|---|---|---|
| dtype bf8b / fp32; weight_dtype bf8b / bf4b; fp32_dest_acc_en False | knob-turn (all in Phase 0) | CB formats come from the tensors and the DEST width; the helper reconfigures |
| placement `dram_sharded` | scheme-change (R4, built in Phase 0) | A is cut along K (dependent for every output column), so A is broadcast to the bank workers; B is cut along N (independent) |
| bias `row` | phase addition (Phase 0) | `Interm` + one epilogue block op; no blocking change |
| activation `relu` / `silu` / `gelu` | phase addition, no blocking change | A packer-side op on the final pack (table above). relu with bias reuses the seed's bias_relu code. |
| transpose `b` | knob-turn | Reader page map + `matmul_block<transpose=true>`. It removes bank-local eligibility (selector). |
| transpose `a` | phase addition, no blocking change | Reader page map + `transpose_act_kblock` + `cb_act_transposed` |
| alignment `m_non_aligned` | knob-turn (Phase 0) | `ceil` per image is in the geometry; padded rows feed only padded output rows |
| weight_batch `batched` | knob-turn (R1d, Phase 0) | batch is independent (`grid_b`, `weight_batch_stride`) |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_batches × block_m_tiles × block_n_tiles` output tiles with the full K-walk |
| Grid | `device.compute_with_storage_grid_size()`; logical `(grid_b', grid_m', grid_n')` or bank-run units from `choose_split()`, enumerated row-wise. R4: bank workers from `get_optimal_dram_bank_to_logical_worker_assignment(device, NOC_0)` + home-row segments (`DS_PLACEMENT = "segment"`), plus A's shard cores as senders. |
| Per-core work | region `core_batches × core_m_tiles × core_n_tiles`; `num_blocks_this_core = nb_b·nb_m·nb_n`; walk order b, then m-block, then n-block (n fastest) |
| Remainder | Edge regions: `rows_valid = min(core_m_tiles, tensor_m_tiles − i·core_m_tiles)`, `cols_valid` likewise (RT). Compute runs the nominal block; out-of-range pages are not read or written. Tile counts use `ceil` per image. R4: the last bank's padding columns are not read and not written. |
| Unused cores | no kernels (the core range set covers only used cores), except multicast landing zones inside a receiver rectangle (R4), which run only the writer |
| Regime selection | `select_regime()` as stated under Regimes |
| Regime-pinned tests | The acceptance test's shape set lands in each built regime on any Blackhole / Wormhole grid ≥ 8×8: 2-D R1a (`(1, 1024, 1024) × (1024, 1024)`), R1b-bank (M = 32 / 128, DRAM interleaved B), R1b flat (B in L1), R1d (batched), R1e (`(1, 4096, 256) × (256, 128)`), R4 (dram_sharded, M = 1 and 32). The implementer's unit tests pin `plan()` / `select_regime()` per regime as in the seed (`test_g1_linear_*`), adapted to the new signature. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_act_tiles` | 0 | A tile bytes | `depth_act · block_m_tiles · block_k_tiles` | spans m, k; streams b, n | A dtype | reader (R1, R1a reader lines, R1e) **or** writer (R1b, R1b-bank, R1a split lines, R4); fixed per program | compute | whole kernel |
| `cb_weight_tiles` | 1 | B tile bytes | `depth_weight · block_k_tiles · block_n_tiles` (R1e: + bias-row tail of `block_n`) | spans k, n; streams b, m | B dtype | reader | compute | whole kernel |
| `cb_bias_row` | 2 | bias tile bytes | `block_n_tiles` | spans n; streams b, m, k | bias dtype | reader | compute | one block |
| `cb_act_stage` | 6 | A tile bytes | `block_m_tiles · block_k_tiles` | spans m, k (one K-block staging) | A dtype | writer (injector) | writer (multicast source; not a CB handoff) | R1a split lines |
| `cb_weight_stage` | 7 | B tile bytes | `block_k_tiles · block_n_tiles` | spans k, n | B dtype | reader (injector) | reader (multicast source) | R1a split lines |
| `cb_act_transposed` | 8 | Float16_b / Float32 tile bytes | `block_m_tiles · block_k_tiles` | spans m, k; streams b, n | Float16_b (bf16/bf8b A), Float32 (fp32 A) | compute (`transpose_act_kblock`) | compute (matmul in0) | one K-block; transpose_a only |
| `cb_output_tiles` | 16 | out tile bytes | `depth_out · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · block_n_tiles` | spans n; streams m in `sb_h` row groups; streams b, k | output dtype | compute | writer | whole kernel |
| `cb_output_shard` | 17 | out tile bytes | the output shard (`cb_descriptor_from_sharded_tensor`) | the tensor's own L1 | output dtype | compute | writer (wait/pop only) | R4, C = 1 with the op's own spec |
| `cb_partials` | 24 | 4096 (fp32 DEST) / 2048 | `block_m_tiles · block_n_tiles` (exact); allocated only if `num_k_blocks > 1` or `has_bias` | spans m, n; streams k (accumulated in place), b | Float32 if `fp32_dest_acc_en` else Float16_b | compute | compute | one block |

`cb_act_stage` and `cb_weight_stage` are private staging buffers of one RISC, read by its own multicast. `cb_partials` and `cb_act_transposed` are compute → compute: the helper's own spill/reload, and the PreKBlockFn → in0 handoff. No dataflow kernel touches them. Indices 3, 4, 5 and 25 are retired with the removed epilogues and placements.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_kblocks` | per K-block: A `block_m × block_k`, B `block_k × block_n`; bias `block_n` per block | dataflow (`TensorAccessor`, `ttnn.Mcast` / `McastArgs`) | DRAM / L1 A, B, bias | `cb_act_tiles` (+`block_m·block_k`), `cb_weight_tiles` (+`block_k·block_n`), `cb_bias_row` (+`block_n`) | pushed `num_k_blocks` times per block |
| 2 | `transpose_act_kblock` (transpose_a) | `block_m × block_k` | raw `transpose_init` / `transpose_block` inside the matmul's `PreKBlockFn` | `cb_act_tiles` (wait `block_m·block_k`, pop after) | `cb_act_transposed` (reserve/push `block_m·block_k`) | `cb_act_tiles` popped; `cb_act_transposed` fronted for the matmul |
| 3 | `matmul_accumulate_block` | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k, num_k_blocks, block_batches)` | `matmul_block<transpose_b, true, Target, TileRowMajor, InitMode, …, PreKBlockFn, …, LastKBlockInnerDim, …, Activation>` (Target / Activation per the epilogue table); the seed's raw K-walk for Interm cells | in0 = `cb_act_tiles` (or `cb_act_transposed`), in1 = `cb_weight_tiles`, waited/popped per K-block; `cb_partials` in place | `cb_output_tiles` (Out targets) / `cb_partials` (Interm, the whole block) | Interm: block fronted in `cb_partials` |
| 4 | `epilogue_block` (has_bias) | `BiasAddShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_n)` | `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation>`; PACK_RELU around it for relu | `cb_partials` (popped per row group), `cb_bias_row` (caller waits before the first batch, pops after the last) | `cb_output_tiles` / `cb_output_shard` per row group | `cb_partials` empty |
| 5 | `store_block` | row groups `sb_h × block_n` | dataflow | `cb_output_tiles` (wait/pop per row group); `cb_output_shard` (wait/pop only) | out tensor | — |

After each Interm matmul, the caller turns packer L1 accumulation off (`pack_reconfig_l1_acc(0)`), the bias-helper prerequisite (`bias_add_helpers.hpp:101-105`).

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | helper prerequisite | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles)`; then `ActivationInitHelper<ACT, P0>::init()` when activation ∈ {silu, gelu} | contract `matmul_block_helpers.hpp:100-106`; `sfpu_activation_helpers.hpp:76` | Reverse is mandatory | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `matmul_block_helpers.hpp:339-371`; `LastBlockTarget` `:62`; `InputPolicy` `:77`; `InitMode` `:108`; shape `:139-170`; hooks `:174-229`; `transpose` `:277`; `Activation` `:296-300, :355`; activation applied on the last block only, `matmul_block_helpers.inl:397-402` | `transpose = transpose_b`; `packer_l1_acc = true`; `Out` / `OutWithRelu` / `Interm`; `TileRowMajor`; `Activation = NoneActivation / SiluActivation / GeluActivation<0>`; `in1_per_core_w = out_row_width = block_n_tiles` | `cb_act_tiles` / `cb_act_transposed`, `cb_weight_tiles`, `cb_partials` | `cb_output_tiles` / `cb_partials` | `MatmulBlockShape` fields `in0_block_k`, `num_k_blocks`, `batch`, and via `sb_*` the subblock counts |
| `epilogue_block` | helper | `compute_kernel_lib::add_bias_bcast_rows` | `bias_add_helpers.hpp:156-168` (shape `:38`; PACK_RELU / bias lifecycle are the caller's, `:101-105`; `Activation` `:116-120, :160`) | `RowBroadcast`, `TileRowMajor`, `NoPostBias`, `Activation` | `cb_partials`, `cb_bias_row` | `cb_output_tiles` / `cb_output_shard` | `BiasAddShape` (same block) |
| activation aliases | helper | `SiluActivation`, `GeluActivation<0>` (accurate) | `sfpu_activation_helpers.hpp:44, 47-50`; accurate erf GELU `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_gelu.h:299-308` | `Fast = 0` | — | — | — |
| `transpose_act_kblock` | raw_api | `transpose_init(cb_act_tiles)`, `transpose_block(cb_act_tiles, 0, 0, n)` + pack to `cb_act_transposed` | `tt_metal/hw/inc/api/compute/transpose.h:37, 188` | per DEST-sized chunk of the K-block (`DEST_AUTO_LIMIT` tiles per acquire) | `cb_act_tiles` | `cb_act_transposed` | the K-block (`block_m·block_k`) |
| multicast (R1a/R1b/R1e/R4) | helper | `McastArgs<>` / `sender(noc).send()` / `receiver(noc).receive()`; host `ttnn.Mcast` | `mcast/kernel/mcast_args.hpp`; `mcast/host/mcast.hpp:96` (`McastConfig`), `:108` (fixed), `:115` (rotating), `:131` (`Mcast`) | — | — | `cb_act_tiles` / `cb_weight_tiles` slots | payload = one K-block (one round) |
| `load_kblocks`, `store_block` | raw dataflow API (no compute helper applies) | `TensorAccessor` + `noc_async_read(_tile)` / `noc_async_write(_tile)` + barriers / trids | `tech_reports/tensor_accessor/tensor_accessor.md` | — | — | — | pages per K-block / row group |

**`transpose_act_kblock` — helpers considered and rejected.**
- `matmul_block`'s `transpose` flag transposes **in1 only** (`matmul_block_helpers.hpp:277`; the LLK unpack transpose acts on SrcA, which carries in1 under `SrcOrder::Reverse`).
- No `kernel_lib` header or `eltwise_chain` element transposes a tile: a search of `ttnn/cpp/ttnn/kernel_lib/` for `transpose` finds only the matmul flag and the PreKBlockFn hook comments (`matmul_block_helpers.hpp:180-193`, which name "in0 transpose" as the hook's intended use).
- The gap is "an in0-transpose block op". The implementer realizes it as a thin `PreKBlockFn` around `transpose_block`, with `InitMode::ShortAfterPreKBlock` so the helper owns the matmul-state restore.

**Seed raw-LLK walks kept.**
- `kw::matmul_accumulate_interm` and the epilogue-none raw walk (`g1_linear_kwalk.hpp`) are measured bypasses (changelog Perf 1 and t2): DEST offset advance without a per-tile `SETC16`.
- They serve every activation: the bias-free raw walk's streamed copy carries it (Refinement 2); bias cells carry it in the bias helper (relu is PACK_RELU, set outside the walk).
- With `transpose_b` they pass the transpose flag to their `matmul_block_init` / LLK call.
- A bias cell with silu or gelu uses the raw Interm walk, then `add_bias_bcast_rows<…, Activation>`; that walk needs no activation slot of its own.

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| bias | add | `cb_partials`: All | `cb_bias_row`: Row0 (a (N,) / (1, …, N) bias tiles to row 0 of each tile) | Row (`add_tiles_bcast_rows`) |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Activation on a partial sum | relu / silu / gelu on a spilled K-block partial is wrong (nonlinear) | Only on the final pack: `OutWithRelu` / `Activation` act on `last_out` (`matmul_block_helpers.inl:397`); with a bias the activation goes in the bias helper, and the matmul stays `Interm` + `NoneActivation` |
| Approximate GELU sneaking in | The chain `Gelu<>` and `gelu_tile_init()` default to `fast_and_approx = true` | `GeluActivation<0>` only. The acceptance test's gelu tolerance is HiFi4's; the fast GELU misses it by orders of magnitude near 0. |
| PACK_RELU left on | `pack_relu_config(zero)` persists across later packs (the next block's partial spills) | reset to `ReluConfig::none()` right after each block's bias helper (the seed's bias_relu pattern) |
| Packer activation init vs later inits | `ActivationInitHelper::init()` is a boot-time call; a later reconfig could clobber the packer SFPU state | init once after `compute_kernel_hw_startup`; the helper's per-block `matmul_block_init` does not touch the packer SFPU config. If it is clobbered, re-init per block at the epilogue. |
| bf8b A transposed through a bfp CB | re-quantization error | `cb_act_transposed` is Float16_b / Float32 (Mechanism caps) |
| `transpose_a` with operand residency (`act_resident`) | the resident in0 would be the untransposed `cb_act_tiles` | the host disables `act_resident` under `transpose_a` (the transposed CB holds one K-block) |
| Bank-local split with `transpose_b` | stored (N, K) pages of one column span all banks | `bank_eligible()` is False under `transpose_b` |
| Output shape with a higher-rank bias | `out_shape` must be `broadcast_shapes(...)`, but the pages are the matmul's | the host computes the logical shape only; page indices use the matmul geometry |
| dram_sharded requested output spec | The seed refused any spec other than its own; the task requires honoring it | a requested spec ≠ the op's selects the accessor-write output path (`cb_output_tiles` + sharded `TensorAccessor`), never the zero-copy `cb_output_shard` |
| Placement classification | The seed called anything with a DRAM width-sharded B `dram_sharded` | A must be L1 WIDTH_SHARDED **and** B DRAM WIDTH_SHARDED; any other mix is `"other"` (refusal) |
| program_config changing the plan | models pass DRAM-sharded / 1-D configs | only `.fused_activation` is read; the plan never sees the config (test: bit-identical output with and without it) |
| Determinism | `test_regression.py` requires bit-identical repeats | no cross-core K combine; per-core K order fixed; injector rotation is deterministic |
| HiFi4 + fp32 DEST + bf16 inputs (`matmul_block_helpers.hpp:263-264`) | Wormhole B0 note (#38306); the default config is HiFi4 + fp32 DEST | target is Blackhole; first suspect if only HiFi4 cells miss on WH |
| Fragmented L1 (A in L1 at M = 128) | CBs grow from the bottom; L1 tensors sit at the top with holes | budget from the lowest allocated block (seed fix) |
| Contract vs support errors | wrong-width bias, double activation → `ValueError`; unknown activation / sharded bias → refusal | contract checks run before `validate()` |
