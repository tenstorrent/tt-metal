# Operation Design: g1_matmul

> **Lineage.** The seed is genify_matmul (tt-metal #65149 / #65150), copied and renamed to g1_matmul. This document
> rewrites its design for **g1_matmul's API**, the stock `ttnn.matmul` replacement (tt-metal #66960, Phase 1 of
> Op-Genify #65058). It keeps the seed's Blocking Model, regimes and measured knobs where this API reaches them. It drops
> the ones this API cannot reach: bias, relu-after-bias, swiglu, addcmul, the split output (`chunks=`), and A as K segments.
> `changelog.md` holds the seed's measurement history. Refinement numbers quoted here ("Refinement 8", "Perf 1") point
> into it.

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (tiled matmul + optional per-element activation, one device program) |
| Goal | Replace stock `ttnn.matmul` on Blackhole, single chip: same parameter names, order, defaults and results for the features in TARGET. There is one public entry point. The op picks the split, blocking and data movement from the shapes, dtypes, placement and device grid. Each call is **one** `ttnn.generic_op` dispatch. |
| Math | `Y[..., m, n] = Σ_k opA[..., m, k] · opB[(...,) k, n]`, where `opA = A` or `A^T` (last two dims, `transpose_a`) and `opB = B` or `B^T` (`transpose_b`). `out = act(Y)`, with `act` ∈ {identity, relu = max(x,0), silu = x·σ(x), gelu = 0.5·x·(1+erf(x/√2))}. `out` is packed in `dtype` (default: A's dtype). |
| References | `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template}.md`; `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers.hpp,sfpu_activation_helpers.hpp,dest_helpers.hpp}`, `ttnn/cpp/ttnn/kernel_lib/mcast/{kernel/mcast_args.hpp,host/mcast.hpp}`, `tt_metal/hw/inc/api/compute/transpose.h`; `eval/golden_tests/g1_matmul/{feature_spec,helpers,axes,test_regression}.py`; `tech_reports/tensor_accessor/tensor_accessor.md`; the seed `changelog.md` |

### Catalog entries that set knobs (`ttnn/ttnn/operations/examples/master.md`)

| Entry | Finding used | Knob it sets |
|-------|--------------|--------------|
| `matmul_output_subblock` | 8-tile subblocks run 1.46× faster than 1×1. Under fp32 DEST (4 tiles), 1×4 or 2×2 gives 1.40×. Only the area matters. | `core_n_tiles` quantum `q_n` = 4; subblock derivation |
| `double_buffer` | Throughput is flat from 4 to 64 tiles per batch at depth 2×block. 1-tile blocks are bad. | `depth_act` = `depth_weight` = 2; `block_k_floor` = 8 |
| `trid_double_issue` | When DRAM-bound, 3–4 blocks in flight pay. | R1a/R1b injector prefetch depth; perf lamp on `depth_weight` |
| `compute_block_size` | ~320 ns fixed cost per pass; coarser blocks give up to 1.65×. | `block_m × block_n` = the whole per-core region by default |
| `mcast_topology` | A 2-D split multicasts A along rows and B down columns: 1.9× on BH. | R1a |
| `shared_input_reuse` | One injector + broadcast gives 1.7×; a two-chunk input CB. | R1b, R1e, R2a, R4/R4w A rounds |
| `noc_placement` | `row_wise=True` core lines; reads on NoC0, writes on NoC1. | core enumeration; reader/writer NoC |
| `split_reader` | A second DM RISC helps only when one is issue-bound. | the A rounds on the writer RISC (R1b, R4, R4w); perf lamp |
| `read_coalescing`, `bank_stagger` | Contiguous same-bank runs give one transfer per run (3.2×). A staggered start bank gives 1.0–1.3×. | R4 coalesced bank reads; **R1f** bank-run output writes; K-walk stagger lamp |
| `tile_reorder` | Whole-tile, coalesced transfers achieve more DRAM bandwidth than scattered small ones. | **R1f**: one NoC write per contiguous same-bank output run |
| `width_split` | When Mt is small, split along N. | `grid_m = 1` factorization for M ≤ 32 |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor_a` (A) | ttnn.Tensor | yes | rank ≥ 2, TILE; stored (..., M, K), or (..., K, M) with `transpose_a` | — | address RT |
| `input_tensor_b` (B) | ttnn.Tensor | yes | rank ≥ 2, TILE; stored (..., K, N), or (..., N, K) with `transpose_b`; leading dims per the batch rules | — | address RT |
| `transpose_a` | bool (kw-only) | no | — | False | reader page map RT/CT (`a_transposed`); compute CT (transpose phase present) |
| `transpose_b` | bool (kw-only) | no | — | False | reader page map CT (`b_transposed`); compute CT (`matmul_block<transpose=true>`) |
| `memory_config` | ttnn.MemoryConfig | no | any interleaved (DRAM/L1); L1 height/block/width sharded with or without a shard spec | None → DRAM interleaved, for **every** placement | output sink CT |
| `dtype` | ttnn.DataType | no | bf16 / bf8b / fp32 | None → A's dtype | output CB format |
| `program_config` | any | no | accepted, never read; `fused_activation` set → `ValueError` | None | — |
| `activation` | str or None | no | None, "relu", "silu", "gelu" (others: `UnsupportedAxisValue`; non-str: `ValueError`) | None | compute CT `activation_kind` |
| `compute_kernel_config` | ttnn.ComputeConfigDescriptor | no | any fidelity / approx / dst_full_sync_en; `fp32_dest_acc_en` bool | `default_compute_kernel_config()` = (HiFi4, fp32_dest_acc_en=True, math_approx_mode=False) | compute kernel config (passed through unchanged) |
| `core_grid` | ttnn.CoreGrid | no | accepted, never read | None | — |

Signature (exactly): `g1_matmul(input_tensor_a, input_tensor_b, *, transpose_a=False, transpose_b=False, memory_config=None, dtype=None, program_config=None, activation=None, compute_kernel_config=None, core_grid=None) -> ttnn.Tensor`.

**Exports from `ttnn.operations.g1_matmul`:** `g1_matmul`, `default_compute_kernel_config`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate`. `eval/golden_tests/g1_matmul/axes.py` imports `INPUT_TAGGERS` and `default_compute_kernel_config`. A `None` config resolves through that one factory, both in the op and in the golden tagger.

### Validation order (entry point)

| Step | Check | Raises |
|------|-------|--------|
| 1 | An operand of rank 0 | `ValueError` |
| 2 | An operand of rank 1 (stock's vector forms) | `UnsupportedAxisValue` |
| 3 | Contract: `op_a(A)[-1] != op_b(B)[-2]` (after the transposes); leading dims fit none of the batch rules (below); `program_config` with a non-None `fused_activation` attribute; `activation` neither `None` nor a `str` | `ValueError` |
| 4 | `validate()`: build the axes (mirroring `axes.py::classify_call`), then per axis `SUPPORTED`, then `EXCLUSIONS`. This catches a ROW_MAJOR operand (A through `layout`; B by an explicit check in `validate()`), an activation string outside TARGET (`activation` axis), and placement / output_placement `"other"`. | `UnsupportedAxisValue` / `ExcludedCell` (both `NotImplementedError`) |
| 5 | Regime layout gates: a shard geometry the chosen regime cannot read in place, e.g. a block shard whose grid does not cover A. These reuse the seed's `_validate_{height,block,dram}_sharded`, plus a width-sharded twin. | `UnsupportedAxisValue` |

**Batch rules** (`lead(X) = X.shape[:-2]`):

| Rule | Condition (first match) | Output shape |
|------|-------------------------|--------------|
| `single` | B is 2-D, or every entry of `lead(B)` is 1 | `[1]*(rank(B) − rank(A)) + lead(A) + [M, N]`; the extra leading 1s are added only when B has the higher rank |
| `batched` | `lead(A) == lead(B)` (same rank, same values) | `lead(A) + [M, N]` |
| `batched_shared_a` | every entry of `lead(A)` is 1, `lead(B)` is not all 1, and `rank(A) == rank(B) ≥ 3` | `lead(B) + [M, N]` |
| — | anything else | `ValueError` |

`tag_weight_batch` reads the same table. Its order is "single", then "batched_shared_a" when `lead(A)` is all 1, else "batched".

### Registry axes (names exactly as in feature_spec TARGET)

| Axis | Derived from (mirror `axes.py`) | Phase 0 SUPPORTED |
|------|---------------------------------|-------------------|
| `dtype` | A's dtype | bf16, bf8b, fp32 |
| `weight_dtype` | B's dtype | bf16, bf8b, bf4b |
| `layout` | A's layout | TILE |
| `fp32_dest_acc_en` | resolved compute config | True, False |
| `placement` | `classify_placement(A, B)`: `dram_sharded` iff B is DRAM WIDTH_SHARDED and A is L1 WIDTH_SHARDED. Otherwise A's memory layout (`interleaved` / `height_sharded` / `block_sharded` / `width_sharded`), with B interleaved and a sharded A in L1. Anything else is `"other"`. | interleaved, height_sharded, block_sharded, dram_sharded; width_sharded (Refinement 1) |
| `transpose_a`, `transpose_b` | the kwargs | False |
| `activation` | the kwarg; `"none"` when None | "none" |
| `output_dtype` | the `dtype` kwarg; `"none"` when None | "none", bf16, bf8b, fp32 |
| `output_placement` | `classify_output_placement(A, memory_config)`. `"follows_a"`: the output has A's memory layout (interleaved in either buffer, or A's sharding scheme). `"interleaved"`: a sharded A with an interleaved output (memory_config None included). `"sharded"`: an interleaved A with a sharded output. `"other"`: a sharded output in another scheme than A's. | follows_a |
| `alignment` | `tag_alignment((A_logical, B_logical))`: K = A[-1], N = B[-1], M = A[-2], each after the transposes. `"tile_aligned"` if all three are multiples of 32, else the first non-aligned in the order K, N, M. | tile_aligned, m_non_aligned |
| `weight_batch` | `tag_weight_batch` (the batch-rule table) | single, batched |

The taggers receive the **logical** shapes, i.e. after the transposes. `validate()` builds the logical shapes from the stored ones exactly as `axes.py::logical_shape` does.

| EXCLUSIONS (op-side) | Reason | Permanent? |
|---|---|---|
| `{"dtype": float32, "fp32_dest_acc_en": False}` | Precision convention (task rule) | yes |
| `{"placement": "dram_sharded", "weight_batch": "batched"}` | No model or stock test (task rule allows it) | yes |
| `{"placement": "dram_sharded", "weight_batch": "batched_shared_a"}` | Same: a batched B in DRAM-sharded placement | yes |
| `{"transpose_a": True, "placement": P}` and `{"transpose_b": True, "placement": P}` for P ∈ {height_sharded, block_sharded, width_sharded, dram_sharded} (8 dicts) | Transposes on a sharded A / a DRAM-sharded B: no model or stock test (task rule allows them) | yes |
| `{"weight_batch": "batched_shared_a", "placement": P}` for P ∈ {height_sharded, block_sharded, width_sharded} | Stock supports a shared A only with every operand interleaved. The output takes B's batches, so it cannot sit on A's shard cores (task rule allows it). | yes |

`INVALID = []` (feature_spec). **Structural impossibilities:** none to add.

**Index axes:** none. `transpose_*` are booleans, and the op has no `dim` argument.

### Phase 0 delta from the seed (what the implementer changes)

| Change | Where | Detail |
|--------|-------|--------|
| Signature | `g1_matmul.py` | The signature above. Remove `bias`, `residual`, `gate`, `chunks` and A-as-list. Keep `default_compute_kernel_config()`. |
| Validation | `g1_matmul.py` | The order above. `_classify_placement` / `_classify_output_placement` mirror `axes.py` (the seed returned dram_sharded without checking A). The epilogue axis is replaced by `transpose_a`, `transpose_b`, `activation`, `output_dtype`, `output_placement`. `tag_weight_batch` gains `"batched_shared_a"`. |
| Output placement | `g1_matmul.py` | `memory_config=None` means **DRAM interleaved** for every placement. The seed derived a sharded output from A's placement; that is now output_placement `"interleaved"`, refused in Phase 0. A sharded `memory_config` without a shard spec, in A's scheme, gets the spec the regime builds (HS: A's cores, A's shard height, whole width; BS: A's grid, A's shard height, `ceil(Nt/cols)` columns; DS: R4's spec). An explicit spec must be written exactly. |
| Dead paths out | descriptor + kernels | Delete the epilogues (bias / bias_relu / swiglu / addcmul), the swiglu partner exchange (`CB_XCHG`, `xchg_*`, `BANK_LOCAL_SWIGLU*`, `g1_matmul_swiglu_sfpu.hpp`, `g1_matmul_rx_split.hpp` if only the exchange uses it), `cb_bias_row` / `cb_gate_row` / `cb_residual_tiles` (indices 2–4), `GM_OUT_CHUNKS` / `out_chunks.hpp`, `GM_A_SEGMENTS` / `a_segments.hpp`, and the row-tail / bias-row deliveries on the B channels (`GM_BS_ROW_TAIL`, the "first row" rounds). With epilogue gone, the compute takes its epilogue-none path everywhere. |
| Kept unchanged | everything else | The split cost model (`choose_split`, `split_cost`), the L1 solve (`choose_blocking`, S1–S4, residency), every built regime below with its knobs, the raw K-walk, the head ramp, the tail policy, and `l1_cb_budget`. |

## Tensors

### Input

| Property | A (`input_tensor_a`) | B (`input_tensor_b`) |
|----------|----|----|
| Shape | stored (..., M, K), or (..., K, M) with `transpose_a`; rank ≥ 2 | stored (..., K, N), or (..., N, K) with `transpose_b`; rank ≥ 2 |
| Dtype | bf16 / bf8b / fp32 | bf16 / bf8b / bf4b / fp32 (fp32: refinement) |
| Layout | TILE | TILE |
| Memory | interleaved DRAM/L1; L1 height / block / width sharded | interleaved DRAM/L1; DRAM width-sharded (dram_sharded) |
| Tile padding | M / K padding may hold anything. **K padding must not reach the output** (`test_regression.py::test_k_padding_ignored`). | K / N padding may hold anything |

### Output

| Property | Value |
|----------|-------|
| Shape | per the batch-rule table: `out_lead + [M, N]` |
| Dtype | `dtype`, or A's dtype |
| Layout | TILE |
| Memory | exactly `memory_config` (buffer type, memory layout, and the shard spec when one is given). None → `ttnn.DRAM_MEMORY_CONFIG`. A sharded config without a spec → the op's spec (see Work Distribution, "Output spec picker"). |

Allocation is `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, TILE_LAYOUT, device, out_mc)` (positional). Dispatch is `ttnn.generic_op([A, B, out], program_descriptor)`: exactly one dispatch, output last.

---

## Blocking Model

### Tile geometry (alignment-aware, per image)

| Symbol | Definition |
|--------|-----------|
| `lead_out` | the output's leading dims (batch-rule table); `tensor_batches_all = prod(lead_out)` |
| `img_m_tiles` | `ceil(M / 32)`, per image (each image is tile-padded on its own) |
| `tensor_k_tiles` | `ceil(K / 32)`; `k_tail = K − 32·(tensor_k_tiles − 1)` ∈ [1, 32] (32 = aligned) |
| `out_n_tiles` | `ceil(N / 32)` |
| `tensor_batches` | `tensor_batches_all` if weight_batch ∈ {batched, batched_shared_a}; **1** for single (the leading dims fold into m) |
| `tensor_m_tiles` | `tensor_batches_all · img_m_tiles` for single (folded), else `img_m_tiles` |
| `act_batch_stride` | A tiles per batch: `img_m_tiles·tensor_k_tiles` (batched); **0** (batched_shared_a: A is re-addressed, never copied); unused (single) |
| `weight_batch_stride` | `tensor_k_tiles·out_n_tiles` (batched, batched_shared_a); 0 (single) |
| A page of logical tile (b, r, k) | `b·act_batch_stride + r·tensor_k_tiles + k`; with `transpose_a`: `b·act_batch_stride + k·img_m_tiles + r` (stored (K, M)). Under single, `r` is the folded row and `b = 0`. |
| B page of logical tile (b, k, n) | `b·weight_batch_stride + k·out_n_tiles + n`; with `transpose_b`: `b·weight_batch_stride + n·tensor_k_tiles + k` |
| Out page of tile (b, r, n) | `(b·tensor_m_tiles + r)·out_n_tiles + n` |

One function each (`a_page`, `b_page`, `out_page`) is shared by every reader, injector and writer path. That is the single source of the transpose / batch-stride rules.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| batch `b` | **independent**: output batch b reads only A[b] (or the shared A) and B[b]. Folded into `m` under single B, because B does not vary along it. Under `batched_shared_a`, A is **reuse-shared** along b (A does not vary with b). | `block_batches` | `core_batches` (the whole per-core batch range). Its value is 1 for single B because the extent is 1, not because the knob collapsed. | host `choose_blocking()` → compute CT `block_batches` (= `MatmulBlockShape.batch`) | logical grid dim `grid_b` | knob-turn (R1d). The shared-A broadcast across `grid_b` is a scheme-change (lamp). |
| `m` | **independent**: an output row uses only its A row. **Reuse-shared w.r.t. an N split**: B does not vary along m. | `block_m_tiles` | `core_m_tiles` (whole per-core range) unless the L1 solve shrinks it | host → CT `block_m_tiles` | grid dim `grid_m` | knob-turn; the B column multicast is a scheme-change (R1a, R1e, R2a, built) |
| `n` | **independent**: an output column uses only its B column. **Reuse-shared w.r.t. an M split**: A does not vary along n. | `block_n_tiles` | `core_n_tiles` (whole per-core range, quantized to `q_n`) unless the L1 solve shrinks it | host → CT `block_n_tiles` | grid dim `grid_n` | knob-turn; the A row multicast / broadcast is a scheme-change (R1a, R1b, R4, built) |
| `k` | **dependent**: every output element sums over all of K | `block_k_tiles` (derived `num_k_blocks`, `last_block_k_tiles`) | `tensor_k_tiles` (one K-block, resident) if it fits. Otherwise the largest that fits with `block_k ≥ block_k_floor = min(tensor_k_tiles, 8)`. Capped at `DEST16_BLOCK_K_MAX = 8` under 16-bit DEST (precision). | host → CT `block_k_tiles`, `num_k_blocks`, `last_block_k_tiles` | **not split across cores**: one core owns all of K for each of its output tiles. This is a decision: the result is deterministic with no combine. The shard regimes (R3, R4, R4w) walk K over *rounds* delivered from other cores, still accumulated on one core. | scheme-change (R1c, deferred) |
| out-subblock | not a blocking axis: the helper's DEST decomposition | derived `sb_h × sb_w` | the operand-aware choice (`SUBBLOCK_UNPACK_AWARE`), `sb_h·sb_w ≤ dest_limit` (4 under fp32 DEST, 8 otherwise), `sb_h ∣ block_m`, `sb_w ∣ block_n`. R1f pins `sb_w` (mechanism cap). | host `choose_subblock()` | — | none (tuning) |

**Intermediate data re-tabled.** Three things are produced between phases: the partial-sum block, the transposed A K-block (transpose_a) and the activated output. Each has the output's (m, n) axes or A's (m, k) axes. Each is produced and consumed **on the core that owns the block**. No stage computes on a designated core while others wait. Injectors in R1a/R1b/R1e/R2a/R3a/R4/R4w hold a **communication role** (read once, multicast): they also compute their own block, so the role adds no idle stage.

**Operand-reuse check (every operand × the split it sits on).**

| Split | Operand that does not vary along it | Consequence | Where handled |
|-------|-------------------------------------|-------------|---------------|
| m (rows over cores) | B | reuse-shared by construction: broadcast B | R1a B column lines; R1e one-shot B multicast; R2a B multicast; R3a B column multicast |
| n (cols over cores) | A | broadcast A | R1a A row lines; R1b A stream; R4/R4w A rounds |
| batch (shared_a) | A | broadcast A or keep it resident | deferred lamp `shared_a_residency` (A is read once per batch block meanwhile, as the task rule allows) |
| k (rounds over shard cores) | — (both vary with k) | a delivery per round, no reuse | R3 / R4 / R4w rounds |

### Work-split rule (core-assignment knob; seed `choose_split()`, kept)

The grid is `grid = device.compute_with_storage_grid_size()` and `C = grid.x·grid.y`; nothing is hardcoded. Candidates `(grid_b, grid_m, grid_n)` must satisfy:
- `grid_b·grid_m·grid_n ≤ C`, `grid_b ≤ tensor_batches`, `grid_m ≤ tensor_m_tiles`, `grid_n ≤ out_n_tiles`;
- the logical rectangle maps onto a physical one (or a flat list when one dim is 1);
- `core_n_tiles` is quantized to `q_n` (4, row-aware on 1-D splits).

Every candidate is blocked (`choose_blocking`) and ranked by `split_cost` = max(padded K-walk at the call's fidelity, aggregate DRAM bytes / DRAM rate, busiest core's reads / core read rate, busiest core's writes / core write rate). Ties go to traffic, then W, then cores (Refinement 11, `SPLIT_COST_MODEL = True`). L1-sourced bytes are discounted (`L1_READ_COST = 0.25`). Cores are enumerated row-wise (`noc_placement`). This rule is the occupancy step ("fill the grid") and the traffic ranking in one ranked score. The two remain separate terms inside `split_cost` (`blocking-model.md` §4); the score never merges them into one column of the regime table.

New inputs to the rule:
- `transpose_a` adds the transpose pass to the K-walk term: `block_m·block_k` tile copies per K-block.
- `act_batch_stride = 0` (shared_a) counts A once per batch block, not once in total.
- R1f's predicate is evaluated on the chosen split, not ranked separately (it changes transfer shape, not bytes).

### L1 solve (extent values; seed `choose_blocking()`, kept)

**The inventory comes first** (`l1_ledger.md`). Per core there are at most: two operand rings, the K-accumulator (only when `num_k_blocks > 1`), the output stream (absent when the output is written in place), and the transposed-A K-block (only under `transpose_a`). Each is irreducible:
- The operand rings are the matmul's two concurrent inputs.
- The accumulator differs in format from the output, and the two are live together on the last K-block.
- The output already packs into its destination; in place it packs straight into the output shard.
- The transposed A copy cannot overwrite `cb_act_tiles`: in-place transposition needs a whole-tile register round trip, and the reader's ring keeps advancing.

The solve is unavoidable: `tensor_k_tiles` spans 1..512 and per-core regions span 1..~200 tiles. So it picks extents **coarsest-first** against the footprint `F` (closed form in `l1_ledger.md`) and

`l1_cb_budget = min(lowest allocated L1 block offset, bank − l1_tensor_bytes_per_core) − l1_reserve_bytes`

Here `l1_tensor_bytes_per_core` sums this op's L1-resident tensors per core: interleaved-L1 tensors at `ceil(pages / C)·aligned_page_size`, sharded ones at their shard bytes, the output included.

| Step | Rule |
|------|------|
| S1 | `block_batches = core_batches`, `block_m = core_m`, `block_n = core_n`, `block_k = min(tensor_k_tiles, block_k_cap)`. Accept if `F ≤ budget`. One-block, one-K-block walks then take the seed's residency split (`RESIDENT_SPLIT_BLOCKS`) or the `SINGLE_WALK_K_BLOCKS` split, both measured. |
| S2 | Keep the whole region and enable `cb_partials`. `block_k_max` = the largest `bk` with `F ≤ budget`. Accept if `≥ block_k_floor`. Then K is balanced: `num_k_blocks = ceil(tensor_k_tiles / block_k_max)`, `block_k = ceil(tensor_k_tiles / num_k_blocks)`. |
| S3 | Shrink the output block: search `(nb_m, nb_n)` to minimize the re-read bytes the extra blocks add (ties: larger block), then grow `block_k` as in S2. |
| S4 | If even the minimum `(sb-legal, q_n, 1)` does not fit, raise `RuntimeError` naming the budget. This cannot happen for any INPUTS / API_INPUTS / LOOSE_CASES shape: the minimum footprint is < 100 KB, beside the PDL W pass's 4.46 MB L1 output spread over the grid (~41 KB per core). |

**Every knob is a parameter.** Kernel loops run `for (block_idx < num_blocks_this_core)` and `for (kb < num_k_blocks)` over CT/RT values. Every CB page count is computed on the host from the same `block_*` / `depth_*` variables that are passed as CT args, each defined once.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_act_tiles` | `depth_act` (K-blocks in flight) | 2 (R1a prefetch 3, R1b `ACT_STREAM_DEPTH` 4 / min 3) | The read or multicast of K-block kb+1 overlaps the multiply of kb. Under R1b it gives the A broadcast slack against the slowest core's B. |
| `cb_weight_tiles` | `depth_weight` | 2 (1 for a one-K-block sharded walk, whose second slot could never fill) | Same, for B |
| `cb_act_transposed` | none: one K-block (mechanism: produced and consumed by the compute kernel in sequence) | 1 K-block | — |
| `cb_output_tiles` | `depth_out` (row groups, × `write_batch`) | 2 | Compute packs row group r+1 while the writer drains r |
| `cb_partials` | none: exactly one block (mechanism cap) | 1 block | — |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST capacity (half-sync; fp32 DEST halves it) | `sb_h·sb_w ≤ DEST_AUTO_LIMIT` (`dest_helpers.hpp:103`) | host subblock derivation with `dest_limit` = 4 / 8 | ASSERT under `--dev`; otherwise corrupt tiles |
| Subblock grid tiles the block | `sb_h ∣ block_m`, `sb_w ∣ block_n` | `block_n` quantized to `q_n`; subblock chosen among divisors | Missing or duplicate output tiles |
| In-place packer L1 accumulation | `cb_partials` capacity == `block_m·block_n` **exactly** | allocate exactly one block | Accumulation lands at shifting addresses → wrong sums |
| Ragged K (balanced split) | last K-block width `last_block_k_tiles` | `KBlockInnerDimFn` returns it on the last block. The reader pushes the nominal count. | Garbage K tiles are summed in → wrong results |
| 16-bit DEST K chain (precision) | `block_k ≤ DEST16_BLOCK_K_MAX = 8` when `fp32_dest_acc_en = False` | the K split goes to the packer (`cb_partials` Float16_b) | bf16 running sum swamps small addends (task: never accumulate K partials in a block-float format) |
| **K tail of the last K tile** (`k_tail < 32`) | the valid K extent *inside* tile `tensor_k_tiles − 1` | `mask_k_tail`: the first kernel that lands a K-row `tensor_k_tiles−1` tile of B in L1 zeroes its padded K lanes before pushing or forwarding it. These are rows `[k_tail, 32)` of the stored tile, or columns when `transpose_b`. A streamed A tile (it passed through `cb_act_tiles`) is zeroed the same way: columns, or rows when `transpose_a`. The zeroing is format-aware: bf16 / fp32 elements are zeroed; bfp8 / bfp4 mantissa bytes / nibbles are zeroed and the shared exponents left alone. **Built (Refinement 4) on B only**: `gm_op::mask_k_tail_rows` (`kernels/g1_matmul_operand.hpp`) runs inside the reader's one interleaved-B landing (`read_weight`: R1 / R1a lines / R1e / R2 / R3 and their B channels, before any push or multicast) and R4 / R4w's `ds_issue_weight`; bulk ranges are NoC zero transfers, only sub-16-byte column fragments are RISC stores. Streamed A tiles are not masked: with B's padded K lanes zero, A's (finite) padding multiplies zeros, the same finiteness the sharded-A row below already accepts. | Padding (−42 in the regression test) × padding reaches every output element |
| Sharded A in place | HS: `block_k = tensor_k_tiles` (a K sub-block of a multi-row shard is not contiguous). BS / DS / WS: `block_k` divides the shard's K width. | taken from the shard spec | Non-contiguous K-block reads → wrong operand |
| A rounds with sub-K blocks (R4, R4w) | `block_k < shard_k` only with `block_m == 1` | a shard round is one contiguous run of its row-major shard | A sub-K round of a multi-row shard is strided → wrong operand |
| Sharded output in place | `cb_output_shard` only if the core owns the whole shard and `block_n == shard width` | otherwise the **routed** sink (`cb_output_tiles` + writer + output `TensorAccessor`) | Row-group reserves walk past the block's columns → shard corruption |
| `matmul_block` interm placeholder | `num_k_blocks == 1`: pass the output CB as `interm_buf` (`matmul_block_helpers.hpp`, runtime-parameter notes before `:339`) | host omits `cb_partials` | Packer configured for the wrong format |
| Transposed A copy format | `cb_act_transposed` page format: A's format for bf16 / fp32 A. **Float16_b** for bfp8 / bfp4 A, because a re-pack to a block-float format would regroup the shared exponents along the transposed rows and lose precision. Bfp → bf16 is exact. | host picks the format | A silently re-quantized |
| Relu placement | relu only on the **final** pack of the full K-sum (`LastBlockTarget::OutWithRelu`, `matmul_block_helpers.inl:129`; `pack_relu_config` around the raw walk's final copy) | never set PACK_RELU while partials are packed | Partial sums clamped → wrong output |
| B run coalescing | a K row of `block_n` B pages is one contiguous run only without `transpose_b` | `transpose_b` → per-tile B reads; R1b-bank (bank-run B) is off | Wrong B tiles |
| **Bank-run output writes (R1f)** | a subblock is one contiguous DRAM run only if: the output is DRAM interleaved; `out.buffer().aligned_page_size() == page_size`; `nb ∣ out_n_tiles` (nb = the interleaved DRAM bank count); the core's block spans whole bank classes; and `sb_w == out_n_tiles/nb` or `sb_h == 1` | host predicate; otherwise R1d's per-tile writer | A coalesced write lands pages in the wrong bank / offset |
| Mcast irregular receiver set | ≤ 3 rectangles (`mcast/host/mcast.hpp:96` `McastConfig`) | bounding rectangle + `handshake_cores` (seed R4 deviation) | Host error |

### Regimes

Selection is by placement (from the tensors), then by the factorization outcome. The output **sink** is chosen orthogonally: in place when the computing core owns the output shard and covers its width, otherwise routed through the output's `TensorAccessor`, interleaved or sharded.

| Regime | Status | Predicate | Block | Data movement vs. minimum (DRAM: A, B once; out once) | What a bigger block buys |
|--------|--------|-----------|-------|------------------------------------------------------|--------------------------|
| **R1 `interleaved_out_split`** | **built** (seed) | `placement == "interleaved"` and no sub-mode below applies | `block_batches × block_m × block_n`, K-walk `num_k_blocks × block_k` | A crosses DRAM `grid_n'·nb_n` times, B `grid_m'·nb_m` times (no cross-core reuse; the stepping stone of R1a/R1b/R1e); out once | Fewer A/B re-reads (`nb_*` → 1). Per K-block: one handshake + one barrier per operand, one partial pack of the block. One `matmul_block_init` per block (once per kernel is a lamp). |
| R1a `interleaved_2d_mcast` (+ split lines, Refinement 16) | **built** (seed) | R1 and `grid_b' == 1`, `grid_m' > 1`, `grid_n' > 1`, and the K-block ≥ `MCAST_MIN_KBLOCK_BYTES` (seed `uses_operand_mcast`) | as R1 | A once, B once from DRAM; A multicast along grid rows, B down columns | Per K-block: one multicast + handshake per line; a larger `block_k` amortizes it |
| R1b `interleaved_stream_mcast_a` (+ R1b-bank, Refinement 15) | **built** (seed) | R1, 1-D N split, `tensor_batches == 1`, the A K-block ≥ 32 KB, B bytes ≥ output bytes (seed `uses_act_stream`). R1b-bank additionally needs DRAM-interleaved B and **no `transpose_b`** (bank-run B reads). | `block_m = tensor_m_tiles`, `block_n = core_n` | A once + a NoC broadcast to `grid_n'` cores; B once | Per K-block: one broadcast |
| R1c `interleaved_split_k` | **deferred**. Every shape R1–R1e serve is correct and deterministic now. The shapes it would help under-fill the grid (`grid_b'·grid_m'·grid_n' < C/2` with `tensor_k_tiles ≥ 16`: the regression deep-K probe 64×8192×512) and carry no time target. It stays reachable: a K-slice index is one more outer axis on R1's K-walk, and the combine is a fixed-order gather of fp32 partials to slice 0 (bit-identical repeats). | `R1 and grid_b'·grid_m'·grid_n' < C/2 and tensor_k_tiles ≥ 2·block_k_floor` | R1 block × `core_k_tiles = ceil(tensor_k_tiles / grid_k)` | A, B once; NoC adds `(grid_k−1)·block_m·block_n·4 KB` per block | Fewer slices → fewer partial transfers |
| R1a resident walk, writer-read A line (Refinement 6) | **built** (`R1A_A_WRITER_READS`): R1a with `weight_resident` (one K-block per M-block, B delivered once), single untransposed unshared A. The A-line injector's BRISC reads the line's M-blocks `R1A_A_WRITER_AHEAD` (2) ahead of its own drains into `cb_act_tiles` deepened to all `nb_m` M-blocks and posts a local semaphore; its reader multicasts each posted M-block (R1a handshake unchanged). The whole-walk write split applies on top (`OUT_SPLIT_R1A_WRITER_READS`): receivers ack / poll / wait their A rounds (`g1_matmul_rx_split.hpp`) and serve the writer's posts meanwhile; the injector serves while it waits for its writer. | `R1a and weight_resident and nb_m > 1 and tensor_batches == 1`, the deeper ring fits | as R1a | as R1a (bytes unchanged); the A read moves off the multicasting RISC | A read of M-block s+1 overlaps the multicast of s |
| R1d `interleaved_batched` | **built** (seed, batched). `batched_shared_a` is this regime with `act_batch_stride = 0` (a refinement knob-turn): A is read once per batch block and never materialized per batch. | `R1 and tensor_batches > 1` | `block_batches × block_m × block_n` | per batch as R1. Shared A: A crosses DRAM once per batch block (`grid_b'·nb_b` times). | One `matmul_block` call spans `block_batches` |
| R1e `interleaved_tall_m_split` | **built** (seed, Refinement 19) | R1 and `grid_b' == grid_n' == 1`, `tensor_batches == 1`, ≥ `R1_A_INFLIGHT_MIN_CORES` cores | `block_m = ceil(core_m / RESIDENT_SPLIT_BLOCKS)`, `block_k = K`, `block_n = N`; B resident | A once, B once per rectangle (one-shot multicast), out once | Fewer M-blocks: fewer row-group pipelines |
| **R1f `interleaved_bank_runs`** (PERF FOCUS 1) | **premise refuted, not built** (Refinement 3): write-only on the H pass, same-bank runs of 4 / 8 / 32 pages measured 73 / 76 / 81 µs (64 / 67 / 69 µs bank-staggered) against 60–62 µs for per-tile writes. The binding term is the NoC1 path into the banks, served instead by the whole-walk two-NoC write split (`OUT_SPLIT_ALL_BLOCKS`, R1 / R1d writer + reader). Original plan, kept for reference: the first perf refinement. It changes only the **transfer shape** of R1d's output writes (bytes unchanged) and layers on R1d's split, CBs and K-walk without replacing them. Its premise is a hypothesis the perf pass must settle with one experiment: write-only on the H pass with runs vs the seed's 62.6 µs floor. Tournament 2 measured same-bank coalescing flat on a case bound by a NoC endpoint hot-spot, which is a different binding term. | `R1d or R1` with a DRAM-interleaved output, `nb ∣ out_n_tiles`, `aligned_page_size == page_size`, `block_n == out_n_tiles` (every class whole), and output bytes ≥ `OUT_RUN_MIN_SHARE` (0.5) of the call's DRAM bytes | as R1d. The reader lands B columns **class-major**: CB column `c·(out_n_tiles/nb) + j` ← B column `c + nb·j`. Compute packs **SubblockMajor** with `sb_w = out_n_tiles/nb` (or `sb_h = 1` when the class is wider than DEST). | Bytes as R1d. Each output write is one contiguous same-bank run of `sb_h·sb_w` pages (H pass: 2×4 = 8 pages = 8.7 KB) instead of one 1088 B page. | A larger subblock = a longer run (DEST bounds it) |
| R1g `interleaved_shard_aligned_out` | **deferred**: the routed sink (built in Refinement 2) already writes every legal sharded output exactly. FEATURE_CASES carry no time target, and no model writes a sharded output from an interleaved A. Reachable: the split is pinned to the output's shard grid (HS → `grid_m`, WS → `grid_n`, BS → both), so the sink becomes in place. | `placement == "interleaved"` and a sharded output whose shard grid is a legal R1 factorization | the shard | out: 0 NoC hops instead of one routed write per tile | as R1 |
| R2 `height_sharded` / R2a `height_sharded_mcast_b` | **built** (seed, Refinements 7, 10, 18). A is consumed in place (`cb_act_shard`). R2a multicasts B once to the shard set (single B). | `placement == "height_sharded"` | `block_m = shard_m_tiles`, `block_k = tensor_k_tiles`, `block_n = out_n_tiles` (S3 on n if needed) | A: 0. B: once (R2a) or once per core (R2, batched B). Out: in place (0), or routed when `output_placement == "interleaved"` / the spec differs. | One pass, one init per shard |
| R3 `block_sharded` / R3a | **built** (seed, Refinements 5, 10, 18). A's K-slices are exchanged along grid rows (rotating row multicast); B is column-multicast when it saves ≥ 3 MiB. | `placement == "block_sharded"` | `block_m = shard_m`, `block_k = shard_k`, `num_k_blocks` = grid columns, `block_n` = out shard width | A: 0 DRAM, each shard multicast to `cols−1` row peers. B: once (R3a) or `rows` times. Out: in place or routed. | Per K-block: one row round |
| R4 `dram_sharded` | **built** (seed, Refinements 4, 6, 17). Bank workers stream their bank's B shard (coalesced); A shards are broadcast from A's cores in rotating rounds (on the writer RISC). | `placement == "dram_sharded"` | per worker: `block_m = tensor_m_tiles`, `block_n` = its bank slice, `block_k = a_shard_k / s` | B once, bank-local. A: each shard crosses the NoC once (broadcast). Out: op-built width shard in place (C = 1) or through the sharded accessor (C > 1); routed interleaved when `output_placement == "interleaved"`. | Per K-block: one A round |
| **R4w `width_sharded`** | **built** (Refinement 1: `create_dram_sharded_program_descriptor(placement="width_sharded")`, `width_sharded_topology`, reader B mode `DS_B_TILES`). Built as a **knob-turn of R4**: the same A rounds (`g1_matmul_ds_act.hpp`, rotating senders = A's shard cores), with workers = the output's shard cores and B read through B's interleaved `TensorAccessor` instead of a bank shard. | `placement == "width_sharded"` | per worker: `block_n` = its output shard width, `block_m` = coarsest that fits (rows of one image under a batched B), `block_k = a_shard_k / s` (cap: `s > 1` ⇒ `block_m == 1`); rounds = (m-block, shard s) | A: 0 DRAM, each shard row-block multicast once to the worker rectangle. B: once (disjoint columns per worker). Out: in place (the op picks the spec: `w = ceil(out_n_tiles / C)` tiles wide, all rows, `ceil(out_n_tiles / w)` cores row-wise), or routed. | Per K-block: one A round; a larger `block_m` sends fewer rounds |
| R4k `width_sharded_split_k` (A's own cores each multiply their K-slice by B[K-slice, :], then a fixed-order reduce-scatter of fp32 partials to the output owners) | **rejected**: superseded by R4w. It moves `S·M·N·4 B` of partials against R4w's `M·K·a` A broadcast, a ratio of `N/(16·shard_k)` elements for bf16 A. That is 2×–96× more on every width_sharded INPUTS shape. It is not a stepping stone to R4w. | — | — | partials `S·M·N·4 B` over the NoC | — |
| R5 `k_split_full` | **rejected**: superseded by R1/R1c. Its combine traffic `C·M·N·4 B` dwarfs the A/B saving. | — | — | — | — |
| R6 `per_tile_dot` (1×1 blocks) | **rejected** dead end: superseded everywhere by R1's region | — | 1×1 | A re-read `out_n_tiles`×, B `tensor_m_tiles`× | — |
| R7 `reshard_then_R1` | **rejected**: violates "read A where it lives" and one dispatch | — | — | an extra copy of A | — |
| R8 `materialized_transpose` (transpose in DRAM / host / a second dispatch) | **rejected**: violates the transpose rule and one dispatch. Superseded by the reader page map + `matmul_block<transpose>` (B) and the on-core A transpose phase. | — | — | an extra copy of the operand | — |
| R9 `l1_bank_local_output` (each core computes the output tiles its own L1 bank holds) | **rejected** dead end. Interleaved page p lives in L1 bank `p mod n_l1_banks`, so a bank's tiles are ≤ 1 per output row: 1×1 blocks, each re-reading its A row and B column (R6's cost). | — | — | — | — |

**Regime-selection function** (`select_regime`, host). Its inputs are `placement`, the factorization `(grid_b', grid_m', grid_n')`, the blocking, the transposes and `out_mc`. Evaluated in order:
1. `dram_sharded` → R4.
2. `width_sharded` → R4w.
3. `block_sharded` → R3 (R3a by the seed's channel gates).
4. `height_sharded` → R2 (R2a when the B is single).
5. Else R1-family. Take R1e if its predicate holds, else R1b if `uses_act_stream`, else R1a if `uses_operand_mcast`, else R1, with R1d when `tensor_batches > 1`. R1f is a writer mode applied on top when its predicate holds.

The sink: in place iff `out_mc` is sharded, the regime's worker for each output shard is that shard's owner, and `block_n == shard width`; else routed (**built**, Refinement 2: `BlockShardedTopology.out_routed` / `DramShardedTopology.out_routed`; R4's reader B mode keys on `whole_bank` = `cores_per_bank == 1`, never on the sink; R4w routes from the op-picked spec's workers). R3 also accepts COL_MAJOR block shards (`col_major`: K over grid rows, M over grid columns; the A exchange runs in ColumnMajor groups, the B channel in RowMajor groups; the op-picked output spec keeps A's orientation so it packs in place). The sub-mode predicates are the seed's functions, unchanged except for the transpose gates in the table.

### Traffic ranking (all candidate splits)

| Rank | Split | DRAM crossings (A, B, out) | Cross-core traffic | Verdict |
|------|-------|---------------------------|--------------------|---------|
| 1 | 2-D (M×N) + row/col multicast (R1a) | 1, 1, 1 | A to `grid_n'−1` per row, B to `grid_m'−1` per column | cheapest for 2-D shapes; **built** |
| 2 | 1-D N split + A broadcast (R1b) | 1, 1, 1 | A (≤ 0.4 MB) to all cores | cheapest for small M; **built** |
| 2' | 1-D M split + B multicast per rectangle (R1e) | 1, groups (≈2), 1 | B to every core of its rectangle | tall narrow shapes; **built** |
| 3 | 2-D per-core reads (R1) | `grid_n'`, `grid_m'`, 1 | none | stepping stone; **built** |
| 4 | split K + combine (R1c) | 1, 1, 1 | `(grid_k−1)·block·4 B` per block | pays only under `grid_m'·grid_n' < C/2`; deferred |
| 5 | width-sharded A: broadcast A to an N split (R4w) vs split K on the shards + reduce-scatter (R4k) | A 0 / B 1 / out 0 for both | R4w: `M·K·a` multicast; R4k: `S·M·N·4 B` | R4w; R4k rejected |
| 6 | K-only split (R5) | 1, 1, 1 | `C·M·N·4 B` | rejected |

The primary split is the **independent M×N(×batch) output split**. It needs no combine, it is the base every multicast successor builds on, and it fills the grid on every INPUTS / LOOSE_CASES interleaved shape except the deep-K probe (R1c's row). **The cheapest-traffic split for the PERF FOCUS cases is the one built.** The H pass (R1d, A resident per M-block, `L1_READ_COST`-discounted) moves A once and the output once. What remains above its roofline is transfer **shape** (R1f), not bytes.

### Block schedule (per core; logical across reader / compute / writer)

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // (b, m-block, n-block), n fastest
    load_kblocks(block_idx);              // reader / injectors: per kb, A block_m×block_k and B block_k×block_n; mask_k_tail on the last
    transpose_a_kblock(block_idx);        // compute, transpose_a only: per kb, cb_act_tiles → cb_act_transposed
    matmul_accumulate_block(block_idx);   // compute: one K-walk over num_k_blocks into cb_partials / DEST
    activate_and_pack_block(block_idx);   // compute: the activation (if any) on the full K-sum, packed to the sink
    store_block(block_idx);               // writer: routed sink only (row groups, or R1f bank runs); in place: retire
}
```

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_kblocks` | per K-block: A `block_m × block_k` (`a_page`), B `block_k × block_n` (`b_page`); R1f lands B columns class-major | nothing (streams) | One barrier per operand per K-block (trid rings on the injector paths). `mask_k_tail` once per block, on K-block `num_k_blocks−1` only, touching only K-row `tensor_k_tiles−1` tiles. Multicast: one per line or round per K-block. |
| `transpose_a_kblock` | `block_m × block_k` tiles | `cb_act_transposed` holds the K-block until the matmul pops it | `transpose_init` + one restore of matmul state per K-block (`InitMode::ShortAfterPreKBlock`), not per tile |
| `matmul_accumulate_block` | `block_batches × block_m × block_n × (num_k_blocks × block_k)` | the whole block's partials in `cb_partials` (Float32 under fp32 DEST, Float16_b otherwise) | `compute_kernel_hw_startup<SrcOrder::Reverse>` + `ActivationInitHelper::init()` once per kernel; `matmul_block_init` + reconfig once per block (lamp: once per kernel); one partial pack per K-block |
| `activate_and_pack_block` | subblock by subblock (helper walk) or row group by row group (raw walk's final copy), `block_m × block_n` total | — | relu: PACK_RELU configured once per block for the final pack only. silu / gelu: packer-thread SFPU per final subblock (`apply_activation_from_pack`). No second pass over the output. |
| `store_block` | row groups of `sb_h × block_n` (routed), or one subblock = one bank run (R1f) | — | One write barrier per row group (`write_batch` row groups per flush). R1f: one NoC write per subblock. In place: wait/pop only. |

**Stall-shadow.**
- **Compute waits on the K-block delivery.** The only work independent of that wait is the next block's prefetch and the previous block's store. Both already overlap through `depth_act` / `depth_weight` and the separate writer kernel.
- **R1a / R1b / R4 / R4w injectors.** They issue DRAM reads for kb+1 before multicasting kb. Workers issue their B reads for kb before waiting for A round kb, because B does not depend on A's arrival.
- **transpose_a.** The transpose of kb+1 cannot run inside kb's matmul: both occupy the same unpack/math/pack threads. Nothing on compute is independent of the wait, so the transpose sits in series. Its cost is `block_m·block_k` tile copies against `block_m·block_n·block_k` tile multiplies (lamp: transposed-A residency).
- **R1c.** The K sum commutes, so the combine order is algebraically free. It is still fixed (slice 0 … grid_k−1) for bit-identical repeats.
- **R1f.** The writer's run for subblock s overlaps compute of s+1 (`depth_out`). Within a run nothing else is independent.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **H pass (PERF FOCUS 1) run length** | R1f's 8-page runs may still be short of DRAM-efficient bursts, and every core walking classes in the same order hits one bank at a time. *Refinement 3: runs measured slower than per-tile writes even when staggered. The write stream is bound by the NoC1 paths into the banks, and the two-NoC split of every block (pages spread evenly over the banks and staggered per core) took the H pass from 67.2 to ~49.5 µs.* | `bank_stagger`: start each core's subblock walk at class `core % nb`. Longer runs via `sb_h·sb_w` = 8 at 16-bit DEST vs `write_batch` row groups merged per class when `block_m` spans them. Also **R1f-local**: each core owns ONE bank class (all its writes to one bank, placed on that bank's NoC row) with A multicast inside each batch's class group, trading an A multicast for write locality. *Refinement 7: R1f-local's premise measured write-only and refuted, not built. With each RISC writing one bank, on a balanced nearest-bank placement: NoC1 only 55.1 µs vs 61.6 per tile; over both NoCs 47.0–47.6 vs 46.2–47.5 for today's per-tile split. The floor is the DRAM endpoints' sink rate (~385–400 GB/s for the op's 20 MB), not path locality.* |
| **W pass (PERF FOCUS 2) at 2.2× roofline** | Compute is ~3.9 µs of LoFi FPU per core, but the seed runs 11.3 µs. The L1-interleaved A reads (1.1 MB all-to-all), the B delivery and the 4.46 MB L1-interleaved output writes are unmeasured terms. | First an ablation (compute / A / B / write stubbed, as the seed's Refinement 8 did). Then: R1a 2-D (A row-lines from L1, B column-lines) vs R1e tall split (B one-shot multicast, A per core); `write_batch` > 1 on the L1 output; depth 3 operand rings. *Refinement 6: the ablation put the fixed A-line injector (read, then multicast, per M-block on one RISC; operand delivery alone 9.7 µs) and the NoC1-only L1 output writes (write-only floor 6.9 µs, a row gradient; 5.1 µs over both NoCs) above compute (6.3 µs). Built: `R1A_A_WRITER_READS` (the injector's writer RISC reads the line's A M-blocks ahead into a full-depth ring; the reader only multicasts) plus the whole-walk write split on that walk (its receivers serve the writer's posts while they wait for A rounds). bf16 W pass 39.0 → 32.8 µs; the flagged bf8 W pass stays at ~11.2 µs: its A reads, A multicasts and output writes share one saturated NoC. Measured dead ends: same-RISC A prefetch, rotating A injectors, A pushed from its L1 banks, other splits, finer M-blocks.* |
| Overlap (K-block size) | S1/S2 take the coarsest `block_k`; on DRAM-bound decode shapes compute waits for a whole K-block | `block_k` capped at 32 with `depth_weight` 3 (`trid_double_issue`) |
| Subblock quantum `q_n = 4` | Pads `core_n_tiles` for a 1×4 subblock | `q_n = 1` on the prefill shapes |
| Split reader | One NCRISC issues A and B on R1 | B reads on BRISC beside the output writes (`split_reader`) |
| `block_k_floor = 8` | The partial pack per K-block vs the multiplies | `block_k_floor` ∈ {4, 16} |
| Matmul re-init per block | Without an epilogue nothing dirties matmul state between blocks, but transpose_a does | `InitMode::None` after the first block when `transpose_a` is off |
| K-walk stagger | Every core starts at kb = 0 on the same banks | start at `core_idx % num_k_blocks` (changes fp32 order per core; gated on the precision baseline) |
| Transposed-A residency | `act_resident` walks re-transpose A per N-block | keep `cb_act_transposed` resident across N-blocks (transpose once per M-block) |
| Shared-A residency (`batched_shared_a`) | A is read once per batch block | hold A resident across a core's batches (`act_resident` over the batch axis) or multicast A across the batch cores |
| Routed vs aligned sharded output | The routed sink costs one NoC write per tile into the shard owner | R1g (split pinned to the shard grid, in place) |

### TARGET values as regimes / unlock class

| TARGET axis value | Unlock class | Why (axis character) / what changes |
|---|---|---|
| `weight_dtype` float32 | knob-turn | `cb_weight_tiles` page format and size from B (the solve prices 4 KB tiles); the helper's reconfig handles the mix. The `mask_k_tail` fp32 variant. |
| `placement` width_sharded | knob-turn of R4 (R4w) | The shard cuts K (dependent), but R4's rounds already deliver K-slices to the workers. Only the B source (interleaved accessor) and the worker set (the output shard cores) change. |
| `transpose_b` | knob-turn | `b_page` transposed map, `matmul_block<transpose=true>` (the helper's in1 transpose, `matmul_block_helpers.hpp:277`), `mask_k_tail` on columns. B run coalescing off (R1b-bank excluded). Interleaved placement only. **Built (Refinement 4)**; the raw K-walk is off under either transpose (lamp: thread the in1 transpose into `kw::matmul_accumulate_interm`, ~8% on 1024×2048×1024 bf16 HiFi4). |
| `transpose_a` | phase addition | `a_page` transposed map, the `transpose_a_kblock` block op into `cb_act_transposed`, `mask_k_tail` on rows. The helper walk only (`kwalk_expressible` false), residency and head-ramp compaction off. Interleaved placement only. **Built (Refinement 4)**: R1b and the R1a split lines are gated off (their A stream / A row line runs on the writer with the plain map); the head ramp stays (the phase transposes each delivery's valid tiles at their slot indices). |
| `activation` relu / silu / gelu | phase addition at the final pack | `activate_and_pack_block` on every compute walk (helper Out, raw walk + final copy, in place or routed) |
| `alignment` k_non_aligned | block-op addition | `mask_k_tail` (format- and orientation-aware), last K tile only. **Built (Refinement 4)**, every placement; R4's B-shard gate counts K rows tile-padded per batch. |
| `alignment` n_non_aligned | knob-turn | `ceil` geometry is already Phase 0's. Padded B columns feed only padded output columns. Check every `N // 32` in the seed (R4 bank widths, quantization) for `ceil`. |
| `weight_batch` batched_shared_a | knob-turn | `act_batch_stride = 0`; output lead from B; `tensor_batches = prod(lead(B))`. Interleaved only. |
| `output_placement` interleaved (sharded A) | knob-turn | the routed sink on R2/R3/R4/R4w: a writer with the output's interleaved accessor replaces `cb_output_shard` |
| `output_placement` sharded (interleaved A) | knob-turn | the routed sink through the sharded output's `TensorAccessor`; the spec picker when no spec is given |

---

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A interleaved (DRAM/L1) → `cb_act_tiles` | A dtype | reader (NCRISC, NoC0) or injector lines (R1a writer lines on BRISC/NoC1, R1b stream on BRISC), `TensorAccessor(A)` with `a_page` | Rows ≥ `tensor_m_tiles` and K tiles past `last_block_k_tiles` are not read, but the nominal page count is pushed. `mask_k_tail` runs on the K-row `tensor_k_tiles−1` tiles after the barrier and before push / multicast. |
| A sharded → `cb_act_shard` | A dtype | `ttnn.cb_descriptor_from_sharded_tensor(A)`, zero-copy; the reader only `cb_push_back`s | R2 / R3 own K-slice. Never re-read over the NoC. |
| A shard → peers (R3 rows, R4 / R4w workers) | A dtype | rotating-sender `ttnn.Mcast` rounds into the receivers' `cb_act_tiles` slots | A shard is never masked in place: it is the caller's tensor (see Key Risks) |
| B interleaved → `cb_weight_tiles` | B dtype | reader / column injectors (R1a, R3a) / one-shot injector (R1e, R2a), `TensorAccessor(B)` with `b_page` | K-major within the K-block (`in1_per_core_w = block_n`). Transposed: one page per tile. R1f: class-major column order. `mask_k_tail` on K-row `tensor_k_tiles−1`. |
| B DRAM width-sharded → `cb_weight_tiles` (R4) | B dtype | bank worker, one coalesced read per K-block via the sharded accessor | `mask_k_tail` as above |
| compute: `cb_act_tiles` → `cb_act_transposed` (transpose_a) | A fmt, or Float16_b for bfp A | `transpose_init` / `transpose_block` + pack, inside `matmul_block`'s `PreKBlockFn` | see API Mapping |
| compute: operands → `cb_partials` (K-blocks 0..n−2, packer L1 acc) → final pack | partials Float32 (fp32 DEST) / Float16_b | `matmul_block<transpose_b, true, Out or OutWithRelu, TileRowMajor (R1f: SubblockMajor), ..., Activation>` or the seed's raw K-walk + final copy | `num_k_blocks == 1`: no partials, direct pack |
| final pack → `cb_output_tiles` (routed) or `cb_output_shard` (in place) | output dtype | the same pack, with the activation on the packer thread | |
| `cb_output_tiles` → output (routed) | output dtype | writer (BRISC, NoC1), `TensorAccessor(out)`, interleaved DRAM/L1 or sharded, one barrier per row group | Skips tiles with row ≥ `tensor_m_tiles` or col ≥ `out_n_tiles`. R1f: one `noc_async_write` per subblock to `out_page(first tile)`'s bank address. |

### Inter-Tensix contracts

The seed's contracts hold unchanged for R1a (split lines, rotating injectors, staging `cb_act_stage` / `cb_weight_stage`), R1b / R1b-bank, R1e (one-shot B), R2a (rect groups, one-shot, B-read helper), R3a (rotating row multicast, B column channel, split roles) and R4 (rotating A rounds on the writer, bank workers, `cores_per_bank`, segment placement). See `changelog.md`. The row / bias deliveries on those channels are removed (no epilogue rows).

| Regime | Contract |
|--------|----------|
| R4w | Senders = A's shard cores (`McastRotatingSenderConfig`, `sender_order` = A's shard orientation). Round r = (m-block, A shard s) carries `block_m × shard_k` tiles, one contiguous run of the shard. Receivers = the output's shard cores, using the bounding rectangle + `handshake_cores` as in R4. A shard core that is also a worker sends its own round and consumes it locally. Each worker issues its interleaved-B reads for round r's K rows and its own columns **before** waiting for round r (stall-shadow). With a batched B, rounds walk batch-major and an m-block never straddles an image (`ShardRows`). |
| R1f | No inter-Tensix traffic beyond R1d's. Bank c's page offset is `out_page // nb`, and the writer addresses run start `out_page(b, r0, c)` through the accessor. The run is `sb_h·sb_w` contiguous pages. |
| Routed sink | The writer resolves every output page through `TensorAccessorArgs(out)`, which supports interleaved DRAM/L1 and every sharded layout (`tech_reports/tensor_accessor/tensor_accessor.md`). No inter-core handshake: shard owners do not consume the output in-program. |
| R1c (deferred) | Slice s ≠ 0 packs its fp32 block into `cb_partials_out` and unicasts it to slice 0's `cb_partials_in` (semaphore-gated). Slice 0 adds the partials in slice order before the activation. |

### Output spec picker (sharded `memory_config` without a shard spec)

| Requested layout | Placement | Spec the op builds |
|------------------|-----------|--------------------|
| HEIGHT_SHARDED | height_sharded (follows_a) | A's cores, `[A shard height, out_n_tiles·32]` |
| BLOCK_SHARDED | block_sharded (follows_a) | A's grid, `[A shard height, ceil(out_n_tiles / grid cols)·32]` |
| WIDTH_SHARDED | width_sharded (follows_a, R4w) | `w = ceil(out_n_tiles / C)`, `ceil(out_n_tiles / w)` cores row-wise from (0,0), `[tensor_m_rows_padded, w·32]` |
| WIDTH_SHARDED | dram_sharded (R4) | R4's spec: one shard per bank worker, `[padded rows, bank width]` |
| HEIGHT / WIDTH / BLOCK | interleaved A (output_placement sharded) | HS: `h = ceil(rows_tiles / C)`, `[h·32, out_n_tiles·32]` on `ceil(rows_tiles/h)` cores. WS: as width_sharded above. BS (built as, `interleaved_a_output_memory_config`): `w = ceil(N_t / min(gx, N_t))`, `h = ceil(rows_tiles / min(gy, rows_tiles))` on a `ceil(N_t/w) × ceil(rows_tiles/h)` rectangle from (0, 0) -- the grid filled before the R1 solve runs (the R1 factorization needs the output tensor; R1g, which would pin the split to it, is deferred) (rows_tiles = all folded output rows). |

All op-built specs use ROW_MAJOR shard orientation and row-wise core enumeration from (0,0), derived from `device.compute_with_storage_grid_size()` -- except a block_sharded A's own-grid spec, which keeps A's orientation (a COL_MAJOR A gets a COL_MAJOR output, `ceil(out_n_tiles / grid rows)` wide, so it still packs in place).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_batches × block_m × block_n` output tiles with the full K-walk |
| Grid | `device.compute_with_storage_grid_size()`; logical `(grid_b', grid_m', grid_n')` from the work-split rule, enumerated row-wise. Sharded regimes use the shard cores (R2, R3), the bank workers (R4) or the output's shard cores (R4w). The DRAM bank count and bank workers come from `device.dram_grid_size()` / `get_optimal_dram_bank_to_logical_worker_assignment`. |
| Per-core work | region `core_batches × core_m × core_n`; `num_blocks_this_core = nb_b·nb_m·nb_n`. Walk order: b, m-block, n-block (n fastest). |
| Remainder | `rows_valid = min(core_m, tensor_m_tiles − i·core_m)`, `cols_valid = min(core_n, out_n_tiles − j·core_n)` (RT args). Compute runs the nominal block. The reader skips out-of-range pages, the writer skips out-of-range tiles. Every count uses `ceil`, per image. |
| Unused cores | none get kernels (the core range set covers only used cores) |
| Regime selection | `select_regime` (Blocking Model). Selection inputs: placement, factorization, transposes, `out_mc`. |
| Regime-pinned tests | The acceptance test pins (on any grid ≥ 4×4): R1 2-D and 1-D (`M = 32`); a multi-K-block walk with a ragged last block and a single-K-block walk; R1d batched; R2, R3, R4 placements; the PDL W and H passes (R1e / R1d shapes). Transposes, activations, shared A, non-aligned K / N, fp32 B, width_sharded and output placements are pinned as TARGET cells: they xfail on a support refusal and must pass once supported. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_act_tiles` | 0 | A tile bytes | `depth_act · block_m · block_k` | spans m, k (one K-block window); streams b, n | A dtype | reader (writer under R1b / R1a split lines / R4 / R4w A rounds: one producer per program) | compute | whole kernel |
| `cb_weight_tiles` | 1 | B tile bytes | `depth_weight · block_k · block_n` | spans k, n; streams b, m | B dtype | reader | compute | whole kernel |
| `cb_act_shard` | 5 | A tile bytes | the shard (`cb_descriptor_from_sharded_tensor`) | the tensor's own L1 | A dtype | reader (push only) | compute | kernel |
| `cb_act_stage` | 6 | A tile bytes | one K-block (`block_m · block_k`) | R1a split-lines staging | A dtype | writer | writer (multicast source; not a compute CB) | kernel |
| `cb_weight_stage` | 7 | B tile bytes | one K-block (`block_k · block_n`) | R1a split-lines staging | B dtype | reader | reader (multicast source) | kernel |
| `cb_act_transposed` | 8 | `t_tile_bytes` | `block_m · block_k` (allocated only if `transpose_a`) | spans m, k; one K-block | A fmt (bf16 / fp32) or Float16_b (bfp A) | compute | compute | one K-block |
| `cb_output_tiles` | 16 | out tile bytes | `depth_out · write_batch · sb_h · block_n` (routed sink only) | spans n; streams m in `sb_h` row groups (R1f: subblocks) | output dtype | compute | writer | whole kernel |
| `cb_output_shard` | 17 | out tile bytes | the output shard | the tensor's own L1 (in-place sink only) | output dtype | compute | writer (wait/pop only) | kernel |
| `cb_partials` | 24 | 4096 (fp32 DEST) / 2048 | `block_m · block_n` exactly; only if `num_k_blocks > 1` | spans m, n; streams k (accumulated in place), b | Float32 if fp32_dest_acc_en else Float16_b | compute | compute | one block |

`cb_act_stage` / `cb_weight_stage` follow the seed: one kernel stages and multicasts from them, so their producer and consumer are the same dataflow kernel. `cb_partials` and `cb_act_transposed` are compute-internal spill / phase buffers. No dataflow kernel touches them.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_kblocks` (+ `mask_k_tail`) | per K-block: A `block_m × block_k`, B `block_k × block_n` | dataflow (`TensorAccessor`, `McastArgs`) | DRAM/L1 A, B | `cb_act_tiles` (+`block_m·block_k`), `cb_weight_tiles` (+`block_k·block_n`) | pushed `num_k_blocks` times per block |
| 2 | `transpose_a_kblock` | `block_m × block_k` | raw compute API inside `matmul_block`'s `PreKBlockFn` | `cb_act_tiles` (wait/pop `block_m·block_k` per K-block) | `cb_act_transposed` (reserve/push `block_m·block_k`) | the matmul's in0 is `cb_act_transposed` |
| 3 | `matmul_accumulate_block` | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k, num_k_blocks, block_batches)` | `matmul_block<transpose_b, true, Out / OutWithRelu, TileRowMajor (R1f SubblockMajor), Short (ShortAfterPreKBlock with transpose_a), …, LastKBlockInnerDim, OwnShardSource, …, Activation>`; or the seed's raw K-walk where `kwalk_expressible` | `cb_act_tiles` / `cb_act_shard` / `cb_act_transposed`, `cb_weight_tiles` (wait/pop per K-block); `cb_partials` (internal) | the sink CB | `cb_partials` drained |
| 4 | `activate_and_pack_block` | the final pack of the block | helper slot (`Activation`, `OutWithRelu`), or `apply_activation_from_pack` / `pack_relu_config` around the raw walk's final copy | DEST (final K-sum) | `cb_output_tiles` / `cb_output_shard` | — |
| 5 | `store_block` | row groups `sb_h × block_n` (routed) / subblocks (R1f) / none (in place) | dataflow | `cb_output_tiles` (wait/pop) or `cb_output_shard` (retire) | output tensor | — |

`LastKBlockInnerDim` returns `last_block_k_tiles` on the last K-block, else `block_k`. This is K-*tile* raggedness; the K-*lane* raggedness inside the last tile is `mask_k_tail`'s job.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | helper prerequisite | `compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out)`; `ActivationInitHelper<ACT>::init()` when silu / gelu | `matmul_block_helpers.hpp:100-106` (contract), `sfpu_activation_helpers.hpp:76` | Reverse mandatory | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `matmul_block_helpers.hpp:339-371` (template / signature), `:139-170` (`MatmulBlockShape`), `:47` (`OutputCBLayout`), `:62` (`LastBlockTarget`), `:77` (`InputPolicy`), `:108` (`InitMode`), `:277` (`transpose` = B tiles) | `transpose = transpose_b`, `packer_l1_acc = true`, `TileRowMajor` (R1f `SubblockMajor`), `in1_per_core_w = block_n`, `out_row_width = block_n` | operand CBs | sink | `MatmulBlockShape` fields `in0_block_k`, `num_k_blocks`, `batch`; through `sb_*` the subblock counts |
| `activate_and_pack_block` (silu, gelu) | helper | `matmul_block<…, Activation = SiluActivation / GeluActivation<0>>`; `apply_activation_from_pack<ACT>` on the raw walk's final copy | `sfpu_activation_helpers.hpp:44` (`SiluActivation`), `:50` (`GeluActivation`, Fast = 0 → accurate erf GELU), `:159` (`apply_activation_from_pack`) | GELU pinned accurate (the API's "gelu" is exact). `math_approx_mode` is passed through to the compute config unchanged. | DEST | sink | — |
| `activate_and_pack_block` (relu) | helper | `LastBlockTarget::OutWithRelu` (PACK_RELU on the final pack) | `matmul_block_helpers.hpp:62`, `matmul_block_helpers.inl:129` | — | DEST | sink | — |
| `transpose_a_kblock` | raw_api | `transpose_init(icb)` + `transpose_block(icb, i, idst, n)` + `pack_tile`, as a `PreKBlockFn` with `InitMode::ShortAfterPreKBlock` (the helper restores matmul state) | `tt_metal/hw/inc/api/compute/transpose.h:37`, `:188`; hook contract `matmul_block_helpers.hpp:180-195`, `:108` | `ntiles ≤ dest_limit` per acquire | `cb_act_tiles` | `cb_act_transposed` | `block_m·block_k` per K-block |
| R1a/R1b/R1e/R2a/R3a/R4/R4w multicast | helper | `McastArgs<>` / `sender(noc).send()` / `receiver(noc).receive()`; host `ttnn.Mcast` | `mcast/kernel/mcast_args.hpp:18-52`; `mcast/host/mcast.hpp:96` (`McastConfig`), `:108` (fixed), `:115` (rotating), `:122` (explicit fixed), `:131` (`Mcast`) | — | — | operand CBs on the receivers | payload = one K-block / round |
| `load_kblocks`, `mask_k_tail`, `store_block` | raw dataflow API (no compute helper applies) | `TensorAccessor` + `noc_async_read_tile` / `noc_async_write_tile` / `noc_async_write` (R1f runs) + barriers; `mask_k_tail` = local L1 stores into the landed slot | `tech_reports/tensor_accessor/tensor_accessor.md` | — | — | — | pages per K-block / row group / run |

**Helpers considered and rejected for `transpose_a_kblock`:**

| Candidate | Mismatch (file:line) | Why it cannot express the shape |
|-----------|----------------------|---------------------------------|
| `matmul_block<transpose=true>` | `matmul_block_helpers.hpp:277`: "transpose B tiles before the multiply" | It transposes in1 (B → SrcA) only. A is in0 (→ SrcB), and the unpacker's transpose does not apply there. |
| `eltwise_chain` / `eltwise_convenience` | `eltwise/unary/activations.hpp:21-60` and the chain element set: no transpose element exists | A chain element is a per-tile DEST op after an unpack without transpose. The 32×32 WH transpose needs `transpose_init`'s unpacker configuration. |

The gap would close with a chain `Transpose` element (a unary op whose init issues `transpose_init`). Until then the raw call sits inside the helper's documented `PreKBlockFn` hook, which is the sanctioned extension point ("e.g. in0 transpose", `matmul_block_helpers.hpp:178-180`).

No other compute phase uses a raw API. The seed's raw K-walk (`g1_matmul_kwalk.hpp`) is kept: its bypass is justified by measurement in its own header comment (`g1_matmul_compute.cpp:39-49`).

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| K padding reaching the output | Stock had this bug for block-float inputs. The regression test fills the padding with −42. | `mask_k_tail` on every B landing, and on every streamed A landing, before push or forward. Pinned by `test_k_padding_ignored` and the acceptance test. |
| Non-finite K padding in a **sharded** A | The resident shard is the caller's tensor and is never written. The B mask zeroes finite padding's contribution (`0 · x = 0`), but `0 · NaN = NaN`. | Accepted for TARGET: padding is finite in every test and the B mask covers it. Reachable fix: make the last K tile its own K-block, fed through a masked copy CB selected by `In0SourceFn`. |
| Activation on a partial | PACK_RELU or a packer SFPU activation left on while partials are packed clamps / bends partial sums | The activation only rides the final pack. The raw walk applies it in its final copy, never in `matmul_accumulate_interm`. **Implemented (Refinement 5):** `OutWithRelu` arms PACK_RELU at the last K-block and the helper never clears it, so the compute's PostKBlockFn (`FinishKBlock`) clears it after each batch's final pack (a negative control without the clear fails at PCC 0.81 on a multi-block walk); under transpose_a the `PreKBlockFn` (run after the helper arms it) clears it around its transposed-A pack and re-arms it. |
| GELU variant | The chain's `Gelu` element calls the default (fast) `gelu_tile`, and the task wants exact erf GELU | Use `GeluActivation<0>` (accurate) on the packer thread. Do not use the chain `Gelu`. |
| Transposed bfp A re-quantization | Packing a transposed bfp8 tile back to bfp8 regroups the shared exponents | `cb_act_transposed` is Float16_b for bfp A (exact) |
| transpose_a and the seed's fast paths | The raw K-walk, head-ramp compaction (`GM_COMPACT_A`) and operand residency read `cb_act_tiles` directly | `transpose_a` forces the helper walk with `ShortAfterPreKBlock` and turns residency and the ramp off (host gates) |
| transpose_b and coalesced B reads | R1b-bank and run reads assume a K row of B is contiguous pages | `transpose_b` excludes R1b-bank and forces per-tile B reads |
| memory_config None semantics changed | The seed derived a sharded output from A when None | None is DRAM interleaved everywhere (`output_placement` "interleaved" for sharded A: refused in Phase 0, then routed) |
| Output spec exactness | The test compares `shard_spec.shape` and `grid` | Build the spec once on the host and allocate with it. A requested spec is passed through unmodified. |
| Shared-A output shape | The output takes **B's** leading dims | `lead_out` from the batch-rule table; `tensor_batches = prod(lead(B))` |
| Single-B rank broadcast | B of higher rank adds leading 1s in front | the output-shape formula of the batch-rule table |
| fp32 B footprint | 4 KB B tiles double `cb_weight_tiles` | B's tile size enters `F` from the tensor, never a constant |
| R1f bank mapping | Coalescing assumes page p is in bank `p % nb` at offset `(p // nb)·page`, with no alignment gap | the host predicate checks `aligned_page_size == page_size` and `nb ∣ out_n_tiles`, and reads `nb` from the device / buffer, never a constant |
| Determinism | `test_repeated_calls_bit_identical` | no cross-core K combine in any built regime; fixed per-core K order; R1c's combine is fixed-order |
| Contract vs support errors | `activation=1` must be `ValueError`; `activation="relu6"` must be `UnsupportedAxisValue`; rank 0 `ValueError`; rank 1 `UnsupportedAxisValue` | the validation-order table |
| Batched B on a height / block shard that straddles images | `ShardRows` (seed) refuses a shard whose rows cross an image boundary. `auto_shard_config(split=EVEN)` gives 2-row shards of the 4-row images of (3,16,128,64) on a 110-core grid, but 3-row shards on a 64-core grid. | The refinement generalizes `ShardRows`: walk a straddling shard as per-image row segments, each a block with a runtime `rows_valid` (the nominal `block_m` = the longest segment), so no block crosses an image. Until then the refusal is grid-dependent; pin it in a test. |
| Grid / harvesting | Factorizations and bank counts differ per board | everything comes from `compute_with_storage_grid_size()` / `dram_grid_size()`. The pinned tests hold on any grid ≥ 4×4. |
| L1 beside resident tensors | PDL cases keep A, B or the output in L1 | `l1_cb_budget` subtracts every L1 tensor of the call (output included) and uses the lowest allocated offset |
