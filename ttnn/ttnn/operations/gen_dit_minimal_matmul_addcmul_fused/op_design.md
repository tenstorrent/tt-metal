> **Seed.** This file comes from gen_minimal_matmul (tt-metal #66960; tt-op-lib ops/gen_minimal_matmul, after its 2026-12-02 generality pass), copied and renamed to gen_dit_minimal_matmul_addcmul_fused as the starting point of this run. It describes the seed, not yet gen_dit_minimal_matmul_addcmul_fused's API.
# Operation Design: gen_dit_minimal_matmul_addcmul_fused

> This file replaces the seed's design (genify_matmul, tt-metal #65149 / #65150). It is written against
> gen_dit_minimal_matmul_addcmul_fused's own API: stock `ttnn.experimental.minimal_matmul`'s signature, interleaved tensors only.
> The seed's measured history stays in `changelog.md`. Its interleaved regimes (R1, R1a, R1b, R1e) and their
> perf machinery are kept. Regimes this API cannot reach are listed as `rejected` in the regime table and their
> code is removed (see **Seed port map** at the end).

## Overview

| Field | Value |
|-------|-------|
| Classification | fused: tiled matmul plus a per-element epilogue, in one device program |
| Goal | `out = act(A @ B + bias)`. It replaces stock `ttnn.experimental.minimal_matmul` in Qwen3.8-27B prefill and FLUX.2-dev on Blackhole. There is one public entry point. The op picks its own work split, blocking and data movement from the shapes, dtypes and device grid, and runs exactly one `ttnn.generic_op` dispatch per call. |
| Math | `Y[s, m, n] = Σ_k A[s, m, k] · B[k, n] (+ bias[n])` for every folded leading slice `s`. Then: identity → `Y`. silu → `Y·σ(Y)`. gelu → exact (erf) GELU of `Y`. swiglu → `out[s, m, 32j+c] = silu(Y[s, m, 64j+c]) · Y[s, m, 64j+32+c]`. For A = [prefix, suffix]: `A[s, m, k] = prefix[s, m, k]` for `k < pad32(K_p)`, otherwise `suffix[s, m, k − pad32(K_p)]`. Every padded element is zero. |
| References | `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers.hpp, bias_add_helpers.hpp, sfpu_activation_helpers.hpp, eltwise/api/chain.hpp, mcast/}`, `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/{feature_spec,helpers,axes}.py`, `eval/op_template.py`, the seed's `changelog.md` (measurements), catalog `ttnn/ttnn/operations/examples/master.md` |

### Catalog entries that set knobs

| Entry | Finding used | Knob it sets |
|-------|--------------|--------------|
| `matmul_output_subblock` | 8-tile subblocks are 1.46× faster than 1×1. Under fp32 DEST (4 tiles), 1×4 or 2×2 gets about 1.40×. Only the area matters. | `q_n` quantum on `core_n_tiles` (≤ `Q_N_MAX` = 4; row-aware on 1-D splits) |
| `compute_block_size` | The fixed cost is about 320 ns per phase pass. Coarser blocks give up to 1.65×. | `block_m_tiles × block_n_tiles` defaults to the whole per-core region |
| `double_buffer` | Throughput is flat from 4 to 64 tiles per batch at depth 2×block. 1-tile blocks are bad. | `DEPTH_ACT` = `DEPTH_WEIGHT` = `DEPTH_OUT` = 2; `BLOCK_K_FLOOR` = 8 |
| `trid_double_issue` | Depth 3–4 in flight pays when DRAM binds. | `R1A_PREFETCH_DEPTH` = 3, `ACT_STREAM_DEPTH` = 4 |
| `mcast_topology` | A 2-D split wants A multicast along rows and B down columns: 1.9× on BH. | R1a |
| `shared_input_reuse` | One injector plus a broadcast: 1.7×. | R1b, R1e |
| `noc_placement` | Row-wise core enumeration; reads on NoC0, writes on NoC1. | core order; reader / writer NoC |
| `split_reader` | A second DM RISC pays only when one RISC is issue-bound. | R1a split lines (A line on BRISC), R1b A stream on BRISC |
| `read_coalescing`, `bank_stagger` | Bank-contiguous runs and staggered start banks. | R1b-bank placement, `R1_A_STAGGER` |
| `compute_fusion` | Fuse SFPU epilogues on the matmul output. No DEST-reuse ahead of an FPU op. | the epilogue chain order (FPU bias add first, then SFPU) |
| `width_split` | When Mt is small, split along N. | the 1-D N candidates (R1b) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` (A) | `ttnn.Tensor`, or a list `[prefix, suffix]` | yes | TILE, rank 2–4, `(..., M, K)`, interleaved DRAM / L1. A list has exactly 2 tensors, equal in dtype, layout, rank and every dim but the last. | — | address RT. Segment table RT (`kt_prefix`, suffix address) under `GM_A_SEGMENTS = 2` |
| `weight_tensor` (B) | `ttnn.Tensor` | yes | TILE, `(..., K_B, N)`, every leading dim 1, interleaved. `K_B == A[-1]`, or `pad32(K_p) + pad32(K_s)` for a list. | — | address RT |
| `bias_tensor` | `ttnn.Tensor` | no (positional or keyword) | TILE, `(..., N)`, every dim but the last 1, interleaved; any dtype | `None` | address RT; presence CT (`has_bias`) |
| `fused_activation` | `None` / `ttnn.UnaryWithParam` / `ttnn.UnaryOpType` / `(UnaryOpType, param)` | no | TARGET: SILU; GELU with param 0 / False | `None` | CT `act` |
| `config` | `None` / `ttnn.MinimalMatmulConfig` | no | anything; **never read** | `None` | — |
| `memory_config` | `ttnn.MemoryConfig` | no | interleaved DRAM / L1 | A's memory config (the prefix's for a list) | — |
| `dtype` | `ttnn.DataType` | no | bf16 / bfp8 / bfp4 / fp32 | A's dtype | output CB format CT |
| `compute_kernel_config` | `ttnn.ComputeConfigDescriptor` | no | any fidelity / approx / dst_full_sync; `fp32_dest_acc_en` bool | `default_compute_kernel_config()` = (HiFi2, `fp32_dest_acc_en=True`, `math_approx_mode=False`) | compute config |
| `fuse_swiglu` | bool | no | requires `N % 64 == 0` and no `fused_activation` | `False` | CT `act = swiglu` |

**Exports from `ttnn.operations.gen_dit_minimal_matmul_addcmul_fused`:** `gen_dit_minimal_matmul_addcmul_fused`, `default_compute_kernel_config`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate`. `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/axes.py` imports `INPUT_TAGGERS` and `default_compute_kernel_config`. Passing `None` resolves through that one factory, in the op and in the golden tagger alike.

**`config` is never read.** The op's split, blocking and data movement come only from shapes, dtypes, placement and the device grid. So "a call without it runs as fast as with it" holds by construction.

### Validation order (entry point)

| Step | Check | Raises |
|------|-------|--------|
| 1 | **Contract.** A (each list tensor) or B has rank < 2. B has a leading dim ≠ 1. A single A has `A[-1] != B[-2]`. A list input is not exactly two `ttnn.Tensor`s, or its tensors differ in dtype, layout, rank, or any dim but the last (logical shape, so rows 255 vs 225 are refused). A list has `pad32(K_p) + pad32(K_s) != B[-2]`. The bias's last dim ≠ N, or it has a leading dim ≠ 1. `fuse_swiglu` with `N % 64 != 0`, or `fuse_swiglu` together with `fused_activation`. | `ValueError` |
| 2 | **`validate()`** builds the axes (table below), checks SUPPORTED per axis, then EXCLUSIONS. It also refuses any sharded operand (A, either segment, B, bias), a sharded `memory_config`, a non-TILE B or bias, and list segments in different buffer types. | `UnsupportedAxisValue` / `ExcludedCell` (both `NotImplementedError`) |
| 3 | Resolve the output: `dtype or A.dtype`, `memory_config or A.memory_config()`. Allocate and dispatch. | — |

No device work (allocation, program build or dispatch) happens before step 3. Every `ValueError` and refusal message starts with `gen_dit_minimal_matmul_addcmul_fused:`; the acceptance test matches that prefix. An activation outside TARGET (RELU, approximate GELU, any other unary) is **not** a contract violation. It is the `activation` axis value (`"relu"`, `"gelu_approx"`, …), refused at step 2.

### Registry axes (names exactly as in feature_spec TARGET)

| Axis | Derived from | Phase 0 SUPPORTED | TARGET extra |
|------|--------------|-------------------|--------------|
| `dtype` | A's dtype (the prefix's) | bf16 | bfp8, bfp4, fp32 |
| `weight_dtype` | B's dtype | bf16, bfp8, bfp4 | fp32 |
| `layout` | A's layout | TILE | — |
| `fp32_dest_acc_en` | resolved compute config | True | False |
| `bias` | `"bias"` if `bias_tensor` is given, else `"none"` | `"none"` | `"bias"` |
| `activation` | `"swiglu"` if `fuse_swiglu`. Otherwise `"none"`, or the unary's lower-case name (`op_type.name.lower()`); GELU with any non-zero param is `"gelu_approx"`. The classification is identical to `axes.py::classify_activation`. | `"none"`, `"swiglu"` | `"silu"`, `"gelu"` |
| `alignment` | `tag_alignment` | `tile_aligned`, `m_non_aligned` | `k_non_aligned`, `n_non_aligned` |
| `a_input` | `tag_a_input` | `tensor`, `concat_k` | — |
| `a_batch` | `tag_a_batch` | `single`, `folded` | — |

**INPUT_TAGGERS.** `inputs` is `(A_shape, B_shape)`, or `(A_shape, B_shape, (K_p, K_s))` for a list, where `A_shape` is the prefix's shape with the last dim `K_p + K_s`.
- `tag_alignment`: K is non-aligned if `A_shape[-1] % 32` (2-tuple) or `K_p % 32 or K_s % 32` (3-tuple). N = `B_shape[-1]`, M = `A_shape[-2]`. Returns the first non-aligned in the order K, N, M, else `"tile_aligned"`.
- `tag_a_input`: `"concat_k"` if `len(inputs) == 3`, else `"tensor"`.
- `tag_a_batch`: `"folded"` if any of `A_shape[:-2]` > 1, else `"single"`.

| EXCLUSIONS (op-side) | Reason |
|---|---|
| `{"dtype": ttnn.float32, "fp32_dest_acc_en": False}` | Precision convention (task rule). Permanent. |

`INVALID` (feature_spec): `{"activation": "swiglu", "alignment": "n_non_aligned"}`. **Structural impossibilities:** none to add.

## Tensors

### Input

| Property | A (`input_tensor`, or each list segment) | B (`weight_tensor`) | bias |
|----------|------------------------------------------|---------------------|------|
| Shape | `(..., M, K)`, rank 2–4 | `(..., K_B, N)`, leading dims 1 | `(..., N)`, leading dims 1 (rank ≥ 1) |
| Dtype | bf16 / bfp8 / bfp4 / fp32 (Phase 0: bf16) | bf16 / bfp8 / bfp4 / fp32 (Phase 0: all but fp32) | any; independent of A and B |
| Layout | TILE | TILE | TILE |
| Memory | interleaved, DRAM or L1 | interleaved, DRAM or L1 | interleaved, DRAM or L1 |
| Padding | zero (the op relies on it: padded K contributes 0, padded rows and columns are discarded) | zero | zero |

### Output

| Property | Value |
|----------|-------|
| Shape | `A_shape[:-1] + [N_out]`, with `N_out = N / 2` for swiglu, else `N`. For a list, A_shape is the prefix's leading dims and M. |
| Dtype | `dtype`, else A's dtype |
| Layout | TILE |
| Memory | `memory_config` (interleaved), else A's (the prefix's) memory config, so an L1 A gives an L1 output |

Allocation: `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)`. Dispatch: `ttnn.generic_op([A or prefix, suffix?, B, bias?, out], program_descriptor)`, with the output last. That is exactly one dispatch; the entry point runs no other device op.

---

## Blocking Model

### Tile geometry (alignment-aware, every regime)

| Symbol | Definition |
|--------|-----------|
| `lead` | `prod(A_shape[:-2])` (1 for rank 2) |
| `img_m_tiles` | `ceil(M / 32)` per image: each leading slice is tile-padded on its own |
| `tensor_m_tiles` | `lead · img_m_tiles` (the leading dims fold into the rows; B is shared) |
| `seg_k_tiles` | single A: `(ceil(K / 32),)`. List: `(ceil(K_p / 32), ceil(K_s / 32))` |
| `tensor_k_tiles` | `Σ seg_k_tiles` (= `B[-2] / 32` for a list, `ceil(B[-2] / 32)` for one tensor) |
| `tensor_n_tiles` | `ceil(N / 32)`; `out_n_tiles = tensor_n_tiles / 2` for swiglu (N % 64 == 0 makes it exact), else `tensor_n_tiles` |
| page indices | A segment s: `r · seg_k_tiles[s] + (kt − cum_s)` for global K tile `kt` in segment s. B: `kt · tensor_n_tiles + n` (B's leading 1s add no pages). Out: `r · out_n_tiles + n_out`. Bias: page `n` (its one tile row). Folding is exact because every image is padded separately and images are contiguous in page order. |

No `floor` and no `//` on element counts. A non-aligned K, N or M changes only these `ceil`s. The zero padding of A and B makes padded K tiles contribute 0. Padded output rows and columns land in the output tensor's own padding.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| lead (`s`, leading slices of A) | **independent**: output slice s depends only on A[s] (B is shared) | none of its own: **folded into m** (`tensor_m_tiles = lead · img_m_tiles`), so `block_m_tiles` spans consecutive images | folded | host `_geometry()` | through m | — (folding is final: B never varies along s, so a separate batch axis would only re-read B) |
| m (rows of A / out) | **independent** (a row uses only its own A row). **Reuse-shared for B** under an N split: B does not vary along m. | `block_m_tiles` | `core_m_tiles` (the whole per-core range) unless the L1 solve shrinks it | host `choose_blocking()` → compute CT `block_m_tiles` | `grid_m` lines of the factorization (rows of the physical grid, or a flat list) | knob-turn (extent); the B column multicast is R1a (built) |
| n (cols of B / out) | **independent** (a column uses only its own B column). **Reuse-shared for A** under an M split. swiglu pairs tile `2j` with `2j+1`. | `block_n_tiles` (`out_block_n_tiles = block_n_tiles / 2` for swiglu) | `core_n_tiles` (whole range, quantized to `q_n`, ≥ 2 and even for swiglu) | host `choose_blocking()` → CT `block_n_tiles` | `grid_n` lines | knob-turn; the A row / broadcast multicast is R1a / R1b (built) |
| k (reduction) | **dependent**: every output element sums over all of K | `block_k_tiles` (derived `num_k_blocks`, `last_block_k_tiles`, and the head-ramp delivery schedule) | `tensor_k_tiles` (one resident K-block) if it fits; otherwise the largest that fits with `block_k ≥ min(tensor_k_tiles, BLOCK_K_FLOOR)` | host `choose_blocking()` → CT `block_k_tiles`, `num_k_blocks`, `last_block_k_tiles`; RT ramp table | **not split across cores**: one core owns all of K for its output tiles. This is the decision that keeps results deterministic with no combine. | scheme-change (R1c, deferred) |
| k-segment (prefix / suffix seam) | not an extent: a **page-map discontinuity** on k at `kt_prefix = seg_k_tiles[0]` | — | — | host segment table (RT) | — | — |
| out-subblock | not a blocking axis; the helper's (or raw walk's) DEST decomposition | derived `sb_h`, `sb_w` | operand-aware choice (`SUBBLOCK_UNPACK_AWARE`) with `sb_h·sb_w ≤ dest_limit` | host `choose_subblock()` from the block and `fp32_dest_acc_en` | — | none (tuning) |

**Intermediate data re-tabled.** The partial-sum block, the bias-added block and the epilogue output all carry the output's (m, n) axes. They are produced and consumed **on the core that owns the block**. The one cross-core intermediate is R1b-bank's swiglu partner exchange: an up block ships to its gate core. That exchange splits the epilogue rows between the two partners (`BANK_LOCAL_SWIGLU_XCHG_SPLIT`), so neither partner idles through the other's epilogue. Every injector (R1a, R1b, R1e) is a **communication role**: it computes its own block like every other core, and the R1a split lines and R1b-bank rotate it over the line.

### Work-split rule (core-assignment knob, host `choose_split()`)

`grid = device.compute_with_storage_grid_size()` and `C = grid.x · grid.y`. The DRAM bank count and the bank-to-worker map come from the device (`device.dram_grid_size()`, `ttnn.get_optimal_dram_bank_to_logical_worker_assignment`). Nothing is hardcoded to one board.

- **Candidates.** `(grid_m, grid_n)` with `grid_m · grid_n ≤ C`, `grid_m ≤ tensor_m_tiles` and `grid_n ≤ tensor_n_tiles`. A rectangle placement needs `(grid_m ≤ grid.y and grid_n ≤ grid.x)` or the transpose, which keeps the line multicasts rectangular. `grid_m == 1` or `grid_n == 1` may also run as a flat list of up to C cores. The R1b-bank placement adds bank-run candidates (`bank_candidates()`).
- **Per-core extents.** `core_m_tiles = ceil(tensor_m_tiles / grid_m)` and `core_n_tiles = round_up(ceil(tensor_n_tiles / grid_n), q_n)`, with `q_n` the subblock quantum (row-aware on 1-D splits, forced ≥ 2 and even for swiglu). The used grid is `ceil(extent / core_extent)` per axis.
- **Ranking (`SPLIT_COST_MODEL`).** Every candidate is blocked (`choose_blocking()`) and ranked by `split_cost`, the max of:
  - the padded K-walk: nominal blocks × `tensor_k_tiles` × the tile-K cost (`FPU_CYCLES_PER_TILE_K` × fidelity phases, or the subblock's operand unpacks when those bind);
  - operand reads plus output writes, divided by the DRAM rate;
  - the busiest core's reads over one core's read rate, and its writes over one core's write rate.

  Ties then break on total traffic, then W (per-core output tiles), then the used core count. Each regime prices its own data movement there: line multicast reads once per line, R1b counts its injector, R1e reads B once per rectangle, and an L1 operand byte costs `L1_READ_COST`.

This rule is the core-assignment for every built regime. A new regime (R1f, R1g) enters as **more candidates in the same ranking**, never as a separate selector.

Cores are enumerated row-wise (`noc_placement`). A rectangle placement maps core `(x=j, y=i)` to region `(i, j)`, transposed when the transposed orientation is chosen. Ragged edge regions run the **nominal** block shape: padded-tail blocks carry 0 valid tiles, so the line multicasts stay in lockstep.

### L1 solve (extent knob values, host `choose_blocking()`)

The inventory comes first (Circular Buffers, `l1_ledger.md`). The solve fits the footprint `F` (closed form in the ledger) under

`l1_cb_budget = min(lowest allocated L1 block offset, bank_size − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES`

`l1_tensor_bytes_per_core` counts this op's L1-interleaved tensors (A segments, B, bias, **and the output when it defaults into L1**) as `ceil(pages / C) · page_size` each.

| Step | Rule |
|------|------|
| S1 | Take the whole per-core region and all of K: `block_m = core_m`, `block_n = core_n`, `block_k = tensor_k_tiles`. Accept if `F ≤ budget`. A one-K-block walk with `tensor_k_tiles ≥ SINGLE_WALK_K_BLOCKS · BLOCK_K_FLOOR` is split into 2 K-blocks for read/compute overlap. A one-block walk K cannot split takes operand residency (`RESIDENT_SPLIT_BLOCKS`: the smaller operand stays fronted while the other axis is split). |
| S2 | Keep the region and grow `block_k` to the largest that fits with `cb_partials` (`block_k ≥ BLOCK_K_FLOOR`, ≤ `DEST16_BLOCK_K_MAX` under 16-bit DEST). Then `num_k_blocks = ceil(tensor_k_tiles / block_k_max)` and `block_k = ceil(tensor_k_tiles / num_k_blocks)`, balanced. |
| S3 | Shrink the output block: search `(nb_m, nb_n)` at `block_k = BLOCK_K_FLOOR`, ranked by the same `split_cost` (re-reads against padding). Then grow `block_k` into the rest of the budget. |
| S4 | If even the minimum block does not fit, raise `RuntimeError` naming the budget. This is unreachable for INPUTS / LOOSE_CASES: the minimum footprint is under 100 KB. |

**Every knob is a parameter.** Kernel loops run `for (block_idx = 0; block_idx < num_blocks_this_core; ++block_idx)` and `for (kb = 0; kb < num_k_blocks; ++kb)` over CT/RT values. Every CB page count is computed on the host from the `Blocking` fields that are also passed as CT args. Each knob is defined once, as a module constant in `gen_dit_minimal_matmul_addcmul_fused_program_descriptor.py` or a `Blocking` / `GridChoice` field.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_act_tiles` | `Blocking.depth_act` (`DEPTH_ACT`; `R1A_PREFETCH_DEPTH` / `ACT_STREAM_DEPTH` where those regimes apply) | 2 (R1a prefetch 3, R1b 4, minimum 3) | The next A K-block lands while compute multiplies the current one. Under R1b, three K-blocks of slack between the slowest core's B read and the next A broadcast. |
| `cb_weight_tiles` | `Blocking.depth_weight` | 2 (same overrides) | The same for B, the operand the DRAM-bound shapes stream |
| `cb_output_tiles` | `DEPTH_OUT` × `OUT_WRITE_BATCH_ROW_GROUPS` | 2 × 1 row groups | Compute packs row group r+1 while the writer drains r |
| `cb_act_stage`, `cb_weight_stage` | none: one K-block (the injector's next turn) | 1 | — |
| `cb_partials` | none: exactly one block (mechanism cap) | 1 block | — |
| `cb_bias_row` | none: one N-block row, held across the block | 1 row | — |
| `cb_xchg` | none: one partner block | 1 | — |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST capacity (half-sync; fp32 DEST gives 4 tiles) | `sb_h · sb_w ≤ dest_limit` (`DEST_AUTO_LIMIT`, `dest_helpers.hpp:103`) | `choose_subblock()` with `dest_limit = 4` (fp32) / 8 | ASSERT under `--dev`; otherwise corrupt tiles |
| Subblock grid tiles the block | `sb_h ∣ block_m_tiles`, `sb_w ∣ block_n_tiles` | `block_n` quantized to `q_n`; the subblock is chosen among divisors | missing or duplicated output tiles |
| Packer L1 accumulation (TileRowMajor) | `cb_partials` capacity == `block_m · block_n` **exactly** | allocate exactly one block | accumulation at shifting addresses gives wrong sums |
| Ragged K | `last_block_k_tiles ≤ block_k_tiles`; ramp deliveries ≤ `block_k_tiles` | `LastKBlockInnerDim` / `KS::kv`; the reader pushes nominal pages | garbage K tiles are summed into every output |
| 16-bit DEST running sum | `block_k_tiles ≤ DEST16_BLOCK_K_MAX` (8) when `fp32_dest_acc_en` is False | the S2 cap | precision loss beyond tolerance |
| 16-bit DEST: no partials reload | a multi-K-block walk folds every K-block into `cb_partials` by packer L1 accumulation (`DEST16_NO_RELOAD` -> `GM_DEST16_NO_RELOAD`: raw walk where expressible, else `matmul_block<Interm>` + identity copy; silu / gelu unfolded into the epilogue chain) | compute-kernel walk choice | `matmul_block<Out>` reloads the partials into DEST, which is bit-identical to one in-DEST chain over all of K (the cap above is void), and 16-bit DEST adds round ties away from zero: bf8b 512^3 rel-RMSE 0.0221 > 0.02 |
| swiglu pairing | `block_n` even; every N-region and block starts on an even tile | `q_n ≥ 2`, even | a (gate, up) pair straddles two blocks, giving wrong output |
| Concat seam | a K-block row may straddle `kt_prefix` | `a_segments.hpp` splits the run per segment; the segment is located once per K-block | the suffix is read at the prefix's pitch, giving the wrong operand |
| Line multicast lockstep (R1a, R1b, R1e) | every core of a line walks the same nominal block / K sequence; ring capacity is exactly `depth` slots | grid-uniform `nb_m`, `nb_n`; padded-tail blocks push nominal counts | a multicast lands in a slot the receiver has not reserved: data race or hang |
| R1b rotating injectors | `ACT_STREAM_INJECTORS < depth_act` | host clamp | an injector's next turn has no free slot: deadlock |
| Mcast irregular receiver set | ≤ 3 rectangles per channel (`mcast/host/mcast.hpp:96`) | flat splits take at most 2 (full rows + the partial row) | channel build fails |
| `matmul_block` interm placeholder | `num_k_blocks == 1` and no epilogue pass: `cb_output_tiles` is passed as `interm_buf` (`matmul_block_helpers.hpp:307-314`) | the host omits `cb_partials` | the packer is configured for the wrong format |
| Bias / swiglu column order | `cb_bias_row` must be in the same column order as the block's B columns (gate half then up half on the permuted R1 / R1a walks; the gate core's gate and up columns on the R1b-bank exchange) | the reader permutes the bias row exactly as it permutes B (same function) | bias added to the wrong column |
| Exact GELU | the activation must be `gelu_tile<false>` (accurate); the chain's `Gelu<>` (`eltwise/unary/activations.inl:43-45`) calls `gelu_tile()` with the default `fast_and_approx = true` | use `GeluActivation<0>` (`sfpu_activation_helpers.hpp:50`) or a kernel-local chain element calling `gelu_tile<false>` | the fast approximation is used, a silent precision loss |

### Regimes

Selection: every built regime is a candidate (or a mode of one) in `choose_split()` / `choose_blocking()`. The winner by `split_cost` is the regime, and its mode predicates (`operand_mode()`, `r1a_split()`, `r1_b_mcast()`, `grid.placement == "bank"`) pin the data-movement mode. The minimum against the **DRAM boundary** is: A once, B once, output once, bias once.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1 `interleaved_out_split`** | **built** (seed Phase 0; base of every row below) | the winning candidate has `operand_mode() == 0` (no multicast: tiny K-blocks below `MCAST_MIN_KBLOCK_BYTES`, or single-core rows / columns) | `block_m × block_n`, K-walk `num_k_blocks × block_k`; operand residency variants `act_resident` / `weight_resident` | A crosses DRAM `grid_n'·nb_n` times and B `grid_m'·nb_m` times (residency: the resident operand once per core). Above the minimum by exactly what R1a removes. | Fewer re-reads (`nb` → 1). Per K-block: one handshake and one barrier per operand, one partial pack of the block. Per block: one `matmul_block_init`. |
| **R1a `interleaved_2d_mcast`** | **built** (seed Refinements 3, 11, 16; Perf 2 head ramp) | rectangle placement, `grid_m' > 1`, `grid_n' > 1`, `block_k · max(block_m·a, block_n·b) ≥ MCAST_MIN_KBLOCK_BYTES` (32 KB). Sub-modes: fixed staggered injectors with prefetch (`r1a_prefetch()`: busiest read ≥ 2 × K-walk); **split lines** (`r1a_split()`: A row lines on BRISC/NoC1, B column lines on NCRISC/NoC0, rotating injectors, one-K-block staging, `R1A_LINE_WINDOW` pacing, head ramp) | as R1 | A once per row line (`nb_n`), B once per column line (`nb_m`): **the minimum when `nb = 1`**. NoC: each A K-block goes to `grid_n'−1` receivers, each B K-block to `grid_m'−1`. | Per K-block: one multicast and handshake per line; a bigger `block_k` amortizes them. Grid-sync lamp applies. |
| **R1b `interleaved_stream_mcast_a`** | **built** (seed Refinements 9, 16; tournament 2) | 1-D N split (`grid_m' == 1`), `block_k · block_m · a ≥ ACT_STREAM_MIN_KBLOCK_BYTES`, B bytes ≥ output bytes. A is broadcast from the writer RISC; B streamed per core. | `block_m = tensor_m_tiles`, `block_n = core_n` | A once (broadcast to the split), B once, out once: **the minimum** | Per K-block: one broadcast round |
| R1b-bank (placement `"bank"`) | **built** (seed Refinement 15; swiglu partner exchange, tournament 2; per-injector A channels, Refinement 3) | R1b where `bank_eligible()`: each core streams one DRAM bank's run on its home row; swiglu via `BANK_LOCAL_SWIGLU_XCHG` (scope `"r1b"`). Ranked with its A stream priced (`BANK_LOCAL_A_STREAM_BYTES_PER_CYCLE`: every core receives all of A) | R1b's; columns 8 apart | minimum; B reads are bank-local; 3 rotating A injectors, one fixed-sender channel each (`ACT_STREAM_CHANNELS`: a core acks up to 2 rounds ahead) | as R1b |
| **R1e `interleaved_tall_m_split`** | **built** (seed Refinement 19) | `grid_n' == 1` (M-only split, flat over the grid), at least `R1_A_INFLIGHT_MIN_CORES` cores | `block_m = ceil(core_m / RESIDENT_SPLIT_BLOCKS)` (multiple of `sb_h`), `block_k = K`, `block_n = N` | A once; B (+ bias row) once per rectangle of the split (≤ 2), multicast handshake-free; out once | Fewer M-blocks means fewer row-group pipelines; B is resident regardless |
| R1f `interleaved_two_zone_mcast` | **built, parked** (Refinement 3: `R1F_TWO_ZONE = False`). Each zone is a complete R1 / R1a program of its sub-problem (`Zone`: its own rows `y0`, N range `n0`), built by the shared `_build_program` and merged with `ttnn.merge_program_descriptors` into the one dispatch; ranked by `two_zone_split()` beside the single-zone candidates. Measured: it loses on every cell the ranking hands it (PERF FOCUS 1 164.4 µs vs R1a 8 × 10's 158.0; Qwen M = 512 down 510 vs 429 µs): the zones contend for DRAM and read A twice. | wins `split_cost` among the extra candidates `(main rectangle gm1 × gn1 over N range [0, N1)) + (strip gm2 × gn2 over [N1, N))` on disjoint core sets that cover the grid | per zone, R1a's block on that zone's region | A crosses DRAM once **per zone** (+1× A), B once, out once. PERF FOCUS 1 example below: +5.2 MB of DRAM bought for 110 cores instead of 88. | as R1a |
| R1g `interleaved_b_resident_stream_out` | **built** (Refinement 4, `_r1g_blocking`, `R1G_*` knobs): R1a plus the existing `weight_resident` walk, taken when the region's one-K-block walk does not fit as one block (S1 fails) and before S2. No new CB (`cb_weight_tiles` one slot: `Blocking.depth_weight = 1`). Every block's output rows go out on both NoCs (`TAIL_SPLIT_BLOCKS = 0`: the tail split widened to the whole walk), bank-staggered (`GM_OUT_ROTATE`). "rect" placement only (`R1G_PLACEMENTS`). Ranked with its slab start priced, and against K-walks that pay their trailing output (`SPLIT_TRAILING_OUTPUT`, R1g-walkable output-heavy shapes only). Qwen3.8 out_proj M = 4096: 226.0 → ~166 µs. | short-K, output-heavy shapes: `tensor_k_tiles · core_n · b_tile + depth_act · block_m · tensor_k_tiles · a_tile + out ≤ budget` and it wins `split_cost` (which must price the output stream overlapping the walk) | `block_m` (row groups, multiples of `sb_h`) × `core_n`, `block_k = tensor_k_tiles` (one K-block, no `cb_partials`) | **minimum** (B once by column-line multicast, delivered during the first M-block; A once per row line; out once), and the output write **overlaps** the walk instead of trailing it | Fewer M-blocks means fewer A rounds; the B slab is resident regardless |
| R1c `interleaved_split_k` (combine) | **deferred**: no LOOSE or FEATURE case under-fills the grid (`grid_m'·grid_n' < C/2`). The only such shape is the regression suite's deep-K numerics probe (2 × 16 output tiles, K = 512 tiles), which has no perf target. | `grid_m'·grid_n' < C/2` and `tensor_k_tiles ≥ 2·BLOCK_K_FLOOR` | R1 block × K-slice `core_k = ceil(tensor_k_tiles / grid_k)` | A, B once. NoC adds `(grid_k−1) · block_m · block_n · p_tile` per block. | Fewer slices mean fewer partial transfers |
| R1d `interleaved_batched` | **rejected**: unreachable. B's leading dims must be 1 (contract), so the batch axis always folds into m. | — | — | — | — |
| R2 / R2a / R3 / R3a / R4 (sharded A, dram-sharded B) | **rejected**: unreachable. Every tensor of this op is interleaved; a sharded operand or `memory_config` is refused. Superseded by R1a / R1b / R1b-bank for the same shapes. | — | — | — | — |
| R5 `k_split_full` | **rejected**: superseded by R1 / R1c. The combine traffic is `C·M·N·4 B`. | — | — | — | — |
| R6 `per_tile_dot` | **rejected** dead end: superseded everywhere by R1's coarse region | — | 1×1 | A re-read `tensor_n_tiles` times, B `tensor_m_tiles` times | — |
| R7 `concat_then_R1` (materialize [prefix \| suffix]) | **rejected**: violates "read both segments in place" and one-dispatch. Superseded by the segment table in every regime. | — | — | an extra copy of A | — |

**R1f topology (PERF FOCUS 1: Qwen3.8 gate_up, M = 512 → 16 tile rows, N = 272 tiles, K = 160 tiles, on an 11×10 grid).**
- The rectangle split caps at 8 row bands × 11 = 88 cores. Each core holds 2 × 25 tiles; the K-walk alone is about 1.25× the roofline.
- Zone 1 is physical rows 0–7: 8 bands of 2 rows × 11 column lines over `N1 = 220`. Each core holds 2 × 20 = 40 tiles.
- Zone 2 is physical rows 8–9: 2 bands of 8 rows × 11 cores over `N2 = 52`. Each core holds 8 × ≤ 5 = 40 tiles.
- The busiest core drops from 50 to 40 tiles (the ideal is 39.6).
- Zone 1 runs R1a as built. Zone 2's B columns are per-core (no column line), and its A runs on its own 2 row lines.
- Each zone is its own kernel group and its own pair of `ttnn.Mcast` channels on disjoint core sets. That is exactly the seed's per-role kernel-group structure, so no kernel changes beyond the zone's line membership RT args.
- The zone split is chosen by the cost model (`N1`, band heights, `q_n`), never hardcoded. Zone 2's 8 × 5 block runs 4 × 1 subblocks, so the ranking prices its operand-unpack cost (`tile_k_cycles`).

**R1g topology (PERF FOCUS 2: Qwen3.8 out_proj, M = 4096 → 128 tile rows, K = 48, N = 160; 11 × 10 → e.g. 11 bands of ≤ 12 rows × 10 column lines of 16 columns).**
- Each core's B slab (48 × 16 bfp4 = 432 KB) is delivered once down its column line, in K-blocks during the first M-block.
- The slab then stays fronted in `cb_weight_tiles` (`InputPolicy::WaitAndRetainOnLastBlock`; compute pops after the walk).
- A arrives per M-block (`block_m × 48`) on the row line.
- Every M-block packs its row groups straight to `cb_output_tiles` (no `cb_partials`: one K-block), and the writer drains them while the next M-block multiplies. The 42 MB output therefore streams across the whole walk rather than after it.
- The tail split (`tail_split.hpp`) still applies to the last M-block.

### Traffic ranking (all candidate splits)

| Rank | Split | DRAM crossings (A, B, out) | Cross-core traffic | Verdict |
|------|-------|---------------------------|--------------------|---------|
| 1 | 2-D (M×N) with row / column line multicast (R1a; R1g is its B-resident walk) | 1, 1, 1 | A to `grid_n'−1` per row line, B to `grid_m'−1` per column line | cheapest; **built** |
| 1' | 1-D N with A broadcast (R1b / R1b-bank) when `tensor_m_tiles` is small | 1, 1, 1 | A (small) broadcast to the whole split | cheapest for small M; **built** |
| 1'' | 1-D M with B multicast per rectangle (R1e) for tall, narrow shapes | 1, ≤ 2 (small B), 1 | B to each rectangle | cheapest when B is tiny; **built** |
| 2 | two-zone 2-D (R1f) | 2, 1, 1 | as R1a per zone | +1× A over rank 1. It fills the grid where rank 1 is occupancy-capped and the shape is compute-bound; it trades bytes against occupancy explicitly. **Deferred**. |
| 3 | split-K + fixed-order combine (R1c) | 1, 1, 1 | `(grid_k − 1) · out_block · 4 B` per block | pays only when the output split under-fills (< C/2); **deferred** |
| 4 | 2-D or 1-D, per-core reads (R1) | `grid_n'`, `grid_m'`, 1 | none | the stepping stone; still selected where K-blocks are too small to multicast |
| 5 | K-only split (R5) | 1, 1, 1 | `C·M·N·4 B` | rejected |

The primary split is the **independent M×N output split**. It needs no combine, it reaches the DRAM minimum under line multicast, and it fills the grid on every LOOSE case except the M = 512 projections (16 tile rows). Those are R1f's target.

### Block schedule (per core; logical schedule across reader / compute / writer)

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // (m-block, n-block), n fastest
    load_kblocks(block_idx);             // reader (+ writer A line / A stream): A block_m×kv, B kv×block_n per delivery
    matmul_accumulate_block(block_idx);  // compute: the whole K-walk into DEST / cb_partials
    epilogue_block(block_idx);           // compute: [+bias row] -> [silu | gelu | swiglu] -> pack (absent for identity)
    store_block(block_idx);              // writer (+ reader tail share): row groups -> output
}
```

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_kblocks` | per delivery: A `block_m × kv`, B `kv × block_n` (`kv` = ramp width, `block_k`, or `last_block_k`). swiglu: B (and the bias row) column-permuted so the gate half precedes the up half. Concat: one read run per segment per K-row. | resident operand (R1 residency, R1e B, R1g B slab) | one barrier per delivery per operand; one multicast + handshake per delivery per line (R1a / R1b); segment located once per delivery; bias row read once per block (`nb_n == 1`: re-pushed without re-reading) |
| `matmul_accumulate_block` | `block_m × block_n × (num_k_blocks × block_k)` | block partial sums in `cb_partials` (Float32 under fp32 DEST) across K-blocks | `compute_kernel_hw_startup` once per kernel; matmul init + reconfig once per block; one partial pack of the block per K-block (L1 accumulation); with one K-block and no epilogue pass, packed straight to `cb_output_tiles` |
| `epilogue_block` | in `block_m × block_n`, out `block_m × out_block_n` | `cb_bias_row` (one N-block row) | chain / bias-helper init once per block; activation init once per kernel (packer-thread `ActivationInitHelper`); the epilogue runs as **one** pass that packs the output tile (bias, activation and swiglu fused into it) |
| `store_block` | row groups `sb_h × out_block_n` (× `OUT_WRITE_BATCH_ROW_GROUPS`) | — | one write barrier per row-group batch; the last block's rows are split between writer (NoC1) and reader (NoC0) per the tail policy |

**Stall-shadow.**
- **Compute waits on K deliveries.** The work independent of that wait is the next delivery's reads and the previous block's store. The head ramp shortens the first wait, injectors issue delivery kb+1 before multicasting kb (R1a prefetch, R1b `ACT_STREAM_AHEAD`), and split-line injectors pace their turn's reads over the `R1A_LINE_WINDOW` rounds before it.
- **The writer waits on row groups, and the reader idles after its K-walk.** The reader takes a share of the last block's output writes (tail split).
- **R1g.** The output of M-block i is written while M-block i+1 multiplies. This reorder is legal because output rows are independent (m is independent).
- **Bias.** Adding bias before the activation is fixed by the math (act is not linear), so the bias cannot move into the K-walk's first pack. Within the epilogue the bias add costs one FPU op per tile in the same DEST window, so it adds no pass.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Grid synchronization (R1a at small M) | Full participation via 2-D lines can leave per-core work so small that line handshakes dominate (Qwen3.8 M = 512 out_proj: 16 × 160 tiles over ~88 cores, ~29 tiles each) | fewer, larger regions (the `split_cost` ranking with a raised handshake term), or R1b-bank on the same shape |
| Overlap (output tail) | The default walk writes a block's output after its last K-block. With K short and the output large, the write trails the compute. | R1g (built, Refinement 4), or `OUT_WRITE_BATCH_ROW_GROUPS` > 1 |
| Subblock quantum `q_n` | Pads `core_n` to a multiple of 4 for a 1×4 subblock | `q_n = 2` (2×2 subblock, same area) on M = 512 shapes |
| `BLOCK_K_FLOOR = 8` | The partial pack per K-block costs `block_m · block_n` fp32 packs per `block_k` multiplies; at LoFi it can bind | `BLOCK_K_FLOOR` ∈ {12, 16} on Qwen3.8 prefill |
| Packer-thread activation | `SiluActivation` / `GeluActivation<0>` run SFPU on the packer thread, serialized with the pack | a math-thread chain element in the epilogue chain (same single pass) |
| Bias row single slot | One `cb_bias_row` slot: the next block's bias read waits for this block's epilogue pop | `depth_bias = 2` when `nb_n > 1` |
| R1b injectors | `ACT_STREAM_INJECTORS = 3` rotating; more spreads the A reads, fewer cuts handshakes | 2 and 4 on FLUX prompt FF1 |
| K-walk stagger | Every core starts at kb = 0 and hits the same banks | start each line at `line_idx % num_k_blocks` (changes the fp32 order per core; deterministic; gated on tolerance) |

---

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A (DRAM / L1 interleaved, 1 or 2 segments) → `cb_act_tiles` | A dtype tiles | reader (NCRISC, NoC0): `TensorAccessor` per segment through `a_segments.hpp`. R1a split lines and R1b: the **writer** (BRISC, NoC1) is `cb_act_tiles`' producer and runs the A line / stream. | Rows ≥ `tensor_m_tiles` and K tiles past the delivery's valid width are not read; nominal pages are pushed. Concat: global K tile `kt < kt_prefix` → prefix page `r·kt_prefix + kt`, else suffix page `r·kt_suffix + (kt − kt_prefix)`. |
| B → `cb_weight_tiles` | B dtype | reader (NCRISC, NoC0); R1a column-line injector (staging → multicast); R1e rectangle injector (one-shot) | K-row-major within the delivery. swiglu: CB column `c` ← B column `n0 + (c < h ? 2c : 2(c−h)+1)`, `h = block_n / 2`. R1b-bank: bank runs. |
| bias row → `cb_bias_row` | bias dtype | reader, `block_n` tiles of the bias's single tile row per block, **in the same column permutation as B** | R1e: rides B's delivery tail |
| compute: `cb_act_tiles` × `cb_weight_tiles` → DEST / `cb_partials` | partials Float32 (fp32 DEST) / Float16_b | `matmul_block` (helper walk) or `kw::matmul_accumulate_interm` (raw walk, seed-measured) | one K-block and no epilogue pass: packed straight to `cb_output_tiles` |
| compute epilogue: `cb_partials` (+ `cb_bias_row`, `cb_xchg`) → `cb_output_tiles` | output dtype | Block Operation Realization #3 | one pass |
| `cb_output_tiles` → output (DRAM / L1 interleaved) | output dtype | writer (BRISC, NoC1), `TensorAccessor(out)`; tail share on the reader (NoC0) | skips rows ≥ `tensor_m_tiles` and columns ≥ `out_n_tiles` |

### Inter-Tensix contracts (built regimes, kept from the seed)

| Regime | Contract |
|--------|----------|
| R1a fixed | Row injector `(x = off_i, y = i)` multicasts each A delivery into its row line's `cb_act_tiles` slot; the column injector does the same for B. Staggered so no core injects both. `ttnn.Mcast` RowMajor / ColumnMajor groups, separate semaphore ids. Receivers reserve → ack → wait → push. |
| R1a split lines | A row lines on the writer (`act_mode = 3`), B column lines on the reader; `McastRotatingSenderConfig` over the line (round r sent by line core r % length, `line_stream.hpp`); one-K-block staging (`cb_act_stage` / `cb_weight_stage`), loopback into the sender's own slot. |
| R1b | One `ttnn.Mcast` group = the whole split (+ a partial-row rectangle on flat splits). The writer produces `cb_act_tiles` on every core. Rotating injectors with split ack / wait (`rx_split.hpp`). |
| R1b-bank | Units are B columns 8 apart (one bank run). 3 rotating A injectors. swiglu exchange: the up core ships its accumulated up block (partials format) into the gate core's `cb_xchg` with a semaphore handshake; the epilogue rows are split between the partners. |
| R1e | One fixed injector per rectangle reads B (+ the bias row into the tail) and multicasts it handshake-free once. |
| R1f (built, parked) | Per zone, R1a's channels on that zone's core set: each zone is its own descriptor (semaphore ids per core, so the zones reuse ids on disjoint cores), merged. |
| R1g (built, Refinement 4) | R1a's fixed channels. The B column line delivers the slab once (one delivery, the first M-block); the A row line delivers per M-block. The reader serves its NoC0 share (`TAIL_NC_PCT`) of block b − 1's rows right after pushing block b's operands (post / done mailbox of the tail split; no deadlock: block b − 1's output needs only operands ≤ b − 1 and output slots whose batches were already served). |
| R1c (deferred) | Slice s ≠ 0 packs its fp32 block and unicasts it to slice 0's `cb_partials_in` (semaphore-gated). Slice 0 adds the partials **in slice order** before the epilogue, which keeps results bit-identical across calls. |

### TARGET values as regimes / unlock class

| TARGET axis value | Unlock class | Why (axis character) |
|---|---|---|
| dtype `bfloat8_b`, `bfloat4_b`, `float32` | knob-turn | `cb_act_tiles` format = A dtype and tile bytes come from the tensor (the solve prices fp32's 4 KB tiles). The default output dtype follows A. fp32 with 16-bit DEST is an EXCLUSION. |
| weight_dtype `float32` | knob-turn | `cb_weight_tiles` format |
| fp32_dest_acc_en `False` | knob-turn | `cb_partials` Float16_b, `dest_limit = 8`, `block_k ≤ DEST16_BLOCK_K_MAX` |
| bias `bias` | phase addition, no blocking change | adds `cb_bias_row`; forces the Interm path (`cb_partials`) so the bias is added in the epilogue pass; every regime's reader gains the row read (R1e: in B's tail) |
| activation `silu`, `gelu` | phase addition, no CB | the activation joins the pass that packs the output (Realization #3b / #3c) |
| alignment `k_non_aligned` | knob-turn (host only) | `ceil` per segment in the segment table; padded K is zero in A and B |
| alignment `n_non_aligned` | knob-turn (host only) | `ceil(N/32)`; the writer writes the padded last tile column; the bias's padding is zero, and `act(0) = 0` for silu / gelu |
| memory_config / A in L1 | built | interleaved accessors serve DRAM and L1 alike; `l1_cb_budget` subtracts L1 tensors |
| sharded placements | outside this op | refused (`UnsupportedAxisValue`) |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_m × block_n` output tiles with the full K-walk |
| Grid | `device.compute_with_storage_grid_size()`; the logical `(grid_m', grid_n')` (or bank layout) from `choose_split()`, enumerated row-wise |
| Per-core work | region `core_m × core_n`; `num_blocks_this_core = nb_m · nb_n` (grid-uniform under multicast); walk order m-block then n-block (n fastest) |
| Remainder | Edge regions: `rows_valid = min(core_m, tensor_m_tiles − i·core_m)` and `cols_valid = min(core_n, tensor_n_tiles − j·core_n)` (RT args); every count uses `ceil` per image. Compute always runs the nominal block. |
| Unused cores | Cores outside the chosen split get no kernels, except landing-zone cores inside a multicast rectangle, which run only the receiving kernel. |
| Regime selection | `choose_split()` + mode predicates (Regimes table). One public entry point serves every regime. |
| Regime-pinned tests | The implementer's unit tests assert the chosen plan (`plan()` returns grid / blocking / mode) for: R1a fixed and split lines (2-D, multi-K-block), R1b and R1b-bank (one tile row, wide N), the swiglu exchange, R1e (tall, N ≤ 4 tiles), one-K-block S1 (no `cb_partials`), and a concat_k walk whose K-block straddles the seam. Shapes are chosen so these plans hold on any grid ≥ 8×8. The acceptance test covers the same shapes numerically. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_act_tiles` | 0 | A tile bytes | `depth_act · block_m · block_k` | spans m, k; streams n | A dtype | reader (R1a split lines, R1b: writer) | compute | kernel |
| `cb_weight_tiles` | 1 | B tile bytes | `depth_weight · block_k · block_n` (+ `row_tail` pages under R1e) | spans k, n; streams m (resident across m under `weight_resident` / R1e / R1g) | B dtype | reader | compute | kernel |
| `cb_bias_row` | 2 | bias tile bytes | `block_n` (only if `has_bias`); `2 · block_n` under the R1b-bank exchange (gate half, up half) | spans n; streams m, k | bias dtype | reader | compute | one block |
| `cb_act_stage` | 6 | A tile bytes | `block_m · block_k` (R1a split lines only) | spans m, k | A dtype | writer | writer (multicast source) | kernel |
| `cb_weight_stage` | 7 | B tile bytes | `block_k · block_n` (R1a split lines only) | spans k, n | B dtype | reader | reader (multicast source) | kernel |
| `cb_output_tiles` | 16 | out tile bytes | `DEPTH_OUT · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · out_block_n` | spans out n; streams m (row groups), k | output dtype | compute | writer | kernel |
| `cb_partials` | 24 | 4096 (fp32 DEST) / 2048 | `block_m · block_n` exactly; allocated iff `num_k_blocks > 1` or an epilogue pass exists (`has_bias`, swiglu, or silu / gelu on the raw K-walk; #3a on the helper walk folds into the matmul pack) | spans m, n; streams k | Float32 if `fp32_dest_acc_en` else Float16_b | compute | compute | one block |
| `cb_xchg` | 25 | partials tile bytes | `GM_SWX_ROWS · block_n`: the receiver's kept rows, row-offset by the sender (R1b-bank swiglu exchange only) | spans m (half), n | partials format | writer (NoC write from the partner; local CB handshake) | compute | one block |

The stage CBs (6, 7) and `cb_partials` are produced and consumed by the same kernel (scratch / helper-internal spill). No other kernel touches them. Indices 3, 4, 5 and 17 (seed: gate row, residual, A shard, output shard) are freed.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_kblocks` | per delivery: A `block_m × kv`, B `kv × block_n`; bias row `block_n` | dataflow (`TensorAccessor`, `a_segments.hpp`, Mcast) | A segments, B, bias | `cb_act_tiles` (+`block_m·block_k` nominal per push), `cb_weight_tiles` (+`block_k·block_n`), `cb_bias_row` (+`block_n` per block) | pushed `num_k_blocks` times per block |
| 2a | `matmul_accumulate_block` (identity, no bias) | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k, num_k_blocks, 1)` | `matmul_block<false, true, LastBlockTarget::Out, TileRowMajor, …, LastKBlockInnerDim, …>`, or the raw walk + identity drain (`NONE_RAW_WALK`) | `cb_act_tiles`, `cb_weight_tiles` (wait / pop per K-block; residency: retain) | `cb_output_tiles` (row groups) | `cb_partials` empty |
| 2b | `matmul_accumulate_block` (an epilogue pass follows) | same | `matmul_block<…, LastBlockTarget::Interm, …>` or `kw::matmul_accumulate_interm` | same | `cb_partials`: the whole block fronted | full block in `cb_partials` |
| 3a | `epilogue_unary_block` (silu / gelu, no bias) | `block_m × block_n` | helper walk: folded into 2a as `matmul_block<…, Activation = SiluActivation \| GeluActivation<0>>` (no separate pass). Raw walk: the identity drain chain gets a kernel-local `SiluExact` / `GeluExact` unary element (`silu_tile`, `gelu_tile<false>`). | `cb_partials` (raw walk) | `cb_output_tiles` | `cb_partials` empty |
| 3b | `epilogue_bias_block` (bias, ± silu / gelu) | `BiasAddShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_n)` | `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation>` with `Activation ∈ {NoneActivation, SiluActivation, GeluActivation<0>}` | `cb_partials` (popped per row group), `cb_bias_row` (caller waits before the block, pops after) | `cb_output_tiles` | `cb_partials` empty |
| 3c | `epilogue_swiglu_block` (± bias) | grid `(block_m, block_n/2)` | `eltwise_chain`: gate → D0 and up → D1, then the seed's `SwiGluMul` element (`gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp`), then `PackTile<cb_output_tiles>`. **No bias:** `CopyTile<Strided>` for gate (base 0, stride `block_n`) and up (base `block_n/2`). **With bias:** `BinaryFpu<Add, input(cb_partials, None, None), BroadcastDim::Row input(cb_bias_row)>` for each of gate → D0 and up → D1 (Strided partials range; bias base 0 for gate, `block_n/2` for up), then `SwiGluMul`. R1b-bank exchange: up comes from `cb_xchg` (its bias columns sit in `cb_bias_row`'s up half). | `cb_partials` (caller waits `block_m·block_n` before, pops after; Strided needs `(None, None)`), `cb_bias_row` (caller-managed), `cb_xchg` | `cb_output_tiles` (`block_n/2` per row) | `cb_partials` empty |
| 4 | `store_block` | row groups `sb_h × out_block_n` | dataflow | `cb_output_tiles` (wait / pop per row-group batch) | output | — |

`LastKBlockInnerDim` returns the delivery width (`KS::kv`) for each K-block (the hook at `matmul_block_helpers.hpp:206-212`).

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | helper prerequisite | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles)`; then `ActivationInitHelper<…>::init()` once when `act ∈ {silu, gelu}` (packer-thread path) | `matmul_block_helpers.hpp:100-106`; `sfpu_activation_helpers.hpp:76-108` | Reverse is mandatory (in0 → SrcB) | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `matmul_block_helpers.hpp:339-371` (shape `:139-170`; `LastBlockTarget` `:62`; `OutputCBLayout` `:47`; `InputPolicy` `:77`; `InitMode` `:108`; `Activation` `:296-300`; interm placeholder `:307-314`) | `packer_l1_acc = true`, `Out` / `Interm`, `TileRowMajor`, `KBlockInnerDimFn`, `Activation` | `cb_act_tiles`, `cb_weight_tiles`, `cb_partials` | `cb_output_tiles` / `cb_partials` | `MatmulBlockShape` `in0_block_k`, `num_k_blocks`, and through `sb_*` the subblock counts |
| `matmul_accumulate_block` (raw walk) | raw_api | `kw::matmul_accumulate_interm` (`kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp`) | seed, measured | — | same | `cb_partials` | same extents |
| `epilogue_unary_block` | helper | `SiluActivation`, `GeluActivation<0>` | `sfpu_activation_helpers.hpp:44`, `:50`; apply `:110-140` | Fast = 0 (exact GELU) | — | — | — |
| `epilogue_bias_block` | helper | `compute_kernel_lib::add_bias_bcast_rows` | `bias_add_helpers.hpp:156-170` (shape `:38-53`; prerequisites `:101-105`; `Activation` `:116-120`) | `RowBroadcast`, `TileRowMajor` (must match the matmul) | `cb_partials`, `cb_bias_row` | `cb_output_tiles` | `BiasAddShape` (same block) |
| `epilogue_swiglu_block` | helper | `compute_kernel_lib::eltwise_chain` | `eltwise/api/chain.hpp:619-620`; `CopyTile` `:553-557`; `BinaryFpu` `:562-573`; `PackTile` `:588-592`; `StridedTileRange` `:286-291`; `BroadcastDim` `:330-335` | + the kernel-local `SwiGluMul` element on the chain's `BinaryOp` CRTP extension point (`eltwise/core/chain.inl:489-490`) | `cb_partials`, `cb_bias_row`, `cb_xchg` | `cb_output_tiles` | `IterationShape::grid(block_m, block_n/2)`; `EPILOGUE_BLOCK_TILES` lanes |
| line / stream multicast | helper | `McastArgs<>`, `sender().send()`, `receiver().receive()`; host `ttnn.Mcast`, `McastConfig`, `McastFixedSenderConfig`, `McastRotatingSenderConfig` | `mcast/kernel/mcast_args.hpp`; `mcast/host/mcast.hpp:96` (`McastConfig`), `:108` (fixed), `:115` (rotating), `:131` (`Mcast`) | — | — | `cb_act_tiles` / `cb_weight_tiles` on the receivers | the payload = one delivery |
| `load_kblocks`, `store_block` | raw dataflow API (no compute helper applies) | `TensorAccessor` + `noc_async_read_tile` / `noc_async_write_tile` + barriers / trids | `tech_reports/tensor_accessor/tensor_accessor.md` | — | — | — | pages per delivery / row group |

**Raw-API entries (kept from the seed, each measured).**

| Raw entry | Helper considered and rejected | Mismatch (file:line) | Why the helper cannot express it |
|-----------|-------------------------------|----------------------|----------------------------------|
| `kw::matmul_accumulate_interm` (raw K-walk) | `matmul_block<…, Interm>` | `matmul_block_helpers.inl` writes the DEST offset (SETC16) before each output tile | Measured ~1 FPU cycle per 16-cycle LoFi tile-K, and a per-K-block drain on the unpack thread. PERF FOCUS 1 (seed): 466 → 441 µs, bit-identical. Text-encoder gate: 404 → 379 µs. |
| `SwiGluMul` chain element (raw SFPI) | `Sigmoid<>` + `MulBinary<>` chain elements (`eltwise/unary/activations.hpp:24`, `eltwise/binary/sfpu/basic.hpp:28`) | there is no fused silu(a)·b element | Two SFPU passes and an extra DEST copy: 85.3 → 46.6 µs on the isolated focus epilogue. It is a chain element, so the chain still owns init / sync / reconfig. |
| `rx_split.hpp` split ack / wait | `ReceiverPipe::receive(round)` (`mcast/kernel/pipes`) | `receive()` fuses ack(r) with wait(r) | An injector could not issue its next turn's reads between ack and wait (Tournament 2, measured) |
| `SiluExact` / `GeluExact` (raw-walk drain only) | chain `Gelu<>` (`eltwise/unary/activations.inl:43-45`) | calls `gelu_tile()` with `fast_and_approx = true` | the exact GELU is required. `SiluActivation` / `GeluActivation<0>` are used wherever a helper pack exists (2a, 3b). |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| bias (3b) | add | `cb_partials`: All | `cb_bias_row`: Row0 (bias (…, N): row 0 of each tile) | Row |
| bias + swiglu (3c) | add | `cb_partials` (gate / up, Strided): All | `cb_bias_row` (gate half / up half): Row0 | Row |
| swiglu | mul (SFPU, DEST) | silu(gate): All | up: All | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Exact vs approximate GELU | The chain's `Gelu<>` is the fast approximation; TARGET gelu is erf GELU (torch reference) | `GeluActivation<0>` on helper packs; a kernel-local `gelu_tile<false>` element on the raw-walk drain |
| Bias / B column permutation | swiglu blocks permute B into gate half then up half; an unpermuted bias row adds gate bias to up columns | the reader's bias read uses the same column-map function as its B read |
| Concat seam with non-aligned K | K_p = 94 → the prefix holds 3 tiles, the suffix starts at K tile 3 (B row 96) | the segment table uses `ceil(K_i/32)`; never `K_i // 32` |
| Default output placement | the seed defaulted to DRAM; this op must default to A's memory config (L1 A → L1 output) | `out_mc = memory_config or A.memory_config()`; `l1_cb_budget` counts the L1 output |
| Contract vs refusal | swiglu + N % 64, swiglu + fused_activation, bad shapes: `ValueError`. RELU / gelu_approx / ROW_MAJOR: refusals. | contract checks run before `validate()`; activation classification is shared with `axes.py` |
| `fused_activation` forms | `UnaryWithParam`, bare `UnaryOpType`, `(op, param)` tuple; GELU param `False` / 0 is exact | one normalizer `unary_of()` (same logic as `axes.py`) |
| Determinism | `test_regression.py` requires bit-identical repeats | no cross-core K combine in any built regime; per-core K order fixed (ramp schedule is deterministic) |
| `TAIL_POLICY_TORUS` table | a per-arch NoC torus constant; absent for an arch, the policy falls back | derive the torus from the device when an API exists; never from harvesting |
| Packer L1 acc + bias helper | `add_bias_bcast_rows` requires L1 accumulation off after the Interm matmul | `pack_reconfig_l1_acc(0)` after each Interm walk (seed) |
| fp32 partials reload via SrcA | fp32 partials unpack to SrcA as tf32 for the bias add / drain | Within `(float32, True)` tolerance per the seed. If an fp32-output cell misses, enable unpack-to-dest fp32 for `cb_partials`. |
| Grid-dependent plans | 11×10 on p300c; other grids pick other regimes | everything is derived from the device; plan-pinned tests use shapes stable on grids ≥ 8×8 |
| L1 budget with an L1 output | a default-L1 output of a large call takes per-core L1 | `l1_tensor_bytes_per_core` includes the output before the solve |

## Seed port map (Phase 0)

| Seed item | Action | Reason |
|-----------|--------|--------|
| Signature `genify_matmul(A, B, bias=, activation=, residual=, gate=, dtype=, memory_config=, compute_kernel_config=, chunks=)` | **Replace** with `gen_dit_minimal_matmul_addcmul_fused(input_tensor, weight_tensor, bias_tensor=None, *, fused_activation, config, memory_config, dtype, compute_kernel_config, fuse_swiglu)` | the stock API |
| `default_compute_kernel_config()` HiFi4 | **Change** to HiFi2, fp32 DEST, approx off | stock default |
| output memory default DRAM | **Change** to A's memory config | stock behavior |
| axes `placement`, `epilogue`, `weight_batch` | **Replace** with `bias`, `activation`, `alignment`, `a_input`, `a_batch` per feature_spec | new TARGET |
| R2 / R2a / R3 / R3a / R4 (descriptor branches, `gen_dit_minimal_matmul_addcmul_fused_ds_act.hpp`, `cb_act_shard`, `cb_output_shard`, the BS / DS / sharded-B knobs) | **Remove** | unreachable (rejected rows) |
| R1d batched B (`grid_b`, `weight_batch_stride`) | **Remove**; `tensor_batches = 1` | B leading dims are 1 |
| `chunks` (`out_chunks.hpp`) | **Remove** | not in the API |
| addcmul, bias_relu (`cb_gate_row`, `cb_residual_tiles`, PACK_RELU) | **Remove** | not in the API |
| bias epilogue (`add_bias_bcast_rows`) | **Keep and generalize**: bias with every activation (3b, 3c) | TARGET bias × activation |
| swiglu (`SwiGluMul`, column permutation, R1b-bank exchange) | **Keep** | Phase 0 |
| A segments (`a_segments.hpp`, any count) | **Keep**, restricted to exactly 2, with `ceil(K_i/32)` segment tiles | new contract |
| R1, R1a (fixed, prefetch, split lines, ramp), R1b, R1b-bank, R1e, tail split, split cost model, L1 solve, operand-aware subblocks | **Keep** | measured perf work; every one applies to interleaved tensors |
| unary silu / gelu | **Add** (refinement): packer-thread `Activation` / drain element | TARGET |

> 2026-12-01 (op library): `compute_kernel_config` also takes the native `ttnn.DeviceComputeKernelConfig`; the op builds the descriptor from its four fields that reach the compute kernel (`changelog.md`).
