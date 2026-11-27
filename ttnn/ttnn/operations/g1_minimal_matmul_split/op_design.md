# Operation Design: g1_minimal_matmul_split

> **Lineage.** Rewritten for g1_minimal_matmul_split's API (tt-metal #66960, Phase 1 of Op-Genify #65058) from the seed
> genify_matmul design (#65149 / #65150). The seed's interleaved Blocking Model, split cost model and multicast regimes
> are kept; regimes this API cannot reach (sharded A / B / output, batched B, A as K segments) and epilogues outside
> TARGET (relu, addcmul) are recorded as `rejected — unreachable` and their code paths are removed. `changelog.md`
> holds the seed's measurements; the knob names below are the seed's host constants
> (`g1_minimal_matmul_split_program_descriptor.py`).

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (tiled matmul + bias + per-element epilogue + chunked output write, one device program) |
| Goal | Replace stock `ttnn.experimental.minimal_matmul_split` on Blackhole for FLUX.2-dev's split projections (DiT QKV ×3, `time_mod` ×17, VAE mid-block QKV ×3). One public entry point; the op picks its own split, blocking and data movement from the shapes, dtypes, placement and device grid, and runs exactly one `ttnn.generic_op` dispatch per call that writes every chunk straight into its own output tensor. |
| Math | `Y[..., m, n] = Σ_k A[..., m, k] · B[k, n]` (+ `bias[n]`). Epilogue: none → `Y`; gelu → `gelu_exact(Y)`; swiglu → `S[..., m, 32j + c] = silu(Y[..., m, 64j + c]) · Y[..., m, 64j + 32 + c]`. Split: `outputs[ch] = Z[..., ch·w : (ch+1)·w]`, `Z` = the epilogue result, `w = width(Z) / chunks`. |
| References | `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template,ttnn-cb-memory-fundamentals}.md`; `ttnn/cpp/ttnn/kernel_lib/{matmul_block_helpers,bias_add_helpers,sfpu_activation_helpers,dest_helpers}.hpp`; `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp`; `ttnn/cpp/ttnn/kernel_lib/mcast/{kernel/mcast_args.hpp,host/mcast.hpp}`; `eval/golden_tests/g1_minimal_matmul_split/{feature_spec,helpers,axes,test_translated,test_regression}.py`; `eval/op_template.py`; seed `changelog.md` and `l1_ledger.md` (this directory) |

### Catalog entries that set knobs (`ttnn/ttnn/operations/examples/master.md`)

| Entry | Finding used | Knob it sets |
|-------|--------------|--------------|
| `matmul_output_subblock` | 8-tile subblocks ≈1.46× over 1×1 at LoFi; under fp32 DEST (4 tiles) 1×4 / 2×2 ≈1.40×; only the area matters | `Q_N_MAX = 4` subblock quantum on `core_n_tiles`; perf lamp L1 (balance vs subblock area at HiFi2) |
| `double_buffer` | flat from 4 to 64 tiles per batch at depth 2×block; 1-tile blocks are bad | `DEPTH_ACT = DEPTH_WEIGHT = 2`, `BLOCK_K_FLOOR = 8` |
| `trid_double_issue` | DRAM-bound streams want 3–4 blocks in flight | `ACT_STREAM_DEPTH = 4`, `ACT_STREAM_AHEAD = 2` (R1b); lamp L3 |
| `compute_block_size` | ~320 ns fixed cost per pass per phase; coarser blocks up to 1.65× | `block_m_tiles × block_n_tiles` = the whole per-core region by default (S1) |
| `mcast_topology` | 2-D split: A along rows, B down columns, 1.9× on BH | R1a `interleaved_2d_mcast` |
| `shared_input_reuse` | one injector + broadcast, 1.7× | R1b `interleaved_stream_mcast_a`; R1e B multicast |
| `noc_placement` | row-wise core enumeration; reads NoC0, writes NoC1 | core enumeration (`row_wise=True`); reader/writer NoCs |
| `split_reader` | a second DM RISC helps only when one is issue-bound | R1b / R1a-split-lines A stream on the writer RISC |
| `read_coalescing`, `bank_stagger` | one call per contiguous bank run (3.2×); stagger the start bank | R1b bank-local B runs (`ACT_STREAM_BANK_LOCAL`), `R1_A_STAGGER` |
| `compute_fusion` | fuse SFPU epilogues on the matmul output; no DEST-reuse ahead of an FPU op | GELU in the matmul / bias `Activation` slot; SwiGLU SFPU element in the chain |
| `width_split` | small Mt → split along N | `grid_m = 1` factorizations (R1b) for M of one to a few tile rows |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` (A) | `ttnn.Tensor` | yes | rank ≥ 2 (TARGET: 2–4), (..., M, K); TILE; interleaved DRAM / L1 | — | address RT |
| `weight_tensor` (B) | `ttnn.Tensor` | yes | (K, N), or (1, …, 1, K, N); TILE; interleaved DRAM / L1 | — | address RT |
| `chunks` | `int` (not `bool`) | no | ≥ 1; `N % chunks == 0`; `(N / chunks) % 32 == 0` | 3 | `GM_OUT_CHUNKS` define (reader + writer); chunk addresses RT |
| `dim` | `int` | no | −1 only | −1 | — (contract only) |
| `bias_tensor` | `ttnn.Tensor` or None | no | (…, 1, N): last dim N, every other dim 1; TILE (one tile row); interleaved | None | address RT; presence CT |
| `fused_activation` | None / `(UnaryOpType.GELU, False)` / `UnaryWithParam(GELU, 0)` | no | exact GELU only; a bare `UnaryOpType.GELU`, `(GELU, True)` or any other op → `UnsupportedAxisValue` | None | epilogue CT |
| `config` | `ttnn.MinimalMatmulConfig` or None | no | anything | None | **ignored**: never read, never hashed, never validated |
| `memory_config` | `ttnn.MemoryConfig` or None | no | DRAM or L1 **interleaved** (sharded → `UnsupportedAxisValue`) | A's memory config | — (output allocation) |
| `dtype` | `ttnn.DataType` or None | no | bf16 / bfp8_b / fp32 | A's dtype | output CB format CT |
| `compute_kernel_config` | `ttnn.ComputeConfigDescriptor` or None | no | any fidelity / approx; `fp32_dest_acc_en` bool | `default_compute_kernel_config()` | compute kernel config |
| `fuse_swiglu` | `bool` | no | needs `(N / chunks) % 64 == 0`, no `fused_activation` | False | epilogue CT |

**Exports from `ttnn.operations.g1_minimal_matmul_split`:** `g1_minimal_matmul_split`, `default_compute_kernel_config`,
`INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate`. `default_compute_kernel_config()` returns
`ComputeConfigDescriptor(math_fidelity=HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)` (the stock default; the
seed's HiFi4 default changes). `None` resolves through this one factory in the op; `eval/.../axes.py` imports the same
factory. `math_fidelity` and `math_approx_mode` are passed through to the compute kernel unchanged.

### Entry-point order

| Step | Check | Raises | Message must contain |
|------|-------|--------|----------------------|
| 1 | `chunks` not an `int`, a `bool`, or `< 1` | `ValueError` | `minimal_matmul_split requires chunks >= 1` |
| 2 | `dim != -1` | `ValueError` | `minimal_matmul_split currently only supports dim=-1` |
| 3 | `N % chunks != 0`, `N = B.shape[-1]` | `ValueError` | `must be divisible by chunks` |
| 4 | `(N / chunks) % 32 != 0` | `ValueError` | `must be a multiple of TILE_WIDTH` |
| 5 | A or B rank < 2; `A[-1] != B[-2]`; a leading dim of B ≠ 1; `fuse_swiglu` with `fused_activation is not None`; `fuse_swiglu` with `(N / chunks) % 64 != 0`; bias last dim ≠ N or any other bias dim ≠ 1 | `ValueError` | (descriptive) |
| 6 | `validate()`: sharded A, B, bias or `memory_config` → `UnsupportedAxisValue`; non-exact-GELU `fused_activation` → `UnsupportedAxisValue`; B or bias not TILE → `UnsupportedAxisValue`; then SUPPORTED per axis; then EXCLUSIONS | `UnsupportedAxisValue` / `ExcludedCell` (`NotImplementedError` subclasses from `ttnn.operations._op_contract`) | — |
| 7 | Resolve `dtype`, `memory_config`; allocate `chunks` outputs; build the descriptor; one `ttnn.generic_op` | — | — |

Contract checks (1–5) run before the support gate, so a call outside SUPPORTED still gets `ValueError` for a contract
violation (the translated validation tests use fp32 A and B, outside Phase 0 SUPPORTED).

### Registry axes (names exactly as in feature_spec TARGET)

| Axis | Derived from | Phase 0 SUPPORTED | TARGET − SUPPORTED |
|------|--------------|-------------------|--------------------|
| `dtype` | `input_tensor.dtype` | bf16, bfp8_b, fp32 | — |
| `weight_dtype` | `weight_tensor.dtype` | bf16, bfp8_b | fp32 |
| `layout` | `input_tensor.layout` | TILE | — |
| `fp32_dest_acc_en` | resolved compute config | True, False | — |
| `bias` | `bias_tensor is not None` | False, True | — |
| `activation` | `"swiglu"` if `fuse_swiglu`, `"gelu"` if exact GELU, else `"none"` (classification mirrors `axes.py::classify_activation`) | none, swiglu | gelu |
| `alignment` | `tag_alignment` | tile_aligned, m_non_aligned | k_non_aligned |
| `chunks` | `tag_chunks` | single, split | — |
| `chunk_tiles` | `tag_chunk_tiles` | even, odd | — |

| INPUT_TAGGERS (`inputs = (A_shape, B_shape, chunks)`) | Rule |
|---|---|
| `tag_alignment` | K = A[-1], M = A[-2]: `"k_non_aligned"` if K % 32, else `"m_non_aligned"` if M % 32, else `"tile_aligned"` |
| `tag_chunks` | `"single"` if chunks == 1 else `"split"` |
| `tag_chunk_tiles` | parity of `B[-1] / chunks / 32`: `"even"` / `"odd"` |

| EXCLUSIONS | Kind |
|---|---|
| `{"dtype": ttnn.float32, "fp32_dest_acc_en": False}` | permanent (precision convention) |
| `{"weight_dtype": ttnn.float32, "fp32_dest_acc_en": False}` | permanent (precision convention) |
| `{"bias": True, "activation": "swiglu"}` | Phase 0 only (refinement: bias + SwiGLU) |

`INVALID` (feature_spec, not the op): `{"activation": "swiglu", "chunk_tiles": "odd"}`. **Structural impossibilities:**
none to add.

## Tensors

### Input

| Property | A (`input_tensor`) | B (`weight_tensor`) | bias |
|----------|----|----|----|
| Shape | (..., M, K), leading dims fold into M, each image tile-padded on its own | (K, N) or (1, …, 1, K, N) | (…, 1, N), one padded tile row (row 0 valid) |
| Dtype | bf16 / bfp8_b / fp32 | bf16 / bfp8_b (fp32: refinement) | bf16 / bfp8_b / fp32 (page format follows the tensor) |
| Layout | TILE | TILE | TILE |
| Memory | interleaved, DRAM or L1 | interleaved, DRAM or L1 | interleaved, DRAM or L1 |

### Output

| Property | Value |
|----------|-------|
| Count | `chunks` tensors, returned as a Python `list` (also for `chunks == 1`) |
| Shape | `A.shape[:-1] + [w]`, `w = N / chunks` (`N / chunks / 2` with `fuse_swiglu`) |
| Dtype | `dtype`, else A's dtype |
| Layout | TILE |
| Memory | `memory_config`, else `input_tensor.memory_config()` (DRAM or L1 interleaved) |

Allocation: `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)` per
chunk. Dispatch: `ttnn.generic_op([A, B, (bias), out_0, …, out_{chunks−1}], descriptor)` — the outputs last, exactly one
dispatch.

---

## Blocking Model

### Tile geometry (alignment-aware, per image)

| Symbol | Definition |
|--------|-----------|
| `lead` | `prod(A.shape[:-2])` (1 for rank 2) |
| `img_m_tiles` | `ceil(M / 32)` per image |
| `tensor_m_tiles` | `lead · img_m_tiles` (B is one matrix: the leading dims fold into M, each image padded on its own) |
| `tensor_k_tiles` | `ceil(K / 32)` (k_non_aligned: the last K tile's padding is zero in A and B, as `from_torch` writes it) |
| `tensor_n_tiles` | `N / 32` (exact: the contract makes `N / chunks` a tile multiple) |
| `out_n_tiles` | `tensor_n_tiles / 2` (swiglu) else `tensor_n_tiles` |
| `chunk_w_tiles` | `out_n_tiles / chunks` |
| page indices | A `r · tensor_k_tiles + k`; B `k · tensor_n_tiles + n` (leading 1-dims of B add no offset); bias `n`; output tile (r, gc) → tensor `gc / chunk_w_tiles`, page `r · chunk_w_tiles + gc % chunk_w_tiles` (`kernels/out_chunks.hpp`) |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| lead (A's leading dims) | **independent**; folded into m because B does not vary along it | none of its own: spanned by `block_m_tiles` | folded (`tensor_m_tiles = lead · img_m_tiles`) | host `_geometry()` | with m | — (B has no batch: batched regimes unreachable) |
| m (rows of A / output) | **independent** (an output row uses only its A row); **reuse-shared for B** under any split of n — B does not vary along m | `block_m_tiles` | `core_m_tiles` (whole per-core range) unless the L1 solve shrinks it | host `choose_blocking()` → compute CT | logical grid dim `grid_m` (rect: grid rows or columns; flat/bank: 1) | knob-turn (extent); B reuse = R1a column lines / R1e B multicast (built) |
| n (columns of B / output) | **independent** (an output column uses only its B column); **reuse-shared for A** under any split of m — A does not vary along n | `block_n_tiles` (output `out_block_n_tiles` = `block_n_tiles / 2` for pair-unit swiglu) | `core_n_tiles` (whole per-core range, quantized to `q_n`) unless the solve shrinks it | host `choose_blocking()` → compute CT | `grid_n` (rect / flat), or bank-strided units (R1b-bank) | knob-turn (extent); A reuse = R1a row lines / R1b broadcast (built) |
| swiglu pair (2-tile sub-axis of n) | **independent across pairs, coupled within** (one output tile reads its gate and up tile) | `q_n_min = 2` (pair units) or 1 with the partner exchange | 2 / 1 (exchange) | `Geometry.q_n_min` | a pair never straddles a core or block (pair units), or gate and up columns live on partner cores and the up block is exchanged (R1b-bank) | — |
| k (reduction) | **dependent**: every output element sums over all of K | `block_k_tiles` (+ `num_k_blocks`, `last_block_k_tiles`) | `tensor_k_tiles` (one resident K-block) if it fits, else the largest fitting `≥ BLOCK_K_FLOOR`; one-K-block walks re-split into `SINGLE_WALK_K_BLOCKS = 2` (R1a: `MIN_K_BLOCKS = 8`) for overlap | host `choose_blocking()` → CT | **not split across cores** — every built regime keeps all of K for an output tile on one core: deterministic, no combine | scheme-change R1c (deferred) |
| chunk (output tensor index) | **not a compute axis**: an addressing partition of the output n axis | none — a block may straddle chunk boundaries; the store writes one run per chunk | — | `chunk_w_tiles` (host) → writer/reader RT chunk table | follows n | — |
| out-subblock (inside a block) | not a blocking axis: the helper's DEST decomposition | derived `sb_h`, `sb_w` | `choose_subblock(block_m, block_n, dest_limit, geom)`: cheapest `tile_k_cycles`, then area, then `sb_w`; `dest_limit = 4` (fp32 DEST) / 8 | host, from the block + `fp32_dest_acc_en` | — | tuning only |

**Intermediate data re-tabled.** The K-accumulated block, the biased block and the epilogue output carry the same (m, n)
axes as the output and are produced and consumed on the core that owns the block. No stage runs on one designated core
while others wait. Injectors (R1a lines, R1b A broadcast, R1e B multicast) are a **communication role**: every injector
also owns a full compute region. The swiglu partner exchange splits the epilogue rows between the two partners
(`BANK_LOCAL_SWIGLU_XCHG_SPLIT`), so neither partner idles through the other's epilogue.

### Work-split rule (core-assignment knob, host `choose_split()`)

`grid = device.compute_with_storage_grid_size()`, `C = grid.x · grid.y`, DRAM banks from `device.dram_grid_size()` and
`ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, NOC_0)` — never hardcoded.

| Candidate family | Shape | Placement |
|------------------|-------|-----------|
| rect | `(grid_m, grid_n)` with `grid_m ≤ grid.y, grid_n ≤ grid.x` | core (x = j, y = i) owns region (i, j) |
| rect_t | `grid_m ≤ grid.x, grid_n ≤ grid.y` | transposed |
| flat | `grid_m == 1` or `grid_n == 1`, up to `C` cores row-wise | row-wise list (≤ 2 multicast rectangles) |
| bank | `grid_m == 1`, all `C` cores, units = bank-strided B columns (or pairs) | `BANK_LOCAL_PLACEMENT = "row"`: a bank's units go to its NoC0 home row; spare rows fill the most loaded class |
| fold_t / fold (Refinement 5, `FOLD_SPLIT`) | one axis longer than `grid.x` by ≤ `FOLD_MAX_EXTRA_BANDS` (1): `grid.x < grid_m`, `grid_n ≤ grid.x`, `grid_n + (grid_m − grid.x) ≤ grid.y` (fold_t; fold: m ↔ n) | the main rectangle as rect_t (fold: rect) over the first `grid.x` bands; extra band `grid.x + t` in the spare physical row `grid_n + t` below it, cross band j at x = j (`fold_core()`). Equal `core_m × core_n` regions on every core, so the walk is unchanged; one line of the other axis becomes irregular (main row + its extra cell) |

Per candidate: `core_m_tiles = ceil(tensor_m_tiles / grid_m)`, `core_n_tiles = round_up(ceil(tensor_n_tiles / grid_n),
q)` for `q ∈ {q_n, q_n_min}` with `q_n = max(q_n_min, min(Q_N_MAX / h_row, pow2_floor(n_per)))`. Every candidate is
blocked by `choose_blocking()` and ranked by `split_cost` = max(padded K-walk × `tile_k_cycles` × fidelity phases,
(operand reads + output writes) / DRAM rate, busiest core's reads / one core's rate, busiest core's writes / one core's
rate), then traffic, then W, then cores (`SPLIT_COST_MODEL = True`). `chunks` does not enter the ranking: a chunk
boundary costs no traffic.
A fold (`choose_split_among` over the folds, the best rectangle's orientation first) replaces the best rectangle only
when both are compute-bound (`split_cost`'s K-walk ≥ `FOLD_MIN_WALK_RATIO` = 1.5 × every other term) and the fold is
`FOLD_MIN_GAIN` (3 %) cheaper: its irregular line is a cost `split_cost` does not price, and on balanced splits it lost
(512 × 5120 × 3072 fp32 A HiFi4 173 → 215 µs at walk / other 1.03). Single-block QKV (72 × 288 tiles): every rectangle
needs ≥ 7 × 29 = 203 tiles per core; the 12 × 9 fold_t gives 6 × 32 = 192 on 108 cores.

### L1 solve (extent knob values, host `choose_blocking()`)

Inventory first (Circular Buffers, `l1_ledger.md`): two operand streams, the K-accumulator, the output row stream, plus
one bias row when `bias`. Each is irreducible (separate operands; the accumulator's Float32 page cannot share with the
output format and both are live on the last K-block; the epilogue packs straight into the destination). A solve remains
necessary because `tensor_k_tiles` spans 1..512+ and per-core regions span 1..~300 tiles.

`l1_cb_budget = min(lowest allocated L1 block offset, bank − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES`, where
`l1_tensor_bytes_per_core` counts every L1-resident tensor of this call (A, B, bias, **every output chunk**).

| Step | Rule |
|------|------|
| S1 | whole region, one K-block (`block_k = tensor_k_tiles`); accept if `F ≤ budget` (then `SINGLE_WALK_K_BLOCKS` re-split for overlap) |
| S2 | whole region, K-walk: `block_k_tiles_max` = largest fitting `bk`; accept if `≥ BLOCK_K_FLOOR`; balanced `block_k = ceil(K_t / ceil(K_t / bk_max))`; 16-bit DEST caps `block_k ≤ DEST16_BLOCK_K_MAX = 8` (precision) |
| S3 | shrink the output block `(nb_m, nb_n)` minimizing re-read bytes (a split_cost ranking), then grow `block_k` |
| S4 | nothing fits → `RuntimeError` naming the budget. Unreachable for INPUTS / LOOSE / FEATURE cases: the minimum footprint is < 100 KB, fp32 A included |

**Every knob is a parameter.** Kernel loops run over `num_blocks_this_core` and `num_k_blocks` (CT/RT). Every CB page
count is computed on the host from the same `block_*` / `depth_*` values passed as CT args.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_act_tiles` | `depth_act` (K-blocks) | `DEPTH_ACT = 2`; R1b K-walk `ACT_STREAM_DEPTH = 4` (fallback ≥ `ACT_STREAM_MIN_DEPTH = 3`); R1a prefetch `R1A_PREFETCH_DEPTH = 3` | reader/injector fills kb+1 (and kb+2) while compute multiplies kb |
| `cb_weight_tiles` | `depth_weight` | `DEPTH_WEIGHT = 2`; R1b K-walk `ACT_STREAM_DEPTH`; R1a prefetch 3 | the B stream runs ahead of compute (the DRAM-bound operand of PERF FOCUS 2 / time_mod) |
| `cb_output_tiles` | `depth_out` (row-group batches of `OUT_WRITE_BATCH_ROW_GROUPS`) | 2 | compute packs row group r+1 while the writer drains r |
| `cb_partials` | none — exactly one block (mechanism cap) | 1 block | — |
| `cb_bias_row` | none — one N-block row per block | 1 row | — |
| `cb_xchg` (swiglu exchange) | none — the partner rows of one block | 1 | — |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST capacity (half-sync; fp32 DEST halves it) | `sb_h · sb_w ≤ DEST_AUTO_LIMIT` (`dest_helpers.hpp:103`) | `dest_limit = 4` (fp32) / 8 in `choose_subblock` | DEST overflow, corrupt tiles |
| subblock grid tiles the block | `sb_h ∣ block_m_tiles`, `sb_w ∣ block_n_tiles` | the subblock is chosen among divisors; `core_n_tiles` quantized to `q` | missing / duplicated output tiles |
| packer L1 accumulation, TileRowMajor | `cb_partials` capacity == `block_m · block_n` exactly | allocate exactly one block | accumulation lands at shifting addresses → wrong sums |
| ragged K (balanced split) | last K-block valid width `last_block_k_tiles` | `KBlockInnerDimFn` returns it on the last block; the reader pushes nominal page counts | garbage K tiles summed into every output |
| 16-bit DEST K chain | in-DEST K run ≤ `DEST16_BLOCK_K_MAX = 8` | `Geometry.block_k_cap` | bf16 running sum swamps small addends (rel-RMS 0.185 at K = 16384) |
| swiglu pairing (pair units) | `block_n_tiles` even, block / core start column even | `q_n_min = 2`; contract `N / chunks % 64 == 0` | a (gate, up) pair straddles two blocks → wrong output |
| swiglu exchange | `GM_SWX_ROWS ∈ {block_m, block_m / 2}` | shared rows only for even `block_m` | rows computed twice or never |
| `matmul_block` interm placeholder | `num_k_blocks == 1`, epilogue none: no `cb_partials` | pass `cb_output_tiles` as `interm_buf` (`matmul_block_helpers.hpp:300-310`) | packer configured for the wrong format |
| chunk store | a block row may straddle any number of chunks (chunk width ≥ 1 tile, odd allowed) | `out_chunks::locate` once per block; one write run per chunk | tiles written into the wrong tensor / offset |
| R1b rotating injectors | `ACT_STREAM_INJECTORS < depth_act` | clamp at host | an injector reserves past its next turn → deadlock |
| multicast rectangles (helper) | irregular receiver set ≤ 3 rectangles; rotating senders need one rectangle | flat splits use a fixed injector; bank split is one rectangle | helper assert / missed receivers |

### Regimes

All tensors are interleaved (TARGET has no sharded placement). Selection: `choose_split()` picks the candidate; the
operand mode follows from it (`operand_mode()`), then the sub-mode gates. Exactly one program descriptor per call.

| Regime | Status | Predicate | Block | Data movement vs. minimum (DRAM: A, B, bias once; outputs once) | What a bigger block buys |
|--------|--------|-----------|-------|----------------------------------------------------------------|--------------------------|
| **R1 `interleaved_out_split`** | **built** — stepping stone and fallback when a multicast gate fails | candidate rect / rect_t / flat with `operand_mode == 0` (no mcast gate passes) | `block_m × block_n`, K-walk `num_k_blocks × block_k` | A crosses DRAM `grid_n' · nb_n` times, B `grid_m' · nb_m` times; outputs once. Above minimum by the factors R1a/R1b/R1e remove. | Fewer re-reads (`nb_n`, `nb_m` → 1); per K-block one handshake + barrier per operand, one partial pack of the block; one `matmul_block` init per block |
| **R1a `interleaved_2d_mcast`** (+ split lines, injector prefetch, K head ramp, fold) | **built** (seed Refinements 3, 11, 16; fold: Refinement 5) — DiT QKV M = 2048 / 2304 (PERF FOCUS 1; M = 2304 on the 12 × 9 fold_t), VAE QKV if the cost model ranks it first | rect / rect_t / fold_t / fold (fold: fixed injectors only, no split lines — rotating senders need rectangular lines) with `grid_m' > 1, grid_n' > 1` and `block_k · max(block_m · a, block_n · b) ≥ MCAST_MIN_KBLOCK_BYTES` (32 KB); split lines when `R1A_SPLIT_MIN_RATIO ≤ busiest read / K-walk < R1A_PREFETCH_MIN_RATIO`; prefetch above it | as R1 | A crosses DRAM `nb_n` times, B `nb_m` times (once each when the region is one block); NoC: each A K-block multicast to `grid_n' − 1` line peers, each B K-block to `grid_m' − 1` | Per K-block: one line multicast + handshake per operand; a larger `block_k` amortizes them (grid-sync lamp L5) |
| **R1b `interleaved_stream_mcast_a`** (flat) | **built** (Refinement 9) — 1-D N splits that the bank split cannot take | flat with `grid_m' == 1, grid_n' > 1`, `block_k · block_m · a ≥ ACT_STREAM_MIN_KBLOCK_BYTES`, B bytes ≥ output bytes | `block_m = tensor_m_tiles`, `block_n = core_n_tiles` | A once (one injector) + NoC broadcast to `grid_n'` cores; B once; outputs once — the minimum | Per K-block: one broadcast round + handshake |
| **R1b-bank** (bank-local B runs, rotating A injectors, swiglu partner exchange) | **built** (Refinement 15 + tournament 2) — PERF FOCUS 2 (M = 256) and `time_mod` (M = 1) | candidate bank: interleaved **DRAM** B whose aligned page == tile (`b_banks > 0`), `grid_m' == 1`; swiglu via `BANK_LOCAL_SWIGLU_XCHG` when the cell's own choice is an R1b walk | `block_m = tensor_m_tiles`, `block_n` = the core's bank units | B once in contiguous bank runs (one read per K row per run), A once + one broadcast to the grid rectangle, bias once, outputs once — the minimum. swiglu exchange adds `block_m · block_n / 2` partial tiles per core over the NoC (one direction per row half) | Per K-block round: one A broadcast; the per-round floor `BANK_LOCAL_ROUND_CYCLES` is amortized by larger `block_k` |
| **R1e `interleaved_tall_m_split`** | **built** (Refinement 19) — tall, narrow shapes (VAE mid-block QKV form: M = 16384, N = 768, K = 512) | rect/flat with `grid_n' == 1`, `weight_resident`, ≥ `R1_A_INFLIGHT_MIN_CORES` for the A in-flight cap | `block_m = ceil(core_m / RESIDENT_SPLIT_BLOCKS)`, `block_k = K`, `block_n = N` | A once, B + bias row once per multicast rectangle (`R1_B_MCAST`, ≤ 2), outputs once | Fewer M-blocks → fewer row-group pipelines; B is resident regardless |
| R1c `interleaved_split_k` (K split + fixed-order combine) | **deferred** — every model call (LOOSE_CASES) fills the grid on its independent axes (smallest: `time_mod` 1 × 1632 tiles, PERF FOCUS 2 8 × 288), so R1c would serve only small correctness cells (`(1, 32, 4096) × (4096, 512)`: 16 output tiles; the deep-K regression probe: 48), none with a perf target. Reachable: a K-slice index is one more outer range on R1's K-walk; the combine is a fixed-order (slice 0 … `grid_k − 1`) gather of `block_m · block_n` fp32 partials to the slice-0 core, so repeats stay bit-identical | `grid_m' · grid_n' < C / 2` and `tensor_k_tiles ≥ 2 · BLOCK_K_FLOOR` | R1 block × K slice `ceil(K_t / grid_k)` | A, B once; NoC adds `(grid_k − 1) · block_m · block_n · p_tile_bytes` per block | Fewer slices → fewer partial transfers |
| R5 `k_split_full` | **rejected** — superseded by R1 / R1c | — | — | combine traffic `C · M · N · 4 B` dwarfs the operand saving | — |
| R6 `per_tile_dot` (1×1 output blocks, operands re-fetched per tile) | **rejected** — dead end, superseded everywhere by the coarse region | — | 1×1 | A re-read `tensor_n_tiles` times, B `tensor_m_tiles` times | — |
| R7 `full_width_then_slice` (write Y once, then split it into chunks) | **rejected** — violates "every chunk written straight into its own tensor"; superseded by the chunk-addressed store (zero extra traffic) | — | — | outputs cross DRAM 3× instead of once | — |
| R2 / R2a / R3 / R3a / R4 (sharded A, dram-sharded B) | **rejected — unreachable**: sharded A, B, bias and outputs are outside TARGET (`UnsupportedAxisValue`). R4's coalesced bank streaming lives on in R1b-bank on interleaved B | — | — | — | — |
| R1d `interleaved_batched`; A as K segments | **rejected — unreachable**: B's leading dims must be 1 and A is one tensor | — | — | — | — |

**Regime-selection function** (`plan()` → `choose_split()` → `operand_mode()`): pinned by the predicates above; the
implementer keeps `plan()` callable on host so tests can assert the chosen regime per shape (Work Distribution).

### Traffic ranking (all candidate splits)

| Rank | Split | DRAM crossings (A, B, out) | Cross-core traffic | Verdict |
|------|-------|---------------------------|--------------------|---------|
| 1 | 2-D (m × n) + row/column line multicast (R1a) | `nb_n`, `nb_m`, 1 (1, 1, 1 with a one-block region) | A to `grid_n' − 1` per line, B to `grid_m' − 1` per line | cheapest when both m and n fill a rectangle; **built** |
| 1' | 1-D n split + A broadcast, bank-local B (R1b-bank) | 1, 1, 1 | A (≤ 3 MB on the model calls) to every core | cheapest for M of one to ~8 tile rows: B is the whole cost and moves once at bank-run granularity; **built** |
| 1'' | 1-D m split + B multicast per rectangle (R1e) | 1, ≤ 2, 1 | B (< 1 MB) to every core of its rectangle | cheapest for tall, narrow shapes (B small, A and out dominate); **built** |
| 3 | 2-D, per-core reads (R1) | `grid_n'`, `grid_m'`, 1 | none | stepping stone; fallback below the mcast gates |
| 4 | split-K + combine on top of R1 (R1c) | 1, 1, 1 | `(grid_k − 1) · block · 4 KB` per block | pays only when the grid is under-filled; deferred |
| 5 | 1-D m split, per-core B reads | 1, `C`, 1 | none | dominated by R1e |
| 6 | K-only split (R5) | 1, 1, 1 | `C · M · N · 4 B` | rejected |

The primary split is the **independent m × n output split** in the shape the cost model ranks cheapest; no built regime
splits the dependent axis, so every output tile is accumulated on one core in a fixed K order (bit-identical repeats).

### Block schedule (per core; logical schedule across reader / compute / writer)

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // (m-block, n-block), n fastest
    load_kblocks(block_idx);            // reader (+ writer as A injector in R1b / split lines): A, B K-blocks
    matmul_accumulate_block(block_idx); // compute: one matmul_block walk over all K-blocks
    load_bias_row(block_idx);           // reader: bias row of this N-block (bias only)
    exchange_partner_block(block_idx);  // writer: swiglu exchange only (R1b-bank, XCHG)
    epilogue_block(block_idx);          // compute: bias / gelu / swiglu over the accumulated block
    store_block(block_idx);             // writer (+ reader tail share): row groups → chunk tensors
}
```

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_kblocks` | per K-block: A `block_m × block_k`, B `block_k × block_n` (pair-unit swiglu: B columns permuted gate-half then up-half) | nothing (streams); R1e: B resident across M-blocks | one reserve/push per operand per K-block; one read barrier (or trid wait) per K-block; one multicast + handshake per operand per K-block (R1a / R1b) |
| `matmul_accumulate_block` | `block_m × block_n × (num_k_blocks × block_k)` | the block's running sums in `cb_partials` (Float32 under fp32 DEST) across all K-blocks | `compute_kernel_hw_startup<SrcOrder::Reverse>` once per kernel; matmul init + format reconfig once per block (epilogue none: once per kernel, lamp L2); one partial pack of the block per K-block |
| `load_bias_row` | `block_n` bias tiles (tile row 0) | the row across the block's epilogue | one read per block, pushed **after** the block's last K-block (a single slot must not stall the next block's K prefetch) |
| `exchange_partner_block` | the partner rows (`GM_SWX_ROWS` or `block_m − GM_SWX_ROWS`) × `block_n` | own partials stay fronted | one NoC write burst + one READY / DATA semaphore pair per block |
| `epilogue_block` | in `block_m × block_n`, out `block_m × out_block_n` | the bias row | one bias-helper / chain init per block; GELU init once per kernel (boot) |
| `store_block` | row groups `sb_h × out_block_n` | — | one write flush per row-group batch; the last block's rows split between the writer (NoC1) and the reader (NoC0, `TAIL_NC_PCT` / `TAIL_POLICY`) |

**Stall-shadow.**
- *Compute waits on K-blocks.* Independent work in that window: the next block's prefetch and the previous block's store
  (depth-2 rings, separate writer). R1a/R1b injectors issue the DRAM read of K-block kb+1 before the multicast of kb
  (`R1A_INJECTOR_AHEAD`, `ACT_STREAM_AHEAD`); R1b-bank cores issue their B reads for kb before waiting on A round kb (B
  does not depend on A's arrival).
- *The reader idles after its last K-block.* The last block's output rows are its stall-shadow work (tail write split).
- *Bias.* The add commutes with the K-sum, so the bias may be lifted ahead of the K-walk into the accumulator's initial
  value — removing the post-K epilogue pass from the critical path. This changes FP order (bias rounded into the first
  partial) and is gated on the precision baseline: lamp L4.
- *swiglu exchange.* A gate core waits on its partner's up rows. Its own rows' epilogue cannot start before that (each
  output tile needs both halves); the shared-rows split already halves the wait's dependent work. Nothing else is
  independent of it.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 PERF FOCUS 1 balance vs subblock area | A (1, 2304, 6144) × (6144, 9216) is 72 × 288 output tiles on 110 cores (ideal 188.5 per core) and runs at the FPU rate per tile-K, so the busiest core's tile count *is* the runtime. `Q_N_MAX = 4` quantization gives 224 tiles per core (8 × 28 or 7 × 32); M over 11 columns with `q = 1` gives 7 × 29 = 203 but only 1×1 subblocks (7 and 29 are prime). At HiFi2 a 1×1 subblock's operand unpack (~24 cycles) stays under the FPU's 2 × 17.5, so `split_cost` prices them alike | the split the cost model does not pick (224 @ 1×4 vs 203 @ 1×1); and a 7 × 29 region run as a 7 × 28 block (1×4 subblocks) plus a 7 × 1 strip in the same K-walk | **Refinement 3 (measured)**: the epilogue-none raw walk clips each block to its valid columns (`CLIP_PADDED_COLUMNS`, a 1 × tail subblock: 7 × 29 in 15-wide blocks computes 203 tiles, not 210) and takes the K head ramp (`NONE_RAW_WALK_RAMP`): 1105.9 → 1055.9 µs. Forced alternatives measured slower: 7 × 29 one block 1 × 1 / bk 3 1186.6 µs, 7 × 32 region (2 × 7 × 16, 1 × 4) 1173.0, 7 × 32 one block bk 2 1194.7. `split_cost`'s `padded_work` still prices the nominal blocks |
| L2 matmul re-init per block / raw K-walk | epilogue none needs no re-init between blocks; `NONE_RAW_WALK` trades the helper's last-K reload for an identity copy and is gated to compute-bound splits | `InitMode::None` after the first block; `NONE_RAW_WALK_MIN_RATIO` ∈ {1.0, 1.5} on PERF FOCUS 1 |
| L3 overlap / stream depth (PERF FOCUS 2, `time_mod`) | the B stream (113 MB / 642 MB) is the whole cost; `ACT_STREAM_DEPTH = 4` K-blocks bound how far the bank runs run ahead | depth 3 / 5; smaller `block_k` with deeper rings; B reads on both DM RISCs (`split_reader`) | **Refinement 4 (measured)**: not stream depth — the shared home row of banks 0 / 4 (split by \|x − home x\|) wrapped bank 4's NoC0 responses through bank 0's first links, making bank 0 the slow bank; `BANK_LOCAL_ROW_METRIC = "east"` (eastward NoC0 distance for the shared-row split / fill / run order): prompt QKV 291.7 → 256.2 µs, `time_mod` 1432 → 1300 µs, B-only floor 268 → 236. B-ahead (`ACT_STREAM_B_AHEAD`, trid double-issue) 2 / 3 lost (301.9 / 339 µs before, 254 after: parked at 1); depth 5–8 inside noise (kept 4) |
| L4 bias folded into the accumulator | the bias epilogue is a serial pass after the last K-block (VAE QKV, `time_mod`) | preload `cb_partials` with the row-broadcast bias before kb = 0 (precision-gated) vs the epilogue pass |
| L5 grid synchronization (R1a, R1b-bank rounds) | 110-core lines / one 110-core rectangle make every K-block a collective round; at small `block_k` the per-round floor dominates | fewer, larger K-block rounds (`MIN_K_BLOCKS`, `block_k`); 2 vs 3 rotating injectors |
| L6 output write path with many chunks | `time_mod` writes 17 tensors; a block row straddling chunks becomes several short runs | `TAIL_POLICY` on / off; `OUT_WRITE_BATCH_ROW_GROUPS` 1 vs 2 |
| L7 tall-narrow regime choice (VAE QKV) | 512 × 24 output tiles, K = 16: write-bound (25 MB out vs 17 MB A); R1e and an R1a rectangle both fit | the regime `split_cost` does not pick, measured on the LOOSE case |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A: DRAM/L1 → `cb_act_tiles` | A dtype tiles | reader (NCRISC, NoC0) `TensorAccessor(A)`; R1a split lines / R1b: the A injector on the writer RISC (BRISC, NoC1) reads and multicasts (`ttnn.Mcast` + `McastArgs`) | Rows ≥ `tensor_m_tiles` and K tiles past `last_block_k_tiles` are not read; nominal page counts are pushed. R1e: `R1_A_INFLIGHT_TILES` cap + per-row bank stagger |
| B: DRAM/L1 → `cb_weight_tiles` | B dtype tiles | reader `TensorAccessor(B)`; R1a column-line multicast; R1b-bank: one contiguous bank-run read per K row per unit run (`GM_BANK_STRIDE` / `GM_BANK_RUNS`); R1e: one injector per rectangle, handshake-free one-shot multicast | k-major, n contiguous (`in1_per_core_w = block_n_tiles`). Pair-unit swiglu: CB column c ← B column `n0 + (c < h ? 2c : 2(c − h) + 1)`, `h = block_n / 2` |
| bias: DRAM/L1 → `cb_bias_row` | bias dtype | reader, `block_n` tiles of tile row 0 per block; R1e: rides the B multicast in `cb_weight_tiles`' tail, then copied locally | bank-local splits read the bias with the same column stride as B |
| compute: operands → `cb_partials` → epilogue → `cb_output_tiles` | partials Float32 (fp32 DEST) / Float16_b; out: `dtype` | `matmul_block<…, packer_l1_acc=true, Out / Interm, TileRowMajor>`; epilogue helper / chain | epilogue none + one K-block: direct pack, no `cb_partials` |
| swiglu exchange (R1b-bank) | partials format | writer: NoC writes of the partner rows into the partner's `cb_xchg` + READY / DATA semaphores | see Inter-Tensix contracts |
| `cb_output_tiles` → chunk tensors | `dtype` | writer (BRISC, NoC1) through one `TensorAccessor` per chunk run (`out_chunks::write_row`); the last block's tail split with the reader (NoC0) | skips rows ≥ `tensor_m_tiles`; tile column gc → chunk `gc / chunk_w_tiles`; bank-local splits write with the column stride (`GM_OUT_STRIDE`) |

### Inter-Tensix contracts

| Regime | Contract |
|--------|----------|
| R1a | Row-line and column-line channels (`ttnn.Mcast`, groups = grid rows / columns). Fold: one `ttnn.Mcast` per line object (`fold_line_objects`: lines the helper's receiver order groups share an object; an irregular line — main row + extra cell, two rectangles — is its own object), explicit injectors (`McastExplicitFixedSenderConfig`), the objects of a channel sharing its semaphore ids (core-disjoint), one reader kernel per (roles, act object, weight object). `FOLD_EXTRA_CELL = "inject"`: an irregular line injects from its extra cell, so its own rectangle is a loopback and each K-block is sent once. Split lines: A lines on the writer (BRISC / NoC1, `cb_act_tiles` producer), B lines on the reader, rotating injectors (`McastRotatingSenderConfig`, round r from line core r % line length), private staging `cb_act_stage` / `cb_weight_stage`. Receivers: reserve → ack → data lands in the reserved slot → push. Grid-uniform walk (nominal `nb_m`, `nb_n` on every core) keeps slot addresses in lockstep. Compute unchanged |
| R1b / R1b-bank | One `act` channel over the split (one rectangle for bank; ≤ 2 for flat), A injector(s) on the writer RISC (`ACT_STREAM_INJECTORS = 3` rotating on bank, 1 fixed on flat). Reader streams B only |
| R1b-bank swiglu exchange | Units = single B columns; a core owns gate columns (even banks) or up columns (odd banks). Per block: the receiver reserves `cb_xchg` and signals READY to each partner once; after its K-walk each core writes its partner rows of the accumulated block into the partner's `cb_xchg` at the same block position (same L1 address on every core), bumps the partner's DATA by the tiles sent, then waits its own DATA and pushes `cb_xchg` to compute. **Ownership:** `cb_partials` keeps compute as its only consumer — compute signals "block packed" through a one-page token CB (`cb_xchg_token`, compute → writer) before it waits on `cb_xchg`; the writer exports rows from the fronted partials address, flushes, and only then pushes `cb_xchg`, so compute's later pop of `cb_partials` is ordered after the export |
| R1e | One fixed injector per multicast rectangle (`rect_groups`) reads B (+ the bias row into `cb_weight_tiles`' tail) once and multicasts it handshake-free; kept across M-blocks |
| R1c (deferred) | Slice s ≠ 0 packs its fp32 block into `cb_partials_out` and unicasts it to slice 0's `cb_partials_in` (semaphore-gated); slice 0 adds them in slice order before the epilogue |
| Tail write split | `cb_output_tiles` keeps one consumer (writer). Per tail batch the writer posts the L1 address + sequence word (program semaphores used as local words), writes its share, waits for the reader's `done` before popping (`kernels/tail_split.hpp`) |

### TARGET values as regimes / unlock class

| TARGET value | Unlock class | Why (axis character) / mechanism |
|---|---|---|
| `weight_dtype` float32 | knob-turn | `cb_weight_tiles` page format = B dtype (4 KB tiles; the solve and `split_cost` read `b_tile_bytes`); the bank-local stream requires aligned page == tile (true for fp32); the unpacker reconfig is the helper's (`DataFormatReconfig::INPUT_AND_OUTPUT`). fp32 + 16-bit DEST is an EXCLUSION |
| `activation` gelu | phase addition, no blocking change | `GeluActivation<0>` (accurate, `gelu_tile_pack<false>`) in the `Activation` slot of `matmul_block` (no bias, last K-block pack to `cb_output_tiles`) or of `add_bias_bcast_rows` (bias), init once at boot (`ActivationInitHelper`); on the raw K-walk (`NONE_RAW_WALK`) on the identity copy's pack. Applied after the bias, before the pack |
| bias + swiglu (drop the Phase 0 EXCLUSION) | phase addition | bias in B's (gate, up) column layout, read with B's column map (permutation / bank stride); `epilogue_bias_inplace` adds the row-broadcast bias to `cb_partials` in place (`add_bias_bcast_rows` with `out_buf == partials_buf`, real credit: row-group pop / reserve / push on the exact-one-block ring) before the swiglu chain; under the exchange each partner biases its own columns before exporting |
| `alignment` k_non_aligned | knob-turn | `tensor_k_tiles = ceil(K / 32)` is already the geometry; padded A columns and B rows are zero as `from_torch` writes them, so the padded tile is multiplied as is (as the stock op does). Remove the gate; add tests |
| memory placement | — | interleaved DRAM / L1 for every tensor is Phase 0; sharded is outside TARGET |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_m_tiles × block_n_tiles` output tiles with the full K-walk |
| Grid | `device.compute_with_storage_grid_size()`; the split from `choose_split()` (rect / rect_t / flat / bank), cores enumerated row-wise |
| Per-core work | region `core_m_tiles × core_n_tiles` (bank: the core's units); `num_blocks_this_core = nb_m · nb_n` (usually 1) walked m-block then n-block |
| Remainder | `rows_valid = min(core_m_tiles, tensor_m_tiles − i · core_m_tiles)`, `cols_valid` likewise (RT); compute runs the nominal block (Refinement 3: the epilogue-none raw K-walk gets `cols_valid` too and computes only each block's valid columns, `CLIP_PADDED_COLUMNS`); the reader skips out-of-range pages, the writer out-of-range tiles. Tile counts are `ceil` per image (`lead · ceil(M / 32)`) |
| Unused cores | get no kernels (except R1a / R1b receivers that are part of a line / rectangle) |
| Regime selection | the predicates of the regime table, evaluated in `plan()`; no regime depends on `config` |
| Regime-pinned tests | The acceptance test covers each regime's shape class: 2-D (R1a), M ≤ 8 tile rows with DRAM B (R1b-bank), M = 1 with 17 chunks (R1b-bank, `time_mod` form), tall-narrow with bias (R1e), deep K multi-K-block, one-tile and odd-tile chunks, folded leading dims. The implementer adds `test_g1_minimal_matmul_split_regimes.py` asserting `plan()`'s regime for each, with a grid-independent expectation (shapes chosen so the regime holds on any grid ≥ 8 × 8) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_act_tiles` | 0 | A tile bytes | `depth_act · block_m_tiles · block_k_tiles` | spans m, k; streams n, chunk | A dtype | reader (R1a split lines / R1b: writer) | compute | kernel |
| `cb_weight_tiles` | 1 | B tile bytes | `depth_weight · block_k_tiles · block_n_tiles` (+ `block_n_tiles` row tail in R1e) | spans k, n; streams m, chunk | B dtype | reader | compute | kernel |
| `cb_bias_row` | 2 | bias tile bytes | `block_n_tiles` (allocated only when `bias`) | spans n; streams m, k, chunk | bias dtype | reader | compute | one block |
| `cb_act_stage` | 6 | A tile bytes | `block_m_tiles · block_k_tiles` (split lines only) | spans m, k | A dtype | writer (scratch, no CB handshake) | — (multicast source of the same RISC) | one round |
| `cb_weight_stage` | 7 | B tile bytes | `block_k_tiles · block_n_tiles` (split lines only) | spans k, n | B dtype | reader (scratch) | — | one round |
| `cb_output_tiles` | 16 | out tile bytes | `depth_out · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · out_block_n_tiles` | spans n (output width); streams m (row groups), k, chunk | `dtype` | compute | writer | kernel |
| `cb_partials` | 24 | partial tile bytes (4096 fp32 DEST / 2048) | exactly `block_m_tiles · block_n_tiles`; only if `num_k_blocks > 1` or epilogue ≠ none | spans m, n; streams k (in place) | Float32 if `fp32_dest_acc_en` else Float16_b | compute | compute | one block |
| `cb_xchg` | 25 | partial tile bytes | `block_m_tiles · block_n_tiles` (exchange only; the partner rows land at their block positions) | spans m, n | partials format | writer (local reserve/push; payload NoC-written by the partner's writer) | compute | one block |
| `cb_xchg_token` | 26 | 16 B | 1 (exchange only) | constant | — | compute | writer | one block |

`cb_partials` is compute's own spill/reload / L1-accumulation buffer (`matmul_block_helpers.inl`); the only dataflow
access is the exchange export, ordered by `cb_xchg_token` / `cb_xchg` credit as specified above.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_kblocks` | A `block_m × block_k`, B `block_k × block_n` per K-block | dataflow (`TensorAccessor`, `McastArgs`) | A, B tensors | `cb_act_tiles` (+`block_m · block_k`), `cb_weight_tiles` (+`block_k · block_n`) per K-block | pushed `num_k_blocks` times per block |
| 2 | `matmul_accumulate_block` (epilogue none) | `MatmulBlockShape::of(block_m / sb_h, block_n / sb_w, sb_h, sb_w, block_k, num_k_blocks)` | `matmul_block<false, true, LastBlockTarget::Out, OutputCBLayout::TileRowMajor, …, LastKBlockInnerDim>` (or the `NONE_RAW_WALK` K-walk + identity copy) | `cb_act_tiles`, `cb_weight_tiles` (wait/pop per K-block); `cb_partials` (internal) | `cb_output_tiles` (`block_m / sb_h` row groups) | `cb_partials` drained |
| 2' | `matmul_accumulate_block` (epilogue ≠ none) | same | same with `LastBlockTarget::Interm` | same | `cb_partials`: full block fronted | block fronted for #5 |
| 3 | `load_bias_row` | `block_n` tiles | dataflow | bias tensor | `cb_bias_row` (`block_n`) | fronted; compute waits before the first epilogue row group, pops after the block |
| 4 | `exchange_partner_block` (R1b-bank swiglu) | partner rows × `block_n` | dataflow + semaphores | `cb_partials` (read via token, not popped) | partner's `cb_xchg` | `cb_xchg` pushed (block) |
| 5a | `epilogue_bias_block` (bias, + gelu) | `BiasAddShape::of(block_m / sb_h, block_n / sb_w, sb_h, sb_w, block_n)` | `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation>`; `Activation = NoneActivation` (Phase 0) / `GeluActivation<0>` (refinement); caller turns packer L1 acc off first | `cb_partials` (popped per row group), `cb_bias_row` (caller wait/pop) | `cb_output_tiles` (per row group) | `cb_partials` empty |
| 5b | `epilogue_gelu_block` (gelu, no bias; Refinement 1) | as #2 | `matmul_block<…, Out, …, Activation = GeluActivation<0>>` — GELU applied in the last K-block's pack; no separate pass. On the `NONE_RAW_WALK` K-walk the streamed identity copy (`kw::copy_tiles<batch, Act>`) applies it on the packer thread (`apply_activation_from_pack`) | as #2 | `cb_output_tiles` | as #2 |
| 5c | `epilogue_swiglu_block` | grid `(block_m, block_n / 2)` (pair units) or `(GM_SWX_ROWS, block_n)` (exchange) | `eltwise_chain`: `CopyTile<Strided, D0>{gate}`, `CopyTile<Strided, D1>{up}`, `SwiGluMul<fp32_grade>` (kernel-local BinaryOp element), `PackTile<output(cb_output_tiles, PerOuter, PerOuter), out_slot>` | `cb_partials` (+ `cb_xchg`), caller wait before / pop after (Strided needs `(None, None)`) | `cb_output_tiles` | both empty |
| 5d | `epilogue_bias_inplace` (bias + swiglu; Refinement 1) | grid `(block_m, block_n)` (exchange) | **as built:** off the exchange the bias add rides #5c (`BinaryFpu<Add, partials Strided, bias Row-bcast Offset>` replaces each `CopyTile`, one pass, no in-place step); under the exchange a streamed `eltwise_chain(BinaryFpu<Add, input(cb_partials), input(cb_bias_row, Row bcast, None, None, Row)>, PackTile<output(cb_partials)>)` before the token. `add_bias_bcast_rows` with `out_buf == partials_buf` is not used: its TileRowMajor path reserves the row group on `out_buf` before popping it from `partials_buf`, which on the exact-one-block ring is a reserve on a full CB (deadlock) | `cb_partials` (per-tile pop), `cb_bias_row` (caller wait/pop) | `cb_partials` (per-tile reserve/push, same addresses) | block fronted for #5c / the export |
| 6 | `store_block` | row groups `sb_h × out_block_n` | dataflow (`out_chunks::write_row`, `tail_split`) | `cb_output_tiles` (wait/pop per batch) | chunk tensors | — |

`LastKBlockInnerDim` returns `last_block_k_tiles` on the last K-block, else `block_k` (`matmul_block_helpers.hpp:210-217`).

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | helper prerequisite | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles)` | contract `matmul_block_helpers.hpp:100-106` | Reverse is mandatory (in0 → SrcB) | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `matmul_block_helpers.hpp:339-371` (shape `:139-171`, `LastBlockTarget` `:62`, `OutputCBLayout` `:47`, `InputPolicy` `:77`, `InitMode` `:108`, `KBlockInnerDimFn` `:210-217`, interm placeholder `:300-310`, `Activation` slot `:296-300, :355`) | `packer_l1_acc = true`, `Out` / `Interm`, `TileRowMajor`; `in1_per_core_w = block_n_tiles` | `cb_act_tiles`, `cb_weight_tiles`, `cb_partials` | `cb_output_tiles` / `cb_partials` | `in0_block_k`, `num_k_blocks`; `in0/in1_num_subblocks` from the block (subblock factors derived) |
| `epilogue_bias_block`, `epilogue_bias_inplace` | helper | `compute_kernel_lib::add_bias_bcast_rows` | `bias_add_helpers.hpp:156-168` (shape `:38-53`; caller owns bias CB lifecycle, PACK_RELU, L1-acc off `:101-105`; `Activation` slot doc `:114-119`) | `RowBroadcast`, `TileRowMajor` (must match the matmul) | `cb_partials`, `cb_bias_row` | `cb_output_tiles` / `cb_partials` | `BiasAddShape` (same block) |
| GELU (refinement) | helper | `GeluActivation<0>` → `gelu_tile_pack<false>` | `sfpu_activation_helpers.hpp:49-50`; apply `:91`; `tt_metal/hw/inc/api/compute/eltwise_unary/gelu.h:44-52` | `Fast = 0` = accurate (exact GELU) | — | — | — |
| `epilogue_swiglu_block` | helper (chain) + kernel-local element | `compute_kernel_lib::eltwise_chain` with `CopyTile`, `PackTile`, `StridedTileRange` | `eltwise/api/chain.hpp:620` (`eltwise_chain`), `:551-557` (`CopyTile`), `:283-291` (Strided restricted to `(None, None)`) | `SwiGluMul` is the seed's SFPLOADMACRO element on the chain's BinaryOp extension point (`kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp`) | `cb_partials`, `cb_xchg` | `cb_output_tiles` | `IterationShape::grid(...)`, `EPILOGUE_BLOCK_TILES` |
| R1a / R1b / R1e multicast | helper | `McastArgs` / `sender(noc).send()` / `receiver(noc).receive()`; host `ttnn.Mcast` | `mcast/kernel/mcast_args.hpp:18-57`; `mcast/host/mcast.hpp:96` (`McastConfig`), `:108` (fixed), `:115` (rotating), `:122` (explicit), `:131` (`Mcast`) | — | — | receivers' `cb_act_tiles` / `cb_weight_tiles` | payload = one K-block |
| `load_kblocks`, `load_bias_row`, `store_block`, exchange | raw dataflow API (no compute helper applies) | `TensorAccessor` + `noc_async_read_tile` / bank-run reads / `noc_async_write_tile` + barriers / trids | `tech_reports/tensor_accessor/tensor_accessor.md` | — | — | — | pages per K-block / row group |

**Helpers considered and rejected.**
- *SwiGLU via `SiluActivation` in the pack slot* (`sfpu_activation_helpers.hpp:44`): applies to every packed tile, so it
  cannot select gate tiles and multiply by the up tile. The chain composition (`CopyTile` × 2 + a binary SFPU element)
  is used instead; the `SwiGluMul` element is a raw-SFPU element **inside** the chain (the chain still owns init, DEST
  sync, CB sync, reconfig, pack), justified by measurement in its header (61.8 → 46.6 µs on the isolated epilogue).
- *Raw K-walk under `NONE_RAW_WALK`* (seed `kernels/g1_minimal_matmul_split_kwalk.hpp`): `matmul_block<Out>` reloads
  the partials on the last K-block; the raw walk's 1 × `sb_w` accumulation + identity copy measured 1176 → 1121 µs on
  PERF FOCUS 1. Gated to compute-bound splits; the helper walk stays the default elsewhere.

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| bias | add | `cb_partials`: All | `cb_bias_row`: Row0 (bias (…, 1, N) → row 0 of each tile) | Row (`add_tiles_bcast_rows`) |
| swiglu | mul (SFPU, DEST) | silu(gate): All | up: All | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Chunk-straddling blocks | Chunks may be 1 tile or an odd number of tiles wide, so almost every block row straddles chunks; bank-local splits write strided columns | Map every output tile column through `out_chunks` (once per block, one run per chunk); tests with 1-tile, 3-tile and 17 chunks |
| `chunks == 1` return type | stock returns a list also for one chunk | always return `list` |
| `memory_config` None | outputs must follow A (L1 when A is L1); the seed defaulted to DRAM | `out_mc = memory_config or input_tensor.memory_config()`; the L1 budget counts every chunk when in L1 |
| `config` leaks into the program | a `MinimalMatmulConfig` that changes blocking or the hash breaks "same result" and the cache test | never read it |
| Program cache | one entry per configuration; addresses (A, B, bias, every chunk) must be re-patched each dispatch | addresses only in RT args; no address- or allocator-dependent value in CT args / CB sizes for DRAM-resident tensors (the L1 budget reads the allocator view: stable while the call's tensors stay DRAM) |
| Default compute config | the seed's factory returns HiFi4; the task and `axes.py` require HiFi2 / fp32 DEST / no approx | one exported `default_compute_kernel_config()` |
| Contract vs support order | the translated validation tests use fp32 A and B (outside SUPPORTED) and must see `ValueError` | contract checks 1–5 before `validate()` |
| Exact vs approximate GELU | a bare `UnaryOpType.GELU` / `(GELU, True)` is approximate | classify like `axes.py::classify_activation`; anything but exact → `UnsupportedAxisValue` |
| swiglu exchange ownership | the seed's writer reads `cb_partials` that compute consumes | token CB + `cb_xchg` credit ordering (Inter-Tensix contracts) |
| fp32 partial reload via SrcA | the Out-target reload unpacks Float32 partials at tf32 | within `(float32, True)` tolerances; if an fp32-output cell misses, enable unpack-to-dest for `cb_partials` |
| HiFi4 + fp32 DEST with bf16 inputs | helper note on WH accumulator corruption | target is Blackhole; first suspect if only HiFi4 fails |
| Determinism | `test_regression.py` requires bit-identical repeats | no built regime splits K across cores; the exchange copies, never sums |
| Ragged edge regions | the nominal block runs on ragged regions; unread pages hold stale L1 | rows / columns are independent so garbage only reaches skipped output tiles; ragged K excluded by `KBlockInnerDimFn` |
| fp32 A L1 pressure | 4 KB A tiles double `cb_act_tiles`; the stock op OOMs here | the solve prices `a_tile_bytes`; S4 is unreachable for every listed shape |
| Grid / bank differences | harvested grids and other DRAM bank counts change the chosen split | everything derives from `compute_with_storage_grid_size()` / `dram_grid_size()` / the optimal-worker map; regime tests use grid-independent shapes |
| Code removal | the seed carries sharded, batched, segment, relu and addcmul paths | delete them (unreachable); keep `CB_*` indices of the surviving CBs stable |
