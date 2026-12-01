# Operation Design: gen_conv2d

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (data-movement gather + compute: tilize → matmul → untilize) |
| Goal | General 2D convolution on NHWC activations, run as **one** device program per call: an on-device sliding-window gather (implicit im2col), then a tiled matmul against a prepared weight matrix. Any kernel / stride / padding / dilation / groups, bounded per-core L1 at any activation size. |
| Math | `out[n,ho,wo,co] = act( bias[co] + Σ_{i<kH, j<kW, c<C_in/G} x_pad[n, ho·s_h + i·d_h, wo·s_w + j·d_w, g·C_in/G + c] · w[co, c, i, j] )`, `g = co // (C_out/G)` |
| GEMM view | `M = N·H_out·W_out` output pixels, `K = kH·kW·tap_stride` per group band (+1 bias K-tile), `N = band_cout` per group band |
| References | `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `tt_metal/third_party/tt_ops_code_gen/references/noc-alignment-in-tt-metal.md`, `tt_metal/third_party/tt_ops_code_gen/references/precision_convention.md`, `ttnn/cpp/ttnn/kernel_lib/{matmul_block,tilize,reblock_untilize}_helpers.hpp`, `ttnn/cpp/ttnn/kernel_lib/{tilize_helpers_dataflow,local_copy_helpers_dataflow,l1_helpers}.hpp`, catalog `ttnn/ttnn/operations/examples/master.md` (entries cited per knob below), `eval/golden_tests/gen_conv2d/{feature_spec,helpers}.py`, `eval/SHARDING.md` |
| Companion artifact | `l1_ledger.md` (CB ledger + data-movement budget), same directory |

### Entry points (all three exported from `ttnn.operations.gen_conv2d`, with `default_compute_kernel_config`)

| Entry point | Role | Calls `validate` |
|-------------|------|------------------|
| `gen_conv2d_impl(input, weight, kernel_size, *, out_channels, bias, stride, padding, dilation, groups, padding_mode, activation, output_dtype, output_layout, memory_config, compute_kernel_config)` | the op's own form: builds the program descriptor and dispatches **exactly one** `ttnn.generic_op` (`_dispatch`) | first line |
| `gen_conv2d(*, input_tensor, weight_tensor, device, in_channels, ..., conv_config, compute_config, memory_config, slice_config, return_output_dim, return_weights_and_bias)` | Refinement 8: drop-in for `ttnn.conv2d`. It normalizes the native arguments, uploads a host input, resolves the weight form (raw → op prepare; op-prepared registry; native-prepared decoded by black box, read in place or relaid once), and calls the same `_dispatch` | `_gate_cell` before any device work |
| `prepare_conv2d_weights(torch_weight, *, input_shape, kernel_size, stride, padding, dilation, groups, input_dtype, input_layout, input_memory_config, weight_dtype, device)` | host-side reorder into the **banded, tap-strided K layout** (§Prepared tensor layouts), `ttnn.from_torch(..., layout=TILE, dtype=weight_dtype, DRAM interleaved)` | yes (shared axes helper; axes it cannot see — output dtype/layout, activation, padding_mode — are not checked there) |
| `prepare_conv2d_bias(torch_bias, *, same kwargs)` | host-side bias **K-tile**: `[1, 1, 32, num_bands·N_band_tiles·32]`, row 0 = bias, rows 1..31 = 0, TILE, `weight_dtype`, DRAM | yes (same helper) |

All three derive the conv geometry through **one** shared host function `conv_geometry(...)` (§Derived geometry). It is the single source of truth for `groups_per_band`, `band_cin`, `band_cout`, `lead[b]`, `tap_stride`, `tap_tiles`, `K_band_tiles` and `N_band_tiles`. `gen_conv2d` re-derives the geometry and checks that `weight_tensor.padded_shape == [1, 1, num_bands·K_band_tiles·32, N_band_tiles·32]` and, when a bias is given, that `bias.padded_shape == [1, 1, 32, num_bands·N_band_tiles·32]`. A mismatch raises `ValueError`, because it means the weight was prepared for a different site.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| kernel_size | int \| (kH, kW) | yes | ≥1 each | — | CT (kH, kW) |
| out_channels | int | yes | `C_out % groups == 0` | — | host (geometry) |
| bias | ttnn.Tensor \| None | no | output of `prepare_conv2d_bias` | None | CT flag `has_bias`; RT address |
| stride | int \| (s_h, s_w) | no | ≥1 | 1 | CT |
| padding | int \| (p_h, p_w) \| (top, bottom, left, right) | no | ≥0 | 0 | CT (four values) |
| dilation | int \| (d_h, d_w) | no | ≥1 | 1 | CT |
| groups | int | no | `C_in % G == 0`, `C_out % G == 0` | 1 | host → `num_bands`, `groups_per_band` |
| padding_mode | str | no | "zeros" \| "reflect" \| "replicate" \| "circular" | "zeros" | CT (the out-of-bounds coordinate map; Phase 0 supports "zeros" only) |
| activation | str \| None | no | None \| "relu" | None | CT (Phase 0: None) |
| output_dtype | ttnn.DataType | no | float32, bfloat16, bfloat8_b, bfloat4_b | input dtype | CB format |
| output_layout | ttnn.Layout | no | ROW_MAJOR, TILE | input layout | CT path select |
| memory_config | ttnn.MemoryConfig | no | any | DRAM interleaved (op's choice) | output alloc |
| compute_kernel_config | ttnn.ComputeConfigDescriptor | no | any fidelity; `fp32_dest_acc_en` gated | `default_compute_kernel_config()` = HiFi4, fp32_dest_acc_en=True, approx=False | compute config (honored verbatim) |

Argument normalization: `as_pair` / `as_pad4` semantics exactly as in `eval/golden_tests/gen_conv2d/axes.py`. A `(p_h, p_w)` padding gives top = bottom = p_h and left = right = p_w. Geometry that is impossible (`H_out < 1`, `C_in % G != 0`, `C_out % G != 0`, `input.shape[-1] != C_in` implied by the prepared weight) raises `ValueError`. Geometry errors like these are not registry axes.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `[N, H, W, C_in]` (rank 4, NHWC) |
| Dtype | TARGET: float32, bfloat16, bfloat8_b, bfloat4_b. Phase 0: float32, bfloat16 |
| Layout | TARGET: ROW_MAJOR, TILE. Phase 0: ROW_MAJOR (one page = one pixel stick of `C_in·e_act` bytes, aligned stride `buffer_aligned_page_size()`) |
| Memory | TARGET: DRAM interleaved, L1 HEIGHT/BLOCK/WIDTH sharded. Phase 0: DRAM interleaved |

### Weight / bias (op-owned layout — see §Prepared tensor layouts)

| Property | Weight | Bias |
|----------|--------|------|
| Shape | `[1, 1, num_bands·K_band_tiles·32, N_band_tiles·32]` | `[1, 1, 32, num_bands·N_band_tiles·32]` |
| Dtype | `weight_dtype` | `weight_dtype` (it streams through the same CB as the weights) |
| Layout / memory | TILE, DRAM interleaved | TILE, DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | `[N, H_out, W_out, C_out]`, `H_out = (H + pt + pb − d_h(kH−1) − 1)//s_h + 1`, `W_out = (W + pl + pr − d_w(kW−1) − 1)//s_w + 1` |
| Dtype | `output_dtype` (None → input dtype) |
| Layout | `output_layout` (None → input layout). Phase 0: ROW_MAJOR |
| Memory | `memory_config` (None → DRAM interleaved) |

## Derived geometry (host, `conv_geometry`, single source of truth)

| Symbol | Definition | Notes |
|--------|------------|-------|
| `e_act` | activation element bytes | 4 for fp32, 2 for bf16 |
| `gather_align` | `ttnn.get_dram_alignment()` for DRAM-interleaved activations, `ttnn.get_l1_alignment()` for L1-sharded ones | 64 B on Blackhole DRAM (this machine is p150b), 32 B on Wormhole DRAM, 16 B L1 |
| `Cin_g`, `Cout_g` | `C_in/G`, `C_out/G` | |
| `groups_per_band` | `1 if G == 1 else min(G, 32 // gcd(Cout_g, 32))` | The smallest group count whose output channels fill whole N-tiles. Dense (G = 1) has one band. |
| `num_bands` | `ceil(G / groups_per_band)` | the last band may hold fewer real groups |
| `band_cin`, `band_cout` | `groups_per_band·Cin_g`, `groups_per_band·Cout_g` | dense: `C_in`, `C_out` |
| `lead[b]` | `((b·band_cin·e_act) mod gather_align) / e_act` | Shifts band b's channels inside a tap slot so the source and destination addresses agree modulo `gather_align` (NoC rule `(local % A) == (noc % A)`). 0 for dense. |
| `tap_stride` | `align_up(max_b lead[b] + band_cin, 32)` elements | the K width of one tap, always whole tiles; slot bytes `tap_stride·e_act` is a multiple of 64 |
| `tap_tiles` | `tap_stride / 32` | |
| `K_band_tiles` | `kH·kW·tap_tiles` | the bias K-tile is **not** counted; it lives in the bias tensor |
| `N_band_tiles` | `ceil(band_cout / 32)` | |
| `num_taps` | `kH·kW`; tap index `t = i·kW + j` | K order inside a band is `(t, slot position)` |

**K-layout invariant.** Every element of an im2col row is one of three things: (a) a finite activation value, (b) 0, or (c) the bias 1.0 in the bias K-block. Every weight row that faces a non-data position is 0: lead positions, positions past `lead + band_cin`, channels of other groups, and channels past `C_in`. So out-of-group data, stale data in pad positions and padded K never contribute. Out-of-bounds (padding) taps are the exception: they face **real** weight rows, so they must be explicitly zero-filled (or, for other padding modes, filled from the mapped coordinate) on every fill.

## Prepared tensor layouts (`prepare_conv2d_weights` / `prepare_conv2d_bias`)

| Tensor | Row (K) index | Column (N) index | Value |
|--------|---------------|------------------|-------|
| weight | `r = (b·K_band_tiles·32) + t·tap_stride + p`, with p the slot position | `q ∈ [0, N_band_tiles·32)` | If `lead[b] ≤ p < lead[b] + band_cin`, let `cl = p − lead[b]`, `gl = cl // Cin_g`, `ci = cl % Cin_g`, `co = b·band_cout + q`. The value is `w[co, ci, i, j]` when `b·band_cin + cl < C_in`, `co < C_out` and `q // Cout_g == gl`. Otherwise it is 0. |
| bias | row 0 (rows 1..31 = 0) | `b·N_band_tiles·32 + q` | `bias[b·band_cout + q]` if `q < band_cout` and `< C_out`, else 0 |

Weight tile page id for (band b, K-tile kt, N-tile nt) = `(b·K_band_tiles + kt)·N_band_tiles + nt`. Bias tile page id for (b, nt) = `b·N_band_tiles + nt`.

The layout depends on `input_dtype` and the input placement through `lead`/`tap_stride`. That is why `prepare_*` receive the activation's dtype and memory config. A refinement that changes `gather_align` (sharded placement) or the K packing (packed narrow-C_in, deferred) changes this function and `conv_geometry` together.

## Blocking Model

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `n` (batch image) | independent — no window crosses images | `block_images` | 1 (a block never spans images, because its input footprint must be one rectangle in one image) | host constant `BLOCK_IMAGES = 1` | blocks of every image are in the flat unit list split across the grid | knob-turn (multi-image blocks for tiny images, lamp L7) |
| `h_out` (output rows) | independent — rows compute in isolation. The input footprints of neighbouring rows **overlap** by `(kH−1)·d_h + 1 − s_h` rows, which is the halo. | `block_h_out` | host extent solve (§Extent selection): coarsest that fits after occupancy | host, passed as CT arg | contiguous ranges of the flat unit list | knob-turn |
| `w_out` (output cols) | independent — same as h_out, with a `(kW−1)·d_w + 1 − s_w` column overlap | `block_w_out` | host extent solve; `W_out` when `W_out ≤ 32·block_m_tiles`, else the multiple of 32 that minimizes cache footprint | host, CT | same | knob-turn |
| (derived) M tile-rows | — the flattened `(h, w)` pixels of a block, 32 per tile-row | `block_m_tiles = ceil(valid_h·valid_w / 32)` nominal `ceil(block_h_out·block_w_out/32)` | derived | derived from the two above, never restated | — | — |
| `c_out` within band | independent. The **activation is reuse-shared across it**: im2col rows do not vary with c_out. | `block_n_tiles` | `N_band_tiles`, or less when M under-fills the grid or L1 forces it | host, CT | n-blocks are units in the flat list, n-innermost, so one core's consecutive units share an m-block | knob-turn |
| group band `b` | independent — bands use disjoint K ranges and N columns | `block_bands` | 1. Different bands need different im2col rows, and a multi-band block is a block-diagonal matmul whose off-diagonal FMA is pure waste. | host constant `BLOCK_BANDS = 1` | bands are units in the flat list | — |
| tap `t = (i, j)` | **dependent** — the output is a sum over taps | `k_block_taps` | derived from `block_k_tiles`: `max(1, block_k_tiles // tap_tiles)` when `tap_tiles ≤ block_k_tiles`, else 1 | derived from `block_k_tiles` | never split across cores in Phase 0 (in-core sequential accumulate) | scheme-change (split-K, deferred row R11) |
| `c_in` within tap slot | **dependent** — summed | `k_block_chunk_tiles` | derived: `tap_tiles` if `tap_tiles ≤ block_k_tiles`, else `block_k_tiles` (ragged last chunk) | derived from `block_k_tiles` | never split across cores in Phase 0 | scheme-change (WIDTH_SHARDED / BLOCK_SHARDED, rows R8/R9) |
| (single K knob) | — | `block_k_tiles` = `k_block_taps·k_block_chunk_tiles` | host extent solve, start `K_band_tiles` (one K-block), shrink floor `min(K_band_tiles, 4)` | host, CT | — | knob-turn |
| weights vs pixels | weights are **reuse-shared** across `n`, `h_out`, `w_out` (do not vary with pixels) — the operand-reuse check below | — | — | — | each unit reads its own weight slice from DRAM (stepping stone) | scheme-change (mcast, row R4) |

**Operand-reuse check (chosen split = flat units over pixels × bands × n-blocks).**

| Operand | Varies along the core split? | Consequence |
|---------|------------------------------|-------------|
| activation | yes along pixels; **no** along n-blocks | Cores that own different n-blocks of one m-block re-read the same activation footprint. This only happens when M under-fills the grid (n-split for occupancy), so those cases are small-M. Within one core, consecutive n-blocks reuse the cached footprint (no re-read). |
| weight | **no** along pixels | Reuse-shared by construction. Every core re-reads the band's weights once per m-block it owns, the dominant DRAM term at large M (see Traffic ranking). The broadcast (inject once, mcast to the grid) is regime row R4. |
| bias | no along pixels | 1 tile-row per unit, negligible. Same broadcast as R4. |

**Stall-shadow check.** Three stages wait:

- **(1) Compute waits on the window fill of a new m-block.** Taps are summed in a fixed kh-major order, and tap row `i` needs only cache rows `[i·d_h, i·d_h + (block_h_out−1)·s_h]`. So the reader fills cache rows in increasing order and starts gathering tap row `i` as soon as its rows have landed, overlapping the rest of the fill. This is a **reorder of issue, not of the FP sum** (the K order stays kh-major), so it needs no precision gate. Also, weight K-blocks do not depend on the window, so the reader issues the next unit's first weight K-block before the window fill. The weight CB is double-buffered and has its own credit.
- **(2) The writer waits on the epilogue of the current unit.** The next unit's gather/tilize/matmul is independent of it and overlaps naturally: `cb_output_rows` is double-buffered and compute moves to the next unit.
- **(3) The reader waits on DRAM barriers for the fill.** The writes of the previous unit (writer, other RISC) run in that shadow.

Nothing else is independent of the fill.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_im2col_rows` | `im2col_rows_depth` | 2 (K-blocks) | the reader gathers K-block k+1 while compute tilizes/multiplies K-block k |
| `cb_weight_tiles` | `weight_depth` | 2 (K-blocks) | DRAM weight fetch of K-block k+1 overlaps the matmul of k; also lets the next unit's first weight block land during the window fill (stall shadow 1) |
| `cb_output_rows` | `output_rows_depth` | 2 (tile-rows of the n-block) | the writer's DRAM writes overlap the next tile-row's untilize |
| `cb_im2col_tiles` | — (fixed 1) | 1 K-block | sequential helpers (tilize → matmul inside one compute thread) cannot pipeline, so the full K-block is required, and more buys nothing |
| `cb_matmul_partials` | — (fixed 1) | 1 output block | the matmul spill/reload region; the block is live across all K-blocks |
| `window_cache` | `window_cache_depth` | 1 | lamp L5: 2 would prefetch the next m-block's footprint |

Each depth knob is one host constant, and the CB `total_size` is derived from it.

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| NoC address congruence (`(local % A) == (src % A)`, A = 64 B DRAM-read on BH) | tap slot width, cache slot stride, band channel offset | `tap_stride` is a multiple of 32 elements, with `lead[b]` shifting each band; the cache base and every slot are aligned to `gather_align` | silent data corruption (no error without watcher) |
| `MEM_ZEROS_SIZE` = 512 B (`tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:88`) | zero-fill source size | zero fills copy from a zero row of `tap_stride·e_act` bytes inside `cb_fill_constants` (itself zeroed from MEM_ZEROS in 512 B pieces at startup) | reading past the zero region copies non-zero L1 into padding |
| `set_read_state` single-packet limit `NOC_MAX_BURST_SIZE` (`local_copy_helpers_dataflow.hpp:75`) | bytes per stateful local copy | stateful copies only when the copy size ≤ the burst size; larger run copies (a 32-pixel run = `32·tap_stride·e_act` bytes, e.g. 16 KiB) use plain multi-packet `async_read` | static_assert / truncated copy |
| Matmul DEST capacity — subblock (helper/tuner-owned) | `out_subblock_h·out_subblock_w ≤ 8` (16-bit DEST) / `≤ 4` (fp32 DEST), `h | block_m_tiles`, `w | block_n_tiles` | host port of `get_matmul_subblock_params` (`ttnn/cpp/ttnn/operations/matmul/device/config/matmul_program_config.hpp:12`) | wrong results / LLK assert |
| `matmul_block` uniform `in0_block_k` (`matmul_block_helpers.hpp:139`) | ragged K-blocks (last tap group, last chunk, bias block) | nominal K-block pages are always pushed; `KBlockInnerDimFn` (`:210`) returns the real FMA steps for ragged blocks | deadlock (count mismatch) or garbage folded in |
| `tilize` `block_width_tiles` is a template param (`tilize_helpers.hpp:188`) | panel width = `k_block_chunk_tiles` | CT arg; one compiled value per program | — |
| `reblock_and_untilize` `out_block_w` template param (`reblock_untilize_helpers.hpp:109`) | `block_n_tiles` | CT arg | — |
| L1 budget (`l1_budget_bytes`, from the device's allocatable L1 per core) | product of all block extents (closed-form total in `l1_ledger.md`) | extent solve (§Extent selection); if the window cache at its minimum still does not fit, the predicate selects R2 | allocation failure = correctness failure |
| Block never spans images or bands | `block_images = block_bands = 1` | structural | the footprint is not a rectangle, or block-diagonal waste |

### Regimes

Minimum, against the DRAM boundary: activation read once, weight read once, bias read once, output written once.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1 window-cache gather** | built | `memory_layout == INTERLEAVED` and windows overlap (`(kH−1)·d_h ≥ s_h` or `(kW−1)·d_w ≥ s_w`) and the minimum footprint fits: `cache_bytes(block_h_out=1, block_w_out=min(W_out,32)) + other CBs at (block_m_tiles=1, block_n_tiles=1, block_k_tiles=min(K_band_tiles,4)) ≤ l1_budget_bytes` | `[block_h_out × block_w_out]` pixels × `block_n_tiles` × K-blocks of `block_k_tiles`; window = `cache_rows × cache_cols` slots, `cache_rows = (block_h_out−1)s_h + (kH−1)d_h + 1`, `cache_cols = (block_w_out−1)s_w + (kW−1)d_w + 1` | Activation: ×(halo factor `cache_rows·cache_cols / (block_h_out·s_h·block_w_out·s_w)`), clipped to the image. Weights: × `num_m_blocks` (the per-m-block re-read of a reuse-shared operand, the stepping stone of R4). Output 1×. | Per block: one window fill, i.e. halo re-read (overlapping footprint) and DRAM barrier rounds. Per m-block: one full weight read (shared operand re-fetched per block). Per K-block: tilize init/uninit + matmul short init + spill/reload of `block_m·block_n` partials. Per n-block: one re-gather + re-tilize of A from the resident window (L1 only). Intended: inits once per K-block, window fill once per m-block, weights once per unit. |
| **R2 direct gather** | built | `memory_layout == INTERLEAVED` and (windows do not overlap — `(kH−1)d_h < s_h` and `(kW−1)d_w < s_w`: pointwise, patchify, stride ≥ kernel — **or** the R1 minimum footprint does not fit) | same block, no window: panels are filled straight from DRAM sticks | Non-overlapping case: activation 1× (**minimum**). Each needed stick crosses once, and no unused stick is read when stride > kernel. Overlap fallback: activation × `(kH·kW)/(s_h·s_w)`, which is the structural price of bounded L1 at extreme footprints (huge C_in·kernel). Weights × `num_m_blocks` as R1. | As R1, minus the window term. A larger `block_m` cuts weight re-reads, and more pixels per run cuts per-transaction overhead. |
| R3 DRAM-direct gather for all overlapping windows | **rejected** — superseded by R1 everywhere R1 fits | — | — | Activation × `kH·kW/(s_h·s_w)` from DRAM (9× for 3×3 s1). For conv-001 that is ~600 MB vs ~88 MB. | It is the dead end: no good scheme passes through it. Only kept as R2's bounded-L1 fallback. |
| R4 weight (+bias) read-once + mcast to the grid | **built (Refinement 3)** for weight-dominated plans with one band and one n-block on a fully occupied grid: a fixed injector (or rotating, `WEIGHT_MCAST_ROTATE`) reads each K-block and multicasts it into the same `cb_weight_tiles` slot on every core. Cores with fewer units run receive-only padding steps. The plan comes from a mcast-aware cost model (activation traffic, per-unit and per-step terms). Originally **deferred**: the bounded successor of the built per-core weight read (blocking-model §5 stepping stone). Structure kept reachable: every core already walks the band's K-blocks in the same `(t, chunk)` order and the weight CB is a separate double-buffered stream, so the injector/receiver protocol (`ttnn.Mcast` + `McastArgs`, `mcast/kernel/mcast_args.hpp`) replaces only the weight-read half of the reader. Lockstep requires equal per-core unit counts; ragged cores participate with receive-only units. | `num_m_blocks > 1` (weights re-read) | same | Saves `(num_m_blocks − 1)·W_band` DRAM bytes per band (conv-001: ~300 MB → 1.2 MB). Adds `W·(cores−1)` mcast NoC bytes and one semaphore round per K-block. | Adds per-K-block mcast handshake (grid-sync lamp L2). |
| R5 rolling window (reuse halo rows between consecutive h-blocks of one core) | **deferred**: at Phase 0 extents the halo is the second-order activation term (×1.1–1.3), well below the weight term R4 removes; reachable because units are ordered `(n, w_blk, h_blk)` so a core's consecutive m-blocks are h-neighbours, and the window is addressed through a row-index function that becomes `row mod cache_rows` | consecutive units on a core with equal `(n, w_blk, band)` | same | Activation → ×(1 + halo only at core-assignment boundaries) | Removes the per-block halo term |
| R6 packed narrow-C_in K (taps packed at `band_cin` instead of `tap_stride`; also the space-to-depth "fold" for patchify) | **deferred**: the cells it serves (C_in ∈ {3, 16}: conv-026, 030, 034 HEIGHT_SHARDED, 043 TILE/bf8 patchify) are all outside Phase-0 placement/layout. It lands with the HEIGHT_SHARDED / TILE refinements. Phase 0 runs them correctly with tap-padded K. | `tap_stride > band_cin` by ≥ 2× | same | Compute and A-traffic waste factor `tap_stride/band_cin` (10× for C_in = 3) removed. It needs an unaligned in-L1 pack (RISC or tilize-side), because NoC copies cannot satisfy congruence at 6-byte granules. | — |
| R7 HEIGHT_SHARDED: the shard **is** the window, plus a halo from neighbours | **deferred**: refinement 1 (10 golden cases, 4 high-perf) | `memory_layout == HEIGHT_SHARDED` | The per-core block is the whole shard's output pixel band, honoring the shard; sub-chunked only under L1 pressure. | Activation 0 DRAM crossings. Own-shard sticks are consumed in place: `cb_descriptor_from_sharded_tensor` backs the window on the shard, zero-copy, never a TensorAccessor re-read. Halo rows `(kH−1)d_h` per neighbour boundary are read over the NoC from the neighbour's shard. The input is immutable during the op, so this is a plain remote read with no semaphore. Weights as R1/R4. | Fewer halo fetches per core |
| R8 BLOCK_SHARDED: 2D grid, pixel bands × C_out slices, activation channel slices mcast along the grid row, weights along the column | **built (Refinement 1), as a pull gather.** The window fill assembles each slot's band channels from the shard-grid slices: the own slice is read through `cb_input_shard` (zero-copy over the shard), other slices by remote L1 reads via the sharded `TensorAccessor`. Halo pixels in other grid rows come through the same path. Units are split flat over the full compute grid. Weights are still per-core DRAM reads (the column mcast is the R4/R5 weight-multicast lever). | `memory_layout == BLOCK_SHARDED` | shard pixel band × `C_out/cols` | Activation: each core's C_in slice is mcast to its row (the K split is closed by gathering the activation, not by combining partials). Weights: column mcast. | Per-K-block mcast rounds amortized |
| R9 WIDTH_SHARDED: K split across cores | **built (Refinement 1), option A** on the R8 path (one pixel-row shard). `C_in·e` ≤ `C_out·4` on every golden WIDTH cell, so A moves fewer bytes; option B was not built. Originally: Option A: all-gather of the activation C_in slices, `M·C_in·e·(P−1)` NoC bytes. Option B: per-core partials over its C_in slice + reduce-scatter, `≈ M·C_out·4` NoC bytes. Pick the smaller by the `C_in·e` vs `C_out·4` comparison at that refinement. | `memory_layout == WIDTH_SHARDED` | — | as stated | — |
| R10 occupancy n-split (cores share an m-block, own different n-blocks) | built — the same flat unit list. It engages automatically when `num_m_blocks·num_bands < num_cores` | `N·ceil(H_out·W_out/32)·num_bands < num_cores` | `block_n_tiles = ceil(N_band_tiles / ceil(num_cores / (m_tiles_total·num_bands)))` | Activation × (number of cores sharing an m-block). This only occurs at small M, where activation bytes are small. | — |
| R11 split-K across cores (combine partials) | **deferred**: its only use here is occupancy when `M·N` tiles < cores and K is large (conv-031, 038: 1 pixel, latency-bound, HEIGHT_SHARDED, outside Phase 0). Reachable: K-blocks are already an explicit sequence that can be partitioned. | `m_tiles_total·N_band_tiles·num_bands < num_cores/2` and `K_band_tiles ≥ 8` | — | Adds `M·N·4·(splits−1)` combine NoC bytes | — |
| R12 TILE-layout / block-float activation input (untilize tile rows into the window on device) | **built (Refinement 2)**: TILE, bf8_b and bf4_b; always R1; band tile-blocks per window row × 32 columns → compute untilize → window slots | `layout == TILE` | same | The window becomes compute-produced (untilize of input tiles). The activation still crosses DRAM 1×. | — |

**Regime-selection function (host, exact, in the program-descriptor builder):**

```
overlap  = (kH-1)*d_h >= s_h or (kW-1)*d_w >= s_w
regime   = R1 if (memory_layout == INTERLEAVED and overlap and r1_min_footprint_fits()) else R2
```

`r1_min_footprint_fits()` evaluates the `l1_ledger.md` total at the minimum extents above. Regime-pinned tests: the acceptance test carries R1 cases (3×3 s1, dilated, depthwise), R2 non-overlap cases (pointwise, patchify, 1×1 strided), and **one R2-overlap-fallback case**. For that case, the test sets the environment variable `TT_GEN_CONV2D_FORCE_REGIME=direct`. The selector reads it on every call (unset means normal selection; the public signature stays exactly as specified), so the fallback is exercised on every device rather than only where L1 is exhausted.

### Traffic ranking

Byte counts are per tensor and per tier, for the chosen block extents. The example numbers are for conv-001: activation `A` = 67.6 MB, weight `W` = 1.18 MB, output `O` = 67.1 MB, grid ≈ 130 cores, 4096 M-tiles. Qualitative; no time estimates.

| # | Split | DRAM crossings | Cross-core | Verdict |
|---|-------|----------------|------------|---------|
| 1 | pixels (M) across cores, each core reads its weights per m-block (**built**, R1/R2) | `A·halo` (≈1.2×) + `W·num_m_blocks` (≈256 blocks → ~300 MB at block_m=16) + `O` | none | Fills the grid and needs no combine. Its weight term is the largest at large M. |
| 2 | pixels across cores + weight mcast (R4) | `A·halo + W + O` (**cheapest**) | `W·(cores−1)` mcast bytes, 1 sem round per K-block | Cheapest DRAM. Deferred (stepping-stone successor). |
| 3 | 2D: pixels × C_out across cores, weights resident per core | `A·Gn + W·Gm/…` (Gn = 2 → 2A + ≥W·65) | none | Loses to 1 at large M (activation re-read) and wins only when M under-fills. That part is realized as R10. |
| 4 | split K (taps / C_in) across cores + combine | `A + W + O` | partials `M·N·4·(splits−1)` (8× the output for 9 splits) | Loses: the combine payload exceeds the output. Kept only for tiny-M occupancy (R11). |
| 5 | DRAM-direct im2col (no window) | `A·kH·kW` | none | Rejected (R3). |

Chosen: **#1**, built as the stepping stone for #2. The ranking is binding: #2 is the cheapest-traffic split, and the ledger's budget line records the delta. The tie-breaker (independent axis, no combine) prefers #1/#2 over #4.

### Extent selection (host, closed-form; runs after the inventory in `l1_ledger.md` is minimal)

Ordered steps. The first is the occupancy step, then coarsest-fit. The shrink order follows what each extent costs: `block_m` sets DRAM traffic (weights re-read per m-block, halo), `block_n` sets only L1-local re-gather, and `block_k` sets only fixed per-K-block cost.

1. **Occupancy.** `m_tiles_total = N·ceil(H_out·W_out/32)` (an estimate). If `m_tiles_total·num_bands < num_cores`, set `block_n_tiles` by R10. Otherwise use `N_band_tiles`. Set the per-core M share `m_share = ceil(m_tiles_total·num_bands·ceil(N_band_tiles/block_n_tiles) / num_cores)`.
2. **Coarsest fit.** Start at `block_m_tiles = m_share` (one unit per core when it fits) and `block_k_tiles = K_band_tiles`. Shrink until the ledger total ≤ `l1_budget_bytes`:
   - halve `block_k_tiles`, down to the floor `min(K_band_tiles, 4)`;
   - then halve `block_n_tiles`, down to 1;
   - then decrement `block_m_tiles`, down to 1.
   If nothing fits, switch to R2 and redo step 2 without the window.
3. **Spatial shape of an M-block (R1).** Among `block_w_out ∈ {W_out} ∪ {32·c : 32·c < W_out}`, take `block_h_out = max(1, floor(32·block_m_tiles / block_w_out))` capped at `H_out`, and pick the pair that minimizes `cache_rows·cache_cols` (squarest footprint, smallest halo). R2: `block_w_out = min(W_out, 32·block_m_tiles)`, which gives the longest runs.
4. **Derived.** `num_m_blocks = N·ceil(H_out/block_h_out)·ceil(W_out/block_w_out)`; `num_n_blocks = ceil(N_band_tiles/block_n_tiles)`; `num_units = num_m_blocks·num_bands·num_n_blocks`; K-blocks per band = `ceil(num_taps/k_block_taps)·ceil(tap_tiles/k_block_chunk_tiles)` (+1 bias block when `has_bias`); subblocks from the tuner port.

Catalog evidence for these defaults:

| Catalog entry | What it informed |
|---------------|------------------|
| `compute_block_size` | One coarse pass beats per-tile-row (1.65×). The fixed per-pass overhead is why `block_m` is the per-core share, not 1 tile-row. |
| `double_buffer` | Depth 2 on streaming CBs; batch several reads per barrier, never read-one/barrier. Applied to window fills and panel gathers. |
| `trid_double_issue` | Issue many async reads before one barrier. Applied in the window fill (a row of sticks per barrier). |
| `read_coalescing` | Coalescing is invalid across interleaved pages, which confirms one read per stick in R1/R2. The local L1 run copy is where contiguity is exploited instead. |
| `mcast_topology`, `shared_input_reuse` | Basis of R4/R8: broadcast an operand along the axis it does not vary with. |
| `matmul_output_subblock` | Largest legal subblock (≤4 tiles with fp32 DEST and multi-K). This is the tuner port's rule, not a design knob. |
| `split_reader`, `bank_stagger`, `noc_placement` | Lamps L3, L6. Reads stay on the reader's NoC0 and writes on the writer's NoC1 (default placement). |

### Block schedule

Logical schedule per core. The reader, compute and writer each realize their part asynchronously.

```cpp
// units on this core: contiguous range [first_unit, first_unit + num_units_this_core) of the flat list
// unit = (m_block (n, w_blk, h_blk), band, n_block), n_block innermost
for (uint32_t unit_idx = 0; unit_idx < num_units_this_core; ++unit_idx) {
    fill_window_block(unit_idx);          // R1 only, and only when (m_block, band) changed
    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++k_block_idx) {   // + bias block
        gather_im2col_block(unit_idx, k_block_idx);   // reader: window/DRAM → cb_im2col_rows (panels)
        load_weight_block(unit_idx, k_block_idx);     // reader: DRAM → cb_weight_tiles
        tilize_im2col_block(k_block_idx);             // compute: panels → cb_im2col_tiles
        accumulate_matmul_block(k_block_idx);         // compute: += A·W into DEST / cb_matmul_partials
    }
    finish_output_block(unit_idx);        // compute: untilize partials → cb_output_rows
    store_output_block(unit_idx);         // writer: rows → DRAM sticks (n-block channel slice)
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `fill_window_block` | `cache_rows × cache_cols` slots of `tap_stride·e_act` B, the band's channels at offset `lead[b]` | window stays resident for all n-blocks and K-blocks of the m-block | Once per (m_block, band) change. One DRAM read per in-bounds stick (per band). Out-of-bounds slots get one zero copy each. Barrier once per window row (issued in tap-row order, stall shadow 1). |
| `gather_im2col_block` | `block_m_tiles × k_block_taps` panels, each 32 pixel rows × `k_block_chunk_tiles·32` elements | window | Once per K-block. **Run copy:** one local NoC copy per (tile-row run, tap) when `k_block_chunk_tiles == tap_tiles` and `s_w == 1`. A run is a maximal set of consecutive pixels of the tile-row in one output row, contiguous in the window. **Pixel copy:** one per (pixel, tap) otherwise, and always for R2 (DRAM source). One barrier and one `push_back` per panel. The bias K-block is one copy of the constant ones-panel per tile-row. |
| `load_weight_block` | `k_block_tiles × block_n_tiles` weight tiles (bias block: K-tile 0 = bias tile-row) | — | Once per K-block, one barrier per K-block |
| `tilize_im2col_block` | `block_m_tiles·k_block_taps` tilize blocks of width `k_block_chunk_tiles` | — | tilize init/uninit once per K-block (inside the matmul's `PreKBlockFn`, restored by `InitMode::ShortAfterPreKBlock`) |
| `accumulate_matmul_block` | out `block_m_tiles × block_n_tiles`, in0 `block_m_tiles × k_block_tiles`, in1 `k_block_tiles × block_n_tiles` | partials (fp32 if `fp32_dest_acc_en`) across all K-blocks of the unit | One matmul short-init + reconfig per K-block (after the tilize). Spill/reload of partials once per K-block (lamp L1). |
| `finish_output_block` | `block_m_tiles × block_n_tiles` partials → row-major tile-rows | — | One reblock/untilize init per unit |
| `store_output_block` | ≤ `block_m_tiles·32` valid pixel sticks × the n-block's valid channel bytes | — | One DRAM write per valid pixel per tile-row; one barrier per tile-row |

The bias is a K-block, not an epilogue. Every pixel row of A gets 1.0 at K-column 0 of the bias block, and the bias tensor holds the bias in K-row 0. So `bias_mode` adds one K-block and no phase, CB or format change.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 K-accumulation | The default software spill/reload moves `block_m·block_n` fp32 tiles twice per K-block, and with 9+ K-blocks that is significant packer/unpacker time | `packer_l1_acc = true` (helper template param, `matmul_block_helpers.hpp:341`) |
| L2 overlap (one unit per core) | When `block_m = m_share` gives one unit per core, gather + tilize of K-block 0 and the final untilize/store cannot overlap anything (no pipeline fill/drain amortization) | two units per core at half `block_m` |
| L3 gather issue rate | The reader issues all window reads + run/pixel copies alone. Pixel-copy mode (s_w > 1, R2) can be NCRISC-issue-bound. | split the gather across NCRISC + BRISC (`split_reader`) |
| L4 bias folded into K-pad | The default always adds a 1-tile bias K-block, even when `tap_stride > lead + band_cin` leaves free pad positions | put the ones column in tap 0's pad position and the bias row in the matching weight row (no extra K-block) |
| L5 window prefetch | A single window means the fill of m-block i+1 starts only after block i's last gather | `window_cache_depth = 2` (prefetch) vs larger `block_m` with depth 1 |
| L6 weight-read bank hotspot | All cores read the same weight tiles in near-lockstep, which concentrates on one DRAM bank at a time | stagger each core's n-block/K-block start (`bank_stagger`), until R4 lands |
| L7 untilize path | `Interm + reblock_and_untilize` passes the partials through L1 once more | `LastBlockTarget::OutWithUntilize` when `out_subblock_w == block_n_tiles` and `out_subblock_h == 1` |
| L8 A re-tilize per n-block | With `num_n_blocks > 1` on a core, A is re-gathered and re-tilized per n-block | keep `cb_im2col_tiles` resident across the n-blocks (`InputPolicy::WaitAndRetainOnLastBlock`, `:69`) when `block_m·K_band_tiles` fits |
| L9 reconfig elision | The format reconfigs between tilize and matmul repeat per K-block even when formats never change | `DataFormatReconfig::NONE` / `ReconfigureRegisterDatatypeMode::NoReconfigure` where formats are provably unchanged (`compute_block_size`: up to 1.19×) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM activation → `window_cache` (R1) | RM sticks, `e_act` | reader: `TensorAccessor` page reads of `valid_band_cin·e_act` bytes from `c_lo = b·band_cin` into slot offset `lead[b]·e_act` | Several reads per barrier. Out-of-bounds positions get a NoC copy from the zero row (Phase 0, "zeros"). Other modes later replace the zero copy by a read of the **mapped** in-bounds coordinate: reflect `−x`/`2(W−1)−x`, replicate clamp, circular `mod`. Padding is produced inside the gather, no extra pass. |
| window → `cb_im2col_rows` (R1) | RM panels (tile-sized pages) | reader: self-aimed L1→L1 NoC reads (`local_copy_helpers_dataflow.hpp:57`) | run copies when contiguous, else pixel copies |
| DRAM activation → `cb_im2col_rows` (R2) | RM panels | reader: one page read per (pixel, tap, chunk), same offsets/zero rule | |
| constants → `cb_im2col_rows` | ones-panel / zero row | reader: local NoC copy from `cb_fill_constants` | bias block, out-of-bounds taps |
| DRAM weight, bias → `cb_weight_tiles` | TILE, `weight_dtype` | reader: tile page reads | |
| `cb_im2col_rows` → `cb_im2col_tiles` | TILE, `e_act` format | compute: `tilize` | |
| `cb_im2col_tiles` × `cb_weight_tiles` → `cb_matmul_partials` | TILE, Float32 if `fp32_dest_acc_en` else Float16_b | compute: `matmul_block` | |
| `cb_matmul_partials` → `cb_output_rows` | RM, `output_dtype` | compute: `reblock_and_untilize` | |
| `cb_output_rows` → DRAM output | RM sticks | writer: per valid pixel, write `valid_n_bytes` at byte offset `n0·32·e_out` of the pixel's page; `write_sticks_after_untilize` when `block_w_out == W_out` (contiguous pixels) | |

**TARGET placement axis vs the regime rows (memory_layout):**

| memory_layout value | Cut axis and its character for **this** op | Cost class | Regime |
|---------------------|--------------------------------------------|------------|--------|
| INTERLEAVED | none (DRAM) | — (Phase 0) | R1 / R2 |
| HEIGHT_SHARDED | Pixel rows. Independent, but windows overlap, so a halo is needed. The halo is a read-only neighbour fetch with no combine. | knob-turn + placement: window backed on the shard, halo reads | R7 |
| WIDTH_SHARDED | C_in, a **dependent** (reduced) axis | scheme-change (gather activation or combine partials) | R9 |
| BLOCK_SHARDED | both | scheme-change (row mcast of C_in slices + column mcast of weights) | R8 |

**Tensix-to-Tensix contracts of deferred regimes** (kept reachable):

- R4 / R8 weight broadcast: one injector core reads weight K-block k from DRAM and does `McastArgs::sender(noc).send()` into every receiver's `cb_weight_tiles` slot. Receivers `receive()` and then `push_back`. One semaphore pair per channel (`ttnn.Mcast.attach`).
- R7 halo: a core reads neighbour shard pages through the sharded buffer's address map (remote L1, read-only). No semaphore, because the input does not change during the program.
- R9/R11 combine: partials exchanged via `McastArgs` / gather to a root with semaphore credit.

**Structural impossibilities** (beyond `INVALID`): none found. The golden `INVALID` (block-float × ROW_MAJOR for the activation and the output) is complete for this op.

**Index axes:** none (the op has no `dim` argument).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one block = (m_block, band, n_block), flat-indexed `unit = ((m_block·num_bands) + band)·num_n_blocks + n_block`. `m_block` is flat over `(n, w_blk, h_blk)`, h innermost. |
| Grid | `device.compute_with_storage_grid_size()` (a runtime-derived parameter, never a constant) |
| Per-core work | `ttnn.split_work_to_cores(grid, num_units)` gives two core groups with `units_per_core_g1/g2`. RT args per core: `first_unit`, `num_units_this_core`. |
| Remainder | Ragged edge blocks: `valid_h = min(block_h_out, H_out − h_blk·block_h_out)`, likewise `valid_w`. Valid pixels are the prefix `[0, valid_h·valid_w)` in block order `(r, c)` with `c < valid_w`. Nominal `block_m_tiles` tile-rows are always pushed and computed; rows past the prefix are stale and never written. Ragged n-block: nominal tiles, the writer writes only `min(32·block_n_tiles, band_cout − n0·32, C_out − co0)` channels. All tile counts use `ceil` per image. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_window_cache` | 0 | `tap_stride·e_act` (one slot) | `cache_rows·cache_cols` (R1). Not allocated in R2. | spans h_out, w_out (affine footprint product); streams c_out, taps, c_in | act dtype | reader | reader (private L1 scratch, no CB credit; addressed by slot index) | per m-block |
| `cb_fill_constants` | 1 | tile size (act) | `ceil(tap_tiles/32) + has_bias·k_block_chunk_tiles` (zero row = one slot of `tap_stride·e_act` B = `tap_stride/1024` tile pages, rounded up; ones-panel = 32 rows × `k_block_chunk_tiles·32` elements, row value `[1, 0, …, 0]`) | constant (scales with nothing in the live set except the panel width) | act dtype | reader | reader (private) | whole program |
| `cb_im2col_rows` | 2 | tile size (act) | `im2col_rows_depth·block_m_tiles·block_k_tiles` | spans M tile-rows and the K-block; streams taps across K-blocks | act dtype | reader | compute | per K-block |
| `cb_im2col_tiles` | 3 | tile size (act) | `block_m_tiles·block_k_tiles` | full K-block (sequential tilize → matmul) | act dtype | compute | compute | per K-block |
| `cb_weight_tiles` | 4 | tile size (weight) | `weight_depth·block_k_tiles·block_n_tiles` | spans K-block × n-block | weight dtype | reader | compute | per K-block |
| `cb_matmul_partials` | 5 | tile size (partials) | `block_m_tiles·block_n_tiles` | spans the whole output block | Float32 if `fp32_dest_acc_en` else Float16_b | compute | compute | per unit |
| `cb_output_rows` | 6 | tile size (out) | `output_rows_depth·block_n_tiles` | one tile-row of the n-block (reblock pushes `out_block_w` per tile-row, `reblock_untilize_helpers.inl:68`) | output dtype | compute | writer | per tile-row |

`cb_window_cache` and `cb_fill_constants` are reader-private L1 allocations, declared as CB descriptors only to obtain L1 and never used with `reserve/push/wait/pop`. Each has one owner thread, which satisfies the ownership rule. The reader zero-initializes `cb_im2col_rows`, `cb_window_cache` and `cb_fill_constants` once at kernel start, by NoC copies from `MEM_ZEROS` (and then from the zero row). That establishes the K-layout invariant for positions never written. Ring closure: every push to `cb_im2col_rows` is one panel (`k_block_chunk_tiles` pages); its capacity is a multiple of that, and every K-block pushes the nominal `block_m_tiles·k_block_taps` panels. Every push to `cb_weight_tiles` is one nominal K-block. Every push to `cb_output_rows` is `block_n_tiles`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `fill_window_block` | `cache_rows × cache_cols` slots | dataflow raw NoC + TensorAccessor (see API Mapping) | DRAM activation | `cb_window_cache` (slots) | window holds the m-block footprint until (m_block, band) changes |
| 2 | `gather_im2col_block` | `block_m_tiles × k_block_taps` panels | dataflow (local copy helpers) | `cb_window_cache` (R1) / DRAM (R2) / `cb_fill_constants` | `cb_im2col_rows`, `block_m_tiles·block_k_tiles` pages, pushed per panel | — |
| 3 | `load_weight_block` | `block_k_tiles × block_n_tiles` | dataflow (TensorAccessor tile reads) | DRAM weight / bias | `cb_weight_tiles`, `block_k_tiles·block_n_tiles` pages | — |
| 4 | `tilize_im2col_block` | `block_m_tiles·k_block_taps` × width `k_block_chunk_tiles` | `compute_kernel_lib::tilize` (inside `matmul_block`'s `PreKBlockFn`) | `cb_im2col_rows`, waits/pops per panel | `cb_im2col_tiles`, `block_m_tiles·block_k_tiles` | full K-block fronted for the matmul |
| 5 | `accumulate_matmul_block` | `MatmulBlockShape::of(block_m/sb_h, block_n/sb_w, sb_h, sb_w, block_k_tiles, num_k_blocks)` | `compute_kernel_lib::matmul_block<…, LastBlockTarget::Interm, SubblockMajor, InitMode::ShortAfterPreKBlock>` | `cb_im2col_tiles` (popped per K-block), `cb_weight_tiles` (popped per K-block) | `cb_matmul_partials`, `block_m·block_n` | whole block pushed (SubblockMajor) after the last K-block |
| 6 | `finish_output_block` | `block_m_tiles × block_n_tiles` | `compute_kernel_lib::reblock_and_untilize<sb_w, block_n_tiles>` | `cb_matmul_partials` (popped per subblock row-group) | `cb_output_rows`, `block_n_tiles` per tile-row | partials empty |
| 7 | `store_output_block` | ≤ 32 sticks per tile-row | dataflow: `write_sticks_after_untilize` when the block's pixels are contiguous, else a run writer | `cb_output_rows` (popped `block_n_tiles` per tile-row) | DRAM output | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (boot) | raw_api | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_im2col_tiles, cb_weight_tiles, cb_matmul_partials)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60`; Reverse required per `matmul_block_helpers.hpp:99-104` | once at the top of compute `kernel_main` | — | — | — |
| `tilize_im2col_block` | helper | `compute_kernel_lib::tilize<k_block_chunk_tiles, cb_im2col_rows, cb_im2col_tiles>(block_m_tiles·k_block_taps)` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp:187-197` | symmetric (tile-sized pages); `Fp32Mode::Fast` (tf32 is what the matmul consumes anyway, `:47-71`) | `cb_im2col_rows` | `cb_im2col_tiles` | `block_width_tiles = k_block_chunk_tiles`, `num_blocks = block_m_tiles·k_block_taps` |
| `accumulate_matmul_block` | helper | `compute_kernel_lib::matmul_block` with `MatmulBlockShape::of` | `matmul_block_helpers.hpp:339-372`, `:160` | `last_block_target = Interm` (`:62`), `tile_order = SubblockMajor` (`:47`), `init_mode = ShortAfterPreKBlock` (`:108`), `PreKBlockFn` = the tilize above (restore contract `:182-193`), `KBlockInnerDimFn` = real FMA steps of ragged K-blocks (`:210`), `interm_buf = cb_matmul_partials` | `cb_im2col_tiles`, `cb_weight_tiles` | `cb_matmul_partials` | `in0_block_k = block_k_tiles`, `num_k_blocks`; out block `block_m_tiles × block_n_tiles` (subblocks from the tuner port, not knobs); `packer_l1_acc` (lamp L1) |
| `finish_output_block` | helper | `compute_kernel_lib::reblock_and_untilize<out_subblock_w, block_n_tiles>` | `ttnn/cpp/ttnn/kernel_lib/reblock_untilize_helpers.hpp:107-121` | `in0_num_subblocks = block_m/sb_h`, `num_subblocks_w = block_n/sb_w` | `cb_matmul_partials` | `cb_output_rows` | `out_block_w = block_n_tiles` |
| `gather_im2col_block`, `fill_window_block` (local part) | helper | `dataflow_kernel_lib::local_addr`, `set_read_state` / `read_with_state` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57,75,95` | stateful reads only for ≤ burst-size copies | `cb_window_cache`, `cb_fill_constants` | `cb_im2col_rows` | copy count follows `block_m_tiles`, `k_block_taps` |
| `fill_window_block`, `gather_im2col_block` (R2), `load_weight_block` | raw_api | `TensorAccessor` + `noc_async_read` / `noc_async_read_page`, `noc_async_read_barrier` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h`, `tt_metal/hw/inc/api/dataflow/dataflow_api.h` | partial-page reads at `c_lo·e_act` with destination offset `lead[b]·e_act` | DRAM | `cb_window_cache` / `cb_im2col_rows` / `cb_weight_tiles` | — |
| one-time zero init | helper | `l1_helpers` `fill_l1_range` / `prepare_zero_tile`, or NoC copies from `MEM_ZEROS_BASE` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:64,92`; `blackhole/dev_mem_map.h:88,115` | — | — | `cb_fill_constants`, `cb_window_cache`, `cb_im2col_rows` | — |
| `store_output_block` | helper (contiguous case) / raw_api (run case) | `dataflow_kernel_lib::write_sticks_after_untilize<cb_output_rows>` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp:129-135` | `row_bytes = valid_n_bytes`, `byte_offset_within_page = co0·e_out`, `start_page = first pixel` | `cb_output_rows` | DRAM | — |

**Helpers considered and rejected:**

| Phase | Candidate | File:Line of the mismatch | Concrete reason |
|-------|-----------|---------------------------|-----------------|
| gather (R1/R2) | `read_sticks_for_tilize` | `tilize_helpers_dataflow.hpp:87-93` | Reads `total_num_rows` **consecutive** pages from `start_page`. The im2col gather maps each (pixel, tap) to a non-consecutive page (stride, dilation, row wrap), must zero-fill out-of-bounds taps, and in R1 reads from L1 rather than an accessor. The custom block op `gather_im2col_block` fills this gap. |
| store (when `block_w_out < W_out`) | `write_sticks_after_untilize` | `tilize_helpers_dataflow.hpp:129-135` | Writes consecutive pages from `start_page` and pops tile-row blocks internally. A block narrower than the image has non-consecutive pixel pages inside one tile-row, so the writer splits each tile-row into runs. Used directly when `block_w_out == W_out`. |
| bias | `add_bias_bcast_rows` | `bias_add_helpers.hpp:156-168` | Not a fallback: bias is folded into K (one extra K-block). That removes an epilogue phase and its CB. The helper becomes relevant only if lamp L4's alternative or a fused-activation path needs an epilogue. |
| untilize | `untilize` | `untilize_helpers.hpp:145-154` | Reads TileRowMajor contiguous tile-rows. The matmul output is SubblockMajor whenever `out_subblock_w < block_n_tiles`; `reblock_and_untilize` is the helper for that layout (`reblock_untilize_helpers.hpp:70-73`). |
| bias / scaler prep | `reduce_helpers_dataflow` | — | no reduction in this op |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Stale data in out-of-bounds taps | Window slots and panel rows are reused for different coordinates. An out-of-bounds tap faces a **real** weight row, so stale data produces silently wrong edges. | Every out-of-bounds slot/row is explicitly overwritten (zero copy) on every fill. Only lead/pad positions rely on the startup zero and the zero weights. |
| NoC congruence on narrow / offset channel slices | DRAM reads on BH need `local % 64 == src % 64`. A band starting mid-stick or C_in·e not a multiple of 64 breaks naive packing. | `lead[b]` + `tap_stride` multiple of 32 elements (§Derived geometry), the same function in `prepare_*` and the op |
| Weight prepared for a different geometry/dtype/placement | `lead`/`tap_stride` depend on the input dtype and placement | `gen_conv2d` re-derives the geometry and checks the weight/bias padded shapes |
| HiFi4 + fp32_dest_acc_en with bf16 inputs | `matmul_block_helpers.hpp:263` warns of K-accumulator corruption on **Wormhole B0** (issue #38306). The golden FLUX cases are exactly that config, and this machine is Blackhole. | The config is honored verbatim (never silently changed). If it reproduces on BH, report it; do not change the fidelity. |
| Ragged K-blocks (last tap group, last chunk, bias) | `matmul_block` has one `in0_block_k` | Nominal pages are always pushed; `KBlockInnerDimFn` narrows the FMA. The reader never pushes a narrower count. |
| Partials format | fp32 DEST with a 16-bit partials page truncates every spill | `cb_matmul_partials` is Float32 when `fp32_dest_acc_en`, Float16_b otherwise (ledger audit 2) |
| float32 + 16-bit DEST | lossy | `{"dtype": float32, "fp32_dest_acc_en": False}` is an EXCLUSION (permanent) |
| `PreKBlockFn` tilize dirties matmul state | the tilize init reconfigures unpack/math | `InitMode::ShortAfterPreKBlock` (helper restores, `:95-97`); the tilize functor does its own uninit |
| Regime R2-fallback reachable only at extreme footprints | Otherwise untested on most devices | `TT_GEN_CONV2D_FORCE_REGIME=direct` test hook + a pinned test |
| `num_units` < cores for small outputs | idle cores | R10 n-split. The rest is accepted (latency-bound cases). |
| Large activations (≈512 MB) | must not OOM | every CB is a function of block extents only (`l1_ledger.md` symbol table); the output is allocated in DRAM |
| Host-side tilize/untilize/pad prohibited | rules | Tilize/untilize happen on device (tilize/reblock helpers). Activation channels are never padded on host; tap padding exists only in the L1 slot layout and the weights. |
| Exactly one dispatch | rule | All phases run in one `ttnn.generic_op`. `prepare_*` run once per site, outside the hot path. |

## Phase 0 scope (for the implementer's SUPPORTED)

Phase 0 builds R1 + R2 (+ R10) for: ROW_MAJOR input and output, DRAM interleaved, `dtype`/`weight_dtype`/`output_dtype` ∈ {float32, bfloat16}, `padding_mode = "zeros"`, `activation = "none"`, both `bias_mode`s, both `fp32_dest_acc_en` (minus the float32 exclusion), and every value of `channel_alignment`, `kernel_mode`, `stride_mode`, `groups_mode`, `dilation_mode`. Mixed `dtype != weight_dtype` is supported by construction: `cb_im2col_*` and `cb_weight_tiles` carry their own formats and `matmul_block` reconfigures both sources. The implementer may still exclude it if it does not verify. Refinement unlocks, by cost class:

| Refinement | Cells | Class | Regime |
|------------|-------|-------|--------|
| HEIGHT_SHARDED | 10 golden (4 high-perf) | placement + halo | R7 |
| TILE in/out + bf8_b + ReLU + BLOCK_SHARDED (together) | 8 Panoptic + 10 good + 1 corr. | TILE out: `LastBlockTarget::Out`/`OutWithRelu` + TileRowMajor → tile writer (knob-turn). TILE/bf8 in: R12. ReLU: packer relu on the last pack (knob-turn). BLOCK_SHARDED: R8 (scheme-change). | R8, R12 |
| WIDTH_SHARDED, bf4_b, reflect/replicate/circular | correctness | R9 (scheme-change); the padding modes are a knob-turn on the window-fill coordinate map | R9 |
| Weight mcast | perf of all M-heavy cases | scheme-change (reuse) | R4 |
