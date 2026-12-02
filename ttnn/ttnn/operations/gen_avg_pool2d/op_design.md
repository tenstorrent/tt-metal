# Operation Design: gen_avg_pool2d

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (windowed reduction), one program per call |
| Goal | One device program implementing every legal `avg_pool2d` (any kernel / stride / per-side padding, floor or ceil, `count_include_pad`, `divisor_override`), the global pool and the adaptive pool on NHWC (channels-last) data. It runs as a separable window sum computed on **row-major sticks with position-wise FPU adds**, and tilizes only the **output**. |
| Math | `y[n,i,j,c] = s(i,j) * Σ_{p∈P(i), q∈Q(j)} x[n,p,q,c]`, `P(i) = [i·sH − pT, i·sH − pT + kH) ∩ [0,H)`, `Q(j) = [j·sW − pL, j·sW − pL + kW) ∩ [0,W)`, `s(i,j) = 1/D(i,j)` with `D = divisor_override`, or `Dh(i)·Dw(j)` (separable, see "Divisor" below) |
| Separability used | `Σ_{p,q} = Σ_p (Σ_q x)`: a **W-sum** per input row, then an **H-sum** over input rows. `D(i,j) = Dh(i)·Dw(j)` in every mode, so the scale is separable too. |
| References | `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `.claude/references/noc-alignment-in-tt-metal.md` (Strategy B/C mix below), `ttnn/cpp/ttnn/kernel_lib/{reduce_helpers_compute.hpp, eltwise/api/chain.hpp, eltwise/unary/scalar.hpp, tilize_helpers.hpp, untilize_helpers.hpp, l1_helpers.hpp, local_copy_helpers_dataflow.hpp}`, catalog `ttnn/ttnn/operations/examples/master.md` (entries cited per knob), `eval/golden_tests/gen_avg_pool2d/{feature_spec.py, helpers.py, axes.py}` |

### The one idea everything below rests on

A row-major stick of `C` channels is placed in L1 at a fixed **stick stride** `S_in = 64·C_t` bytes
(`C_t = ceil(C_blk/32)`, pad channels zero). A run of sticks laid out back to back is then a flat array
of elements, and the FPU's tile ops are **position-wise**: adding two "tiles" (1024 consecutive
elements) adds element `k` to element `k` whatever the tile layout. So a window sum over sticks needs
**no tilize**: gather the sticks that land on the same output into the same *slot* of several flat
slabs, and add the slabs. Only the final output is tilized (TILE output) — the measured limiter of
tt-metal's pool (`unpack_tilizeA_B_block`, 2.18 elem/cycle, applied to every window element) is
paid once per **output** element, not `kH·kW` times per input element.

`64·C_t` bytes is simultaneously: the Blackhole DRAM read alignment (64 B), one tile width of bf16
(32 elements), and a whole number of 16-byte L1 units — so every stick slot is NoC-aligned for DRAM
reads, L1 copies, and is a valid `tilize`/`untilize` row of `C_t` tiles.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `batch_size`, `input_h`, `input_w`, `channels` | int | yes (avg, adaptive) | ≥ 1, product matches input | — | RT (geometry args) |
| `kernel_size` `(kH,kW)` | list[int] | yes | 1 ≤ k ≤ padded extent | — | CT (`kH`,`kW`) |
| `stride` `(sH,sW)` | list[int] | yes | ≥ 1 | — | CT |
| `padding` | list[int] 2 or 4 | yes | each side ≤ k/2 of its axis | — | CT (`pT,pB,pL,pR`) |
| `ceil_mode` | bool | no | — | False | host (shapes `Ho`,`Wo`, `Dh`,`Dw`) |
| `count_include_pad` | bool | no | — | True | CT (`count_include_pad`) |
| `divisor_override` | int or None | no | ≥ 1 | None | CT (`scale_mode = OVERRIDE`, fp32 bits of 1/d) |
| `memory_config` | MemoryConfig | no | any interleaved; sharded via accessor | None → input's buffer type, interleaved | host |
| `dram_slice_config` | Op2DSliceConfig | no | — | None | accepted, no effect (the op already streams with bounded L1) |
| `applied_shard_scheme` | TensorMemoryLayout | no | only with an interleaved input | None | accepted, no effect; refusal if input is sharded |
| `compute_kernel_config` | DeviceComputeKernelConfig | no | — | None → HiFi4, `fp32_dest_acc_en = (window_elems > 32)` | ComputeConfigDescriptor |
| `deallocate_input` | bool | no | — | False | host (`ttnn.deallocate` after dispatch) |
| `reallocate_halo_output`, `config_tensor_in_dram`, `reallocate_output` | bool | no | — | — | accepted, no effect |
| `dtype` (output) | DataType | no | bf16, bf8_b, bf4_b | bf16 | CT (output CB format) |
| `output_layout` | Layout | no | RM, TILE | RM | CT (`out_tile`) |
| `output_size` (adaptive) | list[int] | yes | ≥ 1 | — | host → uniform `(k,s,pads)` |

`window_elems = kH·kW` (global: `H·W`). Given a `compute_kernel_config`, its `math_fidelity`,
`fp32_dest_acc_en` and `math_approx_mode` are passed through unchanged — never raised or lowered.
Note: every add in this design is `add_tiles` (fidelity-flat) and every scalar scale is the SFPU
`MulUnary` (fidelity-free), so fidelity only reaches the one FPU multiply (`cb_wscale`, separable
scale mode). Accuracy is therefore essentially fidelity-independent, by design.

### Entry points (host)

| Entry | Geometry handed to the kernel | Output |
|-------|-------------------------------|--------|
| `gen_avg_pool2d` | as given; `padding` 2-form → `(p,p,q,q)` | `[1,1,N·Ho·Wo,C]`, `dtype`, `output_layout` |
| `gen_global_avg_pool2d` | N,H,W,C read off the input (`[N,H,W,C]`, `[H,W,C]`→N=1, `[H,W]`→N=1,C=1); kernel `(H,W)`, stride 1, no pad, `count_include_pad=True` | `[N,1,1,C]` TILE, `dtype` (None → bf16) |
| `gen_adaptive_avg_pool2d` | per axis `adaptive_axis(S, o)` (identical to `eval/golden_tests/gen_avg_pool2d/axes.py:adaptive_axis`), `count_include_pad=False`; then **verify** every uniform window `[i·s−p_lo, i·s−p_lo+k) ∩ [0,S)` equals torch's `[floor(iS/o), ceil((i+1)S/o))` and `Ho==o`; any mismatch (middle widths differ, border wider than middle) → refusal | `[1,1,N·Ho·Wo,C]` bf16 RM |

All three call `validate()` first (with their `entry` value), then the RuntimeError refusals below,
then dispatch the same program descriptor builder. Index of the input form: `"flat"` when
`input.shape == [1,1,N·H·W,C]`, `"hwc"` when rank 3, else `"nhwc"`.

### Refusals (RuntimeError, exact texts, before any device work)

| Condition | Message prefix |
|-----------|----------------|
| `sH == 0 or sW == 0` | `Pool2D: Stride must be greater than 0 ...` |
| any pad side > its kernel // 2 | `Pool2D: Padding (...) should not exceed half of kernel size ...` |
| `kH > H+pT+pB or kW > W+pL+pR` | `Pool2D: Effective kernel size ... cannot exceed padded input size ...` |
| output dtype ∉ {bf16, bf8_b, bf4_b} | `Currently only BFLOAT16, BFLOAT8_B, and BFLOAT4_B output data formats are supported` |
| block-float dtype with ROW_MAJOR output | `BFLOAT8_B/BFLOAT4_B output data format is not supported with ROW_MAJOR layout` |
| `applied_shard_scheme` with a sharded input | `A sharding scheme should not be specified for a sharded input tensor.` |
| sharded input with non-ROW_MAJOR orientation | `Only row major orientation is supported.` |
| infeasible adaptive size | `Adaptive pooling configuration not supported. ...` |

Index-axis note: none (no `dim` argument). `float32` input is refused by `validate()`
(`UnsupportedAxisValue`) on every entry because it is not in SUPPORTED.

### Output size and divisor (host + device integer math)

| Quantity | Formula |
|----------|---------|
| `Ho` | `span = H + pT + pB − kH`; `Ho = (ceil ? ceil_div(span,sH) : span//sH) + 1`; if `ceil and (Ho−1)·sH ≥ H + pT: Ho −= 1` (same for `Wo`) |
| window rows of output `i` | `h0(i) = i·sH − pT`, `h1(i) = h0 + kH`; real rows `[max(0,h0), min(H,h1))` |
| `Dh(i)` | `count_include_pad`: `min(h1, H+pB) − h0`; else `min(h1,H) − max(h0,0)` |
| `Dw(j)` | same along W |
| `scale_mode` | `OVERRIDE` if `divisor_override`; else `UNIFORM_W` if `Dw` is constant over `j` (fold `1/Dw` into the row scalar); else `SEPARABLE` (per-stick `1/Dw` slab `cb_wscale` × per-row scalar `1/Dh`) |
| row scalar `hs(i)` | `OVERRIDE`: `1/d`; `UNIFORM_W`: `1/(Dh(i)·Dw)`; `SEPARABLE`: `1/Dh(i)` — fp32 bits from the device-side integer routine `recip_bits(d)` (25-step restoring division, integers only), evaluated once per output row on the compute kernel |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `[1,1,N·H·W,C]` ("flat") or `[N,H,W,C]` ("nhwc"); global entry also `[H,W,C]`, `[H,W]` |
| Dtype | bf16 (Phase 0); bf8_b (TILE only, refinement 3) |
| Layout | ROW_MAJOR (page = one stick of C) or TILE ("flat": tiles over `(N·H·W, C)`, straddling image rows; "nhwc": tiles over `(W, C)` per `(n,h)` plane, `W` padded to 32) |
| Memory | DRAM or L1 interleaved (Phase 0); L1 height/block/width-sharded (refinements 3–4) |

### Output

| Property | Value |
|----------|-------|
| Shape | avg / adaptive: `[1,1,N·Ho·Wo,C]`; global: `[N,1,1,C]` |
| Dtype | `dtype` (avg), bf16 (adaptive), `dtype or bf16` (global) |
| Layout | `output_layout` (avg), RM (adaptive), TILE (global) |
| Memory | `memory_config` if given, else interleaved in the input's buffer type (DRAM→DRAM, L1→L1); a sharded input gets L1 interleaved |

## Blocking Model

### Axes

The op's index space is `(n, i=ho, j=wo, c)` for outputs and `(n, p=h, q=w, c)` for inputs, plus the
two window axes. Leading `n` and output rows fold for the work split only where noted; the window
axes are kept separate because their character differs.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `n` (batch) | independent — no window spans images | `block_n` (images per block) | 1 (R1: a block is inside one output row, which is inside one image; R2: one image per unit — the image is the reduction domain, so 1 is the natural extent, not a collapse) | host `work_split()` | R1: part of the flattened output-row range; R2: unit index | knob-turn |
| `ho` (output rows) | independent — each output row's sum is self-contained | `rows_per_core` (run length; the block itself is one output row of the run) | `ceil(units/num_cores)` from `split_work_to_cores(row_wise=True)` | host `work_split()` | contiguous runs of `(c_blk, wo_blk, n, ho)` units, `ho` fastest, spread over the **full grid** | knob-turn |
| `wo` (output cols) | independent — each output stick is self-contained | `block_wo` (output sticks per block) | coarsest that fits L1, then halved while the grid is under-filled (rule below) | host `work_split()` → CT `block_wo` | unit index `wo_blk` | knob-turn |
| `c` (channels) | independent — pooling is per channel | `C_blk` (channels per block; `C_t = ceil(C_blk/32)`) | R1: all of `C` unless L1/grid rule cuts it; R2: grid-fill rule | host `work_split()` → CT `C_t` | unit index `c_blk` (outermost) | knob-turn |
| `kw` (window along W) | dependent — every output stick sums `kW` input sticks | `kW` streamed; W-sum block = `R` flat tiles × `kW` slabs | whole window, streamed 2 tiles at a time (DEST is the accumulator) | CT `kW` | not split (a window is tiny relative to the independent axes) | scheme-change (rejected, see regimes) |
| `kh` (window along H) | dependent — every output row sums up to `kH` W-summed rows | `n_open` live accumulators, `n_open = min(ceil(kH/sH), max_run_rows)`; knob `max_run_rows` (longest run of consecutive output rows one core folds with shared input rows) | `max_run_rows` = the core's whole row range (no cap) unless L1 forces a cap | host L1 solve → RT `max_run_rows` (`L1_CB_BUDGET` is a module constant, the single source of the budget) | not split | knob-turn (`max_run_rows`) |
| R2 positions `(h,w)` of one image | dependent (global window) | `G_blk` groups of 32 sticks (RM) / `T_blk` tile-rows (TILE) per chunk | coarsest chunk that fits the `cb_groups` share | host → CT `G_blk` | Phase 0: not split (one core owns `(n, c_blk)`); split + combine is the deferred R2-split regime | scheme-change (deferred) |
| R1 intermediate `Y` rows (W-summed input rows) | inherits `n, wo, c` independence; `h` is the H-sum's dependent axis | `R = ceil(block_wo·C_t/32)` flat tiles per row | derived from `block_wo`, `C_t` | derived | same core as the block that consumes them (no hand-off) | — |
| R2 intermediate (group sum / collapsed row) | inherits `n, c` independence | `C_t` tiles | derived | derived | same core; nothing to spread — one tile-row per unit | — |

**Phase 0 is multi-core.** Units are spread over the full compute grid
(`device.compute_with_storage_grid_size()`, passed as a runtime parameter, never inlined) by
`ttnn.split_work_to_cores(grid, num_units, row_wise=True)` (row-wise per catalog `noc_placement`).

**Grid-fill-then-coarsen rule (host `work_split()`, R1).**
1. Coarsest: `C_blk = C`, `block_wo = Wo`, `max_run_rows` uncapped; shrink (C first while `C_t > 1`,
   then `block_wo` by halving) only until the R1 footprint (ledger) fits `L1_CB_BUDGET`.
2. Fill: `units = n_cblk · n_woblk · N · Ho`. While `ceil(units/cores)·cores/units > 1.125` and a
   refinement exists: halve `block_wo` if `kW ≤ sW and block_wo ≥ 64` (no halo is created), else
   halve `C_blk` if `C_t ≥ 2` (no extra bytes, smaller reads), else halve `block_wo` if `≥ 2`.
3. TILE output adds: units must not split an output tile-row across cores — `block_wo` stays a
   multiple of 32 when `Wo % 32 == 0`, else `block_wo = Wo` and the run boundaries are restricted to
   output rows `r` with `r·Wo ≡ 0 (mod 32)` (row-group granularity `32/gcd(Wo,32)`).

**Grid-fill rule (R2).** `n_cblk = min(C_t_total, ceil(cores/N))`, `C_blk_t = ceil(C_t_total/n_cblk)`;
units = `N · ceil(C_t_total/C_blk_t)`.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_ring_scratch` (reader-private) | `ring_rows` | 2 input rows | DRAM reads of row `h+1` in flight while the reader copies slabs out of row `h` (stall-shadow of the read barrier) |
| `cb_wslabs` | `wslab_depth` | 2 tiles | the W-sum streams pairs; 2 is the helper's minimum for pairwise streaming |
| `cb_y_rows` | `y_depth` | 2 rows (`2R` tiles) | W-sum of row `h+1` while row `h` is being folded into the accumulators |
| `cb_h_acc` | (not a depth — live-set) | `n_open·R + 1` | all open accumulators + one free slot for the in-place rotate |
| `cb_out_sticks` | `out_depth` | 2 rows (`2R` tiles) | writer drains row `ho` while compute finalizes `ho+1` |
| `cb_in_tiles` (TILE input) | `in_depth` | 2 tile-rows (`2·C_t`) | reader reads tile-row `t+1` while compute untilizes `t` |
| `cb_groups` (R2 RM) | `group_depth` | 2 chunks (`2·G_blk·C_t`) | reader fills chunk `k+1` while compute sums chunk `k` |
| `cb_tile_stream`, `cb_out_tiles` (TILE output) | `stream_depth` | 2 groups (`2·C_t`) | writer repacks/writes group `g` while compute tilizes `g+1` |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Blackhole NoC DRAM read alignment 64 B (`noc-alignment-in-tt-metal.md` §1) | stick slot stride, slot base addresses, channel-block offset | `S_in = 64·C_t`; `c0` multiple of 32 channels; every DRAM-read destination base `% 64 == 0` (round the CB base up; allocate 64 B slack) | stick lands at a mismatched offset: silent corruption (watcher stops the core) |
| L1↔L1 NoC copy alignment 16 B | slab chunk / ring copy offsets | all offsets are multiples of `S_in` or 2048 ⇒ multiples of 64 | corrupt copies |
| `tilize`/`untilize` `block_width_tiles` is a template param (`tilize_helpers.hpp:194-206`, `untilize_helpers.hpp:152-163`) | `C_t` | `C_t` is a CT arg; the last (narrower) channel block keeps the same `C_t` and zero pad channels | compile error / wrong width |
| `reduce` AccumulateViaAdd streaming is ROW-only (`reduce_helpers_compute.inl:850-853`) | W-sum input order | `cb_wslabs` is **tile-interleaved**: page order `(r, kw)` with `kw` fastest, so each output tile's `kW` addends are contiguous | static_assert |
| AccumulateViaAdd + `Accumulate` is BulkWaitBulkPop-only (`reduce_helpers_compute.inl:843-846`) | R2 chunk | R2 chunk sums use BulkWaitBulkPop | static_assert |
| CB indexed access must not cross the ring end (`ttnn-cb-memory-fundamentals.md`, Ring-Wrap) | `cb_y_rows` row window, `cb_wscale` | push/pop whole rows of `R` tiles, capacity `2R` (`y_depth·R`); `cb_wscale` capacity exactly `R`, pushed once per wo-block | unpacker reads past `fifo_limit`: garbage |
| `n_open` accumulators must be live simultaneously | `max_run_rows` | after `C_blk`/`block_wo` reach their minimum (`R = 1`), cap `max_run_rows` so `(min(ceil(kH/sH), max_run_rows)·R + 1)·tile_y` fits the budget; runs longer than the cap are cut (each cut re-reads `(kH−sH)⁺` halo rows) | L1 OOM (correctness failure) |
| DEST capacity (`DEST_AUTO_LIMIT`, `dest_helpers.hpp:103`) | none at block level | the helpers own their DEST walk (one DST register per output tile in AccumulateViaAdd); no block extent depends on it | — |
| fp32 page through the FPU srcA/srcB is TF32 | `cb_h_acc` accumulator precision | accepted: 10-bit mantissa accumulator ≥ bf16 output's 7 bits; documented | — |

### Regimes

Selection function (host, exact):

```python
def select_regime(H, W, kH, kW, pT, pB, pL, pR):
    if kH == H and kW == W and pT == pB == pL == pR == 0:
        return "R2_global"            # one output pixel per image
    return "R1_window"                # max_run_rows = solve_run_cap(...) inside R1
```

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1_window** — separable stick-sum: reader loads each needed input row (sticks, phase-separated by `w mod sW`) into the ring once, copies `kW` shifted runs into tile-interleaved slab chunks; compute W-sums each row (`reduce` ROW streaming, AccumulateViaAdd + Skip), folds `Y` rows into `n_open` rotating accumulators, finalizes with scale, packs flat sticks; RM output written as sticks; TILE output repacked into 32-stick groups and tilized once | built | not global | one output-row segment: `(n, ho, wo∈[wo0, wo0+block_wo), c∈C_blk)`; its input footprint is `kH × W_span` sticks, `W_span = (block_wo−1)·sW + kW` (clipped) — a product of affine extents | minimum = input crosses DRAM once, output once. Actual: input `1 + halo_h + halo_w` where `halo_h = (kH−sH)⁺/(sH·run_rows)` per run boundary and `halo_w = (kW−sW)⁺/(sW·block_wo)` per wo-block boundary; output once. L1-local: ring→slab copies ≈ `(kW/sW)`× input bytes. No cross-core traffic. | per block: ring row fill/drain, slab-chunk copy batch + one barrier per row, `Y` row push/pop, accumulator open/finalize per output row, writer row burst. Bigger `block_wo` also shrinks `halo_w`; longer runs (`rows_per_core`) shrink `halo_h`. Intended frequency: compute `compute_kernel_hw_startup` once per kernel; reduce/eltwise per-call light inits once per row; format reconfig only when the CB format changes (bf16↔fp32). |
| **R1_window, capped runs** | built (same kernel; `max_run_rows` finite) | not global ∧ `(min(ceil(kH/sH), rows_per_core)·R_min + 1)·tile_y + rest > L1_CB_BUDGET` | as R1, runs cut to `max_run_rows` output rows | input re-read factor `(kH + (max_run_rows−1)·sH) / (max_run_rows·sH)` (stated: the accumulators that would avoid it do not fit) | same as R1; a longer cap shrinks the re-read |
| **R2_global** — group-sum: reader places image `n`'s sticks into 32-stick groups (RM) or reads its tiles with foreign/pad rows zero-masked (TILE); compute sums position-wise across chunks (`reduce` COL, AccumulateViaAdd, `Accumulate` across chunks), [RM: tilize the 32-row sum], collapses rows to row 0 and scales once (SFPU), untilizes to a stick; emit as in R1 | built | `kH==H ∧ kW==W ∧ no padding` | `(n, c∈C_blk)` unit; chunk = `G_blk` groups × `C_t` (RM) / `T_blk` tile-rows × `C_t` (TILE) | input once, output once; no cross-core traffic. TILE straddle tiles (flat form, `H·W % 32 ≠ 0`) are read by both images they touch: ≤ 2 extra tiles per image per `C_t`. | per chunk: one Bulk wait/pop, one accumulator reload; per unit: one tilize/collapse/untilize (constant). Bigger `G_blk` → fewer accumulator reloads. |
| **R2_split** — split one image's positions across `P` cores, per-core partial (exactly R2's chunk accumulator), combine on one core per `(n,c_blk)` group: contributors unicast their raw partial row (`C_t` tiles, DEST width) + semaphore inc; the combiner sums its own partial **first** (stall-shadow: addition is associative/commutative, so it never waits idle), then the `P−1` arrivals via `reduce` COL Skip, scales, emits | **built (Refinement 5)**. As built, each part collapses and scales its own partial (scaling is linear), so the combiner only folds `P−1` collapsed rows onto its own and emits. `C_t` and `P` come from a per-core cost model (`_solve_r2_split`), which keeps plain R2 where that is cheaper. Interleaved input, RM / TILE-direct output only (the 32-image stream repack and sharded placements keep plain R2). Original deferral note:  positive reason: it layers onto R2 unchanged (a contributor runs R2's chunk loop over a position sub-range and stops before the collapse), so Phase 0 builds its stepping stone; it is needed only for occupancy of global shapes whose `N·n_cblk` under-fills the grid (001: 64 units, 008: 72, 011: 5, 015: 1, 006: 7, 003: 18) and its cross-core round trip is the refinement-2 / 001-priority-4 perf item, not a correctness item | `R2_global ∧ N·C_t_total < cores` | `(n, c_blk, position range)` | DRAM bytes identical to R2 (minimum). Adds cross-core `N·n_cblk·(P−1)·C_t·tile_y` bytes + `P−1` semaphore incs per group — < 0.1% of input bytes on every golden global case | per contributor: one partial send; combiner: one gather; grid-sync lamp applies |
| **R1/R2 on sharded input** (HEIGHT / BLOCK / WIDTH) | **deferred** (refinements 3–4) — positive reason: Phase 0's SUPPORTED placement is interleaved; the reader's stick/tile source is a `TensorAccessor`, which addresses a sharded buffer unchanged, so the placement is a knob-turn on the same kernels: WIDTH = `C_blk` pinned to the shard width, no halo; HEIGHT = run ranges aligned to the shard's position band, halo rows read from the neighbour's L1; BLOCK = both. R2-TILE on a width shard (004/007) consumes the resident tiles zero-copy through `ttnn.cb_descriptor_from_sharded_tensor`, with only the straddle tiles copied+masked into `cb_in_tiles` | shard spec present | shard-pinned `C_blk` / run range | sharded input is not a DRAM crossing; R1's ring load from the shard is the layout transform (phase separation), not a re-read; halo = `(kH−sH)⁺` rows per band boundary over the NoC | as R1/R2 |
| **R0_banded_mvmul** — tilize every input row, W-pass and H-pass as banded matmuls (`matmul_block`) | **rejected** — superseded by R1: it tilizes every input element (the measured 2.18 elem/cycle limiter) where R1 tilizes only outputs, and its band weights under LoFi are not exact; R1's adds are fidelity-flat | — | — | same DRAM bytes as R1 | — |
| **R0_direct_gather** — tt-metal's: gather all `kH·kW` sticks of each output into a tile and reduce | **rejected** — superseded by R1 (re-reads each input `kH·kW/(sH·sW)` times from L1 and tilizes every window element) | — | — | same DRAM bytes, `kH·kW/(sH·sW)`× L1 reads | — |
| **R0_dram_per_window** — read the input from DRAM per window (no ring) | **rejected (dead end)** — DRAM crossings `×kH·kW/(sH·sW)`; no good scheme passes through it; R1 reads once | — | — | `(kH·kW)/(sH·sW)`× input DRAM bytes | — |
| **R1_window_split** — split `kh`/`kw` across cores + combine | **rejected** — superseded by R1's independent splits: every windowed shape whose independent units under-fill the grid is itself tiny (≤ a few hundred output sticks), so the combine round trip would exceed the window work (grid-sync lamp), while R2_split covers the global case where this matters | — | — | adds cross-core partials | — |

Regime-pinned tests (in the acceptance test): R1 (several), R1 capped runs (monkeypatch the module
constant `L1_CB_BUDGET` down so a `kH=36, sH=1` pool must cap its runs), R2 (RM and TILE input,
`H·W % 32 ≠ 0` to exercise straddle masking).

### Traffic ranking

| Candidate split | DRAM crossings (input / output) | Cross-core | Notes |
|-----------------|----------------------------------|------------|-------|
| R1: output rows `(n, ho)` | `1 + (kH−sH)⁺/(sH·run_rows)` / 1 | 0 | **chosen primary**; runs of consecutive `ho` share input rows through the accumulator queue |
| R1: `wo` blocks | `+ (kW−sW)⁺/(sW·block_wo)` / 1 | 0 | used only to fill the grid; free when `kW ≤ sW` (002/005/009) |
| R1: `c` blocks | `+0` / 1 | 0 | no extra bytes, but each stick read shrinks to `C_blk·2` B (more transactions); used after `wo` |
| R1: window axes + combine | 1 / 1 | partial rows per window split | rejected (above) |
| R2: `(n, c)` | 1 / 1 | 0 | chosen for Phase 0 |
| R2: positions + combine (R2_split) | 1 / 1 | `(P−1)·C_t·tile_y` per group | **same DRAM bytes as the chosen split**; deferred for occupancy (reason above) |

No input operand is reuse-shared: the only tensor operand varies along every split axis; the scale
constants (`hs`, `cb_wscale`) are generated on each core, so there is no broadcast row.

### Block schedule

R1 (per core; `run` = maximal run of consecutive `ho` with one `(c_blk, wo_blk, n)`):

```cpp
for (uint32_t run_idx = 0; run_idx < num_runs_this_core; ++run_idx) {
    load_wscale_block(run_idx);                      // SEPARABLE only, once per wo-block
    {   // a run is at most max_run_rows output rows
        for (uint32_t row_idx = 0; row_idx < num_input_rows(run_idx); ++row_idx) {
            load_input_row(row_idx);                 // DRAM/L1 sticks -> ring (phase-separated), or TILE: read + untilize
            gather_wslabs(row_idx);                  // ring -> kW shifted runs, tile-interleaved chunks
            wsum_row(row_idx);                       // Y(h) = sum_kw slab_kw           (R flat tiles)
            hfold_row(row_idx);                      // fold Y(h) into every open accumulator; open/finalize
        }                                            //   finalize = add + [x wscale] + x hs(ho) -> out sticks
    }
    store_rows(run_idx);                             // writer: RM sticks, or TILE stream -> tilize -> tiles
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `load_wscale_block` | `R` tiles (block_wo sticks × `32·C_t`) | `cb_wscale` stays resident for the wo-block | once per wo-block |
| `load_input_row` | `W_span` sticks × `C_blk` | ring slot `h mod 2` | all stick reads of a row issued back-to-back, **one** barrier per row (catalog `double_buffer`, `trid_double_issue`); reads of row `h+1` issued before slab copies of row `h` |
| `gather_wslabs` | `R × kW` chunks of 2 KB | ring row | copies issued per chunk, one barrier per `wslab_depth` chunks |
| `wsum_row` | `R` output tiles × `kW` addends | nothing (streams through DEST) | one `reduce()` call per row (light init per call) |
| `hfold_row` | `R` tiles × `n_open` accumulators | `cb_h_acc` (open accumulators), `Y(h)` waited once, popped after its last use | one eltwise chain per (row, accumulator) — inits hoisted per chain call |
| `store_rows` | per output row `Wo_blk` sticks (RM) / 32-stick groups (TILE) | — | writer batches a row's stick writes, one write barrier per row |

R2 (per core):

```cpp
for (uint32_t unit_idx = 0; unit_idx < num_units_this_core; ++unit_idx) {        // (n, c_blk)
    for (uint32_t chunk_idx = 0; chunk_idx < num_chunks(unit_idx); ++chunk_idx) {
        load_chunk(chunk_idx);       // RM: sticks -> 32-stick groups; TILE: tiles, foreign/pad rows zeroed
        sum_chunk(chunk_idx);        // position-wise sum into cb_gacc (Accumulate across chunks)
    }
    collapse_unit(unit_idx);         // [RM: tilize] -> sum rows to row 0 (Collapse) -> x 1/D (SFPU) -> untilize
    store_unit(unit_idx);            // emit stick (RM) / group -> tilize (TILE)
}
```

| Block operation | Block shape | Resident across it | Intended frequency |
|-----------------|-------------|--------------------|--------------------|
| `load_chunk` | `G_blk` groups × `C_t` tiles (RM) / `T_blk` × `C_t` tiles (TILE) | — | reads issued per chunk, one barrier per chunk |
| `sum_chunk` | `(G_blk or T_blk) × C_t` | `cb_gacc` (`C_t` tiles) | one `reduce()` call per chunk (Bulk) |
| `collapse_unit` | `1 × C_t` tiles | — | once per unit |
| `store_unit` | 1 stick / 1 group | — | once per unit |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap (R1 `block_wo` at Wo) | a whole-row block on wide rows (010: 513 sticks) makes `hfold_row` wait for the full `Y(h)` before the first accumulator update | `block_wo` halved (more wo-blocks; `halo_w` grows by `(kW−sW)/(sW·block_wo)`) |
| Grid-sync / occupancy (R1 split rule threshold 1.125) | tiny shapes (013, 014, 016) get one row per core where launch + per-row fixed cost dominates | fewer cores with longer runs (`rows_per_core ≥ 4`) |
| Reader issue-bound (010: C=32 → 64 B sticks, ~18k reads/core) | one data-movement RISC may be the critical path issuing NoC reads | split the row's stick reads across reader and writer RISCs (catalog `split_reader`); stateful reads (`local_copy_helpers_dataflow.hpp:75,95` `set_read_state`/`read_with_state`) for same-size sticks |
| Bank alignment (interleaved DRAM rows start on the same bank for every core) | all cores begin their row at stick 0 → same bank | stagger each core's start stick (catalog `bank_stagger`) |
| `cb_h_acc` round-trip | each accumulator update unpacks+packs the accumulator (catalog `eltwise_l1_vs_dest_accumulate`: up to 5×) | keep accumulators DEST-resident when `n_open·R ≤ DEST_AUTO_LIMIT` (disjoint windows: `n_open = 1`), or packer L1-accumulate into resident slots |
| `cb_y_rows` hand-off | `Y(h)` is packed and re-unpacked between `wsum_row` and `hfold_row` | fuse: when `n_open = 1` (disjoint H windows: 002, 005, 009, 021) the W-sum can accumulate directly onto the open accumulator |
| R2 chunk size `G_blk` | small chunks repay the accumulator reload | `G_blk` doubled |
| Ring + copy for disjoint W windows (`kW ≤ sW`) | each slab is exactly one phase run of the ring row, so the copy is pure overhead | reader places sticks straight into slab chunk positions (no ring) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| R1 RM input → ring | bf16 sticks, slot stride `S_in = 64·C_t` | reader: `TensorAccessor.get_noc_addr(page=(n·H+h)·W+w, offset=c0·2)` + `noc_async_read(C_blk·2 bytes)` to slot `phase_pos(w)` | `phase_pos(w) = (w' mod sW)·L + w' div sW`, `w' = w − w_lo`, `L = ceil(W_span/sW)`. Pad channel bytes are never written and stay zero (ring zeroed once at kernel start). |
| R1 TILE input → ring | tiles (in dtype) → compute `untilize<C_t>` → bf16 stick tile-rows in `cb_in_sticks` → reader L1→L1 stick copies into the ring | tile-row of stick `(n,h,w)`: flat `r=(n·H+h)·W+w` → `(r div 32, r mod 32)`; nhwc `((n·H+h)·ceil(W/32) + w div 32, w mod 32)` | shared deterministic schedule: a tile-row is read/untilized exactly when first needed, in increasing order, and popped by the reader once no later row of the run needs it — reader and compute compute the same sequence, so neither can wait on the other out of order |
| ring → `cb_wslabs` | bf16 flat tiles | reader: chunk `(r, kw)` = bytes `[r·2048, (r+1)·2048)` of the virtual slab `run_p[q0(kw) + j]`, `p = (kw−pL+w-offset) mod sW`; out-of-range sticks zero-filled from `cb_zero_src` | one contiguous copy + ≤ 2 zero fills per chunk |
| `cb_wslabs` → `cb_y_rows` | flat tiles, DEST width | compute `reduce<SUM, REDUCE_ROW, …, WaitAndPopPerTile, …, AccumulateViaAdd, Skip>` shape `(R, kW)` | position-wise sum; no within-tile collapse |
| `cb_y_rows` → `cb_h_acc` → `cb_out_sticks` | DEST width → bf16 | compute `eltwise_chain` (copy / add / add+[mul wscale]+MulUnary(hs)) | see Block Operation Realization |
| `cb_out_sticks` → output (RM) | bf16 sticks at stride `S_in` | writer: per stick `noc_async_write(C_blk·2 bytes)` to page `(n·Ho+ho)·Wo+wo`, offset `c0·2` | source offsets multiples of 64 ≡ 0 mod 16 ✓ |
| TILE output (refinement 1) | `cb_z` (DEST width flat rows) → writer repacks into `cb_tile_stream` pages of 32 consecutive output sticks (flat order, across rows) → compute `tilize<C_t>` → `cb_out_tiles` (out dtype: bf16/bf8/bf4, packed once) → writer | writer copies each `Z` row (contiguous `block_wo·S_y` bytes) into the stream at the running offset (split at the ring end); pushes each completed 32-stick group | global entry `[N,1,1,C]`: one group per image, sticks 1..31 zero-filled by the writer |
| R2 RM input → `cb_groups` | bf16 sticks into 32-stick groups (`C_t` tiles each) | reader: stick `k` of image `n` → group `k div 32`, slot `k mod 32`; the last group's empty slots zero-filled | no ring: sticks land in their final slot |
| R2 TILE input → `cb_in_tiles` | in dtype tiles | reader reads the image's tile-rows; rows of a tile belonging to another image (flat, straddle) or to tile padding (nhwc, `w ≥ W`) are zeroed by L1 zero-copies of the face-row byte ranges (bf16: 32 B per face row; bfp8: the 16 mantissa bytes per face row) before push | the straddle tile is read once per image it touches |
| R2 compute | DEST width | `reduce` COL AccumulateViaAdd chunks (Skip for RM groups, Collapse+MulUnary for TILE) → [RM: `tilize` → `reduce` COL Collapse + MulUnary] → `untilize<C_t>` → `cb_out_sticks` | stick 0 of the untilized tile-row is the result |
| Deferred R2_split contract | DEST-width raw partial row (`C_t` tiles) | contributor: `noc_async_write` into combiner's `cb_partials` slot `contributor_idx·C_t` + `noc_semaphore_inc`; combiner: own partial first, `noc_semaphore_wait(sem, P−1)`, `reduce` COL Skip over `P` rows | slots sized uniformly (catalog `tensix_all_reduce`: uniform `max_assigned` stride); combiner also works a share |
| Deferred sharded input | as interleaved | `TensorAccessor` over the sharded buffer (reader), zero-copy `cb_descriptor_from_sharded_tensor` for R2-TILE width-sharded | halo rows/sticks from neighbours over the NoC |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | R1: one output-row segment `(c_blk, wo_blk, n, ho)`; R2: `(n, c_blk)` |
| Grid | full `compute_with_storage_grid_size()` (runtime parameter) |
| Per-core work | contiguous unit range from `split_work_to_cores(grid, num_units, row_wise=True)`; two core groups (g1/g2 counts) handled via per-core runtime args `(unit_start, unit_count)` |
| Remainder | handled by the two-group split; tile counts are `ceil`, per image: `R = ceil(block_wo·C_t/32)`, `C_t = ceil(C_blk/32)`, TILE input tile-rows per plane `ceil(W/32)` (nhwc) or `ceil(N·H·W/32)` (flat), groups per image `ceil(H·W/32)` |
| L1 budget | `L1_CB_BUDGET` (bytes, default 768 KiB) — a module-level constant in `ttnn/ttnn/operations/gen_avg_pool2d/gen_avg_pool2d_program_descriptor.py`, read **at call time** by the host solve (never captured at import), the single source every CB size is checked against. Interleaved-L1 tensors of this op occupy L1 banks too; the default leaves room for them. |
| Regime selection | `select_regime()` above; `max_run_rows = solve_run_cap()` inside R1 (runs are cut at core boundaries and at `max_run_rows`) |

## Circular Buffers

`tile_y` = 2048 B (16-bit DEST) or 4096 B (fp32 DEST); "flat tile" = 1024 consecutive elements.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_ring_scratch` | 0 | `sW·L·S_in` (one input row) | `ring_rows` (2) | spans `wo` (W_span), `c` (C_t); streams `kh`, `n`, `ho` | raw bytes (bf16 sticks) | reader | reader (private scratch, no handshake) | R1 kernel |
| `cb_zero_src` | 1 | 2048 B | 1 | constant zero source for NoC zero-fills | raw bytes | reader | reader (private) | kernel |
| `cb_in_tiles` | 2 | input tile | `in_depth·C_t` | TILE input only; spans `c`; streams positions | input dtype | reader | compute | per tile-row |
| `cb_in_sticks` | 3 | 2048 B | `(ceil(W_span/32)+2)·C_t` | R1 TILE input only; tile-rows a row's sticks may span + lookahead | bf16 | compute | reader | per tile-row |
| `cb_wslabs` | 4 | 2048 B | `wslab_depth` (2) | streams `kw` and `wo`; live set 2 tiles | bf16 | reader | compute | per W-sum pair |
| `cb_y_rows` | 5 | `tile_y` | `y_depth·R` | spans `wo`,`c` (R); streams `kh` | DEST width | compute | compute | per input row |
| `cb_h_acc` | 6 | `tile_y` | `n_open·R + 1` | spans `wo`,`c` and the open-output set along `kh`/`ho` | DEST width | compute | compute | per output row (open→finalize) |
| `cb_wscale` | 7 | 2048 B | `R` (SEPARABLE only; else 0) | spans `wo`,`c`; constant over `ho` | bf16 | reader | compute | per wo-block |
| `cb_out_sticks` | 8 | 2048 B | `out_depth·R` (R1) / `C_t` ×2 (R2) | spans `wo`,`c` | bf16 | compute | writer | per output row |
| `cb_z` | 9 | `tile_y` | `2·R` | TILE output only | DEST width | compute | writer | per output row |
| `cb_tile_stream` | 10 | `C_t·tile_y` (32 sticks) | `stream_depth` (2) | TILE output only; 32-stick groups | DEST width | writer | compute | per group |
| `cb_out_tiles` | 11 | output tile | `stream_depth·C_t` | TILE output only | output dtype | compute | writer | per group |
| `cb_groups` | 12 | 2048 B | `group_depth·G_blk·C_t` | R2 RM; spans `c`, chunk of positions | bf16 | reader | compute | per chunk |
| `cb_gacc` | 13 | `tile_y` | `C_t` (+`C_t` slack for reload-then-push) | R2 running sum, then (same FIFO, later phase) collapsed row | DEST width | compute | compute | per unit |
| `cb_gtiles` | 14 | `tile_y` | `C_t` | R2 RM: tilized group sum | DEST width | compute | compute | per unit |

Exact CB-capacity and sharing decisions: `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_wscale_block` | `R` tiles | dataflow: `fill_l1_range` per stick run | — | `cb_wscale`, `R` | resident until the wo-block changes, then popped `R` |
| 2 | `load_input_row` (RM) | `W_span` sticks | dataflow raw NoC reads (TensorAccessor) | DRAM/L1 pages | `cb_ring_scratch` slot | — |
| 2' | `load_input_row` (TILE) | tile-rows covering the row | `untilize<C_t>` (compute) + reader copies | `cb_in_tiles`, `C_t`/tile-row, popped by untilize | `cb_in_sticks`, `C_t`/tile-row → reader pops when unneeded | — |
| 3 | `gather_wslabs` | `R·kW` chunks | dataflow raw L1→L1 NoC copies | `cb_ring_scratch` | `cb_wslabs`, 1 page per chunk | — |
| 4 | `wsum_row` | `(R, kW)` | **helper** `reduce` | `cb_wslabs`, streamed, popped per tile | `cb_y_rows`, `R` pushed per tile | `Y(h)` resident until its last open output consumed it |
| 5 | `hfold_row` | `R × n_open` | **helper** `eltwise_chain` | `cb_y_rows` (`R`, waited, indexed, popped after last use); `cb_h_acc` (front, per tile) | `cb_h_acc` (back, per tile) or `cb_out_sticks` / `cb_z` (`R`) | acc FIFO keeps ascending-`ho` order |
| 6 | `store_rows` (RM) | `Wo_blk` sticks | dataflow raw NoC writes | `cb_out_sticks`, `R` popped per row | output pages | — |
| 6' | `store_rows` (TILE) | 32-stick groups | writer repack + **helper** `tilize<C_t>` | `cb_z` → `cb_tile_stream` | `cb_out_tiles` → output tiles | — |
| 7 | `load_chunk` | `G_blk·C_t` / `T_blk·C_t` | dataflow raw reads + zero masks | DRAM/L1 | `cb_groups` / `cb_in_tiles` | — |
| 8 | `sum_chunk` | `(G_blk, C_t)` | **helper** `reduce` | `cb_groups`/`cb_in_tiles` Bulk | `cb_gacc` (`Accumulate`) | raw sum in `cb_gacc` |
| 9 | `collapse_unit` | `(1, C_t)` | **helpers** `tilize`, `reduce`, `untilize` | `cb_gacc` → `cb_gtiles` (RM) | `cb_gacc` (collapsed) → `cb_out_sticks` (32 sticks) | — |
| 10 | `store_unit` | 1 stick / group | dataflow | `cb_out_sticks` | output | — |

`hfold_row` detail (per `Y(h)`, open outputs `ho_a..ho_b` ascending; `first(ho) = max(0, ho·sH−pT)`,
`last(ho) = min(H, ho·sH−pT+kH) − 1`, outputs restricted to the current run):

| Case for output `ho` | Chain (per tile `r` of `R`) |
|----------------------|-----------------------------|
| `h == first(ho) == last(ho)` | `CopyTile(Y[r])` → [`DestReuseBinary<Mul>(wscale[r])`] → `MulUnary{hs(ho)}` → `PackTile(out)` |
| `h == first(ho) < last(ho)` | `CopyTile(Y[r])` → `PackTile(cb_h_acc back)` (appended after the existing open accumulators) |
| `first < h < last` | `BinaryFpu<Add>(cb_h_acc front, Y[r])` → `PackTile(cb_h_acc back)` (rotate) |
| `h == last(ho) > first(ho)` | `BinaryFpu<Add>(cb_h_acc front, Y[r])` → [`DestReuseBinary<Mul>(wscale[r])`] → `MulUnary{hs(ho)}` → `PackTile(out)` |

Processing order per `Y(h)`: existing open accumulators front-to-back (rotate or finalize), then
newly opened outputs — so the FIFO stays in ascending-`ho` order with no indexing into `cb_h_acc`.
`Y(h)` is waited once (`R` tiles, `WaitPolicy::Upfront`/indexed by `r`) and popped (`R`) after the
last case that uses it. Every `cb_h_acc` hand-off carries real CB credit (pack push → unpack wait),
so the in-place rotate is ordered (`l1-footprint-discipline.md` Rule 3).

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| kernel boot | raw_api | `compute_kernel_hw_startup(icb0, icb1, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60` | first statement of compute `MAIN()` | first phase's CBs | — | — |
| `wsum_row` | helper | `reduce<SUM, REDUCE_ROW, cb_wslabs, cb_wslabs(scaler unused), cb_y_rows, WaitAndPopPerTile, INPUT_AND_OUTPUT, Fast, AccumulateViaAdd, Skip>` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp:654-683`; Skip `:200`; streaming ROW-only `reduce_helpers_compute.inl:850-853`; scaler not waited without partial `reduce_helpers_compute.inl:320-337` | `ReduceInputBlockShape::of(R, kW)` | `cb_wslabs` | `cb_y_rows` | `R` (from `block_wo`, `C_t`), `kW` |
| `hfold_row` | helper | `eltwise_chain` with `CopyTile`, `BinaryFpu<BinaryFpuOp::Add>`, `DestReuseBinary<BinaryFpuOp::Mul, …, DEST_TO_SRCA>`, `MulUnary`, `PackTile` | `eltwise/api/chain.hpp:620` (chain), `:553` CopyTile, `:562` BinaryFpu, `:579` DestReuseBinary, `:587` PackTile; `eltwise/unary/scalar.hpp:32` + `scalar.inl:56` MulUnary (`mul_unary_tile`, runtime fp32 bits) | `IterationShape::tiles(R)`; `Y` input `input(cb_y_rows, WaitPolicy::Upfront?/None, PopPolicy::None, InputTileMapping::Block)`; acc `input(cb_h_acc)` per-tile; in-place output `output(cb_h_acc)` | `cb_y_rows`, `cb_h_acc`, `cb_wscale` | `cb_h_acc` / `cb_out_sticks` / `cb_z` | `R` |
| `load_input_row` (TILE) | helper | `untilize<C_t, cb_in_tiles, cb_in_sticks>` | `ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp:152-163` | `num_blocks = 1` per tile-row (InitOnly/Neither/UninitOnly across a run) | `cb_in_tiles` | `cb_in_sticks` | `C_t` |
| `store_rows` (TILE) | helper | `tilize<C_t, cb_tile_stream, cb_out_tiles>` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp:194-206` | `num_blocks` = groups ready | `cb_tile_stream` | `cb_out_tiles` | `C_t` |
| `sum_chunk` (R2 RM) | helper | `reduce<SUM, REDUCE_COL, cb_groups, cb_groups, cb_gacc, BulkWaitBulkPop, …, AccumulateViaAdd, Skip, Accumulate>` | `reduce_helpers_compute.hpp:654-683`, `Accumulate` `:427-480`; Bulk-only with Accumulate `reduce_helpers_compute.inl:843-846` | `of(G_blk, C_t)`; `Accumulate(cb_gacc, chunk_idx)`; output = `cb_gacc` on every chunk (raw sum) | `cb_groups` | `cb_gacc` | `G_blk`, `C_t` |
| `sum_chunk` (R2 TILE) | helper | same with `Collapse`; last chunk `Accumulate.last = true` and `post_reduce_op = MulUnary{inv_D}` | as above; `reduce_mean` `:793-804` is the alternative spelling | `of(T_blk, C_t)` | `cb_in_tiles` | `cb_gacc` | `T_blk`, `C_t` |
| `collapse_unit` (R2 RM) | helper | `tilize<C_t, cb_gacc, cb_gtiles>` then `reduce<SUM, REDUCE_COL, cb_gtiles, cb_gtiles, cb_gacc, BulkWaitBulkPop, …, AccumulateViaAdd, Collapse>` + `MulUnary{inv_D}` post-op | `tilize_helpers.hpp:206`, `reduce_helpers_compute.hpp:673` | `of(1, C_t)` | `cb_gacc`, `cb_gtiles` | `cb_gacc` | `C_t` |
| `collapse_unit` → stick | helper | `untilize<C_t, cb_gacc, cb_out_sticks>` | `untilize_helpers.hpp:163` | `num_blocks = 1` | `cb_gacc` | `cb_out_sticks` | `C_t` |
| `load_input_row`, `gather_wslabs`, `load_chunk`, stores | raw_api (dataflow) | `TensorAccessor::get_noc_addr`, `noc_async_read`, `noc_async_write`, barriers; `fill_l1_range`; `zero_tile`; stateful self-reads | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:165`; `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:53,101`; `local_copy_helpers_dataflow.hpp:75,95,147,158` | — | — | — | `W_span`, `R`, `G_blk` |

**Helpers considered and rejected**

| Candidate | Mismatch (file:line) | Reason |
|-----------|----------------------|--------|
| `tilize_helpers_dataflow.hpp:87` `read_sticks_for_tilize` for `load_input_row` | `:47-88` reads consecutive sticks into a CB for tilization | R1 places sticks at **phase-permuted** slots of a ring row and never tilizes the input; a contiguous-stick reader cannot express the permutation |
| `tilize_helpers_dataflow.hpp:129` `write_sticks_after_untilize` for `store_rows` | `:96-130` writes untilized tile-rows of 32 sticks | R1 RM output rows are flat stick runs of `block_wo` sticks at stride `S_in`, not 32-stick tile-rows; usable for R2's single-stick emit only if it accepts a stick count of 1 — implementer may use it there |
| `matmul_block` (`matmul_block_helpers.hpp:339-358`) for W/H passes | banded weights | regime R0_banded_mvmul rejected (above) |
| `reduce` for `hfold_row` | `reduce_helpers_compute.inl:850-853` (COL streaming rejected) and indexed COL access into a ring CB | the H-sum's addends live in a sliding window of a ring; indexed COL access would cross the ring end. The rotating accumulator FIFO needs no indexing and is expressed with `eltwise_chain` instead |
| `prepare_reduce_scaler` / `calculate_and_prepare_reduce_scaler` (`reduce_helpers_dataflow.hpp:109-127`) | — | no reduce in this design reads a scaler tile: AccumulateViaAdd without a partial mask never waits on it (`reduce_helpers_compute.inl:320-337`); every scale is the SFPU `MulUnary`. The `scaler_dfb` template slot is filled with the input CB id (unused) |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| CB base not 64-B aligned on Blackhole | DRAM→L1 stick reads need `dst % 64 == src % 64`; CB bases are only 16-B aligned by default | round `cb_ring_scratch` / `cb_groups` write pointers up to 64 at kernel start (64 B slack in the CB), assert `% 64 == 0` |
| Uninitialized pad bytes | pad channels and empty slots end up in sums and (TILE output) in tile padding | ring and `cb_groups` zeroed once at kernel start; the reader never writes pad bytes; empty slots zero-filled from `cb_zero_src` |
| Garbage beyond `block_wo·S_in` in the last flat tile | the slab's tail tile holds stale bytes; NaNs stay in their lane but reach `cb_z` | zero-fill the tail of the last chunk of every slab |
| Reader ↔ compute cross dependency (TILE input R1) | reader waits on `cb_in_sticks` produced by compute; compute waits on `cb_wslabs` produced by reader | single shared schedule: compute untilizes the tile-rows row `h` needs **before** `wsum_row(h)`; reader pushes `cb_in_tiles` for row `h` before waiting on `cb_in_sticks`; capacities ≥ one row's tile-rows + 1 |
| `Dh`/`Dw` at ceil overhang | the overhang past the padding never counts (count_include_pad=True) | `Dh = min(h1, H+pB) − h0` exactly as in the Output-size table; host unit test of `Dh/Dw` against `helpers._window_sums` counts |
| Phase-separated slab offset for negative shifts | `q0(kw) = floor((kw − pL + wo0·sW − w_lo)/sW)` can be negative at the left edge | clip the run to `[0, L_p)` and zero-fill the leading slots; use floor division on signed ints |
| Global entry nhwc TILE input tile padding | rows `w ≥ W` of a plane's last tile-row are tile padding with unspecified content | R2 TILE reader zero-masks them (same mechanism as straddle rows) |
| fp32 accumulator through FPU srcA/srcB | `cb_h_acc`/`cb_gacc` fp32 pages are read through srcA (TF32) | accepted (10-bit mantissa); `Accumulate` uses the helper's default `CopySeedPairs` reload for `cb_gacc` |
| Block-float output rounding | rule: average in DEST, pack once | intermediates (`cb_h_acc`, `cb_z`, `cb_tile_stream`, `cb_gacc`) are DEST width; only `cb_out_tiles` is block float |
| `recip_bits` on TRISC | no FPU on the RISC; float division would pull soft-float | integer-only restoring division (25 iterations) producing fp32 bits; covered by a host unit test of the same routine (port it to Python in the test) |
| Regime reachable only on some shapes | capped runs only trigger past the L1 budget (huge `kH/sH` with many rows per core) | `L1_CB_BUDGET` is one module-level constant read by `solve_run_cap()`; the acceptance test monkeypatches it small to pin the capped-run path |
| Adaptive geometry | uniform-window approximation can silently differ from torch | entry verifies every window equals torch's; else the exact refusal |

### Structural impossibilities

None beyond `feature_spec.INVALID`.
