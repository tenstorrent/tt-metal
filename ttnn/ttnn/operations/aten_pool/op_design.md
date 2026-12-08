# Operation Design: aten_pool

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (data movement inside tiles + compare-select / float32 sum on the vector unit), one program per call |
| Goal | PyTorch's pooling over the last `nd` dims of a channels-first TILE tensor (`max`, `avg`, `adaptive_avg`, `adaptive_max`, 2-D and 3-D), giving torch's values and torch's int32 flat indices, with no layout change outside the program. Phase 0: 2-D `max`, values only, bfloat16, windows inside tile-aligned planes. |
| Math | `max`: `out[p, i, j] = fold_⊕ over taps (a, b) in row-major order of x[p, i·sH − pT + a·dH, j·sW − pL + b·dW]`. `⊕` is torch's running-max rule (`MaxPoolKernel.cpp` `cpu_max_pool`): a candidate replaces the running state when `cand > cur ∨ isnan(cand)`. The initial state is `(−inf, start index)`, and taps outside the input are absent. `avg`: `out = (Σ real taps) · rcp(D(i, j))` with `D = Dh(i)·Dw(j)` or `divisor_override`. Adaptive modes use bins `[⌊i·n/o⌋, ⌈(i+1)·n/o⌉)`. |
| Separable form | `⊕` is associative (proof below), so the row-major fold over `(a, b)` equals a W fold per input row (taps `b`, in order) followed by an H fold over the row results (taps `a`, in order), and a D fold over planes in 3-D. **W is pooled first, then H, then D.** Pooling H first would return the first maximum in column-major order. |
| ⊕ associativity | Cases on `(s ⊕ t) ⊕ u = s ⊕ (t ⊕ u)`: (i) if `u` is NaN both sides give `u`; (ii) if `t` is NaN and `u` is not, both give `t`; (iii) if `s` is NaN and `t`, `u` are not, both give `s`; (iv) with no NaN, ⊕ is max with ties to the left, which is associative. |
| References | `eval/golden_tests/aten_pool/{feature_spec,helpers,test_regression}.py`; `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template,ttnn-cb-memory-fundamentals}.md`; `ttnn/cpp/ttnn/kernel_lib/` helpers (API Mapping); gen_avg_pool2d (`git show origin/ipotkonjak/gen-avg-pool2d-port:ttnn/ttnn/operations/gen_avg_pool2d/...`: `gen_avg_pool2d.py` `_out_len` :185, `_adaptive_axis` :377, `_verify_adaptive_axis` :387; `gen_avg_pool2d_program_descriptor.py` `window_divisor_axis` :187, `scale_mode_of` :196; `kernels/gen_avg_pool2d_common.hpp` `recip_bits` :161, `axis_divisor` :205; `kernels/gen_avg_pool2d_reader.cpp` `zero_tile_rows` :60); perf catalog `ttnn/ttnn/operations/examples/master.md` (entries cited in Perf lamps). |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | ttnn.Tensor | yes | bfloat16 / float32 / int32, DRAM or L1 **interleaved**, rank `nd+1` or `nd+2`, no dim of size 0; Phase 0: bfloat16, TILE | — | buffer address RT; shape and geometry CT |
| `mode` | str | yes | `"max"`, `"avg"`, `"adaptive_avg"`, `"adaptive_max"`; Phase 0: `"max"` | — | CT (kernel variant) |
| `kernel_size` | Sequence[int] | max, avg | `nd` ints ≥ 1, `nd = len(kernel_size) ∈ {2, 3}` | — | CT (`kernel_h`, `kernel_w`[, `kernel_d`]) |
| `stride` | Sequence[int] | no | `nd` ints ≥ 1; `None` or `[]` means the kernel | kernel | CT |
| `padding` | Sequence[int] | no | `nd` ints with `0 ≤ p ≤ k // 2` | zeros | CT |
| `dilation` | Sequence[int] | no | `nd` ints ≥ 1; avg: all ones | ones | CT |
| `ceil_mode` | bool | no | — | False | host only (it changes the output size) |
| `count_include_pad` | bool | no | avg only | True | CT (the divisor rule) |
| `divisor_override` | int | no | avg only: a non-zero int (negative allowed) | None | CT (its reciprocal bits) |
| `output_size` | Sequence[int] | adaptive modes | `nd` ints ≥ 1 | — | host only (the bins), then CT |
| `return_indices` | bool | no | max and adaptive_max only; Phase 0: False | False | CT (kernel variant) |
| `memory_config` | ttnn.MemoryConfig | no | interleaved, DRAM or L1 | DRAM interleaved | output buffer placement |

The geometry is canonicalized once on the host and drives the taggers, the output shape and the CT args:

| Rule | Value |
|------|-------|
| Geometry tuple (max, avg) | `(kernel, stride, padding, dilation, ceil_mode)`. Stride `None`/`[]` becomes the kernel, padding `None` becomes zeros, dilation `None` becomes ones (avg is always ones). |
| Geometry tuple (adaptive) | `(output_size,)` |
| Output size per pooled dim | `_out_size(n, k, s, p, d, ceil_mode)`, copied verbatim from the prompt, including the ceil drop `(o − 1)·s ≥ n + p → o −= 1` |
| Output shape | `x.shape[:-nd] + pooled` (torch's shape: batched or unbatched, as given) |
| Plane index `p` | x's leading dims flattened (`N·C` or `C`). In 3-D, an input plane is `(n, c, d)` and an output plane is `(n, c, od)`. |
| Tile geometry (alignment-aware) | `tensor_in_h_tiles = ceil(H/32)`, `tensor_in_w_tiles = ceil(W/32)`, `tensor_out_h_tiles = ceil(OH/32)`, `tensor_out_w_tiles = ceil(OW/32)`, **per plane** (every plane is tile-padded on its own). Input page of tile `(p, ht, wt)` = `p·tensor_in_h_tiles·tensor_in_w_tiles + ht·tensor_in_w_tiles + wt`; output pages likewise. |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N, C, *spatial)` or `(C, *spatial)`, `spatial = (H, W)` or `(D, H, W)` |
| Dtype | bfloat16 / float32 / int32 (int32 holds every torch integer dtype); Phase 0: bfloat16 |
| Layout | TILE (a ROW_MAJOR x is a support refusal on the `layout` axis) |
| Memory | interleaved, DRAM or L1 (a sharded x is a ValueError) |
| Tile padding | Holds garbage (the golden tests fill it with +inf, or 2^31 − 128 for int32). It never enters a window: rows and columns past the plane are replaced by the identity through selection (R2/R3). Phase 0 shapes have no tile padding. |

### Output

| Property | Value |
|----------|-------|
| Shape | torch's result shape (Parameters table) |
| Dtype | values in x's dtype; indices int32 (`return_indices=True`, R1) |
| Layout | TILE |
| Memory | `memory_config` (default DRAM interleaved), always new buffers |
| Tile padding | zeros in values and indices, written through selection (R2) |

## Blocking Model

The work unit is an output-tile rectangle of one plane. The block's input footprint is staged in L1 once. It then passes through four compute passes on the core that owns it. P1 transposes the footprint into row-major rows, one row per input column. P2 gathers the W taps with the unpacker's strided tilize and folds them on the SFPU. P2b transposes the W-pooled tiles back into rows, one row per input row. P3 gathers the H taps the same way, folds them, and writes the output tiles.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `plane` (x's leading dims flattened) | **independent**: every `(n, c)` plane is pooled on its own | `block_planes` | **1**. A block's live set spans the plane axis in `cb_cols_rm`, `cb_wpool_tiles` and `cb_wpool_rm` (L1 ∝ `block_planes`). The only cost a multi-plane block amortizes is the four pass inits and drains per block (≈0.3 µs per phase call, catalog `compute_block_size`). Phase 0 planes carry ≥ 4k cycles of tile work each. Lamp L3. | host constant `BLOCK_PLANES` → CT arg | each core gets a contiguous range of units (`split_work_to_cores`, `row_wise=True`) | knob-turn |
| `out_h` (output rows `i`) | **independent, overlapping footprint**: each output row's window is self-contained, but adjacent windows share input rows when `(kH−1)·dH ≥ sH`, so cutting adds halo reads | `block_out_h_tiles` | `tensor_out_h_tiles` (the whole plane), unless the L1 step or the occupancy step of Work Distribution cuts it | host solve → CT arg | a band of `block_out_h_tiles` output tile rows is part of a unit when the plane is cut | knob-turn |
| `out_w` (output columns `j`) | **independent, overlapping footprint**: same as `out_h`; a W cut re-reads whole halo tile columns | `block_out_w_tiles` | `tensor_out_w_tiles` (the whole plane), unless cut | host solve → CT arg | a chunk of `block_out_w_tiles` output tile columns is part of a unit when cut | knob-turn |
| `window_w` (taps `b < kW`) | **dependent**: an output folds all `kW` taps of a row, in order; torch's tie and NaN rules fix the order | whole window, folded inside `pool_w_block` | `kW` (all taps) | geometry CT arg `kernel_w` | never split across cores. Splitting it would need a cross-core combine (regime `window_split_combine`). | scheme-change |
| `window_h` (taps `a < kH`) | **dependent**: an output folds its `kH` W-pooled rows in order, after the W fold | whole window, folded inside `pool_h_block` | `kH` | geometry CT arg `kernel_h` | never split | scheme-change |
| `out_d` / `window_d` (3-D only) | `out_d` is **independent**: an output depth is part of the output plane index. `window_d` is **dependent**: `kD` input planes fold after H. | `out_d`: one output plane per unit; `window_d`: whole window | not present at Phase 0 (`nd = 2`) | geometry CT args (R7) | `out_d` is assigned with the plane | knob-turn (`out_d`); `window_d` is folded inside `pool_h_block` (R7) |

**Intermediate data, re-tabled:**

| Stage output | Its axes | Blocked as | Assigned to |
|--------------|----------|------------|-------------|
| `cb_cols_rm` (rows = the footprint's input columns `w`, row length = the footprint's input rows `h`) | `w` comes from `out_w`; `h` comes from `out_h` | the whole block footprint | the block's core |
| `cb_wpool_tiles` (tile `(jt, ht)`: rows = output columns `j`, columns = input rows `h`) | `out_w` × footprint `out_h` | the whole block | the block's core |
| `cb_wpool_rm` (rows = input rows `h`, row length = output columns `j`) | footprint `out_h` × `out_w` | the whole block | the block's core |
| `cb_out_tiles` | `out_h` × `out_w` | streamed by tile | the block's core |

No stage is left on a designated core. Every pass runs on the core that owns the block, and there is no collector or coordinator role.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_in_tiles` | `in_cols_in_flight` (input tile columns of `block_in_h_tiles` tiles each) | 2 | The reader fills column `c+1` while P1 transposes column `c`. One column is `block_in_h_tiles` reads under one barrier: 4 tiles for a VGG/stem plane, inside the catalog's 4–8 sweet spot (`double_buffer`). |
| `cb_out_tiles` | `out_tiles_in_flight` | 2 | The writer drains tile `t` while P3 folds tile `t+1`. |
| `cb_cols_rm`, `cb_wpool_tiles`, `cb_wpool_rm` | none: one block. This is fixed, not a knob. | 1 block | Producer and consumer are the same TRISCs running sequential passes. A second block-sized slot could never be filled ahead, so the depth buys nothing. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| The unpacker's tilize row pitch is `shift_amount`, 16 bits in 16-B units (`tt_metal/tt-llk/tt_llk_blackhole/common/inc/cunpack_common.h:64`, set in `llk_unpack_tilize.h:119`) | P2 pitch `sW·block_in_h_tiles·32·elem_bytes`; P3 pitch `sH·block_out_w_tiles·32·elem_bytes`; both must be `< 2^20` B | The host clamps `block_out_h_tiles` (which sets `block_in_h_tiles`) and `block_out_w_tiles` so that both pitches are `< 2^20` B | The pitch wraps mod 2^20, so the gathers read the wrong rows silently. |
| The gather address is CB read pointer + `tile_index·32·elem_bytes`, with `tile_index` unsigned (`llk_unpack_tilize_api.h:111`, `llk_unpack_tilize.h:215`) | the first row a tap reads must be ≥ buffer row 0 | `pre_tile_rows = ceil(max padding reach / 32)` identity tile-rows before the footprint in both RM buffers (R3; 0 in Phase 0) | The tile index underflows, so the unpacker reads far outside the CB. |
| The last gathered row must lie inside the RM buffer | buffer tile-rows ≥ `ceil((R_max + 1)/32)`, with `R_max` the largest row any valid output tile's taps read | `post_tile_rows` identity tile-rows after the footprint (R2/R3; 0 in Phase 0) | Reads into neighbouring L1. The values land in padding outputs and are masked, but they are undefined. |
| `pack_untilize_dest<block_ct_dim, full_ct_dim>` takes the RM row width as a template parameter (`tt_metal/hw/inc/api/compute/pack_untilize.h:316-329`) | RM row width in tiles: `block_in_h_tiles` for `cb_cols_rm`, `block_out_w_tiles` for `cb_wpool_rm` | Both are compile-time args at their **nominal** (max-over-blocks) value. A ragged block keeps the nominal pitch and fills fewer columns. | Does not compile, or a runtime width mismatches the pitch the gathers assume. |
| DEST slots (16-bit half-sync: 8; 32-bit half-sync: 4; `pack_untilize.h:288-292`) | live tiles per fold step | Values-only folds use 2 slots (`D0` running, `D1` candidate). The index variant (R1) uses 4 (`v_cur`, `i_cur`, `v_cand`, base index), and the candidate index is formed in SFPU registers, never in a 5th slot. | DEST overflow corrupts the neighbouring section. |
| int32 flat index (R1) | `H·W` (`·D`) < 2^31 | always true for a plane that fits in DRAM | — |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `separable_gather` | **built** (Phase 0, and the base of every refinement) | not `global_window`, and every pooled dim's windows are uniform (max/avg; adaptive dims where `o` divides `n`, or where the bins equal clipped uniform windows by `_verify_adaptive_axis`) | `block_planes` × `block_out_h_tiles` × `block_out_w_tiles` output tiles, with input footprint `block_in_h_tiles` × `block_in_w_tiles` tiles (affine in the output extents) | Minimum boundary: DRAM, each input tile once and each output tile once. Achieved exactly for whole-plane blocks. A band or chunk cut re-reads its halo tile rows or columns, which is 0 for `k = s` on aligned planes. L1 inside the core: P1 reads every footprint tile once and writes it once. P2 reads `cb_cols_rm` about `kW/sW` times. P2b moves the `1/sW`-sized W-pooled result twice. P3 reads `cb_wpool_rm` about `kH/sH` times. | Fixed cost per block: four pass inits (P1 transpose + pack_untilize; P2 tilize-unpack, datacopy, SFPU fold and Tilize pack; P2b like P1; P3 like P2), three inter-pass drains, and the CB handshakes for three block-sized buffers. Intended frequency is once per block. The regime adds halo re-reads per band or chunk cut, which a taller or wider block removes. |
| `global_window` | **built** (Refinement 8). Phase 0 and R1 can never reach it: a whole-plane window gives a 1×1 output, which is never `tile_aligned`. It exists for the global-pool perf cell, where `separable_gather` spent `kH + kW` gathers plus two transposes and four pass inits on every 1-tile plane (39.4 µs on `resnet50_global`). | Every pooled dim's window covers the whole dim (adaptive `o = 1`, or `k = n`, `p = 0`, `d = 1`: `OH = OW = 1`), **an average without indices, 2-D, and a plane of at most one tile face (`H, W ≤ 16`)**: a plane slot is face rows of one face. Max / indices, 3-D and larger planes stay on `separable_gather` / `depth_fold`. | one packed tile of `planes_per_tile = 4 · 16 / slot_rows` planes (`slot_rows` = the smallest of 4 / 8 / 16 ≥ H, at least `GW_MIN_SLOT_ROWS`; 8 planes on 7 × 7): slot `s` is face `s / (16 / slot_rows)`, face rows `(s mod (16 / slot_rows)) · slot_rows` on | DRAM: per plane one read of its H valid face rows (224 B of a 2 KiB bf16 tile on 7 × 7); each output tile written once, whole (the output's tile padding must be zeros), as a 64-B head (the value) plus a zero body from a constant L1 tile, the bodies issued before any value exists, part of them by the reader on NoC0 (`GW_READER_BODY_STRIDE`). Below the whole-tile minimum on reads; the 4 / 8 MiB of writes are the bound. | Fixed cost per block: one copy to DEST, one SFPU pass (band sums + column masks, SFPTRANSP and three lane rotations per 4 slots, scale and RNE), one pack, two CB handshakes. Per core: zeroing its rings and the body tile once. |
| `ragged_restride` | **built** (Refinement 7). | adaptive, and some pooled H / W dim whose bins are not clipped-uniform (`adaptive_axis`; a ragged depth dim needs no re-stride: a depth-fold block's section count is its output depth's bin) | as `separable_gather`; the ragged axis's footprint comes from the bins | As `separable_gather`, plus L1-local DM row copies by the writer: `o·k_max` RM rows per ragged axis per section per block (one self-aimed NoC read each, identity rows from the source buffer's post tile-row), into a **tap-major** copy: an output tile with `m` outputs owns `32·k_max` rows, tap `b` of output `q` at row `b·m + q`, so each tap is one pitch-1 gather and the tensor's last, partial tile needs only `(k_max − 1)·m + 32` rows (a bin-major copy with pitch `k_max` would need `32·k_max` for any `m`) | Same as `separable_gather`, plus one DM↔compute handshake per re-strided buffer per block. Ragged W: P1 still streams per read batch, P2 runs once per block after the copy. |
| `depth_fold` | **built** (Refinement 4). A 3-D block's `block_planes` sections are the depth taps of its output plane that lie inside x (`dD` input planes apart, absent taps dropped), run through P1/P2 for every section, then P2b, then P3's fold over the `(e, a)` tap entries (the 2-D multi-plane block's schedule, so alias group A stays legal: P2b still follows the block's last P2). P3's fold is a loop over `(buffer, row offset)` tap entries, and depth adds `kD` entries, one per input plane's `cb_wpool_rm` section. | `nd = 3` | `separable_gather`'s block for one output plane `(n, c, od)`, with P1/P2/P2b run for each of its `kD` input planes | DRAM: each of the `kD` input planes is read per output depth that uses it, a re-read factor of `kD/sD` when depth windows overlap (C3D: `k = s = 2`, so 1) | Same as `separable_gather`. The deferred knob is an output-depth ring that reuses the per-plane `cb_wpool_rm` across `od`. |
| `window_split_combine` (split the dependent window across cores) | **deferred**. Every TARGET, golden and perf case has enough planes, or windows small enough, that the independent axes fill the grid or the call is dispatch-bound. It only buys occupancy: DRAM traffic is equal to `separable_gather`. | `tensor_planes·tensor_out_h_tiles·tensor_out_w_tiles < num_cores/2` and window area ≫ 32×32 | one core's band of a single huge window | DRAM is the same as the minimum. It adds cross-core traffic: one `(value[, index])` tile pair per participating core, unicast to a combiner and folded in core order (= row-major tap order). | Fewer partials and fewer rendezvous |
| `materialized_taps` (stock tilize helper writes every tap tile to a CB, then an eltwise chain folds them) | **rejected**, superseded by the in-DEST gather-fold of `separable_gather` | — | — | L1: two extra passes per tap tile (pack, then unpack again) | — |
| `tile_face_row_gather` (DM kernels gather window rows from TILE-layout tiles as 32-B face rows) | **rejected**, a dead end. The stem needs ≈ 2000 L1 NoC transactions of 32 B per plane; at ≈ 30 ns of issue each (catalog `split_reader`) that is ≈ 60 µs per plane. The strided unpack gather does the same with no DM transactions. | — | — | request-rate-bound L1 transactions | — |
| `riscv_scalar` (pool on the RISC-Vs) | **rejected**, a dead end: ≈ 12 cycles per tap, ≈ 340k cycles per stem plane | — | — | — | — |
| `selection_matmul` (0/1 selection matrices on the FPU) | **rejected**: `inf·0 = NaN` (+inf tile padding, −inf windows), and float32 passes through 19-bit srcA/srcB | — | — | — | — |
| `h_first_separable` | **rejected**: it returns the first maximum in column-major window order. A fix would need an index-aware tie-break on every merge, in every variant. | — | — | — | — |
| `tap_reread_from_dram` (each tap's tiles read from DRAM per tap) | **rejected**, a dead end: `kH·kW` × input DRAM traffic, built instead of residency rather than on top of it | — | — | `kH·kW` × minimum | — |
| `sfpu_lane_shuffle` (custom in-DEST row/column moves with SFPTRANSP / SFPSHFT2 per geometry) | **rejected**: it would replace the gather rather than build on it. Element compaction by stride `s` needs per-stride SFPU programs; the strided unpack gather covers every `(k, s, d)` with stock unpacker addressing and meets every target on paper. | — | — | — | — |

**Regime-selection function** (host; exact):

```
def regime(mode, nd, x_shape, geometry):
    if global_window(x_shape, geometry): return "global_window"       # built at Refinement 8 (2-D avg, planes <= 16 x 16)
    if mode in ("adaptive_avg", "adaptive_max") and any(
            adaptive_axis(n, o).ragged                                  # program descriptor: not clipped-uniform
            for n, o in zip(x_shape[-2:], geometry[0][-2:])):
        return "ragged_restride"                                        # built at Refinement 7
    return "separable_gather"                                           # nd == 3 wraps it as depth_fold (Refinement 4)
```

Phase 0 builds one regime. A refinement that builds a second one adds tests pinned to each regime: the golden cases already pin them (`resnet50_global` is `global_window` once Refinement 8 builds it, `separable_gather` with `k = 7` until then; `golden_adaptive_avg` and `golden_adaptive_max` are `ragged_restride` (their H axes: 8 → 5, 7 → 4); `spp_level4` and `adaptive_max3d` are clipped-uniform, so `separable_gather` / `depth_fold`; everything else is `separable_gather`). The predicate depends only on the geometry, never on the grid.

**Refinement 7 (implemented): adaptive pools.** `adaptive_axis(n, o)` gives each pooled axis its gather geometry: `o | n` →
`k = s = n/o`; `o = 1` → `k = n, s = 1` (s only places the output tile's unused rows' gathers, next to the footprint);
bins equal to `(k = end_0, s = start_1, p = 0)` windows clipped to `[0, n)` → that uniform pool (13 → 4 is k 4 s 3,
33 → 4 is k 9 s 8, 8 → 7 is k 2 s 1); otherwise ragged (`k = k_max`, `s = 1`). adaptive_avg is `AVG_*` with the
real-element divisor (`count_include_pad = False`; ragged axes take the bin sizes per row); adaptive_max is `MAX_*` with
no START fix-up (every bin starts inside x, so an unreplaced fold state already holds the bin start, torch's index in
2-D and 3-D). A ragged W fold with indices carries the tap number; `ragged_w_index` adds `h·W + start(j)` after the last
tap. Ragged depth bins set each block's section count. Measured (p150b): `resnet50_global` 39.4 µs bf16 / 52.4 µs f32
(Refinement 8's starting point), `golden_adaptive_avg` 4.2 µs, `golden_adaptive_max` 6.1 µs, `spp_level4` (256 planes)
6.1 µs, the same planes ragged (13 → 5) 9.5 µs, `adaptive_max3d` 13.0 µs.

**Refinement 8 (implemented): regime `global_window`.** `global_window_axes` (host) gates it: every pooled window is the
whole dim, an average without indices, 2-D, `H, W ≤ 16`. Units are planes (one output tile each), spread by
`INTERLEAVE_UNITS` as before; a block is one packed tile of plane slots.
- Reader (`load_plane_slots`): zeroes its ring of `GW_IN_TILES_IN_FLIGHT` packed tiles once, then per plane one NoC read
  of its H valid face rows (from the tile's start: a ≤ 16 × 16 plane lies in face 0) into the plane's slot; the slot's
  rows past H stay 0, so the compute needs no row mask. Blocks ride the separable reader's transaction-id ring.
- Compute (`average_plane_slots`, an `eltwise_chain` of `CopyTile` → a custom DEST-only `UnaryOp` → `PackTile`): the
  SFPU sums each slot's data bands into band 0 per parity and ANDs away the columns past W (a selection: x's tile
  padding is +inf in the golden tests); per 4 slots the 8 band-0 registers (4 slots × 2 parities) go through SFPTRANSP,
  which puts slot `4g + r`'s rows in lane row `r`, are summed, and three rotate-and-add steps (1, 2, 4 lanes) give every
  lane of row `r` the slot's total; a second pass multiplies by `recip_bits(H W)` (or the override's) and rounds
  AVG_BF16 to nearest even (a pass of its own: SFPTRANSP takes all 8 LREGs, so the factor cannot stay live). Slot s's
  average lands at face 0 row s, column 0 of the values tile. All-−0 planes with no masked lane add +0 first (torch's
  sum starts at 0).
- Writer (`store_plane_outputs`): `GW_ZERO_FIRST` writes every output tile's zero body (bytes 64 .. page end) from one
  zeroed staging tile up front, `GW_READER_BODY_STRIDE` ({2 KiB: 8, 4 KiB: 3}) handing 1 in 8 / 1 in 3 of a core's
  bodies to the reader on NoC0 (NoC0 alone is a poor DRAM-write path: every body on NoC0 measured 26 / 51 µs, but a
  share relieves NoC1); then per value it stores the value at (0, 0) of a zeroed 64-B head slot (32-bit RISC store,
  fence) and writes the head. The two writes of a page touch disjoint bytes. `GW_ZERO_FIRST` off: one whole zeroed
  tile per plane from a ring of `GW_OUT_SLOTS`.
- `GW_BANK_AFFINE` (built, parked off): each core owns the planes of the DRAM bank nearest it downstream on NoC1
  (`get_optimal_dram_bank_to_logical_worker_assignment`). Measured slower (26.9 / 35.9 µs).
Measured (p150b): `resnet50_global` 39.4 → 14.2 µs bf16, 52.4 → 26.7 µs f32. Ablation: 1.35 µs sync floor, 5.0 / 5.9
µs with the writes stubbed, compute ≈ 1 µs and off the critical path; the whole-tile writes (≈ 320–330 GB/s) bind.

### Traffic ranking

The minimum boundary is DRAM: each input tile once, each output tile once.

| Rank | Candidate split | DRAM crossings (x / out) | Cross-core | Notes |
|------|-----------------|--------------------------|------------|-------|
| 1 | **Whole planes per block** (`block_out_h_tiles = tensor_out_h_tiles`, `block_out_w_tiles = tensor_out_w_tiles`) | 1 / 1 | none | the minimum |
| 2 | Planes × output-row bands | `1 + h_halo/footprint` / 1 | none | `h_halo` = input tile rows shared by two bands, ≤ `ceil(((kH−1)·dH − sH + 1)/32) + 1`. It is 0 for `k = s` on aligned planes. Stem: +1 tile row per cut, 25% of a 4-row plane. |
| 3 | Planes × output-column chunks | `1 + w_halo/footprint` / 1 | none | As rank 2, along W. The halo is always whole tile columns, so rank 3 is no cheaper than rank 2. |
| 4 | Split the window (the dependent axis) across cores and combine | 1 / 1 | one partial `(value[, index])` tile per core | Equal on DRAM; it adds a combine. It only buys occupancy. |
| 5 | Re-read the input once per tap | `kH·kW` / 1 | none | a dead end |

**Chosen:** rank 1. Ranks 2 and 3 are used only when the L1 step requires them (a plane whose footprint does not fit) or when the occupancy step does (planes fill less than half the grid; Work Distribution). Their halo bytes are accepted there as a stated trade: idle cores against extra bytes, which `blocking-model.md` §4 allows when stated. Rank 4 is the deferred `window_split_combine`. Rank 5 is rejected.

**Stall-shadow check.**
- P1 is the only stage that waits on something it does not produce: DRAM tiles from the reader. During the first block's wait, the writer, which is idle until P3's first tile, generates the constant tiles (index base tiles at R1, edge masks at R2/R3, reciprocal tiles at R4). Phase 0 has no constant tiles; from R1 on, this keeps their generation off the critical path.
- In later blocks, the reader fetches block `b+1`'s first `in_cols_in_flight` columns while compute runs P2–P3 of block `b`; lamp L1 measures a deeper prefetch.
- The fold itself cannot be reordered to fill a stall. `⊕` is associative but not commutative: ties and NaN indices depend on order. Only regrouping (W, then H, then D) is legal; reordering taps is not.

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_footprint_block(block_idx);    // reader : footprint tiles of the block, tile-column order -> cb_in_tiles
    transpose_rows_block(block_idx);    // P1     : cb_in_tiles -> cb_cols_rm   (one RM row per input column w)
    pool_w_block(block_idx);            // P2     : W taps gathered from cb_cols_rm, folded -> cb_wpool_tiles
    transpose_wpool_block(block_idx);   // P2b    : cb_wpool_tiles -> cb_wpool_rm (one RM row per input row h)
    pool_h_block(block_idx);            // P3     : H taps gathered from cb_wpool_rm, folded, finalized -> cb_out_tiles
    store_block(block_idx);             // writer : cb_out_tiles -> DRAM
}
```

| Block operation | Block shape it acts on | Resident across it | Intended fixed-cost frequency |
|-----------------|------------------------|--------------------|-------------------------------|
| `load_footprint_block` | `block_in_w_tiles` columns × `block_in_h_tiles` tiles, the footprint of the block's output rectangle (clipped to the plane) | — | one barrier and one push per input tile column (`block_in_h_tiles` reads per barrier) |
| `transpose_rows_block` | the whole footprint: `block_in_h_tiles × block_in_w_tiles` tiles, which become `block_cols_rm_tile_rows` RM tile-rows of width `block_in_h_tiles` | `cb_cols_rm`, reserved for the whole block | `transpose_init` and `pack_untilize_dest_init` once per block; one DEST acquire per tile; one push per RM tile-row (per input tile column) |
| `pool_w_block` | `block_out_w_tiles × block_in_h_tiles` W-pooled tiles; each folds `kW` gathered taps | `cb_cols_rm`, whole, read only; the fold state lives in DEST per tile | Once per block: tilize-unpack init (pitch `sW·block_in_h_tiles`), A2D datacopy init, SFPU fold init and Tilize-mode pack init. Per tile: `kW` gathers, `kW − 1` folds, one pack, one DEST acquire. |
| `transpose_wpool_block` | the same tiles, transposed, which become `block_wpool_rm_tile_rows` RM tile-rows of width `block_out_w_tiles` | `cb_wpool_rm` (aliases `cb_cols_rm`) | inits once per block; one push per RM tile-row (`block_out_w_tiles` pages) |
| `pool_h_block` | `block_out_h_tiles × block_out_w_tiles` output tiles (valid ones only); each folds `kH` gathered taps; finalize (R2+: output-padding select; R4: reciprocal and RNE) | `cb_wpool_rm`, whole, read only | inits once per block (pitch `sH·block_out_w_tiles`); per tile: `kH` gathers, `kH − 1` folds, one pack, one push |
| `store_block` | the block's output tiles | — | one write per tile; barrier per `out_tiles_in_flight` tiles |

The P2 and P3 gather (the "tap gather") is one unpacker instruction per tap tile. `llk_unpack_tilize` reads 32 rows that start at buffer row `R` and are `pitch` rows apart, at tile column `t`. It is configured as follows:
- `llk_unpack_tilize_init(cb, pitch_rows·row_tiles)` sets the row pitch once per pass.
- Per tap, `llk_unpack_tilize(cb, R·row_tiles + t)` reads the tile.
- `R` is computed per tap:
  - P2: `R = pre_rows + (j0 + 32·jt)·sW − pL + b·dW − 32·wt_first`
  - P3: `R = pre_rows + (i0 + 32·it)·sH − pT + a·dH − 32·ht_first`

Output row `q` of the tap tile is buffer row `R + q·pitch`, which is exactly tap `b` (or `a`) of output `j0 + 32·jt + q` (or `i0 + 32·it + q`).

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 overlap: `cb_in_tiles` depth (catalog `double_buffer`, `trid_double_issue`) | At 2 columns, the reader can prefetch only 2 columns of block `b+1` during P2–P3 of block `b`. Cores with ≥ 2 blocks (Inception: 2 planes per core) serialize read and compute. | `in_cols_in_flight = block_in_w_tiles` (a whole footprint in flight); costs one footprint of L1 |
| L2 grid synchronization / occupancy (catalog `width_split`: ≈ 14 ns per added core; prompt: dispatch grows from 3.3 µs on 32 cores to 5–5.6 µs on 96–110) | Whole planes when planes ≥ `num_cores/2` leave the stem's 64 planes on 64 of 110 cores. | The finest split: bands or tiles across 110 cores. For the stem that is +56% input reads, about 3 blocks per core and 3× per-block fixed cost. |
| L3 `block_planes = 1` (catalog `compute_block_size`: ≈ 320 ns fixed per phase call) | Planes of ≤ 4 input tiles (Inception 2×2, the golden 1-tile planes) pay four pass inits and drains per plane | `block_planes = 2`, and up to the L1 cap, on Inception-class shapes |
| L4 P2/P2b granularity | `cb_wpool_tiles` holds the whole block, so P2b starts only after P2 finishes | Interleave P2/P2b per RM tile-row: `cb_wpool_tiles = block_out_w_tiles` tiles, at the cost of re-inits per row |
| L5 DEST batching (catalog `compute_fusion`: 1–3%) | one tile per DEST acquire in P2/P3 | several output tiles per acquire (16-bit DEST: 4 tiles of 2 slots each) |
| L6 Reader order and bank spread (catalog `bank_stagger`, `noc_placement`) | Column-major footprint reads stride the page id by `tensor_in_w_tiles`, so consecutive reads can hit one DRAM bank | Row-major reads into a whole-footprint `cb_in_tiles` (L1 = one footprint), or a per-core bank stagger |
| L7 Trimmed reads (R2/R3; catalog `read_coalescing`, gen_avg_pool2d `zero_tile_rows`) | Padded tiles read whole. The stem's tile padding is 23% of its bytes. | Read only the valid face rows of the last tile row (faces 0/1 rows `< H%32`), one batch per tile |
| L8 SFPU scope on edge tiles (catalog `sfpu_tile_scope`: a face costs ¼ of a tile) | The fold runs on whole tiles even where only some rows or columns are valid | Restrict the fold to the valid faces of edge tiles (`VectorMode::R`) |

**Refinement 3 (implemented, measured on the stem):**
- **L1 / L6, streaming.** The reader delivers read batches of whole input tile rows (row-major, bank-friendly). The
  batch is a divisor of `block_in_h_tiles`, and `READ_BATCH_TILES = 8` gives the stem and VGG 2-row batches. When a
  batch is less than a plane's footprint, P1 and P2 run per batch as it lands. P1 writes the batch's column block of
  every `cb_cols_rm` tile-row, at an explicit address. P2 folds the batch's W-pooled tiles, waiting only for the
  tile-rows each output tile column reads. P2b and P3 stay once per block, so alias group A stays legal, and each waits
  per row. One batch is on the wire at a time (`READ_BATCHES_ON_WIRE = 1`). With every core's batches issued together,
  the first lands near the end of the read; issued alone it lands about half-way.
- **Stem results.** 11.90 → 10.52 µs and VGG 10.32 → 9.17 µs (same session, median of 3).
- **Rejected along the way, both measured.**
  - One-tile-wide `cb_cols_rm` sections per input tile row: narrow untilize packs, +1.25 µs.
  - Column-batch streaming: column reads concentrate on 4 of 8 banks, so the reads take 7.7 vs 5.7 µs.
- **L7, trimmed reads.** Built (`TRIM_PADDED_READS`) and parked off as a measured null. Every plane starts at bank 0,
  and banks 0–2 keep two full tiles per plane.
- **L2, occupancy.** The finer split loses: bands 16.3 µs, chunks 16.2 µs and 1×1 blocks 20.3 µs, against whole planes
  at 10.5 µs.

**Refinement 6 (implemented, measured on Inception's branch pool `(1,192,35,35)` k3 s1 p1 avg, 192 planes of 2 × 2
tiles on 110 cores).** AVG_BF16 19.74 → 13.88 µs, AVG_F32 27.12 → 20.40 µs (same session, Refinement 5's op as the
baseline); the max guards within noise. Levers, in the order measured:
- **Batched tap gather (avg; `AVG_TAPS_PER_PASS`, default 4 = the 32-bit DEST's slots).** A 32-bit tap unpacks straight
  to DEST, and the datacopy that hands its slot to the unpacker waits for the SFPU to go idle, so the per-tap fold
  serialized every unpack behind the previous tap's SFPU pass. A fold's taps are now gathered into D0 .. D(m − 1) and
  summed by one SFPU pass per chunk, in tap order (bit for bit the per-tap fold). 2 is the per-tap schedule. −1.0 µs.
- **SFPU row scope (avg; lamp L8).** The passes run on the sfpi rows that hold outputs: in the tensor's last output tile
  along the pooled axis only `n % 32` rows exist (Inception: 3 of 32 in half the tiles), and P3 zeroes the rest by
  selection. −1.9 µs. (The per-row edge-factor path keeps every row pair: a shorter trip count there trips the SFPI
  compiler.)
- **Interleaved unit order (`INTERLEAVE_UNITS`, Work Distribution).** With contiguous ranges, core i's first plane was
  2i, whose 4 pages start at 8i: every core's first read batch hit DRAM banks 0–3 of 8, landing at ≈ 5 µs. Core k now
  owns units k, k + N, …, so the first wave spans every bank (first batch ≈ 3.3 µs). −1.7 µs (f32 −3.9 µs); max and
  every other guard equal or faster.
- **Row-pair SFPU interleave (avg).** Each sfpi row is a serial dependency chain (loads, adds, mul, the rounding's integer
  ops, store); two rows' instructions are interleaved to fill each other's stalls. −0.5 µs.
- **Identity tile-rows once (`IDENTITY_ROWS_ONCE`).** On plans whose windows read identity rows, with several uniform
  blocks per core, alias group A is split so the identity tile-rows survive, and P1 / P2b pack them only in a core's
  first block. −0.6 µs on bfloat16 (f32 is DM-bound: no change); +16 / +32 KiB of L1.
- **Measured and kept at their defaults:** `BLOCK_PLANES` 2 or 3 (with block or per-plane steps) 15.2–18.2 µs against
  14.4 (a 2-plane block waits for both reads before P2, and the per-plane fixed cost it saves is smaller);
  `READ_BATCHES_ON_WIRE = 2`, `IN_BATCHES_IN_FLIGHT = 4`, and one input tile row per batch (row streaming: +1 µs);
  `TRIM_PADDED_READS` (+0.4 µs: the bank holding each plane's full first tile stays the busiest).
- **What binds now** (zones, a two-plane core): the first read batch lands at ≈ 3.4 µs; each plane then costs ≈ 4.9 µs of
  compute (P1 0.3–0.7, P2 1.0, P2b 1.1, P3 2.4), and the last write ≈ 0.5 µs. P3's floor is the per-tap 32-bit
  unpack-to-dest handshake plus about 13 SFPU instructions per output row pair. Ablation (bfloat16): full 14.9,
  no compute 10.1, no write 14.4, reads only 5.6, no DM 11.8, sync floor 3.4 µs.

**Refinement 9 (implemented, measured on the stem with indices `(1,64,112,112)` bf16 k3 s2 p1, `MAX_BF16_IDX`).**
29.99 → 20.64 µs (same session, Refinement 8's op as the baseline); every other index path faster, values / avg within
noise. Compute-bound before and after (ablation after: full 20.8, no DM 17.9, no compute 9.7, sync floor 2.9 µs).
- **Fused P2 fold (every index variant).** A W-pooled tile's taps are gathered first; one SFPU pass folds them with the
  state in registers (`fold_w_pass`). P2 starts a lane whose W tap 0 is left padding at its W start index, so P3's
  START fix-up covers only the rows whose H tap 0 is padding.
- **Packed index (`PACKED_INDEX`; MAX_BF16_IDX where `(D·H + 32)·W + kW·dW < 2^16`, uniform axes, `kW ≤ 4`).**
  - P2's state is one Int32 word: the bf16 value in the high half, the flat index in the low half.
  - P2b transposes, and P3 gathers, one tile per position. P3 compares value halves (`fold_h_packed_pass`).
  - `cb_wpool_idx_tiles` / `cb_wpool_idx_rm` are not allocated (stem: 188 → 116 KiB per core).
- **SFPU row scope and rolled row-pair loops** on the max index folds.
- **Rotated output order (`ROTATE_OUT_TILES`, output in DRAM).**
  - P3 and the writer visit each plane's block tiles from tile `plane·plane_pages / banks` on, cyclically
    (`out_rotation`).
  - Unrotated, the 64 stem cores wrote page `4p + q` together: 2 of 8 banks. 24.0 → 21.1 µs.
- **What binds now:** the torch-rule fold (13 SFPU instructions per tap; P2 7 µs, P3 3.2 µs), P2b's 32-bit transposes
  1.9 µs, the first read batch ≈ 2 µs, the last write ≈ 1 µs.

**Perf 1 (perf tournament round 1, implemented).** Measured on `inception_stem_pool` `(1,64,147,147)` k3 s2, bf16 with
indices. Whole op 38.5 → 26.9 µs (same session, instrumented baseline); details in changelog.md "Perf 1".
- **Permanent stage zones.** `MaybeDeviceZoneScope` (`kernel_lib/perf_instrumentation.hpp`) wraps:
  - compute: P1 / P1_wait_in / P2 / P2b / P3 / GW_compute;
  - reader: reader / reader_drain / reader_out / GW_reader;
  - writer: writer / writer_wait_first / writer_barrier / GW_writer.
- **bf16 index fold, strict `>`.**
  - On the bf16 datapath x reaches DEST through srcA, which delivers NaN as ±inf and −0 / subnormals as +0 (probed on
    device). The torch rule's NaN and ±0 branches are dead there, so MAX_BF16_IDX folds with SFPGT + predicated moves:
    5 instead of 13 SFPU instructions per tap.
  - A packed order key (value + sign-oriented index, SFPSWAP max) was measured and is not faster: 3 instructions per
    tap to build.
- **32-bit fold in raw SFPU instructions** (MAX_F32[_IDX], MAX_I32_IDX).
  - NaN keys rising in tap order make the strict `>` torch's rule.
  - The ±0 tie takes SFPOR + SFPLZ (sign masked): 11 instructions per tap.
  - A replayed row in P3; indexed P3 row scope.
  - int32 order keys held across a chunk.
  - float32 values-only taps folded a chunk per pass.
  - 3·dW ≥ 2048 keeps the SFPI rows (SFPIADD's 12-bit immediate).
- **Output drains on both NoCs** (`aten_pool_out_drain.hpp`).
  - With indices, the reader drains P3's values CB on NoC0 and the writer drains the index CB on NoC1.
  - Before reserving read batch j, the reader drains every block b with j ≥ e(b) + D, so a multi-block core cannot
    deadlock.
  - Values-only programs keep every write on the writer: the reader share measured slower there.
- **Output rotation** `rot(u) = (u / (banks/g)) % g`, `g = gcd(plane_pages, banks)`: every bank for any page count.
- **Work Distribution step C, balance** (`BALANCED_SPLIT`). When step B's blocks fill the grid, every free axis (no halo
  re-read, no identity tile-rows) is cut to one output tile per block. segnet 17.15 → 13.44 µs.
- **What binds now** (focus zones, math thread):
  - P2 9.8 µs (tap gathers and packs plus 5 SFPU instructions per tap);
  - P3 6.8 µs, 9.8 µs on cores still held back by the last writes (no_write −2.5 µs);
  - P2b 3.25 µs; P1 2.7 µs; sync floor 5.9 µs.
- **Next levers (not attempted):** fusing P2b into P2 (a lane permutation in DEST), and streaming P2b / P3 per output
  tile row so the writes leave earlier (`cb_wpool_rm` out of alias group A, about 0.7 µs per extra pass step).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → `cb_in_tiles` | x's dtype, TILE pages | reader: `TensorAccessor` + `noc_async_read_tile`. Per block, the footprint tiles `(p, ht_first..ht_last, wt)` column by column; one barrier and one push per column. | Only footprint tiles are read. A ragged block pushes the nominal `block_in_h_tiles` pages per column and reads only the valid ones. |
| `cb_in_tiles` → DEST → `cb_cols_rm` | TILE, then a transposed tile (standard face order), then RM rows | P1: `transpose_tile` (bfloat16 through srcA is exact; float32 and int32 go through unpack-to-dest + `transpose_dest`, `transpose.h:115-123`), then `pack_untilize_dest<1, block_in_h_tiles>` at column block `ht` | Row `r` of `cb_cols_rm` = input column `32·wt_first + r − pre_rows`, length `block_in_h_tiles·32` (the footprint's input rows). R2/R3: rows past `W` in the last tile column become identity rows (−inf for max, 0 for avg) through a `Where` select in DEST before the pack. The pre/post pad tile-rows are packed from identity-filled DEST tiles (`FillScalar`). |
| `cb_cols_rm` → DEST | RM rows, then a tap tile **in Blackhole tilize row order**: DEST row `2q` / `2q+1` = tile row `q`, columns 0–15 / 16–31; the Tilize-mode packer undoes it (`llk_pack.h:154-260`) | P2 tap gather (`llk_unpack_tilize`, pitch `sW`) + A2D datacopy into `D0` (first tap) or `D1` | All DEST work after a gather is elementwise, so the row order does not matter. A constant tile that must sit beside gathered taps (R1 index bases, R2 masks, R4 reciprocals) is stored in L1 as a **plain 32×32 row-major block**, and `copy_tile` (a face-order unpack) then places it in the same DEST order. |
| DEST → `cb_wpool_tiles` | TILE (W-pooled, transposed domain: rows `j`, columns `h`) | Tilize-mode pack (`llk_pack_init<PackMode::Tilize>`, as `tilize.h:61-62` does on Blackhole) | — |
| `cb_wpool_tiles` → DEST → `cb_wpool_rm` | TILE, then a transposed tile, then RM rows | P2b: `transpose_tile` + `pack_untilize_dest<1, block_out_w_tiles>` at column block `jt` | Row `r` of `cb_wpool_rm` = input row `32·ht_first + r − pre_rows`, length `block_out_w_tiles·32`. R2/R3: rows past `H` (the garbage that x's padding rows left in the last `ht` tile) become identity rows through a `Where` select before the pack. The pre/post pads are packed from identity-filled tiles. Output columns past `OW` stay garbage until P3's final select. |
| `cb_wpool_rm` → DEST | RM rows, then a tap tile (tilize row order) | P3 tap gather (pitch `sH`) + datacopy + fold | R2: the output-padding select (rows `≥ OH%32`, columns `≥ OW%32` of edge tiles → 0) happens here, before the pack. R4: × reciprocal, then RNE to bfloat16. |
| DEST → `cb_out_tiles` → DRAM | TILE, x's dtype (indices int32) | Tilize-mode pack; writer: `noc_async_write_tile` | — |

**Compile-time variants** (one program variant per path, selected on the host; adding one never changes another's code path):

| Variant | mode × indices × dtype | DEST | Fold | RM / tile CB formats | Built at |
|---------|------------------------|------|------|----------------------|----------|
| `MAX_BF16` | max, adaptive_max × values × bfloat16 | 16-bit | `BinaryMax<D0,D1,D0>` (SFPSWAP max). Exact for bfloat16 values; NaN and −0.0 cannot survive a bfloat16 pack anyway. | Float16_b everywhere | **Phase 0** |
| `MAX_BF16_IDX` | × indices × bfloat16 | 32-bit | torch-rule compare-select on raw bits, carrying an int32 index | `cb_cols_rm` Float16_b. `cb_wpool_*` values Float32. Indices are int32 **bit patterns in Float32-labelled CBs**, so value and index taps share one unpack configuration (no per-tap reconfig, catalog `compute_block_size` 110–150 ns each). Bits survive: the float32 unpack-to-dest and pack keep every bit, as measured for `ttnn.where`. | R1 |
| `MAX_F32[_IDX]` | × float32 | 32-bit | torch-rule compare-select on raw bits, values-only too (keeps −0.0, NaN of either sign wins) | Float32 | R6 |
| `MAX_I32` / `MAX_I32_IDX` | × int32 | 32-bit | `BinaryMaxInt32` (two's complement) / an integer compare-select carrying the index | Int32 | R6 |
| `AVG_BF16` | avg, adaptive_avg × bfloat16 | 32-bit | `AddBinary` float32 sums; × reciprocal tile; `Typecast` float32→bfloat16 (RNE) before the pack | `cb_cols_rm` Float16_b; `cb_wpool_*` Float32 (float32 partial sums) | R4 |
| `AVG_F32` | × float32 | 32-bit | `AddBinary`; × reciprocal | Float32 | R6 |

**Torch-rule compare-select** (R1, R6), per element:
- Replace `(v, i)` with `(v', i')` iff `v' > v` or `v'` is NaN. NaN is detected on raw bits: `(bits & 0x7FFFFFFF) > 0x7F800000` (bfloat16 is widened to float32 in DEST).
- `>` is IEEE order, evaluated on a two's-complement key of the raw bits with ±0 mapped to one key, so subnormals are compared and never flushed. Never use an SFPU float subtract or SFPSWAP: its sign-magnitude order ranks −NaN below everything and −0 below +0.
- int32 uses a signed integer `>` with no NaN.
- SFPU load and store run in INT32 mode, so the selected bits are moved unchanged.
- R3 fix-up after the last fold: `i = (v == −inf ∧ ¬isnan(v)) ? START(i, j) : i`, where `START = ih0·W + iw0`. `ih0` and `iw0` are the window start moved past the padding by whole dilation steps; a window with no input element gets the same formula. `START` is a per-program constant base tile plus a per-tile scalar, with constant correction tiles for the first output tile row and column.

**R1 index candidate** in P2 for the tap at MT element `(r, c)`: `idx = (h_lo + 32·ht + c)·W + (j0 + 32·jt + r)·sW − pL + b·dW = BASE_W[r][c] + scalar(jt, ht, b)`, where `BASE_W[r][c] = c·W + r·sW` is a per-program constant tile generated once per core by the writer. P2b carries the index tiles through `transpose_tile` exactly like the values. P3 gathers the index taps with the same row offsets as the value taps.

**Average (Refinement 5, implemented; variants `AVG_BF16` / `AVG_F32`).** The max's schedule and Refinement 2's 32-bit
datapath (float32 partial sums as raw bits in Int32-labelled `cb_wpool_*`), with these deviations from the plan above:
- **No `cb_recip`.** The divisor is separable, so each gather pass scales the axis it pools, per tile row: P2 multiplies
  the W sums (tile rows = output columns `j`) by `1/Dw(j)`, P3 the H (and depth) sums (tile rows = output rows `i`) by
  `1/(Dh(i)·Dd(od))`, or by `1/divisor_override` (P3 only). The factor is fused into the last tap's SFPU add, so the
  fold costs one pass per tap. It is a compile-time constant for windows of all `k` taps; tiles holding an edge
  window (`count_include_pad = False` next to the padding, a clipped ceil_mode overhang) take a per-row-pair path whose
  factors `recip_bits(D)` (float32's correctly rounded `1/D`, integer long division) the RISC computes. Power-of-two
  divisors stay exact (`(Σ x)·2^-a·2^-b`), as the golden exact rule requires.
- **Raw SFPI, not `AddBinary` / `MulBinary` / `Typecast`.** DEST holds raw float32 bits of Int32-labelled CBs; the
  helpers' default-mode SFPU loads follow the configured (Int32) source format. The fold loads / stores in INT32 mode and
  reinterprets, as the 32-bit max fold does. The bfloat16 rounding is the SFPU typecast's integer RNE rule, fused into
  the same pass.
- **Identity 0.** Padding, overhang and x's tile padding enter the sum as `+0.0` through the max's selections.
- **Refinement 6: one SFPU pass per gathered chunk.** A fold's taps are gathered into DEST slots `AVG_TAPS_PER_PASS` (4)
  at a time and summed by one SFPU pass (the last chunk's pass is the finish), on interleaved sfpi row pairs, and only
  on the sfpi rows holding outputs in the tensor's last output tile along the pooled axis.

**Tensix-to-Tensix contract for the deferred `window_split_combine`:**
- Each participating core folds its band of the window into a partial `(value[, index])` tile pair.
- It unicasts the pair to the combiner core's `cb_partials` and increments the combiner's semaphore (`ttnn.SemaphoreDescriptor`, `noc_semaphore_inc`).
- The combiner waits on the semaphore for its participant count, then folds the partials in core order with the same `⊕`. Core order is band order, which equals row-major tap order, so ties keep torch's first index.

**TARGET axes ↔ this design** (each value's cost class follows the axis it changes):

| TARGET axis value | Realized by | Class |
|-------------------|-------------|-------|
| `return_indices: True` | variant `*_IDX`: index CBs and the compare-select fold, same block schedule | knob-turn (variant) |
| `alignment: non_aligned` | identity rows by selection in P1/P2b, an output-padding select in P3, nominal-pitch ragged blocks | knob-turn (masks plus geometry) |
| `window: padded`, `dilated` | `pre_tile_rows` / `post_tile_rows` identity rows, tap offsets with `dH`/`dW`, the START fix-up | knob-turn |
| `mode: avg` | variant `AVG_*`: sum fold, reciprocal tiles, RNE | knob-turn (variant) |
| `mode: adaptive_*`, `window: inside` | `separable_gather` with `k = s = n/o` | knob-turn |
| `mode: adaptive_*`, `window: ragged` | `ragged_restride` for ragged H / W axes; clipped-uniform axes (the tag says ragged whenever `o ∤ n`) stay `separable_gather` | scheme addition (a DM re-stride between passes; Refinement 7) |
| global pool (`o = 1`) | `global_window` | new regime |
| `dtype: float32, int32` | variants `*_F32`, `*_I32` (unpack-to-dest, `transpose_dest`, raw-bit folds) | knob-turn (variant) |
| `nd: 3d` | `depth_fold` | scheme addition (depth taps in P3) |
| placement | TARGET has no memory-layout axis. A sharded x or `memory_config` is a ValueError (the prompt's Validation), so no shard regime exists. | — |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one block: `block_planes` planes × a band of `block_out_h_tiles` output tile rows × a chunk of `block_out_w_tiles` output tile columns. Units are ordered `(plane, band, chunk)`. |
| Grid | `device.compute_with_storage_grid_size()` (11×10 = 110 on p150b), a runtime parameter. `num_cores = min(num_units, grid cores)`. |
| Per-core work | `ttnn.split_work_to_cores(grid, num_units, row_wise=True)`: two core groups whose unit counts differ by 1. Each core's runtime args are `unit_start, num_blocks_this_core, unit_stride`; block `i` of a core is unit `unit_start + i · unit_stride`, and the kernels decode `unit → (plane, band, chunk)` from CT geometry. Refinement 6 (`INTERLEAVE_UNITS`, default): core k of N (row-wise order) owns units k, k + N, … (the same counts as the contiguous ranges), so the grid's first wave of blocks is N consecutive units, whose reads cover every DRAM bank. |
| Remainder | A ragged band or chunk (`tensor_out_h_tiles % block_out_h_tiles`, `tensor_out_w_tiles % block_out_w_tiles`) is the same block operation with a shorter runtime extent. CB push and wait counts stay nominal. |
| Footprint | Valid output rows `[i0, i1)`, `i1 = min(i0 + 32·block_out_h_tiles, OH)`. Input rows `[max(i0·sH − pT, 0), min((i1−1)·sH − pT + (kH−1)·dH, H−1)]`. Tiles `ht_first..ht_last` by floor division. `block_in_h_tiles` = the max over all blocks of `ht_last − ht_first + 1`, computed on the host. Columns likewise. All tile counts use `ceil` per plane. |
| Extent selection (host, in order; the single source of `block_out_h_tiles`, `block_out_w_tiles`) | **A, traffic:** start from whole planes (`block_out_h_tiles = tensor_out_h_tiles`, `block_out_w_tiles = tensor_out_w_tiles`). **B, L1:** while the ledger total `L1(block_out_h_tiles, block_out_w_tiles)` exceeds `L1_CB_BUDGET`, or a pitch cap is violated, cut bands first (reduce `block_out_h_tiles`); at `block_out_h_tiles = 1`, cut chunks (reduce `block_out_w_tiles`). **C, occupancy:** if `planes·bands·chunks < num_cores/2`, take the coarsest `(block_out_h_tiles, block_out_w_tiles)` ≤ the B result for which `planes·⌈tensor_out_h_tiles/block_out_h_tiles⌉·⌈tensor_out_w_tiles/block_out_w_tiles⌉ ≤ num_cores`, preferring band cuts over chunk cuts, so the grid holds about one block per core. **C, balance (Perf 1, `BALANCED_SPLIT`):** else, if `planes·bands·chunks ≥ num_cores`, cut every free axis to one output tile per block: bands first, chunks once bands are one tile row. A cut is free when the blocks' footprints add up to the whole axis (no halo) and the axis reads no identity tile-rows. Halo / padded cuts measured +10 to +100%, and cuts between half the grid and the grid measured mixed (−7% to +7%), so both keep B's extents. `L1_CB_BUDGET` is a host constant (Phase 0: 1 MiB). |
| Phase 0 outcomes | VGG `(1,64,128,128)` k2: 64 whole-plane blocks on 64 cores. `k3s3_96` `(2,16,96,96)`: 32 blocks of one output tile. `unbatched_k2x4` `(32,64,128)`: 32 blocks. A `(1,1,1024,1024)` k2 plane: C gives bands of 1 tile row × chunks of 3 tile columns, 96 blocks. `(1,1,64,8192)` k2: C gives 64 chunks of 2 tile columns. |
| Regime selection | one built regime at Phase 0 (`separable_gather`); the predicate in Regimes depends on the geometry only |

## Circular Buffers

Tile bytes `tb` = `ttnn.tile_size(dtype)` of the CB's format. RM CBs use tile-sized pages that hold row-major data (`tb` bytes = 32 rows of a 32-datum-wide strip), the same convention `pack_untilize_dest` and the tilize unpacker use.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_in_tiles` | 0 | `tb(x)` | `in_cols_in_flight · block_in_h_tiles` | spans `out_h` (one footprint column); streams `out_w`, `plane` | x's dtype (Phase 0 Float16_b) | reader | compute (P1) | P1, plus the reader's prefetch during P2–P3 of the previous block |
| `cb_cols_rm` | 1 (alias group A, shares memory with `cb_wpool_rm`) | `tb(cols)` | `block_planes · block_cols_rm_tile_rows · block_in_h_tiles`, where `block_cols_rm_tile_rows = pre_tile_rows + block_in_w_tiles + post_tile_rows` | spans `out_w` (rows) and `out_h` (row length) of the footprint, and `plane` (`block_planes`) | x's dtype | compute (P1 pack) | compute (P2 unpack) | P1 → P2 |
| `cb_wpool_tiles` | 2 | `tb(wpool)` | `block_planes · block_out_w_tiles · block_in_h_tiles` | spans `out_w`, the `out_h` footprint and `plane` | Phase 0 Float16_b (Float32 in `*_IDX` and `AVG_*`) | compute (P2 pack) | compute (P2b unpack) | P2 → P2b |
| `cb_wpool_rm` | 3 (alias group A) | `tb(wpool)` | `block_planes · block_wpool_rm_tile_rows · block_out_w_tiles`, where `block_wpool_rm_tile_rows = pre_tile_rows + block_in_h_tiles + post_tile_rows` | spans the `out_h` footprint (rows), `out_w` (row length) and `plane` | as `cb_wpool_tiles` | compute (P2b pack) | compute (P3 unpack) | P2b → P3 |
| `cb_out_tiles` | 4 | `tb(x)` | `out_tiles_in_flight` | streams every axis | x's dtype | compute (P3 pack) | writer | P3 → store |

Alias group A is one `CBDescriptor` with two format descriptors, except on Refinement 6's `identity_rows_once` plans
(`IDENTITY_ROWS_ONCE`: identity rows read, several uniform blocks per core, both buffers fit `L1_CB_BUDGET` apart), where
`cb_cols_rm` and `cb_wpool_rm` get their own allocations so their identity tile-rows, packed in a core's first block,
survive the later blocks. Aliased, its `total_size` is `max(pages(cb_cols_rm)·tb(cols), pages(cb_wpool_rm)·tb(wpool))`. The two lifetimes are disjoint, P1–P2 against P2b–P3. They are ordered by the data dependency through the same TRISCs: P2b's first pack needs P2b's first unpack, which the unpack thread issues only after P2's last gather; the next block's P1 pack is ordered against P3 the same way. Follow the lockstep discipline of `ttnn-cb-memory-fundamentals.md` §Aliased Buffers.

**Ring closure** (`ttnn-cb-memory-fundamentals.md` §CB Ring-Wrap Invariant):
- Each member of alias group A has fifo size = the group's `total_size`. Each member therefore pushes and pops exactly `total_size / page_size` pages per block: its block pages, plus unused tail pages when it is the smaller member. `total_size` is rounded up to a multiple of both members' page sizes (AVG_BF16 pairs 2 KiB and 4 KiB pages).
- `cb_wpool_tiles` pushes its nominal `block_planes·block_out_w_tiles·block_in_h_tiles` pages per block even when a ragged block computes fewer. The invalid tiles are pushed unwritten, and P2b pops them unread.
- `cb_in_tiles` pushes `block_in_h_tiles` pages per column, which is half its capacity, so any column count closes the ring. `cb_out_tiles` pushes one page into two, which closes for the same reason.
- Every pointer returns to the CB base at each block boundary, so gather offsets measured from the read pointer are block-invariant.

CBs added by later refinements (rows in `l1_ledger.md`; none is allocated at Phase 0):

| Semantic Name | Index | Page Size | Num Pages | Format | Producer | Consumer | Added at |
|---------------|-------|-----------|-----------|--------|----------|----------|----------|
| `cb_wpool_idx_tiles` | 5 | `tb(Float32)` | as `cb_wpool_tiles` | Float32 (int32 bits) | compute | compute | R1 |
| `cb_wpool_idx_rm` | 6 (its own allocation: it is live together with `cb_wpool_rm` in P2b–P3, and an alias shares a base address, so it cannot join group A) | `tb(Float32)` | as `cb_wpool_rm` | Float32 (int32 bits) | compute | compute | R1 |
| `cb_out_idx_tiles` | 7 | `tb(Int32)` | `out_tiles_in_flight` | Int32 | compute | writer | R1 |
| `cb_index_base` | 8 | `tb(Int32)` | 1 (`BASE_W`) + 1 (`BASE_START`) + ≤ 2 (edge corrections) | Int32, as a plain 32×32 row-major block | writer (once) | compute | R1 / R3 |
| `cb_edge_masks` | 9 | `tb(x)` | ≤ 4: P1 row mask at `W%32` and P2b row mask at `H%32`, both in **tile (face) order** because they sit beside `transpose_tile` output; the P3 output-padding masks (rows `≥ OH%32`, columns `≥ OW%32`, and their corner) as **plain 32×32 row-major blocks** because they sit beside gathered taps | x's dtype | writer (once) | compute | R2 |
| `cb_recip` | 10 | `tb(Float32)` | ≤ 9 (one per distinct row-class × column-class of this core's output tiles) | Float32, plain 32×32 row-major block | writer (once) | compute | R4 |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_footprint_block` | `block_in_w_tiles` columns × `block_in_h_tiles` | dataflow API (`TensorAccessor`) | DRAM x | `cb_in_tiles`, `block_in_h_tiles` per push | — |
| 2 | `transpose_rows_block` | footprint `block_in_h_tiles × block_in_w_tiles` | custom block op: `transpose_tile` + `pack_untilize_dest` | `cb_in_tiles`, wait and pop `block_in_h_tiles` per column | `cb_cols_rm`, reserve the whole block, push per RM tile-row (`block_in_h_tiles` pages) | `cb_cols_rm` holds the whole block (nominal pages pushed) |
| 3 | `pool_w_block` | `block_out_w_tiles × block_in_h_tiles` tiles, `kW` taps each | custom block op: tap gather (raw `llk_unpack_tilize`) + A2D datacopy + the `BinaryMax` chain element's `init`/`exec` + Tilize-mode pack | `cb_cols_rm`, wait for the whole block, read in place by gathers, pop the whole block at the end | `cb_wpool_tiles`, one tile per push | `cb_cols_rm` popped; its memory is reused by `cb_wpool_rm` |
| 4 | `transpose_wpool_block` | the same tiles | custom block op, as #2 | `cb_wpool_tiles`, pop per tile | `cb_wpool_rm`, push per RM tile-row (`block_out_w_tiles` pages) | `cb_wpool_rm` holds the whole block |
| 5 | `pool_h_block` | valid output tiles of the block, `kH` taps each | custom block op, as #3 (+ finalize at R2/R4) | `cb_wpool_rm`, wait for the whole block, pop at the end | `cb_out_tiles`, one per push | — |
| 6 | `store_block` | the block's output tiles | dataflow API | `cb_out_tiles` | DRAM out | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| all compute | raw_api | `compute_kernel_hw_startup` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_in_tiles, cb_cols_rm)` | — | — | — |
| `load_footprint_block` | raw_api | `noc_async_read_tile`, `TensorAccessor` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1278`; `tech_reports/tensor_accessor/tensor_accessor.md` | page `p·tensor_in_h_tiles·tensor_in_w_tiles + ht·tensor_in_w_tiles + wt` | DRAM | `cb_in_tiles` | reads per barrier = `block_in_h_tiles` |
| `transpose_rows_block` | raw_api | `transpose_init`, `transpose_tile` | `tt_metal/hw/inc/api/compute/transpose.h:39`, `:109` | `(cb_in_tiles, ht, 0)` | `cb_in_tiles` | DEST | — |
| `transpose_rows_block` | raw_api | `pack_untilize_dest_init`, `pack_untilize_dest`, `pack_untilize_uninit` | `pack_untilize.h:135`, `:325`, `:361` | `<block_ct_dim = 1, full_ct_dim = block_in_h_tiles>(cb_cols_rm, 1, ht)` | DEST | `cb_cols_rm` | `full_ct_dim` = `block_in_h_tiles` |
| `pool_w_block`, `pool_h_block` (tap gather) | raw_api | `llk_unpack_tilize_init`, `llk_unpack_tilize` | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_tilize_api.h:66`, `:111` | init `(cb, pitch·row_tiles)`; per tap `(cb, R·row_tiles + t)` | `cb_cols_rm` / `cb_wpool_rm` | srcA | `row_tiles` = `block_in_h_tiles` (P2) / `block_out_w_tiles` (P3) |
| tap gather, math side | raw_api | `llk_math_eltwise_unary_datacopy_init<A2D, fp32, NONE, false, PackMode::Tilize>`, `llk_math_eltwise_unary_datacopy<A2D>` | as used by `tilize_init` / `tilize_block`: `tt_metal/hw/inc/api/compute/tilize.h:51-60`, `:171-172` | DEST slot `D0` for tap 0, `D1` for the rest | srcA | DEST | — |
| fold (`MAX_BF16`) | helper | `BinaryMax<Dst::D0, Dst::D1, Dst::D0>` (`init()`, `exec`) → `binary_max_tile` | `ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/minmax.hpp:16`, `sfpu.inl:75`; `tt_metal/hw/inc/api/compute/binary_max_min.h:126`, `:145` | — | DEST | DEST | — |
| fold (`AVG_*`, R4) | helper | `AddBinary<D0, D1, D0>`; `MulBinary` with a reciprocal tile; `Typecast<Float32, Float16_b>` | `eltwise/binary/sfpu/sfpu.inl:38`, `:56`; `eltwise/unary/misc.hpp:47` | — | DEST | DEST | — |
| fold (`*_IDX`, `MAX_F32`, R1/R6) | raw_api | custom SFPU compare-select (raw-bit key, INT32 load/store) | — | — | DEST | DEST | — |
| output-padding / identity select (R2/R3) | helper | `Where<DF, Cond, A, B, Out>` → `where_tile` (keeps every bit) | `eltwise/unary/special.hpp:39`; `tt_metal/hw/inc/api/compute/eltwise_unary/where.h:39`, `:70` | mask from `cb_edge_masks` | DEST | DEST | — |
| P2/P3 pack | raw_api | `llk_pack_init<PackMode::Tilize>` + `pack_tile` | `tilize.h:61-62`; `tt_metal/hw/inc/api/compute/pack.h:87` | — | DEST | `cb_wpool_tiles` / `cb_out_tiles` | — |
| `transpose_wpool_block` | raw_api | as `transpose_rows_block` | `transpose.h:109`, `pack_untilize.h:325` | `<1, block_out_w_tiles>(cb_wpool_rm, 1, jt)` | `cb_wpool_tiles` | `cb_wpool_rm` | `full_ct_dim` = `block_out_w_tiles` |
| `store_block` | raw_api | `noc_async_write_tile` | `dataflow_api.h:1503` | output page | `cb_out_tiles` | DRAM | — |

**Helpers considered and rejected** (one entry per `raw_api` block operation):

| Block operation | Candidate helper | Mismatch (file:line) | Reason |
|-----------------|------------------|----------------------|--------|
| tap gather (`pool_w_block`, `pool_h_block`) | `compute_kernel_lib::tilize<block_width_tiles, in, out>` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp:119-124, 186-197` | Its single `block_width_tiles` is both the row pitch and the tile count, and it always starts at the CB front. Taps need pitch `s·row_tiles`, a start row `R` that is not a multiple of 32 (`k > s`, padding, dilation), and the tile left in DEST for an SFPU fold, not packed to a CB. Phase 0's `k = 33, s = 1` and `k = 1, s = 2` cells are in SUPPORTED. |
| tap gather | compute API `tilize_block(icb, block, ocb, input_tile_index)` | `tt_metal/hw/inc/api/compute/tilize.h:160-181`; `llk_unpack_tilize_api.h:133-142` | `input_tile_index` is remapped to whole 32-row tile rows (`block·(block_c_tiles·32) + offset`), so there is no arbitrary row start. It also packs every tile to `ocb` from DEST slot 0, so no fold in DEST is possible. |
| tap gather + fold | `eltwise_chain` with `CopyTile` | `ttnn/cpp/ttnn/kernel_lib/eltwise/core/chain.inl:1091` (`copy_tile(Cb, in_idx, …)`) | `CopyTile` unpacks tiles in face order from a CB. It cannot issue a strided tilize unpack. The fold still uses the chain's DEST-only `BinaryMax` / `AddBinary` / `Where` elements. |
| `transpose_rows_block`, `transpose_wpool_block` | `compute_kernel_lib::untilize<block_width_tiles, in, out>` | `ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp:84-91, 145-154` | It untilizes the input tiles as they are, a tile-row at a time, with no transpose stage. Using it would need a separate transpose pass: one extra pack and unpack of every footprint tile. |
| P2/P3 pack | `PackTile<output(cb)>` (chain) | `eltwise/api/chain.hpp:587-591` | It packs with the default pack MOP. After a Blackhole tilize unpack, DEST holds the tile in tilize row order, and only the `PackMode::Tilize` packer (`tilize.h:61-62`, `llk_pack.h:154-260`) restores face order. |
| `*_IDX` / float32 fold | `BinaryMax` / `binary_max_tile` | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary_max_min.h:27-59` (SFPSWAP) | SFPSWAP's sign-magnitude order makes −NaN lose and −0 < +0, it carries no index, and its DEFAULT store flushes denormals. Torch needs any NaN to win, the last NaN's index, the first of ±0, and every float32 bit. |
| `*_IDX` fold | `max_reduce_with_indices` | `tt_metal/hw/inc/api/compute/compute_kernel_api.h:838-865` | It reduces down columns of one tile (≤ 9 rows), and its ties depend on sign and tree order. It is not torch's first-index, last-NaN rule, and it takes no int32 values. |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| P2 fold | `BinaryMax(D0, D1)` | DEST `D0` (running tap fold from `cb_cols_rm`): All | DEST `D1` (tap tile from `cb_cols_rm`): All | none |
| P3 fold | `BinaryMax(D0, D1)` | DEST `D0` (from `cb_wpool_rm`): All | DEST `D1` (from `cb_wpool_rm`): All | none |
| P3 finalize (R4) | `MulBinary(D0, recip)` | DEST `D0`: All | `cb_recip` tile (plain row-major block → tilize row order): All | none (per-element reciprocal tile) |
| P3 finalize (R2) | `Where(mask, D0, zero)` | `cb_edge_masks` tile: All | DEST `D0`: All | none |

## Reduce Direction Verification

| Logical Dim | Tile ReduceDim | Output Valid Region | BroadcastDim | ReduceInputBlockShape | EltwiseShape |
|-------------|----------------|--------------------|--------------|-----------------------|--------------|
| W (`window_w`) | none: a windowed fold across **tile rows** of the transposed domain (P2), tap rows from `cb_cols_rm` at pitch `sW` | all 32 rows (output columns `j`) × the footprint's `h` columns | none | n/a (no reduce helper) | one tile per fold step |
| H (`window_h`) | none: a windowed fold across **tile rows** of `cb_wpool_rm` (P3), pitch `sH` | the full output tile | none | n/a | one tile per fold step |
| D (`window_d`, R7) | none: a fold across whole planes (P3 tap entries per input plane) | the full output tile | none | n/a | one tile per fold step |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Blackhole tilize row order | After `llk_unpack_tilize`, DEST holds tile row `q` in rows `2q` and `2q+1` (`llk_pack.h:154-260`). A face-order op on a gathered tile is wrong: a `transpose_dest`, a `pack_untilize_dest`, a default pack, or a mask stored in face order. | P2 and P3 do only elementwise work, then pack through the Tilize-mode packer. The transpose happens in P2b from a properly packed tile. Constant tiles are plain 32×32 row-major blocks loaded with `copy_tile`. Verify the int32 / float32 unpack-to-dest tilize path lands in the same order before R1/R6. |
| Fold order and ties | Torch's index is the first maximum in **row-major** window order, and the last NaN | W fold first, then H, then D, always merging in increasing tap order with a strict `>`. Never fold H first; never reorder taps (`⊕` is not commutative). |
| SFPSWAP max on float32 / indices | `binary_max_tile` drops −NaN, ranks −0 below +0 and flushes denormals | `BinaryMax` only in `MAX_BF16` (values-only bfloat16). Every float32 or index variant uses the raw-bit compare-select. |
| Gather address math | `tile_index` is unsigned and the pitch register is 16 bits | Pre/post identity tile-rows keep every tap's row inside the buffer. The host clamps the pitches (Mechanism caps). Phase 0 cells reach `k = 33, s = 1` (33 taps, start rows up to 32) and `k < s` (`k = 1, s = 2`): the acceptance test pins both. |
| Nominal vs. runtime extents | `pack_untilize_dest`'s `full_ct_dim` and the gather pitches are compile-time | Every RM pitch uses the nominal `block_in_h_tiles` / `block_out_w_tiles`. Ragged blocks fill fewer rows or columns, keep push counts nominal, and gather only valid output tiles. |
| Alias group A ordering | `cb_cols_rm` and `cb_wpool_rm` share bytes with independent credit counters | The ordering comes from the same-TRISC data dependency (§Circular Buffers). P2 pops `cb_cols_rm` only after its last gather; P2b reserves `cb_wpool_rm` after that pop. |
| Pass init interplay | P1/P2b (transpose unpack, untilize pack) and P2/P3 (tilize unpack, Tilize pack, SFPU) reprogram the same unpacker, math and packer state | Re-init each pass once per block, in the documented init/uninit pairs (`tilize_uninit` / `pack_untilize_uninit` before switching). Check the Blackhole DEST-remap state `pack_untilize_dest_init` expects (`untilize_helpers.hpp` `RemapMode`) when following an SFPU pass. |
| Large planes | "Per-core L1 stays bounded for any shape": a 1024×1024 plane is 2 MiB | Work Distribution step B cuts bands and then chunks against `L1_CB_BUDGET`; every CB is a function of the block extents. The acceptance test runs 1024×1024, 64×8192 and 4096×64 planes. |
| Output tile padding (R2) | Garbage gathered past the plane or from the +inf x padding leaks into padding outputs; a window with no input element is −inf even in padding columns | The final `Where` select zeroes rows `≥ OH%32` and columns `≥ OW%32` of edge output tiles, for values and indices. Select, never multiply (`inf·0` is NaN). |
| bfloat16 averages (R4) | The float32 DEST pack rounds ties away from zero | Apply `Typecast<Float32, Float16_b>` (RNE on the SFPU) before the pack, then pack the bfloat16-exact value. |
| Ring closure of block-sized CBs | Alias-group members share one `total_size`, and ragged blocks compute fewer tiles. A push sum that misses the fifo size walks the pointer past `fifo_limit`. That corrupts neighbouring L1 silently, and only on a core's second block. | Nominal push and pop counts that sum to each CB's fifo size per block (§Circular Buffers, Ring closure). Multi-block cores (the 1024² and 64×8192 acceptance cases) exercise it. |
| Program cache | A second identical call must hit the cache | Geometry, block knobs and variant are CT args; buffer addresses and the per-core unit range are RT args. |

## Validation and registry contract

| Check (in order) | Raised |
|------------------|--------|
| `mode` not one of the four; x not a `ttnn.Tensor`; x's dtype not bfloat16 / float32 / int32; x or `memory_config` sharded; max/avg without `kernel_size` or with `output_size`; `kernel_size`, `stride`, `padding`, `dilation` not `nd` ints with `nd = len(kernel_size) ∈ {2, 3}` (stride `None`/`[]` = kernel); kernel or stride < 1; padding < 0 or > `k // 2`; dilation < 1; an output size < 1; avg with dilation ≠ ones, `divisor_override == 0` or `return_indices`; adaptive without `output_size`, or with kernel, stride, padding, dilation or `divisor_override`; `output_size` not `nd` ints ≥ 1; `adaptive_avg` with `return_indices`; avg / adaptive on an int32 x; x's rank not `nd+1` or `nd+2`; a dim of size 0 | `ValueError` (never `NotImplementedError`) |
| Tag the call: `mode`, `return_indices`, `dtype = x.dtype`, `layout = x.layout`, then `INPUT_TAGGERS` (`nd`, `window`, `alignment`, the prompt's code verbatim) over `inputs = (x_shape, canonical geometry)` | — |
| A cell outside SUPPORTED, then EXCLUSIONS (a ROW_MAJOR x refuses on `layout`) | `UnsupportedAxisValue` / `ExcludedCell` from `ttnn.operations._op_contract` |

Phase 0 support (the SUPPORTED block itself is the implementer's): `mode: max`, `return_indices: False`, `dtype: bfloat16`, `layout: TILE`, `nd: 2d`, `window: inside`, `alignment: tile_aligned`. Every inside, tile-aligned 2-D geometry is in that rectangle, including `k ≠ s` (for example `k = 33, s = 1` on 64 → 32; `k = 1, s = 2` on 64 → 32).

**Structural impossibilities:** none beyond `feature_spec.py`'s INVALID. Tag combinations no call can make (avg ∧ dilated; adaptive ∧ padded/dilated; max/avg ∧ ragged) never arise.

## Catalog entries informing the knobs

| Entry (`ttnn/ttnn/operations/examples/…`) | Finding | Knob it set |
|-------------------------------------------|---------|-------------|
| `double_buffer` (README 96-108) | 4–8 tiles per barrier plus double buffering is the sweet spot; no gain once DRAM-bound | `cb_in_tiles`: one tile column per barrier, `in_cols_in_flight = 2` |
| `noc_placement` (README 34-46) | `split_work_to_cores` defaults to a column of cores, which is the trap | `row_wise=True` |
| `width_split` (report 25-49) | ≈ 14 ns of fixed cost per added core; size the grid to the work | Work Distribution step C stops at about one block per core; lamp L2 |
| `split_reader` (README 62-79) | ≈ 30 ns of issue cost per small read | rejects `tile_face_row_gather` |
| `read_coalescing` (report 58-73) | coalescing is legal only within contiguous bytes | lamp L7: trimmed reads within a tile page |
| `compute_block_size` (README 89-116) | ≈ 320 ns fixed per phase call; 110–150 ns per data-format reconfig | inits once per pass per block; lamp L3; R1's single unpack format for value and index taps |
| `compute_fusion` (microbench 9-22) | DEST batching gives 1–3% | lamp L5 (one tile per acquire by default) |
| `sfpu_tile_scope` (report 12-21) | SFPU cost scales with the faces touched | lamp L8 |
| `bank_stagger` (README 41-81) | staggered starting bank: 1.01–1.07× on interleaved sources | lamp L6 |
