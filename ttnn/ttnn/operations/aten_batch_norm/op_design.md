# Operation Design: aten_batch_norm

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (per-channel parameter derivation + streaming elementwise affine; training adds per-channel reductions) |
| Goal | ATen `native_batch_norm` on device tensors in ONE device program per call: `(out, save_mean, save_invstd)` with torch's values and the saves of torch's CUDA kernel; running stats updated in place in train. Phase 0 = ResNet-50 inference (eval, bf16, channels outer) at DRAM speed. |
| Math (eval) | `scale[c] = weight[c] * rsqrt(running_var[c] + eps)`, `shift[c] = bias[c] - running_mean[c] * scale[c]` (float32, once per channel per core); `out[i] = select(valid(i), x[i] * scale[c(i)] + shift[c(i)], 0)` rounded once to x's dtype; `save_mean = float32(running_mean)`, `save_invstd = rsqrt(running_var + eps)` |
| Math (train, R2/R3) | `mean[c] = Σ x / n`, `var[c] = Σ (x - mean)^2 / n` over the n logical elements of channel c (padding excluded by selection), then the eval formula with `(mean, var)`; `running_mean ← (1-m)·rm + m·mean`, `running_var ← (1-m)·rv + m·var·n/(n-1)` in place (train only); saves = `(mean, rsqrt(var + eps))` |
| References | `eval/golden_tests/aten_batch_norm/{feature_spec.py,helpers.py,test_golden.py,test_regression.py}`; `.claude/references/{blocking-model.md,l1-footprint-discipline.md,ttnn-cb-memory-fundamentals.md,noc-alignment-in-tt-metal.md}`; helper library `ttnn/cpp/ttnn/kernel_lib/` (file:line in API Mapping); stock `ttnn/cpp/ttnn/operations/normalization/batch_norm/device/kernels/compute/batch_norm_sfpu_kernel.cpp:58-64` (the `x + eps → rsqrt` SFPU chain; copy into this op's `kernels/` and adapt, as the task permits); perf catalog `ttnn/ttnn/operations/examples/master.md` (entries cited per knob below) |

### Files the implementer creates

| Path | Holds |
|------|-------|
| `ttnn/ttnn/operations/aten_batch_norm/__init__.py` | exports `aten_batch_norm`, `validate`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` |
| `ttnn/ttnn/operations/aten_batch_norm/aten_batch_norm.py` | registry declarations (verbatim taggers from the task), `validate()`, entry point, output allocation, `ttnn.generic_op` dispatch |
| `ttnn/ttnn/operations/aten_batch_norm/aten_batch_norm_program_descriptor.py` | **all host knobs as module-level constants read at call time** (`BLOCK_TILES_MAX`, `MIN_BLOCKS_PER_CORE`, `X_CB_DEPTH`, `OUT_CB_DEPTH`, `MIN_TILES_PER_CORE`, `MAX_CORES`, `TABLE_TILES_MAX`, `READ_VALID_ROWS`; R2 adds `TRAIN_RESIDENT_TILES_MAX`), host derivations, `create_program_descriptor(...)`. The acceptance test monkeypatches these names (regime-pinned tests) — they are part of the contract. |
| `ttnn/ttnn/operations/aten_batch_norm/kernels/channel_window.hpp` | the ONE shared definition of the channel-window rule, slot layout, tile-class and valid-read-run geometry (included by reader, compute and writer so all three agree on every push/wait count) |
| `ttnn/ttnn/operations/aten_batch_norm/kernels/reader_bn.cpp`, `compute_bn_eval_outer.cpp`, `writer_bn.cpp` | Phase 0 kernels (later regimes add their own compute/reader variants, selected at compile time) |

Host model: `ttnn.ProgramDescriptor` + `ttnn.generic_op` (`.claude/references/generic_op_template/`). The semantic CB names below are the CB names in the descriptor.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| x | ttnn.Tensor | yes | float32 / bfloat16, TILE, DRAM/L1 interleaved, rank ≥ 2, no zero dim | — | buffer address RT; shape → CT |
| weight | ttnn.Tensor \| None | no | (C,), TILE, float32/bfloat16, interleaved | None (= 1) | presence CT (affine), address RT |
| bias | ttnn.Tensor \| None | no | as weight | None (= 0) | presence CT, address RT |
| running_mean | ttnn.Tensor \| None | eval: yes | as weight; both-or-neither with running_var | None | presence → mode CT, address RT |
| running_var | ttnn.Tensor \| None | eval: yes | as running_mean | None | as running_mean |
| training | bool | yes | — | — | → mode (CT variant) |
| momentum | float | yes | any finite (train uses it) | — | RT (fp32 bits; R2) |
| eps | float | yes | > 0 | — | **RT** (fp32 bits) from Phase 0: another eps hits the program cache |
| memory_config | ttnn.MemoryConfig \| None | no | interleaved only (sharded → ValueError) | DRAM interleaved | placement of out, save_mean, save_invstd |

Derived host quantities (single source each, all in `aten_batch_norm_program_descriptor.py`):

| Symbol | Definition (rank ≥ 4, channel_dim outer) |
|--------|------------------------------------------|
| `N, C, H, W` | `x.shape[0], x.shape[1], x.shape[-2], x.shape[-1]` |
| `D` | `prod(x.shape[2:-2])` (1 for rank 4) |
| `tensor_ht_tiles, tensor_wt_tiles` | `ceil(H/32)`, `ceil(W/32)` (per image; TILE pads each (H, W) plane independently) |
| `plane_tiles` | `D · tensor_ht_tiles · tensor_wt_tiles` |
| `total_tiles` | `N · C · plane_tiles` (== `x.buffer_num_pages()`) |
| `h_valid_last, w_valid_last` | `H - 32·(tensor_ht_tiles-1)`, `W - 32·(tensor_wt_tiles-1)` (1..32) |
| `has_row_pad, has_col_pad` | `h_valid_last < 32`, `w_valid_last < 32` |
| `param_tiles` | `ceil(C/32)` (pages of every (C,) tensor and of each save) |
| `slot_bytes` | `max(ttnn.get_dram_alignment(), 16 · param_elem_bytes)` (64 on Blackhole for both dtypes) |
| `slot_elems` | `slot_bytes / param_elem_bytes` (32 bf16, 16 fp32 on Blackhole) |
| `channels_per_stage_tile` | `16 · param_tile_bytes / slot_bytes` (512 bf16, 1024 fp32) |
| `window_channels_max` | `TABLE_TILES_MAX · channels_per_stage_tile` (2048 bf16 / 4096 fp32 at Phase 0) |
| `window_param_tiles_max` | `window_channels_max / 32` |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | x: rank ≥ 2, dim 1 = C (Phase 0: rank ≥ 4, `channel_dim = outer`); parameters (C,) each |
| Dtype | x float32 / bfloat16 (Phase 0: bfloat16); parameters one shared dtype: x's, or float32 with a bfloat16 x (Phase 0: bfloat16) |
| Layout | TILE (x and parameters). A (C,) tensor is padded as one row of a 2-D tensor: channel c is element `c % 32` of row 0 of page `c / 32` (face 0 for `c % 32 < 16`, face 1 above) |
| Memory | interleaved (DRAM or L1). Sharded x or sharded memory_config → ValueError |
| Padding contents | x's, weight's, bias's tile padding = garbage (golden: NaN); running stats' padding = garbage (golden: 2^20). Never enters a statistic; never multiplied into an output (select, not multiply) |

### Output

| Property | Value |
|----------|-------|
| Shape | out: x.shape; save_mean, save_invstd: (C,) |
| Dtype | out: x.dtype; saves: float32 |
| Layout | TILE |
| Memory | `memory_config` (interleaved) or DRAM interleaved; three NEW buffers (`ttnn.allocate_tensor_on_device`, positional args), never aliasing an input |
| Padding | zeros in the tile padding of all three (out: by mask select in compute; saves: rows 1-31 and channels ≥ C zeroed by the writer) |
| In place (train only) | running_mean / running_var buffers passed in, values for channels < C only; their padding left as is (or zeroed) |

## Blocking Model

The first design section; everything below realizes it. Semantics: `.claude/references/blocking-model.md`.

### Axes

Phase 0 (eval, channel_dim outer). x's pages are row-major over `(n, c, d, ht, wt)`; every tile holds exactly one channel `c = (t / plane_tiles) % C`. In eval no axis is reduced, so every tensor axis is independent, and the five tensor axes fold into ONE flattened tile axis `t` (they are treated identically and are contiguous in page order — `blocking-model.md` §1). The parameter axis (C) is the reuse-shared operand axis; the padding mask class and the save window are their own axes because buffers span them.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `t` — flattened x tile `((n·C + c)·D + d)·Ht·Wt + ht·Wt + wt` | independent (eval: each output tile depends on its own input tile and its channel's two scalars only) | `block_tiles` | `max(1, min(BLOCK_TILES_MAX=16, ceil(max_core_tiles / MIN_BLOCKS_PER_CORE=4)))`: 16 on every ResNet b16 shape, 4-5 on batch-1 shapes | host `aten_batch_norm_program_descriptor.py` → CT arg `block_tiles` (CB sizes and loop trips derived from it) | contiguous runs of `core_tiles` tiles over `num_cores` cores (`split_work_to_cores(..., row_wise=True)`), tile-granular, ±1 tile balance | knob-turn (block_tiles, depths, MAX_CORES) |
| `n` (batch) | independent in eval (no cross-sample term); **dependent in train** (statistics sum over n) | folded into `t` (not blocked separately) | — | — | via `t` | train: scheme-change (R2: channel ownership; split-combine for small C) |
| `c` (channel, dim 1) | independent for x; selects the parameter row | folded into `t` for x; for parameters see `C-window` | — | — | via `t`: each core touches the channels of its run | — |
| `d` (dims between C and H, rank ≥ 5) | independent (eval), dependent (train) | folded into `t` | — | — | via `t` | as `n` |
| `ht, wt` (tile rows / cols of a plane) | independent (eval), dependent (train); the last tile row/col carries padding | folded into `t` | — | — | via `t` (a plane may be split across two cores: harmless, both windows include its channel) | as `n` |
| `C-window` — parameter channels resident on a core | **reuse-shared** (weight, bias, running stats do not vary along n, d, ht, wt — the split axis — so every core needing channel c re-reads row 0 of c's parameter page) | `TABLE_TILES_MAX` (staging tiles per parameter; window = `window_channels_max` channels) | 4 (2048 bf16 / 4096 fp32 channels: one window covers every ResNet run) | host constant → CT arg `table_tiles` | each core builds the windows its run needs (rule in `channel_window.hpp`, below); no sharing between cores | broadcast = deferred regime `eval_outer_param_mcast` |
| `k` — padding mask class of a tile (0 interior, 1 last-col, 2 last-row, 3 corner) | independent; a function of `(ht, wt)` only | 3 resident mask tiles | 3 (exactly the classes present are built) | CT flags `has_row_pad`, `has_col_pad`, `h_valid_last`, `w_valid_last` | every core holds all classes | — |
| `s` — save window (save tiles owned by a core) | independent (save tile `j` depends on channels `32j..32j+31` only) | `save_window_param_tiles = min(save_count, window_param_tiles_max)` | ≤ 1 save tile per core when `param_tiles ≤ num_cores` (all ResNet shapes) | host → RT `save_lo`, `save_count` | save tiles split over the first `min(num_cores, param_tiles)` cores (`split_work_to_cores` over `param_tiles`) | — |
| within-tile rows / cols (`h % 32`, `w % 32`) | independent; carry the padding | not split: a tile is the indivisible unit (whole-tile compute, whole-tile writes) | 32 × 32 | — | — | — |

**Why `block_tiles` is not the whole per-core assignment (the coarsest that fits L1).** A per-core run is 148-298 tiles at ResNet b16; one block per core would serialize read → compute → write with no overlap (the overlap lamp, `blocking-model.md` §4). The catalog's `double_buffer` measured that a block of 4-8 reads per barrier with a 2-block CB already reaches the single-core NoC limit and that larger blocks only spend L1; 16 tiles per block (32 KB bf16) is 4× the bytes one core must keep in flight for its DRAM share, and `MIN_BLOCKS_PER_CORE = 4` keeps ≥ 4 blocks (fill/drain ≤ 1/4 of the run) on small runs. This is a stated, measured reason (perf lamp L1 below), not a collapsed knob.

Train / rowcol axis characters (deferred regimes, carried here so their structure is fixed now): in `train`/`train_no_stats` with channel_dim outer, `n, d, ht, wt` become **dependent** (the statistics span them) and `c` stays independent → the R2 work unit is a channel (all N planes, at stride `C·plane_tiles`). For channel_dim `last` (N, C): channel = tile column, dependent axis = tile rows (N); for `second_last` (N, C, L): channel = tile row, dependent axes = L and N.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_x_tiles` | `X_CB_DEPTH` (blocks) | 2 | reader fills block b+1 while compute consumes block b; absorbs the per-core prologue (param rows + table build) without stalling DRAM reads |
| `cb_out_tiles` | `OUT_CB_DEPTH` (blocks) | 2 | compute packs block b+1 while the writer drains block b (one write barrier per block) |
| `cb_param_rows` | 1 window | 1 | one window's staging; the next window's rows are pushed after compute has consumed the previous (lazy push rule, deadlock-free) |
| `cb_channel_scale`, `cb_channel_shift` | 1 window | 1 | the resident table of the current window; rebuilt in place at a window change |
| `cb_pad_masks` | constant | 1 (3 pages) | read-only for the whole program |
| `cb_save_mean_values`, `cb_save_invstd_values` | 1 save window | 1 | compute → writer hand-off of one save window |
| `cb_save_tiles` | writer scratch | 1 (2 pages) | one save_mean + one save_invstd tile assembled at a time |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Blackhole DRAM read alignment (64 B: `(local % 64) == (noc % 64)`, `noc-alignment-in-tt-metal.md` §1) | landing offset of every parameter row-0 read; start offset of every partial x read | parameter rows land in `slot_bytes`-aligned slots (slot `2j` ← face-0 row 0 of page j, slot `2j+1` ← face-1 row 0); partial x reads start only at face boundaries (0, `face_bytes`, `2·face_bytes`, `3·face_bytes`, all ≡ 0 mod 64) | silent data corruption (watcher stops the device; release runs read shifted bytes) |
| `read_tile_value(cb, tile_index, element_offset)` reads one uint32 inside ONE page of the CB front (`cb_api.h:202`) | table element index `e(c)` | split as `tile = e / 1024`, `offset = e % 1024` (fp32 pages hold 1024 uint32s); tile ∈ [0, table_tiles) in each of `cb_channel_scale` / `cb_channel_shift` | reads a neighbouring channel's or a stale value: wrong scale/shift, no error |
| Table capacity | channels per window | windows of ≤ `window_channels_max` channels; a run spanning more rebuilds the table (window rule) | an index past the staged slots reads garbage scalars |
| Save window capacity | save tiles per save window | `ceil(save_count / window_param_tiles_max)` save windows per owner, each ≤ `window_param_tiles_max` | slots past the staging CB |
| DEST capacity (fp32 DEST, half-sync: `DEST_AUTO_LIMIT` = 4, `dest_helpers.hpp:103`) | slots live in one chain | affine: D0 data + D1 mask; table chain: D0..D2; `Mask` requires the mask at data slot + 1 (`misc.inl:102-105`) | compile-time static_assert in the chain; a wrong slot masks the wrong tile |
| CB ring-wrap (`ttnn-cb-memory-fundamentals.md` "CB Ring-Wrap Invariant") | multi-page push quanta | `cb_param_rows`, `cb_channel_scale`, `cb_channel_shift`, `cb_save_mean_values`, `cb_save_invstd_values` always push their nominal page count (all `table_tiles` pages per parameter, even when fewer slots are staged); `cb_x_tiles` / `cb_out_tiles` push `block_tiles` per block — only the FINAL ragged block uses its actual count (legal because it is terminal on those CBs) | pointer walks past `fifo_limit` into neighbouring L1 (silent corruption) |
| Save-tile ownership (a TILE page written by more than one core would overlap) | writers per save page | exactly one owner core per save page (Phase 0 eval); R2's group writers own whole pages, other cores never touch them | partial pages from two cores race; padding not zero |
| In-place running-stat writes (R2) | write granularity | 16-channel face-row chunks (32 B bf16 / 64 B fp32, DRAM write alignment 16 B); each chunk written by exactly one core with lanes ≥ C restored to their read value or zeroed | other cores' channels or the padding overwritten |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum (boundary: DRAM; minimum = every valid x byte read once, every out tile written once, parameters and saves once) | What a bigger block buys |
|--------|--------|-----------|-------|-------------------------------------------------------------------------------|--------------------------|
| `eval_outer_stream` | **built** (Phase 0) | `mode == "eval" and channel_dim == "outer"` (rank ≥ 4) | `block_tiles` consecutive flattened x tiles; channel window of ≤ `TABLE_TILES_MAX` staging tiles per parameter; 3 resident mask tiles | x: valid bytes read once (whole 2 KB tiles for interior tiles; valid face rows only for edge tiles when `READ_VALID_ROWS`: 224 B of a 7×7 tile); out: written once, whole tiles (structural: the padding must be written as zeros); parameters: row-0 chunks (2 × 32 B per page per parameter) per core per window, ≈ 0.3 % of x's bytes; saves: written once. No cross-core traffic. | per block: one read barrier + one push (reader), one write barrier + one pop (writer), one compute-chain setup (intended; at most one per (channel, class) run, see lamp L4); per window: the parameter prologue (2·pages·params small reads + one table chain over `table_tiles` tiles) — a larger window removes rebuilds on cores whose run wraps or spans many channels |
| `eval_outer_param_mcast` | **built** (R6; realization notes below) — the deferral premise ("≈ 0.3 % of the DRAM bytes") was wrong for small runs: the bytes are few but every core reads the SAME pages, so at batch 1 with few channels the requests serialize on one or two DRAM banks (measured parameter barrier 5.7 us of a 16.4 us call at (1, 64, 112, 112) on 64 cores) | `mode == "eval" and channel_dim == "outer" and num_cores > 1 and ceil(2 · param_tiles / slots_per_stage_tile) ≤ PARAM_MCAST_TABLE_TILES_MAX (1) and max core_tiles ≤ PARAM_MCAST_MAX_CORE_TILES (48)` | as `eval_outer_stream`; the channel window is the whole table on every core (`table_tiles` = its staging tiles, so the parameter staging areas are contiguous) | parameters cross DRAM once per call (the injector's rows) instead of once per core; + one NoC multicast of `P · table_tiles` staging pages and its data-ready flag | as `eval_outer_stream`; no window rebuild ever (one window per core) |
| `eval_outer_per_tile_params` | **rejected**: stock ttnn.batch_norm's scheme — 4 parameter tiles read and element-0-broadcast per (n, c) run, rsqrt per run; superseded by `eval_outer_stream`'s per-core channel table | — | one plane | parameters cross DRAM once per plane per core: 8 KB per plane, 4× x's bytes at 7×7 (32768 planes at (16, 2048, 7, 7)) | — |
| `eval_outer_plane_split` | **rejected**: whole-plane core assignment; superseded by the tile-granular split of `eval_outer_stream` (±1 tile vs ±`plane_tiles` balance: 16 tiles = 11 % at 112×112), which needs no extra mechanism because a plane split across two cores only puts its channel in both windows | — | whole planes | same bytes | — |
| `eval_rowcol` | **built** (R4; realization notes below) | `mode == "eval" and channel_dim in ("last", "second_last")` | runs of `block_tiles` x tiles; per 32-channel block one scale and one shift operand tile, row-0 layout (`last`: Row broadcast down the rows) or column-0 layout (`second_last`: Col broadcast), assembled by the writer-side scatter already built for the save tiles (slot table → row 0 / column 0 of a zeroed tile) and handed to compute through a CB | x once, out once, parameters row-0 per window (unchanged); + operand-tile scatter in L1 (no DRAM) | per block as above; operand tiles reused across all tile rows (`last`) / tile columns (`second_last`) of the block |
| `train_outer_resident` | **built** (R2; realization notes below the regime-selection function) | `mode != "eval" and channel_dim == "outer" and N · plane_tiles ≤ TRAIN_RESIDENT_TILES_MAX` | one channel: its N runs of `plane_tiles` tiles (stride `C · plane_tiles` pages), resident in L1 for stats + normalize | minimum: x once, out once; + per-channel values gathered to the 32-channel group writer (C × ≤ 16 B NoC) + running-stat rows read and written in place | per channel: one stats pass pair + one normalize pass from L1; a channel per block means one table/window build per channel |
| `train_outer_stream` | **built** (R2) | `mode != "eval" and channel_dim == "outer" and N · plane_tiles > TRAIN_RESIDENT_TILES_MAX` | channel streamed in blocks of `block_tiles`: stats pass (Welford/Chan or per-lane sums with a shift) then normalize pass | x read twice (one crossing above minimum, structural for a channel larger than the residency budget unless `train_split_combine` splits it) | per block barriers as in eval; fewer stats-merge steps |
| `train_split_combine` | **built** (R5; realization notes below) | `mode != "eval" and channel_dim == "outer" and C < K and unit_tiles · x_page_bytes ≤ TRAIN_SPLIT_RESIDENT_BYTES` (`K = min(grid, C · channel_tiles / TRAIN_SPLIT_MIN_TILES)`; tested first) | a unit of the channel-major tile axis per core (slices of ≤ 2 channels when `C < K`), resident | x once + 16-B slice records to each channel's root + 16-B (scale, shift) records back | one combine round trip per channel; the root derives on one SFPU vector |
| `train_rowcol` | **built** (R4; realization notes below) | `mode != "eval" and channel_dim in ("last", "second_last")` | (N, C): one 32-channel column block × all tile rows; (N, C, L): one 32-channel row block × all (n, lt) tiles | x once when resident (else twice) | as `train_outer_*` |

**Regime-selection function** (exact; host; compile-time variant per call — no per-tile runtime branch between regimes):

```python
def select_regime(mode, channel_dim, N, plane_tiles, C, num_cores):
    if channel_dim == "outer":
        if mode == "eval":
            return "eval_outer_stream"
        K = min(num_cores, C * N * plane_tiles // TRAIN_SPLIT_MIN_TILES)
        if TRAIN_SPLIT_COMBINE and C < K and ceil(C * N * plane_tiles / K) * x_page_bytes <= TRAIN_SPLIT_RESIDENT_BYTES:
            return "train_split_combine"  # (R5)
        return "train_outer_resident" if N * plane_tiles <= TRAIN_RESIDENT_TILES_MAX else "train_outer_stream"
    return "eval_rowcol" if mode == "eval" else "train_rowcol"
```

**R2 realization (train_outer_resident / train_outer_stream, as built).** Kernels
`aten_batch_norm_train_{reader,compute,writer}.cpp` (a separate compile-time variant: the work unit is a channel, the
statistics a reduction, and the stream regime reads x twice — the eval kernels stay untouched), sharing the channel
window rule, slot layout, read runs and masks with eval through `channel_window.hpp` / `bn_dataflow.hpp` /
`bn_compute.hpp`. Work split: whole channels per core, `num_cores = min(grid, C)`, contiguous channel ranges.
Blocks: `block_tiles` divides `channel_tiles` (every push full) and is a whole number of (H, W) tile grids when one
grid fits `BLOCK_TILES_MAX` (`train_block`); compute then walks a block as per-class strided grids (one chain per
class grid of all the block's images, `bn::walk_block`), else in tile-order runs. Statistics: per-lane fp32 partials
by packer L1 accumulation (`S1 = Σ select(x − a)`, `S2 = Σ select(x − a)²`), `reduce_mean` (AccumulateViaAdd,
SCALAR: fp32 copy_tile seed + SFPU within-tile sum) for `S/n`, then `mean = a + S1/n`, `var = max(S2/n − (S1/n)², 0)`;
resident: a first pass of `S1` only (a = 0) then a centered pass (a = that mean); stream: one pass shifted by a sample
of the channel. Gather: each owner computes its channel's final record `{mean, invstd, rm + m(mean − rm),
rv + m(var·n/(n−1) − rv)}` itself (the parameters are read by value from its staged rows) and NoC-writes the 16-B
record into slot `c % 32` of its group writer's `cb_stat_gather` page, then increments that core's arrival semaphore;
the group writer (owner of channel `32g`) waits for all records only after its own channels, then writes the save pages
whole and the running-stat face-row chunks — no compute on the group writer (the design's "table chain on the group
writer" moved to the owners: the same values, no second compute pass and no group-sized CB on the writer core).

**R5 realization (training, channels outer).** (1) Statistics: one fused SFPU pass per tile, `bn::ShiftedMoments`
(`d = select(x − a)`, `d²`, positional select, class per tile; `cb_pad_masks` and the class-grid walk are gone from
training), shift `a` = a sample of the channel, so the pass runs as the resident tiles arrive (`TRAIN_CENTERED_PASS`
keeps R2's centered second pass as a knob). (2) Normalize: R3's `AffineSelect`, one chain per block, out pushed per
tile. (3) Derive: `bn::ChannelDerive`, the channel's mean, var, invstd (the LLK rsqrt body), scale, shift and running
updates on ONE SFPU vector in one chain (the six values as one packed tile, words `derive_word(k)`), instead of three
full-tile chains. (4) `train_split_combine`: `UnitSplit` cuts the channel-major tile axis into `K` units at tile
granularity; a core's slices `(c, i_lo, i_count)` are read once into a unit-sized x ring (ragged slice blocks, the
reader lands blocks by its own tile position, compute pushes out per tile, the writer addresses the out ring by its
own position). Every slice of channel `c` shifts by the same sample (element 0 of tile `(c mod N, c, c mod
plane_tiles)` — fixed per channel, spread over the DRAM banks), so the slices' `S1/n, S2/n` add exactly; each slice's
writer NoC-writes the 16-B record into the root's `cb_moments_inbox` slot (+ `SEM_MOMENTS`), the root's writer waits
for all its slices, adds them (fp32) into `cb_moments_sum`, its compute derives the channel, and its writer returns
`{scale, shift}` into every slice core's `cb_scalars_inbox` (+ `SEM_SCALARS`) before sending the group record; a
slice core's writer copies its slices' scalars into `cb_part_scalars` for the normalize. Every core sends all its
slice records before it waits on anything remote and every root returns scalars before waiting for its own:
deadlock-free. The group gather is R2's with ownership = roots; the group writer stores its pages as soon as its
records are in (polled between out blocks). (5) Whole-channel regimes: parameter rows under their own transaction id,
pushed after the window's first channel's first pass (two windows in `cb_param_rows`; compute opens a window at its
first derive); knobs `TRAIN_READ_DEPTH` (x blocks in flight), `TRAIN_READ_GROUPS` (staggered start),
`TRAIN_SPREAD_CORES` — measured neutral, defaults off.

**R4 realization (eval_rowcol / train_rowcol, as built).** The outer kernels' structure with the channel axis
replaced by the 32-channel block (a tile column of (N, C), a tile row of (N, C, L); block `b` = parameter page `b` =
save page `b`), selected by a compile-time `layout` (`bn::LAYOUT_*`). Host view (`derive_geometry`): units = `Ct`
blocks; second_last: `N` images × `Ct` planes of `Lt` tiles (pages as outer); last: one image, the plane = a block's
whole tile column of `Nt` tiles, walked column-major (page `l · Ct + b`, `bn::x_page` in all readers / writers) so a
core's run stays on few blocks. Per-channel quantities are vector tiles (row 0 for last, column 0 for second_last):
the reader stages each block's parameter page as such a vector (2 row-0 reads; second_last moves the row into column 0
in place), the unchanged elementwise table chain computes the vectors, `bn::ReplicateVec` (fp32 SFPU broadcast,
`ckernel_sfpu_binary_bcast`: ROW via SFPTRANSP, COL via lane mask + rotate-add) replicates scale / shift over a tile
into resident operand CBs, and `bn::AffineSelectTiles` does `x · scale + shift` + the positional padding select from
three DEST tiles (bn_sfpu_affine.hpp). The COL broadcast isolates column 0 by multiplying with a 0/1 lane mask, so the
source is first cleared to column 0 (NaN in other columns would spread). eval: the outer window rule over blocks
(`open_block_window`, `ROWCOL_TABLE_TILES_MAX` = 8 blocks), one chain per run of one block's tiles, a mid-block window
change first runs the earlier tiles; `ROWCOL_MIN_TILES_PER_CORE` = 1. train: whole blocks per core (`num_cores =
min(grid, Ct)`), one block per pass; shift = the block's first tile's row 0 / column 0 replicated (a sample of each
channel, one stats pass in both residency regimes), per-lane partials by packer L1 accumulation with `bn::SelectValid`
before accumulating, `reduce_mean` REDUCE_COL (last) / REDUCE_ROW (second_last), one call per partial page (one call
over both pages left the second uncollapsed), vector chains for mean / var / scale / shift / running updates; the
writer reads each block's 32 records from the vector tiles and writes save and running-stat pages itself (no gather).

**R3 realization (eval_outer_stream affine_block, as built — lamp L4 (c), positional).** The affine is ONE
`eltwise_chain` per block: `CopyTile(x) → bn::AffineSelect → PackTile`, where `AffineSelect` (custom chain element,
`kernels/bn_sfpu_affine.hpp`) is one fused SFPU pass per tile: `x · scale + shift` as one fp32 MAD and the padding
select **positional** (no mask operand) — each face is specialized at compile time from the tile's class and
`(h_valid_last, w_valid_last)` into full (MAD per vector), empty (store 0.0, x never read) or partial (MAD, then
predicated 0.0 on lanes past the valid rows / columns via `vConstTileId`: lane `l = 8r + j` of vector `d` is face row
`4·(d/2) + r`, column `2j + d%2`). The block is walked first (windows opened and tables built at their first tile, the
per-tile scalars read once per channel change and the class recorded into a `block_tiles`-entry array), then the
chain runs over the block with every init emitted once (CopyTile + one SFPU element + PackTile is hoist-safe; the Phase
0 chain re-initialized per tile because two CopyTile types and two SFPU types were non-uniform). `cb_pad_masks` and the
reader's mask build are gone from eval (training keeps them: its statistics select before accumulating). Writer: flush
per block + one final barrier (`WRITE_FLUSH_PER_BLOCK`, lamp L6; measured neutral).

**R6 realization (eval_outer_param_mcast, as built — lamp L5).** The grid's first core (the injector, the multicast's
fixed sender) reads row 0 of every parameter page into its `cb_param_rows` slot layout (the same `load_param_rows`
reads, every page), takes one read barrier and multicasts the `P · table_tiles` staged pages to the same L1 address on
every other core of the run (`ttnn.Mcast` with `McastExplicitFixedSenderConfig([first core])`, NoC0, no handshake;
`dataflow_kernel_lib::McastArgs` decoded from the named args `param_mcast_ct_offset` / `param_mcast_rt_offset`, absent
channel otherwise). It does this before its own save windows, so the rows leave within ~1.5 us of kernel start. A
receiver issues its first x block's reads, then at its window open (the run's first tile) reserves `cb_param_rows` and
waits for the data-ready flag; everything downstream is `eval_outer_stream`'s (the compute and reader open the window
with `planes_remaining = C`, i.e. the full table). No handshake is needed because `cb_param_rows` is untouched on every
core until its window opens: the save windows stage running_mean / running_var in their own CB (`cb_save_rows`, slot 5,
appended last to the CB list). Gated to short runs: on runs of ≥ 74 tiles per core the synchronized start measured
4-7 % slower than the staggered start the DRAM hot spot gives (see the knob comment). Measured (1, 64, 112, 112)
16.8 → 12.8 us together with `MIN_TILES_PER_CORE` 16 → 6 (64 → 110 cores; with per-core rows 110 cores measured
19.4 us — the prologue grew with the core count).

**Perf 1 realization (no regime change; changelog.md "Perf 1").** (1) Channels-outer training statistics: raw LLK
`stats_range` folds each tile's 32 SFPU vectors into one S1 / S2 vector in LREGs, the accumulators DEST-resident across
the range, one SFPTRANSP + SFPSHFT2 lane sum (`bn_stats_lreg.hpp`; ShiftedMoments, the packer-accumulated partials and
reduce_mean are gone). Whole-channel blocks: the largest divisor of `channel_tiles` up to `BLOCK_TILES_MAX` unless a core
owns a single channel (then `train_block`). (2) Eval channel table and save values: one fused element over only the
staged vectors (`bn_table_scoped.hpp`, bit-identical); the multicast regimes put the save pages on the last cores.
(3) `eval_rowcol` with more than one core and `Ct <= ROWCOL_TABLE_TILES_MAX`: the parameter rows are read once by the
grid's first core into `cb_param_landing` (slot 24) and multicast; receivers wait before their first x read and copy
their window's rows into `cb_param_rows` (compute and window rule unchanged). (4) BatchNorm1d compute: the sample
replicated in place, raw DEST-resident stats with group pre-addition, ONE derive chain to the operand tiles and one
record page (`bn_vec_fused.hpp`), raw normalize with the operand tiles resident in both DEST halves
(`bn_rowcol_sfpu.hpp`); train_rowcol lands a block's parameter vectors after its first x block; eval_rowcol derives
its operand tiles straight from the staged vectors (no table pages).

Within `eval_outer_stream` the channel-window path is data-dependent on the core split (one window, wrap → two windows, `C > window_channels_max` → streaming windows, run covering ≥ C planes → full table). Each path is pinned by a test that forces it with the module knobs (`TABLE_TILES_MAX`, `MAX_CORES`, `BLOCK_TILES_MAX`), so no path depends on the device's grid (acceptance test `test_regime_pinned`).

### The channel-window rule (single definition, `kernels/channel_window.hpp`)

A core's run covers planes `p_first = tile_start / plane_tiles` .. `p_last = (tile_start + core_tiles - 1) / plane_tiles`; plane p has channel `p % C`. Walking the run, at every plane p whose channel `c` is not inside the current window:

```text
planes_remaining = p_last - p + 1
if planes_remaining >= C and C <= window_channels_max:  window = [0, C-1]                 # full table, never rebuilt again
else:  window = [c, min(C-1, c + planes_remaining - 1, 32*(c/32) + window_channels_max - 1)]
pt_lo = window.lo / 32, pt_count = window.hi / 32 - pt_lo + 1                               # whole parameter pages
slot(c) = (c - 32*pt_lo) / 16 ;  e(c) = slot(c) * slot_elems + c % 16                    # element index in staging and table pages
```

Reader, compute and writer evaluate the same function from the same CT/RT args, so every window push/wait agrees. Save windows use the same slot layout with `pt_lo = save_lo + w·window_param_tiles_max`.

### Traffic ranking

Candidate splits for `eval_outer_stream`, ranked by DRAM crossings (bytes), then cross-core traffic:

| Candidate split | x / out DRAM crossings | Parameter traffic | Cross-core | Verdict |
|-----------------|------------------------|-------------------|------------|---------|
| (a) contiguous tile-granular runs of flattened `t` (chosen) | 1 / 1 | row-0 chunks per core per window (≈ 0.3 % of x) | none | **chosen**: minimum bytes, ±1-tile balance, consecutive pages rotate over DRAM banks |
| (b) whole-plane runs | 1 / 1 | same | none | equal bytes, worse balance → rejected regime row |
| (c) channel-major (core owns channels, reads N strided planes) | 1 / 1 | each channel's rows read once (fewer) | none | equal x bytes; under-fills the grid when C < cores (C = 64 stem: 64 of 110 cores) and fragments page runs to `plane_tiles` (1 tile at 7×7). Kept as the **R2** split, where the dependent axes force it |
| (d) dependent-axis split + combine | — (eval has no dependent axis) | — | — | n/a in eval; for train it is `train_split_combine` (x once + partials) vs `train_outer_stream` (x twice): split-combine moves fewer DRAM bytes whenever a channel exceeds the residency budget |
| (e) (a) + parameter multicast | 1 / 1 | once per window | multicast of ≤ 4·table_tiles pages | saves ≤ 0.3 %; deferred row |

Within the chosen split, the extent ranking sets `block_tiles` (barrier and handshake frequency), `TABLE_TILES_MAX` (window rebuild frequency) and `READ_VALID_ROWS` (bytes per edge tile — the one knob that changes DRAM bytes: at (16, 2048, 7, 7) x's reads drop from 67 MB to 7.3 MB).

**Operand-reuse check** (every operand vs the split axis `t`): x and out vary along `t` (not shared). weight, bias, running_mean, running_var do not vary along `t` → reuse-shared by construction → broadcast regime row `eval_outer_param_mcast` (deferred, reason above). Masks are generated on-core (no DRAM operand).

**Stall-shadow check.** (1) Compute's first table build waits on the parameter rows: after the save windows (owner cores), the reader issues the first window's parameter row reads, builds the masks with RISC-V stores while they are in flight, issues x block 0's reads, then takes ONE read barrier and pushes, in this order, `cb_pad_masks`, x block 0, the first window's rows (lazy push rule) — DRAM latency, mask construction and the first x fetch overlap; compute builds the table while block 1 is fetched. (2) On save-owner cores the writer assembles and writes the save tiles while compute processes the first x blocks. (3) A mid-run window rebuild (a run crossing an n boundary) stalls compute for one table chain; nothing else in compute is independent of the new scalars, and the reader keeps fetching (lazy push rule). No reorder needs an algebraic property in eval (elementwise). For R2: with several channels per core, the stats of channel k+1 are independent of channel k's combine (`train_split_combine`), so stats passes are scheduled before the normalize passes to fill the rendezvous; floating-point order per channel is unchanged.

### Block schedule

```cpp
// once per core
prepare_pad_masks();                                   // reader: classes 1..3 present (non_aligned only)
for (save_window = 0; save_window < num_save_windows; ++save_window) {   // owner cores only
    load_param_rows(save_window);                      // reader: rm, rv row-0 chunks
    derive_save_values(save_window);                   // compute
    store_save_tiles(save_window);                     // writer
}
for (block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_x_block(block_idx);                           // reader
    for (each channel window whose first tile lies in this block) {   // usually 0, one at block 0
        load_param_rows(window);                       // reader: pushed after this block (lazy push rule)
        derive_channel_table(window);                  // compute: at the window's first tile
    }
    affine_block(block_idx);                           // compute
    store_out_block(block_idx);                        // writer
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `prepare_pad_masks` | ≤ 3 bf16 tiles | — | once per program per core |
| `load_param_rows` | `pt_count` parameter pages × (4 params eval weight_bias; 2 for the save window) → `table_tiles` staging pages per param | — | once per window; one barrier per window (shared with x block 0 for the first) |
| `derive_save_values` | `table_tiles` staging tiles → `table_tiles` fp32 pages each of mean and invstd | — | one chain setup per save window |
| `store_save_tiles` | `save_window_param_tiles` save pages × 2 outputs | `cb_save_tiles` scratch (rows 1-31 zeroed once) | one write barrier per save page pair (scratch reuse) |
| `load_x_block` | `block_tiles` tiles (≤ 4 face-aligned reads per edge tile, 1 per interior tile) | — | one read barrier + one push per block |
| `derive_channel_table` | `table_tiles` staging tiles per param → `table_tiles` fp32 pages each of scale and shift | `cb_channel_scale`, `cb_channel_shift` for the window's lifetime | one chain setup per window |
| `affine_block` | `block_tiles` tiles, walked internally in (channel, class) runs | `cb_channel_scale`, `cb_channel_shift` (scalars read by `read_tile_value` at each channel change), `cb_pad_masks` | engine boot once per kernel; unpack/pack format config once per kernel (one x format, one out format); chain/SFPU init **once per block** intended, at most once per (channel, class) run; 2 `read_tile_value` per channel change; CB handshakes per tile on x/out (the chain's streaming policy) |
| `store_out_block` | `block_tiles` whole tiles | — | one write barrier + one pop per block |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 overlap (block size / depth) | `block_tiles = 16`, depth 2 may serialize fill/drain on short runs or under-fill the NoC on long ones (catalog `double_buffer`, `trid_double_issue`) | `BLOCK_TILES_MAX ∈ {4, 8, 16, 32}` × `X_CB_DEPTH, OUT_CB_DEPTH ∈ {2, 3, 4}` on the four perf shapes |
| L2 grid synchronization (cores vs work) | batch-1 and small shapes: the per-core prologue (row reads + table chain) and dispatch cost (≈1.5 µs on 1 core → 5.6 µs on 110) may dominate 16-tile runs | **R6: `MIN_TILES_PER_CORE` 16 → 6 once the parameter rows are multicast** (before it, more cores were slower: 110 cores 19.4 us vs 64 cores 16.4 us at (1, 64, 112, 112)); `MAX_CORES` 77-110 is flat on float32 (16, 256, 56, 56) (DRAM-bound) |
| L3 partial-tile reads | `READ_VALID_ROWS` turns a 2 KB read into one 224 B read (7×7) — small DRAM transactions may be transaction-bound rather than byte-bound | `READ_VALID_ROWS=False` vs `True` at (16, 2048, 7, 7), (16, 1024, 14, 14), (16, 256, 56, 56) |
| L4 affine realization | at 7×7 / 14×14 every tile is its own channel run: a chain setup per tile plus 3 SFPU passes (mul, add, mask) and 2 unpacks becomes comparable to the tile's DRAM share once reads shrink to 224 B (catalog `compute_block_size`, `compute_fusion`, `sfpu_tile_scope`) | **built in R3: (c) with a positional select (no mask tile), one chain per block** — 7×7 278 → 225 us, 14×14 145 → 112 us. Alternatives considered: (a) helper chain per run (Phase 0 default); (b) custom block op with all inits hoisted once per kernel, per-tile raw `copy_tile` / `mul_unary_tile` / `add_unary_tile` / `mask_tile` / `pack_tile`; (c) one fused SFPU pass (load x, load mask, FMA, conditional zero) scoped to face 0 plus a zero-fill of faces 1-3 when `h_valid_last, w_valid_last ≤ 16` — measure with `CKL_ELTWISE_CHAIN_SKIP_COMPUTE` to separate compute from data movement |
| L5 parameter row reads | 2 small reads per page per parameter: on a core whose window covers all 2048 channels that is 512 transactions | **R6: the multicast built (`eval_outer_param_mcast`)**. A one-read-per-page prototype (face 0 row 0 through face 1 row 0, 544 B bf16) measured −1 us vs the multicast's −4 us at (1, 64, 112, 112) on 64 cores: the hot bank is request- and byte-bound, and a whole 2 KB page moves 4× the prototype's bytes through it; not kept |
| L6 write barrier granularity | one `noc_async_write_barrier` per block | `noc_async_writes_flushed` per block + one final barrier; transaction-id barriers (`local_copy_helpers_dataflow.hpp:147,158`) on the reader |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| parameters → `cb_param_rows` | param dtype, slot layout (`slot_bytes` per 16 channels) | reader (NCRISC, NoC0): per parameter page `j` of the window, `noc_async_read` of `16·elem` bytes from page offset 0 → slot `2(j-pt_lo)` and from page offset `256·elem` (face 1 row 0) → slot `2(j-pt_lo)+1`; one barrier per window | TensorAccessor per parameter; absent parameters (R1) are not bound (presence is CT) |
| masks → `cb_pad_masks` | bfloat16 0.0 / 1.0, tile face layout | reader: `zero_tile` then `fill_l1_range<2>(…, 0x3F80)` on the valid face-row segments of each class | built once; class 1 = cols < `w_valid_last`, class 2 = rows < `h_valid_last`, class 3 = both |
| x → `cb_x_tiles` | x dtype tiles | reader: per tile, class 0 → one whole-tile read; class ≥ 1 with `READ_VALID_ROWS` → the valid face-row runs (face 0 rows 0..min(h_v,16)-1; face 1 if `w_v > 16`; faces 2/3 rows 0..h_v-17 if `h_v > 16`; faces 0+1 (or 2+3) merged into one read when both are needed with 16 rows); unread bytes of the slot keep stale data, removed by the mask select | one barrier per block; reads only from the core's contiguous page run |
| `cb_param_rows` → `cb_channel_scale`, `cb_channel_shift` | fp32 (fp32 DEST) | compute: SFPU chain per staging tile (elementwise; slot layout preserved) | `rv + eps → rsqrt → · w = scale`; `b − rm · scale = shift` |
| table → scalars | fp32 bits | compute: `read_tile_value(cb_channel_scale, e/1024, e%1024)` and `read_tile_value(cb_channel_shift, e/1024, e%1024)` (UNPACK reads L1, mailboxes MATH and PACK) | page `e/1024`, uint32 offset `e%1024` |
| `cb_x_tiles` → `cb_out_tiles` | x dtype in, fp32 DEST, out dtype packed once | compute: `CopyTile x → D0`, `MulUnary{scale}`, `AddUnary{shift}`, [class ≥ 1: `CopyTile mask[class-1] → D1`, `Mask<Float16_b, D0>`], `PackTile` | select, not multiply: NaN / stale bytes in the padding become exact zeros |
| `cb_out_tiles` → out | out dtype whole tiles | writer (BRISC, NoC1): `block_tiles` async writes, one barrier, pop | pages `tile_start + i` |
| `cb_param_rows` (rm, rv) → `cb_save_mean_values`, `cb_save_invstd_values` | fp32, slot layout | compute: `CopyTile rm → PackTile` (= float32(running_mean)); `CopyTile rv, AddUnary{eps}, Rsqrt, PackTile` | owner cores only |
| `cb_save_mean_values`, `cb_save_invstd_values` → `cb_save_tiles` → save_mean / save_invstd | fp32 whole tiles | writer: for save page j, copy the 16 fp32 values starting at element `e(32j)` (channels 32j..32j+15; page `e/1024`, byte `4·(e%1024)`, a multiple of 64) to face-0 row 0 (byte 0) and the 16 starting at `e(32j+16)` to face-1 row 0 (byte 1024) of a scratch tile whose rows 1-31 were zeroed once (`e` relative to the save window's `pt_lo`); zero lanes ≥ C on the last page; write; barrier before the scratch is reused | one owner per save page |

**Placement axis (TARGET).** feature_spec.py's TARGET has no `memory_layout` axis: x and the outputs are interleaved by contract and a sharded x or memory_config is a ValueError. No physical-shard scheme is in scope.

**Deferred regimes' cross-core contracts (kept reachable).**

| Regime | Tensix-to-Tensix contract |
|--------|---------------------------|
| `eval_outer_param_mcast` | one injector per window group reads the rows once into its `cb_param_rows` slot layout and multicasts the `4·table_tiles` pages to the same L1 offset on every receiver (`ttnn.Mcast`, fixed sender; receivers' `cb_param_rows` push after `receive()`); the window rule then must be common to the group (cores sharing a window) |
| `train_outer_resident` (group gather) | each channel owner writes its `(mean, var)` fp32 values into element `e(c)` of the 32-channel group writer's two L1 gather tiles (NoC writes with matching 16-B offsets: source staged at the same offset mod 16) and increments the writer's semaphore; the writer waits for its group's channel count, runs the table chain (stats instead of running stats) for the group, writes the save pages and the in-place running-stat chunks, and multicasts nothing back (owners compute their own scale/shift from their own (mean, var) pair) |
| `train_split_combine` | (as built in R5) every slice of a channel shifts by the same sample, so a slice sends only its reduced `(S1/n, S2/n)` (one 16-B record, not partial tiles) to the channel's root (`tensix_all_reduce` 1-D root pattern; with `C < K` a channel has 2-3 slices, so the root adds them on its writer — Chan's merge with a common shift is this sum) and unicasts `(scale, shift)` back to each slice (a multicast does not pay for 2-3 receivers); slices normalize from L1 |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | an x tile run cut into blocks of `block_tiles` tiles (the regime's block) |
| Grid | `device.compute_with_storage_grid_size()` (11 × 10 = 110 on p150b), capped by `MAX_CORES` (None = whole grid) |
| Core count | `num_cores = max(1, min(grid_cores, ceil(total_tiles / MIN_TILES_PER_CORE)))`; cores = `ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)` (row-major placement: catalog `noc_placement`) |
| Per-core work | `ttnn.split_work_to_cores(core_range_set, total_tiles, row_wise=True)` → group 1 cores `q+1` tiles, group 2 `q`; `tile_start` = running prefix in row-wise core order (RT arg), `core_tiles` (RT) |
| Blocks | `num_blocks_this_core = ceil(core_tiles / block_tiles)`, `last_block_extent = core_tiles - (num_blocks_this_core-1)·block_tiles` (kernel-derived from RT `core_tiles` and CT `block_tiles`) |
| Remainder | tile geometry is per image and uses `ceil` (`tensor_ht_tiles = ceil(H/32)`, `tensor_wt_tiles = ceil(W/32)`); a tile's plane/class is derived from its flattened index, never from `floor(N·H/32)` |
| Save tiles | `split_work_to_cores` over `param_tiles` on the first `min(num_cores, param_tiles)` cores of the same order → RT `save_lo`, `save_count` (0 elsewhere); `num_save_windows = ceil(save_count / window_param_tiles_max)` |
| Example: (16, 256, 56, 56) | `plane_tiles = 4`, 16384 tiles, 110 cores × 148-149, `block_tiles = 16`, 10 blocks; ~37 channels per run → 1 window (2 at an n boundary) of 2-3 parameter pages; `param_tiles = 8` save pages on cores 0-7 |
| Example: (16, 2048, 7, 7) | `plane_tiles = 1`, 32768 tiles, 110 × 297-298, `block_tiles = 16`, 19 blocks; ~298 channels per run → ~10-11 parameter pages per window; 64 save pages on cores 0-63 |
| Example: (1, 64, 112, 112) | 1024 tiles → 110 cores × 9-10 (R6: `MIN_TILES_PER_CORE = 6`; Phase 0: 64 × 16), `block_tiles = 3`, 4 blocks; regime `eval_outer_param_mcast` (64 channels = one staging tile, ≤ 48 tiles per core) |

Regime-pinned tests are required (acceptance test `test_regime_pinned`): forced multi-window streaming with mid-block window starts, the full-table path, mid-plane run starts with ragged blocks, whole-tile reads on a ragged shape, and (R2) the stream path — each forced through the module knobs so it runs identically on any grid.

## Circular Buffers

Phase 0 variant (eval, outer, bf16 x, bf16 parameters, weight_bias). `T = table_tiles = TABLE_TILES_MAX`, `B = block_tiles`, `P = 4` parameter slots (weight, bias, running_mean, running_var; R1's affine variants drop absent ones at compile time).

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_x_tiles` | 0 | x tile (2048 B bf16) | `X_CB_DEPTH · B` (32) | spans `t` → B per block, double-buffered; streams over C-window, class | x dtype (Float16_b) | reader | compute | whole run |
| `cb_out_tiles` | 1 | out tile (2048 B) | `OUT_CB_DEPTH · B` (32) | spans `t` → B, double-buffered | out dtype (Float16_b) | compute | writer | whole run |
| `cb_param_rows` | 2 | param tile (2048 B bf16) | `P · T` (16) | spans C-window → `T` staging pages per parameter (R6: no longer reused for save windows; `eval_outer_param_mcast` lands the injector's multicast here) | param dtype | reader (or the injector's multicast) | compute | per window build |
| `cb_channel_scale` | 3 | fp32 tile (4096 B) | `T` (4) | spans C-window: element `e(c)` = scale of channel c | Float32 | compute | compute | per window (resident) |
| `cb_channel_shift` | 4 | fp32 tile (4096 B) | `T` (4) | spans C-window: element `e(c)` = shift of channel c | Float32 | compute | compute | per window (resident) |
| `cb_save_rows` (R6; slot 5 held `cb_pad_masks` until R3 / R5) | 5 | param tile | `2 · T` | spans save window → `T` staging pages each for running_mean, running_var (slot layout) | param dtype | reader | compute | per save window build |
| `cb_save_mean_values` | 6 | fp32 tile (4096 B) | `T` (4) | spans save window: element `e(c)` = float32(running_mean[c]) | Float32 | compute | writer | per save window |
| `cb_save_invstd_values` | 7 | fp32 tile (4096 B) | `T` (4) | spans save window: element `e(c)` = rsqrt(running_var[c] + eps) | Float32 | compute | writer | per save window |
| `cb_save_tiles` | 8 | fp32 tile (4096 B) | 2 | spans one save page: page 0 = save_mean tile, page 1 = save_invstd tile (scratch, rows 1-31 zero) | Float32 | writer | writer | save prologue |

Push / wait agreement:

| CB | Producer pushes | Consumer waits / pops |
|----|-----------------|-----------------------|
| `cb_x_tiles` | B per block (actual count on the final block) | compute: per tile through the chain (`WaitPolicy::PerTile` / `PopPolicy::PerTile`) — total = core_tiles |
| `cb_out_tiles` | compute: per tile (`ReservePolicy::PerTile` / `PushPolicy::PerTile`) | writer: waits B (final: actual), pops B |
| `cb_param_rows` | `P · T` per window, always nominal | compute: waits `P · T`, pops `P · T` after the chain |
| `cb_save_rows` | `2 · T` per save window, always nominal | compute: waits `2 · T`, pops `2 · T` after the save chain |
| `cb_channel_scale`, `cb_channel_shift` | compute: `T` each per window (`PushPolicy::PerTile` over `tiles(T)`) | compute: waits `T` each after the build, pops `T` each at the next window change / end |
| `cb_save_mean_values`, `cb_save_invstd_values` | compute: `T` each per save window | writer: waits `T` each, pops `T` each |
| `cb_save_tiles` | writer reserve/push 2 per save page | writer wait/pop 2 per save page (after the write barrier) |

The full ledger (capacity vs live set, axis accounting, sharing) is `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `prepare_pad_masks` | ≤ 3 tiles | dataflow helpers (`zero_tile`, `fill_l1_range`) | — | `cb_pad_masks`, 3 | resident until program end |
| 2 | `load_param_rows` | `pt_count` pages × P params → `P·T` pages | raw NoC (TensorAccessor) | — | `cb_param_rows`, `P·T` | consumed by #3 or #6 |
| 3 | `derive_save_values` | `T` staging tiles | `eltwise_chain` | `cb_param_rows`, `P·T`, waited upfront, popped after | `cb_save_mean_values`, `cb_save_invstd_values`, `T` each | rows freed for the next window |
| 4 | `store_save_tiles` | `save_window_param_tiles` pages × 2 | raw (L1 copies, stores, NoC writes) | `cb_save_mean_values`, `cb_save_invstd_values`, `T` each | `cb_save_tiles`, 2 (scratch) → DRAM | save values popped |
| 5 | `load_x_block` | `block_tiles` tiles | raw NoC | — | `cb_x_tiles`, B | — |
| 6 | `derive_channel_table` | `T` staging tiles per parameter | `eltwise_chain` | `cb_param_rows`, `P·T`, popped after | `cb_channel_scale`, `cb_channel_shift`, `T` each | table resident (waited `T` each) until the next window |
| 7 | `affine_block` | `block_tiles` tiles in (channel, class) runs | `eltwise_chain` + raw `read_tile_value` | `cb_x_tiles` per tile; `cb_channel_scale`, `cb_channel_shift` resident; `cb_pad_masks` resident (Offset addressing `class-1`) | `cb_out_tiles`, 1 per tile | — |
| 8 | `store_out_block` | `block_tiles` tiles | raw NoC | `cb_out_tiles`, B | DRAM | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (all compute) | raw_api | `compute_kernel_hw_startup(cb_x_tiles, cb_pad_masks, cb_out_tiles)` (tile_aligned variant: `(cb_x_tiles, cb_x_tiles, cb_out_tiles)`) | caller contract `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:24-40` | once, first statement of the compute kernel; the chains never boot and switch formats between the parameter / table / save / x / out CBs through their per-element reconfig (`DataFormatReconfig::Enabled`, `chain.hpp:294`) | — | — | — |
| `derive_channel_table` | helper | `eltwise_chain` | `eltwise/api/chain.hpp:619-620` | `IterationShape::tiles(T)`; parameter pages selected with `CopyTile<input(cb_param_rows, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block, DataFormatReconfig::Enabled, TileAddressing::Offset), Dk>{rows, slot·T}` (`chain.hpp:553`, `:385`, `:278-286`: Offset needs caller-managed wait/pop — the caller waits `P·T` before and pops after); `rv → D0`, `AddUnary<D0>{eps_bits}` (`eltwise/unary/scalar.inl:54`), `Rsqrt<Approx::Exact, D0>` (`eltwise/unary/math.hpp:38`), `w → D1`, `MulBinary<D0, D1, D0>` (`eltwise/binary/sfpu/basic.hpp:28`) = scale, `PackTile<output(cb_channel_scale), D0>` (`chain.hpp:587`, `:442`); `rm → D1`, `MulBinary<D1, D0, D1>`, `b → D2`, `SubBinary<D2, D1, D2>` (`basic.hpp:26`) = shift, `PackTile<output(cb_channel_shift), D2>`. One chain with two PackTiles if the chain's pack-collision check accepts two output CBs, else two chains (the shift chain re-reads scale from `cb_channel_scale` with `WaitPolicy::Upfront` / `PopPolicy::None`). R1 affine variants: `Optional<COND, …>` (`eltwise/core/optional.hpp:51`). Starting point: stock `batch_norm_sfpu_kernel.cpp:58-64` | `cb_param_rows` | `cb_channel_scale`, `cb_channel_shift` | `T` (iteration extent) |
| `derive_save_values` | helper | `eltwise_chain` | `chain.hpp:619-620` | `IterationShape::tiles(T)`; `rm → D0` (Offset copy as above), `PackTile<output(cb_save_mean_values), D0>`; `rv → D1`, `AddUnary<D1>{eps_bits}`, `Rsqrt<Approx::Exact, D1>`, `PackTile<output(cb_save_invstd_values), D1>` (same one-or-two-chain rule) | `cb_param_rows` | `cb_save_mean_values`, `cb_save_invstd_values` | `T` |
| `affine_block` (math) | helper | `eltwise_chain` | `chain.hpp:619-620` | per run of `run_len` tiles: `IterationShape::tiles(run_len)`; `CopyTile<input(cb_x_tiles), D0>{x}`; `MulUnary<D0>{scale_bits}` (`scalar.inl:56`); `AddUnary<D0>{shift_bits}` (`scalar.inl:54`); class ≥ 1: `CopyTile<input(cb_pad_masks, WaitPolicy::None, PopPolicy::None, …, TileAddressing::Offset), D1>{masks, class-1}`, `Mask<DataFormat::Float16_b, D0>` (`eltwise/unary/misc.inl:102-110`; LLK selects `v == 0 → 0`, `ckernel_sfpu_mask.h:20-30` + `ckernel_sfpu_is_fp16_zero.h`); `PackTile<output(cb_out_tiles), D0>`. `InitReconfigOwner::Caller` (`chain.hpp:189`) wherever the chain is hoist-safe; otherwise per-run setup (lamp L4) | `cb_x_tiles`, `cb_pad_masks` | `cb_out_tiles` | `block_tiles` (outer), `run_len` (derived) |
| `affine_block` (scalars) | raw_api | `read_tile_value(cb, tile_index, element_offset)` | `tt_metal/hw/inc/api/compute/cb_api.h:202` | `cb ∈ {cb_channel_scale, cb_channel_shift}`, `tile_index = e/1024`, `element_offset = e % 1024`; called once per channel change | `cb_channel_scale`, `cb_channel_shift` (fronts, waited) | — | — |
| `prepare_pad_masks` | helper (dataflow) | `dataflow_kernel_lib::zero_tile`, `fill_l1_range<2>` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:52`, `:92` | bf16 1.0 = `0x3F80`; segments = valid columns of each valid face row | — | `cb_pad_masks` | — |
| `load_param_rows`, `load_x_block` | raw_api | `TensorAccessor` + `noc_async_read` (or `Noc::async_read`) + `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h`, `tech_reports/tensor_accessor/tensor_accessor.md` | offsets/sizes from `channel_window.hpp` | — | `cb_param_rows`, `cb_x_tiles` | `block_tiles`, `T` |
| `store_out_block` | raw_api | `noc_async_write` + one `noc_async_write_barrier` per block | `dataflow_api.h` | whole tiles | `cb_out_tiles` | — | `block_tiles` |
| `store_save_tiles` | helper + raw | `zero_tile` once (`l1_helpers.hpp:52`); local 64-B copies (`local_copy_helpers_dataflow.hpp:95` `read_with_state`, or 16 word stores); `fill_l1_range<4>` for the lanes ≥ C (`l1_helpers.hpp:92`); `noc_async_write` + barrier | — | — | `cb_save_mean_values`, `cb_save_invstd_values` | `cb_save_tiles` → DRAM | — |

Helpers considered and rejected (for every `raw_api` entry and every phase without a helper):

| Phase | Candidate | File:line of the mismatch | Concrete reason |
|-------|-----------|---------------------------|-----------------|
| `affine_block` math on the FPU | `BinaryFpu<Mul, x, input(scale, BroadcastDim::Scalar)>` + add | `chain.hpp:327` (Scalar broadcast reads element `b00` of a CB page), `chain.hpp:579-583` (`DestReuseBinary` takes a plain `InputSpec`: no broadcast) | the per-channel scalar would have to sit at element 0 of a CB page written and pushed by a dataflow kernel per plane (one extra handshake per tile at 7×7), the shift would need a full per-channel tile for `DestReuseBinary`, and FPU operands are 19-bit (fails float32's tolerance for `x·scale + shift`, R1). SFPU `MulUnary`/`AddUnary` take the scalar as a runtime u32 (`scalar.inl:44-51`) and compute in fp32 |
| `affine_block` scalars | any helper element taking a CB value as an SFPU parameter | `scalar.inl:46-51` (`param0` is a constructor value) | no helper moves an L1 value into the MATH thread; `read_tile_value` (`cb_api.h:202`) is the API that does (UNPACK reads, mailboxes MATH and PACK) |
| `affine_block` | `unary_bcast` / `UnaryBcast<Scalar>` | `eltwise/broadcast/bcast.hpp:174-182` | needs the scalar at element 0 of a CB page (same dataflow handshake per plane as above); kept for R3's Row/Col operand tiles |
| `derive_channel_table` | `binary_sfpu<…>` / `unary<…>` convenience | `eltwise/api/convenience.hpp:87`, `:106` | one op per call would round-trip four intermediates through L1; the 5-op chain shares one DEST window (catalog `compute_fusion`: fuse when the consumer is SFPU) |
| reductions | `reduce<…>` | `reduce_helpers_compute.hpp:637` | eval has no reduction. R2 note: its partial-tile path folds the ragged tile "with a masked accumulating broadcast-mul" (`reduce_helpers_compute.hpp:146-148`) — NaN padding × 0 = NaN, so R2 selects (`Mask`) before accumulating or reads valid rows only |
| `load_*`, `store_*` | compute helpers | — | data movement; no compute helper applies |
| tilize / untilize / matmul / bias_add | `tilize_helpers.hpp`, `untilize_helpers.hpp`, `matmul_block_helpers.hpp`, `bias_add_helpers.hpp` | — | input and output are TILE; no contraction |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| `derive_channel_table` | SFPU `MulBinary`, `SubBinary` (DEST-DEST) | `cb_param_rows` staging tile: All (elementwise in slot layout; unused lanes are garbage, never read) | same layout | None |
| `affine_block` | SFPU `MulUnary`/`AddUnary` (runtime scalar) | `cb_x_tiles`: All (valid region + padding/stale) | scalars from `cb_channel_scale` / `cb_channel_shift` element `e(c)` | Scalar (by value, not by tile) |
| `affine_block` | SFPU `Mask` (DEST-DEST select) | data D0: All | `cb_pad_masks` page `class-1` → D1: All (0/1) | None |
| `eval_rowcol` / `train_rowcol` (R4, `last`) | SFPU `ReplicateVec` (bcast ROW add onto a cleared tile), then DEST-DEST MAD | x: All | scale / shift vector: Row0 → replicated: All | Row (once per block) |
| `eval_rowcol` / `train_rowcol` (R4, `second_last`) | SFPU `ReplicateVec` (source cleared to column 0, bcast COL add), then DEST-DEST MAD | x: All | vector: Col0 → replicated: All | Col (once per block) |

## Reduce Direction Verification

(R2 / R3 statistics; Phase 0 has none.)

| Logical Dim | Tile ReduceDim | Output Valid Region | BroadcastDim | ReduceInputBlockShape | EltwiseShape |
|-------------|----------------|--------------------|--------------|-----------------------|--------------|
| outer: n, d, h, w of channel c (all N·plane_tiles tiles) | lanes accumulated per tile position (fp32), then REDUCE_SCALAR within the tile | scalar (element 0) | Scalar (the scalar returns via `read_tile_value`) | `of(1, N·plane_tiles, 1)` resident, or chunks of `block_tiles` with `Accumulate` | `tiles(N·plane_tiles)` |
| last ((N, C)): rows (N) of a 32-channel column block | per-lane partials over the block's Nt tiles (packer L1 acc), then REDUCE_COL within the tile (AccumulateViaAdd) | Row0 | Row (replicated operand tiles) | `single()` per partial page (S1, S2) | `grid(1, block_tiles)` per x block |
| second_last ((N, C, L)): L and N of a 32-channel row block | per-lane partials over the block's N · Lt tiles, then REDUCE_ROW within the tile | Col0 | Col | `single()` per partial page | `grid(1, block_tiles)` per x block |

## Precision decisions (per compile-time variant)

| Variant | DEST | Fidelity | Unpack | Arithmetic |
|---------|------|----------|--------|------------|
| Phase 0 (bf16 x, bf16 params) | `fp32_dest_acc_en=True` | HiFi2 (no FPU math in the Phase 0 chains; CopyTile datacopy of bf16 is exact) | default (bf16 → srcA exact) | table and affine in SFPU fp32; out rounded once to bf16 at pack |
| R1 float32 x | fp32 | HiFi2 | `unpack_to_dest_mode = UnpackToDestFp32` for `cb_x_tiles` and every fp32 CB read by `CopyTile` (CopyTile through srcA truncates fp32 to 19 bits: `x·scale + shift` and `b − rm·scale` then miss the float32 tolerance on means ≫ spread, e.g. mobilenetv3_eps) | SFPU fp32; `Mask` keeps `Float16_b` (its format argument only picks the float `mask == 0` compare in `mask_tile`, `api/compute/mask.h`; `Float32` selects no branch and would skip the select) |
| R1 mixed (bf16 x, fp32 params) | fp32 | HiFi2 | UnpackToDestFp32 for `cb_param_rows` (fp32 pages); R6: also `cb_save_rows` | SFPU fp32 |
| R2 statistics | fp32 | HiFi2 | UnpackToDestFp32 for fp32 x | per-lane fp32 accumulation (one partial per tile position) + centered second pass (resident) or shifted sums (stream); padding removed by `Mask` before accumulating; n = logical count |

## Registry, validation and entry point

| Item | Decision |
|------|----------|
| INPUT_TAGGERS | verbatim from the task (`tag_channel_dim`, `tag_alignment`, order channel_dim then alignment) |
| Axes built by validate | mode (`eval` / `train` / `train_no_stats`), dtype = x.dtype, param_dtype (dtype of the given parameters, or `"none"`), layout = x.layout, affine (`weight_bias` / `weight` / `bias` / `none`), + taggers over `(tuple(x.shape),)` |
| Phase 0 SUPPORTED | `{"mode": ["eval"], "dtype": [ttnn.bfloat16], "param_dtype": [ttnn.bfloat16], "layout": [ttnn.TILE_LAYOUT], "affine": ["weight_bias"], "channel_dim": ["outer"], "alignment": ["tile_aligned", "non_aligned"]}` |
| EXCLUSIONS | `[]` |
| validate() order | (1) ValueError contract checks (below); (2) tag axes; (3) SUPPORTED → `UnsupportedAxisValue`; (4) EXCLUSIONS → `ExcludedCell` (`ttnn.operations._op_contract`) |
| ValueError (never NotImplementedError) | x not a ttnn.Tensor on device; x dtype ∉ {float32, bfloat16}; rank < 2; any dim == 0; x sharded or memory_config sharded; a given parameter not a ttnn.Tensor on device, not TILE, shape ≠ (C,), dtype ∉ {float32, bfloat16}; parameters of two dtypes; bfloat16 parameters with a float32 x; exactly one of running_mean / running_var; training False without running stats; training True with `x.numel() / C < 2` |
| Support refusals | a float32 / bfloat16 x in a cell outside SUPPORTED (incl. ROW_MAJOR x → layout) → NotImplementedError subclasses; `"none"` is never refused as a dtype by the contract check |
| Entry point | `validate(...)` → derive → allocate out, save_mean, save_invstd (new buffers) → `create_program_descriptor` → `ttnn.generic_op([x, <given params>, out, save_mean, save_invstd], descriptor)` → return `(out, save_mean, save_invstd)` (the pre-allocated tensors). No other ttnn op, no host readback |
| Program cache | CT args depend only on shapes, dtypes, affine, mode, knobs; buffer addresses, `tile_start`/`core_tiles`/`save_lo`/`save_count`, eps, momentum are RT → identical specs hit the cache, another eps too (acceptance `test_program_cache`) |

### Structural impossibilities

None beyond feature_spec.py's INVALID (float32 x with bfloat16 parameters; the `"none"` sentinel coupling).

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| NaN in x's padding (golden fills it) reaching out | any multiply-by-mask keeps NaN (NaN·0 = NaN); partial reads leave stale bytes in the slot | eval (R3): the fused SFPU pass assigns 0.0 to every lane past the valid rows / columns (positional `v_if`, never a multiply); training: `Mask` is a select (`v_if(mask == 0) dst = 0`); every class ≥ 1 tile is masked; class 0 tiles have no padding by construction (`has_row_pad`/`has_col_pad` only mark the last tile row/col) |
| Partial reads + stale slot bytes | a mask that misses one padding lane publishes stale data | masks and read runs come from the same `(h_valid_last, w_valid_last)` in `channel_window.hpp`; regime test `READ_VALID_ROWS=False` vs default must give identical bits |
| Parameter padding (NaN weight/bias, 2^20 running stats) inside the staged slots | slots past C compute garbage table entries | never indexed (no x tile has c ≥ C); the save writer zeroes lanes ≥ C of the last page |
| 64-B DRAM read alignment on Blackhole | face-1 row-0 read lands in an odd 32-B slot if packed densely | `slot_bytes = max(dram_alignment, 16·elem)` |
| `read_tile_value` page vs element index | each table CB spans `T` pages; offsets are per page | `tile = e/1024`, `offset = e%1024`, the same `(tile, offset)` in `cb_channel_scale` and `cb_channel_shift` |
| CB ring wrap on variable windows | a window staging fewer pages than `T` would push a short quantum | always push/pop the nominal `P·T` (rows) and `T` (each table / save-value CB) pages |
| Window rule divergence between kernels | a different window boundary in one kernel deadlocks (push/wait mismatch) | one header `channel_window.hpp` included by all three kernels; regime-pinned tests force wraps, streaming windows and mid-block starts |
| Lazy push order of window rows | pushing window k+1's rows before the block containing its start deadlocks when two windows start in one block | reader pushes the rows of every window that starts in block b AFTER pushing block b, in window order |
| Save scratch reuse | rewriting `cb_save_tiles` before its DRAM write completed corrupts the previous page | write barrier before the scratch is reused; rows 1-31 zeroed once at writer start |
| fp32 paths through srcA (R1/R2) | CopyTile of fp32 data truncates to 19 bits | `UnpackToDestFp32` for fp32 CBs read by CopyTile |
| Per-tile chain setup at 1-tile planes | 7×7 / 14×14: one run per tile | lamp L4; intended setup frequency is once per block |
| Grid-dependent window paths | which cores wrap depends on the core count | forced by module knobs in `test_regime_pinned`, independent of the device grid |
| R2 variance cancellation and dead channels | E[x²]−E[x]² in one fp32 accumulator fails test_shifted_channels; var = 0 must stay finite | per-lane fp32 partials + centered pass (resident) / shifted sums (stream); eps inside rsqrt |
| R2 in-place running stats | other cores' channels and the padding share a page | 16-channel face-row chunks, one writer per chunk, lanes ≥ C restored or zeroed |

## Catalog entries that informed the knobs

| Knob / decision | Catalog entry (`ttnn/ttnn/operations/examples/<entry>/README.md`) |
|-----------------|--------------------------------------------------------------------|
| `block_tiles`, `X_CB_DEPTH`, `OUT_CB_DEPTH`, one barrier per block | `double_buffer`, `trid_double_issue` |
| row-wise core placement, reads NoC0 / writes NoC1 | `noc_placement` |
| whole-tile writes, merged face reads | `tile_reorder`, `read_coalescing` |
| fused table chain, SFPU for the scalar affine | `compute_fusion` |
| per-run vs per-block chain setup (L4) | `compute_block_size`, `sfpu_tile_scope` |
| parameter multicast (deferred) | `shared_input_reuse`, `mcast_topology` |
| R2 statistics (per-lane fp32 partials, pairwise accumulate) | `eltwise_l1_vs_dest_accumulate`, `row_reduce_accumulate`, `reduce_accumulate`, `reduce_block` |
| R2 split-combine topology | `tensix_all_reduce` |
| bank staggering not needed (core starts differ by `core_tiles` pages) | `bank_stagger` |
