# Operation Design: aten_cat

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (no compute kernel: every byte moves by NoC transfer or a data-movement-RISC store) |
| Goal | `torch.cat(tensors, dim)` (and `torch.stack`, passed as unsqueezed inputs) on TILE, DRAM-interleaved device tensors as **one program per call**, bit-exact, with zeros in the output's tile padding and none of the inputs' padding reaching the output. |
| Math | `out[i_0, …, i_d, …] = in_k[i_0, …, i_d − off_k, …]` where `k` is the kept input with `off_k ≤ i_d < off_k + size_k[d]`, `off_k = Σ_{j<k} size_j[d]`; inputs with no elements are dropped first. Output tile padding = 0. |
| References | `eval/golden_tests/aten_cat/{feature_spec.py,helpers.py,test_regression.py}` (authoritative test universe); `.claude/references/blocking-model.md`; `.claude/references/l1-footprint-discipline.md`; `.claude/references/noc-alignment-in-tt-metal.md` + `noc-alignment-theory.md` §5.2, §7; `.claude/references/ttnn-cb-memory-fundamentals.md` (ring-wrap, ownership); `.claude/references/generic_op_template/`; catalog `ttnn/ttnn/operations/examples/master.md` → `double_buffer`, `trid_double_issue`, `tile_reorder`, `noc_placement`, `bank_stagger`; `ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:78-142` (program hash); `tt_metal/impl/program/program_descriptors.cpp:187-209` (runtime args re-applied on a cache hit) |
| Companion artifact | `l1_ledger.md` (CB ledger + data-movement budget), same directory |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `tensors` | `list[ttnn.Tensor]` or `tuple` | yes | 1..64 inputs **with elements** (empties are skipped); one dtype; one rank 1..8 (a 1-D `(0,)` is exempt from the rank rule); equal sizes outside `dim`; TILE; interleaved (DRAM per contract) | — | addresses and sizes along `dim`: **RT**; dtype-derived byte sizes: CT |
| `dim` | `int` | yes | `-rank <= dim < rank` of the kept inputs | — | host only: selects `cat_dim` → program variant; the offsets it implies are **RT** |
| `memory_config` | `ttnn.MemoryConfig` (kw-only) | no | interleaved (DRAM or L1); sharded → ValueError | `ttnn.DRAM_MEMORY_CONFIG` | output `TensorAccessorArgs` (CT) |

### Entry-point order

| Step | Action |
|------|--------|
| 1 | `validate(tensors, dim, memory_config=memory_config)` — contract (ValueError), then support refusal (SUPPORTED, then EXCLUSIONS). Returns the axes dict. |
| 2 | Drop inputs with no elements (`math.prod(t.shape) == 0`). Canonicalize `dim` to `dim % rank_kept` (the single sign convention; the taggers take `dim` as passed). |
| 3 | Allocate the output: `ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), dtype, ttnn.TILE_LAYOUT, device, memory_config or DRAM)` — always a new buffer, also for one input. |
| 4 | Select the regime from the axes (see *Regimes → selection function*), build the `ProgramDescriptor`, dispatch **once**: `ttnn.generic_op([*unique_kept_inputs, output], descriptor)` (output last; each distinct tensor once; empties never passed — they have no buffer). |

No other ttnn op is called from Python (no concat / slice / pad / tilize / clone / to_memory_config / reshape).

### Validation (ValueError, in this order, before any support check)

| # | Condition | Notes |
|---|-----------|-------|
| 1 | `tensors` is not a `list`/`tuple`, or an element is not a `ttnn.Tensor` (a `torch.Tensor` in it) | |
| 2 | no input has elements (empty list, or only empty tensors) | |
| 3 | dtypes differ across **all** inputs, empty ones included | `[empty_f32, x_bf16, x_bf16]` → ValueError |
| 4 | `dim` outside `[-rank, rank)` of the kept inputs | |
| 5 | an input (not a 1-D `(0,)`) has a different rank, or different sizes outside `dim`, than the first kept input | applies to empty inputs of the others' rank too |
| 6 | an input is sharded, or `memory_config` is sharded | |

Never `NotImplementedError` for these. ROW_MAJOR input, dtype ∉ {bf16, f32, i32}, and more than 64 kept inputs (`n_inputs == "over_64"`) are **support refusals** (`UnsupportedAxisValue`) through SUPPORTED. Inputs whose buffer types differ (DRAM vs L1 interleaved; the contract says DRAM) → `UnsupportedAxisValue` (the reader shares one accessor spec across inputs; see Mechanism caps).

### Registry axes (`INPUT_TAGGERS` copied verbatim from the prompt)

| Axis | Source | TARGET | Phase 0 SUPPORTED |
|------|--------|--------|-------------------|
| `dtype` | first kept input's dtype | bf16, f32, i32 | bf16 |
| `layout` | TILE iff every input is TILE, else the first non-TILE layout (mirrors `eval/golden_tests/aten_cat/axes.py:classify_call`) | TILE | TILE |
| `cat_dim` | `tag_cat_dim` | outer, h, w | outer |
| `n_inputs` | `tag_n_inputs` (`over_64` outside TARGET) | two, many, one | two |
| `dim_alignment` | `tag_dim_alignment` | tile_aligned, non_aligned | tile_aligned |
| `alignment` | `tag_alignment` (across dim) | tile_aligned, non_aligned | tile_aligned |

`INVALID` is empty (lives in `feature_spec.py`; the op file never declares it). **Structural impossibilities:** none to add — an outer cat with dim non_aligned cannot arise from a real shape, which the spec already notes.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank 1..8, equal outside `dim`; a rank-1 `(W,)` is viewed as `(1, W)` (cat_dim `w`) |
| Dtype | one of bfloat16 / float32 / int32, all inputs the same (bool, float8_e4m3fn held in bf16; int64 held in int32: bit patterns, indistinguishable) |
| Layout | TILE (32×32 tiles of four 16×16 faces) |
| Memory | interleaved (DRAM per contract); tile padding holds **garbage** (NaN fill in the goldens) and is never data |

### Output

| Property | Value |
|----------|-------|
| Shape | kept inputs' shape with `size[dim] = Σ_k size_k[dim]` (rank-1 stays rank-1) |
| Dtype | the inputs' |
| Layout | TILE |
| Memory | `memory_config` (default DRAM interleaved); a **new** buffer always; every element of tile padding (rows ≥ `H_out` in the last tile row, cols ≥ `W_out` in the last tile column) written as **0** |

## Blocking Model

Everything below this section is its realization. A cat does no arithmetic: the op is a gather of tiles (and, for partial tiles along `dim`, of face rows / columns inside tiles) from the inputs into the output's page order.

### Axes

The output tile index space is `(group, cat, inner)` in page order, plus the element grid inside a tile. Host geometry (Work Distribution) defines the three tile axes per `cat_dim`:

| `cat_dim` | `group` | `cat` (tiles along the cat axis) | `inner` (tiles after the cat axis in one run) |
|-----------|---------|----------------------------------|-----------------------------------------------|
| outer (`d < R−2`) | `∏ S[0:d]` | `S_k[d]` per input | `∏ S[d+1:R−2] · Ht · Wt` |
| h (`d = R−2`) | `∏ S[0:R−2]` (matrices) | `Ht_k` per input | `Wt` |
| w (`d = R−1`) | `∏ S[0:R−2] · Ht` (tile rows) | `Wt_k` per input | 1 |

All three tile axes are traversed identically by the op (every output tile is filled from a host-known source position), so they **fold into one axis, `out_page`, the output's page order**: the folded order is contiguous in the output and contiguous within each input's run. The block is a 1-D range of `block_tiles` consecutive output pages; the per-axis extents of a block are whatever that range spans.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `out_page` (folded `group × cat × inner`) | independent — each output tile's source (input `k`, page, and in `assemble` the row/col shift) is fixed by host prefix sums; no tile depends on another tile's result | `block_tiles` (output pages per CB handshake and per barrier batch) | 8 — a core whose assignment is ≤ 8 tiles runs **one block = its whole assignment**; larger assignments stream 8-tile blocks double-buffered (reason: overlap — block i is written while block i+1 is read; ≥ 8 in-flight tile transfers per core already exceed the DRAM bandwidth-delay product across the grid; catalog `double_buffer`: 4–8 per barrier is the measured sweet spot, larger wastes L1) | host constant `BLOCK_TILES` → reader+writer CT arg (constant, never shape-derived) | contiguous `out_page` ranges: `num_cores = min(grid_cores, ceil(total_out_tiles / MIN_TILES_PER_CORE))`, `core_tiles = ⌊total/num_cores⌋`, the first `total mod num_cores` cores take one more; cores row-wise over the compute grid | knob-turn (`BLOCK_TILES`, `MIN_TILES_PER_CORE`, depth) |
| `group` | independent — group g's output runs come only from group g's input runs | folded into `out_page` (span of `block_tiles` pages) | span of 8 pages | derived from `BLOCK_TILES` | split wherever core-range boundaries fall | knob-turn |
| `cat` | independent — output position along `dim` maps to (input k, position − off_k) by host prefix sums; in `assemble` a seam output tile's **footprint** spans ≤ 2 adjacent source tiles per contributing input (an overlap, not a dependency: no combine) | folded into `out_page` | span of 8 pages | derived from `BLOCK_TILES` | split wherever core-range boundaries fall | knob-turn; the along-cat walk order (`assemble_sliding`) is a deferred reader scheme-change |
| `inner` | independent — tiles of one run are copied in order, each on its own | folded into `out_page` | span of 8 pages | derived from `BLOCK_TILES` | split wherever core-range boundaries fall | knob-turn |
| `elem_row`, `elem_col` (32 × 32 inside a tile; faces 16 × 16) | independent — elementwise placement | fixed 32 × 32 (the tile is the DRAM page and the NoC transfer unit) | 32 × 32 | mechanism (page = tile) | never split across cores; shifts and masks act on face rows / columns inside one tile | none |

Knob sources (one definition each; every dependent quantity is derived, never restated):

| Knob | Single source | Phase 0 | Derived from it |
|------|---------------|---------|-----------------|
| `block_tiles` | `BLOCK_TILES = 8` in `aten_cat_program_descriptor.py`, CT arg of reader and writer | 8 | `cb_output_tiles` capacity, `num_blocks_this_core = ceil(core_tiles / block_tiles)`, `last_block_extent`, `cb_staging_tiles` capacity (R3) |
| `cb_depth_blocks` | `CB_DEPTH_BLOCKS = 2` (same file) | 2 | `cb_output_tiles` capacity |
| `min_tiles_per_core` | `MIN_TILES_PER_CORE = 1` (same file) | 1 (full occupancy first) | `num_cores` |
| grid | `device.compute_with_storage_grid_size()` queried per call (never inlined) | 11×10 on p150b | `num_cores`, core list |
| `staging_sources_per_tile` (R3) | `STAGING_SOURCES_PER_TILE = 2` (same file) | 2 | `staging_tiles = STAGING_SOURCES_PER_TILE × BLOCK_TILES`: a two-input seam needs at most 2 non-base source tiles per output tile, so a whole two-input block never flushes |
| tile bytes / face-row bytes / element bytes | `output.buffer_page_size()` and `output.element_size()`; `face_row_bytes = 16 × element_size` | bf16: 2048 / 32 / 2 | CB page size, mask / shift offsets (CT — dtype-structural) |

**Nothing shape-dependent along `dim` is compile-time.** Sizes along `dim`, offsets, run lengths, tile counts and per-core ranges are runtime arguments; CT args are only dtype byte sizes, `BLOCK_TILES`, CB indices, the regime flags (`mask_padding`, `cat_axis`), and the two `TensorAccessorArgs` (interleaved: `[args_config, aligned_page_size]` — shape-independent, `tt_metal/impl/buffers/tensor_accessor_args.cpp:207-221`). So one kernel build serves every decode step.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_output_tiles` | `CB_DEPTH_BLOCKS` | 2 | the reader fills block i+1 while the writer drains block i (read/write overlap inside a core) |
| `cb_staging_tiles` (R3 only) | none — single region, reader-private, filled and drained inside one block op (flush when full) | 1 region of `staging_tiles` | holds the non-base source tiles of one block so all of the block's DRAM reads share one barrier |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Interleaved pages: consecutive pages live in different DRAM banks (`page % 8` on BH) | one NoC transfer ≤ one tile | one `noc_async_read_page` / `noc_async_write_page` per tile | a multi-page transfer reads the wrong bank's bytes |
| CB ring wrap: pointers reset only on an exact `fifo_limit` hit (`ttnn-cb-memory-fundamentals.md` "CB Ring-Wrap Invariant") | the per-push page count | every reader push / writer pop is the **nominal** `block_tiles`; a ragged last block reads/writes only `last_block_extent` tiles but pushes/pops `block_tiles` | pointer walks past the CB into neighbouring L1 on the second lap — silent corruption |
| `cb_output_tiles` capacity `CB_DEPTH_BLOCKS × block_tiles` | `block_tiles ≤ capacity / CB_DEPTH_BLOCKS` | capacity derived from the same constant | `cb_reserve_back` deadlock |
| L1→L1 NoC copy legality: `(src % 16) == (dst % 16)` (BH `NOC_L1_READ_ALIGNMENT_BYTES = 16`, `noc_parameters.h:375`) | sub-tile copy granularity | h-shift copies move whole face rows (32 B bf16 / 64 B 4-byte: always congruent); a w-shift segment is a NoC copy only if `(src_off − dst_off) % 16 == 0`, otherwise a RISC element copy | silent corruption without watcher |
| DRAM read legality: `(l1 % 64) == (dram % 64)` (BH `NOC_DRAM_READ_ALIGNMENT_BYTES = 64`, `noc_parameters.h:379`) | where a DRAM read may land | DRAM reads are **whole tiles** into whole-tile slots (`tile_bytes` is a multiple of 64, so every slot keeps the CB base's congruence) | misaligned read, corrupt data |
| `Noc::async_write_zeros` (loopback read from `MEM_ZEROS`, 512 B, `noc.h:826`, `noc_zero_l1.inl`) | zero-fill start alignment 16 B | row-range zeros start at face-row boundaries (16 B-aligned); partial-row column zeros use `fill_l1_range<E>` RISC stores | ASSERT under `--dev`, wrong bytes otherwise |
| Runtime args ≤ 341 words per core (unique + common, `kernel_types.hpp:50`) | number of inputs | `n_inputs ≤ 64` (`over_64` refused); per-input table (≤ 3 words × 64) in **common** RT args | dispatch error |
| Program-cache hit copies per-core RT args **in place** (`program_descriptors.cpp:187-195`); the hash covers `runtime_args.size()` and `common_runtime_args.size()`, not per-core list lengths | per-core RT record length | per-core RT args are a **fixed-length record** for a given regime; variable-length data (the per-input table) lives in common RT args | a cache hit with a longer per-core list writes past the cached args |
| One `TensorAccessorArgs` spec shared by all inputs (one dtype ⇒ one page size; one buffer type) | inputs' buffer type | all kept inputs must share the buffer type (`UnsupportedAxisValue` otherwise); per-input base address in RT | wrong bank mapping |
| `staging_tiles` (R3) | non-base source tiles held per block | flush when full: barrier → apply that batch's copies → reuse the region; the block's output slots stay reserved | overwrite of staging slots still being copied from |

### Regimes

> **Status after verification** (verification_report.md): the design's R1 (h / w), R2 (`mask_padding_block`), R4
> (N-input table, one input) and R5 (4-byte dtypes) were already built in Phase 0's `tile_runs` kernels and are
> bit-exact on every golden cell, so SUPPORTED now holds every value of TARGET except `dim_alignment non_aligned`.
> The design's R3 (`assemble`) is the remaining generality work: `op_requirements.md` Refinement 1 (h) and
> Refinement 2 (w). The R-numbers below are the design's (the prompt's order), not the queue's.
>
> **Status after Refinement 1**: `assemble` is built along h as specified below (reader CT `regime = 1` in the shared
> reader file; `cb_staging_tiles`; writer, split and `cb_output_tiles` unchanged). Along w it is refused by the op
> file's EXCLUSIONS until Refinement 2 adds the column-segment `shift_block`.
>
> **Status after Refinement 2**: `assemble` is built along w too (reader CT `regime = 2`; same walker, staging CB,
> mask, writer and split; `inner = 1`, a group = one tile row; a rank-1 cat is viewed as `(1, W)`). Its `shift_block`
> copies, per valid row of the output tile, each staged contribution's column range split at the 16-column face
> boundary on both sides (≤ 3 segments): a whole-face-row segment is one NoC self-read per face half, a 16 B-congruent
> one is one NoC self-read per row, any other is a RISC element copy (2 / 4 B) run after the NoC copy barrier (so no
> NoC and RISC write share a 16 B word in flight). Copies write only valid positions; the mask follows. EXCLUSIONS is
> empty: SUPPORTED = TARGET.

Selection function (host, from the validated axes; grid-independent):

```python
regime   = "tile_runs" if axes["dim_alignment"] == "tile_aligned" else "assemble"
# compile-time specializations
mask_padding = axes["alignment"] == "non_aligned"    # tile_runs only (assemble always masks; valid counts are RT)
cat_axis     = axes["cat_dim"]                        # assemble only: "h" or "w" (outer is never non_aligned)
```

| Regime | Status | Predicate | Block | Data movement vs. minimum (boundary: DRAM; minimum = every kept input tile read once, every output tile written once) | What a bigger block buys |
|--------|--------|-----------|-------|-------------------------------------------------------------|--------------------------|
| `tile_runs` | **built** — Phase 0 (outer); R1 widens the host run mapping to h/w (same kernels); R2 compiles in `mask_padding_block`; R4 is the N-entry common-RT table (+ empties dropped on host); R5 is dtype byte sizes | `dim_alignment == "tile_aligned"` (every output tile is exactly one input tile) | `block_tiles` consecutive output pages | **minimum**: each kept input tile crosses DRAM once (read straight into its output slot), each output tile once; zero cross-core traffic. An input passed twice is read once per occurrence (contract) | per block: one reader `cb_reserve_back`/`cb_push_back`, one writer `cb_wait_front`/`cb_pop_front`, one read barrier (pipeline drain), one `noc_async_writes_flushed`; with `mask_padding`: one zero-fill barrier per block that holds a masked tile. Regime adds no term. |
| `assemble` | **deferred** to R3 — it serves only `dim_alignment == non_aligned` cells, which Phase 0's SUPPORTED excludes; Phase 0 builds everything it layers on (output-page split, `cb_output_tiles`, `writer_tiles`, the common-RT input table, the mask block op) so R3 adds one reader kernel and one CB | `dim_alignment == "non_aligned"` | `block_tiles` consecutive output pages; per output tile: ≤ 1 **base** source tile read into the output slot (the first contribution when its input starts on a tile boundary along dim: `off_k % 32 == 0`, i.e. shift 0) + extra source tiles read into `cb_staging_tiles`, then copied by face rows (h) / column segments (w) | output tiles once; whole-mapped input tiles once; a source tile of a **shifted** input that straddles two output tiles is read once per output tile it feeds (≤ 2×). On every gated perf shape the delta is **0** (decode KV append: the new token is one source tile feeding one output tile); on gated regression shapes ≤ 1 extra tile read per (group, inner): 5 tiles in total over `w_seam` (2), `rank1` (1), `w_three_partial` (2) | per block, on top of `tile_runs`' terms: one local-copy barrier and one zero-fill barrier; one extra read barrier per staging flush (none for two-input blocks). |
| `assemble_sliding` | **deferred** — positive reason: no gated or perf shape has a shifted input spanning more than one output tile per (group, inner) except three regression items (≤ 1 tile per (group, inner)), so the bytes it saves there are 5 tiles (10 KiB) in total; `assemble`'s output-page walk and slot layout stay unchanged underneath it | `assemble` predicate and some shifted input spans > 1 output tile along dim | `block_tiles` output tiles consecutive **along `cat`** at fixed (group, inner); the straddled source tile stays resident from one output tile to the next (sliding window) | ≈ minimum: each source tile read once per block (one re-read per block boundary) | removes `(B−1)/B` of the straddle re-reads; needs the writer to walk a strided page sequence (start, stride `inner`) instead of a contiguous range |
| `tile_runs_shift_free` | **deferred** — positive reason: `assemble` already classifies every tile of these cats as whole (shift 0) and moves the identical bytes; the only delta is per-tile RISC classification, and the variant selection is pinned to the tags | `non_aligned` but every kept input's `off_k % 32 == 0` (only the last input partial, or one input) | as `tile_runs`, with along-dim masking enabled | identical to `assemble` on these shapes | — |
| `read_once_repeated_input` | **rejected** — superseded by `tile_runs` reading each occurrence; the contract requires an input passed twice to be read twice, and the only such call (Qwen3 rotary table, float32, ≤ 8 tiles) is not a perf shape | the same tensor appears more than once | — | would save one read of the repeated tensor | — |
| `multi_page_transfer` | **rejected** — structurally unreachable: a run's consecutive pages sit in different DRAM banks; the page is the largest contiguous unit (catalog `tile_reorder`: whole-page transfers are the fast unit) | — | — | — | — |
| `split_by_input` | **rejected** — identical bytes to the output-page split, but per-core load follows input sizes (unet 640 vs 320 channels) and each core's writes are non-contiguous; superseded by the output-page split, balanced by construction | — | — | minimum | — |
| `rm_roundtrip` (untilize → row-major concat → tilize; stock ttnn.concat's non-aligned path) | **rejected** (dead end) — four programs, an intermediate DRAM tensor, bfloat16 bits changed by the unpacker/packer (−0.0/subnormals → +0.0, NaN → ±inf); forbidden by the contract; superseded by `assemble` | — | — | 3× input and 3× output DRAM crossings | — |
| `zero_padding_direct_dram` (write valid face rows from L1 and padding from `MEM_ZEROS` straight to DRAM) | **rejected** — 5–6 DRAM write transactions per masked tile instead of one; superseded by masking in L1 (`mask_padding_block`) | — | — | same bytes, 5–6× the write transactions on masked tiles | — |
| `compute_kernel_shift` (rows/cols moved as 16-bit integers through unpack/pack) | **rejected** — allowed by the contract but adds a third kernel, a CB hop and an unpack/pack pass per tile for what the reader does with face-row NoC copies; superseded by `assemble` | — | — | same DRAM bytes, one extra L1 round trip per tile | — |

`tile_runs` is the only regime Phase 0 builds; within its domain no other regime applies because every output tile *is* one input tile (no shift exists to assemble), and the minimum is reached.

**Regime-pinned tests** (selection is a pure function of the tags, never of the grid): the golden cells pin each path — `unet_skip`, `bool_mask_stack`, `fp8_expert_stack` (tile_runs, outer, mask off; Phase 0), `rotary_q`, `kv_append_chunk`, `mla_q`, `rows_wide` (tile_runs h/w; R1), `rotary_q_decode`, `rotary_q_15`, `mask_stack_15`, `test_padding_never_leaks[outer_partial]` (tile_runs, mask on; R2), `kv_append_decode`, `kv_append_15`, `phi2_kv_decode` (assemble h), `phi2_rotate_half`, `gptj_rotary_stack`, `input_ids` (assemble w; R3/R5).

### Traffic ranking

| Candidate split | Bytes per tier (DRAM / cross-core / local) | Verdict |
|-----------------|--------------------------------------------|---------|
| contiguous ranges of the folded `out_page` axis (chosen) | DRAM: each input tile once, each output tile once (tile_runs); no cross-core; one local zero / copy pass only on masked / assembled tiles | **minimum**; balanced by construction (±1 tile per core) |
| per input (core groups per input) | same DRAM bytes; no cross-core | tie on bytes; loses on balance and write contiguity → rejected (`split_by_input`) |
| per matrix / per `group` only | same DRAM bytes | tie on bytes; under-fills the grid on small cats (decode append: 8 heads) — subsumed by the `out_page` split, which cuts `group` too |
| "split the dependent axis and combine" | — | **no dependent axis exists**: no output element depends on more than one input element, so there is no combine to price; the cat axis is independent and splitting it is the chosen split |
| `assemble`, output-page walk (R3, chosen) vs along-`cat` sliding walk | page walk: straddled source tiles of shifted inputs ≤ 2× DRAM reads; sliding: ≈ 1× | page walk chosen (delta 0 on perf shapes); sliding is a deferred row |

**Operand-reuse check** (for the chosen split): every input varies along `out_page` (its tiles are distinct output tiles), so no operand is reuse-shared by the split and no broadcast row exists. The one exception — the same tensor passed twice — maps to distinct output tiles and is read per occurrence by contract (`read_once_repeated_input`, rejected).

**Stall-shadow check:**

| Waiting stage | Waits on | Independent work that could run in the window | Decision |
|---------------|----------|-----------------------------------------------|----------|
| reader `gather_block` read barrier | its own DRAM reads | the next block's DRAM reads (a free slot exists with depth 2) | default: one barrier per block; trid pipelining is a perf lamp (catalog `trid_double_issue`) |
| reader `mask_padding_block` | the data read (a whole-tile read overwrites the padding bytes) | zero-fill of padding is independent of the data only if the data read does not cover those bytes | default: whole-tile read, then zero; "read valid face rows only + zero-fill concurrently (disjoint bytes commute; bit moves, no FP order)" is a perf lamp |
| reader `shift_block` (R3) | extra source tiles' DRAM reads | zero-fill of along-dim padding rows not covered by the base read — none, the base read is whole-tile | stated; covered by the same lamp |
| writer `store_block` | `cb_output_tiles` pages from the reader | nothing — the writer owns no other work | stated |

### Block schedule

`tile_runs` (Phase 0, R1, R2, R4, R5):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    gather_block(block_idx);        // reader: block's input tiles -> cb_output_tiles slots
    mask_padding_block(block_idx);  // reader, only when mask_padding (CT): zero the across-dim padding
    store_block(block_idx);         // writer: block's slots -> consecutive output pages
}
```

`assemble` (R3, and every non-aligned cell of R4/R5):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    gather_sources_block(block_idx);  // reader: base tiles -> output slots, other source tiles -> cb_staging_tiles
    shift_block(block_idx);           // reader: copy each staged contribution's rows (h) / columns (w) into its slot
    mask_padding_block(block_idx);    // reader: zero along-dim end + across-dim padding of each output tile
    store_block(block_idx);           // writer: identical to tile_runs
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `gather_block` | `block_tiles` output pages (`last_block_extent` actual on the ragged last block) | the block's `cb_output_tiles` slots (reserved for the whole op) | one `cb_reserve_back(block_tiles)`; one `noc_async_read_page` per tile; **one** read barrier per block; input accessors built once per kernel (one per kept input, base address from common RT) |
| `mask_padding_block` | the tiles of the block that sit in the output's last tile row (rows ≥ `H_out mod 32`) or last tile column (cols ≥ `W_out mod 32`) | slots | row ranges: ≤ 3 `async_write_zeros` per tile; column ranges: per face row `fill_l1_range` (rows < valid rows only); **one** zero barrier per block containing a masked tile; compiled out when `mask_padding == 0` |
| `store_block` | `block_tiles` output pages | slots until popped | one `cb_wait_front(block_tiles)`; one `noc_async_write_page` per actual tile; one `noc_async_writes_flushed` before `cb_pop_front(block_tiles)`; one `noc_async_write_barrier` per kernel |
| `gather_sources_block` | `block_tiles` output pages; their sources | slots; staging region | one `cb_reserve_back(block_tiles)`; one DRAM read per source tile; **one** read barrier per block (plus one per staging flush) |
| `shift_block` | per output tile: its contributions (k, src tile, src range, dst start) | slots; staging until the copies retire | h: per contribution ≤ 3 segments × 2 faces of face-row NoC self-reads; w: per valid row ≤ 3 column segments (NoC self-read when offsets are 16 B-congruent, else RISC element copy); **one** local-copy barrier per block |

Mask/copy ordering inside `assemble`: a zero fill of bytes that a copy also writes (across-dim padding columns inside copied face rows) is issued only after that copy's barrier; zero fills of bytes no copy writes may share the copy barrier.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Grid synchronization** (`MIN_TILES_PER_CORE = 1`) | rotary_q prefill (256 tiles) and the decode append (64 tiles) give 1–3 tiles per core on 110 / 64 cores; a program's fixed cost grows with core count and stock on 110 cores is 3.54 us vs a 2.35 us floor | `MIN_TILES_PER_CORE ∈ {2, 4, 8}` on rotary_q, decode KV append, kv_first_update copy; report device time **and** trace time per call |
| **Overlap** (`BLOCK_TILES = 8`, depth 2) | kv_append_chunk gives ~10.5 tiles/core = one full block + a ragged one; a whole-assignment block serializes read and write per core, a smaller block overlaps them earlier | `BLOCK_TILES ∈ {4, 16}` at depth 2; whole assignment at depth 1; `BLOCK_TILES = 4`, depth 3 |
| Read pipelining across barriers | one barrier per block drains the read pipe; catalog `trid_double_issue` measured 1.11–1.63× at small CBs on one core | `set_read_trid` / `async_read_barrier_with_trid` (`local_copy_helpers_dataflow.hpp:147,158`): issue block i+1 before retiring block i |
| Bank stagger | `core_tiles` multiples of 8 start every core on bank 0 (`page % 8`), so the grid walks the banks in lockstep (catalog `bank_stagger`: 1.04–1.32× on BH) | rotate each core's issue order within a block by `core_idx mod 8` (writer likewise) |
| Core placement | default row-wise core order over the grid (catalog `noc_placement`: row/diagonal lines beat a column line 2.9×) | column-wise and diagonal orders when `num_cores` < grid |
| Masked-tile reads (R2) | rotary_q_decode tiles carry 1 valid row of 32: a whole-tile read plus a post-barrier zero pass is 31/32 wasted read bytes and a second barrier | read only the valid face rows (same in-tile offsets ⇒ DRAM-congruent) and zero-fill the rest concurrently, one barrier |
| Direct sub-tile reads (R3) | the decode append's extra (1 row) costs a 2 KiB staging read + a local copy round trip | read the contributing face rows straight from DRAM into the slot when `(shift × face_row_bytes) % 64 == 0` (always for 4-byte dtypes, even row shifts for bf16); staging otherwise |
| Assembly placement (R3) | the reader does DRAM reads + all local copies while the writer only writes | move `shift_block` / `mask_padding_block` to the writer (reader-only reads) on the decode append |

> **Status after Refinement 3** (decode KV append): "Direct sub-tile reads" and "Masked-tile reads" are built for
> `assemble` h — every DRAM-congruent contribution (incl. the base) is read straight into its rows of the slot, only
> its valid face rows / faces; non-congruent ones (odd bf16 shifts) stage only their rows. "Assembly placement" is
> built as host knobs `ASSEMBLE_ZEROS_ON_WRITER` (the writer issues the whole-face-row padding zeros) and
> `ASSEMBLE_SPLIT_READS` (the writer reads each tile's odd-numbered direct contributions; applied only when every core
> holds one block). "Grid synchronization" is a per-variant `MIN_TILES_PER_CORE` dict, measured and kept at 1 for
> `assemble` h (2 / 4 tiles per core: +22 % / +70 % device time). Measured beyond the lamps: trace time per call is
> dispatch-bound on per-core runtime args (an empty 64-core program: 2.52 µs with none, 4.66 µs with 8 per kernel),
> so every core now derives its range and walker state from its logical index and only common args are sent.

> **Status after Refinement 4** (whole-tile prefill cats, `tile_runs`):
> - **"Core placement"**: built as a bank-affine split (host knob `AFFINE_SPLIT`, a CT variant). With a DRAM output, each
>   DRAM column's pages go to the worker columns just east of it, so NoC1 writes never wrap to the far column. It is
>   applied when every input page sits in its output page's bank: kv_append_chunk −6.7 %, unet_skip −5.8 %,
>   kv_first_update −7.6 %. It is gated off for 2-page-run w cats (rotary_q / rotary_k: forcing it measured +13 % /
>   +7 %, since each class's reads concentrate).
> - **"Overlap" + "Read pipelining across barriers"**: built as a trid pipeline (`HANDSHAKE_TILES` / `READ_AHEAD`),
>   measured flat to slower, and parked at the one-barrier-per-block loop.
> - **"Grid synchronization"**: measured on trace time; `MIN_TILES_PER_CORE` stays 1.
> - **"Bank stagger"**: not applicable — no measured shape starts its cores in bank lockstep.
> - **Rotary_q**: unchanged at ~3.0 µs. Its writes (NoC1 wrapping to the far column) and reads are nearly serialized
>   DRAM / NoC traffic over a ~0.8 µs launch / sync floor. A placement that shortens both directions at once needs a
>   NoC congestion model (tt-npe).

> **Status after Perf 1** (perf tournament; changelog.md → Perf 1):
> - **assemble_w** is rebuilt (`kernels/aten_cat_w_compose.hpp`); the `shift_block` / `mask_padding_block` description
>   above no longer applies along w. The padding and RISC-target face rows are zeroed over the NoC (from a scratch tile)
>   concurrently with the reads. The base and every whole-face-row segment are read straight from DRAM into their
>   destination faces. Only the other segments are staged, and they move by 16 B-congruent NoC self-reads or the RISC
>   column engine, which writes valid positions only. With one block per core the writer assembles tile rows 16..31
>   ("Assembly placement" along w) and writes tile by tile. Result: gptj_rotary_stack 9773 → 5004 ns,
>   phi2_rotate_half 3258 → 2684.
> - **"Masked-tile reads"** is built for tile_runs. Masked tiles read their valid face rows only, and the writer zeroes
>   the whole-face-row padding before its wait (on the default schedule; the parked pipeline still masks after its
>   barrier). Result: rotary_q_15 / rotary_q_decode −10 %.
> - Measured NULL: the assemble walker's issue cost on paged_kv_64, which is DRAM-bound.
> - Permanent `MaybeDeviceZoneScope` stage zones and the `ATEN_CAT_ABLATE` ablation hook are in every kernel.

> **Status after Perf 2** (perf tournament round 2; changelog.md → Perf 2):
> - **assemble_w** has no block-wide read barrier any more. Each tile's zeros and reads carry their own read transaction
>   id, and the tile is copied and pushed / written as soon as that id retires (`consume_tile`). The RISC column engine
>   copies 16-row face runs straight-line per column, a 1-column record without the segment walk, and a halfword-
>   misaligned interior as pair columns. Result (zone-free): gptj_rotary_stack 4993 -> 4341 ns, a 2-blocks-per-core
>   cell 24554 -> 19507, phi2_rotate_half 2683 -> 2499.
> - **assemble_h, odd decode step** ("Assembly placement", one block per core): the writer stages the odd-numbered
>   non-congruent contribution of <= 2 rows (the new row) into the never-reserved second block of `cb_output_tiles`
>   and RISC-copies it before its wait. Larger ones stay on the reader's NoC self-copy (measured: 15 rows on the writer
>   +28 / +39 %). kv_append_decode_odd 1934 -> 1790, phi2_kv_decode_odd 3052 -> 2841; even steps unchanged.
> - Measured and parked: an issue-time record / replay plan for assemble_w (in-op: gptj -2.8 %, inside the noise band;
>   phi2 -4.4 %); compile opt level (-Os / -O3: flat).
> - `ATEN_CAT_NO_ZONES` compiles the stage zones out for zone-free calibration against stock ops (the zones cost
>   10-15 % of a one-tile-per-core dispatch).

> **Status after Refinement 5** (zeros in every element of the output's tile padding):
> - **Partial-face-row zeros belong to the RISC that wrote the row.** A direct sub-tile read or a face-row copy writes
>   whole face rows, so it carries the source's padding columns (columns `valid_cols..` of the last face half) into the
>   slot. The RISC zero fill of those columns must follow it in the same RISC's program order.
> - With `writer_shares` (assemble_h, one block per core) the writer's odd contributions are written on the writer's own
>   barrier, which is not ordered with the reader. So the reader zeroing every valid row raced them, and the inputs'
>   padding fill leaked into the output (h cats with several inputs and a partial last tile column: 1–49 elements per
>   call).
> - Each RISC now zeroes the partial columns of its own rows after its own barrier. The writer does it before its wait,
>   off the reader's path. Ownership is re-derived out of line (`aten_cat_common.hpp`
>   `fill_owned_partial_cols_block`), only for an output with partial face rows, so the visitors' hot loops are
>   unchanged.
> - Every other regime already had one owner per row: tile_runs and multi-block assemble_h (the reader writes every
>   row), and assemble_w (rows split by face half, valid positions only).

Catalog entries that set knobs: `double_buffer` → `BLOCK_TILES` (4–8 per barrier) and `CB_DEPTH_BLOCKS = 2`; `tile_reorder` → one whole tile per NoC transaction; `noc_placement` → reader NoC0 / writer NoC1 (descriptor defaults) and row-wise cores; `trid_double_issue`, `bank_stagger` → lamps above; `width_split` → split the folded page axis (never a single tile row per core).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → L1 (`tile_runs`) | whole input tile (2 / 4 KiB), bits untouched | reader (NCRISC, NoC0): `noc_async_read_page(page, in_acc[k], slot)` straight into the `cb_output_tiles` slot it becomes | input page = `g · run_k + i` from the run walker |
| L1 mask | same slot | `Noc::async_write_zeros` for face-row ranges; `fill_l1_range<E>` for partial face rows | after the data barrier; CT `mask_padding` |
| DRAM → L1 (`assemble`) | whole source tiles | base → output slot; extras → `cb_staging_tiles` | one barrier for the block |
| L1 → L1 (`assemble`) | face rows (h) / column segments (w) | NoC self-read (`get_noc_addr(local_l1)` / `local_addr()`) on NoC0, or RISC element copy when offsets are not 16 B-congruent | then zero fills; then push |
| reader → writer | `cb_output_tiles` pages | push / wait in nominal `block_tiles` quanta | single producer (reader), single consumer (writer) |
| L1 → DRAM / L1 out | whole output tile | writer (BRISC, NoC1): `noc_async_write_page(out_page, out_acc, slot)` | consecutive output pages; flush before pop |

No Tensix-to-Tensix traffic in any built or deferred regime (no mcast, no semaphores). No compute kernel: nothing passes the unpacker/packer, so −0.0, subnormals, ±inf, NaN payloads and int32 bits are preserved by construction.

**TARGET axes as unlocks** (the placement axis is absent from TARGET: inputs are DRAM interleaved; sharded inputs / outputs are a ValueError, so no physical-shard scheme exists):

| TARGET value | Refinement | Class | What changes |
|--------------|------------|-------|--------------|
| `cat_dim` h, w | R1 | knob-turn | host run mapping (`group`, `run_k`) per the Axes table; kernels unchanged |
| `alignment` non_aligned | R2 | knob-turn (adds `mask_padding_block`; loop nest unchanged) | CT `mask_padding`; RT last-tile valid rows / cols and per-core (ht0, wt0) |
| `dim_alignment` non_aligned | R3 | new regime `assemble` (reader variant + `cb_staging_tiles`); split, writer, output CB unchanged | the selection function |
| `n_inputs` many, one | R4 | knob-turn | common-RT table length N ≤ 64 (kernels read N at runtime); empties dropped on host; one input = a copy (tile_runs N = 1, or `assemble` when non-aligned) |
| `dtype` float32, int32 | R5 | knob-turn | CT `tile_bytes` 4096, `face_row_bytes` 64, `elem_bytes` 4 |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile (page); a block = `block_tiles` consecutive output pages |
| Grid | `device.compute_with_storage_grid_size()`; `num_cores = min(grid.x · grid.y, ceil(total_out_tiles / MIN_TILES_PER_CORE))`; cores enumerated **row-wise** |
| Per-core work | contiguous range `[start_page, start_page + core_tiles)`; `core_tiles = ⌊total/num_cores⌋ + (core_idx < total mod num_cores)`; every used core gets ≥ 1 tile |
| Remainder | ragged per core (±1 tile) and ragged last block (`last_block_extent = core_tiles − (num_blocks_this_core − 1) · block_tiles`); pushes/pops stay nominal |

### Host geometry (single function, Phase 0; `ceil` and per-image everywhere)

Normalize: drop empties; a rank-1 `(W,)` becomes `(1, W)` and `d → 1`. Let `R = rank`, `H = S_out[R−2]`, `W = S_out[R−1]`, `Ht = ceil(H/32)`, `Wt = ceil(W/32)`, `V = ∏ S_out[0:R−2]` (each `(…, H, W)` image is tile-padded independently, so a tile-row count is `V · Ht`, never `floor(V·H/32)`).

| Regime / cat_dim | `group_count` | per input k | output page ↔ input page |
|------------------|---------------|-------------|--------------------------|
| tile_runs, outer | `∏ S[0:d]` | `run_k = S_k[d] · ∏ S[d+1:R−2] · Ht · Wt` | `p = g·run_out + prefix_k + i` ↔ `g·run_k + i`, `0 ≤ i < run_k` |
| tile_runs, h | `V` | `run_k = (H_k/32) · Wt` | same |
| tile_runs, w | `V · Ht` | `run_k = W_k/32` | same |
| assemble, h | `V` | `along_k = H_k`, `off_k = Σ_{j<k} along_j`, `in_along_tiles_k = ceil(H_k/32)`; `inner = Wt`, `out_along_tiles = Ht` | `p = (g·out_along_tiles + t)·inner + j`; source `(k, t_src)` ↔ `(g·in_along_tiles_k + t_src)·inner + j` |
| assemble, w | `V · Ht` | `along_k = W_k`, `off_k`, `in_along_tiles_k = ceil(W_k/32)`; `inner = 1`, `out_along_tiles = Wt` | same |

`run_out = Σ_k run_k`, `total_out_tiles = group_count · run_out` (tile_runs) or `group_count · out_along_tiles · inner` (assemble); both equal `V · Ht · Wt`.

Per output tile, valid rows `= min(32, H − 32·ht)` and valid cols `= min(32, W − 32·wt)` with `wt = p mod Wt`, `ht = ⌊p / Wt⌋ mod Ht` — the single mask rule for every regime (it also covers the output's end along `dim` in `assemble`).

Per-core walker state is computed on host (no division per tile on device): tile_runs `(g0, k0, i0)` from `start_page`; assemble `(g0, t0, j0)`; mask `(ht0, wt0)`. The device advances them incrementally (`i++ → k++ → g++`).

`assemble` contributions to output tile `t` (along-dim elements `[32t, min(32t+32, total_along))`): every input `k` with `[off_k, off_k + along_k)` overlapping, source elements `[max(32t, off_k) − off_k, min(32t+32, off_k+along_k) − off_k)` → ≤ 2 source tiles, destination start `max(32t, off_k) − 32t`. Tile classification: **whole** = one contribution, one source tile, shift 0 and it covers every valid position; otherwise **assembled**. The first contribution is the **base** iff `off_k % 32 == 0`.

### Program-cache contract

| Quantity | Where | Varies with sizes along dim? |
|----------|-------|------------------------------|
| kernel sources, CT args, CB sizes | descriptor (hashed) | **no** (dtype + regime flags only) |
| core ranges | descriptor (hashed) | only through `total_out_tiles` (the decode append changes it once per 32 steps) |
| per-core record (start page, tile count, walker + mask init) | unique RT (fixed length per regime) | values only |
| `[N, (addr_k, size_k[, off_k]) × N]`, out address, `H/W` valid counts, geometry | common RT | values only (length fixed by N) |

So a second call with the same specs hits the program cache and reads that call's tensors (runtime args are re-applied on every hit, `program_descriptors.cpp:187-209`), and the decode append builds its kernels once.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_output_tiles` | 0 | `tile_bytes` (`output.buffer_page_size()`) | `CB_DEPTH_BLOCKS × BLOCK_TILES` | spans `out_page` (`block_tiles` per block × depth); streams over `group`, `cat`, `inner` | output dtype (bf16 / f32 / i32) — a dataflow-only payload, never in DEST | reader | writer | whole kernel |
| `cb_staging_tiles` (R3, `assemble` only) | 1 | `tile_bytes` | `STAGING_SOURCES_PER_TILE × BLOCK_TILES` | spans the non-base source tiles of one block; streams over every tile axis | input dtype | reader | reader (private scratch: written by DRAM reads, read by the same kernel's copies; no cross-kernel handshake) | inside one `gather_sources_block` → `shift_block` pass |

The full ledger (capacity vs live set, axis accounting, sharing) is `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `gather_block` | `block_tiles` pages (`last_block_extent` actual) | no (raw dataflow; see API Mapping) | inputs in DRAM | `cb_output_tiles`, reserve `block_tiles` | slots filled, not yet pushed |
| 2 | `mask_padding_block` (CT `mask_padding`) | masked tiles of the block | `fill_l1_range`, `Noc::async_write_zeros` | `cb_output_tiles` (reserved) | `cb_output_tiles` | reader pushes `block_tiles` |
| 3 | `store_block` | `block_tiles` pages | no (raw dataflow) | `cb_output_tiles`, wait `block_tiles` | output in DRAM / L1 | popped `block_tiles` after flush |
| 1' | `gather_sources_block` (R3) | `block_tiles` output tiles + sources | no (raw dataflow) | inputs in DRAM | `cb_output_tiles` (reserve `block_tiles`), `cb_staging_tiles` (private region) | slots hold base tiles; staging holds extras |
| 2' | `shift_block` (R3) | per output tile, its contributions | `local_addr` / `read_with_state` (local copy helpers) | `cb_staging_tiles` | `cb_output_tiles` (reserved) | staging free for the next block |
| 3' | `mask_padding_block` (R3) | every output tile of the block | `fill_l1_range`, `Noc::async_write_zeros` | `cb_output_tiles` | `cb_output_tiles` | reader pushes `block_tiles` |
| 4' | `store_block` | as #3 | — | — | — | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `gather_block`, `gather_sources_block` | raw_api | `noc_async_read_page` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1241` | `(page_id, in_acc[k], l1_slot)` | — | `cb_output_tiles` / `cb_staging_tiles` | count per block = `block_tiles` |
| (accessors) | raw_api | `TensorAccessor(args, base_addr, page_size)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:96` | one `TensorAccessorArgs` spec (CT) shared by all inputs; per-input `base_addr` from common RT | — | — | — |
| `gather_block` | raw_api | `cb_reserve_back` / `get_write_ptr` / `cb_push_back` | `dataflow_api.h:406`, `:325`, `:208` | nominal `block_tiles` | — | `cb_output_tiles` | `block_tiles` |
| `gather_block` | raw_api | `noc_async_read_barrier` | `dataflow_api.h:1919` | once per block | — | — | per-block frequency |
| `mask_padding_block` | helper | `Noc::async_write_zeros` + `write_zeros_l1_barrier` | `tt_metal/hw/inc/api/dataflow/noc.h:826`, `:881` (impl `tt_metal/hw/inc/internal/tt-1xx/noc_zero_l1.inl:13`) | `(CoreLocalMem / CB, size_bytes, {.offset_bytes})`, 16 B-aligned starts (face-row boundaries) | `cb_output_tiles` | `cb_output_tiles` | — |
| `mask_padding_block` | helper | `dataflow_kernel_lib::fill_l1_range<elem_bytes>` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:92` | `(addr, n_bytes, 0)` per partial face row | `cb_output_tiles` | `cb_output_tiles` | — |
| `shift_block` | helper | `dataflow_kernel_lib::local_addr` (+ `set_read_state` / `read_with_state` for repeated same-size copies) | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57`, `:75`, `:95` | self-aimed L1→L1 read, face-row sizes ≤ `NOC_MAX_BURST_SIZE` | `cb_staging_tiles` | `cb_output_tiles` | — |
| `store_block` | raw_api | `cb_wait_front` / `get_read_ptr` / `cb_pop_front` | `dataflow_api.h:479`, `:346`, `:260` | nominal `block_tiles` | `cb_output_tiles` | — | `block_tiles` |
| `store_block` | raw_api | `noc_async_write_page` | `dataflow_api.h:1416` | `(out_page, out_acc, l1_slot)` | `cb_output_tiles` | output tensor | count per block = actual extent |
| `store_block` | raw_api | `noc_async_writes_flushed` / `noc_async_write_barrier` | `dataflow_api.h:1978`, `:1949` | flush per block, barrier per kernel | — | — | per-block frequency |

**Helpers considered and rejected** (for every `raw_api` row above):

| Candidate | Mismatch (file:line) | Why it cannot express the shape |
|-----------|----------------------|----------------------------------|
| compute `tilize` / `untilize` / `copy` (eltwise) helpers | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp`, `untilize_helpers.hpp`, `eltwise_convenience.hpp` | they move data through the unpacker/packer as floats — the contract forbids it (bfloat16 −0.0 / subnormals → +0.0, NaN → ±inf; float32 through 19-bit source registers); a cat has no compute phase to host them |
| `read_sticks_for_tilize` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp:88` | reads row-major sticks for tilization; inputs here are TILE pages |
| `McastArgs` / `ttnn.Mcast` | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp` | no operand is shared across cores (operand-reuse check) |
| `prepare_zero_tile` / `zero_tile` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:52,64` | zero a whole DFB entry; masks zero sub-ranges of a tile that still holds data |

There is no kernel-library helper that gathers interleaved pages into a CB or writes CB pages to interleaved pages; the raw page APIs are the block operation's body. The gap is recorded: a `gather_pages(cb, accessor, page_walker, n)` / `store_pages(cb, accessor, start, n)` dataflow helper would cover `gather_block` / `store_block`.

`compute_kernel_hw_startup()` is not applicable: the program has no compute kernel.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Input padding leaking into the output | every input tile's padding holds NaN (goldens) / stale results; a whole-tile copy carries it | `tile_runs` with `alignment == non_aligned` compiles `mask_padding_block`; `assemble` always masks; the mask rule uses the **output's** H/W per tile |
| Output padding never written | the output buffer is uninitialized (`test_padding_never_leaks` pre-fills it with −inf) | every output page is written exactly once as a whole tile; masks zero every byte outside the logical region |
| One input returned as the input | stock `ttnn.concat` returns its input | always allocate a new output and run the program (N = 1 is a copy) |
| Empty inputs | `(0,)` and `(…, 0, …)` have no buffer (address 0) | dropped on host before geometry, RT args and the `generic_op` io list |
| CB ring wrap on ragged blocks | `core_tiles` is rarely a multiple of `block_tiles` (unet: 17/18 tiles per core) | push/pop nominal `block_tiles`; move only `last_block_extent` |
| Program-cache hit with stale or mis-sized args | the hash ignores RT values and per-core list lengths | fixed-length per-core record; variable per-input table in common RT; descriptor rebuilt every call |
| Shape-derived values compiled into kernels | a KV cache grows one row per decode step | sizes, offsets, run lengths, `total_out_tiles` are RT; `BLOCK_TILES` is a constant; CB sizes are dtype-only |
| Repeated input (`cat((freqs, freqs))`) | the same buffer twice | two table entries with the same address; read per occurrence; pass the tensor once in the `generic_op` io list |
| Rank-1 inputs | `(W,)` tiles as `[32, ceil32(W)]` | host views it as `(1, W)`; H = 1 → 31 padding rows masked |
| Assemble: copies over across-dim padding | h-shift face-row copies include padding columns of a partial last tile column | zero those columns **after** the copy barrier |
| Assemble: base-tile garbage | the base read brings the input's own padding rows/cols | contributions overwrite every valid position; the mask zeroes the rest; a position is either copied or zeroed, never left as read |
| Assemble: w shifts at non-congruent offsets | a 2-byte shift is illegal for a NoC L1 copy (mod-16 rule) | RISC element copy for those segments; NoC copy (or whole-face copy) only when congruent |
| bf16 NaN canonicalization | any float path rewrites NaN payloads / signs | no unpacker/packer anywhere; bytes only |
| Inputs with mixed buffer types | one shared accessor spec | all kept inputs share a buffer type, else `UnsupportedAxisValue` |
