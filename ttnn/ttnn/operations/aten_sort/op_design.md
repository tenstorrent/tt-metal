# Operation Design: aten_sort

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (data movement + SFPU compare-exchange network), one program per call |
| Goal | `torch.sort(x, dim, descending, stable=True)` (mode `"sort"`) and `torch.topk(x, k, dim, largest, sorted)` (mode `"topk"`) on device tensors, returning `(values, indices)` in torch's order with the values bit for bit, both outputs from one program. |
| Math | per line `L` (the elements of `x` sharing every index but `dim`): `perm = argsort_stable(key(L))` over the total order `(key, position)`; `values[..., j, ...] = L[perm[j]]` (x's bits), `indices[..., j, ...] = perm[j]`; topk keeps `j < k` of the `largest`-direction order. `key`: `-inf < finite < +inf < NaN`, `-0.0 == +0.0`, every NaN equal; ties by ascending position in both directions. |
| References | `tt_metal/hw/inc/api/compute/topk.h` (bitonic network on a 2-tile slab), `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_topk.h` (its LLK), `tt_metal/hw/inc/api/compute/transpose_dest.h` + `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_transpose_dest.h` (lossless 32-bit in-DEST transpose), `ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp` (position tiles), `ttnn/cpp/ttnn/kernel_lib/mcast/` (R5), `eval/golden_tests/aten_sort/{feature_spec,helpers,test_regression}.py`, `eval/op_template.py`, `.claude/references/{blocking-model,l1-footprint-discipline,ttnn-cb-memory-fundamentals}.md`, perf catalog `ttnn/ttnn/operations/examples/master.md` (entries cited per knob below) |

**Phase 0 scope (SUPPORTED):** dtype float32, layout TILE, mode sort, order ascending, dim_kind last,
alignment tile_aligned, row_length short. Every later TARGET value has a home in the regime table and the
Refinement map below; nothing in Phase 0 is built in a way that a later refinement must replace.

> **Verifier note (Phase 0 sign-off).** The implementation built R1 (order descending) and R3 (alignment non_aligned)
> into every regime (the `DESCENDING` compile-time flag; the per-element sentinel test on a partial last tile, whose
> sentinels restore to (0, 0) and so zero the outputs' padding columns). The verifier promoted both into SUPPORTED on
> golden + stress evidence; the remaining refinement queue is `op_requirements.md`, which supersedes the R-numbering of
> the Refinement map below.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | bfloat16 / float32 / int32, TILE, DRAM interleaved, rank 1..8, no dim of size 0 | — | shape/dtype → CT; buffer address → RT |
| `mode` | `str` | yes (kw) | `"sort"`, `"topk"` | — | CT (program variant) |
| `dim` | `int` | no | `-rank <= dim < rank`; canonicalized `d = dim % rank` before any tag or support check | `-1` | CT (`d`, `n = x.shape[d]`) |
| `k` | `int` (not `bool`) | topk only | `1 <= k <= x.shape[d]`; must be `None` for sort | `None` | CT |
| `descending` | `bool` | sort only | `True/False`; must be `False` for topk | `False` | CT (order) |
| `largest` | `bool` | topk only | `True/False`; must be `True` for sort | `True` | CT (order) |
| `sorted` | `bool` | topk only | `True/False`; must be `True` for sort; `False` accepts sorted output | `True` | CT |
| `memory_config` | `ttnn.MemoryConfig` | no | interleaved only (sharded → `ValueError`) | DRAM interleaved | output placement (buffer address is a runtime arg) |

`order = "descending"` iff (`mode == "sort"` and `descending`) or (`mode == "topk"` and `largest`); a topk of the
k largest runs the descending comparator.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank 1..8, every dim ≥ 1. Rank 1 `(n,)` is held as one padded row `(1, n)`: one tile row with 1 valid row. |
| Dtype | float32 (Phase 0); bfloat16, int32 later (R4) |
| Layout | TILE (ROW_MAJOR is a support refusal, never a `ValueError`) |
| Memory | DRAM interleaved. Its tile padding holds garbage (golden tests: the value that wins if read). Nothing in the padding is ever sorted in, selected or copied out. |

### Output

| Property | Value |
|----------|-------|
| Shape | sort: `x.shape`; topk: `x.shape` with `k` at `d` |
| Dtype | values: `x.dtype` (bit-exact copies of x's elements); indices: int32 |
| Layout | TILE |
| Memory | `memory_config` (default `ttnn.DRAM_MEMORY_CONFIG`), interleaved, new buffers. **Every tile-padding element of both outputs is written as 0.** |

## Registry Model and Validation

| Item | Specification |
|------|---------------|
| `INPUT_TAGGERS` | Copied verbatim from the task (`TILE = 32`, `LONG_ROW_TILES = 64`, `_dim`, `tag_mode`, `tag_dim_kind`, `tag_alignment`, `tag_row_length`), declared in this order over `inputs = (mode, tuple(x.shape), dim, k)`. |
| Pinned axes | `dtype = x.dtype`, `layout = x.layout`, `order` as defined under Parameters. |
| `SUPPORTED` (Phase 0) | `{"dtype": [float32], "layout": [TILE], "mode": ["sort"], "order": ["ascending"], "dim_kind": ["last"], "alignment": ["tile_aligned"], "row_length": ["short"]}` — the implementer writes it. |
| `EXCLUSIONS` | `[]` in Phase 0. |
| `INVALID` | Not declared in the op (lives in `feature_spec.py`, empty). |
| `validate()` order | 1. `mode` not in {"sort","topk"} → `ValueError`. 2. `x` not a `ttnn.Tensor` → `ValueError` (before reading any attribute). 3. `x.dtype` not in {bfloat16, float32, int32} → `ValueError`. 4. rank 0 or > 8, or any dim of size 0 → `ValueError`. 5. `dim` not an int or outside `[-rank, rank)` → `ValueError`. 6. `descending`/`largest`/`sorted` not a `bool` → `ValueError`. 7. sort with `k is not None`, `largest is False` or `sorted is False` → `ValueError`; topk with `descending is True` → `ValueError`. 8. topk: `k` None, not an int, a bool, `< 1` or `> x.shape[d]` → `ValueError`. 9. sharded `x` or sharded `memory_config` → `ValueError`. 10. tag (pinned axes + taggers) → `UnsupportedAxisValue` per SUPPORTED axis, then `ExcludedCell` (both from `ttnn.operations._op_contract`). Never `NotImplementedError` for a contract violation. |
| Entry point | `aten_sort(x, *, mode, dim=-1, k=None, descending=False, largest=True, sorted=True, memory_config=None)` calls `validate()` first, allocates both outputs (`ttnn.allocate_tensor_on_device`, positional args), builds the descriptor for the selected regime and dispatches exactly one `ttnn.generic_op`. No other ttnn op is called from Python. |
| Program cache | Everything shape-, mode-, order-, k-, sorted-dependent is a compile-time arg or define; only buffer addresses are runtime-arg *values* (generic_op hashes runtime-arg counts, not values — `ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:78-96`). A second identical call must hit the cache. |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

### Why the op's machinery looks the way it does (facts the scheme is built on)

| Fact | Source | Consequence for the scheme |
|------|--------|----------------------------|
| The SFPU bitonic primitives sort **down tile columns**: one call acts on a 2-tile *slab* (64 positions per column, 32 independent columns), value tiles at `idst, idst+1`, position tiles at `idst+2, idst+3`. | `topk.h:52` ("local sort is done across columns on 64 values spanning across 2 tiles"); `ckernel_sfpu_topk.h:486` (`dst_indices_offset = 128`) | A tile row's 32 lines are sorted **in parallel, one line per column**, after a tile transpose (dim last). The DEST residency unit is one slab. |
| The comparator-stable mode orders by value, then by the tracked index, under one fixed total order whatever direction a call runs in; the tie polarity comes from the **global** order. | `ckernel_sfpu_topk.h:609-642`, `:1288-1303`; `topk.h:26-28` | Alternating-direction bitonic merges are legal; stable by construction once keys are canonical and positions are unique. |
| `topk_merge(idst, m_iter=0, k=32)` is an elementwise compare-exchange of the two slab tiles (all 32 rows × 32 columns): `k_max=32`, `dist=min(32, 32<<0)=32`. | `ckernel_sfpu_topk.h:1235-1241`, `topk.h:133-162` | The **cross-tile** step of the network (tiles any distance apart, loaded as one slab). |
| `topk_local_sort(idst, idir, 5, 5, end_step=4, start_step=6)` runs steps 6..1 (distances 32,16,8,4,2,1) of phase 5 in one direction. `topk_local_sort(idst, idir, 5)` runs phases 0..5. | `ckernel_sfpu_topk.h:1095-1100`, `:1103-1187`; `topk.h:73-96` | The **in-slab** merge and the 64-element **local sort**. |
| `transpose_dest<transpose_of_faces=true, is_32bit=true>` transposes a 32-bit DEST tile losslessly (hi/lo 16-bit halves moved separately, zero flags preserved). | `llk_math_transpose_dest.h:36-141`, `:200-245`; LLK test `tests/python_tests/test_transpose_dest.py:54` ("Lossless transpose of 32-bit values in dest") | Float32 keys never pass the 19-bit source registers. |
| SFPSWAP orders 32-bit words by **sign and magnitude**; a float-mode SFPSTORE flushes denormal patterns. | task text; `ckernel_sfpu_topk.h:81-84` | Keys are **canonicalized** and moved as raw `Int32` words end to end (see Mechanism caps, Key Risks). |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `batch` (`x.shape[:d]` and, for dim last, `x.shape[:-2]`) | independent — lines in different matrices never interact | folded into `tile_row` (contiguous, identical treatment): `tensor_tile_rows = prod(shape[:-2]) · ceil(shape[-2]/32)` (rank 1: 1) | folded — carried by `block_tile_rows` | host | via `tile_row` | knob-turn |
| `tile_row` (32 lines of x per tile row) | independent — each line is sorted in isolation | `block_tile_rows` | `resident_sort`: `min(max(rows_g1, rows_g2), WORK_L1_BUDGET_BYTES // (2 · line_tiles_padded · TILE_BYTES))` (≥ 1; `rows_g*` from `split_work_to_cores`); `slab_sort`: 1 (the block *is* one DEST residency — mechanism cap) | host constant `WORK_L1_BUDGET_BYTES = 512 KiB` → CT arg `block_tile_rows`; every work-area page count and slab trip count derives from it | `ttnn.split_work_to_cores(grid, tensor_tile_rows, row_wise=True)` — contiguous tile-row ranges, all cores up to `min(tensor_tile_rows, grid)`; grid is a host parameter (`device.compute_with_storage_grid_size()`) | knob-turn |
| `line_lane` (the 32 lines inside one tile row = its 32 rows) | independent — but all 32 share every x tile | `TILE_HEIGHT` | 32 | tile format (fixed) | never split across cores — a core needs whole tiles, so splitting lanes re-reads every tile from DRAM once per core (`lane_split`, rejected) | none |
| `line_tile` (along `d`, in tiles: `tensor_line_tiles = ceil(n/32)`) | dependent — every output position depends on all `n` elements of its line | `line_tiles_padded` | `max(2, next_pow2(tensor_line_tiles))` ≤ 64 — the **whole padded line is resident** (coarsest possible; a bitonic network needs every element of the line) | host, from `x.shape[d]` → CT | not split: one core owns each whole line (Phase 0) | scheme-change: split across cores + merge (`line_split_short`, `long_line_*`) |

Derived data has the same axes and the same assignment: the generated position tiles, the canonical
keys and every network pass's output are blocked `block_tile_rows × line_tiles_padded × 32 lanes` on the
core that owns the tile rows. No stage in Phase 0 is collected on, or computed by, a designated core:
every core runs every stage on its own tile rows, start to finish.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_x_tiles`, `cb_pos_tiles` | `IN_DEPTH_SLABS` (one host constant for both) | 2 slabs = 4 tiles each | reader fetches slab `s+1` (and generates its position tiles) while compute canonicalizes/transposes/sorts slab `s`. Catalog `double_buffer`: compute-bound pipelines gain nothing from deeper input buffering, so 2 is the floor and the ceiling. |
| `cb_work_keys_{a,b}`, `cb_work_pos_{a,b}` | `WORK_BLOCKS` | 1 block (`block_tile_rows · line_tiles_padded` pages) | holds the resident line set across every network pass; a second block would let the next block's keys stage and reads overlap this block's passes (overlap lamp). |
| `cb_values_out`, `cb_indices_out` | `OUT_DEPTH_SLABS` | 2 slabs = 4 tiles each | writer scans/patches/writes slab `s` while compute emits slab `s+1`. |
| `cb_nan_fetch` | `NAN_FETCH_SLOTS` | 16 × 64 B | 16 outstanding DRAM face-row reads per barrier when restoring NaN payloads (catalog `double_buffer`: batch reads, one barrier). |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Topk network slab: 2 value tiles + 2 position tiles at `idst+2` (`ckernel_sfpu_topk.h:486`), 32-bit DEST, SyncHalf half = 4 tiles | tiles per DEST residency = 2 (one slab); one network step per residency for cross-slab steps | block operations are expressed per slab; `line_tiles_padded ≥ 2` | indices read from the wrong DEST tiles → indices detached from values |
| Bitonic network over a column of `32 · line_tiles_padded` positions | `line_tiles_padded` must be a power of 2 | `line_tiles_padded = max(2, next_pow2(tensor_line_tiles))`; positions `≥ n` become sentinels | partial merges leave lines unsorted (silently wrong order) |
| Resident work area | `block_tile_rows · line_tiles_padded ≤ WORK_L1_BUDGET_BYTES / (2 · TILE_BYTES) = 64` | `row_length == "short"` ⇒ `tensor_line_tiles ≤ 64` ⇒ `line_tiles_padded ≤ 64`; `block_tile_rows` from the formula above | L1 overflow (allocation error) — the long-line regimes exist instead |
| Position field `p' = 2·pos + negzero_bit` in a sign-magnitude 32-bit word, sentinel `SENT_POS = 0x7FFFFFFF` | `n` | host asserts `n < 2^30` (any real line is far below) | real positions collide with / exceed the sentinel |
| Stable-network value load/store mode must be raw 32-bit (`InstrModLoadStore::INT32`); float mode flushes denormal words (`ckernel_sfpu_topk.h:81-84`, value mode chosen at `:488`) | — (correctness of every key) | all compute CBs are `Int32` format with `fp32_dest_acc_en`; first Phase 0 step is the bit-identity probe (Key Risks #2) | subnormals tie with ±0 and come out as zero |
| NaN payload restore reads x by 64-B face rows (DRAM read alignment) | patch granularity | `cb_nan_fetch` slots 64-B aligned; one face-row read per patched element | misaligned NoC read returns the wrong bytes |
| topk merge/rebuild `k ∈ {4,8,16,32,64}` (`topk.h:125`, `:191`) — R2 | `topk_run_len` | `topk_run_len = 64` (slab tournament) for `k ≤ 64`; `k > 64` → `topk_via_sort` | wrong top-k |
| CB ring wrap (`ttnn-cb-memory-fundamentals.md`, Ring-Wrap Invariant) | push quanta | work area pushed/popped in exactly `block_tile_rows · line_tiles_padded` (= capacity) every time, ragged last block included; `cb_x_tiles` and the output CBs in quanta of 2 against capacity 4; `cb_pos_tiles` in the helper's 1-page quanta (any count closes the ring) | pointer walks past `fifo_limit` into neighbouring L1 |

### Regimes

Minimum, against the DRAM boundary: **x's `tensor_line_tiles` tiles per tile row cross DRAM once; values and
indices cross once each; zero cross-core traffic.**

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `slab_sort` | **built** (Phase 0) | `mode == "sort"` ∧ `dim_kind == "last"` ∧ `row_length == "short"` ∧ `line_tiles_padded == 2` (i.e. `n ≤ 64`) | 1 tile row × 2 tiles (one slab), one DEST residency: unpack → canonicalize → transpose → local sort 64 (global direction) → transpose back → restore → pack. No work area. | minimum. A tile row's whole line fits one DEST residency, so no L1 round trip exists beyond the streaming CBs. Sentinel tile (`n ≤ 32`) is not read. | Nothing to amortize at block level: the residency is capped at one slab, and the four inits per slab (copy, transpose, topk, transpose) cannot be hoisted because `transpose_dest` and the topk network overwrite each other's replay-buffer slots (Key Risks #1). CB handshakes are 4 per slab against a slab's ~10³-cycle network. |
| `resident_sort` | **built** (Phase 0) | same as above with `4 ≤ line_tiles_padded ≤ 64` | `block_tile_rows × line_tiles_padded` tiles (+ the same in positions) resident in the work area; network passes over all `block_tile_rows · line_tiles_padded / 2` slabs | DRAM minimum; core-local: the work area is read and written once per network pass, `num_passes = Σ_{P=6}^{L-1}(P-4) - 1` passes (`L = log2(32 · line_tiles_padded)`; 19 at 64 tiles, 1 at 4 tiles) — inherent to a log²-depth network whose slab is capped at 2 tiles. | Per pass: one ping-pong handshake + pipeline drain and one `topk_tile_init` / `copy_init`, amortized over `block_tile_rows · line_tiles_padded / 2` slabs; one reader fill per block. |
| `topk_select` | **built** (Refinement 3) — the perf-flagged MoE routing top-8; supersedes `topk_tournament` / `slab_sort` for k ≤ 8 | `mode == "topk"` ∧ `k ≤ 8` ∧ short ∧ last (any `n ≤ 2048`) | 1 tile row, one SyncFull DEST residency (8 × 32-bit tiles): the line streams through DEST tiles 0..3 in chunks of `min(4, tensor_line_tiles)` x tiles (copied raw, `transpose_dest` in place); per chunk, per bundle (8 lines × 4 row lanes), per 16-row group: canonicalize in registers (negative NaN → |w|; ascending: NaN → canonical, sign flipped), positions generated in registers, the LLK's unstable phases 0..2 (two 8-runs), half-cleaner + bitonic rebuild (the group's top 8), then half-cleaner + rebuild against the running top 8 (acc, DEST tiles 4..5, rows 0..7). Unstable `SFPSWAP` on raw INT32 words: topk's tie order is free and sign-and-magnitude order is the float order once negative NaNs are folded up; selected keys are x's words (no restore; the writer refetches every NaN). After the last chunk: rows ≥ k zeroed, tiles 4, 5 transposed back and packed. | DRAM minimum (x once, one output tile per tensor per tile row); zero L1 round trips of the line (no work area, no position tiles) | larger chunks are capped by DEST (4 x tiles + acc); more tile rows per core only add residencies |
| `topk_tournament` | **built** (Refinement 1; k ≤ 8 moved to `topk_select` in Refinement 3) — on top of `resident_sort`'s keys stage and its two network primitives (`tournament_cross_pass`: `cross_merge`, winner slot packed into the lower slab; `tournament_merge_pass`: `in_slab_merge`); columns ≥ k of the last output tile zeroed in DEST after restore (`zero_columns_tile`) | `mode == "topk"` ∧ `k ≤ 64` ∧ short ∧ last | as `resident_sort`; after the keys stage each slab is a sorted 64-run; `log2(line_tiles_padded/2)` tournament levels: two cross-tile compare-exchanges between slab pairs (max side keeps the top 64 as a bitonic run) + one in-slab merge of the winner; emit `ceil(k/32)` tiles | DRAM: x once, outputs `ceil(k/32)` tiles per tile row (the minimum). Fewer core-local round trips than a full sort (one per level). | same as `resident_sort`. `slab_sort` serves `line_tiles_padded == 2` topk unchanged (emit the first `ceil(k/32)` tiles). |
| `topk_via_sort` | **built** (Refinement 1) | `mode == "topk"` ∧ `k > 64` ∧ short | `resident_sort` + emit only the first `ceil(k/32)` tiles of each line | minimum | same as `resident_sort` |
| `line_split_short` | deferred (Refinement 3 met the MoE target with `topk_select` on one core per tile row instead: 31.3 → 6.5 µs; the split remains the next occupancy lever, see changelog) — the traffic ranking puts it strictly above the built tile-row regimes (adds cross-core run traffic, saves no DRAM byte); it buys only occupancy when `tensor_tile_rows < grid`, which is R2's MoE-routing perf target (`(1024,128)`, 32 tile rows on 110 cores). Reachable: each core runs the built keys stage + tournament on its slab range of a tile row, then the collector runs the same tournament on the gathered runs. | short ∧ `mode == "topk"` ∧ `tensor_tile_rows < grid_cores` (sort joins the predicate only if R2's measurement shows the merge exchange beating one core per tile row) | per core: `slabs_per_core` slabs of one tile row; collector: `cores_per_line` runs of `topk_run_len` rows | + cross-core: `cores_per_line × topk_run_len × 32 lanes × 8 B` per tile row (unicast writes into the collector's landing CB + one semaphore increment each) | larger per-core slab ranges: fewer runs to gather and merge; the grid-synchronization lamp governs `cores_per_line` |
| `long_line_topk` | **built** (Refinement 4; Refinement 6 for speed); realization below the Regimes table ("long_line_topk as built") — the per-core select is the column sort + a RISC k-way merge, not keys_block + the tournament | long ∧ `mode == "topk"` ∧ `k ≤ 64` | per core: a contiguous slice of `slice_tiles` source tiles of the line(s), read as valid rows only and packed into dense tiles; collector: `ceil(cores_per_line/32)` tiles of gathered runs | DRAM: x's **valid rows only** — below the whole-tile minimum; as built two 64-B face-row reads per source tile, one on each NoC (Refinement 6 measured one 1088-B span per tile slower: 5.2 MB at the DRAM bandwidth, 15.4 µs vs 11.3); outputs `ceil(k/32)` tiles. Cross-core: `cores_per_line × K × 8 B` per line (~28 KiB for the vocabulary at K = 32, 110 cores). | per core: dense tiles amortize the canonicalize/transpose/network per 1024 valid values instead of per 32 |
| `long_line_sort` | **built** (Refinement 2) for mode sort; realization below the Regimes table ("long_line_sort as built"); topk with `k > 64` on a long line takes it too (Refinement 4: the writer emits only output ranks < k) | long ∧ (`mode == "sort"` ∨ `k > 64`) | per core: a contiguous slice of ≤ 40 source tiles (fewer cores than that need: wider slices), valid row only, packed as `T_A` dense tiles and sorted as ONE sequence; after the exchange its bucket (+ a lead of < 32 low sentinels), sorted as one sequence in `T_C` tiles (runtime, power of 2) | DRAM: valid rows of x once; outputs: zero rows written first (in the sort's shadow), then each line's row once. Cross-core: every element once (bucket pulls), `G · 32` samples, splitters + table multicast, one 32-element chunk per core boundary. | fewer, fuller slices per core; the sample sort (`T_S` tiles on the coordinator) is the serial stage |
| `long_line_sort_merge_split` | rejected — superseded by `long_line_sort`: a bitonic merge-split across `P` cores moves every element over the NoC `log P (log P + 1)/2` times (28 at P = 128) against once for the splitter exchange; same DRAM | long ∧ sort | per core slice, pairwise merge-split rounds | + `log P (log P + 1)/2` × the line over the NoC | — |
| `gather_line_to_one_core` | rejected — superseded by `long_line_*`: the vocabulary's keys + positions (1.2 MB) exceed one core's L1 and the network would run on one core | long | whole line on one core | — | — |
| `lane_split` | rejected (dead end) — superseded by `resident_sort`: splitting the 32 lines of a tile row across `C` cores makes every core read every tile of that tile row, `C ×` the DRAM bytes | — | — | x crosses DRAM `C` times | — |
| `position_tiles_mcast` | rejected — position tiles are identical on every core (reuse-shared by construction of the split) but cost ~1024 RISC stores to generate locally and zero DRAM bytes; broadcasting them adds NoC traffic to save idle reader cycles | — | — | + NoC traffic | — |
| `fused_bf16_u16_keys` / `rank_stamped` network modes | rejected for float32 / int32 and for lines > 65535 — they carry bf16 values and u16 indices (`topk.h:68-69`, `:239-246`); float32 keys need all 32 bits and the vocabulary needs 18-bit positions | — | — | — | — |
| `virtual_sentinel_network` (non-power-of-2 tile counts without sentinel tiles) | deferred — saves < 2× compute only on lines whose tile count is not a power of 2; no perf-target line is (routing: 4 tiles; the vocabulary is R5's path), and every Phase 0 golden line is 2, 8 or 64 tiles. Reachable: replaces the sentinel tiles of the keys stage with skipped compare-exchanges in the network schedule. | short ∧ `tensor_line_tiles` not a power of 2 | `tensor_line_tiles` tiles | — | — |
| `down_columns` | **built** (Refinement 5, short lines; long lines on this walk: `long_merge_split`, Refinement 5b). Reuses every block operation **without the transposes** (the network already sorts down columns), including `topk_select` / `topk_tournament` / `topk_via_sort`; reader/writer walk a tile column; positions are rows computed from the SFPU lane id (no position tile); padding columns are garbage lines zeroed after restore in DEST (`zero_columns_tile`), ranks ≥ k of a topk zeroed by the writer (rows). `transpose_dest_init` is kept where the last dim transposes out: it re-records math replay slots 16..31, which the topk LLK merge needs fresh after a restore (measured). | `dim_kind == "second_last"` | `block_tile_cols × line_tiles_padded` | minimum (tile column reads are strided pages, whole tiles) | as `resident_sort` |
| `across_tiles` | **built** (Refinement 5, `n ≤ 64`; longer: `long_merge_split`, Refinement 5b). The network runs only cross-tile steps (each of the 1024 element positions of a tile is its own line, `n` tiles per line set), position = the index along `d`; no transposes, no in-tile steps: `keys_block` does phase 0 (distance 1) as a `cross_merge` of the slab's tile pair, `network_block` runs unchanged with the in-slab merge replaced by the pair's `cross_merge`, `emit_block` the last distance-1 step; directions are applied by which tile receives the max. topk = the sort's first `k` tiles. NaN payloads ride the position word (`p << 24` above a 24-bit sign + mantissa field), so restore is bit-exact and the writer has no NaN scan. | `dim_kind == "outer"` | `line_tiles_padded = max(2, next_pow2(n))` whole tiles × tile-position sets | minimum | as `resident_sort` |
| `long_merge_split` | **built** (Refinement 5b); realization below the Regimes table ("long_merge_split as built"). The `long_line_sort_merge_split` scheme rejected for the last dim, chosen here: a down-column / across unit's tiles are dense (32 / 1024 lines per tile, each with its own splitters), so a splitter exchange would move ragged per-lane buckets, while a whole-range exchange is one contiguous NoC read | long ∧ `dim_kind ∈ {second_last, outer}` | per core: a contiguous range of `split_tiles` (power of 2, 2..32) tiles of the unit's padded line `N`, resident; `N / split_tiles` cores per unit | DRAM minimum (whole tiles once). Cross-core: sort, `log2 P (log2 P + 1) / 2` whole-range pulls per core and unit; topk, `log2 P` pulls of a `SPLIT_TOPK_TILES` candidate run by the surviving lower cores | larger ranges: fewer exchanges but a longer local network (measured: the finest split the grid holds wins, 162 µs at 4-tile ranges vs 461 µs at 16 on (4096, 40) d0) |

**`long_line_sort` as built (Refinement 2).** Per round (one line per group of `G` consecutive cores; rank 0 coordinates):
1. *load*: valid row of each source tile of the core's slice (two 64-B face rows), source tile `t0 + 32 u + R` → row R of
   dense tile u; positions `p = 32 (t0 + 32 u + R) + C` computed per SFPU lane in canonicalize (`vConstTileId`), positions
   past the slice / past `n` become sentinels.
2. *block sort* (`aten_sort_compute.cpp`, `block_sort`): one sequence per block, ranks column-major (`j = c R + q`). Level 0 =
   the column network (odd lanes reversed); levels 1..5 = cross-column merges of 2, 4, .., 32 columns: the cross-column steps
   run on transposed tiles as ONE LLK phase (phase k-1 for level k ≤ 4, which leaves group 0 decreasing; phase 5 from step 5
   for level 5, global direction — pinned by `test_aten_sort_llk_probe.py`), then the in-column merge in the global direction
   with the lanes whose group runs the other way reversed (`reverse_lanes_slab`: key sign flip + position complement, an
   order-reversing involution). This is the design's `merge_columns_block`, realized with lane reversal instead of a
   lane-predicated comparator. `T = 2` runs every level in one DEST residency; `T ≥ 4` uses the aliased work area.
3. *regular samples*: 32 per core at local ranks `(i G + rank) m / (32 G)` (staggered by rank so the pooled samples cover
   `32 G` distinct quantiles) → the coordinator's sample block (+ semaphore); its compute sorts them; splitters = samples at
   ranks `32 b`, multicast (`ttnn.Mcast` / `McastArgs`).
4. *counts*: galloping lower bound of every splitter in the run → row `lo[0..G]` → coordinator table (+ semaphore) → multicast.
5. *bucket b*: from every core c the run ranks `[lo_c[b], lo_c[b+1])`, pulled by NoC reads in 16-B granules (neighbouring words
   → sentinels), preceded by `delta = g_b mod 32` low sentinels (`g_b = Σ_c lo_c[b]`), so the sorted block's rank 0 is the
   chunk-aligned output rank `g_b - delta`.
6. *write*: each core pushes the chunk holding the right neighbour's first ranks into its inbox (+ semaphore) and merges its
   own lead from the left; nan_patch; whole 32-element chunks of the line's row (two 64-B face rows per page per tensor).
Every bucket holds its 32 samples, so a lead (< 32) always comes from the left neighbour alone.

**`long_line_sort` for speed (Refinement 8, hf_topp 368.9 → 185 µs).** Same topology; what changed, step by step:
1. *load*: half 0 of every valid row on the reader's RISC (NoC 0), half 1 on the writer's (NoC 1), into the slab the reader
   names (`LONG_SORT_SPLIT_READS`, `long_line_topk`'s `read_half_slab_by_tile`); the zero rows start only once every core
   of the group loaded (`SEM_LOADED` + a 16-B multicast, the reader's `cb_zero_go` page to its writer): load max 43 → 12.5 µs.
3. *samples*: `s` per core fill a sorter's 2-tile block (36 at `G = 110`; more samples, a narrower bucket spread);
   ranks stepped by quotient / remainder (no 64-bit division per sample). `G · 32 > 2048`: TWO sorters (ranks 0 and
   `HALF = ceil(G / 2)`) each sort the samples of half the group (one 2-tile in-DEST block sort each, 36 µs, in parallel;
   one 4-tile sort was 93 µs); rank `HALF` writes its sorted half into rank 0's `cb_pool`, rank 0 multicasts both halves,
   every rank `b ≥ 1` finds splitter `b` (pool rank `s b`, the same splitter as before) by a co-rank binary search of the
   two halves and writes it into rank 0's splitter array (`SEM_SPLITTERS`), rank 0 multicasts the splitters.
4. *counts*: the writer's RISC searches splitters `[(G + 3) / 2, G)` while the reader searches `[1, (G + 3) / 2)`
   (`LONG_SORT_WRITER_ASSIST`, a reader → writer task CB; the position word is read only on a key tie): 26 → 13 µs.
5. *bucket*: every piece lands at a slot congruent to its source mod 16 B with exact bytes, placed greedily by alignment
   class (< 4 gap slots per piece, no granule neighbours: the fullest bucket fits 2 tiles, no 4-tile phase C sort); the
   plan in `cb_scratch`; the reader pulls the keys (NoC 0), the writer's RISC the positions (NoC 1): 37 → 11 µs.
6. *write*: the zero rows as 2 writes per page (face 1's rows ≥ h_valid and faces 2/3 are one span).
Parked knobs (measured, no win; correct, unit-tested both ways): the reader's zero-row help (two-ended page sharing:
its NoC 0 DRAM writes block it past the end of phase A), dynamic zero-page claims (keeps every writer busy until the
pool runs dry), the reader writing the last round's indices rows (the final writes are bound by the DRAM's small-write
rate). Bound now (median core 173 µs, max 185): the three 2-tile block sorts on the critical path (phase A 38, the
halves 36, phase C 37.5 µs: SFPU) and the zero rows' ~38 MB of DRAM writes (~140 µs after the gate), which overlap the
bucket pulls of a few cores (the tail).

> **Perf 1 note (supersedes the block-sort and zero-row details above where they differ; changelog.md "Perf 1").**
> The comparator-stable 64-sort of slab columns and the in-slab merge of EVERY regime, and the whole one-slab (T = 2)
> block sort of `long_line_sort`, run `kernels/aten_sort_net.h`'s compile-time-addressed SFPU passes (per-lane run
> directions without `reverse_lanes`, 9 slab transposes, SFPLE tie test); the LLK `topk_local_sort` remains only in the
> T >= 4 work-area block sort's cross-column levels. `long_line_topk` sorts its columns UNSTABLE on x's raw
> sign-magnitude words (topk's tie order is free) and its reader converts the slice's run to canonical pairs. The
> long sort's zero rows are shared reader (sub-units from the front, gated W1 + W3, NoC 0) / writer (pages from the
> back), and the bucket is pulled from both ends while they are pending; LONG_SORT_READER_ZERO_HELP and
> LONG_SORT_ZERO_CHUNK no longer exist.

> **Perf 2 note (supersedes the details above where they differ; changelog.md "Perf 2").**
> - `topk_select`'s work unit is HALF a tile row (x faces 0-1 / 2-3; second_last: faces h, 2 + h): each core reads,
>   selects (two SFPU bundles, two x tiles' halves per DEST tile: `aten_sort_sfpu.h` `select_chunk_half`) and writes
>   half a tile row; host defines FACE_SPLIT / FS_PERIOD / FS_LAST_VALID / FS_DOWN; the whole-row select deleted.
> - `long_line_topk`: compute 32-sorts each dense tile as it lands and REDUCES the slab's 32 column runs on the SFPU
>   (`reduce_top64`: 8 runs; k <= 32: `reduce_top32_one`, one run via lane-column levels; int32 keeps 32 runs); the
>   collector keeps the k best heads sorted and walks them (TK_WALK, group >= k) on a dedicated collector core whose two
>   RISCs split the tickets (TK_COLLECTOR_CORE, where it adds no round).
> - `long_line_sort`: the reader restages its run rank-linear (cb 29) while it waits for the sample pool; both RISCs
>   search it with a local-memory face-row index; the plan is fused with the pulls (each placed piece published and
>   pulled at once); the writer yields its zero rows to its output (output first), claims bucket pieces only once its
>   own zero rows are done, and the readers' last zero rows (W3) wait for a group barrier (SEM_PULLED). The zero rows
>   alone run at the DRAM write limit (~116-128 us on hf_topp), which is now the op's floor there.
> - Short lines (<= 64 tiles) are re-routed by the host after `sort_geometry` (`route_short_lines`) onto a split regime
>   where a cost rule over measured per-round costs predicts a win ON THIS GRID: the regime of a short cell now depends
>   on the grid (see below). Last dim, sort or topk k > 64 -> the new **`dense_row`** regime (one core per line: the
>   valid row in one dense slab, one-slab block sort + restore, the long writer; `aten_sort_dense_row_reader.cpp`);
>   topk k <= 64 -> `long_line_topk` (a group of 1); second_last / outer -> `long_merge_split` when every unit gets
>   >= 2 cores in one round (topk_select down a column is never routed: measured slower).
> - Full dense tiles are canonicalized by TTI code (`aten_sort_dense_canon.h`, Blackhole) instead of the sfpi version.

**`long_line_topk` as built (Refinement 4; Refinement 6 for speed).** `k ≤ 64` on a long line. Groups as `long_line_sort`
(`long_groups()`: `G = clamp(ceil(line_tiles / LONG_TOPK_SLICE_TILES), 1, grid)`, `LONG_TOPK_SLICE_TILES = 64` = one dense
slab, balanced contiguous slices, one line per group per round, rank 0 collects). Per round:
1. *load*: the slice's valid rows, one dense slab (64 source tiles, two 64-B face rows each) at a time. Split reads
   (`LONG_TOPK_SPLIT_READS`, Refinement 6): the scattered 64-B reads are bound by the DRAM endpoints' request rate per NoC,
   so the reader's RISC reads half 0 (columns 0..15) of every row on NoC 0 and the writer's RISC half 1 on NoC 1; the
   reader names the slab in a `cb_half_go` page, each dense tile's reads carry their own transaction id, and the reader
   pushes a dense tile to compute once both halves of it landed (the writer's `cb_half_done` page), so compute
   canonicalizes tile 0 while tile 1 is in flight. The reader stays `cb_x_tiles`' only producer.
2. *column sort* (compute, one DEST residency per slab): `canonicalize_dense_tile` per dense tile as it arrives
   (lane-computed positions; past the slice / the line → sentinels), then ONE 64-sort of every column in the global order
   — 32 sorted runs, no transposes.
3. *select* (reader RISC): the slice's first k canonical pairs from the 32 column runs and the running run of the
   slice's previous slabs — a loser tree whose nodes live in the RISC's local data memory (`SelectTree` / `select_first`,
   `aten_sort_dataflow_common.h`; one comparison per level per output; a 20-B-entry L1 heap cost ≈ 60 cycles per sift
   level), ping-pong staging runs. The design's "keys_block → tournament" would leave 32 per-lane runs that still need a
   cross-column merge (5 levels of transposes + in-slab merges on the SFPU, ≈ 29K cycles per slab); the RISC merge touches
   only `≈ 32 + k log 32` pairs.
4. *gather*: before its last select the worker takes a ticket — a NoC atomic increment-and-get on the collector's ticket
   counter of the round parity, its return address restored afterwards (the firmware does not reset it per program) —
   so tickets follow landing order; the k-run (k keys, k positions) is unicast into slot (round parity, ticket), then
   round + 1 into that slot's tag word after the write barrier. Round r's tickets on a parity start at `(r / 2) G`; a
   slot parity is reused two rounds later, after the collector's `SEM_FREE` increment (round r ≥ 2 takes its ticket only
   then, when every ticket of round r - 2 is taken; rounds 0 and 1 wait for the increment that says the tags and
   counters are zeroed).
5. *collect* (collector's writer RISC): polls the slots in ticket order, one tag at a time, offering each run's head to
   a max-heap of the k best heads so far (`HeadHeap` / `offer_head`, local memory; a run whose head is not among the
   first k heads cannot hold any of the first k pairs); after the last run, the loser tree over the ≤ k kept runs (their
   heads taken from the heap), restore on the RISC (`restore_pair`), NaN payloads refetched (`NanPatcher`), row r of each
   of the `ceil(k/32)` output pages written (columns ≥ k zero); zero rows of partial tile rows written after the first
   round's half reads.
Measured (HF vocabulary, k = 20): Refinement 4 52.1 µs on 110 cores; Refinement 6 31.4 µs on 75 cores. Timeline now:
valid-row reads end by ≈ 11.3 µs (the slowest core; the per-NoC DRAM request rate), compute ≈ 1.4 + 6.8 µs (canonicalize
of the second dense tile + the column sort), select 3.9 µs, gather 0.35 µs (last run lands ≈ 25 µs), collector ≈ 2.5 µs
of head offers behind the last arrival + 3.0 µs final merge + 1.0 µs restore / write (changelog.md, Refinement 6).

**`long_merge_split` as built (Refinement 5b).** A long line down a column (`x.shape[-2] > 2048`) or across more than 64
tiles of an outer dim. The unit (tile column / tile-position set) keeps its short-walk meaning; its padded line of `N`
tiles is split into ranges of `R` tiles over a group of `P = N / R` consecutive cores (`split_geometry()`: the finest
split the grid holds with every unit's group side by side, `R ≥` a slab or the topk run, `R ≤ SPLIT_MAX_TILES`; groups
take units round-robin). The short reader / compute / writer run it with a per-core tile base (runtime) and a unit step:
1. *load*: the range's whole tiles (strided pages), sentinel tiles past the line pushed unread.
2. *sort*: `keys_block` + the WHOLE line's network (`LOG2_LINE = log2(32 N)`) on the range, every run direction taken
   from the line tile index (`Geometry::dir_base`); its steps at a tile distance `D ≥ R` are `exchange_pass`: compute
   publishes its work area (a token on `cb_split_sync`, pushed by the packer after every earlier pack), the reader
   signals "ready" to the partner `rank ^ (D / R)`, waits for its "ready", pulls its whole range (keys, positions: two
   NoC reads, one barrier) into `cb_split_land_*`, signals "pulled", waits for its "pulled" and pushes the landing pages;
   both cores run the same tile-for-tile compare-exchange (`landed_exchange`) and keep their side (the lower range the
   min of an ascending run). One semaphore per partner bit counts that partner's events.
3. *topk* (candidate run `SPLIT_TOPK_TILES` = the output tiles rounded up to a power of 2 ≤ `R`): a tournament instead of
   the sort's cross-core phases. Every range is sorted (range r in the global order iff r is even); level j: the lower
   survivor pulls the upper's candidates (level 1: the last tiles of its opposite-sorted range), keeps the half-cleaner's
   winners and merges them in one direction (global iff bit j of its rank is clear; the last level's final in-slab merge
   is `emit_block`'s); the upper waits for the lower's ack (landing pages pushed without data) before reusing its work
   area. Only rank 0 emits.
4. *emit / write*: the range's slabs that hold output tiles; across tiles a NaN restores to `CANON_NAN` (positions are
   `2 p` words: no room for a payload), and the writer scans only the range's edge tile (NaN is the largest key: per
   lane the NaN ranks of a range are a suffix / prefix of it; an ascending range is emitted last slab first) and follows
   the lanes that were NaN.
Measured (p150b): (4096, 40) d0 sort 162 µs (64 cores, `R = 4`, 15 exchanges per core: ≈ 85 µs exchanges, of which pulls
≈ 33 µs), topk k = 5 59 µs; (100, 32, 64) d0 sort 127 µs, topk k = 5 108 µs; (16384, 32) d0 439 µs; (8192, 256) d0
1.10–1.18 ms (`R = 32`, 64 cores).

**Regime-selection function (host, exact):**

```
d = dim % rank; n = x.shape[d]
tensor_line_tiles = ceil(n / 32)            (dim_kind last / second_last);   n  (outer)
line_tiles_padded = max(2, next_pow2(tensor_line_tiles))
Phase 0: mode == "sort" and the cell is in SUPPORTED:
    slab_sort     if line_tiles_padded == 2
    resident_sort if 4 <= line_tiles_padded <= 64
```

Regime-pinned tests (both are in the Phase 0 gate and in the acceptance test): `slab_sort` — `(5, 64)`
(`test_padding_never_sorted_in[rows_only]`), `(32, 32)`, `(64, 64)`; `resident_sort` — `(64, 2048)`,
`(2, 50, 256)`, `(1, 2048)`, `(2, 50, 96)` (3 tiles → 4, one sentinel tile). The predicate depends only on
`n`, never on the grid, so the regime is identical on every device. **Perf 2:** `sort_geometry` is still grid-free,
but `create_program_descriptor` then applies `route_short_lines(geom, grid_cores, bf16)`: on a 110-core Blackhole
(1, 2048), (64, 2048) and (2, 50, 256) run `dense_row`, so `resident_sort` is exercised by the many-unit shapes
(e.g. (4096, 1024), (1024, 128)); the regime a short cell runs depends on the grid.

### Traffic ranking

Ranked by DRAM crossings per tensor first, cross-core traffic second, core-local L1 last. Occupancy is
not in this ranking (see Perf lamps).

| Rank | Candidate split | DRAM | Cross-core | Core-local | Verdict |
|------|-----------------|------|------------|------------|---------|
| 1 | **Tile rows across cores** (independent; one core owns whole lines) | x once, values once, indices once | 0 | `num_passes` round trips of the resident work area | **chosen** (`slab_sort`, `resident_sort`) |
| 2 | Line split across cores + merge (dependent axis), short lines | same as 1 | + run gather (topk) or merge exchange (sort) | less per core | deferred `line_split_short` — buys only occupancy |
| 2' | Line split across cores + merge, long lines | **below** 1: valid rows only (1/32 of the bytes for one-row tile rows) | + candidate gather (topk) / one bucket exchange (sort) | bounded per core | deferred `long_line_*` — the only legal scheme for long lines (a long line does not fit one core) |
| 3 | Line split with bitonic merge-split | same as 2' | `log P (log P+1)/2` × the line | — | rejected |
| 4 | Lane split (32 lines of a tile row across cores) | x `C` times | 0 | — | rejected (dead end) |

For Phase 0 the chosen split is also the cheapest-traffic split for short lines (rank 1). The dependent-axis
split is the cheapest for long lines because packing valid rows densely cuts x's DRAM bytes by up to 32× —
a residency argument as much as a parallelism one: a core's slice is small enough to stay resident and be
ordered once.

**Operand-reuse check.** Inputs: `x` (varies along every split axis — no reuse) and the generated position
tiles (identical on every core and every tile row — reuse-shared by construction). They are generated in
L1, not read, so the broadcast alternative is `position_tiles_mcast`, rejected above.

### Block schedule

`resident_sort` (Phase 0). A logical schedule; reader, compute and writer run their parts asynchronously.

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);      // reader
    keys_block(block_idx);      // compute
    network_block(block_idx);   // compute
    emit_block(block_idx);      // compute
    store_block(block_idx);     // writer
}
```

`slab_sort` (Phase 0): the same with `keys_block` + `emit_block` fused into one residency:

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // block = 1 tile row = 1 slab
    load_block(block_idx);
    sort_slab_block(block_idx); // keys + local sort 64 in the global direction + emit, one DEST residency
    store_block(block_idx);
}
```

Notation: `t` = tile index along the line, `r` = row inside a tile after the transpose (= position within the
tile), column = lane = line. Position along a column-line `q = 32·t + r`; slab `s` = tiles `{2s, 2s+1}`;
`L = log2(32 · line_tiles_padded)`. Global ascending (Phase 0); every direction below flips for the
descending order (R1).

| Operation | Acts on (block shape) | Semantics | Resident across it | Intended fixed-cost frequency |
|-----------|-----------------------|-----------|--------------------|-------------------------------|
| `load_block` | `block_tile_rows × line_tiles_padded` x pages + the same position pages, pushed slab by slab | For each tile row `g` and `t < tensor_line_tiles`: read x page `g · tensor_line_tiles + t` (whole tile, TensorAccessor). For `t ≥ tensor_line_tiles` (sentinel tiles): push the page **unread**. For every `t`: generate the position tile (row layout: element `(r, c) = 32t + c`, every row identical). | nothing | 1 read barrier per slab (2 reads); position generation 1024 stores per tile |
| `keys_block` | per slab, all `block_tile_rows · line_tiles_padded / 2` slabs | **canonicalize** (on the 4 DEST tiles, before the transpose): with `p` = position, `w` = x's raw word: `p ≥ n` → `(SENT_KEY, SENT_POS)`; NaN (`(w & 0x7FFFFFFF) > 0x7F800000`) → `(CANON_NAN = 0x7FC00000, 2p)`; zero magnitude → `(0, 2p + (w >> 31))`; else `(w, 2p)`. `SENT_KEY = 0x7FFFFFFF` (ascending) / `0xFFFFFFFF` (descending), `SENT_POS = 0x7FFFFFFF`. **transpose_in**: 32-bit transpose of all 4 tiles (dim last). **local_sort_64**: phases 0..5; slab `s` ends sorted ascending iff `L == 6` or `s` even (descending iff `s` odd), the bitonic build for phase 6. Pack keys → `cb_work_keys_a`, positions → `cb_work_pos_a` at tile slots `b · line_tiles_padded + 2s, +1` (`b` = tile row inside the block). | the growing work area | per slab: `copy_init`, canonicalize, `transpose_dest_init`, 4 transposes, `topk_tile_init`, 1 local sort (re-inits forced by the shared replay buffer). Per block: 1 reserve + 1 push of `block_tile_rows · line_tiles_padded` on each work id. |
| `network_block` | all slabs of the block, `num_passes` passes, ping-pong `a ↔ b` | For phase `P = 6 .. L-1`: (i) cross-slab passes for tile distance `D = 2^(P-5), …, 2`: every pair `(t, t+D)` with bit `log2 D` of `t` clear is compare-exchanged elementwise; the run containing `t` is ascending iff bit `(P-4)` of `t` is 0; realized by loading the tile that must receive the maximum into slot 0. (ii) in-slab merge pass: each slab `s` runs steps 6..1 ascending iff bit `(P-5)` of `s` is 0. The in-slab merge of the last phase `P = L-1` is **not** run here — it belongs to `emit_block`. | the whole work area (keys + positions) | per pass: 1 `copy_init`, 1 `topk_tile_init` (no transposes inside a pass), `wait_front(src, block)` / `reserve_back(dst, block)` once, `push_back(dst, block)` / `pop_front(src, block)` once. |
| `emit_block` | per slab, slabs of tiles `< tensor_line_tiles` only | Final in-slab merge (steps 6..1, global direction); **transpose_out** (4 tiles); **restore**: `p' == SENT_POS` → anything (never reaches a written element); else `index = p' >> 1`, `value = (key == 0 && (p' & 1)) ? 0x80000000 : key` (canonical NaN stays `0x7FC00000` for the writer). Pack values → `cb_values_out`, indices → `cb_indices_out`, 2 pages each. A slab holding one real tile and one sentinel tile still pushes 2 pages. | work area until the last slab; then `pop_front(src, block)` | per slab: `copy_init`, `topk_tile_init`, 1 merge, `transpose_dest_init`, 4 transposes, restore, 2 packs + 2 pushes |
| `store_block` | per slab, tiles `t < tensor_line_tiles` of each tile row | Valid region of tile row `g`: rows `< h_valid(g)`, columns `< out_cols_valid(t)` (Phase 0: all 32). **nan_patch**: every value word `== CANON_NAN` in the valid region is replaced by x's word at `(line, index)` — read the 64-B face row of x page `g·tensor_line_tiles + index/32`, face `2·(r/16) + (c/16)`, row `r % 16`, word `index % 16` (`c = index % 32`) into `cb_nan_fetch`, batches of `NAN_FETCH_SLOTS`, one barrier per batch. **zero_output_padding**: rows `≥ h_valid(g)` and columns `≥ out_cols_valid` of both pages set to 0. Write both pages (TensorAccessor). | — | 1 write barrier per slab |
| `sort_slab_block` | 1 slab (one tile row of `n ≤ 64`) | `keys_block` with the local sort in the global direction, then `emit_block` without the merge, in one DEST residency | — | per slab: as `keys_block` + `transpose_dest_init` + restore |

`h_valid(g) = (g mod Ht_matrix == Ht_matrix - 1) ? shape[-2] - 32·(Ht_matrix - 1) : 32`, `Ht_matrix =
ceil(shape[-2]/32)` (rank 1: `h_valid = 1`). Padding rows are garbage lines: sorted like real lines
(harmless — their elements carry real positions and canonical keys) and zeroed by `store_block`.

**Stall-shadow check.**

| Waiting stage | Waits for | Independent work scheduled into the wait |
|---------------|-----------|------------------------------------------|
| compute, pass boundary (`wait_front(src)` of pass `p+1`) | the last pack of pass `p` | none: every slab of pass `p+1` depends on pass `p`'s outputs (the compare-exchange network has no algebraic freedom to reorder a step before the one it follows). The drain is one slab's latency per pass (~3 % of a pass at 64 tiles); a per-tile-credit schedule is not worth its complexity. |
| writer, during `keys_block` / `network_block` | the first emitted slab | nothing in Phase 0 (every output element depends on the whole line). R5: the rows `≥ h_valid` of every output tile are zeros known before any value — `long_line_sort` writes them into this window. |
| reader, during `network_block` | free space in `cb_x_tiles` | prefetches the next block's first 2 slabs (`IN_DEPTH_SLABS`); deeper prefetch is the overlap lamp. |
| writer `nan_patch` | DRAM face-row reads | batches `NAN_FETCH_SLOTS` reads per barrier; patches only canonical-NaN elements (data-dependent, rare). |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap — `block_tile_rows` at the L1 bound, one work area (`WORK_BLOCKS = 1`) | The next block's `keys_block` cannot start until `emit_block` pops the work area, and its reads stall behind the 2-slab input buffer, so read-in and write-out of adjacent blocks serialize against the passes. Visible only when a core owns ≥ 2 blocks and `line_tiles_padded ≤ 32`. | `WORK_BLOCKS = 2` with `block_tile_rows` halved (two half-size work areas, ping-pong by block). |
| Grid synchronization (dispatch) — tile rows spread over `min(tensor_tile_rows, grid)` cores | Dispatch cost grows with the program's core count (≈1.5 µs at 1 core, 3.3 µs at 32, 5–5.6 µs at 96–110, measured for aten_typecast); for tile rows whose sort is cheaper than that increment (short lines, e.g. 2–4 tiles), fewer cores with more tile rows each may finish first. | `cores = min(tensor_tile_rows, ceil(tensor_tile_rows / rows_per_core_min))` with `rows_per_core_min` swept 1, 2, 4. |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → `cb_x_tiles` | x's tile bytes, CB declared `Int32` (raw words) | reader (NCRISC, NoC0), TensorAccessor page reads, 2 per barrier | sentinel tiles pushed unread |
| generated → `cb_pos_tiles` | `Int32` | reader: `generate_index_tile<uint32_t>` per tile | row layout `32t + c`; transposed together with the key tile |
| `cb_x_tiles`, `cb_pos_tiles` → DEST | raw 32-bit | unpack-to-DEST (`UnpackToDestFp32` for the `Int32` CBs), never the source registers | `fp32_dest_acc_en = True`, SyncHalf (4 × 32-bit tiles per half = one slab) |
| DEST ↔ `cb_work_*_{a,b}` | `Int32` | pack / unpack-to-DEST, alias ping-pong per pass | one L1 region per alias group |
| DEST → `cb_values_out`, `cb_indices_out` | `Int32` | pack | values are x's words (canonical NaN placeholder) |
| `cb_*_out` → DRAM | output tile bytes | writer (BRISC, NoC1), TensorAccessor page writes | after `nan_patch` + `zero_output_padding` on the CB pages |
| DRAM x → `cb_nan_fetch` | 64-B face rows | writer, TensorAccessor `get_noc_addr(page, offset)` | only for canonical-NaN outputs |

**Physical shards:** TARGET has no sharded placement (`validate()` raises `ValueError` for sharded x /
memory_config), so no shard-backed CB exists.

**Deferred regimes' Tensix-to-Tensix contracts (kept reachable):**

| Regime | Contract |
|--------|----------|
| `line_split_short`, `long_line_topk` | Each worker unicast-writes its run (`topk_run_len` keys + positions per lane, raw `Int32`) into slot `worker_rank` of the collector's landing CB, then `noc_semaphore_inc` on the collector's arrival semaphore. The collector waits for `cores_per_line` arrivals, then runs the tournament on the landing CB as if it were its own work area. One landing slot per worker: no slot is shared, so no ordering beyond the write barrier before the increment is needed. |
| `long_line_sort` | (1) workers write `S` samples each to the coordinator (unicast + semaphore); (2) the coordinator sorts samples, picks `P-1` splitters, multicasts them (`ttnn.Mcast` host, `McastArgs::sender/receiver`, `ttnn/cpp/ttnn/kernel_lib/mcast/host/mcast.hpp:121`, `kernel/mcast_args.hpp:18-52`); (3) workers binary-search splitters in their sorted run, write `P` counts to the coordinator, which multicasts prefix offsets; (4) each worker unicast-writes bucket `b` into worker `b`'s landing area at its offset + semaphore inc; (5) workers re-sort their buckets and fetch ≤ 31 leading-boundary elements from the left neighbour (NoC read after its semaphore) so every core owns whole output tiles. |
| `long_line_*` reader | valid rows only: per source tile, rows `< h_valid` of faces 0/1 (and 2/3 when `h_valid > 16`) — at 1 valid row one 1088-B span (face-0 row 0 … face-1 row 0) or two 64-B face rows — packed into dense tiles (dense row = one (source tile, valid row) pair) with `local_copy_helpers_dataflow.hpp` self-reads; catalog `read_coalescing` (one wide call per contiguous span), `bank_stagger` (stagger each core's first tile on Blackhole height-ordered walks). |

### Refinement map (TARGET values outside Phase 0)

| Refinement | TARGET value | Class | What changes |
|------------|--------------|-------|--------------|
| R1 | order descending | knob-turn (CT) | local-sort/merge directions flip, `tie_order = topk_tie_order_from_global_direction(true)` (`topk.h:26-28`), `SENT_KEY = 0xFFFFFFFF`; canonical NaN (largest positive) comes first by construction. `nan_patch` is direction-agnostic. |
| R2 | mode topk | new block operation on the same scheme | `topk_tournament` / `topk_via_sort`; output shape `k` at `d`, `ceil(k/32)` output tiles per line; `out_cols_valid = k mod 32 or 32` for the last output tile (writer zeroes the 64-run's surplus `[k, 32·ceil(k/32))`); `sorted=False` emits sorted (valid). Perf: `line_split_short` for MoE routing. |
| R3 | alignment non_aligned | knob-turn | positions `≥ n` already become sentinels in `canonicalize` (Phase 0 code path for sentinel tiles); writer `out_cols_valid = n mod 32` on the last tile of each line. |
| R4 | dtype bfloat16, int32 | knob-turn in `canonicalize`/`restore` + CB formats | bfloat16: x CB `UInt16` unpacked raw to DEST, key `= w << 16` (exact float32), restore `>> 16`, values packed `UInt16` (the `topk_uint16_*` DEST-half helpers, `topk.h:404-440`); NaN stays NaN (key canonical, payload restored from x). int32: key `= w < 0 ? w ^ 0x7FFFFFFF : w` (two's complement → sign-magnitude order), restore the inverse; no NaN/-0 classes; sentinel collisions with real extremes are harmless because `SENT_POS` loses every tie. **Built (Refinement 7):** bfloat16 as designed on the whole-tile regimes (UInt16 `cb_x_tiles` unpacked raw into DEST's low half, widened `w << 16` in canonicalize; values stored HI16 into a UInt16 `cb_values_out` — measured, a Float16_b CB goes through srcA: NaN → inf, subnormals / −0.0 → +0.0; no `nan_patch`: a bfloat16 NaN only has to stay a NaN); the long regimes keep 32-bit CBs, their readers widen each 32-B face row on the RISC (landed in the alignment-matching half of its 64-B dense slot) and their writers narrow the output rows. int32: the sign-magnitude word goes through the same halving encoding (the network flushes subnormal key words) without the ±0 / NaN classes; int32 topk with k ≤ 8 takes the stable tournament / slab regimes instead of `topk_select` (its unstable network orders raw words). |
| R5 | row_length long | scheme-change | `long_line_topk`, `long_line_sort` (above). New block operation needed: `merge_columns_block` — merges the 32 column-runs of a dense block into one run per line via in-DEST transposes and a lane-predicated (per-column direction) compare-exchange; gap: `topk_local_sort`/`topk_merge` take one direction per call (`topk.h:62`, `:134`). |
| R6 | dim_kind second_last, outer | new reader/writer walk; transposes dropped | `down_columns`, `across_tiles` (above). The last-dim variants keep their own compile-time path. |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one tile row (32 lines × `tensor_line_tiles` tiles); a block = `block_tile_rows` work units |
| Grid | `device.compute_with_storage_grid_size()` (11×10 on the p150b); cores = `min(tensor_tile_rows, grid_cores)` |
| Per-core work | `(cores, all_cores, group1, group2, rows_g1, rows_g2) = ttnn.split_work_to_cores(grid, tensor_tile_rows, row_wise=True)` (catalog `noc_placement`: spread along the DRAM-facing axis); RT args per core: `start_tile_row`, `core_tile_rows`. `num_blocks_this_core = ceil(core_tile_rows / block_tile_rows)`, `last_block_tile_rows = core_tile_rows - (num_blocks_this_core-1)·block_tile_rows`. |
| Remainder | ragged last block: work-area pushes/pops stay at the nominal `block_tile_rows · line_tiles_padded`; only the slab loops shrink to `last_block_tile_rows · line_tiles_padded / 2`. Tile geometry is alignment-aware: `tensor_line_tiles = ceil(n/32)`, `tensor_tile_rows = prod(shape[:-2]) · ceil(shape[-2]/32)` per matrix (never `floor(prod·H/32)`), `h_valid(g)` per tile row. |

`block_tile_rows` is one CT value for all cores: `min(max(rows_g1, rows_g2), WORK_L1_BUDGET_BYTES // (2 ·
line_tiles_padded · TILE_BYTES))`, at least 1. Regime-pinned tests: listed under Regimes; the predicate is
grid-independent.

## Circular Buffers

All pages are 32-bit tiles, `TILE_BYTES = 4096`. Every CB is `Int32` so the unpacker, the SFPU loads and the
packer move raw words (no float interpretation anywhere — see Key Risks #2).

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_x_tiles` | 0 | 4096 | `2 · IN_DEPTH_SLABS` = 4 | spans `line_lane` (a tile is 32 lanes); streams `tile_row`, `line_tile` one slab at a time | Int32 | reader | compute | keys stage of every block |
| `cb_pos_tiles` | 1 | 4096 | `2 · IN_DEPTH_SLABS` = 4 | as `cb_x_tiles` | Int32 | reader | compute | keys stage of every block |
| `cb_work_keys_a` | 2 | 4096 | `block_tile_rows · line_tiles_padded` (alias group with `cb_work_keys_b`, one `CBDescriptor`) | spans `tile_row` (`block_tile_rows`), `line_tile` (`line_tiles_padded`), `line_lane` — the network touches every tile every pass | Int32 | compute | compute | keys stage → passes (even) → emit |
| `cb_work_keys_b` | 3 | 4096 | same region as `cb_work_keys_a` | same | Int32 | compute | compute | passes (odd) → emit |
| `cb_work_pos_a` | 4 | 4096 | `block_tile_rows · line_tiles_padded` (alias group with `cb_work_pos_b`) | same | Int32 | compute | compute | as `cb_work_keys_a` |
| `cb_work_pos_b` | 5 | 4096 | same region as `cb_work_pos_a` | same | Int32 | compute | compute | as `cb_work_keys_b` |
| `cb_values_out` | 16 | 4096 | `2 · OUT_DEPTH_SLABS` = 4 | spans `line_lane`; streams `tile_row`, `line_tile` | Int32 | compute | writer | emit stage |
| `cb_indices_out` | 17 | 4096 | `2 · OUT_DEPTH_SLABS` = 4 | as `cb_values_out` | Int32 | compute | writer | emit stage |
| `cb_nan_fetch` | 18 | 64 | `NAN_FETCH_SLOTS` = 16 | constant: one 64-B face row per outstanding patch read | raw bytes (Int32) | writer | writer | `nan_patch` only (scratch; never pushed/popped) |

`slab_sort` allocates no work area (indices 2–5 absent). Alias discipline (`ttnn-cb-memory-fundamentals.md`,
Aliased Buffers): identical page size, total size, quanta; every push/pop is exactly
`block_tile_rows · line_tiles_padded`; pass `p` waits on its source id and reserves its destination id at
pass start, pushes the destination and pops the source at pass end — that pair is the pass barrier. The keys
stage reserves `cb_work_*_a` (free only after the previous block's emit popped its source).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_tile_rows × line_tiles_padded` pages, 2 per push | `generate_index_tile` helper for positions; raw TensorAccessor reads | DRAM x | `cb_x_tiles` (2/push), `cb_pos_tiles` (2/push) | — |
| 2 | `keys_block` | per slab: 2 key + 2 position tiles in DEST slots 0–3 | raw (custom SFPU canonicalize; `transpose_dest`; `topk_local_sort`) | `cb_x_tiles` 2, `cb_pos_tiles` 2 (wait/pop per slab) | `cb_work_keys_a`, `cb_work_pos_a` (packed at slots `2s, 2s+1` of the reserved block) | after the last slab: push `block` on both `_a` ids |
| 3 | `network_block` | all slabs of the block, per pass | raw (`topk_merge` cross-tile; `topk_local_sort` in-slab) | `cb_work_*_{a\|b}` (block pages, waited once per pass) | `cb_work_*_{b\|a}` (block pages, reserved once per pass) | each pass: push dst, pop src |
| 4 | `emit_block` | per slab of real tiles | raw (`topk_local_sort` merge; `transpose_dest`; custom SFPU restore) | `cb_work_*_{src}` (block, waited once) | `cb_values_out` 2, `cb_indices_out` 2 per slab | after the last slab: pop `block` on the source ids |
| 5 | `store_block` | per slab: 2 value + 2 index pages | raw (TensorAccessor) | `cb_values_out` 2, `cb_indices_out` 2 | DRAM values, indices; `cb_nan_fetch` scratch | pop 2 each |
| 2+4 | `sort_slab_block` | 1 slab | raw (as 2 and 4) | `cb_x_tiles` 2, `cb_pos_tiles` 2 | `cb_values_out` 2, `cb_indices_out` 2 | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | raw_api | `compute_kernel_hw_startup(cb_x_tiles, cb_pos_tiles, cb_work_keys_a)` (slab: `cb_values_out`) | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60` | once at the top of `MAIN()`; all CBs Int32 so no later format reconfig | — | — | — |
| `load_block` positions | helper | `dataflow_kernel_lib::generate_index_tile<uint32_t>(cb_pos_tiles, t)` | `ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp:41` (uint32 path `:121-133`) | `T = uint32_t` (Int32 positions), `wt = t` | — | `cb_pos_tiles` (reserves/pushes 1 itself) | none |
| `load_block` x | raw_api | `TensorAccessor` page read + `noc_async_read_barrier` | `tech_reports/tensor_accessor/tensor_accessor.md` | page `g·tensor_line_tiles + t` | DRAM | `cb_x_tiles` | slab push quantum |
| `keys_block` load | raw_api | `copy_init` / `copy_tile(cb, i, dst)` (unpack-to-DEST for Int32) | `tt_metal/hw/inc/api/compute/tile_move_copy.h:47`, `:125-126` | dst slots 0,1 (keys), 2,3 (positions) | `cb_x_tiles`, `cb_pos_tiles` | DEST | — |
| `keys_block` canonicalize / `emit_block` restore | raw_api | custom `sfpi` functions over DEST tiles `idst..idst+3`, called through `MATH(...)` | op-local header `kernels/aten_sort_sfpu.h` (implementer) | `SENT_KEY`, `n` (CT) | DEST | DEST | — |
| `keys_block` / `emit_block` transpose | raw_api | `transpose_dest_init<true, true>()`, `transpose_dest<true, true>(idst)` | `tt_metal/hw/inc/api/compute/transpose_dest.h:28-35`, `:48-56` | `is_32bit = true`, `transpose_of_faces = true`, 4 tiles per slab | DEST | DEST | — |
| `keys_block` local sort | raw_api | `topk_tile_init()`, `topk_local_sort<true, DST_ACCUM_MODE, false, false, tie_order>(0, idir_slab, 5)` | `tt_metal/hw/inc/api/compute/topk.h:232-236`, `:73-96` | stable, not fused, not rank-stamped; `tie_order = topk_tie_order_from_global_direction(descending)` (`topk.h:26-28`); `idir`: 0 = decreasing, 1 = increasing (`topk.h:62`) | DEST | DEST | — |
| `network_block` cross-slab | raw_api | `topk_merge<false, true, DST_ACCUM_MODE, false, false, tie_order>(0, 0, 32)` | `topk.h:133-162`; semantics `ckernel_sfpu_topk.h:1235-1241` | max (in the total order) → slot 0; direction by slot assignment | `cb_work_*` (2 tiles + 2 positions) | `cb_work_*` | — |
| `network_block` / `emit_block` in-slab merge | raw_api | `topk_local_sort<true, …, tie_order>(0, idir_run, 5, 5, 4, 6)` | `topk.h:73-96`; step loop `ckernel_sfpu_topk.h:1095-1187` | `i_start_phase = i_end_phase = 5`, `i_start_step = 6`, `i_end_step = 4` | DEST | DEST | — |
| pack (all compute stages) | raw_api | `pack_tile(dst, cb, tile_index)`; `tile_regs_acquire/commit/wait/release` | `tt_metal/hw/inc/api/compute/pack.h:87`; `reg_api.h:50-106` | out-of-order pack at slot `2s, 2s+1` of the reserved block (work area) | DEST | work / out CBs | — |
| `store_block` | raw_api | TensorAccessor page writes, `noc_async_write_barrier`; NaN face-row reads `get_noc_addr(page, offset)` | `tech_reports/tensor_accessor/tensor_accessor.md` | `NAN_FETCH_SLOTS` per barrier | `cb_values_out`, `cb_indices_out` | DRAM; `cb_nan_fetch` | `NAN_FETCH_SLOTS` |

**Helpers considered and rejected** (one entry per raw_api row above):

| Raw entry | Candidate helper | Mismatch (file:line) | Concrete reason |
|-----------|------------------|----------------------|-----------------|
| `load_block` x reads | `tilize_helpers_dataflow.hpp` / `local_copy_helpers_dataflow.hpp` | the first converts RM sticks; the second copies L1→L1 (`local_copy_helpers_dataflow.hpp:43-57`) | x arrives in TILE from DRAM; a plain page read is the whole operation |
| `keys_block` load (`copy_tile`) | `eltwise_chain` `CopyTile` + `PackTile` (`ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:551-556`) | the chain owns the dst-sync window **per call** (`chain.hpp:15-18`) and only composes per-tile eltwise elements | the slab residency must hold 4 tiles from 2 CBs through canonicalize → 4 transposes → the topk network → 4 packs to 2 CBs inside **one** acquire; the chain has no transpose or topk element and cannot keep DEST across calls |
| canonicalize / restore | `eltwise_chain` SFPU unary elements, `eltwise/unary/predicates.hpp` | chain elements are 1-in/1-out per DEST slot (`chain.hpp:55-62`) | both operations read a key tile **and** its position tile and write both (2-in/2-out per element pair); no helper expresses a paired-tile transform |
| transpose | `transpose_tile` / `transpose_block` (`tt_metal/hw/inc/api/compute/transpose.h:108-109`, `:163-164`) | transposes through the source registers on the way from the CB | float32 through srcA loses 13 mantissa bits (task measurement); the keys must be transposed **in DEST** at 32 bits, after canonicalize |
| network (local sort, merge, in-slab merge) | `ttnn/cpp/ttnn/kernel_lib` (no sort/topk helper exists: `ls ttnn/cpp/ttnn/kernel_lib`); experimental `topk_xl_local_sort` (`tt_metal/hw/inc/api/compute/experimental/topk_xl.h:57-58`) | topk_xl sorts fused `(bf16 value \| u16 index)` keys (`topk_xl.h:36-48`) | float32 keys need 32 bits; the vocabulary needs 18-bit positions. The compute API primitives in `topk.h` are the lowest layer that carries 32-bit values and 32-bit indices. |
| pack / regs | `eltwise_chain` `PackTile` | per-call dst-sync window (`chain.hpp:15-18`) | same as `copy_tile` |
| `store_block` writes, NaN reads | none in `kernel_lib` writes tile pages with in-place CB patching | — | plain TensorAccessor page writes are the operation |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| 1. Replay-buffer collision between `transpose_dest` and the topk network | The FPU convention reserves replay slots ≥ 16 (`tt-llk/tt_llk_blackhole/common/inc/cmath_common.h:29`, `replay_buf_offset = 16`) and `transpose_dest_32b` replays them (`llk_math_transpose_dest.h:55-118`, recorded by its init `:270`), but the topk LLK records its step/phase sequences at slots 16 and 24 (`ckernel_sfpu_topk.h:18-19`, `:689`, `:1010`, `:1047`). | Re-run `transpose_dest_init<true,true>()` before every transpose group that follows a topk call, and `topk_tile_init()` before every network call that follows a transpose (it resets `topk_replay_init`, `ckernel_sfpu_topk.h:1639-1642`). Stated per-slab init frequency in the Block schedule. |
| 2. Float interpretation of keys | A float-mode SFPSTORE flushes denormal words (`ckernel_sfpu_topk.h:81-84`); the stable network loads/stores values in `InstrModLoadStore::DEFAULT` unless fused/rank-stamped (`:488`, `:510`, `:532`, `:573`). Subnormals (in the special-values test) would tie with ±0 and be written as zero. | Every compute CB is `Int32` (DEFAULT then resolves to the integer format). **First implementation step: a probe kernel** that round-trips `helpers.SPECIAL_BITS["float32"]` + random words through unpack-to-DEST → canonicalize → transpose_dest ×2 → `topk_local_sort` → pack, and asserts bit identity of keys and positions. If DEFAULT is not raw under Int32, add a `RAW_VALUES` template flag to the three network entry points selecting `INT32` for value loads/stores (an LLK change in `ckernel_sfpu_topk.h` + `topk.h`), the closing move named here. |
| 3. Transpose bit-exactness of special half-words | `transpose_dest_32b` moves the high 16 bits through SrcA/SrcB as Tf32/Float16_b (`llk_math_transpose_dest.h:43-52`). | Canonicalize **before** transposing: NaN payloads, -0.0 and arbitrary NaN patterns never enter the transpose; the probe in #2 covers subnormal keys and positions up to `SENT_POS`. |
| 4. NaN payload and sign | Every NaN shares one canonical key so NaNs tie and stay in position order — the key cannot also carry 24 payload bits, nor can the 31-bit position field. | The writer restores x's word for every `CANON_NAN` output in the valid region from DRAM (64-B face-row read). Cost is per NaN, zero otherwise. A NaN whose bits are exactly `0x7FC00000` is re-fetched harmlessly. |
| 5. -0.0 | Canonical zero merges ±0 into one tie class; the sign must survive. | Carried in the position's low bit (`p' = 2p + sign`); position order among ties is unchanged because positions are distinct. Restored in `emit_block`. |
| 6. Alias ping-pong drift | The two ids of each work group have independent pointers over the same bytes. | Identical page size and capacity; every push/pop/wait/reserve is exactly one block; the parity of `num_passes` (CT-derived) selects the emit source; ragged blocks keep nominal quanta. |
| 7. Padding rows are garbage lines | x's padding rows are sorted like lines (with NaN/-inf poison). | They never reach the output: `store_block` zeroes rows `≥ h_valid` of both outputs in every tile of a partial tile row and scans for NaN only in rows `< h_valid`. Output CB pages are reused, so zeroing is unconditional on every written page of a partial tile row. |
| 8. Sentinel tiles are unread L1 | Tiles `t ≥ tensor_line_tiles` hold stale data. | Their positions are `≥ n`, so canonicalize overwrites both words with sentinels before the transpose; emit never packs a tile `≥ tensor_line_tiles` into a written page (a half-real slab still pushes 2 pages; the writer writes only the real one). |
| 9. Direction bookkeeping | `idir` is 0 = decreasing (`topk.h:62`); the tie order must be the global one, never the call's direction (`topk.h:25-28`). | Direction formulas are fixed in the Block schedule (bit `(P-4)` of `t`, bit `(P-5)` of `s`); cross-slab direction is realized by slot assignment so one `topk_merge` instantiation serves both. |
| 10. Positive dim | `dim=1` on rank 2 must be "last". | `validate()` and the host canonicalize `d = dim % rank` before tagging; the program sees only `d`. |
| 11. Rank-1 x | `(n,)` is padded as one row `(1, n)`. | `tensor_tile_rows = 1`, `h_valid = 1`; output readback shape `(n,)`. |
| 12. Program cache | Shape- or flag-dependent runtime-arg *values* would still hit (hash uses counts), but a CT value derived from a buffer address would miss. | Only buffer addresses and per-core `start_tile_row` / `core_tile_rows` are runtime args. |
