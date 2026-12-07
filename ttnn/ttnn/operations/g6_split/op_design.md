# Operation Design: g6_split

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (no compute kernel, no arithmetic) |
| Goal | `torch.split(x, s, dim)` with an integer `s`. One device program reads every tile page of x once and writes it once, into the piece it belongs to. K new DRAM-interleaved tensors come back as a list. |
| Math | `out_k[i_0,..,i_d,..,i_3] = x[i_0,..,k*s + i_d,..,i_3]`, `0 <= i_d < L_k`, `K = max(ceil(N_d/s),1)`, `L_k = s` (k<K-1), `L_{K-1} = N_d-(K-1)s` |
| Tile form (tile_aligned) | Pages are numbered row-major `p = (o*A_d + i)*inner + r`, where `A = (N_0, N_1, ceil(N_2/32), ceil(N_3/32))`, `outer = prod A[<d]`, `inner = prod A[>d]`, `T = s` (d<2) or `s/32` (d>=2). Input page p goes to piece `k = i div T`, output page `q = (o*Lt_k + (i mod T))*inner + r`, where `Lt_k = T` (k<K-1) and `Lt_{K-1} = A_d-(K-1)T` |
| References | `docs/explorations/g6_split/{DOSSIER,math,tensix,risks}.md` (math.md F1/F2), `eval/golden_tests/g6_split/{feature_spec,helpers}.py`, `ttnn/ttnn/operations/examples/{double_buffer,noc_placement,width_split,bank_stagger,trid_double_issue,tile_reorder}/README.md` |

**Production case:** x `(1,1,32,248320)` bf16 TILE DRAM-interleaved, `s=62080`, `dim=3`. That gives
`outer=1, A_d=7760, inner=1, T=1940, K=4`. Piece k is the contiguous input page run `[1940k, 1940k+1940)`.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor | yes | rank 4, bf16, TILE, DRAM interleaved, on device, no zero dim | — | addr → common RT (reader) |
| split_size | int (not bool) | yes, positional-or-keyword | `>= 1`; tile_aligned: `d>=2 ⇒ s % 32 == 0` | — | host → `T` (CT, writer) |
| dim | int | no, positional-or-keyword | `[-4, 3]`; canonicalised `d = dim % 4` before any check (incl. the tagger) | 0 | host → selects `A_d/inner` (CT, writer) |

There is no memory_config, dtype or compute_kernel_config parameter. Every piece inherits x's dtype, layout and memory config.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N_0,N_1,N_2,N_3)`, every `N_i >= 1`; Phase 0: `N_2 % 32 == 0`, `N_3 % 32 == 0` (alignment = tile_aligned) |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved (ValueError otherwise) |

### Output

| Property | Value |
|----------|-------|
| Shape | out_k: x's shape with `N_d → L_k`, k = 0..K-1 |
| Dtype | x.dtype |
| Layout | x.layout |
| Memory | `x.memory_config()` (DRAM interleaved). Each piece is its own new buffer, allocated with `ttnn.allocate_tensor_on_device` per call |
| Count / order | a Python `list` of K tensors in piece order. This is NOT the return value of `generic_op`, which hands back only the last io tensor |

### Structural impossibilities

None beyond `feature_spec.INVALID` (empty).

## Blocking Model

The op is a page permutation: each output page is exactly one input page. So the whole design is: which core moves which pages, in how big a batch, with how many batches in flight.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `n0` (N_0) | independent — no output element reads another n0 | folded into `flat_page` | folded (contiguous outermost axis of the row-major page order) | host `_geometry()` | through `flat_page` ranges | — (folded) |
| `n1` (N_1) | independent — same reason | folded into `flat_page` | folded | host `_geometry()` | through `flat_page` ranges | — (folded) |
| `ht` (tile rows, `ceil(N_2/32)`) | independent — an output tile is one input tile (math F1) | folded into `flat_page` | folded | host `_geometry()` | through `flat_page` ranges | — (folded) |
| `wt` (tile cols, `ceil(N_3/32)`) | independent — same | folded into `flat_page` | folded | host `_geometry()` | through `flat_page` ranges | — (folded) |
| `piece` k (a partition of axis d into runs of T) | independent — pieces are disjoint page sets; it only picks the destination buffer, not the source | none — it is a property of each page (k = i div T), not a blocking axis. A block may straddle a piece boundary | — | writer CT `T`, `K` | not assigned by piece (that caps the op at K cores: R3) | — |
| `flat_page` = row-major tile-page index of x, `[0, P)`, `P = N_0*N_1*ceil(N_2/32)*ceil(N_3/32)` | independent — union of the four independent axes, all contiguous in x | `block_tiles` (pages per CB push, per read barrier and per write flush) | `min(BLOCK_TILES = 16, max_pages_per_core)` | host constant `BLOCK_TILES`; the effective value is computed once in `_plan()` and threaded as CT arg to both kernels and into the CB size | contiguous range per core, `ttnn.split_work_to_cores(grid, P, row_wise=True)` over the full compute grid | knob-turn (block_tiles, depth, core count) |

Why the leading axes are folded: x is row-major in tile pages, the op treats every page the same, and a contiguous range of `flat_page` is a contiguous run of x's pages. The writer decodes `(o, i, r)` with a carry cursor, so no axis needs its own block extent. One block = `block_tiles` consecutive pages of x.

**Per-axis knob table (Step 1.4):**

| Axis | Character | Block factor (Phase 0) | Core assignment | Buffer depth | Why |
|---|---|---|---|---|---|
| n0, n1, ht, wt | independent | folded into flat_page | through flat_page | — (one CB, below) | contiguous row-major pages; identical treatment |
| piece k | independent (destination selector) | not a block axis | not used for assignment | — | assigning by piece caps occupancy at K (4 cores in production) |
| flat_page | independent | `block_tiles = min(16, max_pages_per_core)` | contiguous ranges over the full grid, `row_wise=True` | `cb_depth_blocks = 2` | fills the grid (7760 pages over ~110–130 cores ≈ 60–71 pages/core); 16-page blocks give ≥ 4 blocks/core, so read and write overlap (perf lamp L1) |

**Derived stage data:** none. There is no intermediate result, so there is no second table to run. No core collects or coordinates: every core is a peer and has no communication role.

**Operand-reuse check:** x is not reuse-shared. Every page is read by exactly one core, exactly once. There are no other operands. No broadcast row.

**Stall-shadow check:** the only waits are reader-on-DRAM-read and writer-on-CB. The work that does not depend on the pending read is writing the previous block, and the double-buffered CB (depth 2) already schedules that into the stall. Nothing else exists to lift.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_page_stage` | `cb_depth_blocks` (host constant `CB_DEPTH_BLOCKS`) | 2 | the reader fills block b+1 while the writer drains block b; NoC0 reads and NoC1 writes overlap |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Piece base addresses travel as writer common runtime args (one word per piece) | K | host constant `MAX_PIECES = 256`; `K > MAX_PIECES` → `ValueError` on the host (kernel-config region / BB-04) | the RT-arg count exceeds the kernel-config region → refused launch, or overflow into neighbouring config |
| `block_tiles` ≤ a core's own assignment | block_tiles | `min(BLOCK_TILES, max_pages_per_core)` | the CB is over-sized and the last core's ragged block pushes more pages than exist |
| One NoC page transfer = one tile page of x (2048 B, bf16 32×32) | transfer unit | page size read from `x.buffer_page_size()` and passed via TensorAccessorArgs; pieces share it (assert equal) | wrong stride, garbage pages |
| tile_aligned cut points | `T` integral in tiles | validate(): alignment must be "tile_aligned" (UnsupportedAxisValue otherwise) | the cut falls inside a tile → wrong values (needs an intra-tile shift; out of TARGET) |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **flat-page-range staged copy** | **built** | every Phase-0 call (all `dim`, all tile-aligned `s`, K ≤ MAX_PIECES) | `block_tiles` consecutive pages of x | **minimum**: x crosses DRAM once (read), each out_k once (write); no cross-core traffic; L1 staging is unavoidable (a NoC read lands only in the issuing core's L1, so there is no DRAM→DRAM transfer) | fewer read barriers and writes_flushed waits, and fewer CB reserve/push/wait/pop handshakes. Intended frequency: one of each per block, ≈4 per core in production. The minimum chosen block is 16 so ≥ 2 blocks/core remain for overlap. There is no init cost: no compute kernel |
| per-piece core assignment | rejected — superseded by flat-page-range | — | a piece's pages | minimum bytes, but at most K cores (4 in production) busy → occupancy cut ~30× | — |
| per-piece pass over x (one read sweep per piece, or a program per piece) | rejected — dead end; forbidden by rules 1 and 4 | — | — | x crosses DRAM K times (4× reads); K programs | — |
| every core reads all of x and keeps its own pages | rejected — dead end; forbidden by rule 4 | — | — | x crosses DRAM `num_cores` times | — |
| zero-program view | rejected — impossible | — | — | a DRAM interleaved buffer cannot start inside another (DOSSIER D4) | — |
| sharded placement (height/width/block) | not in TARGET; it would be a knob-turn (CB backed on the shard, no dependent axis) | — | the shard | minimum | — |

Why there is a single built row: the op has no dependent axis and no reuse-shared operand, and every page costs the same. So every split that fills the grid moves the same bytes, and flat-page ranges fill it for any K (including K=1) and any dim. The minimum, "x read once, each piece written once", is reached exactly.

### Traffic ranking

| Candidate split | DRAM bytes (production) | Cross-core | Occupancy | Verdict |
|---|---|---|---|---|
| contiguous flat-page ranges over the grid | 15.9 MB read + 15.9 MB write (minimum) | none | full grid | **chosen** |
| by piece | same bytes | none | ≤ K cores | rejected (occupancy) |
| split a dependent axis + combine | n/a — no dependent axis exists | — | — | not applicable |
| per-piece sweeps / all-of-x per core | 4× / num_cores× reads | none | — | rejected (rules 1, 4) |

All grid-filling splits tie on bytes, so the tiebreak is transfer shape. Contiguous ranges keep every core's reads and writes as runs of consecutive pages, which rotate through the 8 DRAM banks.

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);    // reader: block_tiles pages of x -> cb_page_stage
    store_block(block_idx);   // writer: cb_page_stage -> the owning piece's pages
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|---|---|---|---|
| `load_block` | `this_block_pages = min(block_tiles, pages_left)` consecutive x pages `[p_begin + block_idx*block_tiles, …)` | nothing persists across blocks | 1 `cb_reserve_back(block_tiles)`, `this_block_pages` `noc_async_read_page`, **1** `noc_async_read_barrier`, 1 `cb_push_back(block_tiles)` per block. Reader accessor built once per kernel |
| `store_block` | the same pages, each sent to `(k, q)` decoded by a carry cursor `(o, i, r) → (k, j, q)` | the cursor state and the current piece's TensorAccessor persist across blocks | 1 `cb_wait_front(block_tiles)`, `this_block_pages` `noc_async_write_page`, **1** `noc_async_writes_flushed` before `cb_pop_front(block_tiles)` per block. The piece accessor is rebuilt only when k changes (≤ K+1 times per core). **1** `noc_async_write_barrier` at kernel end (BB-03) |

Ragged last block: push/wait/pop counts stay `block_tiles` (nominal). Only the number of NoC transfers shrinks to `this_block_pages`, so the CB ring (capacity `cb_depth_blocks*block_tiles`) always closes.

Writer decode: initialise the cursor once from `p_begin` with divisions. Per page: `r++`; on wrap `r=0, i++, j++`; on `j == T` set `j=0, k++` and rebind the accessor to `piece_addr[k]`; on `i == A_d` set `i=0, j=0, k=0, o++`. The output page is `q = (o*Lt_k + j)*inner + r`, with `Lt_k = (k < K-1) ? T : A_d-(K-1)*T`. No per-page division.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 overlap (block size) | 16 is not the coarsest block that fits: the whole ~60–71-page assignment (≈140 KB) fits easily. A single block, though, serialises the whole read before the first write | `BLOCK_TILES` ∈ {8, 32, whole assignment with `cb_depth_blocks=1`} |
| L2 grid synchronisation / occupancy | ~60 pages per core is short; per-core launch and the tail may dominate a ~65 µs DRAM-bound move | the full grid vs. ~64 cores (fewer cores, longer runs) |
| L3 bank stagger | core c starts at page `c*≈60`, and `60 mod 8 = 4`, so all cores start on only 2 of the 8 banks (catalog `bank_stagger`) | rotate each core's walk start by `core_idx % 8` pages within its own range (wrap) |
| L4 barrier granularity | one drain-all read barrier per block idles the NoC at each barrier (catalog `trid_double_issue`) | trid ring of depth 3–4 on reads; `cb_depth_blocks=3` |
| L5 placement / NoC | `row_wise=True`, reads NoC0, writes NoC1 (catalog `noc_placement` default) | `row_wise=False`; split reads across both RISCs only if issue-bound (catalog `split_reader`) |

Catalog entries used: `double_buffer` (batch of 4–8+ reads per barrier, CB = 2×block → block 16 / depth 2); `width_split` (split a one-tile-row-tall tensor by tile columns, not rows → flat-page ranges); `noc_placement` (`row_wise=True`, NoC0 reads / NoC1 writes); `tile_reorder` (move whole 2 KB pages, batch barriers); `bank_stagger` and `trid_double_issue` (lamps L3 and L4).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → L1 `cb_page_stage` | bf16 tile pages, raw bytes | reader (NCRISC, NoC0): `TensorAccessor(x_args, x_addr)`, `noc_async_read_page` | x_addr from reader **common** RT arg 0 |
| L1 → DRAM out_k | same bytes, untouched | writer (BRISC, NoC1): `TensorAccessor(out_args, piece_addr[k])`, `noc_async_write_page` | `out_args` = TensorAccessorArgs(out_0) CT. All pieces are DRAM interleaved with the same page size, so one CT arg set serves every piece; host asserts all K pieces' CT args are equal. piece_addr[k] = writer **common** RT arg k |
| compute | — | **no compute kernel** | values never pass through unpack/math/pack, so NaN payloads, denormals and -0 survive bit for bit (rule 2, R7) |

Placement axis: only DRAM_INTERLEAVED is in TARGET. A sharded x would be a knob-turn (no dependent axis): a CB backed on the shard (`cb_descriptor_from_sharded_tensor`) replaces the reader's NoC read. Not built.

**Host program / cache contract (BB-01, BB-07, rule 7):**

| Item | Decision |
|---|---|
| Dispatch | exactly one `ttnn.generic_op([x, out_0, …, out_{K-1}], desc)` per call, K=1 included. The return value is ignored; the op returns its own `[out_0..out_{K-1}]` list |
| Python descriptor cache | module dict keyed by `(tuple(x.shape), x.dtype, x.layout, x.memory_config(), split_size, d, device identity)`. Miss: build the descriptor via `_plan()`. Hit: **do not rebuild**. Allocate the K pieces, then patch only the reader common RT args `[x.buffer_address()]` and the writer common RT args `[out_k.buffer_address() …]` on the cached descriptor |
| Addresses | never compile-time and never in a key. They are refreshed on every call, and generic_op's hash excludes runtime-arg values (`generic_op_device_operation.cpp:78-102`) |
| Geometry (`A_d, inner, T, K, block_tiles`) | writer/reader CT args, so the C++ structural hash differs whenever the program differs. It is also in the Python key through `shape/split_size/d` |
| Plan report (BB-08) | `g6_split.plan(x_shape, split_size, dim, device)` → `{num_cores, pages_per_core_max, block_tiles, K}`. Exactly one regime; the plan is reported, not selected |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one tile page of x; a block is `block_tiles` consecutive pages |
| Grid | `device.compute_with_storage_grid_size()` (runtime query, never a literal) |
| Split | `ttnn.split_work_to_cores(grid, P, row_wise=True)` → two core groups with `pages_per_core_g1 ≥ pages_per_core_g2`. Cores are ordered; core c starts at `p_begin_c = sum of earlier cores' pages` |
| Per-core RT args | reader `[p_begin, num_pages_this_core]`; writer `[p_begin, num_pages_this_core]` (shape-only, cached) |
| Common RT args | reader `[x_addr]`; writer `[piece_addr_0 … piece_addr_{K-1}]` (patched each call) |
| Remainder | via split_work_to_cores group 2. `num_blocks_this_core = ceil(num_pages_this_core / block_tiles)`; the last block is ragged (nominal CB counts) |
| Geometry | `A = (N_0, N_1, ceil(N_2/32), ceil(N_3/32))`, per-dim `ceil`; `P = prod A`; `T = s` (d<2) else `s/32`; `K = max(ceil(N_d/s),1)`; `Lt_{K-1} = A_d-(K-1)T` |
| Production | P = 7760 over the full grid (≈110–130 cores → ≈60–71 pages/core, ≈4–5 blocks/core) |
| Cores used | `min(P, grid cores)`. A single-tile x uses 1 core, which is the minimum and not a policy |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_page_stage` | 0 | `x.buffer_page_size()` (2048) | `cb_depth_blocks * block_tiles` (2×16 = 32) | spans flat_page → block_tiles × depth; n0/n1/ht/wt fold into flat_page; piece is not a block axis | bfloat16 (x.dtype) | reader | writer | whole kernel; ring of `cb_depth_blocks` blocks |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | load_block | `block_tiles` pages (ragged: `this_block_pages` transfers) | raw dataflow API | DRAM x | `cb_page_stage`, push `block_tiles` | block_tiles pages visible to writer |
| 2 | store_block | same | raw dataflow API | `cb_page_stage`, wait `block_tiles` | DRAM out_k (k per page) | popped after `noc_async_writes_flushed` |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| load_block | raw_api | `cb_reserve_back` / `cb_push_back` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:406`, `:208` | `(cb_page_stage, block_tiles)` | — | cb_page_stage | block_tiles |
| load_block | raw_api | `TensorAccessor(args, addr, page_size)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:96` | `TensorAccessorArgs<…>` from x, addr = `get_common_arg_val<uint32_t>(0)` (`dataflow_api.h:168`) | — | — | — |
| load_block | raw_api | `noc_async_read_page(id, addrgen, l1_addr)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1243` | id = flat page; l1 = `get_write_ptr(cb_page_stage)` (`:325`) + n*page | — | cb_page_stage | — |
| load_block | raw_api | `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1921` | once per block | — | — | frequency set by block_tiles |
| store_block | raw_api | `cb_wait_front` / `cb_pop_front` / `get_read_ptr` | `dataflow_api.h:479`, `:260`, `:346` | `(cb_page_stage, block_tiles)` | cb_page_stage | — | block_tiles |
| store_block | raw_api | `TensorAccessor(out_args, piece_addr[k])` | `tensor_accessor.h:96` | out_args CT from out_0; addr = `get_common_arg_val<uint32_t>(k)` | — | — | — |
| store_block | raw_api | `noc_async_write_page(q, addrgen, l1_addr)` | `dataflow_api.h:1418` | q from cursor | cb_page_stage | DRAM out_k | — |
| store_block | raw_api | `noc_async_writes_flushed` / `noc_async_write_barrier` | `dataflow_api.h:1980`, `:1951` | flushed before each pop; barrier at end (BB-03) | — | — | — |
| host | raw_api | `ttnn.split_work_to_cores`, `ttnn.generic_op`, `ttnn.allocate_tensor_on_device`, `ttnn.TensorAccessorArgs`, `KernelDescriptor.common_runtime_args` | `ttnn/ttnn/core.py:19`; `ttnn/cpp/ttnn/operations/generic/generic_op.hpp:33`; `ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:851` | — | — | — | — |

**Helpers considered and rejected (every raw_api row):**

| Candidate | File:line | Reason it cannot be used |
|---|---|---|
| compute helpers (`eltwise_convenience` `copy`, `tilize`/`untilize`) | `ttnn/cpp/ttnn/kernel_lib/eltwise_convenience.hpp` | they route values through unpack→DEST→pack. The op does no compute and must keep NaN payloads/denormals bit-exact (rule 2), so there is no compute kernel at all |
| `local_copy_helpers_dataflow.hpp` (`set_read_state`/`read_with_state`/trid) | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:74-158` | `read_with_state` is a self-aimed L1→L1 copy (header lines 7-30). This op reads interleaved DRAM pages whose bank changes every page. `set_read_trid`/`async_read_barrier_with_trid` (`:147`, `:158`) are the lamp-L4 alternative, not Phase 0 |
| `mcast` (`McastArgs`) | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp` | there is no reuse-shared operand and no cross-core step |
| `l1_helpers.hpp`, `tile_column_dataflow.hpp`, `dfb_helpers_dataflow.hpp` | same dir, lines 1-40 | zero-fill / tile-column / tile-dim helpers; none moves DRAM pages |

There is no kernel_lib helper for "stream interleaved DRAM pages through a CB". The gap is a dataflow page-stream helper; the raw API calls above are the realization.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R1 only the last tensor returned | `generic_op` returns `io_tensors[-1]` | the entry point keeps its own list `[out_0..out_{K-1}]` and returns that list |
| R4 wrong page per piece | q ≠ p for k>0 or outer>1; bank of q ≠ bank of p | carry-cursor decode with `Lt_k` for the short last piece; acceptance test covers outer>1 (dim 3, Ht=2), dim 2 uneven, dim 0/1 |
| R5 stale addresses on a cache hit | the Python descriptor cache plus the program cache | addresses only in common RT args, patched on every call; never in the Python key or the CT args |
| BB-07 rebuild per call | descriptor build is ~1 ms of host time | Python cache by shape/dtype/layout/memcfg/s/d/device; a hit patches K+1 words only |
| K=1 (s ≥ N_d) | `T > A_d`; the decode must not wrap k | `Lt_{K-1} = A_d-(K-1)T` = A_d; j never reaches T before i reaches A_d |
| Pieces share CT args | one TensorAccessorArgs for all pieces | host asserts every piece's `TensorAccessorArgs(...).get_compile_time_args()` equals out_0's |
| BB-03 writes in flight | `writes_flushed` alone does not guarantee completion | `noc_async_write_barrier()` at writer end; reader's last block barrier precedes return |
| dim tagging | the tagger receives the raw `dim` (possibly negative) | `tag_alignment` canonicalises `d = dim % 4` itself |
| K cap | the common-RT-arg list grows with K | `MAX_PIECES = 256` → ValueError on host; production K=4 |
| BB-05 | model leaves 1347776 B of L1 | footprint is 64 KB and shape-independent (see l1_ledger.md); the host check `footprint ≤ L1_BUDGET_BYTES` never trips for a tile-aligned shape |

## Validation (entry point, first line `validate(...)`)

| Condition | Raises |
|---|---|
| `split_size` not an int (bool rejected) or `< 1` | ValueError |
| `dim` not int or outside `[-4,3]`; rank ≠ 4 | ValueError |
| not on device; memory not DRAM INTERLEAVED | ValueError |
| any dim == 0 | ValueError |
| `K > MAX_PIECES`; L1 footprint > 1347776 | ValueError |
| dtype ∉ SUPPORTED / layout ∉ SUPPORTED / alignment ≠ tile_aligned | UnsupportedAxisValue |
| EXCLUSIONS (empty) | ExcludedCell |

The checks run in that order. The structural ValueErrors come first because the tagger needs a rank-4 shape and an int split_size. `INPUT_TAGGERS = {"alignment": tag_alignment}`. The tagger receives `(scenario,)` with `scenario = {"shape", "split_size", "dim"}` and canonicalises dim. It returns "w_non_aligned" when `N_3 % 32` or `(d==3 and s % 32)`; else "h_non_aligned" when `N_2 % 32` or `(d==2 and s % 32)`; else "tile_aligned".


## Refinement 2 — the full ttnn.split call surface (two regimes, one dispatch each)

`g6_split(input_tensor, split_size, dim=0, *, memory_config=None)` takes every call form of
`ttnn.split`: int or list/tuple split_size, every rank, every dtype the native op takes, TILE and
ROW_MAJOR, DRAM/L1, interleaved and height/width/block sharded (L1 and DRAM, either
orientation) inputs and outputs. Output specs follow ttnn.split's black-box rules
(`_output_memory_configs`, `_output_dtypes` in `g6_split.py`): an interleaved input keeps its
config; a sharded input keeps its spec with the split-axis shard extent divided by K when the
split is equal and the result is valid (tile multiples for TILE), else DRAM interleaved; a
sharded `memory_config` without a shard spec reuses the rescaled input spec (same layout) or
synthesizes one row-wise from the piece's tile counts; bfloat8_b/bfloat4_b pieces that start
inside a tile come back as bfloat16. Zero-volume inputs return allocated pieces with no program.

Every tensor is viewed as a **page grid** in TensorAccessor page-id order: TILE pages are tiles
(`dims[:-2] + [Ht, Wt]`), ROW_MAJOR pages are row segments of the page width (the whole row, or
the shard width for width/block-sharded tensors; `dims[:-1] + [pages per row]`). Sharded and
interleaved tensors go through the same TensorAccessor; pieces whose accessor args differ only
in the aligned page size share an accessor group (≤ 4 groups per call), and every piece's base
address / length / group / aligned page size comes from one piece table
(`kernels/g6_split_pieces.hpp`, compact for equal splits, full for lists).

* **Regime A — permute** (Phase 0 reader + writer, generalised): chosen when every output page is
  one whole input page — TILE with every cut on a tile boundary or along a batch dim; ROW_MAJOR
  with the cut along a row dim, equal page widths and rows ≤ 64 KB. Same flat-page split over the
  full grid, same double-buffered stage CB, same knobs; the writer's carry cursor walks the piece
  table instead of a uniform `T`.
* **Regime B — gather** (`kernels/g6_split_gather.cpp`): every other form. The global output-page
  enumeration is split over the grid and halved between two instances per core (NCRISC/NoC0 and
  BRISC/NoC1). TILE: an output tile is assembled from ≤ 2 source tiles by face-row run copies
  (element shift along H or W), with a bfp→bf16 decode for bfloat8_b/bfloat4_b pieces; aligned
  pieces are whole-tile copies. ROW_MAJOR: output chunks are packed into an 8 KB stage, sources
  whose byte offset matches the slot (mod 64) are read straight into place, the others land in
  scratch and are moved by a funnel-shift copy; one read barrier per batch, writes overlap the
  next batch through per-stage write trids.

Knobs added: `MIN_PAGES_PER_CORE` (permute core count for tiny tensors; 1 = full grid, measured
best), `PERMUTE_CB_BUDGET_BYTES`, `PERMUTE_MAX_PAGE_BYTES`, `GATHER_STAGE_BYTES_RM`,
`GATHER_SCRATCH_BYTES_RM`, all single-source in `g6_split_program_descriptor.py`.
