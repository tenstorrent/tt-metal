# Operation Design: g6_chunk

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement. No compute kernel and no arithmetic. |
| Goal | `torch.chunk(x, chunks, dim)` as **one** device program when P ≥ 2. The program reads every tile page of x exactly once and writes it once, into the piece and the page it belongs to. With P = 1 the op returns `[input_tensor]`, launches nothing and allocates nothing. |
| Math | `d = dim + r if dim < 0 else dim`, `S = ceil(N_d/chunks)`, `P = max(ceil(N_d/S),1)`, `L_k = S` for k < P-1, `L_{P-1} = N_d - S(P-1)`, and `piece_k[.., i_d, ..] = x[.., kS + i_d, ..]` |
| Tile form (tile_aligned) | x is treated as rank 4 by prepending size-1 dims (`r_pad = 4 - r`, `d4 = d + r_pad`), which leaves the page order unchanged. The tile-page grid is `A = (N'_0, N'_1, ceil(N'_2/32), ceil(N'_3/32))`, with `outer = prod A[<d4]`, `A_d = A[d4]` and `inner = prod A[>d4]`. Input page `p = (o*A_d + i)*inner + c`. The piece-tile stride along d is `T = S` when d4 < 2, and `T = S/32` when d4 ≥ 2 (an integer, because the cell is tile_aligned). Page p goes to piece `k = i div T`, at output page `q = (o*Lt_k + (i - kT))*inner + c`. The per-piece tile length is `Lt_k = T` for k < P-1 and `Lt_{P-1} = A_d - (P-1)T`. |
| References | `docs/explorations/g6_chunk/{DOSSIER,math,tensix,risks}.md` (math F2/F3, tensix "Geometry and counts"), `eval/golden_tests/g6_chunk/{feature_spec,helpers}.py`, `eval/op_template.py`. Catalog: `ttnn/ttnn/operations/examples/{double_buffer,noc_placement,bank_stagger,trid_double_issue,tile_reorder,split_reader}/README.md`. Measured evidence from the sibling page-permutation op `ttnn/ttnn/operations/g6_split/changelog.md` (Refinement 1): DRAM-bound, flat across block 4–32, depth 2–4, trids and bank affinity. |

**Production cases.** Every case has d4 = 3, inner = 1, P = 2.

| Case | Shape | outer | A_d | T |
|------|-------|-------|-----|---|
| c1 | (1,1,512,18432) | 16 | 576 | 288 |
| c2 | (1,1,2048,18432) | 64 | 576 | 288 |
| c3 | (1,1,32,2560) | 1 | 80 | 40 |

In c3 each piece is one contiguous input page run. In c1 and c2 the pieces interleave run by run, one run of 288 pages per tile row.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor | yes | rank 2–4, on device, no dim of size 0 | — | address → reader common RT arg |
| chunks | int (`bool` refused) | yes, positional | ≥ 1 | — | host → derives `S`, `P`, `T`, `Lt_last` (writer CT args) |
| dim | int | no, keyword or positional | `[-r, r-1]`, canonicalised to `d = dim + r` **before** any check or tagging | 0 | host → selects `A_d`, `inner` (writer CT args) |

There is no memory_config, dtype or compute_kernel_config parameter.

**Validation order** (`ValueError` on the host for all of these):
1. rank outside 2..4;
2. `chunks` not an `int`, a `bool`, or < 1;
3. `dim` outside `[-r, r-1]`;
4. any `N_i == 0`;
5. x not on a device.

Then `validate()` runs the registry gate (`UnsupportedAxisValue` / `ExcludedCell`). The P = 1 early return comes **after** validation.

**Placement in the entry point.** The spec requires `validate()` as the first line. So `validate()` itself performs checks 1–5 (raising ValueError) and then the registry gate, before anything else happens.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N_0..N_{r-1})`, r ∈ {2,3,4}. x's own last two dims may be non-aligned; only the cut positions `kS` must lie on a tile boundary when `d ≥ r-2` (alignment = tile_aligned). |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | piece_k: x's logical shape with `N_d → L_k` |
| Dtype | x.dtype |
| Layout | x.layout |
| Memory | `x.memory_config()`. Each piece is a new buffer, allocated with `ttnn.allocate_tensor_on_device(ttnn.Shape(shape_k), x.dtype, x.layout, device, x.memory_config())`. |
| Count / order | A Python `list` of P tensors in piece order, built by the entry point. It is not `generic_op`'s return value, which is only the last io tensor. When P = 1 the list is `[input_tensor]`, the same object. |

### Registry axes (names match `feature_spec.TARGET`)

| Axis | Tagger | Value (from the scenario dict `inputs[0]`) | Phase 0 SUPPORTED |
|------|--------|---------------------------------------------|-------------------|
| dtype | `tag_dtype` | maps `"bfloat16"` → `ttnn.bfloat16`, and any other name to its ttnn dtype | `[ttnn.bfloat16]` |
| layout | `tag_layout` | `"TILE"` → `ttnn.TILE_LAYOUT`, `"ROW_MAJOR"` → `ttnn.ROW_MAJOR_LAYOUT` | `[ttnn.TILE_LAYOUT]` |
| memory_config | `tag_memory_config` | `"DRAM/INTERLEAVED"` → `"dram_interleaved"`. Any other value is passed through as a lower-cased label, which SUPPORTED then refuses. | `["dram_interleaved"]` |
| alignment | `tag_alignment` | Uses `d = dim % r`, S and P. Returns `"tile_aligned"` if `P == 1`, or `d < r-2`, or `S % 32 == 0`. Otherwise returns `"w_non_aligned"` when `d == r-1`, else `"h_non_aligned"`. | `["tile_aligned"]` |

`validate()` builds the scenario dict `{"shape","dtype","layout","memory","chunks","dim"}` from the call, in the form `eval/golden_tests/g6_chunk/axes.py:scenario_of` uses. It projects the dict through `INPUT_TAGGERS` and checks SUPPORTED per axis, then EXCLUSIONS (empty). INVALID is not declared or checked.

### Structural impossibilities

None beyond `feature_spec.INVALID`, which is empty.

## Blocking Model

The op is a **static page permutation**: every output page is exactly one input page, and the source and destination of every page are known on the host. The whole design reduces to three questions: which core moves which pages, how many pages move per batch, and how many batches are in flight.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `outer` (dims before d, in tile-page units: N'_0, N'_1 and, when d4 = 3, the tile rows) | independent: no output page depends on another outer index | folded into the flat page index `p` | folded | host `_geometry()` (`outer = prod A[<d4]`) | via contiguous `p` ranges (below) | knob-turn (it is already split) |
| `chunk` (A_d, the cut axis) | independent: each page goes to exactly one piece, so the cut is a destination choice, not a combine | folded into `p`; the piece index is decoded in the writer | folded | host `_geometry()` (`A_d`, `T`, `Lt_last`) | via `p` ranges | knob-turn |
| `inner` (dims after d, in tile-page units) | independent: same reason | folded into `p` | folded (1 in every case) | host `_geometry()` | via `p` ranges | knob-turn |
| `piece` k | independent: the pieces are disjoint | not an extent; derived per page by `k = i div T` | — | writer CT arg `T` | follows `p` | — |
| **`flat_page` p** (the three axes above, flattened in x's row-major page order) | independent, because every component is | `block_tiles`, the pages per CB slot (one block) | `min(BLOCK_TILES = 16, core_pages)` | host constant `BLOCK_TILES` in `g6_chunk_program_descriptor.py`. Everything else derives from it: CB capacity, reader/writer trip counts and the CT arg `block_tiles`. | **full compute grid**, `split_work_to_cores(grid, total_pages, row_wise=True)`, contiguous ranges `[start_page, start_page + core_pages)` | knob-turn (`BLOCK_TILES`, grid size) |

**Why flatten.** In tile order all three axes are independent and contiguous, and the op treats them identically: copy one page. Flattening makes the work split independent of the tensor's shape (rule 6, R3). c3's single tile row still spreads over 80 cores, and c1's 16 tile rows spread over every core instead of 16. Flattening also makes the reader's stream x's own page order, so consecutive pages rotate across the DRAM banks (catalog `tile_reorder`: whole pages, ordered stream).

**Why `block_tiles` is 16 and not the whole per-core assignment.**
- The coarsest-that-fits bound for c2 at 110 cores is `core_pages = 336` pages = 672 KiB per slot. At depth 2 that is 1.34 MiB, which breaks BB-05's 1347776 B. At depth 1 it would fit, but reads would then serialise against writes (overlap lamp L1).
- The per-block fixed cost in this regime is one read barrier, one `writes_flushed` and four CB handshakes. The catalog `double_buffer` measures that this cost stops showing past about 4–8 pages per barrier on a DRAM copy. The sibling page-permutation `g6_split` measured flat device time across block 4–32 and depth 2–4 (`g6_split/changelog.md`, Refinement 1).
- 16 is therefore past the point where the per-block cost is visible. It leaves ≥ 2 blocks per core on c1 (84 pages) and c2 (336 pages), so overlap can happen, and it costs 64 KiB of L1.
- The clamp `min(BLOCK_TILES, core_pages)` makes c3 (1 page per core) one block of 1.

**Step 1 re-run on intermediate data.** The only intermediate is the CB slot, a block of `block_tiles` consecutive pages. It has the same single flat axis. No stage collects, coordinates or computes on a designated core, so no core idles while another one works.

**Stall-shadow check.** The reader stalls on its read barrier, and the writer stalls on `writes_flushed`. The work independent of a given wait is the other kernel's block. Double buffering (depth 2) is exactly that overlap: the reader fills slot b+1 while the writer drains slot b. There is no math to reorder.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_page_stage` | `CB_DEPTH_BLOCKS` (host constant, single source). Capacity = `CB_DEPTH_BLOCKS * block_tiles` pages. | 2 | The reader's reads of block b+1 overlap the writer's writes of block b (catalog `double_buffer`: the levers compound up to DRAM-bound). |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Piece base addresses travel as writer **common runtime args**, one word per piece | P | Host constant `MAX_PIECES = 1024`. `P > MAX_PIECES` → `ValueError` on the host. The implementer confirms that `MAX_PIECES + 1` common words fit the kernel-config region under the profiler and NoC-trace builds (BB-04), and lowers the constant if they do not. Production P = 2. | The RT-arg region overflows → refused launch, or corruption of neighbouring config |
| Tile-aligned cut | the `chunk` axis cut positions `kS` | `validate()` refuses `w_non_aligned` / `h_non_aligned` (UnsupportedAxisValue) | an output tile would draw from two input tiles; the page map is wrong, and the values silently come out wrong |
| CB slot = `block_tiles` pages | `block_tiles` | `min(BLOCK_TILES, core_pages)`. The CB is sized from the clamped value of the largest core (`core_pages_max`). | — |
| One NoC read / write per page (2048 B bf16 tile) | the transfer unit | The page size comes from `x.buffer_page_size()`; never a literal 2048 | a wrong address stride |
| Cores with 0 pages (total_pages < grid size) | grid | Only cores from `split_work_to_cores` (group 1 ∪ group 2) get kernels | an idle core waits on a CB that never fills → hang |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **no-program identity** | built | `P == 1` | none | **zero**. piece_0 is x and nothing crosses DRAM. This is below the "each output written once" minimum, as the contract allows (view of the input storage). | n/a |
| **flat-page-range staged copy** | **built** | `P >= 2 and P <= MAX_PIECES` (alignment tile_aligned, already gated) | `block_tiles` consecutive pages of x, all with one flat axis | **minimum**, against the DRAM boundary: x crosses DRAM once (read) and every piece once (write). No cross-core traffic. L1 staging is unavoidable, because a NoC read lands only in the issuing core's L1; there is no DRAM→DRAM transfer. | Fewer read barriers, fewer `noc_async_writes_flushed` waits, and fewer CB reserve/push/wait/pop pairs. Intended frequency: one of each per block, i.e. `ceil(core_pages / block_tiles)` per core (6 on c1, 21 on c2, 1 on c3). There is no init cost, since there is no compute kernel. |
| piece address table in L1 | deferred: no shape the contract names has P > 2. The `MAX_PIECES` refusal only affects calls with more than 1024 pieces. | `P > MAX_PIECES` | same as the built regime | minimum, plus one small host→device write of P words per call | as the built regime. The writer's decode is unchanged; only the source of `piece_addr[k]` moves from common RT args to an L1 table. The flat-page structure keeps this reachable. |
| output-ordered split (each core owns a page range of one piece's output) | rejected: it moves exactly the same bytes as the built regime and adds a per-core piece-boundary split. Superseded by the built regime, which is equal in traffic and simpler. | — | — | minimum | — |
| tile-row split (one core per tile row of x) | rejected: c3 has one tile row (1 core) and c1 has 16 rows. Superseded by the flat split (R3, rule 6). | — | — | minimum, but at a fraction of the cores | — |
| per-piece row read (each piece's pass reads whole tile rows of x and drops the other pieces' tiles) | rejected (dead end, rule 3). Reads x P times. Superseded by the built regime. | — | — | x crosses DRAM P times | — |
| one program per piece, or DRAM scratch staging | rejected (dead end, rules 1 and 3 / BB-01). Superseded by the built regime. | — | — | P programs, or x crosses DRAM 3 times | — |

**Selection function** (host, exact):
1. `P == 1` → identity.
2. Otherwise `P > MAX_PIECES` → `ValueError`.
3. Otherwise → staged copy.

There is one device regime, so no grid-dependent selection exists. `g6_chunk_plan(x_shape, chunks, dim, device)` returns `{regime, num_cores, core_pages_max, block_tiles, P}`, which satisfies BB-08's plan report.

### Traffic ranking

| Candidate split | x DRAM reads | piece DRAM writes | cross-core | Verdict |
|-----------------|--------------|-------------------|------------|---------|
| flat input-page ranges (built) | 1× (each page once) | 1× | none | cheapest; fills the grid on every case |
| output-page ranges per piece | 1× | 1× | none | equal traffic, more host bookkeeping → rejected |
| tile-row split | 1× | 1× | none | equal traffic, but under-fills the grid (occupancy, not traffic) → rejected |
| split by piece (core group per piece, each reading whole rows) | P× | 1× | none | strictly worse → rejected |
| "dependent-axis split + combine" | n/a: no axis is dependent | — | — | not applicable |

**Operand-reuse check.** x is the only input, and every page is read by exactly one core. No operand is invariant along the split axis, so there is no broadcast row.

### Block schedule

```cpp
// per core: pages [start_page, start_page + core_pages)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);    // reader: block_extent consecutive x pages → cb_page_stage slot
    store_block(block_idx);   // writer: route each page of the slot to (piece k, page q)
}
```

`num_blocks_this_core = ceil(core_pages / block_tiles)`. The last block has the ragged extent `last_block_extent = core_pages - (num_blocks_this_core-1)*block_tiles`.

| Operation | Block shape | Resident across it | Intended fixed-cost frequency |
|-----------|-------------|--------------------|-------------------------------|
| `load_block` (reader, NCRISC, NoC0) | `block_extent` consecutive flat pages of x, from `start_page + block_idx*block_tiles` | one CB slot | One `cb_reserve_back(block_tiles)`, `block_extent` page reads all issued back to back, **one** `noc_async_read_barrier`, and one `cb_push_back(block_tiles)` per block. Push and wait counts stay at the **nominal** `block_tiles` even on the ragged block. The pushed count is constant, so the ring closes (capacity = depth × block_tiles). |
| `store_block` (writer, BRISC, NoC1) | the same `block_extent` pages, each routed to `piece_addr[k]` at page q | The writer's routing cursor `(o, i, c, k)` persists across blocks. It is initialised once per core from `start_page` (one div/mod) and then advanced by carry per page, with no per-page division. | One `cb_wait_front(block_tiles)`, `block_extent` page writes, **one** `noc_async_writes_flushed()` before `cb_pop_front(block_tiles)`, and **one** final `noc_async_write_barrier()` per kernel (BB-03). |

**Writer cursor advance** (the semantic contract; the realization is the implementer's):
- `c += 1`.
- If `c == inner`: set `c = 0` and `i += 1`. Then:
  - If `i - k*T == T` and `k < P-1`: `k += 1`.
  - If `i == A_d`: set `i = 0`, `k = 0` and `o += 1`.
- `q = (o*Lt_k + (i - k*T))*inner + c`, where `Lt_k = (k == P-1) ? Lt_last : T`.

The writer uses **one** `TensorAccessorArgs` (CT, taken from piece_0; every piece shares dtype, page size and DRAM-interleaved placement). It constructs the accessor per destination with `piece_addr[k]` as the base address. Constructing an interleaved accessor is address arithmetic, so per page or per piece switch is acceptable. Keeping one accessor per k cached in a small local array is a realization choice.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 overlap | `block_tiles = 16` × depth 2 is small relative to the 84–336 pages per core | `BLOCK_TILES` ∈ {8, 32, 64} × `CB_DEPTH_BLOCKS` ∈ {2, 3, 4}. All are host knobs. |
| L2 grid synchronization | c3 is 80 pages on 80 cores, 1 page each, so the per-core launch and fixed cost dominate (R5) | Cap `num_cores` (e.g. 10–20 cores, 4–8 pages each) via the grid parameter. Expect c3 to be per-call bound either way. |
| L3 bank stagger | With contiguous ranges, core j starts at page `j*core_pages`. When `core_pages % num_dram_banks == 0` every core starts on the same bank (catalog `bank_stagger`). | Rotate each core's start offset within its own range. Sibling evidence: bank affinity regressed 20–40% (`g6_split/changelog.md`), so measure before adopting. |
| L4 read barrier granularity | One drain-everything barrier per block | Transaction-id window (catalog `trid_double_issue`). Sibling measured flat. |
| L5 split reader / NoC balance | Reads on NoC0 and writes on NoC1 is the catalog default (`noc_placement`) | Both RISCs each read and write half of the core's range (catalog `split_reader`) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → L1 | bf16 tile pages, raw bytes | `TensorAccessor` + `noc_async_read_page` per page (reader, NoC0) | One read per page. Values are never unpacked, converted or computed on (rule 4: bit-exact, any dtype). |
| reader → writer | the same bytes | `cb_page_stage`, one producer (reader) and one consumer (writer) | No compute kernel. The CB data format is x's dtype; it is a byte container only. |
| L1 → DRAM piece_k | the same bytes | `noc_async_write_page` per page to `piece_addr[k]` (writer, NoC1) | Writes are flushed per block and barriered at the end (BB-03). |

No Tensix-to-Tensix communication exists in any regime. The placement axis has a single value (`dram_interleaved`). A future `*_SHARDED` placement would be a knob-turn: every axis is independent, so a shard becomes a CB backed on the shard plus local per-page routing, with no combine.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block of `block_tiles` consecutive flat pages of x |
| Grid | `device.compute_with_storage_grid_size()` (full grid; the host parameter `grid` defaults to it) |
| Per-core work | `split_work_to_cores(grid, total_pages, row_wise=True)` → group 1 cores get `core_pages_1` and group 2 cores get `core_pages_2`. Ranges are contiguous in `p`, with running `start_page`. |
| Total pages | `total_pages = N'_0 * N'_1 * ceil(N'_2/32) * ceil(N'_3/32)` (ceil, per image; equal to `x.buffer_num_pages()`, which the implementer asserts). |
| Remainder | carried by split_work_to_cores (group 2), plus the ragged last block per core |
| Production | c1: 9216 pages, ≈84 per core on 110 cores. c2: 36864 pages, ≈336 per core. c3: 80 pages, 1 per core on 80 cores. |

**Runtime args** (the implementer derives the exact list):
- reader per-core: `start_page`, `core_pages`;
- reader common: `x_addr`;
- writer per-core: `start_page`, `core_pages`;
- writer common: `piece_addr[0..P-1]`.

**Writer CT args:** `inner`, `A_d`, `T`, `P`, `Lt_last`, `block_tiles`, then the TensorAccessorArgs.

**Program cache (BB-07).** The Python descriptor cache is keyed by `(tuple(x.shape), x.dtype, x.layout, x.memory_config(), S, d, P, device id)`. Every CT arg derives from this key, and chunks enters through S and P (c3 with chunks 2 vs 4 gives different keys).
- On a hit: do not rebuild. Allocate the P pieces, then patch only the address common RT args.
- Addresses never enter the key or the CT args.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_page_stage` | 0 | `x.buffer_page_size()` (2048 B bf16) | `CB_DEPTH_BLOCKS * block_tiles` (= 32) | Spans `flat_page` → `block_tiles` per slot, times the depth. No other axis (all are folded). | x.dtype | reader | writer | whole program |

There is exactly one CB. The inventory cannot shrink further: a NoC read must land in L1 before it can be written, and the read and write are on different RISCs to overlap the two NoC directions.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_extent` flat pages | no (dataflow raw API; no kernel_lib helper covers interleaved page streaming) | DRAM x | `cb_page_stage`, `block_tiles` reserved and pushed | one slot full |
| 2 | `store_block` | the same | no (same) | `cb_page_stage`, waits for `block_tiles` | DRAM `piece_k` pages | one slot popped |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| load_block | raw_api | `noc_async_read_page` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1243` | `(page_id, accessor, l1_addr)` | — | cb_page_stage | `block_tiles` = pages issued before the barrier |
| load_block | raw_api | `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1921` | — | — | — | once per block |
| load_block | raw_api | `cb_reserve_back` / `cb_push_back` | `dataflow_api.h:406` / `:208` | `(cb_page_stage, block_tiles)` | — | cb_page_stage | `block_tiles` |
| store_block | raw_api | `cb_wait_front` / `cb_pop_front` | `dataflow_api.h:479` / `:260` | `(cb_page_stage, block_tiles)` | cb_page_stage | — | `block_tiles` |
| store_block | raw_api | `noc_async_write_page` | `dataflow_api.h:1418` | `(q, accessor_k, l1_addr)` | cb_page_stage | — | — |
| store_block | raw_api | `noc_async_writes_flushed` / `noc_async_write_barrier` | `dataflow_api.h:1980` / `:1951` | — | — | — | flushed once per block; barrier once per kernel |
| both | raw_api | `TensorAccessor` / `TensorAccessorArgs` | `tech_reports/tensor_accessor/tensor_accessor.md` | CT accessor args + RT base address | — | — | — |

The implementer re-checks these line numbers against the checkout (tensix.md cited them at 855279b1c2c2).

**Helpers considered and rejected** (for every raw_api row):

| Candidate | Why it does not apply |
|-----------|-----------------------|
| `ttnn/cpp/ttnn/kernel_lib/*` compute helpers (`tilize`, `untilize`, `eltwise copy`, …) | They are compute-kernel helpers. Routing pages through unpack and pack would add a compute kernel and a format round trip that rule 4 forbids, for zero math. |
| `mcast/kernel/mcast_args.hpp` (`McastArgs`) | Multicast and semaphore handshakes between cores. This op has no cross-core data, and every page goes to one DRAM destination. |
| a dataflow page-stream helper | The kernel_lib dataflow helpers are `reduce_helpers_dataflow.hpp` (scaler prep) and `mcast`. None of them streams interleaved pages through a CB, so the raw page API is the only covering mechanism. |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| one program per piece (R1) | the easiest form is P slices | One `generic_op` with io_tensors `[x, piece_0, …, piece_{P-1}]`. No other ttnn device call is made in the entry point except `allocate_tensor_on_device` per piece. |
| x read twice (R2) | per-piece passes | The reader walks each input page exactly once (flat ranges partition `[0, total_pages)`) |
| map hard-wired to d = r-1, rank 4 (rule 5, X8) | only dim -1 / rank 4 is tested | The general `(outer, A_d, inner, T)` map. T = S for d4 < 2 and S/32 otherwise. The acceptance test also runs dim -2 on c1's shape (S = 256 rows). |
| cache key misses chunks (R4) | c3 chunks 2 → 4 → 2 | The key holds S, d and P. Addresses are patched every call. |
| writes in flight at exit (R7, BB-03) | the next program starts right away | final `noc_async_write_barrier` in the writer; final read barrier per block in the reader |
| P = 1 path (R9) | returning a copy, or a view, for P ≥ 2 | P = 1 → `[input_tensor]`, with no allocation and no dispatch. P ≥ 2 → P freshly allocated buffers. |
| zero-page cores | c3 has 80 pages and the grid is larger | kernels only on cores with pages |
| last piece shorter (`Lt_last < T`) | P < chunks, or N_d not a multiple of S | the cursor uses `Lt_k` per k, and the output tensor shape uses `L_{P-1}` |
| last piece / x ending inside a tile | e.g. W = 190, chunks 3 | Pages are copied whole, so padding beyond L_k is unspecified (allowed). Output page counts use `ceil`. |
