# L1 Ledger: aten_where

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md` → Blocking Model.

Block axes accounted in every row: **walk** (the block axis, extent `block_tiles`); **mat**, **tile_row**, **tile_col** (folded into the walk; no per-axis extent exists in any buffer); **tile interior** (32×32, one page); **lead digits** (operand leading-dim index bookkeeping, R1, never a buffer extent).

**Inventory (Rule 1, before any sizing).** There are three inputs and one output. Every output tile needs all three input tiles in DEST at once, plus one output slot. That makes 4 CBs, and none of them can be removed:
- Packing the output into an input CB (Rule 3, pattern 2) would make the writer a second consumer of that CB, which breaks the ownership rule.
- No phase boundary exists between unpack, select and pack. They run inside one DEST window, so no intermediate CB exists (Rule 3, pattern 4: the select is folded into DEST).
- Broadcast reuse (R1) needs no cache CB. The first slot that receives a distinct operand tile is the cache for the rest of the block (Rule 3, pattern 1: the tile goes straight into its destination slot).
- A number (R2) or one-element tensor (R1) turns its operand CB into a 1-page persistent buffer instead of adding a buffer.

The only "solve" is one division (`block_tiles_cap`), introduced after this inventory.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_cond_tiles` (streaming: cond kind ≠ one-element) | `cb_depth · block_tiles` | `block_tiles` when `cb_depth = 1` (the block compute is selecting); `2 · block_tiles` when `cb_depth = 2` (reader fills block k+1 while compute holds block k) | `{walk: spans → block_tiles × cb_depth, mat: folded into walk, tile_row: folded into walk, tile_col: folded into walk, tile interior: spans → 1 page, lead digits: none}` | UInt16 (bf16 cond) / Float32 (float32 cond) / Int32 (int32 cond); 32-bit pages `UnpackToDestFp32` (raw bits, R2). A 16-bit page next to `fp32_dest_acc_en` (V32·C16) is the tensor's own 16-bit holder read as raw bits: a dataflow payload, no accumulation (audit 2: format interoperability, the bits must not pass a float conversion) | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel | none — live at the same instant as `cb_a_tiles`, `cb_b_tiles`, `cb_out_tiles` (one output tile reads all three inputs in one DEST window), and the formats differ |
| `cb_cond_tiles` (persistent: one-element cond, R1) | 1 | 1 | `{walk: streams (one tile serves every block), mat: streams, tile_row: streams, tile_col: streams, tile interior: spans → 1 page, lead digits: none}` | as above | reader | compute | whole kernel (pushed once, popped once after the last block) | none — same concurrency as above; constant live set (a broadcast scalar) |
| `cb_a_tiles` (streaming: `a` a tensor, not one-element) | `cb_depth · block_tiles` | `block_tiles` (`cb_depth = 1`) / `2 · block_tiles` (`cb_depth = 2`) | `{walk: spans → block_tiles × cb_depth, mat: folded into walk, tile_row: folded into walk, tile_col: folded into walk, tile interior: spans → 1 page, lead digits: none}` | Float32 (float32) / Int32 (int32), both `UnpackToDestFp32` / UInt16 (bfloat16, bool: raw bits, V16). Matches DEST width in every path except V16·C32 (UInt16 page, 32-bit DEST): output-holder ABI, raw 16-bit bits, no accumulation | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel | none — concurrent with the other three CBs; a local copy of a reused broadcast tile (R1) lands in this ring, not a separate cache |
| `cb_a_tiles` (persistent: `a` a number (R2) or one-element tensor (R1)) | 1 | 1 | `{walk: streams (one tile serves every block), mat: streams, tile_row: streams, tile_col: streams, tile interior: spans → 1 page, lead digits: none}` | as above (the number's bits in the value format) | reader | compute | whole kernel | none — concurrent; constant live set (a broadcast scalar) |
| `cb_b_tiles` (streaming) | `cb_depth · block_tiles` | `block_tiles` / `2 · block_tiles` | `{walk: spans → block_tiles × cb_depth, mat: folded into walk, tile_row: folded into walk, tile_col: folded into walk, tile interior: spans → 1 page, lead digits: none}` | as `cb_a_tiles` | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel | none — concurrent with the other three; same format as `cb_a_tiles`, but both are read in the same DEST window (D1 and D2), so they cannot alias |
| `cb_b_tiles` (persistent) | 1 | 1 | `{walk: streams, mat: streams, tile_row: streams, tile_col: streams, tile interior: spans → 1 page, lead digits: none}` | as `cb_a_tiles` | reader | compute | whole kernel | none — concurrent; constant live set |
| `cb_out_tiles` | `cb_depth · block_tiles` | `block_tiles` (`cb_depth = 1`) / `2 · block_tiles` (`cb_depth = 2`: compute packs block k+1 while the writer drains block k) | `{walk: spans → block_tiles × cb_depth, mat: folded into walk, tile_row: folded into walk, tile_col: folded into walk, tile interior: spans → 1 page, lead digits: none}` | output holder: Float32 / Int32 (32-bit DEST) / UInt16 (V16·C16: 16-bit DEST; V16·C32: output ABI under 32-bit DEST) | compute | writer | whole kernel | none — cannot be an input CB packed in place: the writer would be a second consumer of that CB. Concurrent with the inputs within a block. |

**Capacity vs. live set.** At every Phase 0 cell `cb_depth = 1` and `block_tiles = core_tiles_max`, so capacity equals the live set on group-1 cores. Group-2 cores (`core_tiles_max − 1` tiles) leave one page unused. The reason is mechanical: one CB descriptor carries one capacity for every core in its range, so capacity cannot follow a per-core tail. `cb_depth = 2` appears only when a core has more than one block, and then both blocks are live (double buffering).

**Implementation notes (Phase 0 build).** The CB inventory, capacities and formats are as tabled above; nothing was
added, merged or removed. Two realization knobs change only the *handoff granularity* inside a block, not any capacity:
`push_tiles` (host `PUSH_TILES`, default 1) makes the reader push each group of `push_tiles` tiles as soon as its reads
land (one NoC transaction id per group) and compute stream the block tile by tile (PerTile wait/pop / reserve/push); the
writer waits cumulatively per group and still pops once per block after one write barrier, so `cb_out_tiles` holds up
to one block until the block is written (capacity `cb_depth · block_tiles` already covers it). The live set of the
input CBs therefore shrinks tile by tile during a block; capacity is unchanged. The work split spaces the remainder
tiles evenly along the core order (`SPREAD_REMAINDER`); `core_tiles_max` and the capacities are unchanged.

**Implementation notes (Refinement 4 build: non-tile-aligned outputs).** No CB was added, merged, resized or removed.
The edge-tile zeroing epilogue writes zeros into the padding of `cb_out_tiles`' front pages in place, by the writer
(its only consumer, between its `wait_front` and `pop_front`), so the single-producer / single-consumer rule holds and
the capacity is unchanged. The zeros come from the core's own zero region (NoC loopback, core-local) and short RISC-V
stores. No DRAM traffic is added (data-movement budget unchanged: the padding was always written as part of each
output page).

**Implementation notes (Refinement 1 build: broadcasts and numbers).** No CB was added, merged or removed; the
broadcast and persistent rows above are now built exactly as tabled:
- A broadcast operand (`batch` / `row` / `col` / `scalar`, numel > 1) keeps its **streaming** CB (`cb_depth ·
  block_tiles` pages). The first slot of each run of equal operand tiles is the cache: its DRAM read (only the valid
  part: a whole `batch` tile; face row 0 of faces 0/1 for `row`, 64 B each; faces 0 and 2 for `col`; the first 64 B for
  `scalar`) lands there and is replicated in place. The later slots of the run receive a 2-4 KiB local L1 → L1 copy of
  it. The local-copy pages are therefore pages of the same ring, never a separate cache CB (Rule 3, pattern 1).
- A persistent operand (`MODE_NUMBER`: a Python number; `MODE_PERSISTENT`: a one-element tensor) is a 1-page CB:
  reserved once, filled inside block 0's read latency (number: from its RT bits; one-element tensor: one 64-B read),
  pushed once, waited by every per-block chain call (`Upfront`, `Scalar`, no pop) and popped once by compute after the
  last block.
- Replication writes only a 256-B seed from the RISC-V (`FILL_SEED_BYTES`: the value, or the first rows of a `row` tile)
  and copies it over the tile with self-aimed NoC reads (`set_read_state` / `read_with_state`), so no whole-tile CPU
  store loop runs. A `col` tile is the exception: each of its 32 face rows carries its own value, so the CPU fills faces
  0 and 2 row by row (`fill_l1_range`) and the NoC copies them to faces 1 and 3. All of this is in-place in the slot:
  no scratch buffer.

**Implementation notes (Refinement 2 build: data-format paths).** No CB was added, merged or removed. Each CB's page
format is its holder's raw format (BFLOAT16 → UInt16, FLOAT32 → Float32, INT32 → Int32), chosen by the host from the
dtypes; page sizes, the block cap and the walk score follow from the formats with no new knob. 16-bit pages appear
next to a 32-bit DEST in V32·C16 (the cond) and V16·C32 (the values and output): each is a raw-bits payload that only
moves through DEST (no accumulation), so a 32-bit page would double the bytes for no extra information (audit 2).
V16·C16 is the only 16-bit-DEST path, and every CB there is 16-bit.

**Implementation notes (Refinement 3 build: bank-affine split).** No CB was added, merged, resized or removed. The
bank-affine split (`_affine_split`, gated by `BANK_AFFINITY`) only re-cuts and re-places the per-core walk ranges, and
it never raises the per-core maximum (`core_tiles_max`): every capacity above (`cb_depth · block_tiles`, both derived
from `core_tiles_max`) is unchanged. At the masked_fill cells 96 cores run (6 per mask tile), so 14 cores carry no CB
at all. The compute `dest_block` knob (tiles per DEST window) changes no CB either: it only regroups the waits and pops
compute already makes on the same pages, and it is parked at 1.

**Implementation notes (Refinement 5 build: split reader, start de-clustering).** No CB was added, merged, resized or
removed. A stream operand the host marks `MODE_STREAM_NOC1` keeps its streaming CB with the same capacity
(`cb_depth · block_tiles`), but its **producer is the writer kernel** (BRISC, NoC1) instead of the reader. The reader
compiles that operand out entirely (no reserve, no push), so each CB still has exactly one producer and one consumer.
The writer reserves a block's pages, issues their reads, and pushes them per push group. It reserves the next block
only after compute has produced (so consumed) every page of the current block, so the `cb_depth = 2` ring is never
overrun. Start de-clustering (`DECLUSTER_STARTS`) lowers `num_cores` by one at exact divisions (440 / 880 / 1760
tiles → 109 cores), so `core_tiles_max` rises by one there (440 tiles: 5). Every capacity follows from it as before
(440-tile bf16: 5 · 8 KiB = 40 KiB, against 32 KiB at 110 × 4). Data-movement budget unchanged: each operand still
crosses DRAM exactly once. The split only changes which NoC carries a stream (NoC1 now carries the moved operand's
reads as well as the writes).

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `block_tiles` | `1 ≤ block_tiles ≤ min(core_tiles_max, block_tiles_cap)` | host: `block_tiles = min(core_tiles_max, block_tiles_cap)` |
| `block_tiles_cap` | `floor(CB_L1_BUDGET_BYTES / (2 · stream_bytes_per_tile))` ∈ [32, 128] | `stream_bytes_per_tile` ∈ [4 KiB (bf16 cond + bf16 out, two numbers), 16 KiB (4-byte cond, a, b, out)] |
| `push_tiles` | `1 ≤ push_tiles ≤ min(block_tiles, 255 // reads_per_tile)` (= 85 with three streaming operands) | host: `min(PUSH_TILES, block_tiles, 255 // reads_per_tile)`, `reads_per_tile` = number of non-persistent operands (each contributes one read per slot on the group's transaction id: a stream read, or a broadcast tile's local copy); a push group's reads share one transaction id whose counter is 255. The reader `static_assert`s the same bound from the same CT modes (`group_reads_per_tile`, `aten_where_walk.hpp`). Broadcast DRAM reads and replication fan-out carry their own id (`BCAST_TRID`) and drain when 255 would be passed |
| `cb_depth` | ∈ {1, 2} | host: `2 if ceil(core_tiles_max / block_tiles) > 1 else 1` |
| `core_tiles_max` | `ceil(total_tiles / num_cores)` | `split_work_to_cores` group-1 count |
| `num_cores` | `min(grid_x · grid_y, ceil(total_tiles / MIN_TILES_PER_CORE))` ≤ 110, minus at most `num_banks − 1` (R5) | host; `MIN_TILES_PER_CORE = 1`; `_declustered_cores` (DRAM, plain split) drops cores when the range starts hit fewer than half the DRAM banks (440 tiles → 109) |
| `cond_page` | ∈ {2048, 4096} B | cond CB format UInt16 / Int32 |
| `value_page` | ∈ {2048, 4096} B | value format UInt16 / Float32·Int32 |
| `stream_bytes_per_tile` | `[cond streaming]·cond_page + ([a streaming] + [b streaming] + 1)·value_page` ≤ 16384 B (4-byte cond and values) | `[x streaming]` = 1 unless the operand is persistent (a number or a one-element tensor); broadcast operands stream |
| `num_lead` | ≤ output rank − 2 | host `_lead_map`: the output's leading dims (size-1 dims dropped) coalesced where every operand's vary / broadcast status is the same; CT sizes + per-operand strides, RT start digits. No buffer extent |
| `CB_L1_BUDGET_BYTES` | 1,048,576 B (host constant) | below Blackhole's 1.5 MB L1 minus firmware/kernel space |

## Total per-core footprint

```
footprint = cb_depth · block_tiles · stream_bytes_per_tile                         // scales with block_tiles and cb_depth
          + [cond persistent]·cond_page + ([a persistent] + [b persistent])·value_page   // constant (≤ 12 KiB)
          ≤ CB_L1_BUDGET_BYTES + 12 KiB
```

| Cell (Phase 0) | total_tiles | core_tiles_max | block_tiles | cb_depth | footprint |
|----------------|-------------|----------------|-------------|----------|-----------|
| (1,128,3072) f32 | 384 | 4 | 4 | 1 | 4 · (2048 + 3·4096) = 57,344 B |
| (2,3,64,512) f32 | 192 | 2 | 2 | 1 | 28,672 B |
| (64,4096) f32 | 256 | 3 | 3 | 1 | 43,008 B |
| masked_fill f32 `(1,16,128,128)`, batch mask + number (R1; R3: 96 bank-affine cores, max still 3 tiles) | 256 | 3 | 3 | 1 | 3 · (2048 + 4096 + 4096) + 4096 = 34,816 B |
| `_safe_softmax` `(1,16,128,128)`, col cond (R1) | 256 | 3 | 3 | 1 | 3 · (2048 + 3·4096) = 43,008 B |
| where (1,128,3072) bf16, V16·C16 (R2) | 384 | 4 | 4 | 1 | 4 · (4·2048) = 32,768 B |
| masked_fill bf16 `(1,16,128,128)`, batch mask + number, V16·C16 (R2; R3: 96 bank-affine cores) | 256 | 3 | 3 | 1 | 3 · (3·2048) + 2048 = 20,480 B |
| where (1,128,1024) f32, float32 cond, V32·C32 (R2) | 128 | 2 | 2 | 1 | 2 · (4·4096) = 32,768 B |
| bf16 scores, int32 batch mask + number, V16·C32 (R2) | 256 | 3 | 3 | 1 | 3 · (4096 + 2·2048) + 2048 = 26,624 B |

Measured (verifier, golden run with graph-capture L1 peak per test, `device_l1_peak_bytes`): 57,344 / 28,672 / 43,008 B for the three rows above — equal to the expressions, so the ledger is current.

## Data-movement budget

Phase 0 cell `(1,128,3072)`, float32 values, bool mask (V32·C16, all operands `none`):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| cond (768 KiB, bf16) | 1 | `stream`: bijective tile map, each tile read into exactly one slot | 0 |
| a (1.5 MiB) | 1 | `stream` | 0 |
| b (1.5 MiB) | 1 | `stream` | 0 |
| out (1.5 MiB) | 1 | one write per output tile | 0 |

Total: DRAM 5.25 MiB (read 3.75, write 1.5); cross-core 0; core-local copies 0. That is the minimum.

The perf cells reached by refinements, with the same scheme and the regimes they enable:

| Cell | Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|------|--------|----------------|---------------|--------------------------|
| masked_fill f32 `(1,16,128,128)`, mask `(1,1,128,128)`, `-inf` (R1; R3 bank-affine split, built) | mask (32 KiB, 16 tiles) | 6 (96 tile reads = 192 KiB; R1 as built: ≈ 7.4, 118 reads ≈ 236 KiB) | fetch-once-per-block, `MAT_INNER` walk (chosen by the reuse score). R3: the bank-affine split cuts the walk at the 16-head groups (each group is one mask tile and one DRAM bank), 6 cores per group, ranges of 3,3,3,3,2,2 tiles: every core reads exactly one mask tile, none straddles | 0 (160 local 2-KiB copies in total, 1-2 per core) |
| | scores (1 MiB) | 1 | `stream` | 0 |
| | `-inf` | 0 | persistent page filled from RT bits | 0 |
| | out (1 MiB) | 1 | write | 0 |
| masked_fill bf16 (R2; R3 bank-affine split, built) | mask / scores / out | 6 / 1 / 1 (192 KiB / 512 KiB / 512 KiB) | as above (V16·C16): the mask is the same bf16 holder, so the same walk, split and 96 mask reads | 0 |
| where `(1,128,3072)` bf16 (R2, built; R5: b's reads on NoC1 by the writer) | cond / a / b / out | 1 each (768 KiB each) | `stream` (R5 moves which NoC carries b, not its crossings) | 0 |
| _safe_softmax rows `(1,16,128,1)` col cond, f32 (R1, built) | cond (64 tiles; col reads are faces 0+2 = 1 KiB) | ≈ 2.3 (146 half-tile reads ≈ 146 KiB, as built) | `W_INNER`: each cond tile serves 4 output tiles across W, ranges of 2-3 tiles straddle it | 0 (110 local 2-KiB copies) |
| row cond `(1,1,1,128)` + number, f32 (R1, built) | cond (4 tiles; row reads are 2 × 64 B) | 146 head reads × 128 B ≈ 18 KiB | `H_INNER` (score tie H over MAT): each core reads the row tile(s) its range touches once | 0 |
| | a / b / out (1 MiB each) | 1 each | `stream` | 0 |

Totals per tier at the gated perf cells: masked_fill f32 ≈ 2.19 MiB DRAM (minimum 2.03 MiB; R1 as built ≈ 2.25); masked_fill bf16 ≈ 1.19 MiB (minimum 1.03 MiB; R1 ≈ 1.23); where `(1,128,3072)` 5.25 MiB f32 / 3.0 MiB bf16 (minimum). Cross-core traffic 0 everywhere. Core-local traffic is ≤ 2 tile copies per core.

> Cheapest-traffic split considered: none-only cells (Phase 0, both large `where` cells) — every split moves the minimum. Implemented: the walk split in page order. **The implemented split is also the cheapest.**
>
> Cheapest-traffic split considered (broadcast cells): operand-tile-major, where each core owns whole reuse groups (the 16 heads of one mask tile). Masked_fill f32: DRAM 2.03 MiB vs. ≈ 2.25 MiB (−220 KiB DRAM, 0 cross-core); bf16: 1.03 vs. ≈ 1.27 MiB. Implemented: the walk split with the reuse-first walk order on the full grid (R1). Deferred because it caps occupancy at the number of reuse groups (16 of 110 cores for Qwen3's 16-tile mask) to save reads that the full-grid split already issues inside its single per-core read batch. It stays reachable as a knob-turn (`num_cores` and range boundaries aligned to reuse groups), with no kernel change. The reuse-aligned perf lamp measures the intermediate point (96 cores, 96 mask reads).
>
> **Settled by measurement (Refinement 3)**, masked_fill `(1,16,128,128)` f32 / bf16, Blackhole p150b, device ns, all
> bank-affine (each core on the bank of its segment) except the first row:
>
> | Split | Cores | Max tiles / core | Mask reads | f32 | bf16 |
> |-------|-------|------------------|------------|-----|------|
> | plain walk split (R1 / R2 as built) | 110 | 3 | 118 | 6.85-6.87 µs | 3.97-4.02 µs |
> | **reuse-aligned (6 cores per mask tile), bank-affine (built)** | **96** | **3** | **96** | **5.41-5.49 µs** | **3.28-3.34 µs** |
> | reuse-aligned + the 14 leftover cores | 110 | 3 | 110 | 5.93 µs | 3.77 µs |
> | 4 cores per mask tile (`MIN_TILES_PER_CORE` = 4) | 64 | 4 | 64 | 5.93 µs | 3.73 µs |
> | operand-tile-major (1 core per mask tile) | 16 | 16 | 16 (minimum) | 11.38 µs | 8.47 µs |
>
> The cheapest-traffic split (operand-tile-major) loses 2× on occupancy, as the deferral predicted. The win of the
> built point is not the 44 KiB of mask reads it saves: it is that each core's reads and writes all go to ONE bank,
> through the cores nearest that bank's NoC endpoints. Adding back the 14 leftover cores (by construction the
> farthest from every bank) loses 0.5 µs. The regime row in op_design.md records the same.

## Perf 1 amendment

- A number operand (`MODE_NUMBER`) has **no CB** any more (its DEST word is a compute RT arg held in an SFPU register):
  the `cb_a_tiles` / `cb_b_tiles` "persistent: a number (R2)" rows now apply to a one-element tensor only, and a number
  cell allocates one CB fewer (−4 KiB f32 / −2 KiB bf16 per core). `stream_bytes_per_tile` and `block_tiles_cap` are
  unchanged (a number never streamed). Every other row stands.

## Perf 2 amendment

- A one-element tensor (`MODE_ELEMENT`, was `MODE_PERSISTENT`) keeps its 1-page operand CB, but the page is **64 B**
  (one aligned DRAM read holding the element), not a whole tile: the writer reads it on NoC1 and pushes it once,
  compute reads its word once (`read_tile_value`) and pops it after the last block. The `cb_cond_tiles` / `cb_a_tiles` /
  `cb_b_tiles` "persistent" rows now read "1 page of 64 B, producer = writer": −2..4 KiB per such operand per core.
  `stream_bytes_per_tile` and `block_tiles_cap` are unchanged (it never streamed).
- A row / col / scalar broadcast slot now holds only its valid row 0 / column 0 / element (0,0) (plus whatever the slot
  held before: never read). Compute expands it in DEST. The slot count and bytes are unchanged.
- No CB was added. Every other row stands.
