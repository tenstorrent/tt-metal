# L1 Ledger: aten_cumsum

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking model: `op_design.md` → Blocking Model.
Block axes (all three regimes view x as `units × scan steps`; knobs `block_units × block_scan`):
- `stream_rows` (built, Phase 0): units = rows of tiles (`block_row_tiles` = `block_units`), scan = `w_tiles` (`block_w_tiles` = `block_scan`).
- `stream_columns` (built, Refinement 2): units = columns of tiles (`lead × w_tiles`), scan = `h_tiles`.
- `stream_outer` (built, Refinement 2): units = tile positions (`outer_lead × inner`), scan = `D` (the outer dim).
`fp32_dest_acc_en = True` for every variant: the op always accumulates floats in a 32-bit DEST.

## Inventory (built: `stream_rows`)

The inventory is minimal before any sizing:
- The op has one input stream and one output stream.
- The whole per-tile computation stays in DEST: unpack, transpose, scan, transpose back, pack. There is no intermediate CB.
- The scan carry lives in SFPU registers, not L1.
- An in-place transform of `cb_input_tiles` into the output is not available: the writer would become a second consumer and compute a second producer.

No budget predicate, safety fraction or blocking search exists. `BLOCK_TILES_MAX` is a coarse constant whose footprint is stated below.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `CB_DEPTH × block_row_tiles × block_w_tiles` | `CB_DEPTH × block_tiles` at peak: the reader lands block k+1 while compute still holds block k. Capacity equals the live set; the reason is double buffering. | `{row_tiles: spans → block_row_tiles, w_tiles: spans → block_w_tiles}`. Streams over the rest of the core's `core_row_tiles × core_w_tiles`. | Float32 (x's holder). Unpack-to-dest into a 32-bit DEST. The 32-bit page is the input ABI, not a widened intermediate (audit 2 consistent). | reader | compute | whole kernel | **None.** It is concurrently live with `cb_output_tiles` for the whole kernel (the pipelined stages overlap), so aliasing is foreclosed by the explicit pipelining decision. Packing results back into it would give it two producers (reader and compute) and two consumers (compute and writer), which breaks CB ownership. |
| `cb_output_tiles` | `CB_DEPTH × block_row_tiles × block_w_tiles` | `CB_DEPTH × block_tiles` at peak: compute packs block k+1 while the writer drains block k. Capacity equals the live set (double buffering). | `{row_tiles: spans → block_row_tiles, w_tiles: spans → block_w_tiles}`. Streams over the rest of the core's assignment. | Float32 (the result holder in Phase 0), packed from a 32-bit DEST. This is the output ABI. | compute | writer | whole kernel | **None.** Concurrently live with `cb_input_tiles` (pipelining). Different page format in later variants (bf16 / int32 out vs in). |

### Symbol table

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| `BLOCK_TILES_MAX` | 16 | host constant (single source of the block knob) |
| `DEST_WINDOW_TILES` | 4 | derived on the host from `FP32_DEST_ACC_EN = True`, `DST_FULL_SYNC_EN = False` (the same flags the compute config uses), by `DEST_AUTO_LIMIT`'s formula (`dest_helpers.hpp`, `get_dest_limit`): the fp32 half-sync DEST window; floor of the overlap cap only, in no capacity expression of its own |
| `CB_DEPTH` | 2 | host constant (single source of the depth knob) |
| `block_cap` | `≤ BLOCK_TILES_MAX` | `min(BLOCK_TILES_MAX, max(DEST_WINDOW_TILES, ceil(rows_per_core_group_1 × tensor_w_tiles / CB_DEPTH)))`: the overlap cap (implementer, from the design's "Overlap" perf lamp): a core's assignment spans ≥ `CB_DEPTH` blocks so read, scan and write overlap; never below one DEST window (`DEST_WINDOW_TILES = 4`). Long assignments keep `BLOCK_TILES_MAX`. |
| `block_w_tiles` | `≤ block_cap ≤ BLOCK_TILES_MAX` | `min(tensor_w_tiles, block_cap)` |
| `block_row_tiles` | `≤ block_cap // block_w_tiles` | `1` if `tensor_w_tiles ≥ block_cap`, else `min(block_cap // tensor_w_tiles, rows_per_core_group_1)` |
| `block_tiles` | `≤ BLOCK_TILES_MAX` | `block_row_tiles × block_w_tiles` |
| `tile_bytes` | 4096 (float32, int32), 2048 (bfloat16) | the holder dtype of x (input CB) or of the result (output CB) |
| `tensor_w_tiles`, `tensor_row_tiles`, `core_row_tiles`, `core_w_tiles` | unbounded (a row of any length, any number of rows) | **appear in no capacity expression**: they only set trip counts |

### Total per-core footprint

`L1 = 2 × CB_DEPTH × block_tiles × tile_bytes ≤ 2 × 2 × 16 × 4096 B = 256 KiB` (Phase 0, float32 in and out).

Both terms scale with `BLOCK_TILES_MAX` (through `block_tiles`, bounded by it even after the overlap cap lowers it) and with `CB_DEPTH`. Nothing scales with the row length, the row count or the core count. The ~1.1 MiB of L1 left over is deliberately unclaimed: it is where `row_split_exchange`'s resident chunk goes without a budget solve.

## Inventory added by `stream_columns` (Refinement 2)

None. The regime reuses `cb_input_tiles` / `cb_output_tiles` with the same capacity expression
(`CB_DEPTH × block_units × block_scan`, `block_units` columns × `block_scan` H-tiles) and the same producer / consumer;
the carry stays in SFPU registers (LREG4–7), and the output padding is zeroed in DEST.
Axis accounting: `{columns: spans → block_units, h_tiles: spans → block_scan}`, streams over the rest of the core's
columns and H range.

## Inventory added by `stream_outer` (Refinement 2)

The per-element carry cannot live in registers (1024 independent sums per tile position, 128 lanes of LREG4–7), and DEST
is cleared after every pack (half-sync), so it lives in L1. Before adding it: pack-into-destination does not apply (the
output is consumed by the writer, the carry by compute); in-place transform does apply and is used (each step unpacks a
position's carry tile and packs its successor into the slot the pop just freed, a FIFO of `block_units`); no buffer with a
disjoint lifetime exists to alias (the carry is live across the whole stream along d, concurrent with both streaming
CBs).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `CB_DEPTH × block_units × block_scan` | `CB_DEPTH × block_tiles` (double buffering) | `{positions: spans → block_units, d: spans → block_scan}`, step-major slots; streams over the rest of d and of the core's positions | Float32 (x's holder), UnpackToDestFp32 | reader | compute | whole kernel | None (as `stream_rows`) |
| `cb_output_tiles` | `CB_DEPTH × block_units × block_scan` | `CB_DEPTH × block_tiles` | same | Float32 (result holder) | compute | writer | whole kernel | None (as `stream_rows`) |
| `cb_carry_hi` | `block_units` | `block_units` between steps (one tile per position of the current run) | `{positions: spans → block_units, d: streams (one generation)}` | Float32, UnpackToDestFp32 (32-bit DEST in and out: exact) | compute (pack) | compute (unpack) | one position run's D steps | None: live across the whole stream along d, concurrent with both streaming CBs. Self-loop in place: each tile is popped before its successor is reserved, so one generation fits. |
| `cb_carry_lo` | `block_units` | same | same | Float32, UnpackToDestFp32 | compute (pack) | compute (unpack) | same | None (same reason); split from `cb_carry_hi` (the design's single `cb_carry_state`) so each half is one CopyTile / PackTile stream in the chain (two streams on one CB would collide). |

`stream_outer` footprint, float32: `2 × CB_DEPTH × block_tiles × 4096 + 2 × block_units × 4096 ≤ 256 KiB + 128 KiB`
(`block_tiles ≤ BLOCK_TILES_MAX = 16`, `block_units ≤ 16`).

### Symbol table additions (Refinement 2)

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| `block_units`, `block_scan` (line scans) | `block_units × block_scan ≤ block_cap` | `_block_geometry(scan_tiles, units_per_core, positions=False)`: whole lines when a line fits the cap, else a scan segment of one line (the register carry holds one line) |
| `block_units` (`stream_outer`) | `≤ block_cap ≤ BLOCK_TILES_MAX` | `min(block_cap, positions_per_core_group_1)` |
| `block_scan` (`stream_outer`) | `≤ block_cap // block_units` | `min(D, block_cap // block_units, max(1, DEST_WINDOW_TILES // block_units))`: steps fill one DEST window of tiles per NoC barrier when a core has fewer positions than that, else 1 |
| `D`, `inner`, `h_tiles`, `w_tiles`, positions / columns per core | unbounded | **appear in no capacity expression**: trip counts only |

## Inventory added by `row_split_exchange` (Refinement 3)

Inventory before sizing. The split needs the chunk's local prefix held from the local scan to the offset add (the
offset depends on every earlier chunk's total, known only after the exchange), the chunk's exported state, and the
row's gathered states. Reuse checks, in order:
- Pack into the destination: not possible for pass A (the output must wait for the offset); pass B packs straight into
  `cb_output_tiles`.
- Transform in place: the design's plan was `cb_local_prefix` aliasing `cb_input_tiles` (lockstep in-place credit). Not
  taken: compute packing into the reader's CB makes compute a second producer of `cb_input_tiles`, and the streaming
  input CB (`CB_DEPTH × block_tiles`) would have to grow to the whole chunk anyway. A separate compute → compute CB keeps
  single producer / single consumer, and lets the input keep streaming in blocks (read / scan overlap) — the price is
  `CB_DEPTH × block_tiles` pages of input CB beside the resident chunk, ≤ 64 KiB at `ROW_SPLIT_BLOCK_TILES_MAX = 8`.
- Alias disjoint lifetimes: `cb_state_band` (live until the writer has sent it) and `cb_totals_gather` (live from the
  first band's arrival at the root) overlap on the root; elsewhere they are tiny (1 + ≤ 7 pages); not aliased.
- The design's `cb_offset_bcast` (row-broadcast `H_b`, `L_b` tiles) is **not built**: pass B adds the offset in T form,
  where it is one SFPU register per x row (LREG5 / LREG6, the scan's carry slots), so no broadcast tile exists.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `CB_DEPTH × block_scan` (`block_units = 1`) | `CB_DEPTH × block_tiles` (double buffering) | `{row_tiles: spans → 1, w_tiles: spans → block_scan}`; streams over the chunk | Float32, UnpackToDestFp32 | reader | compute | pass A | None (as `stream_rows`); not the resident chunk (see above) |
| `cb_local_prefix` | `ceil(chunk_max / block_scan) × block_scan`, `chunk_max = ceil(w_tiles / K) ≤ RESIDENT_CHUNK_TILES_MAX = 128` (regime predicate) | the whole chunk at nominal block sizes: pass A pushes every block before pass B pops one | `{row_tiles: spans → 1, w_tiles: spans → chunk (resident)}` | Float32 (T-form local prefix), UnpackToDestFp32 | compute (pack, pass A) | compute (unpack, pass B) | pass A → pass B | None: concurrent with both streams (pass A writes it while reading `cb_input_tiles`; pass B reads it while writing `cb_output_tiles`). |
| `cb_state_band` | 1 | 1 | constant (one band tile; bytes [0, 256) sent) | Float32 | compute | writer | export → band sent | None (1 page) |
| `cb_totals_gather` | `ceil((K − 1) / 16)` (16 bands of 256 B per page; K = 110 → 7) | all K − 1 bands (root: the gather landing; others: the multicast landing, of which `ceil(k / 16)` pages are pushed to compute) | `{chunks: spans → K − 1}` | Float32, UnpackToDestFp32 | reader (the landing CB of remote band writes and the multicast) | compute (fold) | exchange → fold | None: concurrent with the resident chunk. |
| `cb_output_tiles` | `CB_DEPTH × block_scan` | `CB_DEPTH × block_tiles` | `{row_tiles: spans → 1, w_tiles: spans → block_scan}`; streams over the chunk | Float32 | compute | writer | pass B | None (as `stream_rows`) |

### Symbol table additions (Refinement 3)

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| K (`num_chunks`) | `2 ≤ K ≤ grid_cores // tensor_row_tiles` | `_row_split_chunks`: `min(grid_cores // rows, w_tiles // MIN_CHUNK_TILES)` (1 since perf round 2; row0_compact `ROW0_COMPACT_MIN_CHUNK_TILES` = 4), split iff `≥ 2` and `ceil(w_tiles / K) ≤ RESIDENT_CHUNK_TILES_MAX` |
| `chunk_max` | `≤ RESIDENT_CHUNK_TILES_MAX = 128` | `ceil(w_tiles / K)` under the predicate |
| `block_scan` (row split) | `≤ ROW_SPLIT_BLOCK_TILES_MAX = 8` | `_block_geometry(chunk_max, 1, max_tiles=ROW_SPLIT_BLOCK_TILES_MAX)` (overlap cap included) |
| `BAND_BYTES` | 256 | 2 SFPU vectors (HI, LO) × 32 lanes × 4 B |

`row_split_exchange` footprint, float32: `2 × CB_DEPTH × block_scan × 4096 + ceil(chunk_max / block_scan) × block_scan
× 4096 + (1 + ceil((K − 1) / 16)) × 4096 ≤ 128 KiB + 512 KiB + 32 KiB`. Measured cells: (1, 151936) at K = 110: chunk
44, block 8 → 64 + 192 + 32 KiB = 288 KiB; (32, 32768) at K = 110: chunk 10, block 5 → 40 + 40 + 32 KiB.

## Formats added by bfloat16 x and results (Refinement 4)

No CB is added, removed or resized in page count: every capacity expression above holds as written, with `tile_bytes`
taken per CB from its own page format. Only the two streaming CBs follow the tensors' dtypes; every intermediate stays
Float32 because `fp32_dest_acc_en = True` in every variant (the intermediates carry float32 accumulation state, so their
format follows the DEST width, not x's dtype).

| CB | Page format (bf16 variants) | Page-format-vs-DEST audit |
|----|-----------------------------|---------------------------|
| `cb_input_tiles` | x's dtype: Float32 (UnpackToDestFp32, as before) or **Float16_b (2048 B)**, unpacked through srcA (Default mode; Blackhole unpacks only 32-bit formats straight to DEST) by the datacopy MOP into the fp32 DEST | Consistent: the 16-bit page is the input ABI (x's holder), not a narrowed intermediate; bf16 ⊂ srcA's tf32 ⊂ fp32, so the value lands in DEST exactly. A float32 x into a bfloat16 result keeps the Float32 page (the ABI) and is rounded to bfloat16 in DEST (SFPU RNE) before the scan. |
| `cb_output_tiles` | the result holder: Float32 or **Float16_b (2048 B)** | Consistent: the 16-bit page is the output ABI. It is packed from the fp32 DEST after an SFPU round-to-nearest-even that leaves the low 16 bits zero, so the packer's own fp32 → Float16_b conversion (ties away from zero) is exact on it and adds no second rounding. |
| `cb_carry_hi`, `cb_carry_lo`, `cb_local_prefix`, `cb_state_band`, `cb_totals_gather` | Float32 in every variant | Consistent with the 32-bit DEST: these hold the float32 (compensated) running state between phases; a 16-bit page would round the accumulation at every phase boundary. |

Per-core footprint, bf16 → bf16: `2 × CB_DEPTH × block_tiles × 2048 B ≤ 128 KiB` (`stream_rows` / `stream_columns`); the
mixed pairs sit between that and the float32 256 KiB. The intermediates' bounds above are unchanged.

Data movement: still one DRAM crossing per tensor in every regime; a bfloat16 tensor moves half the bytes of its float32
twin (2048 B pages). Measured: (4, 3584, 96) rows, 448 × 3 tiles on 110 cores, 30.3–31.8 µs float32 → 16.8 µs bf16 → bf16
(26.8 bf16 → fp32, 25.5 fp32 → bf16): the regime stays DRAM-bound and the time tracks the bytes.

## Formats added by int32 / bool x and integer results (Refinement 5)

No CB is added and no page count changes; one CB is **dropped** for integer results. Inventory first: an integer scan is
exact (wrapping int32 adds), so its carry is one int32 per element, not a compensated (hi, lo) pair. Hence
`cb_carry_lo` has nothing to hold in `stream_outer` and is not allocated for an integer result (L1 saved:
`block_units × 4096 B ≤ 64 KiB`); the row split's band carries the int32 carry in its hi slot (bytes of the lo slot
unused, `BAND_BYTES` unchanged so the exchange and the gather sizing stay one code path).

The intermediates now follow the **accumulator dtype** (`acc_dtype` in the program descriptor, single source): Float32
for a float result (as in Refinements 2–4), **Int32 for an integer result**. Both are 32-bit, so every capacity
expression above holds with `tile_bytes = 4096`.

| CB | Page format (int / bool variants) | Page-format-vs-DEST audit |
|----|-----------------------------------|---------------------------|
| `cb_input_tiles` | x's holder: **Int32 (4096 B), UnpackToDestFp32** for int32 x (every integer src); Float16_b through srcA for bool x (its 0 / 1, the bfloat16 path); Float32 for float x into an integer result | Consistent: the input ABI. Int32 unpacks to the 32-bit DEST bit-exact (verified on full-range int32 through both 32-bit transposes of the row scan). x is converted to the result's dtype in DEST first (int → fp32 RNE; float → int32 truncation), before any scan. |
| `cb_output_tiles` | the result holder: **Int32** for every integer result (int64 / int32 held in int32; int16 / int8 / uint8 wrapped to their width in DEST before the pack) | Consistent: the output ABI, packed raw from the 32-bit DEST. |
| `cb_carry_hi`, `cb_local_prefix`, `cb_state_band`, `cb_totals_gather` | the accumulator dtype: Int32 for an integer result, Float32 for a float one | Consistent with the 32-bit DEST: they hold the running state between phases bit-exactly (Int32 unpacks to DEST raw; packed raw). |
| `cb_carry_lo` | Float32, **float results only** (not allocated for an integer result) | — |

Per-core footprint: unchanged from the float32 bounds above (every new page is 4096 B or the bf16 2048 B); `stream_outer`
with an integer result drops to `2 × CB_DEPTH × block_tiles × 4096 + block_units × 4096`.

Data movement: unchanged — one DRAM crossing per tensor in every regime, the same exchange traffic in the row split. An
int32 tensor moves the bytes of its float32 twin and a bool tensor those of its bfloat16 holder. Measured (device ns,
110-core grid, full-grid DRAM-bound shapes): the integer variants sit at their float32 twins, e.g. (4, 3584, 96) rows
31.6 µs int32 → int64 / 28.1 bool → int64 vs 31.8 float32; (32, 32768) row split 30.0 / 29.2 vs 30.2.

## Inventory added by `row0_compact` (Refinement 6)

The row split over compacted pages (H == 1, `tensor_w_tiles >= 32`, x and result 32-bit holders). A compacted page
holds row 0 of 32 chunk tiles (x row r = one contiguous segment of the chunk, `M = ceil(chunk / 32)` pages per core),
so every row-split CB keeps its role with pages counted in compacted pages; two CBs are new. Reuse checks for them:
- `cb_lane_offsets` (the 32 segments' exclusive prefix, one band): pack into the destination — no (it is an operand of
  the fold, not an output); in place — it could ride in `cb_state_band`'s page (bytes past the 256 B band) but that CB is
  consumed by the reader, and a second consumer breaks CB ownership; it cannot stay in DEST (sections are released
  between the export and the fold) or in LREGs (the fold uses all eight); alias — its lifetime (LaneOffsets → after the
  gather's fold) overlaps the gather and the band, so a separate 1-page CB.
- `cb_zero_page` (the writer's zero source for the output padding): could alias `cb_output_tiles` only if a page stayed
  zero, but compute packs results into every page; the input CB is the reader's. One page, never reserved, zeroed once
  by a NoC loopback read of MEM_ZEROS (no RISC fill).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `CB_DEPTH × block_scan` compacted pages | as the row split | `{w_tiles: spans → 32 × block_scan tiles' row 0}`; streams over the chunk | x's 32-bit holder (UnpackToDestFp32) | reader (sub-tile reads + loopback zeros) | compute | pass A | as the row split |
| `cb_local_prefix` | `ceil(M_max / block_scan) × block_scan`, `M_max = ceil(chunk_max / 32) ≤ RESIDENT_CHUNK_TILES_MAX` (the predicate counts compacted pages) | the whole chunk, compacted | `{w_tiles: spans → chunk (resident, compacted)}` | accumulator (UnpackToDestFp32) | compute | compute | pass A → pass B | as the row split |
| `cb_state_band` | 1 | 1 | constant | accumulator | compute | **reader** (Refinement 6 moved the band export from the writer to the reader for every row split) | export → band sent | as the row split |
| `cb_totals_gather` | `ceil((K − 1) / 16)` | as the row split | `{chunks: spans → K − 1}` | accumulator (UnpackToDestFp32) | reader | compute | exchange → fold | as the row split |
| `cb_lane_offsets` | 1 | 1 | constant (one band: E per lane at slot 0) | accumulator (UnpackToDestFp32) | compute (LaneOffsets) | compute (fold) | after pass A → before pass B | see above |
| `cb_output_tiles` | `CB_DEPTH × block_scan` compacted pages | as the row split | `{w_tiles: spans → 32 × block_scan tiles' row 0}` | result 32-bit holder | compute | writer (two 64 B face rows per tile; ≤ 31 words zeroed on x's last tile) | pass B | as the row split |
| `cb_zero_page` | 1 (`out_page_size`) | 1 | constant | result holder (raw zeros) | writer (zeroed once) | writer (NoC source) | whole kernel | see above |

Footprint, (1, 151936) at K = 110: chunk 44 tiles = 2 compacted pages, block 2 → input 16 + output 16 + local 8 + band 4
+ gather 28 + lane 4 + zero 4 = 80 KiB per core (the whole-tile row split held 288 KiB). (1, 500000) at K = 110: chunk
143 tiles = 5 pages, block 4 (overlap cap) → 32 + 32 + 32 + 4 + 28 + 4 + 4 = 136 KiB, where the whole-tile split could
not hold the chunk (143 > 128 resident tiles) and the row ran on one core.

### Symbol table additions (Refinement 6)

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| `M` (compacted pages per core) | `≤ RESIDENT_CHUNK_TILES_MAX = 128` | `ceil(core_s / 32)`; `_row_split_chunks(..., tiles_per_page=32)` admits K only while `ceil(chunk_max / 32) ≤ 128` |
| `block_scan` (compact) | `≤ ROW_SPLIT_BLOCK_TILES_MAX = 8` | `_block_geometry(M_max, 1, max_tiles=ROW_SPLIT_BLOCK_TILES_MAX)` |
| `ROW0_COMPACT_MIN_W_TILES` | 32 | one compacted page needs 32 tiles' row 0 (the design's `tensor_w_tiles ≥ 32`) |

## Products (`op="prod"`, Refinement 7)

Same regimes, blocks and CB roles as the sums; the carry of a product is one value per element (as an integer sum's),
so two changes and one new CB:
- `cb_carry_lo` (`stream_outer`) is not allocated for any product (float or integer): the running product is the single
  `cb_carry_hi` tile per position (L1 saved: `block_units` tiles of 4 KiB).
- `cb_state_band` / `cb_totals_gather` / `cb_lane_offsets` carry the product `p` at slot 0 (bytes [0, 128) of each
  256 B band are meaningful); sizes unchanged.
- `cb_identity_row` (row0_compact only, product only): one face row (64 B) of x-format 1s, written once by the reader
  (16 words), the NoC loopback source of the fill of compacted slots past the chunk (a product's identity is 1, not 0:
  zeroed slots would multiply the chunk's product, and so its exported band, by 0). Reuse checks: pack into the
  destination / in place — no (it is a source the reader reads, never an output); it cannot ride in `cb_zero_page`
  (the writer's, a second kernel touching it breaks CB ownership, and it must stay zeros) nor in `cb_input_tiles` (a
  ring whose pages are all handed to compute); alias — live for the whole read phase, concurrent with every other
  reader-side CB. MEM_ZEROS has no ones twin.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_identity_row` | 1 (64 B: one face row of a 32-bit page) | 1 | constant | x's 32-bit holder (raw 1.0f or int 1 bits) | reader (16 stores, once) | reader (NoC loopback source) | read phase | see above |

Footprint: + 64 B per core on a row0_compact product, − `block_units` × 4 KiB on a `stream_outer` float product (its
lo half). Data movement: unchanged — one DRAM crossing per tensor in every regime; a row0_compact product's slots past
the chunk are filled by local loopback reads (2 × 64 B per slot, never DRAM) where a sum's are zeroed.

## Inventory added by the row split's both-NoC dataflow (Refinement 8)

The whole-tile row split (`row_split_exchange` without `row0_compact`) reads every chunk before the exchange and writes
it after, so one DM RISC's NoC idles in each phase. Every `ROW_SPLIT_ALT_*_PERIOD`-th block of a chunk (default 2: every
other block; `kernels/aten_cumsum_alt_noc.hpp`) moves on the other RISC: the writer (NoC1) reads it, the reader (NoC0)
writes its result. Inventory before sizing:
- Pack into the destination / transform in place: not applicable (these are streaming dataflow CBs).
- Reuse `cb_input_tiles` / `cb_output_tiles`: not possible — a second DM kernel producing into `cb_input_tiles` (or
  consuming `cb_output_tiles`) breaks single producer / single consumer. So each gets a twin with its own producer /
  consumer pair; compute picks the CB per block.
- Alias disjoint lifetimes: `cb_input_alt` (pass A) and `cb_output_alt` (pass B) are disjoint in time on every core
  (pass B starts after pass A has consumed every input block), as are `cb_input_tiles` / `cb_output_tiles`; aliasing
  would save `2 × CB_DEPTH × block_tiles` pages (16 KiB at block 1, float32) and would need two CBs on one region with
  different producers — not taken, the saving is negligible next to the resident chunk.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_alt` (10) | `CB_DEPTH × block_scan` (as `cb_input_tiles`) | `CB_DEPTH × block_tiles` (double buffering) | `{w_tiles: spans → block_scan}`; streams over the chunk's alt read blocks | x's holder, same mode as `cb_input_tiles` (UnpackToDestFp32 for 32-bit x, srcA for bf16) | writer (NoC1 reads, before its writes) | compute (pass A, alt blocks) | pass A | None: concurrent with `cb_input_tiles` (both feed pass A); see above |
| `cb_output_alt` (11) | `CB_DEPTH × block_scan` (as `cb_output_tiles`) | `CB_DEPTH × block_tiles` | `{w_tiles: spans → block_scan}`; streams over the chunk's alt write blocks | the result holder (as `cb_output_tiles`) | compute (pass B, alt blocks) | reader (NoC0 writes, after the exchange) | pass B | None: concurrent with `cb_output_tiles` (both drain pass B) |

### Symbol table changes (Refinement 8)

| Symbol | Bound | Predicate / source establishing it |
|--------|-------|------------------------------------|
| `block_scan` (whole-tile row split) | `≤ ROW_SPLIT_BLOCK_TILES_MAX = 1` (was 8) | `_block_geometry(chunk_max, 1, max_tiles=ROW_SPLIT_BLOCK_TILES_MAX)`: with every other block on the other RISC, each RISC keeps a block in flight while compute scans one, so the finest block wins (shortest serial scan before the exchange and offset add after it) |
| `block_scan` (`row0_compact`) | `≤ ROW0_COMPACT_BLOCK_PAGES_MAX = 8` | its own knob (compacted pages), the Refinement 6 value |
| `ROW_SPLIT_ALT_READ_PERIOD`, `ROW_SPLIT_ALT_WRITE_PERIOD` | 2 (0 = off: CBs 10 / 11 not allocated) | host constants; trip-count only, in no capacity expression |

Whole-tile row split footprint, float32, at the defaults: `4 × CB_DEPTH × 1 × 4096` (the two streaming CBs and their
twins) `+ chunk_max × 4096 + (1 + ceil((K − 1) / 16)) × 4096`. (32, 32768) at K = 110: 32 + 40 + 32 KiB = 104 KiB (was
40 + 40 + 32 KiB at block 5); (1, 151936) is `row0_compact` (unchanged).

## Perf round 2 (`row0_compact` DRAM schedule)

`cb_zero_page_rd` (12) and the claim words `SEM_PAD_FRONT` / `SEM_PAD_BACK` are gone with perf round 1's `PAD_LOCAL`.
`row0_compact` now uses three local flag words (semaphores, 0 at launch): `SEM_R0_RESERVED` = 8 (reader -> writer:
blocks of `cb_input_tiles` reserved), `SEM_R0_LANDED` = 9 (writer -> reader: the writer's face-1 rows of the block have
landed; the reader pushes only then — `cb_input_tiles` keeps one CB-API producer, the block's bytes come from two
RISCs), `SEM_R0_EXCH_DONE` = 10 (reader -> writer: the row's exchange is done, the padding may start). The writer now
reads x (face-1 rows) and pads; the reader consumes `cb_output_tiles` (the result rows). `cb_zero_page` (8) stays the
writer's (zeroed once at its start); for an L1 output the reader also uses it as a read-only NoC source for its share
of the padding, after the exchange — strictly after the writer zeroed it (the zeroing precedes the writer's split
reads, whose `landed` flags the reader waits for before the exchange). No new CB; footprint −1 page.

## Inventory added by perf round 1 (`row0_compact` reader padding, `stream_outer_slab`)

`row0_compact`: the reader (NoC0) writes a share of the output's zero padding after the band exchange, walking its
chunk backward while the writer walks it forward (claim words: semaphores `SEM_PAD_FRONT` = 8 / `SEM_PAD_BACK` = 9,
local to each core, 0 at launch). Reuse `cb_zero_page`: not possible — it is the writer's (NoC1 source; a CB has one
producer), and the reader needs its own zeroed source page. One page.

`stream_outer_slab` (dim_kind outer, positions < `OUTER_LEGACY_MIN_GRID_FILLS` × grid cores; its own three kernels):
a unit is (tile position, slab of R rows of the 64-row fp32 tile image), its D steps landed back to back in CB tiles
(`S = 64 / R` steps per tile, `T = ceil(D / S)` tiles). Carry-free when `T <= DEST_WINDOW_TILES` (`UPW = 4 // T` units
per DEST window / block); else windows of `OUTER_SLAB_CARRY_WINDOW_TILES = 3` x tiles + one carry tile. It reuses slots
0 / 1 for its streaming CBs and slot 2 for the carry (the legacy `stream_outer` CBs 2 / 3 are not allocated in this
regime: one program per call).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_zero_page_rd` (12, `row0_compact`) | 1 (`out_page_size`) | 1 | constant | result holder (raw zeros) | reader (zeroed once) | reader (NoC source) | whole kernel | not `cb_zero_page` (the writer's: one producer per CB) |
| `cb_input_tiles` (0, `stream_outer_slab`) | `CB_DEPTH × block_tiles`, `block_tiles = UPW × T` (carry-free) or 3 (carry mode) | `CB_DEPTH × block_tiles` (double buffering) | `{positions × slabs: spans → UPW units; D: spans (T tiles) or → 3 · S steps}` | x's holder (UnpackToDestFp32 for 32-bit x, srcA for bf16) | reader (slab reads) | compute | whole kernel | — |
| `cb_output_tiles` (1, `stream_outer_slab`) | as `cb_input_tiles` | as above | as above | result holder | compute | writer (slab writes) | whole kernel | — |
| `cb_outer_carry` (2, `stream_outer_slab`, carry mode only) | 1 (accumulator tile) | 1 | the unit's (hi, lo) between windows: hi at rows 0.., lo at rows 32.. of one tile | accumulator dtype, UnpackToDestFp32 | compute (pack, window w) | compute (unpack, window w + 1) | one unit's windows | — |

`stream_outer_slab` footprint, float32: `2 × CB_DEPTH × block_tiles × 4096 (+ 4096)`, at most `2 × 2 × 4 × 4 KiB = 64
KiB` (carry-free, T = 4) or `2 × 2 × 3 × 4 KiB + 4 KiB = 52 KiB` (carry mode); (8, 4, 32, 64): R = 8, S = 8, T = 1,
UPW = 1 (one unit per core): 32 KiB.

## CBs of deferred regimes

None recorded: `row_split_reread` (unreachable for this op's shapes) records its CBs when built.

## Data-movement budget (built splits: `row_tiles` / `stream_rows`, `w_tiles` + exchange / `row_split_exchange`, columns / `stream_columns`, positions / `stream_outer`)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` | 1 | Each tile is read once into `cb_input_tiles`. The carry that makes the scan sequential lives in SFPU registers, so no tile is ever re-read. | none |
| `out` | 1 | Each tile is packed once and written once. The padding (R1 onward) is zeroed in DEST before the pack, so there is no second write pass. | none |

Per Phase 0 cell (whole-tile bytes; every Phase 0 shape is tile-aligned, so tile bytes are the tensor bytes):

| Shape (float32, dim = last) | Tiles | x read | out written | DRAM total | NoC cross-core | Cores used (110-core grid) |
|-----------------------------|-------|--------|-------------|------------|----------------|---------------------------|
| (32, 32768), top-p batch 32 | 1024 (1 row of tiles) | 4 MiB | 4 MiB | 8 MiB | 0 | 1 |
| (1, 32, 64, 256), Mamba2 A_cumsum | 512 (64 rows × 8) | 2 MiB | 2 MiB | 4 MiB | 0 | 64 |
| (64, 2048), dim = 1 | 128 (2 rows × 64) | 0.5 MiB | 0.5 MiB | 1 MiB | 0 | 2 |
| (32, 128), test_nan_inf | 4 | 16 KiB | 16 KiB | 32 KiB | 0 | 1 |
| (32, 4096), test_cancellation | 128 (1 row) | 0.5 MiB | 0.5 MiB | 1 MiB | 0 | 1 |
| (1, 151936), R1 / perf (built since Refinement 1) | 4748 (1 row) | 18.55 MiB (0.58 MiB valid) | 18.55 MiB | 37.1 MiB | 0 | 1 |
| (3, 50, 200), R1 | 42 (6 rows × 7) | 168 KiB (117 KiB valid) | 168 KiB | 336 KiB | 0 | 6 |

Refinement 1 (non_aligned) adds no CB and no transfer: x is still read as whole tiles (padding included) once, and the
output's padding is zeroed in DEST (SFPU, edge tiles only) before the one pack, so every tensor still crosses DRAM
once.

Refinement 2 adds no DRAM traffic: every regime reads each x tile once and writes each output tile once.

| Regime | x DRAM crossings | out DRAM crossings | Cross-core NoC | Core-local L1 beyond the streams |
|--------|------------------|--------------------|----------------|----------------------------------|
| `stream_columns` | 1 (page-strided whole 4 KiB pages, stride `tensor_w_tiles`) | 1 | 0 | none (carry in registers) |
| `stream_outer` | 1 (page-strided whole pages, stride `inner`) | 1 | 0 | the carry: per output tile, 2 tiles unpacked from and 2 packed to `cb_carry_hi/lo` (compute-local, no NoC); steps 0 / D−1 skip the read / write half |

Per Refinement 2 cell (whole-tile bytes):

| Shape (float32) | Regime | Tiles | Units / cores | DRAM total | NoC cross-core |
|-----------------|--------|-------|---------------|------------|----------------|
| (1, 2, 2, 256, 256), dim −2 | `stream_columns` | 256 | 32 columns / 32 | 2 MiB | 0 |
| (4, 50, 33), dim −2 | `stream_columns` | 16 | 8 columns / 8 | 128 KiB | 0 |
| (2, 1024, 64), dim 1 | `stream_columns` | 128 | 4 columns / 4 | 1 MiB | 0 |
| (8, 4, 32, 64), dim 0 | `stream_outer` | 64 | 8 positions / 8 | 512 KiB | 0 |
| (5, 3, 20), dim 0 | `stream_outer` | 5 | 1 position / 1 | 40 KiB | 0 |
| (6, 32, 64), dim 0 | `stream_outer` | 12 | 2 positions / 2 | 96 KiB | 0 |
| (2, 3, 50, 20), dim 1 | `stream_outer` | 12 | 4 positions / 4 | 96 KiB | 0 |

Refinement 3 (`row_split_exchange`) keeps one DRAM crossing per tensor and adds the exchange's cross-core traffic:

| Shape (float32, dim −1) | Regime | Tiles | Cores (K × rows) | DRAM total | NoC cross-core |
|-------------------------|--------|-------|------------------|------------|----------------|
| (32, 32768) | `row_split_exchange` | 1024 | 110 (110 × 1) | 8 MiB | 109 × 256 B bands to the root + one multicast of 27.9 KB to 109 cores |
| (1, 151936) | `row_split_exchange` | 4748 | 110 (110 × 1) | 37.1 MiB | same as above |
| (64, 2048) | `row_split_exchange` | 128 | 32 (16 × 2) | 1 MiB | per row: 15 × 256 B + one multicast of 3.75 KB to 15 cores |
| (32, 4096) | `row_split_exchange` | 128 | 32 (32 × 1) | 1 MiB | 31 × 256 B + one multicast of 7.75 KB to 31 cores |
| (1, 32, 64, 256) | `stream_rows` (K = 1: 110 // 64 rows) | 512 | 64 | 4 MiB | 0 |

The DRAM bytes are the minimum, but their timing is not: every chunk's write waits for the exchange, which waits for
every chunk's reads, so the reads (NoC0) and the writes (NoC1) do not overlap. Refinement 8 keeps the bytes and the serialization and spreads each
phase over both NoCs (every other block: reads on NoC0 and NoC1, then writes on NoC1 and NoC0): (32, 32768) reads ~4 MiB
in ~9.4 µs (~87% of the ~512 GB/s DRAM peak), writes ~4 MiB in ~10.5 µs (~78%).

**Totals per tier (built):**
- DRAM: `x_tile_bytes + out_tile_bytes`, each tensor once.
- Cross-core NoC: 0.
- Core-local L1: each tile lands once in `cb_input_tiles`, is unpacked once, packed once into `cb_output_tiles`, and read once by the writer.

> Cheapest-traffic split considered: `row_tiles` (independent) and `w_tiles` + exchange with resident chunks tie at one DRAM crossing per tensor. The exchange adds a K × 512 B gather and one K × 512 B multicast (≈55 KiB each at K = 110) and two rendezvous. For H == 1 shapes, `row0_compact` reads 1/32 of x's tile bytes: 0.58 MiB instead of 18.55 MiB for (1, 151936), a saving of 17.97 MiB of DRAM reads. Implemented: `row_tiles` (`stream_rows`), which is the cheapest-traffic split for every Phase 0 cell. All of them have 32 valid rows per tile, so `row0_compact` does not apply, and the exchange only adds traffic. Deferred because: the resident row split buys occupancy, not bytes, on one-row-of-tiles shapes (both perf shapes), which is the perf rounds' gate. `row0_compact`'s predicate (H == 1) selects only non_aligned shapes, outside Phase 0's rectangle. Both stay reachable: the kernels take a per-core W range and can export/import the carry as a DEST band, and the reader's per-page read generalizes to a sub-tile row read.
>
> Refinement 3 builds the resident row split (`row_split_exchange`) wherever the rows of tiles under-fill the grid (the occupancy successor): as realized its exchange is a (K − 1) × 256 B gather and one (K − 1) × 256 B multicast (27.9 KB at K = 110), half the design's band size (HI / LO only, stored from row form). `row0_compact` stays deferred (Refinement 6).

Refinement 6 (`row0_compact`, composed with the row split; H == 1, `tensor_w_tiles ≥ 32`, 32-bit holders) reads only
row 0 of each x tile and still writes every output tile whole (its padding must be zeros):

| Tensor | DRAM crossings | Why | Transfers |
|--------|----------------|-----|-----------|
| `x` | 1/32 of its tile bytes, once | only row 0 of each tile is valid (H == 1); rows 1-31 are never read | 2 × 64 B face-row reads per tile (faces 0, 1) |
| `out` | 1 (whole tiles) | the padding is written, as zeros | per tile: 960 B + 3008 B of zeros (from t = 0) and 2 × 64 B of row 0 |

| Shape (float32, dim −1) | Tiles | Cores (K × rows) | x read | out written | DRAM total | NoC cross-core |
|-------------------------|-------|------------------|--------|-------------|------------|----------------|
| (1, 151936) | 4748 | 110 (110 × 1) | 0.58 MiB (9496 × 64 B) | 18.55 MiB | 19.1 MiB (was 37.1) | as the row split (27.9 KB gather + multicast) |
| (1, 500000) | 15625 | 110 (110 × 1) | 1.9 MiB | 61 MiB | 63 MiB (was 122 MiB on one core) | as above |

The x reads and the output writes now overlap (the padding writes do not wait for the exchange); the row-0 writes do.
Measured: the zero-padding stream alone takes 62.8 µs for 18.55 MiB (≈ 310 GB/s, 110 cores, NoC1), the whole op ~67
µs — the op sits on its write stream.
