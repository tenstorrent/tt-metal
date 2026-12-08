# L1 Ledger: aten_compare

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md` → Blocking Model.
Block axes accounted in every row: `out_tiles` (the folded row-major walk; `out_batch`, `out_tile_rows`, `out_tile_cols`
fold into it), `tile_row` (32), `tile_col` (32). `fp32_dest_acc_en = True` for the 32-bit holders (float32 / int32);
**implemented deviation:** the bfloat16 holder (UInt16 CB pages) runs with `fp32_dest_acc_en = False` (16-bit keys, the
SM16 load reads the datum raw). A mixed pair (Refinement 4) runs the 32-bit DEST with its bf16 operand still a UInt16 CB:
re-probed in R4, a UInt16 datum does land one per 32-bit DEST word, in the word's *low* half (Phase 0's "rows 0-7 only"
reading came from the LO16 load mode, not the placement), so the SFPU reads `word << 16`. No CB was added for R4.

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_a_tiles` (idx 0) | stream a (none / batch kind): `block_tiles × CB_DEPTH`; **resident a (row / col / scalar kind, implemented R1): `READ_AHEAD_BLOCKS × block_tiles + 1`** | stream: `block_tiles × CB_DEPTH`: up to `READ_AHEAD_BLOCKS` blocks issued by the reader and not yet retired (NoC transaction ids) while compute holds the oldest retired block (implemented: `READ_AHEAD_BLOCKS = 3`, `CB_DEPTH = 4`). Resident: one page per run of output tiles sharing a's page — the L1-expanded page, or (**R5**, `BCAST_IN_COMPUTE`, wherever the broadcast load is bit-exact) only its valid source bytes, which the compute's `UnaryBcast` load broadcasts into DEST; worst case (run length 1, e.g. the row operand of an outer row × col) every tile of the `READ_AHEAD_BLOCKS` blocks in flight starts a run, plus the one page compute holds = `READ_AHEAD_BLOCKS × block_tiles + 1`; page-granular ring, pushed one page at a time (a CB write pointer wraps only on an exact landing). row1_gather: 1 working page per block × depth | `{out_tiles: spans → block_tiles; tile_row: spans → 32 (row1_gather: GATHER_TILES rows of distinct output tiles); tile_col: spans → 32}` | a's holder: **UInt16** (bf16 bits, never a float label: a float-format unpack flushes subnormals), Float32 / Int32 (**implemented R2**: tagged `UnpackToDestFp32`, unpacked straight to the 32-bit DEST — probed: Float32 keeps subnormals / -0 / NaN bit-exact on this path). Dataflow payload read by the unpacker; never packed from DEST, so audit 2 does not apply | reader | compute | whole kernel (every block) | none: live concurrently with `cb_b_tiles` and `cb_out_tiles` in every block (three-stage pipeline). In-place packing of the result into this CB is refused: the writer would become its second consumer (CB ownership), and for float32 / int32 a the page size differs from the bf16 output page |
| `cb_b_tiles` (idx 1) | as `cb_a_tiles` (stream or resident by b's kind); **0 (not allocated)** when b is a number (**implemented R2**: the number is two compute runtime words, `generic_op([a, out])`) | as `cb_a_tiles`: a resident b page stays across its run (a col page across a tile-row, a scalar page across the core's whole run, a row page down a tile-column in the ht-fastest walk) | `{out_tiles: spans → block_tiles (resident broadcast: spans → 1, streams over its run); tile_row: spans → 32; tile_col: spans → 32}` | b's holder (as `cb_a_tiles`; **implemented R4**: each operand CB takes its *own* holder's format and page size, so a mixed pair has e.g. a UInt16 2 KiB `cb_a_tiles` next to a Float32 4 KiB `cb_b_tiles`; only the 4-byte one is `UnpackToDestFp32`) | reader | compute | whole kernel | none: concurrent with `cb_a_tiles` (both operands of the same tile are live together for `CopyTile` a→D0, b→D1); different holder formats in R7 (built R4) |
| `cb_out_tiles` (idx 2) | `block_tiles × CB_DEPTH` | `block_tiles × CB_DEPTH`: compute packs block k+1 while the writer drains block k. row1_gather: 1 result working page × depth | `{out_tiles: spans → block_tiles; tile_row: spans → 32; tile_col: spans → 32}` | Float16_b. Phase 0 (bf16 holder) runs a 16-bit DEST, so page width = DEST width. For the 32-bit holders (R4/R5, fp32 DEST) the 16-bit page is not an audit-2 *under* finding: no accumulation exists, DEST holds exactly 1.0 / +0.0 (exact in bf16), and the output ABI is BFLOAT16 | compute | writer | whole kernel | none: concurrent with the input CBs; cannot alias `cb_out_staging` (those are read by the writer while this CB's pages are in flight) |
| ~~`cb_zero_fill`~~ (idx 3, live R1–Perf 1, **removed Perf 2**) | — | — | — | — | — | — | — | the compute's packer edge mask zeroes a padded output's padding while packing each edge tile, so no zero source page is needed (frees 2 KiB per core on non_aligned programs) |
| `cb_out_staging` (idx 4, **live since R3**, row1_gather only) | `STAGING_TILES` (implemented 16) | `STAGING_TILES`: the writer fills row 0 of one `STAGING_BATCH` batch (8) of pages (2 local copies per output tile) while the other batch's whole-page writes are still leaving L1; a batch is refilled one ring turn later, after a flushed-with-transaction-id wait on its earlier writes. Only `min(STAGING_TILES, core_tiles)` pages are zeroed (the pages a core's run reaches) | `{out_tiles: streams → STAGING_TILES window (ring); tile_row: spans → 32 (rows 1–31 zero for the whole kernel); tile_col: spans → 32}` | Float16_b | writer (one-time `noc.async_write_zeros` before its first wait; then row-0 local copies) | writer (NoC write source) | whole kernel | subsumes `cb_zero_fill` in this regime (a staging page's own zero row 1 is the zero source for right-edge columns). Cannot be `cb_out_tiles` itself: one result page feeds `GATHER_TILES` output pages, and the result page is popped as soon as its rows are copied |

Capacity = live set for every row (depth is the overlap mechanism, not slack); no CB pair has disjoint lifetimes
(audit 3: nothing to alias); every capacity is closed-form in the symbols below (audit 4).

## Symbol table

| Symbol | Bound | Established by |
|---|---|---|
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES_MAX = 2` (implemented; design default 8 — measured, see below); **row1_gather: `= 1` working tile per block** (the working tile's `GATHER_TILES` output tiles are the block) | `block_tiles = min(BLOCK_TILES_MAX, ceil(tiles_per_core_g1 / MIN_BLOCKS_PER_CORE))` (host; **R5**: `MIN_BLOCKS_PER_CORE = 2`, so a 2-tile run is 2 one-tile blocks that pipeline read → compute → write; ≥ 4 tiles per core unchanged); row1_gather: 1 |
| `resident_pages` | `= READ_AHEAD_BLOCKS × block_tiles + 1` (≤ 7 at the implemented knobs) | host, derived from the two knobs (reader CT arg; never a literal) |
| `CB_DEPTH` | `= 4` (implemented; design default 2) | host constant |
| `READ_AHEAD_BLOCKS` | `1 ≤ READ_AHEAD_BLOCKS ≤ CB_DEPTH`, `= 3` | host constant (implemented knob, not in the design): reader blocks in flight |
| **R6**: stream-only programs' `block_tiles`, `CB_DEPTH`, `READ_AHEAD_BLOCKS` | `STREAM_BLOCK_TILES_MAX = 1`, `STREAM_CB_DEPTH = 5`, `STREAM_READ_AHEAD_BLOCKS = 4` | host constants, used by tile_stream programs with no resident operand (same shape, batch kinds, a number b); resident-operand and row1_gather programs keep the three rows above |
| `WRITE_FLUSH_BLOCKS` (**R6**) | `= 1` (parked), `≤ CB_DEPTH` (host clamp) | tile_stream writer: blocks held unpopped per writes-flushed wait; `cb_out_tiles` unchanged (the batch lives inside its `block_tiles × CB_DEPTH` ring) |
| `a_tile_bytes`, `b_tile_bytes` | `∈ {2048 (BFLOAT16 holder), 4096 (FLOAT32 / INT32 holder)}`; `b_tile_bytes = 0` for a number | holder dtype (validate: only these three holders) |
| `out_tile_bytes` | `= 2048` | output is BFLOAT16 TILE |
| `GATHER_TILES` | `= min(GATHER_TILES_MAX = 32, 32 / gather_row_stride)` ∈ {16, 32} (implemented R3: 32 for 4-byte holders, 16 for bf16; `gather_row_stride = max(1, 64 / (16 × elem_bytes))`) | NoC DRAM read alignment mod 64 (mechanism cap); host knob `GATHER_TILES_MAX` |
| `STAGING_TILES` | `= 16` (implemented R3; 8–64 measured within noise) | host constant (row1_gather) |
| `STAGING_BATCH` | `= 8`, divides `STAGING_TILES`; `READ_AHEAD_BLOCKS + 1 + STAGING_TILES / STAGING_BATCH ≤ 15` (transaction ids per NoC) | host constant (row1_gather): pages per write batch / write transaction id |

## Total per-core footprint

`L1_cb(Phase 0) = CB_DEPTH × block_tiles × (a_tile_bytes + b_tile_bytes + out_tile_bytes)`
 = `4 × block_tiles × 6144` B for bf16/bf16 → 48 KiB at the implemented `block_tiles = 2`, `CB_DEPTH = 4`
(the design's `2 × 8` would be 96 KiB).

Implemented knob values (measured on Blackhole p150b, device kernel ns): a single block per core (design default
`BLOCK_TILES_MAX = 8` at <= 8 tiles per core) serializes read -> compute -> write; ablation showed full ≈ DM-only +
compute-only. Small blocks plus `READ_AHEAD_BLOCKS` blocks of reads in flight (per-transaction-id barriers) keep the
DRAM queue full while compute works: 384 tiles 9.6-9.75 -> 9.0-9.2 us, 4096 tiles 65.0 -> 63.3 us (~400 GB/s,
DRAM-bound). `BLOCK_TILES_MAX = 1` (`CB_DEPTH = 5`, `READ_AHEAD_BLOCKS = 4`) measured within noise of it on 384 / 4096
tiles and up to 5% faster on 128-256 tiles — kept as a lamp finding, not the default (block not collapsed to 1).

Verified on device: the golden run's graph-capture L1 peak is 49,152 B per core on the multi-block P0 cells and
24,576 B on the 2-tile special-values item (`block_tiles` clamps to 1) — both equal to the formula.

`L1_cb(R1, implemented) = Σ_operands (stream ? CB_DEPTH × block_tiles : READ_AHEAD_BLOCKS × block_tiles + 1) × tile_bytes + CB_DEPTH × block_tiles × out_tile_bytes + [non_aligned] out_tile_bytes`
 ≤ 48 KiB + 2 KiB = 51,200 B per core for bf16 at the implemented knobs (a resident operand's 7 pages are below a
stream operand's 8).

`L1_cb(R2, implemented)`: the R1 formula with the holder's tile bytes — float32 / int32 tensor pairs
 ≤ `4 × 2 × (4096 + 4096 + 2048) + 2048` = 83,968 B per core; a number b drops `cb_b_tiles`:
 ≤ `4 × 2 × (a_tile_bytes + 2048) + 2048` (51,200 B for float32 / int32 a, 34,816 B for bf16 a).
DEST: the 32-bit holders run `fp32_dest_acc_en = True` (half-sync DEST = 4 tiles); `CompareBits` takes 2 slots per lane,
so `block_tiles = 2` is exactly one DEST window (2 lanes). Re-checked on device (float32, 110 cores): BT1/D5/RA4 is
1.5–4 % faster than the implemented BT2/D4/RA3 (noise edge, as on bf16), BT4/BT8 are 4–7 % slower — knobs unchanged.

`L1_cb(R3 row1_gather, implemented) = CB_DEPTH × a_tile_bytes + (b stream ? CB_DEPTH : READ_AHEAD_BLOCKS + 1) × b_tile_bytes + CB_DEPTH × out_tile_bytes + STAGING_TILES × out_tile_bytes`
 (`block_tiles = 1`; no `cb_zero_fill`): top-k warper (float32 a stream, float32 `kth` resident) = `4 × 4096 + 4 × 4096 + 4 × 2048 + 16 × 2048` = 73,728 B;
 top-p (number b) = `16,384 + 8,192 + 32,768` = 57,344 B per core.

`L1_cb(all refinements, worst) = CB_DEPTH × block_tiles × (a_tile_bytes + b_tile_bytes + out_tile_bytes) + [R3] out_tile_bytes + [row1_gather] STAGING_TILES × out_tile_bytes`
 ≤ `4 × 2 × (4096 + 4096 + 2048) + 2048 + 16 × 2048` = 116,736 B ≈ 114 KiB at the implemented knobs
(the design defaults `2 × 8` would give 198,656 B ≈ 194 KiB). Either is far below the ~1.4 MiB per-core budget, so no
refinement in the queue is L1-bound.

`L1_cb(R6, stream-only programs, implemented) = STREAM_CB_DEPTH × 1 × (a_tile_bytes + b_tile_bytes + out_tile_bytes) + [non_aligned] out_tile_bytes`
 = `5 × 6144` = 30,720 B per core for bf16 pairs (was 49,152 B at BT2 / D4), 51,200 B for float32 / int32 pairs (was
 81,920 B). Resident-operand and row1_gather programs are unchanged, so the all-refinements worst case above stands.
 No CB was added or removed in R6.

Scaling: the first term scales with `block_tiles` and `CB_DEPTH` (and the holders); (`cb_zero_fill`, constant, was removed in Perf 2);
`cb_out_staging` scales with `STAGING_TILES` only. Nothing scales with an op dimension (`num_output_tiles`, `out_W`,
`out_B`): no resident-whole-operand buffer exists in any regime.

## Data-movement budget

Chosen split: contiguous runs of the row-major output-tile walk over the full grid (`tile_stream`, S1).
**R6**: walk_linear cells (none / none operands, tile-aligned: every page id is the walk index) take a *cyclic* split
instead (`LINEAR_SPLIT_CYCLIC`): core k of `num_cores` reads / writes tiles k, k + num_cores, ... — the same per-core
counts and the same DRAM crossings (1 per tensor), but at each step the grid's requests fall on consecutive pages, i.e.
every DRAM bank (a contiguous run of 4 tiles starting at `4i` reads only banks 0-3 or 4-7). Stream-only programs whose
runs fit the reader's in-flight window (2 ≤ tiles per core ≤ `STREAM_READ_AHEAD_BLOCKS × block_tiles`) read
`STREAM_NOC1_READ_SHARE = (1, 2)` of their pages on NoC1 and write `STREAM_NOC0_WRITE_SHARE = (1, 3)` on NoC0
(DM_DYNAMIC_NOC): bytes unchanged, spread over both NoCs' DRAM endpoints.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| a, `none` kind (Phase 0) | 1 | each output tile's operand tile is read once, by the core that owns that output tile; nothing is re-read | 0 |
| b, `none` kind (Phase 0) | 1 | same | 0 |
| out | 1 (write, whole tiles) | each output tile written once, padding zeros included | 0 |
| b, `number` (implemented R2) | 0 | two compute RT words (converted bits, `number_class`): never a CB, DRAM tensor, define or CT arg | 0 |
| `row` / `col` / `scalar` operand (implemented R1) | valid bytes (one row: `2 × 16 × elem` B; one col: faces 0 + 2, valid rows only; one element: one face row, `16 × elem` B) once per resident run per core | an expanded page stays resident for its whole run (col: a tile-row in the row-major walk; row: a tile-column in the ht-fastest walk, chosen when a row page is broadcast and no col page is; scalar: the core's whole run); a run boundary falls at each core boundary. Outer row × col: the col page is resident along the tile-row, the row page (valid row only) is read once per output tile — in the row-major walk every output tile of a core has a distinct row page, so each distinct page is already read once per core. **R5**: with the broadcast in the compute's load (`BCAST_IN_COMPUTE`) the resident page holds only these source bytes (no L1 expansion copies at all), and a tile_stream program with a resident operand runs at least `MIN_TILES_PER_CORE_BCAST = 2` tiles per core, so the causal mask's 4 col pages are read by 64 cores instead of 110 (the pages' DRAM banks were the reader's hot spot: ~2 µs of col reads at 110 cores, ~0.3 µs at 64) | 0 |
| `batch` operand (implemented R1) | `out_B / op_B` | re-read once per broadcast batch (stepping stone; `batch_resident` deferred) | 0 |
| bottom-edge tiles (implemented R1) | valid rows only | partial-row reads: ≤ 16 valid rows = rows of faces 0-1, more = faces 0-1 + rows of faces 2-3; every piece starts on a face boundary (DRAM-read alignment mod 64) | 0 |
| output padding (implemented R1) | — (written as part of the whole output tile) | Perf 2: zeroed by the compute's packer edge mask while each edge tile is packed (R1–Perf 1: the writer's same-offset local copies from `cb_zero_fill`) | 0 |
| `out_H == 1` operands (row1_gather, **implemented R3**) | row 0 only = 1/32 of whole-tile bytes: 2 face-row pieces (16 × elem B each) per output tile; a (.., 1, 1) operand: one 16 × elem B piece per run per core | gather reads; `GATHER_NOC1_READ_SHARE = (1, 2)` of the pieces travel on NoC1 (the reads are request-count bound at each DRAM channel's NoC endpoint, and the two NoCs reach a channel through different endpoints) | 0 |
| out, `out_H == 1` (row1_gather, **implemented R3**) | 1 (write, whole tiles) | whole staging pages (rows 1–31 zero), `GATHER_NOC0_WRITE_SHARE = (1, 3)` of them on NoC0 (a full-grid write stream is NoC-route bound: 9.27 MiB measured 35 µs on NoC1 alone, 59 µs on NoC0 alone, 26 µs split 2:1) | 0 (row-0 scatter: 2 same-core 32-B copies per output tile) |

Totals, Phase 0: DRAM read = `num_output_tiles × (a_tile_bytes + b_tile_bytes)`, DRAM write =
`num_output_tiles × 2048`, cross-core = 0. (`(1, 128, 3072)` bf16: 1.5 MiB read, 0.75 MiB written.)
Top-k warper under row1_gather (implemented R3): 0.58 MiB read in 9,496 64-B pieces (+ 110 × 64 B for `kth`), 9.27 MiB written in 4,748 whole-tile writes, cross-core 0.

> Cheapest-traffic split considered: whole tile-rows per core (S2) for a `col` operand / whole tile-columns (S3) for a
> `row` operand — each saves at most `num_cores` × one broadcast tile's valid bytes (≤ 110 × 2 KiB DRAM read for a
> float32 `col` operand; ≤ 110 × 128 B for a `row` one), and nothing for `none` operands and the output.
> Implemented: S1 (contiguous output-tile runs over the full grid). For the Phase 0 cells (none/none) S1 **is** the
> cheapest (all candidates move exactly the minimum). For broadcast cells S2/S3 differ from S1 only by that bounded
> duplication, and they leave the grid empty on the 1-row and single-column outputs (the warpers run on one core under
> S2), so the bytes are comparable and S1 keeps full occupancy. The remaining reuse is in `bcast_operand_mcast`
> (deferred: the shared bytes are below one tile per core, under the size where the catalog's multicast pays).
