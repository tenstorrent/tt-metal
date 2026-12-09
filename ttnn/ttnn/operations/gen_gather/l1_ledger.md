# L1 Ledger: gen_gather

Schema: `.claude/references/l1-footprint-discipline.md`. Block axes (from op_design.md Blocking
Model): **NC** (folded leading), **H** (rows: implicit in a segment for A, `R` for B), **K**
(A: `segments_per_block*S` lookups; B: whole K), **W** (A: one `window_bytes` window per lookup;
B: whole W). Exactly one regime's CBs are allocated in a program.

## Regime A — window lookup

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_index_seg` (page `S*4` B) | `segments_per_block * index_depth` | `segments_per_block` pages (one block) per stage; 2 blocks when the reader runs a block ahead | {NC: streams, H: streams (inside the segment), K: spans → `segments_per_block*S`, W: streams (index values, no W extent)} | UInt32 (dataflow-only payload, never through DEST) | reader | writer | whole kernel | cannot share with `cb_x_windows`: both live for the same block concurrently (writer reads idx-derived offsets while reading windows); depth 2 = explicit pipelining decision |
| `cb_x_windows` (page `S*window_bytes` B) | `segments_per_block * window_depth` | `segments_per_block` pages per stage; ×2 in flight | {NC: streams, H: streams, K: spans → `segments_per_block*S`, W: streams → one `window_bytes` window per lookup (transfer quantum, mechanism: DRAM read alignment)} | x dtype (raw bytes, dataflow-only) | reader | writer | whole kernel | **the output buffer is aliased into it**: out elements are compacted in place at the block head (no `cb_out`); capacity > element bytes because a DRAM read is ≥ `window_bytes` (alignment) |

## Regime B — row-group stream

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_index_rows` (page `R*K*4` B) | `index_depth` | 1 page (one row group); 2 with the reader one unit ahead | {NC: streams, H: spans → R, K: spans → whole K (bounded by the B predicate and BB-05 refusal), W: streams (no W extent)} | UInt32 (dataflow-only) | reader | writer | whole kernel | **out aliased in place** (`j*e ≤ j*4`); cannot share with `cb_x_rows`: concurrent lifetime during selection; depth 2 = pipelining |
| `cb_x_rows` (page `R*W*e` B) | `x_rows_depth` | 1 page; 2 with the reader one unit ahead | {NC: streams, H: spans → R, K: streams (not in x), W: spans → whole W (predicate-guarded resident: `fits_B`)} | x dtype (dataflow-only) | reader | writer | whole kernel | concurrent with `cb_index_rows` during selection; depth 2 = pipelining (overlap lamp) |
| `cb_select_go` (page 16 B, Refinement 3) | `x_rows_depth` | none (counter only: its stream register's received count = groups landed) | {no axis: one push per row group} | UInt32, no payload | reader (push only, no reserve) | UNPACK + PACK TRISCs (poll the count, never pop) | whole kernel; only when `trisc_select_slots > 0` | cannot share: it is a sync counter, not data; the page budget is enforced by `cb_x_rows`/`cb_index_rows` (the writer frees a page only after every TRISC reported the group) |
| `cb_select_done + t`, t ∈ {0, 1} (page 16 B, Refinement 3) | `x_rows_depth` each | none (counter only) | {no axis: one raw push per group per TRISC} | UInt32, no payload | select TRISC t (raw received-count increment) | writer (wait/pop before storing TRISC t's slots) | whole kernel; only when `trisc_select_slots > 0` | one per TRISC: a CB counter has one producer |

Regime B select split (Refinement 3): every group's slots ((tile, face column) R-row pieces, or tiles at
R = 32) are split reader `[0, a)` / UNPACK TRISC / PACK TRISC (`b` each) / writer (rest), in place over
`cb_index_rows`. Out slot s is written from the byte start of idx slot s (stride `R*16*4` B, also for
bf16), so the RISCs' slot ranges are disjoint in L1. No new data buffer; the sync CBs add 3 × 32 B.

Refinement 4 (regimes A/B): the index element size is `ib` ∈ {2 (uint16), 4 (uint32)} (`cb_index_*`
pages scale with it; regime B's in-place out needs `e ≤ ib`, otherwise the call takes the generic path).
`W`, `K` in page sizes are tile-padded (`Wt*32`, `Kt*32`). When no `R ≥ R_min` fits, regime B falls back
to regime A (no resident rows) instead of refusing.

## Generic path (Refinement 4) — every other call form

One unit = one output tile (TILE) or one ROW_MAJOR row chunk of `CH ≤ 1024` elements (`unit_elems`).
Exactly one of `cb_g_slab` / `cb_g_windows` exists (mode chosen by the host cost model).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_g_index` (page `round64(ue*ib) + 192` B) | `depth = min(2, units per core)` | 1 unit; 2 with the reader ahead | {batch: streams, H/W of the out unit: spans → one tile / chunk} | index dtype (dataflow-only) | reader | writer | whole kernel | 64 B header (data shift `a` of a ROW_MAJOR same-low-bits read) + slack for the 64 B-rounded page start; window mode overwrites idx[j] in place with the u16 in-window offset (`2j ≤ a + j*ib`) — no offset buffer |
| `cb_g_slab` (slab mode; page = slab bytes + 64) | `slab_depth` ∈ {2, 1} (2 when two fit) | 1 slab while selected; the next loads into the 2nd page | the x pages one run of units selects from: TILE W `Wt_i` tiles (tile row), H `Hu_i` tiles (tile column), B `D` tiles (along dim); RM W one row, RM H/B `H_i`/`D` row pieces of `CH` elements (stride `round64(CH*e + win)`) | x dtype (dataflow-only) | reader (only when the slab changes: unit digit order puts the gathered coordinate fastest) | writer (L1 select) | whole kernel | cannot alias the index CB (concurrent); depth 1 when 2 do not fit; mode falls back to windows when 1 does not fit (or is costlier) |
| `cb_g_windows` (window mode; page `ue*win + 64`) | `depth` | 1 unit | {one `win`-byte window per element (DRAM 64 / L1 16 read alignment)} | x dtype | reader | writer | whole kernel | concurrent with `cb_g_index` |
| `cb_g_stage` (page `round64(ue*e) + 128`) | 1 | 1 unit (writer-private scratch, never pushed/popped) | {out unit} | x dtype | writer | writer (NoC write) | reused after `noc_async_writes_flushed` | cannot alias the slab (still selected from) or the windows (read while written); +64 for the same-low-bits RM partial page |

Data movement (generic): slab mode reads every x slab once per run of units sharing it (≈ x once when
the run covers the slab's users), the index and the output once; window mode reads one `win` window per
valid output element.

## Symbol table

| Symbol | Bound | Predicate establishing it |
|---|---|---|
| `S` (`segment_elems`) | `max(16, window_bytes/e)`: 32 (bf16), 16 (fp32) on BH; `256 % S == 0` | host plan, mechanism cap (DRAM read alignment) |
| `window_bytes` | 64 on BH (`ttnn.get_dram_alignment()`) | HAL |
| `segments_per_block` | `≤ min(max units per core, 2048 / S)` | host plan cap `max_lookups_per_block = 2048` |
| `R` (`rows_per_group`) | `R_min ≤ R ≤ 32`, `32 % R == 0`; auto: largest fitting `R ≤ min(16, MAX_ROWS_PER_GROUP = 8)` with `Q ∣ R`, or 32 when `Q = 32` | host plan (block extent: CB page rows, NoC piece rows) |
| `Q` (`row_quantum`) | `R_min ≤ Q`, `Q ∣ R`, `Q = 32 ⇔ R = 32` | host plan: minimizes `ceil(units/cores)*Q` (busiest core's rows), ties → larger Q |
| `F` (`first_group_rows`) | `Q ≤ F ≤ R`, `Q ∣ F`; default `FIRST_GROUP_ROWS = 32` → `F = R` (disabled) | host plan knob (parked: measured slower on c3) |
| `K` (B only) | `2*R*K*4 + 2*R*W*e ≤ L1_BUDGET` | `fits_B(R)`; refusal (ValueError) when false at `R_min` |
| `W` (B only) | same | same; B only selected when `K*window_bytes > W*e` |
| depths | `min(2, max blocks per core)` each (A: `index_depth`, `window_depth`; B: `index_depth`, `x_rows_depth`) | host constants `INDEX_DEPTH`/`WINDOW_DEPTH`/`X_ROWS_DEPTH` = 2, clamped in `compute_plan` (verifier fix: a second buffer only buys overlap when the core has a second block) |
| `L1_BUDGET` | 1347776 B | BB-05 |

## Total per-core footprint

- **A:** `segments_per_block * S * (4*index_depth + window_bytes*window_depth)` — scales with the
  K-block knob only; independent of W, H, N, C. Max (cap): `2048*(4*2 + 64*2)` = 278528 B.
  c1 and c2 have one block per core, so the depths clamp to 1: c1: 1 segment × 32 × 68 = 2176 B;
  c2: 2 segments × 32 × 68 = 4352 B (were 4352 / 8704 B at depth 2).
- **B:** `R*K*4*index_depth + R*W*e*x_rows_depth` — scales with R (H-block knob), K and W.
  c3 fp32 on the 110-core BH grid, R = 8, Q = 2 (Refinement 2: 512 two-row units, ≤ 5 per core =
  ≤ 10 rows, walked in ≤ 3 groups of ≤ 8 rows; depth 2): `8*256*4*2 + 8*256*4*2` = 32768 B.
  c3 shape bf16, R = 8, Q = 2: 24576 B. A short group (range end / R boundary) fills only the first
  `rows` rows of each R-row slot of the same page — the page size stays `R*K*4` / `R*W*e`.

Every golden INPUT is far below `L1_BUDGET`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x (c1, A) | 2048 windows × 64 B = 131072 B (= 1.0 × x) | only the windows the indices name; 64 B alignment floor | none |
| x (c2, A) | 4096 × 64 B = 262144 B (0.125 × x) | same | none |
| x (c3, B) | 1 × (1048576 B) | each row group read once, by exactly one core, whole W resident | none |
| idx | 1 × (8 KiB / 16 KiB / 1 MiB) | each segment / row group read by its one owner | none |
| out | 1 × write (4 KiB / 8 KiB / 1 MiB) | written once by its owner; no other tensor written to DRAM | none |

Totals per tier: c1 DRAM read 139264 B, write 4096 B; c2 read 278528 B, write 8192 B; c3 read
2097152 B, write 1048576 B. NoC cross-core: 0 in every case.

> Cheapest-traffic split considered: per case, the cheaper of "windows per lookup" (A) and "row
> group stream" (B) — c1 tie (A = B = 128 KiB of x), c2 A (256 KiB vs 2 MiB), c3 B (1 MiB vs
> 16 MiB). Implemented: both, selected by `K*window_bytes ≤ W*e`. The implemented split is the
> cheapest in every case; the W-split-with-combine and K-split-with-mcast variants move strictly
> more bytes and are `deferred` regime rows (residency / occupancy only).
