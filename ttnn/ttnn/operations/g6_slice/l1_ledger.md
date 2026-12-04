# L1 Ledger: g6_slice

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md` → *Blocking Model*.
Block axes: one named block axis, `out_page`; `lead0`, `lead1`, `h`, `w` are folded into it (fold justified in `op_design.md`).
No compute kernel exists, so no CB passes through DEST: every page format is a dataflow-only payload in `x`'s own dtype.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_slice_pages` | `cb_depth × block_pages`, `cb_depth = min(CB_DEPTH, num_blocks_max)` (with the `READ_TRIDS = T` knob, default 0/off: `min(max(CB_DEPTH, T + 1), num_blocks_max)` — T blocks in flight + one draining; the block cap divides by that depth) | `cb_depth × block_pages` — slot k being stored and slot k+1 being fetched are resident at once; a core with one block has only one slot live, so its ring is one block deep | `{out_page: spans → block_pages × cb_depth; lead0: folded into out_page; lead1: folded into out_page; h: folded into out_page; w: folded into out_page}` | `x.dtype` (bf16 in Phase 0), page = `x.buffer_page_size()`; dataflow-only payload, never in DEST | reader | writer | whole program | Shares with nothing, and needs no partner: it **is** the destination — the reader's DMA lands bytes in the page the writer sends (Rule 3 pattern 1), so there is no input/output CB pair to merge. The device-form `starts` read (refinement) aliases slot 0 before the first fetch (disjoint lifetime, Rule 3 pattern 3) instead of adding a CB. Cannot alias `cb_right_col_tile`: both are live during `realign_columns_block` (destination and second source). |
| `cb_slice_pages` (`stick_copy`) | `cb_depth × block_pages` stick slots; slot = `align_up(M4[3]·es + 63, 64)` B (the `page_bytes` of the block cap); `block_pages ≤ STICK_BLOCK_BYTES_CAP // slot` (16 KB) | `cb_depth × block_pages` — as the TILE row | `{out_page: spans → block_pages × cb_depth (pages = output sticks); lead0, lead1, h: folded into out_page; w: whole selected extent per stick}` | `x.dtype`, CB page = slot; dataflow-only payload | reader | writer | whole program (ROW_MAJOR programs) | Same CB as the TILE row (one allocation per program; the regimes are CT-exclusive). The realign slides each stick inside its own slot (Rule 3 pattern 2, in place) — no scratch CB. 63 B of slack per slot buys the read landing at the source offset mod 64 without depending on the CB base alignment. |
| `cb_right_col_tile` | `block_pages` when `W_SHIFT` (regime `col_realign`) or `BLOCK_ROWS` (regime `block_rows`, Refinement 4: the input tile *below* — block-format row shift); not allocated otherwise | `block_pages` — one second input tile (right column / tile below) per page of the block between its fetch and its realign | `{out_page: spans → block_pages (one block); lead0: folded into out_page; lead1: folded into out_page; h: folded into out_page; w: folded into out_page}` | `x.dtype`; dataflow-only payload | reader | reader (private scratch, no handshake) | `col_realign` / `block_rows` programs; per block, from `fetch_block` to the end of `finish_block` | Cannot share with `cb_slice_pages` (concurrently live, see above). The left input column is fetched straight into the destination slot and realigned in place (Rule 3 pattern 2) — that is why one scratch CB exists, not two. Single block deep: the same thread consumes it before the next fetch, so a second slot would never be live. |

| `cb_x_shard` (`shard_gather`) | x's whole shard (`cb_descriptor_from_sharded_tensor`, zero copy) | x's shard, resident for the program | `{out_page: the source tiles of this core's output shard that live in its own x shard}` | `x.dtype` tile | none (x's own buffer) | reader (in-place local source of `fetch_block`) | whole program | Not an allocation: it **is** x's shard. Exists so the local shard is consumed in place instead of through the accessor. |
| `cb_out_shard` (`shard_gather`) | out's whole shard (zero copy) | out's shard | `{out_page: one block = the whole output shard}` | `x.dtype` tile | writer (local in-place stores) | none (out's own buffer) | whole program | Not an allocation: it **is** out's shard. `cb_slice_pages` (one block, depth 1) stages the shard because `row_runs` rotates rows on store (overlapping in-place rotation is not possible); `page_copy` could land straight in it — a perf lever, not taken here (8-tile shards). |

## Gather program (Refinement 7: every non-production ttnn.slice call form)

One kernel per data-movement RISC (BRISC, NCRISC), each with its own two scratch CBs. No reader/writer handshake: both
CBs are the kernel's private L1 (index 0/1 for BRISC, 2/3 for NCRISC). Knobs: `g6_slice_gather.py` (`GATHER_*`).

| CB | Capacity | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|----------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_gather_in` (TILE) | `GATHER_TILE_IN_SLOTS` (8) × tile + 64 B | the input tiles one output-row band needs (≤ 8 per read barrier) | `{out_page: one output tile; h: one band of output rows sharing an input tile row; w: the distinct input tile columns of the output tile column}` | `x.dtype` tile; RISC element copies | the kernel (NoC reads) | the same kernel (RISC copy) | per band | Cannot be the destination: one output tile draws from up to 32 × 32 input tiles (strides), so the sources are staged and the RISC places each element. |
| `cb_gather_out` (TILE) | `GATHER_OUT_SLOTS` (4) × tile + 64 B | ≤ 4 output tiles whose writes are in flight | `{out_page: ring of 4}` | `x.dtype` tile | RISC copy | NoC write | per page, ring | Separate from `cb_gather_in` (both live while a band's tiles are copied). |
| `cb_gather_in` (ROW_MAJOR, chunk mode) | one read window ≤ `GATHER_RM_WINDOW_BYTES` (16 KB) + 64 B | one input byte window | `{out_page: one output row segment (chunked at 16 KB)}` | bytes | NoC read | RISC copy | per window | As TILE. |
| `cb_gather_out` (ROW_MAJOR, chunk mode) | `GATHER_OUT_SLOTS` × ≤ `GATHER_RM_CHUNK_BYTES` (16 KB) | ≤ 4 chunks in flight | `{out_page: ring}` | bytes | RISC copy | NoC write | ring | As TILE. |
| `cb_gather_in` / `_out` (ROW_MAJOR, batch mode) | B × align(span + 64) / B × align(row), B = min(`GATHER_RM_BATCH_PAGES` (32), `GATHER_RM_BATCH_BYTES` (64 KB) / (in + out slot)) | B rows read under one barrier, then B writes | `{out_page: B whole output rows}` | bytes | NoC read (into the out slot directly when the row needs no realign) | RISC copy / NoC write | per batch | A row whose begin is read-aligned and unit-step lands in its out slot (pattern 1, no copy); otherwise in-slot → copy → out-slot. |
| `cb_gather_in` (ROW_MAJOR, runs mode) | 2 × `GATHER_RM_RUN_BYTES` (16 KB) | one run being written, one being read | `{out_page: a run of contiguous rows inside one shard}` | bytes | NoC read | NoC write (same slot, no copy) | per run | It is the staging and the source of the write (pattern 1); `cb_gather_out` shrinks to one 64-B slot (unused). |

Gather footprint per core: ≤ 2 × (64 KB + 64 KB) worst case (RM batch, both RISCs); TILE 2 × (8 × 4 KB + 4 × 4 KB) = 96 KB
for fp32. Small on purpose: these programs also run on cores whose L1 holds sharded tensors (the CB region must not reach
their buffers).

| Tensor (gather) | DRAM / NoC crossings | Why |
|-----------------|----------------------|-----|
| `x`, ROW_MAJOR | each selected row's byte window `[begin, begin + (m - 1)·step + 1)` once (runs mode: whole contiguous rows) | strided elements inside a window are read with the gaps; one window per output row (segment) |
| `x`, TILE | each input tile an output tile draws from, once per output tile | a strided output tile reads up to `step_h × step_w` input tiles; tiles shared by two output tiles are re-read (no cross-tile reuse) |
| `out` | each output page (or 16-KB chunk) once | written whole from its slot |

Device form (`device_begin_copy`): the `starts` page lands in `cb_slice_pages` slot 0 before the first reserve (disjoint lifetime, no CB added). It lands at up to 63 B past the slot base, so a ROW_MAJOR device-form program floors its stick slot at 128 B.

Capacity equals live set in both rows (audit 1), including single-block cores (depth clamped to 1). No 16/32-bit DEST width question applies (audit 2: dataflow-only payloads). The only CB pair has overlapping lifetimes (audit 3).

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `page_bytes` | bf16 2048; ≤ 4096 over TARGET (fp32/int32/uint32 4096, bf8_b 1088, bf4_b 576) | dtype ∈ TARGET |
| `cb_depth` | `min(CB_DEPTH, num_blocks_max)` ∈ {1, 2} | `CB_DEPTH` = 2; 1 when every core holds a single block (the second slot would never be live) |
| `slots_per_page` | `cb_depth` (+1 when `W_SHIFT`); the L1 bound on `block_pages` is solved with `CB_DEPTH`, before `cb_depth` is clamped | regime |
| `block_pages` | `≤ min(core_pages_max, block_pages_cap)`; default 32 | `_plan()` |
| `block_pages_cap` | `min(BLOCK_PAGES_CAP, floor((L1_budget − fixed_bytes) / ((CB_DEPTH + W_SHIFT) × page_bytes)))`; L1 bound bf16: 329 (`page_copy`/`row_runs`), 219 (`col_realign`); `BLOCK_PAGES_CAP` = 32 (overlap lamp). Measured, same-session paired A/B at 1350 MHz, 3 reps each: 32 beats 329 by 1.5 % on 703 (2669.6 vs 2710.4 µs), 1.4 % on 795, 2.1 % on 1112, 1.2 % on 179, tie on 730; spreads < 0.5 %. The edge is consistent but under the campaign's 2–3 % win threshold, so 32 is kept as a tie that costs 10× less L1 (131 KB vs 1.35 MB per core), not as a speedup | BB-05 + overlap lamp |
| `L1_budget` | `min(1347776, ttnn.device.get_max_worker_l1_unreserved_size())` | BB-05 |
| `fixed_bytes` | `out_l1_bytes_per_core + 64 × num_cbs` (CB allocation alignment) | — |
| `out_l1_bytes_per_core` | 0 for DRAM `out`; `l1_interleaved` (Refinement 2): `ceil(total_out_pages / num_l1_banks) × aligned_page_bytes` (`num_l1_banks` from `ttnn.get_memory_view`); `l1_width_sharded`: one shard, `shard_ht × shard_wt × page_bytes` (1153: 8 × 2048 = 16 KB) | `memory_config` |
| `core_pages_max` | `ceil(total_out_pages / num_cores)` | `split_work_to_cores` |
| `total_out_pages` | `M4[0]·M4[1]·ceil(M4[2]/32)·ceil(M4[3]/32)`; ≤ 278528 over the golden INPUTS (case 703) | golden INPUTS |
| `num_cores` | `≤ grid.x · grid.y` (≤ 130 on Blackhole) | `MAX_CORES` / grid |
| `num_cbs` | 1, or 2 when `W_SHIFT` | regime |

## Total per-core footprint

```
L1_op = slots_per_page × block_pages × page_bytes  +  ≤ 64 × num_cbs (CB alignment)   ≤  L1_budget − out_l1_bytes_per_core
```

- `cb_slice_pages` scales with `block_pages` and `cb_depth`; `cb_right_col_tile` with `block_pages` only.
- Nothing scales with `N` or `M` except through `block_pages ≤ core_pages_max`, which the `block_pages_cap` clamp bounds — no golden shape (including `N_{r-2} = 8448` and `N_{r-1} = 62080`) can push the footprint past the budget.
- Phase 0 default (bf16, `BLOCK_PAGES_CAP = 32`): `2 × 32 × 2048 = 131,072 B` (`page_copy`/`row_runs`), `3 × 32 × 2048 = 196,608 B` (`col_realign`). Single-block assignments (`core_pages ≤ 32`, e.g. 587: 6 pages per core) take `1 × block_pages × page_bytes` (587: 12,288 B). With `BLOCK_PAGES_CAP = None` the L1 bound takes over: `2 × 329 × 2048 = 1,347,584 B ≤ 1,347,712 B`; `col_realign`: `3 × 219 × 2048 = 1,345,536 B`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x`, `page_copy` | 1 × each selected page | each output page has exactly one source page; nothing is re-read, so no residency decision exists | none |
| `x`, `row_runs` | 1 × each selected row-slice (`rv × 64 B` per page for bf16) | only rows that land in logical output rows are read; a shifted output page reads its two complementary bands, never a whole tile | none |
| `x`, `stick_copy` | 1 × each selected stick slice (`M4[3]·es` B per output stick) | only `[b[-1], e[-1])` of a stick is read, never the whole stick | none |
| `out`, `stick_copy` | 1 × each output stick | written once, exactly `M4[3]·es` B | none |
| `x`, `col_realign` | ≤ 2 × the selected face halves | the left and right input tile columns are fetched per output tile; reusing the right page as the next left page is `col_realign_sliding` (deferred) | none |
| `out`, `page_copy` | 1 × each output page | written once, whole | none |
| `out`, `row_runs` / `col_realign` | 1 × each logical row-slice | padding rows are never written | none |
| `x`, `shard_gather` | 0 DRAM; each selected tile once over the NoC, 0 hops when it lives in the core's own shard (1153/1721: every tile local) | the caller's shard spec pins the core set to the output shard owners | remote shard tiles only when the column begin crosses shards |
| `out`, `shard_gather` | 0 DRAM; local L1 store into its own shard | out keeps x's shard spec | none |
| `starts` (device form, Refinement 2) | 64 B × `num_cores` per call | each core reads it itself; a broadcast would add a rendezvous to save 64 B per core | none |

Totals per tier:

| Case | DRAM read | DRAM write | Cross-core |
|------|-----------|------------|------------|
| p1, 703 `(16,4096,8704)[..., 4352:]` | 570,425,344 B | 570,425,344 B | 0 B |
| 587 `(16,4096,1280)[:, 4095:]` | 640 × 64 = 40,960 B | 40,960 B | 0 B |
| 1175 `(1,1,16,62080)[..., 15:16, :]` | 1940 × 64 = 124,160 B | 124,160 B | 0 B |

> Cheapest-traffic split considered: contiguous output-page ranges — every candidate split (lead-only, tile rows, tile columns, 2-D rectangles, input-page ownership) moves the same bytes per tier, delta 0 B DRAM / 0 B NoC. Implemented: contiguous output-page ranges. The implemented split is the cheapest; it wins the tie on occupancy (full grid down to one-tile-row outputs) and balance (±1 page).
