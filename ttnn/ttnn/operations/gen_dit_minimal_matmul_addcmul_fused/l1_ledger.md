# L1 Ledger: gen_dit_minimal_matmul_addcmul_fused

Schema and audits: `.claude/references/l1-footprint-discipline.md`. This ledger replaces the seed's (gen_minimal_matmul); its per-refinement history is in `changelog.md`.

Block axes, from the Blocking Model in `op_design.md`:

| Axis | Extent | Note |
|------|--------|------|
| lead | folded into m | — |
| m | `block_m_tiles` | the epilogue streams R / G over m in tile rows: `residual_rows` of them resident |
| n | `block_n_tiles` | output width = `block_n_tiles` (no swiglu halving) |
| k | `block_k_tiles` | `num_k_blocks` blocks; delivery width `kv ≤ block_k_tiles` |

Every regime (R1, R1a, R1b, R1b-bank, R1e, R1g; parked R1f; deferred R1c) uses this one inventory. A regime only decides which rows are allocated and at which depth.

## Inventory decisions (Rule 3, before any solve)

| Candidate buffer | Decision | Pattern |
|------------------|----------|---------|
| an intermediate for `Y + bias` | **none**: the bias add writes DEST slot D0 and the ternary consumes it in the same window | 4 (fold into the accumulator / DEST) |
| an intermediate for `Z · gate` or `scalar · Z · gate` | **none**: one SFPU ternary `Addcmul` computes `R + scalar · Z · G` in DEST | 4 |
| a staging buffer for the epilogue's output | **none**: the epilogue packs straight into `cb_output_tiles` | 1 (pack into the destination) |
| a broadcast-expanded gate block | **none**: `UnaryBcast<Row>` broadcasts the one gate row from `cb_gate_row` into DEST per tile; a float32 gate under fp32 DEST (Refinement 1) is expanded **in place** in `cb_gate_row`'s own pages by the reader (row 0 replicated, local L1 copies) and copied to DEST | — (no new CB: same `block_n` pages, same gate-dtype tile size) |
| `cb_gate_row` vs `cb_gate_tiles` | never both: the gate kind selects one (CT `gate_full`) | disjoint by construction |
| `cb_partials` vs `cb_output_tiles` alias | rejected: different page formats (Float32 vs output dtype) and both live during the epilogue | — |
| `cb_residual_tiles` in the A / B rings after the K-walk | rejected: the point of `cb_residual_tiles` is to fill **during** the walk, when the rings are live; and under multi-block walks the next block's deliveries land in the rings during this block's epilogue | — |

## CB table

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_act_tiles` (0) | `depth_act · block_m · block_k` | one delivery in compute + `depth_act − 1` in flight | `{lead: folded, m: spans → block_m, n: streams (re-delivered per N-block unless act_resident), k: spans → block_k}` | A dtype | reader; writer under R1a split lines / R1b (one producer per program) | compute | kernel | **None.** in0 of the matmul, live with `cb_weight_tiles`; depth is double buffering (R1a prefetch 3, R1b 3–4: broadcast slack). |
| `cb_weight_tiles` (1) | `depth_weight · block_k · block_n`; R1e / R1g depth 1 (resident slab, `block_k = K`); R1e `+ row_tail = ceil(block_n · (has_bias · bias_tile + gate_bcast · g_tile) / b_tile)` | one delivery + in flight; resident walks: the whole `K × block_n` slab | `{lead: folded, m: streams (resident across m-blocks under weight_resident / R1e / R1g), n: spans → block_n, k: spans → block_k (R1e / R1g: all K)}` | B dtype (the R1e tail holds raw row bytes, never pushed) | reader | compute | kernel | **None.** in1 of the same matmul. The R1e tail lets the bias and gate rows ride B's one-shot multicast. |
| `cb_bias_row` (2) | `block_n` (iff `has_bias`) | the whole N-block row, read for every tile row of the epilogue | `{lead: folded, m: streams (row-broadcast), n: spans → block_n, k: streams (unused)}` | bias dtype | reader | compute | one block | **None.** Live across the whole epilogue together with `cb_gate_row` / `cb_residual_tiles` / `cb_partials`. Single slot (one read per block; re-pushed without re-reading when `nb_n == 1`); a second slot is a perf lamp. |
| `cb_gate_row` (3) | `block_n` (iff broadcast gate) | the whole N-block gate row, broadcast to every tile row | `{lead: folded, m: streams (row-broadcast), n: spans → block_n, k: streams (unused)}` | gate dtype; `UnpackToDestFp32` iff float32 gate under fp32 DEST (the reader replicates row 0 over each tile, compute `CopyTile`s it -- its only consumer) | reader | compute | one block | **None.** Concurrent with `cb_bias_row` (both read in every epilogue window) and of a different dtype, so the two rows cannot share pages. Mutually exclusive with `cb_gate_tiles` (gate kind). |
| `cb_residual_tiles` (4) | `residual_rows · block_n`, `residual_rows ∈ [ADDCMUL_MIN_ROWS, max(ADDCMUL_MIN_ROWS, block_m)]` (S5) | `ADDCMUL_MIN_ROWS = 2 · sb_h` rows at the minimum (one row in the epilogue + one landing); up to the whole block when S5 has leftover L1 | `{lead: folded, m: spans → residual_rows (streams the rest of block_m), n: spans → block_n, k: streams (filled during the walk, unused by it)}` | B dtype (the residual's); `UnpackToDestFp32` iff float32 under fp32 DEST (consumed by `CopyTile` only) | reader | compute | kernel | **None.** It is filled during the K-walk, when every other CB is live; it is read in the same DEST window as `cb_partials` and the rows. Capacity above the 2-row live set is the prefetch depth (S5): R crosses DRAM during the walk instead of after it. |
| `cb_gate_tiles` (5) | `residual_rows · block_n` (iff full gate) | as `cb_residual_tiles` | as `cb_residual_tiles` | gate dtype; `UnpackToDestFp32` iff float32 under fp32 DEST (consumed by `CopyTile` only) | reader | compute | kernel | **None.** Same lifetime as `cb_residual_tiles` (lockstep rows) and read in the same window; different dtype. Mutually exclusive with `cb_gate_row`. |
| `cb_act_stage` (6) | `block_m · block_k` (R1a split lines only); Perf 1 chunked staging (`line_chunks` > 1): `ceil(block_m / line_chunks) · block_k` | this core's next A-line turn | `{lead: folded, m: spans → block_m, n: streams, k: spans → block_k}` | A dtype | writer (scratch) | writer (multicast source) | kernel | **None.** A ring slot frees only when compute pops the round `depth_act` earlier, which put the read on the critical path (seed Refinement 16, 84 → 75.6 µs). |
| `cb_weight_stage` (7) | `block_k · block_n` (R1a split lines only); Perf 1 chunked staging: `ceil(block_k / line_chunks) · block_n` | this core's next B-line turn | `{lead: folded, m: streams, n: spans → block_n, k: spans → block_k}` | B dtype | reader (scratch) | reader (multicast source) | kernel | **`cb_output_tiles` (Refinement 5, `STAGE_IN_OUTPUT_CB`)** on a split-lines walk of one block per core with unbatched writes (`stage_in_output`): disjoint lifetimes, since staging is dead after the reader's last B turn and compute packs the first output tile only after the last round landed; the CB is not allocated then. Elsewhere none: both lines' turns are in flight at once on different RISCs, so it cannot alias `cb_act_stage`, and a second block's walk would still stage B while the first block's output packs. |
| `cb_output_tiles` (16) | `out_depth · write_batch · sb_h · block_n`; `out_depth` = `DEPTH_OUT`, or (Refinement 7, `OVERLAP_EPILOGUE`) the whole block's row groups `block_m / sb_h` on a multi-M-block walk | one row-group batch being packed + one draining; overlapped: the whole block, packed by the epilogue and drained under the next block's walk | `{lead: folded, m: streams (row groups of sb_h), n: spans → block_n, k: streams (written once per block)}` | output dtype | compute | writer (the reader's tail share reads its L1 under the post / done handshake, never popping) | kernel | **`cb_weight_stage`** under `stage_in_output` (Refinement 5): sized `output_cb_pages`, the larger of `DEPTH_OUT` batches and the B staging rounded up to whole batches (Qwen wo before Perf 1: 48 pages = 4 row groups, 96 KB; with Perf 1's 2-chunk staging the half B staging fits the nominal 24 pages, 48 KB). Already pattern 1 (the epilogue packs straight here). Cannot alias `cb_partials` (format; both live during the epilogue). Depth is double buffering against the writer. Overlapped (Refinement 7): cannot alias the consumed `cb_residual_tiles` slots either — the next block's residual prefetch refills them during the walk this output drains under, so their lifetimes overlap. |
| `cb_partials` (24) | `block_m · block_n` **exactly** (packer L1 accumulation needs the ring to return to the block base); **always allocated** (every call has the epilogue pass) | the whole block: every output tile's running sum across all K-blocks, then the epilogue's Z source | `{lead: folded, m: spans → block_m, n: spans → block_n, k: streams (accumulated in place)}` | `Float32` if `fp32_dest_acc_en`, else `Float16_b` (audit 2: matches DEST width) | compute | compute | one block | **None.** Cannot fold into DEST (a block of up to ~200 tiles vs 4–8 DEST tiles); cannot share with `cb_output_tiles` (format, concurrency). |

**Removed from the seed's inventory:** `cb_xchg` (25, swiglu partner exchange). The seed's one-K-block "no `cb_partials`" plans are gone: the epilogue always reads the accumulated block.

**Deferred regimes' delta (priced now so they do not churn the inventory):**
- **R1c:** adds `cb_partials_in` / `cb_partials_out` (one block each, Float32): during the combine the local block and an incoming slice are both live. R / G CBs exist on slice 0 only.
- **Row operands on B's column line:** no new CB; the R1a column injector's first delivery carries the same tail R1e already sizes into `cb_weight_tiles`.
- **Shard-backed zero-copy CBs:** `cb_residual_tiles` / `cb_gate_tiles` / `cb_output_tiles` become views of the shard (capacity = the shard, no reader fill); `residual_rows = block_m` by construction.
- **TARGET fp32 broadcast gate:** landed in Refinement 1 -- `cb_gate_row` holds the reader-expanded broadcast tiles (same `block_n` pages at fp32 size); no new CB, no new DRAM bytes (the expansion is local L1 -> L1 copies, once per block).

## Symbol table (non-block parameters and their bounds)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `depth_act`, `depth_weight` | 1–4 | host constants `DEPTH_*`, `R1A_PREFETCH_DEPTH`, `ACT_STREAM_DEPTH` / `ACT_STREAM_MIN_DEPTH`, carried in `Blocking` |
| `DEPTH_OUT`, `OUT_WRITE_BATCH_ROW_GROUPS` | 2, 1 | host constants |
| `DEPTH_ADDCMUL` | 2 | host constant; `ADDCMUL_MIN_ROWS = DEPTH_ADDCMUL · sb_h` |
| `residual_rows` | `ADDCMUL_MIN_ROWS ≤ residual_rows ≤ max(ADDCMUL_MIN_ROWS, block_m)` | S5 clamp in `choose_blocking()` (spends only the leftover after S1–S4) |
| `sb_h` | `1 ≤ sb_h ≤ dest_limit`, `sb_h ∣ block_m` | `choose_subblock()`, `dest_limit = DEST_AUTO_LIMIT` |
| `a_tile`, `b_tile`, `r_tile`, `g_tile`, `o_tile`, `bias_tile` | ≤ 4096 B (fp32); bf16 2048, bfp8 1088, bfp4 576 | `tensor.buffer_page_size()` / `ttnn.tile_size(dtype)`; `r_tile == b_tile` by contract |
| `p_tile` | 4096 (fp32 DEST) or 2048 | `fp32_dest_acc_en` |
| `block_m` | ≤ `core_m = ceil(tensor_m_tiles / grid_m)` | L1 solve S1–S3 |
| `block_n` | ≤ `core_n` (multiple of `q_n`) | L1 solve |
| `block_k` | `min(tensor_k_tiles, BLOCK_K_FLOOR) ≤ block_k ≤ block_k_cap` | S2 floor; `block_k_cap = tensor_k_tiles` (fp32 DEST) / `DEST16_BLOCK_K_MAX` |
| `tensor_k_tiles` | in a capacity only under R1e / R1g (`block_k = K`) | the regime predicate requires the slab to fit (predicate-guarded resident path; the streaming R1a walk is the fallback) |
| `has_bias`, `gate_bcast`, `gate_full` | 0 / 1; `gate_bcast + gate_full = 1` | the call's arguments (CT) |
| `S` | 0 / 1 | `r1a_split()` (split-line staging) |
| `tensor_m_tiles`, `tensor_n_tiles` | **not** in any capacity expression | op dimensions enter only through bounded extents |
| `l1_cb_budget` | `min(lowest allocated L1 block offset, bank_size − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES` | host `l1_cb_budget()`; `l1_tensor_bytes_per_core` counts every L1 tensor: A, B, bias, **R, G**, and the output when it lands in L1 (sharded: the largest per-core shard) |

## Total per-core footprint (closed form)

```
F(block_m, block_n, block_k, residual_rows) =
      depth_act    · block_m · block_k · a_tile                         # m·k
    + depth_weight · block_k · block_n · b_tile                         # k·n   (+ R1e row_tail · b_tile)
    + block_m · block_n · p_tile                                        # m·n   cb_partials, always
    + out_depth · write_batch · sb_h · block_n · o_tile                # n     (overlapped: block_m · block_n · o_tile)
    + block_n · (has_bias · bias_tile + gate_bcast · g_tile)            # n     the two rows
    + residual_rows · block_n · (r_tile + gate_full · g_tile)           # m·n   (m only through residual_rows)
    + S · block_k · (block_m · a_tile + block_n · b_tile)               # m·k + k·n  split-line staging
  ≤ l1_cb_budget
```

S1–S4 solve with `residual_rows = ADDCMUL_MIN_ROWS`; S5 then raises `residual_rows` alone into the slack. `F` stays affine in `block_k` for fixed (m, n), so S2's `block_k_max` is one division; `F` is affine in `residual_rows`, so S5 is one division too. Terms by knob: `block_k` scales the operand rings and staging; `block_m · block_n` scales `cb_partials`; `block_n` scales the output ring, the rows and the residual stream; `residual_rows` scales only the R / G stream.

**Worked sizes (11 × 10 grid, bf16, fp32 DEST; the split the ranking is expected to take — the implementer's `plan()` pins the real one):**

| Case | Region (tiles) | `cb_partials` | R at the minimum (`2·sb_h` rows) | R whole block | What S5 decides |
|------|----------------|---------------|----------------------------------|---------------|-----------------|
| Qwen wo 4096 × 4096 × 4096 (LoFi) | ~13 × 12 = 156 | 624 KB | 2·2·12·2 KB = 96 KB | 312 KB | S2 has already spent the budget on `block_k` (K = 128 tiles does not fit one K-block): R stays near the minimum. This is the **Overlap (epilogue tail)** lamp's case. |
| FLUX.2-dev to_out 2048 × 6144 × 3072 (HiFi2) | ~8 × 9 = 72 | 288 KB | 2·2·9·2 KB = 72 KB | 144 KB | S2 spends the rest on `block_k`; the leftover decides how many of the 8 rows prefetch |
| klein prompt 256 × 3072 × 1536 | ~1 × 4–8 (R1a 8 × 11 or R1b) | ≤ 128 KB | small | ≤ 32 KB | whole block prefetched |

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A | R1: `grid_n' · nb_n` (`act_resident`: `grid_n'`). R1a: `nb_n`. R1b / R1b-bank / R1e / R1g: 1. R1f: 1 per zone. | A is reuse-shared along n; a row line reads it once | R1a: each delivery to `grid_n' − 1` line receivers; R1b: to the whole split |
| B | R1: `grid_m' · nb_m`. R1a: `nb_m` (Refinement 7's overlapped re-block raises `nb_m`: Wan2.2 480p 2 -> 4, 720p 6 -> 9 crossings of a 26 MB B, priced in `_overlap_estimate`). R1b / R1b-bank / R1g: 1. R1e: one per rectangle (≤ 2). | B is reuse-shared along m (leading dims 1) | R1a: each delivery to `grid_m' − 1` receivers; R1e / R1g: one multicast per line / rectangle |
| residual R | **1** | each R tile feeds exactly one output tile, read by the core that owns it; prefetched into `cb_residual_tiles` during the walk up to `residual_rows`, streamed after it for the rest | none |
| full gate G | **1** | as R (lockstep) | none |
| broadcast gate row | `grid_m'` (once per core per block; `nb_n == 1` re-pushes without re-reading); R1e: once per rectangle | reuse-shared along m and one tile row (≤ 256 KB); the multicast alternative is the deferred row-operands regime | R1e: rides B's multicast tail |
| bias row | as the gate row | as the gate row | as the gate row |
| output | 1 | written once; the K-sum stays in `cb_partials` and the epilogue runs in DEST, so there is no DRAM read-modify-write and no second pass | none (the tail split moves part of the last block's write to NoC0) |

**PERF FOCUS 1 — Qwen-Image wo, 1 × 4096 × 4096 @ 4096 × 4096, LoFi, bf16:** A 33.55 MB, B 33.55 MB, R 33.55 MB, out 33.55 MB, gate row 0.26 MB × `grid_m'` (~10: 2.6 MB). **Total ≈ 137 MB** (the minimum is 134.5 MB). On paper the bytes split into: during the walk A + B + the prefetched part of R; after the walk out + the rest of R. With `residual_rows` at the minimum, ~67 MB (half the bytes) cross DRAM after the last K-block with no compute to hide under, all cores at once. That trailing term is what the split ranking now prices and what the overlap lamp targets.

**PERF FOCUS 2 — FLUX.2-dev to_out, 1 × 2048 × 6144 @ 6144 × 3072, HiFi2, bf16:** A 25.17 MB, B 37.75 MB, R 12.58 MB, out 12.58 MB, gate row 0.2 MB × ~8. **Total ≈ 89.7 MB**, against a compute-bound roofline (363 µs at HiFi2): the walk has DRAM headroom, so prefetching R during it is free bandwidth; the trailing term is out (12.6 MB) plus the R rows S5 could not fit.

**Totals per tier for the built default (R1a, `nb = 1`):** DRAM = A + B + R + out (+ full G) once each, plus `grid_m'` reads of each row operand. Cross-core = `(grid_n' − 1)·A + (grid_m' − 1)·B` of line-multicast payload. Core-local = each delivery read once from its CB, `num_k_blocks` partial packs per output tile, and one read each of the partials, R, G and the rows per output tile in the epilogue.

> Cheapest-traffic split considered: `R1a interleaved_2d_mcast` (with `R1b` / `R1e` where M or N is small), every tensor crossing DRAM once; the epilogue operands R, G and the output cross once under **every** split, so they do not move the ranking.
> Implemented: the same (`R1a` / `R1b` / `R1b-bank` / `R1e` / `R1g`, chosen per shape by `split_cost`). **The implemented split is the cheapest-traffic split.**
> The one structural excess is the row operands' `grid_m'` reads (≤ 4 % of any LOOSE case): deferred as "row operands on B's column line" because they are read once per block off the walk's critical path and R1e already carries them for the shapes where B is multicast once. The residual tail is not a byte excess but an overlap question (perf lamp "Overlap (epilogue tail)").

## Implementation reconciliation (Phase 0, 2026-12-03)

- **CB set as designed**: `cb_act_tiles` 0, `cb_weight_tiles` 1 (+ R1e tail `r1e_row_tail` = ceil(block_n · (bias_tile +
  broadcast g_tile) / b_tile), bias row first), `cb_bias_row` 2, `cb_gate_row` 3 (broadcast gate only),
  `cb_residual_tiles` 4 and `cb_gate_tiles` 5 (full gate only) at `rows_resident · block_n` pages, staging 6 / 7,
  `cb_output_tiles` 16, `cb_partials` 24 (always). No CB beyond the inventory; `cb_xchg` removed.
- **`residual_rows`**: `Blocking.rows_resident = max(residual_rows, DEPTH_ADDCMUL · sb_h)`; S5
  (`_solve_residual_rows`) adds floor(leftover / (block_n · (r_tile + gate_full · g_tile))) rows to the minimum, clamped
  to max(minimum, block_m); the R1e row tail counts in `used`.
- **Blocking knobs changed by measurement** (changelog Phase 0): `BLOCK_K_FLOOR` 8 -> 4,
  `PRICE_TRAILING_EPILOGUE` False. The plans that set the data-movement budget now (11 x 10 Blackhole):
  Qwen wo 10 x 11, region 13 x 12 = one block (B crosses DRAM once per column line: `nb_m = 1`), 22 K-blocks of 6;
  Wan 480p 11 x 10 rect_t, region 47 x 8, two 24-row M-blocks (B twice per column line); FLUX M = 8192 10 x 11, region
  26 x 9, two 13-row M-blocks; FLUX to_out 2048 one 6 x 10 block. The epilogue operands cross DRAM once on every plan,
  as budgeted; the rows `grid_m'` times.

## Refinement 3 reconciliation (2026-12-03)

- **No CB added, resized by formula only.** The split-line gate widened (`R1A_SPLIT_MIN_RATIO` 0.7 -> 0.4,
  `R1A_SPLIT_A_LINE_MAX` = 5: the A line may be up to 5x the B line), so more R1a walks carry `S = 1` (staging 6 / 7,
  one K-block of each operand). The solve already prices `S`, so its staging comes out of `block_k`:
  Qwen wo 10 x 11, region 13 x 12 = one block, **32 K-blocks of 4** (was 22 of 6), `residual_rows` 5 of 13 as
  before. Per core: rings 2 · 4 · (13 + 12) · 2 KB = 200 KB, staging 100 KB, `cb_partials` 624 KB, output ring 48 KB,
  gate row 24 KB, residual 5 · 12 · 2 KB = 120 KB -- 1.40 MB of the 1.46 MB budget.
- **Data-movement budget unchanged**: A and B still cross DRAM once per row / column line (the split lines rotate
  which line core reads, not how often), R and the output once. The ~8/13 of R not prefetched still trails the walk.
- **Parked knobs (0 / 1 = byte-identical)**: `RESIDUAL_FIRST_K_FLOOR` (narrow `block_k` to buy residual rows: at 3,
  Qwen wo holds 11 of 13 rows) and `MIN_M_BLOCKS` (S2 in >= N M-blocks: at 2, `cb_partials` halves to 7 x 13 but B
  crosses DRAM twice per column line).

## Refinement 5 reconciliation (2026-12-03)

- **One CB removed (aliased), one resized by formula.** Under `stage_in_output` (`STAGE_IN_OUTPUT_CB` True: a
  split-lines walk, one block per core, `write_batch` 1) `cb_weight_stage` (7) is not allocated: the reader's B-line
  staging is the base of `cb_output_tiles` (16), whose pages become `output_cb_pages` = max(`DEPTH_OUT` batches,
  the B staging rounded up to whole batches). The solve prices the staging as the A line's plus the output CB's growth
  (`staging_bytes(geom, blk, grid)`); `RESIDUAL_FIRST_K_FLOOR`'s search evaluates the same footprint per `block_k`.
- **Qwen wo** (10 x 11, one 13 x 12 block, 32 K-blocks of 4): A ring 208 KB + B ring 192 KB + A staging 104 KB +
  output CB (with the B staging) 96 KB + `cb_partials` 624 KB + gate row 24 KB + residual **7** · 12 · 2 KB = 168 KB
  = 1416 KB (was 5 rows, with a 48 KB output CB and a separate 96 KB B staging) of the 1426 KB budget (1460288 B).
  The other split-lines one-block plans keep their rows where they already held the whole block (FLUX.2-dev to_out),
  or gain them (klein M = 8192 16 -> 20 rows, the 16-bit-DEST Qwen wo guard 10 -> 14).
- **Data-movement budget unchanged in crossings** (A, B once per line; R and the output once). What moved is when R
  crosses: Qwen wo now reads 7/13 of R during the walk (8.7 -> 18.1 MB of the 33.5), the prefetch paced evenly over
  the deliveries after the fill (`RESIDUAL_PREFETCH_SPREAD` True). The trailing traffic is the output (33.5 MB) and
  6/13 of R (15.5 MB): ~49 MB at ~400 GB/s, ~125 us. The rest of R needs ~144 KB more L1 at `block_k` 4; at
  `block_k` 3 the whole residual fits, but the walk is then bound by the fp32 L1-accumulation pack (357 vs 305 us).

## Perf 1 (tournament round 1): chunked line staging

S5 gains one step (`_chunk_line_staging`): on a split-lines walk whose residual is not whole in L1, re-run S5 with both
lines' staging cut to one chunk of `LINE_CHUNKS` (2): `cb_act_stage` = `ceil(block_m / 2) · block_k` pages, the B staging
`ceil(block_k / 2) · block_n` (in `cb_output_tiles` under `stage_in_output`). Kept only when it buys residual rows.
Qwen wo 4096³: staging 104 + 96 KB -> 56 + 48 KB (the output CB back to its nominal 24 pages), residual rows 7 -> 11.
No new CB; `F` keeps its form with the staging term scaled by the chunk fraction.

## Refinement 7 reconciliation (2026-12-03): overlapped epilogue on multi-M-block walks

New `Blocking.out_depth` (cb_output_tiles' depth in write batches; `DEPTH_OUT` by default), set by one post-solve step
on the chosen split (`_overlap_epilogue`, `OVERLAP_EPILOGUE`): a raw K-walk of more than one M-block per core is
re-blocked along M so that `F` with `residual_rows = block_m` **and** `cb_output_tiles = block_m · block_n` fits at
`block_k >= OVERLAP_BLOCK_K_MIN` (6). `block_m` is the cheapest `_overlap_estimate` (padded walk + one B column line
per M-block + the epilogue traffic all cores wait on), kept only if it beats the solved blocking's own estimate.
No new CB; the residual and output CBs just hold a whole block. Wan2.2 480p (47 × 8 per core): two 24-row blocks
(`cb_partials` 768 KB, 5 residual rows, 2-row output CB) -> four 12-row blocks at `block_k` 7: `cb_partials` 384 KB,
`cb_residual_tiles` 192 KB (whole), `cb_output_tiles` 192 KB (whole). 720p (108 × 8): 6 × 18 rows (3 residual rows)
-> 9 × 12. FLUX.2-dev M = 8192 and Qwen w_down keep their solved blocking (whole residual already; the estimate
prefers fewer B crossings). Data movement: B crosses DRAM `nb_m` times on R1a (480p 2 -> 4, 720p 6 -> 9; +52 / +78 MB
over a compute-bound walk), R and the output still once; the trailing traffic drops from every block's output + the
unprefetched residual to the last block's output.
