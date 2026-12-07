# L1 Ledger: g6_squeeze

> **Perf 1:** plan "view" launches no program, so the op uses **0 B of L1** on every core. The ledger below describes the retired copy program.

Regime: R-copy-bank (the only built regime; `op_design.md` → Regimes). One CB per core.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_stage` | `STAGE_DEPTH · block_pages`, with `block_pages = max(1, min(ceil(pages_per_core_max / MIN_BLOCKS_PER_CORE), floor(STAGE_BUDGET_BYTES / (STAGE_DEPTH · A))))` (`MIN_BLOCKS_PER_CORE` host knob, default 2 since Refinement 1); page size `A` | `2 · block_pages` pages at peak (one slot being filled by the reader while one is drained by the writer); capacity = live set (depth 2 is the pipelining decision, not slack) | `{squeezed_dim: streams → 1 (extent 1, nothing resident), bank: streams → a block is a q-window of runs of ≤ `run_pages` pages, sweeping all NB banks (`BANK_RUN_BYTES`, Refinement 1); `BANK_RUN_BYTES = 0` = Phase 0 one-bank runs, bank_local_j: spans → block_pages per slot, page_bytes: spans → A (whole page)}` | bfloat16 descriptor (input dtype); a dataflow-only byte payload that never passes DEST, so DEST width is irrelevant (`fp32_dest_acc_en` does not exist for this op) | reader | writer | whole kernel (every block of the core) | No other buffer exists to share with: data goes DRAM → `cb_stage` → DRAM; the output is written straight from the staging slot (pack-into-destination is the writer's DRAM write itself). A single-buffered slot would serialize read and write (depth 2 = explicit pipelining decision). |

## Symbol table

| Symbol | Meaning | Bound | Predicate establishing the bound |
|---|---|---|---|
| `A` | `buffer_aligned_page_size()` of input (= output) | production: 64 B ≤ A ≤ 262 144 B (c6 rows … c17 row); TILE: 2048 B | `validate()` refuses `STAGE_DEPTH · A > STAGE_BUDGET_BYTES` |
| `P` | `buffer_num_pages()` | ≤ 2 101 248 in production; any `P < 2^32` | not in any capacity expression (only in the schedule) |
| `pages_per_core_g1` | largest per-core page count from `split_work_to_cores(grid, P)` | `ceil(P / num_cores)` | only lowers `block_pages` |
| `STAGE_BUDGET_BYTES` | host constant | 1 048 576 (Phase 0) | `≤ 1 347 776` (BB-05) by construction |
| `STAGE_DEPTH` | host constant | 2 (Phase 0) | — |
| `NB` | `NUM_DRAM_BANKS` | device constant | not in any capacity expression |

## Total per-core footprint

`L1_op = STAGE_DEPTH · block_pages · A ≤ STAGE_BUDGET_BYTES = 1 048 576 B ≤ 1 347 776 B` for every shape.
Scales with: `block_pages` (extent knob) × `STAGE_DEPTH` (depth knob) × `A` (page size); bounded by `STAGE_BUDGET_BYTES` via the `block_pages` formula. Examples: c22/c1 TILE (~48–196 tiles per core, cap 256) → ≤ 512 KiB; c28 RM (A = 256, cap 2048 pages) → 1 MiB; c17 (A = 262 144, 1 page) → 512 KiB; c18 (1 tile per core) → 4 KiB.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `input_tensor` | 1 (read) | each page belongs to exactly one core's `q`-range and is read once into `cb_stage` | 0 |
| `output` | 1 (write) | each staged block is written once, to the same bank-local offset | 0 |

Totals per call (per device): DRAM read `P·A`, DRAM write `P·A` (c1: 12 582 912 + 12 582 912 B; c28: 537 919 488 + 537 919 488 B); NoC: DRAM↔core only, ≈ `2·P/run_pages` transfer calls (`run_pages = max(1, BANK_RUN_BYTES // A)`; one barrier/flush per block of `block_pages`); core↔core: 0; L1 local: each byte written once by the NoC and read once by the NoC.

> Cheapest-traffic split considered: R-view (no program, storage reused) — saves `2·P·A` DRAM bytes per call (25 165 824 B for c1, 1 075 838 976 B for c28) and the program launch. Implemented: R-copy-bank (one program, every page crosses DRAM once each way — the minimum for a program). Deferred because the spec allows the no-program outcome only where the returned tensor can be formed without calling another ttnn operation, and the only Python route to the tensor library's view in this checkout is `ttnn::reshape` (`ttnn/cpp/ttnn-nanobind/pytensor.cpp:1704-1736`); open question Q1 to the lead. `validate()`'s storage-condition check is that regime's predicate, so adding it is one branch in the entry point ahead of program construction.

## Implementer notes

- `MIN_BLOCKS_PER_CORE` (Overlap lamp) only lowers `block_pages`, so the footprint bound above is unchanged. Default 1 measured best or tied with bank interleaving on (c1/c22/c28 sweep over 1/4/8 blocks, depth 2/3/4).
- Core assignment: `INTERLEAVE_BANKS_OVER_CORES = True` transposes the bank-major q-ranges over the row-wise core list so neighbouring cores read different banks. Kernel groups and CB core ranges are unchanged; only which core runs which q-range moves. DRAM crossings are unchanged (1 read + 1 write per page).

## Refinement 1 (c1 perf) notes

- `MIN_BLOCKS_PER_CORE = 2` (was 1): the second `cb_stage` slot is now live on every core with ≥ 2 pages; c1 footprint 229 376 B → 114 688 B (2·28·2048), c22 → 2·116·2048. The ledger audit's dead-slot finding is closed. Footprint bound unchanged (the knob only lowers `block_pages`).
- `BANK_RUN_BYTES = 2048`: page order is superblocks of `run_pages·NB` page ids walked bank-major, so a block is several ≤ 2 KiB runs on all banks. No new CB, no change to capacity; DRAM crossings unchanged (1 read + 1 write per page); NoC transfer calls rise (e.g. c28: one 2 KiB run per transfer instead of 512 KiB), measured faster on every guard.

## Verifier audit (Phase 0)

- **Currency**: one CB declared (`cb_stage`, index 0, `STAGE_DEPTH · block_pages · A`); the row matches the code. Measured L1 peaks (golden L1 capture) equal the formula: c1 229 376 B (2·56·2048), c18 4 096 B, c17 524 288 B, the big RM cases 1 048 576 B (= `STAGE_BUDGET_BYTES`). All ≤ 1 347 776 B (BB-05).
- **Capacity vs live set**: the second slot is live only on a core that issues ≥2 blocks. When a core's whole share fits one block (c1: 56 tiles/core, c2, c5, c22 at `MIN_BLOCKS_PER_CORE = 1`) it holds one block, *except* on the cores whose q-range crosses a bank boundary (≤ NB−1 of them), which issue two segments. A CB has one size across its core range, so those cores set the depth for all cores: `STAGE_DEPTH = 2` is justified by the straddling cores (and by every multi-block core on the large cases), not by slack. Trimming the idle slot on the single-block cores (≈112 KiB/core on c1) needs a per-core block split (e.g. `block_pages = ceil(share/2)` with depth 2, which is the Overlap lamp); folded into op_requirements Refinement 1, where the same knob is tuned.
- **Page format**: dataflow-only byte payload, never traverses DEST; `fp32_dest_acc_en` does not exist for this op. No finding.
- **Disjoint lifetime**: single CB. No pairs.
- **Bounds**: every symbol is bounded; the total is closed-form and capped by `STAGE_BUDGET_BYTES`.
- **Traffic**: 1 read + 1 write per page, as implemented. Cheapest split (R-view, 0 crossings) is a `deferred` regime row with a positive reason (no legal Python route to a metadata view that is not a ttnn op call; lead question Q1).

## Refinement 4 — gather program (page-rebuilding squeezes only; the view plan uses 0 B of L1)

| CB | Index | Producer → consumer | Size | Shares with / why not |
|----|-------|---------------------|------|-----------------------|
| `cb_out_units` | 0 | reader (plain) or compute (bfp column gather) → writer | `OUT_CB_DEPTH (2) · unit_bytes` — one output tile (≤ 4 KiB fp32), or one RM chunk (≤ `RM_CHUNK_BYTES_MAX` = 16 KiB) | Packed into directly (it is the destination page); depth 2 so the reader assembles unit k+1 while the writer stores unit k. |
| `cb_scratch` (reader-private) | 1 | reader only (raw scratch, never pushed) | `(GATHER_SLOTS + 1) · 64` = 65 600 B | Holds the in-flight NoC reads of one barrier batch (BH DRAM reads need src ≡ dst mod 64, so bytes land in 64 B-aligned slots and are RISC-copied into the unit). Cannot alias `cb_out_units`: the unit is being assembled from it. |
| `cb_gathered` | 2 | reader → compute (bfp column gather only) | `2 · 2048` B (bfloat16 tiles) | Only exists for bfloat8_b/bfloat4_b column gathers: the reader decodes elements to bfloat16, the packer re-blocks them into bfp in `cb_out_units`. |

Peak per core ≈ 65.6 KiB + 2·16 KiB (+ 4 KiB bfp) ≤ 102 KiB.

Data movement (gather plan): every output page written once (DRAM/L1 write = output bytes). Reads: TILE row move — one read per (source tile, face) of one face row (H_in = 1 makes the input mostly padding, reads only the valid row); TILE column gather — one read per contiguous run of rows inside one source-tile face; RM gather — one read per input page (each page holds one element). Cross-core: 0 (sharded inputs/outputs are reached through TensorAccessor).
