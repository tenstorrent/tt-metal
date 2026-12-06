# L1 Ledger: g6_zeros_like

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md`, Blocking Model.
Block axes: `page` (folded from `d_0`, `d_1`, `h_tiles`, `w_tiles`; block = the core's whole range or in-bank run, extent `num_pages_this_core`). Regimes: `bank_run_coalesced` (default since Refinement 2; float32 production) and `page_split_local_zero` (its fallback; bfloat8_b production).

## Inventory

Before any sizing: the op has one phase that needs storage (a zero source for NoC writes). No input is read, so there is no input CB. The output is written straight from the zero source to DRAM, so there is no output CB. No compute kernel, so no intermediate. One buffer remains.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_zero_page` | `zero_scratch_pages = max(1, min(ZERO_SCRATCH_PAGES, pages one write may cover))` = 1 at the shipped knob (one zero page is the source of every write past the `MEM_ZEROS_HEAD_PAGES` head; in `bank_run_coalesced` it is also the chunk size of a run) | `zero_scratch_pages` pages, resident for the whole kernel | `{page: streams → every one of the core's num_pages_this_core writes reads the same 1 page; d_0, d_1, h_tiles, w_tiles: folded into page → streams}` | output dtype: `Float32` (4096 B page) / `Bfp8_b` (1088 B page). Never passes through DEST (dataflow-only payload: NoC loopback in, NoC write out), so audit 2's fp32-under-16-bit-DEST finding does not apply; there is no DEST in this op | writer (zero fill: `Noc::async_write_zeros` overload 1 over the whole capacity, `zero_scratch_bytes` = `zero_scratch_pages · page_size`, one CT arg), issued only by a core with pages left after its head | writer (NoC write source past the head: overload 2 / chunked `async_write`) | whole writer kernel: filled at most once, read by every write past the head, never popped | none: it is the only CB of the op. Alternatives considered: (1) pack into the destination — the destination is DRAM pages; the zero source must be L1 (NoC write source); (2) write from the firmware `MEM_ZEROS` region directly, using no CB — done for the first `MEM_ZEROS_HEAD_PAGES` (= 2) pages of every range (Refinement 3), rejected for whole ranges: 512 B writes go issue-bound on long ranges (15 % slower at 38 pages per core), so the scratch stays the source past the head. At the production shapes it is filled on 20 of 80 float32 cores (those with > 2 pages) and on no bfloat8_b core; it stays allocated on every core because the head split is per core at runtime; (3) alias — nothing to alias with |

## Symbol table

| Symbol | Bound | Established by |
|--------|-------|----------------|
| `page_size` | 4096 B (float32 TILE tile) or 1088 B (bfloat8_b TILE tile: 1024 B mantissas + 64 B exponents); since Refinement 4 also one ROW_MAJOR row, aligned (e.g. 5120 B for the bf16 (1,3,2560) model form, 512 B for float32 W=128). A ROW_MAJOR row page is bounded by the tensor width: the scratch is one page (page split) or ≈ 4 KiB (bank runs), so a model-sized row stays far below the 1347776 B budget | `validate()`: TILE layout, dtype ∈ TARGET; value read from `output_tensor.buffer_aligned_page_size()` |
| `zero_scratch_pages` | bank runs: `max(1, min(max(ZERO_SCRATCH_PAGES, ceil(MIN_BANK_RUN_CHUNK_BYTES / page_size)), max run pages))`, page split: 1 (Refinement 4: the 4096 B chunk floor keeps ROW_MAJOR row pages, e.g. 512 B float32 rows, at 4 KiB chunks; it is 1 page for a float32 tile); formerly `max(1, min(ZERO_SCRATCH_PAGES, max run pages))`; 1 at the shipped `ZERO_SCRATCH_PAGES = 1`; ≤ the longest run (≤ 6 pages = 24 KiB float32 production) | host `Plan.zero_scratch_bytes`; the CB capacity, the kernel's fill size and the bank-run chunk all derive from it through CT arg `zero_scratch_bytes`; the kernel `static_assert`s `zero_scratch_bytes >= page_size` and `% page_size == 0` |
| `NOC_MAX_BURST_SIZE` | 16384 B (BH: 256 words · 64 B) | `noc_parameters.h:289-290`; scratch must cover `min(page_size, 16384)` = `page_size` |
| `num_pages_this_core` | does not appear in any capacity expression | the block extent is free of L1: the live set does not span `page` |

## Footprint

Total per core = `zero_scratch_pages · page_size` = `page_size` ≤ 4096 B (float32) / 1088 B (bfloat8_b) at the shipped knob, against the model's 1347776 B per core (BB-05): 0.3 %. Turning `ZERO_SCRATCH_PAGES` up is bounded by the longest run (float32 production: 6 pages = 24 KiB, 1.8 %). No term scales with `NUM_CORES_CAP` or `P` beyond that clamp. No L1 budget predicate, safety fraction or blocking search exists, and none is needed: no production shape (and no TARGET shape) can exceed the bound, so no host refusal is required.

## Data-movement budget

Split: float32 `(1,12,128,128)` → `bank_run_coalesced`, 192 pages of 4096 B as in-bank runs (24 pages per bank) on 80 cores (`segment_rows`); bfloat8_b `(5,1,32,256)` → `page_split_local_zero`, 40 pages of 1088 B on 40 cores. The first `MEM_ZEROS_HEAD_PAGES` (= 2) pages of every range are written from the firmware zero region; one local zero page per core sources the rest.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `input_tensor` | 0 | not an operand: only its metadata (shape, dtype, layout, placement) is used; its buffer is not bound to the program | 0 |
| output (new tensor or `optional_tensor`) | 1 (write) | every page written exactly once, its head pages from the firmware zero region and the rest from the core-resident zero page; nothing is read back | 0 |
| zero page (core-local, not a tensor) | 0 | made by NoC loopback from the firmware zero region, only in the L1 of a core with pages left after its head | 0 (core-local: `page_size` per core that fills) |

Total per tier:

| Tier | float32 `(1,12,128,128)` | bfloat8_b `(5,1,32,256)` |
|------|--------------------------|--------------------------|
| DRAM read | 0 B | 0 B |
| DRAM write | 786432 B (192 × 4096) | 43520 B (40 × 1088) |
| Cross-core NoC | 0 B | 0 B |
| Core-local (loopback fill) | 81920 B (20 cores with > 2 pages × 4096; 80 × 4096 before Refinement 3) | 0 B (1 page per core, inside the head; 43520 B before Refinement 3) |

> Cheapest-traffic split considered: folded page split with a core-local zero page — 0 B read, one write of the output, 0 B cross-core; it ties at DRAM and cross-core with `bank_run_coalesced` (same bytes, fewer write commands; core-local fill `min(r·page, 16 KiB)` per core). Implemented: both. They tie on every tier (same DRAM bytes, 0 cross-core; core-local `C · zero_scratch_bytes`), so the choice is not about bytes: `bank_run_coalesced` wins on where the bytes go (each core streams to one bank, `segment_rows` keeps the banks' NoC routes disjoint), measured 3.59 → 2.08 µs on float32 production. It falls back to the page split when every run would be one page (bfloat8_b), where it measured ~4 % slower.

## Refinement 4 note

ROW_MAJOR and L1-interleaved outputs reuse the single `cb_zero_page`; no CB added. L1-interleaved outputs always take `page_split_local_zero` (bank runs are DRAM-only). Model form (1,3,2560) bf16 RM DRAM: 3 pages of 5120 B on 3 cores, each written whole from `MEM_ZEROS` (head), so the scratch is never filled; DRAM crossings: output 1 write, input 0.

**Refinement 7 (sharded outputs, `shard_local`).** No CB added. A sharded output's shards are written straight from the firmware `MEM_ZEROS` region through the output accessor's `get_shard_noc_addr`. The `cb_zero_page` scratch is never filled in this regime; it is still allocated at one page (`zero_scratch_bytes = page_size`) because the kernel's CB object is unconditional.

For an L1-sharded output, core k writes shard k: a local write into its own shard, so the bytes do not cross the NoC to another core. A DRAM-sharded output spreads its shards over up to `NUM_CORES_CAP` worker cores.

DRAM crossings: output 1 write (DRAM-sharded) or 0 (L1-sharded); input 0.
