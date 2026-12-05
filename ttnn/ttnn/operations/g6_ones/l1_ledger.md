# L1 Ledger: g6_ones

Schema: `.claude/references/l1-footprint-discipline.md`. Blocking axes: `page` (flattened leading × tile_rows × tile_cols / RM rows), `in_page` (not split). `device` is per program instance, so it is not an L1 axis.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ones_source` | `source_pages` (Phase 0: 1) × `source_bytes = align_up(buffer_aligned_page_size, dram_alignment)` (R2: the bank-slot stride; equals the tile size in TILE, the aligned row in RM) | 1 page: every output page holds the same bytes, so one resident page is the source of every write; capacity = live set at Phase 0 | `{page: streams → 1 (identical content, re-read per write), in_page: spans → page_size_bytes}` | `dtype` of the output (bfloat16 Phase 0). Dataflow-only payload, never unpacked or packed, so no DEST-width rule applies (no compute kernel, no `fp32_dest_acc_en`) | writer (RISC stores: an 8-way unrolled store loop since R3; only the first `write_chunk_bytes` are filled when the R3 chunk gate is on, i.e. ≤ `WRITE_CHUNK_MAX_CORE_PAGES` pages per core, and every page goes out as ⌈page/chunk⌉ writes from that region) | writer (its own NoC writes read the region) | whole writer kernel; filled once, read-only afterwards | Only buffer in the op, so nothing to share with. It cannot be removed: a NoC write needs an L1 source, and no output CB / DEST tile exists that it could pack into instead |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `page_size_bytes` | ≤ 4096 B over TARGET: TILE bf16 2048, TILE fp32 4096; RM `W × elem_size`, contract shapes give 4096 (c4: W = 1024 uint32) | contracted INPUTS; for TILE, a tile's size per dtype is a constant. RM is bounded by the contracted shapes ("no dimension grows beyond them in this contract") |
| `dram_alignment` | 64 B on Blackhole (`ttnn.get_dram_alignment()`) | hardware constant |
| `source_pages` | 1 in Phase 0; ≤ 4 if the deferred bank-run regime raises it (16 KB burst / 4096 B) | host constant; burst cap `NOC_MAX_BURST_SIZE` |

## Total per-core footprint

`L1 = source_pages × align_up(buffer_aligned_page_size, dram_alignment)`. At Phase 0 that is at most 4096 B (2048 B for bfloat16 TILE), which is ≪ the 1 347 776 B budget (BB-05) for every INPUTS shape. The only term that scales with a knob is `source_pages`. The page-axis block extent `block_pages` does not scale L1, because a block writes many pages from the same source. So the coarsest block (the core's whole range) costs no extra L1, and no budget predicate or solve exists.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| out | 1 (write only) | every page is written exactly once, from a per-core L1 source; no clearing pass and no read-back | 0 |
| (source of ones) | 0 | made in each core's L1 by RISC stores, never read from DRAM | 0 (no multicast: each core fills its own) |

Total per call, per device: DRAM writes = `num_pages × page_size_bytes`. c1: 8 192 B; c2: 3 145 728 B; c3: 655 360 B (20 480 B logical; the rest is tile padding the TILE layout imposes); c4: 4 096 B. DRAM reads = 0. NoC core-to-core = 0. L1 stores = `source_bytes` per active core.

> Cheapest-traffic split considered: flat page axis, contiguous ranges, per-core source. It moves 0 extra bytes on every tier: DRAM write-once, no reads, no cross-core traffic. Implemented: the same split, so **the implemented split is the cheapest**. The deferred bank-run regime moves identical bytes in fewer transactions. It is deferred because its gain (RISC issue count) is unmeasured, and because the full-grid write stream is DRAM-bound. Its structure stays reachable through the `source_pages` knob and the (start, count) RT args.
