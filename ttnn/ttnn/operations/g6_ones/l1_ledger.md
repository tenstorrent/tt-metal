# L1 Ledger: g6_ones

Schema: `.claude/references/l1-footprint-discipline.md`. Blocking axes: `page` (flattened leading × tile_rows × tile_cols / RM rows), `in_page` (not split). `device` is per program instance, so it is not an L1 axis.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ones_source` | R4: `num_writers` (default 2) disjoint regions × `fill_bytes` (= `write_chunk_bytes` when chunked, else `source_pages` ×) `source_bytes` = align_up(buffer_aligned_page_size, dram_alignment)` (R2: the bank-slot stride; equals the tile size in TILE, the aligned row in RM) | 1 page: every output page holds the same bytes, so one resident page is the source of every write; capacity = live set at Phase 0 | `{page: streams → 1 (identical content, re-read per write), in_page: spans → page_size_bytes}` | `dtype` of the output (bfloat16 Phase 0). Dataflow-only payload, never unpacked or packed, so no DEST-width rule applies (no compute kernel, no `fp32_dest_acc_en`) | writer (R4: each of the `num_writers` writer instances — BRISC and NCRISC — fills only its own region, so each region has one producer and one consumer; RISC stores: an 8-way unrolled store loop since R3; only the first `write_chunk_bytes` are filled when the R3 chunk gate is on, i.e. ≤ `WRITE_CHUNK_MAX_CORE_PAGES` pages per core, and every page goes out as ⌈page/chunk⌉ writes from that region) | writer (its own NoC writes read the region) | whole writer kernel; filled once, read-only afterwards | Only buffer in the op, so nothing to share with. It cannot be removed: a NoC write needs an L1 source, and no output CB / DEST tile exists that it could pack into instead |

R5: in the sharded address modes (`addr_mode` 1 = DRAM-sharded, 2 = L1-sharded), each writer's region holds `fill_bytes = min(core_pages, REGION_SOURCE_BYTES // stride) × stride`. With the defaults that is at most 8 KB per writer (16 KB per core), so writes of whole slots coalesce. On the L1-interleaved path the bank stride is the buffer's aligned page size (16 B L1 alignment), while the source slot stays aligned to 64 B. Block-float sources are whole patterned slots (a 64 B exponent head per tile). The CB page format is uint32 for every dtype: it is a dataflow-only byte source. Shares with: nothing; the output region cannot be the source, because a NoC write needs a filled source before the region exists.

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `page_size_bytes` | ≤ 4096 B over TARGET: TILE bf16 2048, TILE fp32 4096; RM `W × elem_size`, contract shapes give 4096 (c4: W = 1024 uint32) | contracted INPUTS; for TILE, a tile's size per dtype is a constant. RM is bounded by the contracted shapes ("no dimension grows beyond them in this contract") |
| `dram_alignment` | 64 B on Blackhole (`ttnn.get_dram_alignment()`) | hardware constant |
| `source_pages` | 1 in Phase 0; ≤ 4 if the deferred bank-run regime raises it (16 KB burst / 4096 B) | host constant; burst cap `NOC_MAX_BURST_SIZE` |

## Total per-core footprint

`L1 = num_writers × fill_bytes`, `fill_bytes = write_chunk_bytes` (chunked; R4 default 512 B) or `source_pages × align_up(buffer_aligned_page_size, dram_alignment)`. At the R4 defaults that is 1024 B (c3) or 4096 B (c2: 2 × 2048), at most 8192 B for 4096 B pages, which is ≪ the 1 347 776 B budget (BB-05) for every INPUTS shape. The only term that scales with a knob is `source_pages`. The page-axis block extent `block_pages` does not scale L1, because a block writes many pages from the same source. So the coarsest block (the core's whole range) costs no extra L1, and no budget predicate or solve exists.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| out | 1 (write only) | every page is written exactly once, from a per-core L1 source; no clearing pass and no read-back | 0 |
| (source of ones) | 0 | made in each core's L1 by RISC stores, never read from DRAM | 0 (no multicast: each core fills its own) |

R5 sharded outputs: each bank's whole allocation (`compute_consumed_memory_bytes_per_bank`, shard padding included) is written once. L1-sharded writes are core-local (0 NoC hops, 0 DRAM). DRAM-sharded writes are one write per byte of each bank region. L1-interleaved writes go to the L1 banks instead of DRAM. Reads are still 0.

Total per call, per device: DRAM writes = `num_pages × page_size_bytes`. c1: 8 192 B; c2: 3 145 728 B; c3: 655 360 B (20 480 B logical; the rest is tile padding the TILE layout imposes); c4: 4 096 B. DRAM reads = 0. NoC core-to-core = 0. L1 stores = `source_bytes` per active core.

> Cheapest-traffic split considered: flat page axis, contiguous ranges, per-core source. It moves 0 extra bytes on every tier: DRAM write-once, no reads, no cross-core traffic. Implemented: the same split, so **the implemented split is the cheapest**. The bank-run regime (built in R4 as the `BANK_MAJOR` knob, parked off) moves identical bytes in fewer transactions; measured slower (bank-major ranges concentrate the whole grid on few banks at a time: c2 9.4k → 14.1k ns; c3 with 8 KB runs from an 8 KB source 4530 ns vs 2360 ns). Its structure stays reachable through the `source_pages` knob and the (start, count) RT args.
