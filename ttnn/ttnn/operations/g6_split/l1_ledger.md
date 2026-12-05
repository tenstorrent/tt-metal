# L1 Ledger: g6_split

Schema: `.claude/references/l1-footprint-discipline.md`. Blocking axes: `flat_page` (block extent `block_tiles`). The axes `n0, n1, ht, wt` are folded into `flat_page`. `piece` is a destination selector, not a block axis.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_page_stage` | `cb_depth_blocks * block_tiles` = 2 × 16 = 32 | `cb_depth_blocks * block_tiles`: one block landing (reader) while one block drains (writer) | `{flat_page: spans → block_tiles × cb_depth_blocks; n0/n1/ht/wt: folded into flat_page; piece: streams (selects the destination per page, holds nothing)}` | bfloat16 (x.dtype). Dataflow-only payload, never through DEST; no fp32_dest_acc_en exists | reader | writer | whole kernel | the only CB, so there is nothing to share with. The capacity exceeds one block by design: depth 2 is the double buffer that overlaps NoC0 reads with NoC1 writes |

Inventory: 1 CB. There are no intermediates, no scaler and no output CB (the writer sends straight from the stage CB: pattern "pack into destination", taken to its limit). It cannot be smaller than one buffer: a NoC read must land in the issuing core's L1 before a write can leave it.

## Symbol table

| Symbol | Bound | Established by |
|---|---|---|
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES = 16` | `_plan()`: `min(BLOCK_TILES, max_pages_per_core)` |
| `cb_depth_blocks` | `= effective_cb_depth_blocks()`: `CB_DEPTH_BLOCKS = 2` when `READ_TRIDS = WRITE_TRIDS = 0` (default); otherwise `max(CB_DEPTH_BLOCKS, max(READ_TRIDS,1) + max(WRITE_TRIDS,1))` so both trid windows fit the ring (Refinement 1) | host constant + derived |
| page size | 2048 B (bf16 32×32 tile) | SUPPORTED dtype = bfloat16, layout = TILE |

## Footprint

`L1 = cb_depth_blocks * block_tiles * page_size = 2 * 16 * 2048 = 65536 B` per core. It scales with `block_tiles` and `cb_depth_blocks` only, never with N_i, s or K. It fits the 1347776 B the model leaves free (BB-05) for every shape, which leaves room for every lamp-L1 alternative (whole assignment ≈ 71 pages ≈ 145 KB).

## Data-movement budget (production: x (1,1,32,248320), s = 62080, dim 3)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 read (15,892,480 B, 7760 pages) | each page is in exactly one core's range and read once | none |
| out_0 … out_3 | 1 write each (3,973,120 B, 1940 pages each) | each output page is the image of one input page | none |

Total: DRAM 15.9 MB read + 15.9 MB write; NoC core-to-core 0 B; L1 staging 2 × 15.9 MB passes through the stage CBs (once in, once out).

> Cheapest-traffic split considered: contiguous flat-page ranges over the full grid. It reaches the minimum: x read once, each piece written once, no cross-core traffic. Implemented: the same split. It is the cheapest, so nothing is deferred on traffic grounds.
