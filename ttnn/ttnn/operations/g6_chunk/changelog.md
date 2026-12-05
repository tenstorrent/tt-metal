# g6_chunk changelog

## Phase 0 — implementer

- Built the design's single device regime ("flat-page-range staged copy") plus the P = 1 identity path.
- Reader (NCRISC/NoC0) streams contiguous flat-page ranges of x into `cb_page_stage`; writer (BRISC/NoC1)
  routes each page to (piece k, page q) with a carry cursor initialised once from `start_page`.
- Work split: `split_work_to_cores(full grid, total_pages, row_wise=True)`. Knobs `BLOCK_TILES = 16`,
  `CB_DEPTH_BLOCKS = 2` are single-source host constants; `block_tiles = min(BLOCK_TILES, core_pages_max)`.
- SUPPORTED: dtype bf16, TILE, dram_interleaved, tile_aligned; ranks 2–4, every dim, any chunks with tile-boundary cuts.
- Deviation: `MAX_PIECES` lowered 1024 → 256 (portable runtime-arg floor is 341 words; BB-04).
- Verified: acceptance test 13/13 (plain and --dev), golden suite 11/11, probe of ranks 2/3/4 and dims 0..r-1.
- Device kernel time (Tracy, one fresh run, Blackhole): c1 87.1 us (≈433 GB/s over 37.7 MB),
  c2 338.8 us (≈446 GB/s over 151 MB), c3 1.34 us (80 cores, launch-bound). Large cases sit on the
  DRAM plateau the sibling g6_split measured flat across block 4–32 / depth 2–4.
