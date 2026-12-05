# g6_triu changelog

## Phase 0 — initial implementation (ttnn-implementer)

- Tile-class stream regime per op_design.md: reader (NCRISC/NoC0) reads only keep/edge tiles of its
  cyclic tile list (one reserve/push + one read barrier per block), clears edge-tile row prefixes in L1
  with `fill_l1_range<2>`; writer (BRISC/NoC1) writes zero tiles from a `prepare_zero_tile` page
  before waiting on the reader, then the block's keep/edge slots, `writes_flushed` before each pop,
  one write barrier at kernel end. No compute kernel.
- Knobs (single source, `g6_triu_program_descriptor.py`): `BLOCK_TILES_REQUEST` (None = whole per-core
  assignment, clamped by the BB-05 L1 cap), `CB_DEPTH_BLOCKS` (2, effective 1 when one block/core),
  `MIN_TILES_PER_CORE` (1 = fill grid). Cyclic tile→core split, row-wise cores.
- `diagonal` clamped to [-H, W] on host, passed as a common RT arg; descriptor cached per plan, only
  addresses + d rewritten per call.
- Advisory deviation: `tensor_w_tiles`, `tensor_h_tiles`, `num_cores` are CT args (part of the cache key
  anyway) instead of common RT args; classifier walks the cyclic list division-free.
- Measured device kernel time (110-core grid): c1 3.72 us, c2 35.96 us, c3 2.49 us (1 core), c4 3.78 us.
