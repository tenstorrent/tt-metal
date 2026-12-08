# L1 Ledger: aten_batch_norm (regime `eval_outer_stream`, Phase 0 + Refinement 1)

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking Model axes accounted in every row:
`t` (flattened x tile run; the folded tensor axes n, c, d, ht, wt live inside it), `C-window` (parameter channels
resident on a core), `k` (padding mask class), `s` (save window), `tile` (within-tile rows/columns: never split).
`B = block_tiles`, `T = TABLE_TILES_MAX`, `P` = parameter tensors given, `x_tile_bytes` / `param_tile_bytes` from
the dtypes. DEST: `fp32_dest_acc_en = True` in every variant.

Inventory decisions taken before any sizing (Rule 1 / Rule 3):

| Phase boundary | Decision |
|----------------|----------|
| x → affine → out | one chain in DEST, no intermediate: the multiply, add and select never leave DEST (pack once into `cb_out_tiles`) |
| scale / shift derivation → affine | no per-tile operand CB: the affine reads two scalars from the resident table by value (`read_tile_value`), so no per-plane scalar page is ever materialized |
| parameter staging → table | staging (`cb_param_rows`) is consumed by one fused chain that packs straight into the table CBs (pack into destination); the save window reuses the same staging CB instead of a second one |
| masks | one constant page per padded class, built once; classes absent from the shape are not built |
| save assembly | the slot-layout save values cannot be written to DRAM as TILE pages directly (row 0 of faces 0/1 + zeros), so one 2-page scratch is the minimum |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` | `X_CB_DEPTH · B` (2 · 16 = 32; x_tile_bytes each) | `X_CB_DEPTH · B`: in steady state the reader fills block b+1 while compute drains block b | `{t: spans → B per block × X_CB_DEPTH blocks, C-window: streams (a tile's channel only selects scalars held elsewhere), k: streams (class selects a resident mask), s: none, tile: spans → 1 whole tile per page}` | x dtype (Float16_b in Phase 0; Float32 with UnpackToDestFp32 in R1). 16-bit page under fp32 DEST: input ABI — no accumulation passes through this buffer | reader | compute | whole run | none: concurrent with `cb_out_tiles` and every resident CB. Packing the output in place into `cb_x_tiles` is rejected: the writer would become a second consumer of `cb_x_tiles` (ownership rule) |
| `cb_out_tiles` | `OUT_CB_DEPTH · B` (32; out_tile_bytes each) | `OUT_CB_DEPTH · B`: compute packs block b+1 while the writer drains block b | `{t: spans → B per block × OUT_CB_DEPTH, C-window: streams, k: streams, s: none, tile: spans → 1}` | out dtype (= x dtype). 16-bit page under fp32 DEST: output ABI — out is x's dtype, rounded once at pack by contract | compute | writer | whole run | none: concurrent with `cb_x_tiles` in steady state (reader and writer both active); aliasing them would couple the reader's write pointer to the writer's read pointer with no CB edge between them |
| `cb_param_rows` | `P · T` (P = given parameters, 2-4: 4 · 4 = 16 for weight_bias, 8 for affine none; param_tile_bytes each) | `P · T` during a (save) window build (the chain reads every given parameter's staging pages); 0 between builds | `{t: none, C-window: spans → T staging pages per parameter (slot layout, ≤ window_channels_max channels), k: none, s: spans → the save window reuses the same pages (rm, rv slots), tile: elementwise slot layout}` | parameter dtype (Float16_b, or Float32 tagged UnpackToDestFp32 since R1: read by CopyTile only, so fp32 rows reach DEST unrounded). 16-bit page under fp32 DEST: input ABI (parameters arrive in their own dtype; bf16 → fp32 DEST is exact) | reader | compute | each window build and each save-window build | reused sequentially for save windows and x windows (one CB). Cannot alias `cb_channel_scale` / `cb_channel_shift` / the save-value CBs: the same chain reads the rows while it packs those (concurrent) |
| `cb_channel_scale` | `T` (4; 4096 B) | `T`: resident for the whole window (scalars read at arbitrary channel offsets) | `{t: streams (one scalar read per channel change), C-window: spans → T pages (window_channels_max channels), k: none, s: none, tile: elementwise slot layout}` | Float32 (fp32 DEST; a 16-bit page would truncate each channel's scale to 8 mantissa bits before it multiplies every tile of the channel) | compute | compute | per window (rebuilt in place at a window change) | cannot alias `cb_channel_shift` (both resident at once). Cannot alias the save-value CBs: different consumer kernel (writer) and concurrently live on owner cores while the first blocks run |
| `cb_channel_shift` | `T` (4; 4096 B) | `T`, resident for the window | `{t: streams, C-window: spans → T, k: none, s: none, tile: elementwise slot layout}` | Float32 (same reason as scale: the shift carries the cancellation `bias − rm·scale`) | compute | compute | per window | as `cb_channel_scale` |
| `cb_pad_masks` | 3 (bare literal: one page per padded class; 2048 B each); 0 pages for tile_aligned inputs | 3, constant | `{t: streams (each edge tile reads its class page), C-window: none, k: spans → 3 classes, s: none, tile: spans → 1}` | Float16_b under fp32 DEST: mechanism reason — the mask holds exact 0.0 / 1.0 and is only compared to zero (`v == 0`) | reader | compute | whole program | none: read-only and live for the whole program, concurrent with every other buffer |
| `cb_save_mean_values` | `T` (4; 4096 B) | `T` on owner cores during save assembly; idle on non-owners | `{t: none, C-window: none, k: none, s: spans → T pages (≤ window_param_tiles_max save pages), tile: elementwise slot layout}` | Float32: output ABI (save_mean is float32) | compute | writer | each save window | cannot alias `cb_param_rows` (packed while the rows are read) nor the table CBs (different consumer, concurrently live). Allocated on every core of the grid for one uniform descriptor; restricting it to owner cores is a valid knob-turn that saves 16 KB on non-owners |
| `cb_save_invstd_values` | `T` (4; 4096 B) | as save_mean | `{t: none, C-window: none, k: none, s: spans → T, tile: elementwise slot layout}` | Float32: output ABI | compute | writer | each save window | as `cb_save_mean_values` (both consumed together by the writer) |
| `cb_save_tiles` | 2 (bare literal: one scratch page per save output; 4096 B each) | 2 during the assembly of one save page pair | `{t: none, C-window: spans → 32 channels (one save page), k: none, s: streams (one save page at a time), tile: spans → 1 whole TILE page (rows 1-31 kept zero)}` | Float32: output ABI | writer | writer | save prologue | cannot borrow `cb_out_tiles` pages: that CB's producer is compute, a writer-side scratch use would add a second producer |

## Symbol table

| Symbol | Bound | Predicate that establishes it |
|--------|-------|-------------------------------|
| `B = block_tiles` | `1 ≤ B ≤ BLOCK_TILES_MAX` (16) | host: `max(1, min(BLOCK_TILES_MAX, ceil(max_core_tiles / MIN_BLOCKS_PER_CORE)))` |
| `X_CB_DEPTH`, `OUT_CB_DEPTH` | 2 (Phase 0); lamp sweep ≤ 4 with `depth · B · tile_bytes ≤ 256 KB` per stream | host constants |
| `T = TABLE_TILES_MAX` | 4 (Phase 0); 1..8 | host constant; windows are cut by the channel-window rule so no window exceeds `T` staging pages per parameter |
| `P` | ≤ 4 | number of parameter tensors given (compile-time: weight, bias, running_mean, running_var) |
| `x_tile_bytes`, `out_tile_bytes`, `param_tile_bytes` | 2048 (bf16) or 4096 (fp32) | dtype (validate() admits only these two) |
| `save_count` (not in a capacity) | processed in `ceil(save_count / window_param_tiles_max)` windows | host split; capacity stays `T` |
| `C`, `N`, `plane_tiles` | unbounded | appear in NO capacity expression (windows and blocks bound every buffer) |

## Total per-core footprint

```text
L1 = X_CB_DEPTH·B·x_tile_bytes + OUT_CB_DEPTH·B·out_tile_bytes          # scales with block_tiles and depth
   + P·T·param_tile_bytes + 2·T·4096                                   # scales with TABLE_TILES_MAX (window)
   + [non_aligned] 3·2048                                              # constant
   + 2·T·4096 + 2·4096                                                 # save window (scales with T) + constant scratch
```

| Variant | B, depths, T | Total |
|---------|--------------|-------|
| Phase 0: bf16 x, bf16 parameters, non_aligned | 16, 2/2, 4 | 65 536 + 65 536 + 32 768 + 32 768 + 6 144 + 32 768 + 8 192 = **243 712 B (238 KB)** |
| R1: float32 x, float32 parameters (measured build) | 16, 2/2, 4 | 131 072 + 131 072 + 65 536 + 32 768 + 6 144 + 32 768 + 8 192 = 407 552 B (398 KB) |
| R1: bf16 x, float32 parameters (mixed) | 16, 2/2, 4 | 65 536 + 65 536 + 65 536 + 32 768 + 6 144 + 32 768 + 8 192 = 276 480 B (270 KB) |
| R1: bf16, affine none (P = 2) | 16, 2/2, 4 | 65 536 + 65 536 + 16 384 + 32 768 + 6 144 + 32 768 + 8 192 = 227 328 B (222 KB) |

No shape parameter appears in the total: the footprint is bounded for every input.

## Data-movement budget (chosen split: contiguous tile-granular runs of flattened `t`)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (valid bytes: whole tiles for interior tiles, valid face rows for edge tiles with `READ_VALID_ROWS`) | eval has no second pass; streamed once through `cb_x_tiles` | none |
| out | 1 (whole tiles) | written once; the padding must be written as zeros, so whole tiles are structural | none |
| weight, bias, running_mean, running_var | 1 per core per window, row-0 chunks only (2 × 16 elements per page); R6 `eval_outer_param_mcast` (short runs, table ≤ 1 staging tile): **1 per call** (the injector's rows), running_mean / running_var + 1 per save owner | reuse-shared operand re-read by every core whose run needs the channel; multicast when the per-core reads would hot-spot one or two DRAM banks (R6) | R6 multicast: `P · table_tiles` staging pages + one data-ready flag, NoC0, injector → every other core |
| save_mean, save_invstd | 1 (whole tiles, one owner per page) | written once | none |
| running_mean, running_var (eval) | 0 writes | eval never writes them | none |

Totals per call (bf16, Phase 0 defaults, 110 cores):

| x shape | x read (valid rows) | x read (whole tiles) | out write | parameters | saves |
|---------|---------------------|----------------------|-----------|------------|-------|
| (16, 64, 112, 112) | 24.5 MiB (per plane 9 × 2 KB + 6 × 1 KB + 0.5 KB) | 32 MiB | 32 MiB | ≈ 0.03 MiB | 16 KB |
| (16, 256, 56, 56) | 28 MiB (per plane 2 + 2 + 1.5 + 1.5 KB) | 32 MiB | 32 MiB | ≈ 0.08 MiB | 64 KB |
| (16, 1024, 14, 14) | 7 MiB (448 B per tile) | 32 MiB | 32 MiB | ≈ 0.2 MiB | 256 KB |
| (16, 2048, 7, 7) | 7 MiB (224 B per tile) | 64 MiB | 64 MiB | ≈ 0.33 MiB | 512 KB |

Cross-core traffic: none in `eval_outer_stream`.

> Cheapest-traffic split considered: contiguous tile-granular runs of flattened `t` with the parameters multicast once per window — delta ≈ 0.3 MiB of DRAM reads per call at (16, 2048, 7, 7) (≈ 0.4 % of the call's 71 MiB), plus `4·T` staging pages of NoC multicast per window. Implemented: contiguous tile-granular runs with per-core row-0 parameter reads (the cheapest split for x and out, which are 99.6 % of the bytes). Deferred because the saving is below 0.5 % of the call's DRAM bytes while the multicast adds a grid rendezvous ahead of every core's first table build; the landing CB (`cb_param_rows`, slot layout) is unchanged by it, so the regime `eval_outer_param_mcast` stays reachable.

## Implementation notes (Phase 0 build)

- Implemented CB set and capacities match the ledger rows above (indices 0-8; `cb_pad_masks` allocated for
  non_aligned inputs only). Measured footprint at Phase 0 defaults: 238 KB per core, as tabulated.
- `cb_save_tiles` is reserved once by the writer and used as scratch for the whole save prologue (no per-page
  push/pop); single owner (writer), lifetime unchanged.
- `cb_channel_scale` / `cb_channel_shift` / `cb_save_mean_values` / `cb_save_invstd_values` still move in their
  nominal `T`-page quantum, but compute packs only the `staged_tiles(pt_count)` pages a window fills and publishes
  the rest uncomputed; capacity and the ring-wrap rule are unchanged.
- Data-movement budget unchanged: x read once (valid rows for edge tiles), out written once (whole tiles),
  parameters row-0 chunks once per core per window, saves once.

## Implementation notes (Refinement 1)

- No CB added, removed or resized beyond the dtype-derived page sizes: `cb_x_tiles` / `cb_out_tiles` follow x's dtype,
  `cb_param_rows` the parameters' dtype (fp32 staging pages hold 1024 channels: `slot_elems = 16`), table / save CBs
  were already Float32.
- `P` is now the number of given parameters (compile-time `has_weight` / `has_bias`): an absent weight or bias has no
  staging slot, so affine none stages 2 · T pages instead of 4 · T.
- UnpackToDestFp32 on `cb_x_tiles` (float32 x) and `cb_param_rows` (float32 parameters): both are read by CopyTile
  only (no FPU consumer), which is the tag's precondition.
- Data-movement budget unchanged (x once, out once, parameter row-0 chunks per core per window, saves once); a float32
  call moves twice the bytes of the bf16 one.

## Implementation notes (Refinement 3)

- `cb_pad_masks` is no longer allocated in `eval_outer_stream`: the padding select is positional inside the fused
  affine SFPU pass (`kernels/bn_sfpu_affine.hpp`), so no mask operand exists (inventory: a buffer that should not
  exist). Eval non_aligned footprint −6 KB (Phase 0 defaults: 232 KB bf16, 392 KB float32). The training regimes keep
  their `cb_pad_masks` row (their statistics passes select through `Mask` before accumulating).
- Compute keeps a `block_tiles`-entry array of per-tile `{scale, shift, class}` (12 B each, TRISC local memory, not L1
  CB space).
- No other CB added, removed or resized. `BLOCK_TILES_MAX × X_CB_DEPTH × OUT_CB_DEPTH` swept on the four b16 shapes
  ({8, 16, 32} × {2, 3} × {2, 4}): every setting within 0-5 % of the default (16 / 2 / 2), so the defaults stay.
- Data-movement budget unchanged (x once, valid rows for edge tiles; out once, whole tiles; parameter row-0 chunks per
  core per window; saves once).

## Implementation notes (Refinement 6 — `eval_outer_param_mcast`, `cb_save_rows`)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_save_rows` (slot 5) | `2 · T` (param_tile_bytes each; 8 pages at `T = 4`: 16 KB bf16 / 32 KB float32; 2 pages in `eval_outer_param_mcast`, where `T` = the table's 1 staging tile) | `2 · T` during a save-window build on owner cores; idle elsewhere | `{t: none, C-window: none, k: none, s: spans → T staging pages each for running_mean, running_var (slot layout), tile: elementwise slot layout}` | parameter dtype, UnpackToDestFp32 when float32 (CopyTile only) | reader | compute | each save-window build | was the rm / rv slots of `cb_param_rows` (sequential reuse) until R6. Split out because the parameter multicast lands in `cb_param_rows` at a fixed address with no handshake: a save owner's save rows sitting there would be overwritten, and a handshake would hold every core's multicast until the owners' save chains finished (~1.5 us). Appended last in the CB list so every other CB keeps its address |

- `eval_outer_param_mcast` sets `T = table_tiles` to the whole table's staging tiles (1 under the default
  `PARAM_MCAST_TABLE_TILES_MAX`): `cb_param_rows` `P · 1`, table and save-value CBs 1 page each, `cb_save_rows` 2 —
  smaller than the `T = 4` default (bf16 weight_bias at (1, 64, 112, 112): 8 + 4 + 4 + 8 + 8 + 4 KB of parameter-side
  CBs instead of 32 + 16 + 16 + 32 + 32 + 16). The multicast needs no landing buffer of its own (it writes the
  receivers' `cb_param_rows`, the same slot layout the per-core reads produce).
- Default path (`T = 4`): +`2 · T` pages (16 KB bf16 / 32 KB float32 parameters) for `cb_save_rows`. Largest eval
  footprint (float32 x and parameters, defaults): 392 + 32 = 424 KB per core.
- Data-movement budget: x once, out once, saves once (unchanged). Parameters: once per call plus a NoC multicast in the
  new regime; per core per window otherwise.

## Refinement 2 — regimes `train_outer_resident` / `train_outer_stream` (training, channels outer)

Axes: `ch` (channels owned by a core: whole channels, the dependent n, d, ht, wt reduced inside the core), `t_c` (the
channel's `channel_tiles = N · plane_tiles` tiles, cut into blocks of `B = block_tiles`, a divisor of `channel_tiles`
and, when one (H, W) tile grid fits `BLOCK_TILES_MAX`, a whole number of grids), `C-window`, `k`, `g` (32-channel
groups written by a core), `tile`. `R = TRAIN_RESIDENT_TILES_MAX` (128). `P` = given parameters (0-4).

Inventory decisions (Rule 1 / Rule 3):

| Phase boundary | Decision |
|----------------|----------|
| x → stats → normalize | resident regime: the channel stays in `cb_x_tiles` (no second read, no copy); stream regime: x is read twice instead of an L1 copy of a channel larger than `R` |
| per-tile stats → per-channel sums | per-lane partials accumulate by the packer in L1 (packer L1 accumulation into 2 fp32 pages): no per-tile partial buffer, no DEST round-trip |
| partials → (mean, var) | the reduce helper's output feeds one 1-tile chain; the scalars return by value (`read_tile_value`) — no per-channel scale/shift tile is ever broadcast through a CB to the normalize pass |
| normalize → out | packed out of order straight into the reserved out block (class grids), no intermediate |
| parameters → scalars | read by value from the staged row-0 chunks (no fp32 table chain, `cb_channel_scale/shift` not allocated) |
| per-channel stats → save / running-stat pages | 16-B records into the group writer's L1 (`cb_stat_gather`), assembled in the writer's scratch (the eval save scratch reused); no compute on the group writer |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` | resident: `channel_tiles · min(channels of the core, R / channel_tiles)` (≥ 1 channel, ≤ `R` tiles); stream: `X_CB_DEPTH · B` | resident: one channel (stats ×2 + normalize) plus the next channel's blocks; stream: 2 blocks | `{ch: streams (resident: whole channels), t_c: spans → channel (resident) / B (stream), C-window: none, k: streams, g: none, tile: 1}` | x dtype (Float32 tagged UnpackToDestFp32) | reader | compute | per channel (resident) / per block | none: concurrent with every other CB. Capacity a multiple of `channel_tiles` (resident) or of `B` (stream): every push quantum is `B`, so no block straddles the ring end |
| `cb_out_tiles` | `OUT_CB_DEPTH · B` | 2 blocks | `{t_c: spans → B × depth, tile: 1}` | out dtype | compute (out-of-order pack into a reserved block) | writer | per block | none (as eval) |
| `cb_param_rows` | `P · T` (absent when `P = 0`: InstanceNorm) | one window | as eval (`C-window` spans `T` staging pages per parameter) | param dtype (read by value only) | reader | compute (`read_tile_value`) | per window | as eval |
| `cb_pad_masks` | 3 (non_aligned) | 3 | as eval | Float16_b | reader | compute | program | as eval |
| `cb_stat_partials` | `STAT_PARTIAL_PAGES` = 2 (4 KB each) | 2 during a stats pass | `{t_c: reduced (accumulated in place), tile: elementwise lanes}` | Float32 (UnpackToDestFp32: copy_tile reload): the per-lane sums are the precision-critical accumulators | compute (packer L1 acc) | compute (reduce helper) | per stats pass | cannot alias `cb_moments_raw` (the reduce reads one while packing the other) |
| `cb_moments_raw` | 2 | 2 | `{tile: element 0 valid}` | Float32 (UnpackToDestFp32) | compute (reduce) | compute (chain / `read_tile_value`) | per stats pass | cannot alias `cb_moments` (read and packed by one chain) |
| `cb_moments` | 2 | 2 | `{tile: element 0}` | Float32 (UnpackToDestFp32) | compute | compute | per channel | cannot alias `cb_channel_scalars` / `cb_gather_values` (read while they are packed) |
| `cb_channel_scalars` | 2 | 2 | `{tile: element 0}` | Float32 | compute | compute (`read_tile_value`) | per channel | separate from `cb_gather_values`: different consumer kernel |
| `cb_gather_values` | 2 (train_no_stats) / 4 (train) | 2-4 | `{ch: streams, tile: element 0}` | Float32 | compute | writer | per channel | as above |
| `cb_stat_gather` | `max owned groups` × 512 B (bare: 32 channels × 16-B record) | all records of the core's groups | `{g: spans → groups owned, ch: spans → 32 per group}` | raw fp32 words (written by remote NoC writes) | every channel owner of the group (remote writes, counted by the arrival semaphore) | writer | program | an L1 region, never pushed: same address on every core (remote writers compute it from their own CB base) |
| `cb_stat_rows` | 1 × 256 B | outgoing record (16 B) + one rm and one rv 16-channel chunk (64 B slots) | `{g: streams (one chunk pair at a time)}` | raw | writer | writer | program | writer scratch, barrier before reuse |
| `cb_save_tiles` | 2 (4 KB each) | as eval | `{g: streams}` | Float32 | writer | writer | group-writer epilogue | as eval |

Footprint (defaults, `B = 16`, `T = 4`): resident bf16 x ≤ 128 · 2 KB = 256 KB (fp32 512 KB) + out 64 KB (fp32 128 KB)
+ rows ≤ 32 KB (fp32 64 KB) + masks 6 KB + statistics 2+2+2+2+4 pages · 4 KB = 48 KB + save scratch 8 KB + gather
≤ 1 KB at 110 cores → ≈ 415 KB bf16, ≈ 766 KB float32 (the worst case, a 128-tile fp32 channel). Stream: x = 2 · B
tiles. `C` enters only through `cb_stat_gather` (`ceil(channels per core / 32) + 1` pages of 512 B).

Data-movement budget (training):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (resident, `channel_tiles ≤ R`) / 2 (stream) | the normalize needs the statistics of the whole channel; a resident channel is normalized from L1 | none |
| out | 1 (whole tiles) | as eval | none |
| weight, bias, running stats (read) | row-0 chunks once per core per window | as eval, over the core's own channels | none |
| save_mean, save_invstd | 1 (whole pages, one group writer per page) | as eval | 16 B per channel (record to the group writer) + 1 semaphore increment |
| running_mean, running_var (write, train) | 2 × 16-channel chunks per page (32 B bf16 / 64 B fp32), one writer per page | in-place update; padding lanes ≥ C written as 0 | as above |

## Refinement 4 — regimes `eval_rowcol` / `train_rowcol` (BatchNorm1d layouts: (N, C) `last`, (N, C, L) `second_last`)

Axes: the unit is the 32-channel block `b` (a tile column of (N, C), a tile row of (N, C, L); `Ct = ceil(C / 32)`
blocks = parameter pages); a block's tiles are one plane of `Nt` tiles (last, walked column-major: pages `l · Ct + b`)
or `N` planes of `Lt` tiles (second_last). eval: `t` = the flattened (block-major) tile walk, `B-window` = the blocks
resident on a core (`T = ROWCOL_TABLE_TILES_MAX` = 8, one staging page / table page / operand pair per block), `k`,
`s`, `tile`. train: `b` owned whole by a core (one block per pass, `T = ROWCOL_TRAIN_TABLE_TILES` = 1), `t_b` (the
block's `channel_tiles` tiles in blocks of `B`), `k`, `tile`.

Inventory decisions (Rule 1 / Rule 3):

| Phase boundary | Decision |
|----------------|----------|
| parameters → per-channel values | a block's 32 channels lie along the tile's columns (last) / rows (second_last), so the scalar-by-value path of the outer regimes cannot apply; each per-channel quantity is a vector tile (row 0 / column 0), staged straight in that layout (2 row-0 reads per page; second_last moves the row into column 0 in place, 31 element moves) and fed to the unchanged elementwise table chain |
| vectors → affine operands | each block's scale / shift vector is replicated over a tile once per block (fp32 SFPU broadcast) into a resident operand CB, then reused by every x tile of the block (down the column / across the row): two operand unpacks per x tile instead of a broadcast per tile |
| x → stats → normalize (train) | as R2: resident block (x read once) or stream (x read twice); per-lane partials by packer L1 accumulation; the shift is a replicated sample tile (`cb_sample_shift`, x's dtype: its values are x's) |
| per-block values → save / running-stat pages (train) | block `b` IS save page `b`: the writer reads the 32 records from the vector tiles into its local record page and writes the pages itself — no gather, no semaphore |
| padding | selected positionally inside the fused passes (`AffineSelectTiles`, `SelectValid`): no `cb_pad_masks` in either rowcol regime |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles`, `cb_out_tiles` | eval as `eval_outer_stream`; train as R2 (`R` = 128 resident) | as their regimes | `{t: spans → B per block}` / `{t_b: as R2}` | x / out dtype | reader / compute | compute / writer | as their regimes | as their regimes |
| `cb_param_rows` | `P · T` (eval `T` = 8; train 1) | one window | `{B-window: spans → one page per block per parameter}` | param dtype (Float32 tagged UnpackToDestFp32: read by CopyTile) | reader | compute | per window (eval) / per block (train) | the save windows reuse it in the slot layout (eval), same quantum `P · T` |
| `cb_channel_scale`, `cb_channel_shift` (eval) | `T` each (4 KB) | `T` during one window build | `{B-window: spans → T}` | Float32 (UnpackToDestFp32: read by CopyTile in the replication) | compute | compute | transient (table chain → replication) | cannot alias the operand CBs (read while they are packed) |
| `cb_operand_scale`, `cb_operand_shift` | eval `T` each; train 1 each (4 KB) | the window's (block's) operand pairs, resident | `{B-window: spans → T}` / `{b: one}` | Float32 (UnpackToDestFp32) | compute | compute | per window / per block | none: read with every x tile of the window |
| `cb_channel_scalars`, `cb_moments_raw`, `cb_moments`, `cb_stat_partials`, `cb_gather_values` (train) | as R2 (2 / 2 / 2 / 2 / 2-4 pages, 4 KB) | as R2 | as R2, but every page is a block's 32-lane vector (row 0 / column 0) | Float32 (UnpackToDestFp32, all read by CopyTile here) | compute | compute (writer for gather) | as R2 | as R2 |
| `cb_sample_shift` (train) | 1 (x tile size) | 1 per block | `{b: one}` | x dtype (the sample is x's own values: exact) | compute | compute | per block | cannot alias the partials (read while they accumulate) |
| `cb_stat_gather` (train) | 1 × 512 B | the 32 records of the current block | `{b: one}` | raw fp32 words (local) | writer | writer | per block | the R2 gather page reused as a local record page |
| `cb_save_tiles`, `cb_stat_rows` | as R2 | as R2 | as R2 | as R2 | writer | writer | program | as R2 |

Footprint (defaults): eval bf16 x and parameters: x / out 2 · 2 · 16 · 2 KB = 128 KB + rows 4 · 8 · 2 KB = 64 KB +
tables 2 · 8 · 4 KB = 64 KB + operands 64 KB + save values 64 KB + save scratch 8 KB ≈ 392 KB (float32: ≈ 648 KB).
train: as R2 without masks, plus operands 8 KB and the sample 2-4 KB; rows `P` pages. No shape parameter in any total.

Data-movement budget (rowcol): x read once (eval; train resident) or twice (train stream); out written once (whole
tiles); parameters: row 0 of each page once per core per window (eval) / per owned block (train); saves once;
running stats (train) in place, 2 × 16-channel chunks per page, one writer per page. Cross-core traffic: none.

## Refinement 5 — training, channels outer: `train_split_combine` and the leaner whole-channel regimes

Axes (`train_split_combine`): `u` = the core's unit of the channel-major tile axis `t = c · channel_tiles + i`
(`ceil(C · channel_tiles / K)` tiles, `K = min(grid, C · channel_tiles / TRAIN_SPLIT_MIN_TILES)`), cut into slices
`j` (one per channel the unit overlaps: ≤ 2 when `C < K`), `B` (blocks of a slice, ragged at its end), `r` (the
channels the core roots: those whose first tile lies in its unit, ≤ 1 when `C < K`), `tile`.

Inventory decisions (Rule 1 / Rule 3):

| Phase boundary | Decision |
|----------------|----------|
| x → stats → normalize (split) | the whole unit stays resident in `cb_x_tiles` (read once): the ring is sized to the unit, so ragged slice blocks never wrap mid-block on the compute side (tile-addressed); the reader's own tile position lands every block (wrap-safe for the whole-channel rings too) |
| stats (all training, outer) | one fused SFPU pass per tile (`ShiftedMoments`: shifted deviation, positional select, square) into the packer-L1-accumulated partials: no mask CB (`cb_pad_masks` deleted from training: slot 5 free) |
| slice sums → channel (split) | 16-B records `{S1/n, S2/n}` NoC-written into the root's L1 inbox (`cb_moments_inbox`, never pushed); the root's writer adds them (fp32) into a 2-page CB for its compute: no per-slice partial tile crosses cores |
| channel scalars → slices (split) | 16-B records `{scale, shift}` into each slice core's L1 inbox (`cb_scalars_inbox`), copied by its writer into one page (`cb_part_scalars`, slice `j` at words `2j, 2j+1`): no per-slice scalar tile |
| moments → channel scalars | `ChannelDerive`: one SFPU vector, one chain, the six values packed as one tile into `cb_channel_scalars` and `cb_gather_values` (one page each): `cb_moments` is used only by the centered-pass knob |
| normalize → out | per-tile pushes (`affine_block_resident`), the writer addresses the out ring by its own tile position: ragged slice blocks are wrap-safe |
| parameter rows | issued under their own transaction id before the x reads and pushed after them (whole-channel: after the window's first channel's first pass); two windows (whole-channel) so the next window stages while compute derives from the current one |

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` (split) | `ceil(C · channel_tiles / K)` (the largest unit; ≤ `TRAIN_SPLIT_RESIDENT_BYTES` = 768 KB of x tiles) | the whole unit (stats of every slice, then the normalize) | `{u: spans → whole unit, j: spans, B: streams (push quanta ≤ B, ragged), tile: 1}` | x dtype (Float32 tagged UnpackToDestFp32) | reader | compute | program | none: concurrent with everything. Sized to the unit so no ragged block straddles the ring end |
| `cb_out_tiles` | `OUT_CB_DEPTH · B` | per-tile pushes, ≤ 2 blocks | `{B: streams, tile: 1}` | out dtype | compute (per tile) | writer (blocks ≤ B, ring addressed by its own position) | per block | none |
| `cb_param_rows` | whole-channel: `2 · P · T`; split: `2 · P · T` (one window used: the rooted channels) | one window (whole-channel: the next one staging) | as R2 | param dtype | reader | compute (`read_tile_value`) | per window | the second window is what lets the reader stage rows ahead without a reserve deadlock (compute opens a window at its first derive) |
| `cb_samples` (split) | max slices per core (≤ 2; x tile size, 64 B read) | the slices' shift samples | `{j: spans}` | x dtype (read by value) | reader | compute (`read_tile_value`) | program | — |
| `cb_moments_raw` | 2 | 2 | `{tile: element 0}` | Float32 | compute (reduce) | compute (whole-channel: `ChannelDerive` chain) / writer (split: the slice record) | per slice / channel | role decided by the CT regime: one producer, one consumer each |
| `cb_moments_sum` (split) | 2 (4 KB) | 2 | `{r: streams, tile: element 0}` | Float32 (UnpackToDestFp32: CopyTile) | writer (sum of the slice records) | compute (`ChannelDerive` chain) | per rooted channel | separate from `cb_moments_raw`: different producer |
| `cb_channel_scalars` | 2 (1 used) | the derive tile | `{tile: 6 words}` | Float32 | compute | compute (whole-channel, `read_tile_value`) / writer (split: returned to the slices) | per channel | separate from `cb_gather_values`: different consumer in whole-channel mode |
| `cb_gather_values` | 2-4 (1 used, outer) | the derive tile | `{tile: words 0, 1, 64, 65}` | Float32 | compute | writer (group record) | per channel | as above |
| `cb_part_scalars` (split) | 1 (4 KB) | 1 | `{j: spans → words 2j, 2j + 1}` | Float32 (read by value) | writer | compute | program | — |
| `cb_moments_inbox` (split) | 1 × `ceil(16 · slices of the rooted channels / 64) · 64` B | every slice record of the rooted channels | `{r: spans, j: spans}` | raw fp32 words (remote NoC writes, `SEM_MOMENTS`) | slice cores' writers | root's writer | program | an L1 region, never pushed: same address on every core |
| `cb_scalars_inbox` (split) | 1 × `ceil(16 · max slices / 64) · 64` B | the core's slices' scalars | `{j: spans}` | raw fp32 words (remote NoC writes, `SEM_SCALARS`) | roots' writers | the core's writer | program | as `cb_moments_inbox` |
| `cb_pad_masks` | — (deleted from training) | | | | | | | positional select in `ShiftedMoments` / `AffineSelect` |

Footprint (split, defaults, `B` = 10 at (16, 64, 56, 56)): x 38 · 2 KB = 76 KB + out 2 · 10 · 2 KB = 40 KB + rows
2 · 4 · 4 · 2 KB = 64 KB + samples 4 KB + statistics (2+2+2+2+2+4+1 pages) · 4 KB = 60 KB + save scratch 8 KB + inboxes
and gather ≤ 1 KB ≈ 253 KB; the largest unit allowed (768 KB of x) stays below ≈ 1.1 MB in float32.

Data-movement budget (`train_split_combine`):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (valid rows) + 64 B per slice (the channel's shift sample) | the unit is resident between the statistics and the normalize | none |
| out | 1 (whole tiles) | as eval | none |
| weight, bias, running stats (read) | row-0 chunks once per root core (its rooted channels) | only roots derive | none |
| save_mean, save_invstd, running stats (write) | as R2 (group writer = the root of channel 32g) | as R2 | per slice 16 B to the root + 1 semaphore; per slice 16 B back + 1 semaphore; per channel 16 B to the group writer + 1 semaphore |
