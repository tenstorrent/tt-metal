# L1 Ledger: conv2d_nhwc (Phase 0, regimes R1 window-cache / R2 direct)

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes, from `op_design.md` §Blocking Model:

- `n` (block extent 1 image)
- `h_out` (`block_h_out`)
- `w_out` (`block_w_out`)
- `c_out` (`block_n_tiles`)
- `band` (extent 1)
- `tap` (`k_block_taps`)
- `c_in` (`k_block_chunk_tiles`)

The M tile-row count `block_m_tiles = ceil(block_h_out·block_w_out/32)` (TILE output, Refinement 2: `block_h_out·ceil(block_w_out/32)`, the row-pitch map — each matmul tile-row is one output tile-row) and the K-block width `block_k_tiles = k_block_taps·k_block_chunk_tiles` are derived from these.

Tile bytes: `T_act = ttnn.tile_size(act dtype)`, `T_w = ttnn.tile_size(weight_dtype)`, `T_p = tile_size(Float32 if fp32_dest_acc_en else bfloat16)`, `T_out = tile_size(output_dtype)`.

## Inventory decisions (Rule 1 / Rule 3, before any solve)

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| bias epilogue tiles (matmul out → bias add → untilize) | **eliminated** | Bias is folded into K as one extra K-block (ones column in A, bias tile-row in W). There is no epilogue phase, so no CB. |
| separate "biased output tiles" CB between the matmul and the untilize | **eliminated** | pack-into-destination: the matmul's last K-block packs into `cb_matmul_partials`, which the untilize reads directly |
| `cb_output_tiles` for RM output | not created | `reblock_and_untilize` packs row-major straight into `cb_output_rows` |
| row-major and tilized A in one CB (in-place tilize) | rejected | `tilize` requires distinct input/output CBs (`tilize_helpers.hpp:99`: output "must differ from input_dfb") |
| window cache vs `cb_im2col_rows` aliasing | rejected | concurrent lifetimes: the window is read by every gather of the m-block while panels stream |
| `cb_im2col_tiles` vs `cb_matmul_partials` aliasing | rejected | concurrent: the partials stay live across all K-blocks while each K-block's tiles stream |
| `cb_matmul_partials` vs `cb_output_rows` aliasing | rejected | `reblock_and_untilize` reads partials and writes rows concurrently (distinct CBs required); differing page formats |
| `cb_window_cache` in R2 | not allocated | no window in R2 |
| `cb_window_staging` on HEIGHT / BLOCK / WIDTH sharded input (Refinements 1, 4) | **eliminated** | The slots are filled straight from the L1 shards (own slice through `cb_input_shard`, other slices by remote L1 reads). There are no DRAM bank runs to stage. |
| a TILE-input staging of the whole window's tiles (Refinement 2, R12) | **eliminated** | The fill streams one (window row × 32 columns × band) tile-block at a time through `cb_input_tiles` → untilize → `cb_input_rows` → window slots; only two blocks per side are ever resident. |
| `cb_output_tiles` for TILE output (Refinement 2) | **not a new CB** | `cb_output_rows` is reused with tile pages: on the TILE-output path the matmul packs its last K-block straight into it (`LastBlockTarget::Out`, TileRowMajor), so the untilize and its row CB do not exist on that path. |
| an RM (bf16) copy of a block-float activation | **eliminated** | the untilize itself converts bf8/bf4 → bf16 rows; no separate conversion buffer |
| a padded-image copy / pad buffer for reflect / replicate / circular padding (Refinement 4) | **eliminated** | The out-of-bounds coordinate is mapped inside the gather (`map_coord` in `conv2d_nhwc_common.hpp`): each out-of-image window slot / R2 panel row reads its mapped in-image pixel directly (DRAM, own shard, remote shard, or the untilized TILE rows). No buffer; the zero row is unused under these modes. |
| a gathered full-C_in copy of the core's pixel band (row all-gather target) | **eliminated** | The window cache *is* the gather target: each slot is assembled from the slices directly, so only the m-block's window (not the whole band × C_in, 1.26 MB on conv-028) is ever resident. |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_window_cache` (R1 only; page = one slot of `tap_stride·e_act` B) | `cache_rows·cache_cols` = `((block_h_out−1)s_h + (kH−1)d_h + 1) · ((block_w_out−1)s_w + (kW−1)d_w + 1)` | the full capacity: every slot is read by some tap of the m-block | `{n: spans → 1 image, h_out: spans → affine((block_h_out−1)s_h+(kH−1)d_h+1), w_out: spans → affine((block_w_out−1)s_w+(kW−1)d_w+1), c_out: streams (reused across n-blocks), band: spans → 1 band's slice, tap: spans (the window covers all taps), c_in: spans → tap_stride}` | act dtype (raw RM bytes, never through DEST) | reader | reader | per (m_block, band) | none: read concurrently with all panel gathers and weight streaming. Depth 1 (lamp L5 measures 2). |
| `cb_window_staging` (R1 only; implementer addition; page = `in_page_bytes` = aligned DRAM stick) | `window_staging_depth · window_staging_px` = `2 · B · run`, `run = clamp(16 KiB / (in_page_bytes·B), 1, 8)`, B = DRAM banks | one half (one window-row segment of `window_staging_px` sticks) per bank-run batch; the other half drains | `{n: streams, h_out: streams (one window row at a time), w_out: streams (segment of window_staging_px sticks), c_out: streams, band: streams, tap: streams, c_in: spans → full stick}` | act dtype (raw RM bytes) | reader | reader | per window-row segment | none: live only during `fill_window_block`, but that fill overlaps the window itself (its destination) and the panel ring (previous unit's panels still draining). Added because ablation showed the per-stick 128 B DRAM reads bound the fill (DRAM small-read efficiency, not issue rate): pages p, p+B, … are contiguous in one bank, so a segment is fetched as B bank-run reads and placed into slots by local copies. |
| `cb_input_shard` (HEIGHT / BLOCK / WIDTH sharded input only; Refinements 1, 4 — HEIGHT is the one-slice instance: the shard is whole pixel rows × all channels) | the core's whole shard (`ttnn.cb_descriptor_from_sharded_tensor`, globally allocated over the input buffer) | 0 B of CB budget: zero-copy over the input tensor's own L1 | `{n, h_out, w_out: the shard's pixel rows, c_in: one channel slice of shard_ch}` | act dtype (raw RM shard pages) | — (the input tensor) | reader: own-slice source of the window fill | whole program | none needed: it is not an allocation |
| `cb_input_tiles` (TILE input only, R12; page = `T_in` = tile of the input dtype) | `input_tiles_depth · in_ct_block` (depth 2) | `in_ct_block` (one window row × 32 columns × the band's channel tiles) | `{n: streams, h_out: streams (one window row), w_out: streams (32 image columns), c_out: streams, band: spans → in_ct_block tiles, tap: streams, c_in: spans → band}` | input dtype (bf16 / fp32 / bf8_b / bf4_b tiles, raw) | reader | compute (untilize) | per tile-block | none: concurrent with the window (its eventual destination) and the untilize output; 2× lets the reader fetch block k+1 while compute untilizes k. |
| `cb_input_rows` (TILE input only, R12; page = `T_act`) | `input_rows_depth · in_ct_block` (depth 2) | `in_ct_block` pages = 32 pixel rows of `in_ct_block·32·e_act` B | same as `cb_input_tiles` | window format (bf16 for block-float input, else the input dtype): pack_untilize output | compute | reader (places pixels into window slots) | per tile-block | none: concurrent with `cb_input_tiles` and the window; 2× lets compute untilize ahead of the placement. |
| `cb_fill_constants` (one page of `tap_stride·e_act + has_bias·k_block_chunk_tiles·T_act` B; verifier-corrected: the code allocates exactly the zero row + ones-panel bytes, not whole tiles) | 1 page = `tap_stride·e_act + has_bias·k_block_chunk_tiles·T_act` B | the full capacity (zero row + ones-panel), constant | `{n: streams, h_out: streams, w_out: streams, c_out: streams, band: streams, tap: streams, c_in: spans → zero row tap_stride, ones-panel k_block_chunk_tiles}` | act dtype (written by RISC/NoC, never through DEST) | reader | reader | whole program | none: constant source read throughout. Could share with nothing, since every other buffer is live concurrently. |
| `cb_im2col_rows` (page = `T_act`) | `im2col_rows_depth · block_m_tiles · block_k_tiles` | `block_m_tiles·block_k_tiles` (one K-block) while compute tilizes; capacity is 2×. The reader reserves, barriers and pushes one whole K-block at a time (verifier change); compute still pops per panel inside the tilize helper | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: streams (re-gathered per n-block), band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | act dtype (RM, before DEST) | reader | compute | per K-block | No sharing. The 2× over the live set is double buffering (gather k+1 overlaps tilize k), an explicit pipelining decision. |
| `cb_im2col_tiles` (page = `T_act`) | `block_m_tiles · block_k_tiles` | `block_m_tiles·block_k_tiles` (tilize fills the whole K-block before the matmul starts) | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: streams, band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | act dtype. The tilize output is an unpack source for the matmul, not a DEST spill; fp32 act is kept as Float32 tiles, which the unpacker reads as tf32. | compute | compute | per K-block | none: concurrent with partials (live across K) and with `cb_im2col_rows` (next K-block being gathered) |
| `cb_weight_tiles` (page = `T_w`) | `weight_depth · block_k_tiles · block_n_tiles` | `block_k_tiles·block_n_tiles`; capacity `weight_depth`× (2 per-core reads; 2 or 3 solved for multicast plans) | `{n: streams, h_out: streams, w_out: streams, c_out: spans → block_n_tiles, band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | weight dtype (bias tile-row shares it, since prepare_conv2d_bias emits `weight_dtype`) | reader | compute | per K-block | No sharing. 2× is double buffering (DRAM fetch k+1 overlaps the matmul k, and the next unit's first block lands during the window fill). Under the R4 weight multicast, step `s` lands in slot `s mod weight_depth` on every core; that is what keeps the multicast landing address identical across cores. Refinement 5: for multicast plans `weight_depth` ∈ {2, 3} is part of the extent solve (`Plan.weight_depth`, `WEIGHT_MCAST_DEPTHS`). The third slot gives the injector's DRAM read plus multicast of step s+1 two compute steps to land instead of one (conv-002: bm=2 plan 740 → 695 µs). It is priced in the same `_l1_total`, so it only appears where it fits next to the other CBs. |
| `cb_matmul_partials` (page = `T_p`) | `block_m_tiles · block_n_tiles` | `block_m_tiles·block_n_tiles` (the whole output block is live across all K-blocks; with `PACKER_L1_ACC=1` (Refinement 3) the K-blocks accumulate in place in it, packer L1 accumulation in the partials format, no reload) | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: spans → block_n_tiles, band: spans → 1, tap: streams (accumulated), c_in: streams (accumulated)}` | Float32 when `fp32_dest_acc_en`, else Float16_b. It follows the DEST width, never the input dtype; a wider page under 16-bit DEST would be audit-2 waste. With fp32 DEST the CB is tagged `UnpackToDestFp32` (verifier fix): its only readers are `copy_tile` (K-block reload, `reblock_and_untilize`), and without the tag every reload truncated the running K-sum to TF32. | compute | compute | per unit | none: concurrent with every input CB; `reblock_and_untilize` reads it while writing `cb_output_rows` (distinct CBs required) |
| `cb_output_rows` (page = `T_out`) | RM out: `output_rows_depth · block_n_tiles`; TILE out: `output_rows_depth · out_subblock_h · block_n_tiles` | RM: `block_n_tiles` (one tile-row, `reblock_untilize_helpers.inl:68`); TILE: one TileRowMajor row group of `out_subblock_h` tile-rows (the writer pops per tile-row); capacity 2× | `{n: streams, h_out: streams (one tile-row at a time), w_out: streams, c_out: spans → block_n_tiles, band: spans → 1, tap: streams, c_in: streams}` | output dtype (the packer converts from DEST) | compute | writer | per tile-row | No sharing. 2× is double buffering (writer DRAM writes overlap the next tile-row's untilize). Refinement 6: on pointwise direct geometries (`_pointwise_direct`) the RM unit is one **write batch** of `out_write_batch` tile-rows (largest divisor of `block_m_tiles` ≤ `OUTPUT_WRITE_BATCH` = 4), so capacity is `output_rows_depth · out_write_batch · block_n_tiles`. The writer waits / flushes / pops once per batch, and a batch never straddles the CB end because it divides `block_m_tiles`. Measured on conv-005: batch 4 → 1067 µs, batch 1 → 1098 µs. |

## Symbol table (every non-block parameter in a capacity expression)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `kH, kW, s_h, s_w, d_h, d_w` | Any. They enter only through `cache_rows`/`cache_cols`. | R1 predicate `r1_min_footprint_fits()` evaluates the total below at minimum extents; when it fails, R2 is selected and no window exists |
| `tap_stride` (`tap_tiles`) | `align_up(max lead + band_cin, 32)`, unbounded in C_in, but it enters only the window (R1-gated) and `cb_fill_constants` (`tap_stride·e_act` B zero row, ≈ C_in·e_act) | Window: the R1 predicate. Fill row: bounded by C_in/1024 tiles (4 pages at C_in = 4096). The extent solve includes it, and K-block chunking (`k_block_chunk_tiles ≤ block_k_tiles`) keeps every other CB independent of C_in. |
| `has_bias` | {0, 1} | — |
| depths `im2col_rows_depth`, `weight_depth`, `output_rows_depth` | 2 each (Phase 0 constants); `weight_depth` solved over {2, 3} for multicast plans (Refinement 5) | host constants / `Plan.weight_depth` |
| `T_act, T_w, T_p, T_out` | ≤ 4096 B (fp32 tile) | dtype set |
| `l1_budget_bytes` | the device's allocatable L1 per core | device query |
| `N, H, W, H_out, W_out, C_in, C_out, G` | **unbounded, and appear in no capacity expression** | — (only in trip counts and the unit count) |

## Total per-core footprint

```
L1 = R1 · cache_rows(block_h_out)·cache_cols(block_w_out)·tap_stride·e_act          # scales with h_out, w_out extents (product of affine) and C_in
   + R1 · interleaved · 2·window_staging_px·in_page_bytes                               # bank-run staging (≤ 2·max(16 KiB, B·in_page_bytes)); absent on sharded input
   + tap_stride·e_act + has_bias·k_block_chunk_tiles·T_act                            # zero row + ones-panel
   + (im2col_rows_depth + 1)·block_m_tiles·block_k_tiles·T_act                        # scales with block_m × block_k
   + weight_depth·block_k_tiles·block_n_tiles·T_w                                     # scales with block_k × block_n
   + block_m_tiles·block_n_tiles·T_p                                                  # scales with block_m × block_n
   + output_rows_depth·block_n_tiles·T_out                                            # scales with block_n
   ≤ l1_budget_bytes
```

Single source of truth: every term above is one entry of `_cb_layout()` in `conv2d_nhwc_program_descriptor.py`; the extent solve's `_l1_total()` is the sum over it and the program descriptor allocates the CBs from the same dict (asserted equal to `plan.l1_bytes`).

The extent solve (`op_design.md` §Extent selection) is a bounded search over this expression. **Implemented deviation:** instead of the strict shrink order (`block_k_tiles` → `block_n_tiles` → `block_m_tiles`), the solve enumerates the L1-feasible `(block_m, block_n, block_k)` combinations and keeps the one with the smallest modelled per-core time, max(compute = matmul + tilize + spill/reload + untilize, chip DRAM time of the per-m-block weight re-read). Measured reason: the shrink order collapsed `block_n_tiles` to 1 on wide-N shapes (A re-gathered/re-tilized per N tile, 1-wide subblocks), 5× off the roofline on conv-003. The occupancy step (`block_m ≤ m_share`) and the R1→R2 fallback are unchanged. It runs only after the inventory above is minimal.

Worked example, conv-001 (bf16, fp32 DEST, `tap_stride = 256`, `N_band_tiles = 8`). At `block_m_tiles = 16` (`block_h_out = 16`, `block_w_out = 32`), `block_n_tiles = 4`, `block_k_tiles = 4`:

| Term | Size |
|------|------|
| window | 18·34·512 B = 313 KB |
| fill | 4 KB |
| im2col rows + tiles | 3·16·4·2 KB = 384 KB |
| weights | 2·4·4·2 KB = 64 KB |
| partials | 16·4·4 KB = 256 KB |
| output rows | 2·4·2 KB = 16 KB |
| **total** | **≈ 1.04 MB** |

# Data-movement budget (chosen split: pixels × bands × n-blocks across cores, per-core weight reads)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| activation (BLOCK / WIDTH sharded, Refinement 1) | 0 DRAM crossings | The activation lives in L1 shards. | Each window slot pulls its band channels from the `num_slices` shard-grid cores holding them: own slice local, the rest remote L1 reads. That is ≈ `halo · M · C_in · e · (1 − 1/num_slices)` bytes over the NoC, the same bytes a row multicast would deliver, pulled instead of pushed. |
| activation (interleaved) | R1: `halo = Σ_blocks cache_rows·cache_cols / (H·W)` (≈1.1–1.3 for 3×3 s1 at Phase 0 extents), × the number of cores sharing an m-block under R10 (1 when M fills the grid). R2 non-overlap: 1 (only the needed sticks). R2 fallback: `kH·kW/(s_h·s_w)`. | The window is resident per m-block and reused across all taps and the core's n-blocks. The halo is re-read per block (rolling window R5 deferred). | none (local L1 copies only) |
| activation (HEIGHT_SHARDED, Refinement 4) | 0 DRAM crossings | The activation lives in L1 pixel-row shards (all channels per core). | Each window slot is one read of the whole band from the shard holding that pixel: local when it is the core's own shard (via `cb_input_shard`), else a remote L1 read. The flat unit split is not shard-aligned (the solve picks ~5×32-pixel column-strip m-blocks for the lowest halo), so most of the `halo · M · C_in · e` window bytes are remote L1 reads; measured cost of the entire sharded fill ≤ 5–10% of device time on conv-002 / 006. Padding modes add ≤ `(pt+pb)·W + (pl+pr)·H` mapped-pixel reads per image. |
| activation (TILE layout, Refinement 2 / R12) | Interleaved: R1 halo factor as above, but in whole input tiles: each in-image window row fetches the 32-column tile-rows it overlaps (`ceil` to 32 columns at both window edges) × `in_ct_block` channel tiles. Sharded: 0 DRAM crossings, own tiles local, others remote L1 tile reads. Always R1 (pixels exist only after the untilize). | Tiles cannot be sliced per pixel stick over the NoC (block-float bytes have no stick form), so the unit of transfer is a tile-block; the window is then filled from its untilized rows. | sharded: ≈ halo · tiles · (1 − 1/num_slices) remote tile reads |
| activation (pointwise bank-run gather, Refinement 6) | 1 crossing, the minimum: each pixel page is read once. On 1×1 / stride-1 / unpadded RM interleaved shapes the m-block's rows are ordered bank-major, so the block's pages in one DRAM bank form one contiguous run. The run is issued in `BANK_RUN_PIECE_BYTES` (8 KB) pieces, round-robin over the banks. Output: 1 crossing, one write per bank group per write batch. | Pages `p, p+B, …` are contiguous in one bank, and the matmul rows are independent, so the permutation costs nothing in compute. | none |
| weight (resident, Refinement 6) | When every unit streams the identical K-block sequence (one band, one n-block, no multicast) and `weight_depth % num_k_blocks == 0`, slot `s mod weight_depth` always holds K-block `s mod num_k_blocks`. Each core then reads every block once (`weight_depth` blocks per core) instead of once per unit. conv-005: 64 MB → 14 MB of weight reads. | compute never writes `cb_weight_tiles`, so the slots keep their contents. | none |
| weight (R4 weight multicast, Refinement 3) | When the plan is weight-dominated (per-unit re-read bytes > activation + output bytes, `_weight_dominated`) and the multicast applies (one band, one n-block, every grid core holds a unit), the mcast-aware solve's plan reads each weight K-block from DRAM **once per lockstep step**: `mcast_units · num_k_blocks` K-blocks ≈ `mcast_units` × the band (conv-001: 19 × 1.18 MB ≈ 22 MB instead of ≈ 377 MB). | One injector core reads the K-block into its `cb_weight_tiles` slot and multicasts it to the same slot on all cores (pre-handshake ack per receiver). | Every core receives `mcast_units × W_band` bytes over the NoC (conv-001 ≈ 22 MB per core). That per-core NoC ingress, not DRAM, is now the weight term. Refinement 5: one injector (now the grid's first core) delivers a K-block step in ≈ 3.2 µs + bytes / 30 GB/s, measured with the matmul stubbed. The solve prices each lockstep step as max(compute, delivery) and adds the output drain of the last unit, which picks smaller m-blocks where the tail dominates (conv-002: bm 5 → 2, 2.36 MB × 5 units ≈ 11.8 MB per core). |
| weight (per-core reads, every other plan) | `num_m_blocks` (each m-block's units read the band's full `K_band × N_band` once across its n-blocks). With the cost-model solve this is typically 450–900 m-blocks on the 1024-wide FLUX shapes (e.g. conv-003: 864 units ≈ 127 MB of weight reads), so it remains the largest DRAM term until R4. | The weight is reuse-shared across pixels and re-fetched per m-block (stepping stone). A larger `block_m` lowers it, which is why the solve shrinks `block_m` last. | none |
| bias | `num_m_blocks` (one tile-row per unit) | same as the weight | none |
| output | 1 | written once per valid pixel × channel slice | none |

Totals per tier (conv-001 at the extents above, ~130 cores):

| Tier | Total |
|------|-------|
| DRAM | activation ≈ 1.2·67.6 MB ≈ 81 MB; weights ≈ 256 m-blocks·1.18 MB ≈ 302 MB; output 67.1 MB; **≈ 450 MB** |
| Cross-core | 0 |
| Core-local L1 | im2col panel copies ≈ 9·A·num_n_blocks ≈ 1.2 GB, spread over all cores, plus tilize reads of the same bytes |

> Cheapest-traffic split considered: **pixels across cores + weight read-once-and-multicast (R4)**.
> Delta: DRAM −(num_m_blocks − 1)·W per band (conv-001: ≈ −301 MB, from ≈450 MB to ≈150 MB). Cross-core: +W·(cores − 1) multicast bytes (≈153 MB of NoC payload) and one semaphore round per K-block.
> Implemented: pixels × bands × n-blocks with per-core weight reads (R1/R2).
> Deferred because R4 is the bounded successor layered onto this exact structure. Every core already walks the band's K-blocks in one fixed `(tap, chunk)` order through a separate double-buffered weight CB, so the injector/receiver protocol replaces only the weight-read half of the reader and leaves the gather, compute and writer untouched (blocking-model §5 stepping stone). It is recorded as regime row R4 in `op_design.md`.
