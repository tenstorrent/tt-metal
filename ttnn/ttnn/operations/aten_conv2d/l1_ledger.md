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
| a TILE-input staging of the whole window's tiles (Refinement 2, R12) | **reinstated for the input tiles only (Refinement 7)** | Refinement 2 streamed one tile-block at a time (two resident per side). Refinement 7 measured that per-block reader ↔ compute round trip as the fill's bound, so `cb_input_tiles` now holds up to a whole fill (≤ 256 KiB), so all reads are issued ahead. The untilized rows still stream two batches at a time. |
| window / im2col ring / fill rings for pointwise TILE input (Refinement 7) | **eliminated** (regime "tiles") | With 1×1 / stride 1 / no padding / W and C_in 32-aligned, each output tile-row's A tiles are input tiles: the reader copies them into `cb_im2col_tiles`, so no RM form exists. |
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
| `cb_input_tiles` (TILE input only, R12; page = `T_in` = tile of the input dtype) | `fill_tiles_ring · in_ct_block`, `fill_tiles_ring = max(fill_batch, min(cache_rows · (⌈(cache_cols−1)/32⌉ + 1), 256 KiB / (in_ct_block·T_in)))` (Refinement 7: up to a whole fill; was 2 blocks) | up to one whole fill (every tile-block of the m-block's window) | `{n: streams, h_out: spans → the window's rows, w_out: spans → the window's input tile-columns, c_out: streams, band: spans → in_ct_block tiles, tap: streams, c_in: spans → band}` | input dtype (bf16 / fp32 / bf8_b / bf4_b tiles, raw) | reader | compute (untilize) | per fill | none: concurrent with the window (its eventual destination) and the untilize output. Refinement 7: the reader hands blocks over `fill_batch = max(1, FILL_BATCH_TILES / in_ct_block)` at a time (one barrier per batch) and the ring holds a whole fill, so every read of the next unit's fill is issued while compute still runs this unit's matmul (conv-009: 2-block ring 187 µs, batched 149, whole-fill ring 137). |
| `cb_input_rows` (TILE input only, R12; page = `T_act`) | `fill_rows_ring · in_ct_block`, `fill_rows_ring = FILL_RING_BATCHES (2) · fill_batch` | one batch of `fill_batch` blocks (32 pixel rows of `in_ct_block·32·e_act` B each) | same as `cb_input_tiles` | window format (bf16 for block-float input, else the input dtype): pack_untilize output | compute | reader (places pixels into window slots) | per batch | none: concurrent with `cb_input_tiles` and the window; 2 batches let compute untilize batch b while the reader places b−1. Only the tiles ring needs to cover the whole fill (its reads are the latency to hide). |
| `cb_fill_constants` (one page of `tap_stride·e_act + has_bias·k_block_chunk_tiles·T_act` B; verifier-corrected: the code allocates exactly the zero row + ones-panel bytes, not whole tiles) | 1 page = `tap_stride·e_act + has_bias·k_block_chunk_tiles·T_act` B | the full capacity (zero row + ones-panel), constant | `{n: streams, h_out: streams, w_out: streams, c_out: streams, band: streams, tap: streams, c_in: spans → zero row tap_stride, ones-panel k_block_chunk_tiles}` | act dtype (written by RISC/NoC, never through DEST) | reader | reader | whole program | none: constant source read throughout. Could share with nothing, since every other buffer is live concurrently. |
| `cb_im2col_rows` (page = `T_act`) | `im2col_rows_depth · block_m_tiles · block_k_tiles` | `block_m_tiles·block_k_tiles` (one K-block) while compute tilizes; capacity is 2×. The reader reserves, barriers and pushes one whole K-block at a time (verifier change); compute still pops per panel inside the tilize helper | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: streams (re-gathered per n-block), band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | act dtype (RM, before DEST) | reader | compute | per K-block | No sharing. The 2× over the live set is double buffering (gather k+1 overlaps tilize k), an explicit pipelining decision. |
| `cb_im2col_tiles` (page = `T_act`) | `block_m_tiles · block_k_tiles` | `block_m_tiles·block_k_tiles` (tilize fills the whole K-block before the matmul starts) | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: streams, band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | act dtype. The tilize output is an unpack source for the matmul, not a DEST spill; fp32 act is kept as Float32 tiles, which the unpacker reads as tf32. | compute | compute | per K-block | none: concurrent with partials (live across K) and with `cb_im2col_rows` (next K-block being gathered) |
| `cb_weight_tiles` (page = `T_w`) | `weight_depth · block_k_tiles · block_n_tiles` | `block_k_tiles·block_n_tiles`; capacity `weight_depth`× (2 per-core reads; 2 or 3 solved for multicast plans) | `{n: streams, h_out: streams, w_out: streams, c_out: spans → block_n_tiles, band: spans → 1, tap: spans → k_block_taps, c_in: spans → k_block_chunk_tiles}` | weight dtype (bias tile-row shares it, since prepare_conv2d_bias emits `weight_dtype`) | reader | compute | per K-block | No sharing. 2× is double buffering (DRAM fetch k+1 overlaps the matmul k, and the next unit's first block lands during the window fill). Under the R4 weight multicast, step `s` lands in slot `s mod weight_depth` on every core; that is what keeps the multicast landing address identical across cores. Refinement 5: for multicast plans `weight_depth` ∈ {2, 3} is part of the extent solve (`Plan.weight_depth`, `WEIGHT_MCAST_DEPTHS`). The third slot gives the injector's DRAM read plus multicast of step s+1 two compute steps to land instead of one (conv-002: bm=2 plan 740 → 695 µs). It is priced in the same `_l1_total`, so it only appears where it fits next to the other CBs. |
| `cb_im2col_tiles` in regime "tiles" (Refinement 7 tile-direct; page = `T_in`) | `im2col_rows_depth · block_m_tiles · block_k_tiles` (2 K-blocks) | one K-block of A tiles | as `cb_im2col_tiles` (tap = 1) | input dtype (the input tiles themselves) | **reader** (in this regime only; compute never packs into it) | compute (matmul) | per K-block | Replaces `cb_im2col_rows` + `cb_im2col_tiles` + window + fill rings for pointwise TILE-input convs: the input tiles already are the A tiles, so none of those buffers exists. 2× is double buffering (the read of K-block k+1 overlaps matmul k). |
| `cb_matmul_partials` (page = `T_p`) | `block_m_tiles · block_n_tiles` | `block_m_tiles·block_n_tiles` (the whole output block is live across all K-blocks; with `PACKER_L1_ACC=1` (Refinement 3) the K-blocks accumulate in place in it, packer L1 accumulation in the partials format, no reload) | `{n: spans → 1, h_out: spans → via block_m_tiles, w_out: spans → via block_m_tiles, c_out: spans → block_n_tiles, band: spans → 1, tap: streams (accumulated), c_in: streams (accumulated)}` | Float32 when `fp32_dest_acc_en`, else Float16_b. It follows the DEST width, never the input dtype; a wider page under 16-bit DEST would be audit-2 waste. With fp32 DEST the CB is tagged `UnpackToDestFp32` (verifier fix): its only readers are `copy_tile` (K-block reload, `reblock_and_untilize`), and without the tag every reload truncated the running K-sum to TF32. | compute | compute | per unit | none: concurrent with every input CB; `reblock_and_untilize` reads it while writing `cb_output_rows` (distinct CBs required) |
| `cb_output_rows` (page = `T_out`) | RM out: `output_rows_depth · block_n_tiles`; TILE out: `output_rows_depth · out_subblock_h · block_n_tiles` | RM: `block_n_tiles` (one tile-row, `reblock_untilize_helpers.inl:68`); TILE: one TileRowMajor row group of `out_subblock_h` tile-rows (the writer pops per tile-row); capacity 2× | `{n: streams, h_out: streams (one tile-row at a time), w_out: streams, c_out: spans → block_n_tiles, band: spans → 1, tap: streams, c_in: streams}` | output dtype (the packer converts from DEST) | compute | writer | per tile-row | No sharing. 2× is double buffering (writer DRAM writes overlap the next tile-row's untilize). Refinement 6: on pointwise direct geometries (`_pointwise_direct`) the RM unit is one **write batch** of `out_write_batch` tile-rows (largest divisor of `block_m_tiles` ≤ `OUTPUT_WRITE_BATCH` = 4), so capacity is `output_rows_depth · out_write_batch · block_n_tiles`. The writer waits / flushes / pops once per batch, and a batch never straddles the CB end because it divides `block_m_tiles`. Measured on conv-005: batch 4 → 1067 µs, batch 1 → 1098 µs. |

### aten_conv2d NCHW entry (Refinement 1) — CBs added in the core's `nchw` mode

| CB | Capacity | Live set | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|----------|----------|-------------|----------|----------|----------|-----------------------|
| `cb_phase_scratch` (raw L1) | 64 B (`NCHW_POLL_BYTES`; Refinement 5, was `2·32·T_in + 64` B) | the reader's (+0) and the writer's (+32) grid-barrier poll words | raw | reader / writer | themselves | whole program | none (two private words). The staged / gathered half-tiles it held are gone: the reorganization moved into compute (rows below) |
| `cb_phase_in` | `NCHW_IN_PAGES` = 32 tiles | phase A: one unit's 32 channel slices, a page per channel (slice at the page start; channels past C zeroed); phase C: one unit's `16·k` output-row scratch tiles (zero tiles past H_out, pixels past W_out zeroed) | input dtype | reader | compute | phases A and C | one CB for both phases (same producer / consumer pair). 64 pages (a second unit in flight) measured flat on vae_conv_out and pushed L1-tight plans onto worse plans (unet_l0 849 → 979 µs trace) |
| `cb_phase_rm` (new, Refinement 5) | `NCHW_RM_PAGES` = 32 tiles | one unit's 32-tile-wide row-major block: phase A `untilize<32>` of the channel tiles (page h = channel × pixel block of image row h); phase C the transposed scratch tiles pack-untilized as column blocks (page o = output channel o's rows) | input dtype (row-major bytes) | compute (pack) | compute (unpack: `tilize<1>`) | per unit | none: the tilize reads a whole 32-row block, so the block must be resident while it is read (sequential helpers in one thread) |
| `cb_phase_g` (new, Refinement 5) | `NCHW_G_TILES` = 8 tiles | phase A: up to 8 channel × pixel tiles between `tilize<1>` and `transpose_tile` | input dtype | compute (pack) | compute (unpack) | per batch of 8 image rows | none (8 pages: the tilize / transpose batches alternate in one thread) |
| `cb_phase_tok_c`, `cb_phase_tok_w` (new, Refinement 5) | 8 × 16 B each | the index of each conversion unit the reader took from the phase's counter semaphore (`NCHW_UNIT_END` ends the phase) | uint32 | reader | compute (`read_tile_value`, mailbox to MATH / PACK) / writer | phases A and C | none: a CB has one consumer, so compute and the writer get a token stream each |
| `cb_phase_out` | 32 tiles | phase A: a unit's NHWC scratch tiles; phase C: its `nc` NCHW output tiles (whole tiles, the writer writes the unit's `k` half-tiles of each) | input dtype | compute | writer | phases A and C | as `cb_phase_in`. The writer pops per `NCHW_OUT_GROUP` (32 = per unit; 8 measured flat) |
| `cb_output_rows` | unchanged | — | — | — | — | — | unchanged (the core's TILE output, written to `ys`) |
| `cb_fill_constants` tail | `+ ceil(C_out/32)·128 + num_bands·N_band_tiles·32·e` B with a bias | the caller's bias row 0 staged + the per-call clean bias rows | bias dtype | reader | reader | whole program | part of the reader's private constants page |

The window's pitch in this mode is exact (`_nchw_spill`), and `_cb_layout`'s nchw branch is the final layout (no
`cb_im2col_rows`, one-page untilize token), so the extent solve budgets exactly what the program allocates.

**Perf 1 — the phase CBs share `cb_weight_tiles`' allocation (`PHASE_ALIAS`, `_alias_phase`, `kernels/l1_alias.hpp`).**
`cb_phase_in`, `cb_phase_out`, `cb_phase_rm`, `cb_phase_g` (in that order, greedily while they fit the weight CB's
bytes) are extra indices of the weight CB descriptor and cost no L1 of their own (~208 KB in bfloat16, 2× in float32);
each RISC re-points them at kernel start to their ring sizes above at an offset inside the weight CB. Live sets never
overlap: the phase CBs are live in phases A / C only, the weight CB in phase B only — the reader writes the weight CB
only after the writer's A → B grid-barrier token, and phase C's first phase-CB write follows the B → C barrier.
New CB `cb_phase_go` (index 21, 16 B, writer → reader, one token per call) carries that fence. The extent solve
budgets the aliased layout, so the freed bytes go to phase B's blocks (unet_l1_3x3, unet_l0_3x3, cat2560, cat960,
float32 unet_l2 re-solved; the focus unet_l2_3x3 keeps its plan with ~230 KB headroom).

**Data-movement budget (NCHW entry):** x 1 read (phase A) + xs 1 write + the core's window reads of xs (its halo
factor) + ys 1 write (the core) + ys 1 read + out 1 write (phase C): the activation and the output each cross DRAM
twice more than on the core's NHWC entry. Weights as the core (prepared once per weight by its own program).
Refinement 5: every conversion transfer is a whole half-tile / tile (no 32 B local copies remain), and the window
fill reads of xs are pixel-granular in columns: an edge tile-column reads only the face rows of its in-window pixels
(a 3×3 block's 1-pixel halo: 2 × 32 B per channel tile instead of 2 KB), so the xs read factor is the R1 halo factor
`(bh + 2)/bh × (bw + 2)/bw` (bw = 32: 1.06 in columns, was 3.0 for a 32-wide interior block). Measured (ablation,
vae_conv_out phase A): reads alone 268 MB in ~1.2 ms (~225 GB/s, every unit's 32 reads on one bank), writes alone
~0.8 ms, both ~1.7 ms (~315 GB/s): the conversion phases are DRAM-bound, so the remaining lever is fewer crossings
(the round trips through xs / ys), not faster conversion.

### aten_conv2d Refinement 2 — n-grouped weight multicast plans (regime R13): their L1 profile

A grouped plan (`Plan.n_grouped`) is solved and allocated with its own `Formats` (`_plan_formats`: `Plan.nchw_k`,
`Plan.fill_ring_cap`); every other plan keeps the rows above unchanged.

| CB | Capacity on a grouped plan | Why (inventory before solve) | Shares with / why not |
|----|----------------------------|------------------------------|-----------------------|
| `cb_phase_scratch` | 64 B since Refinement 5 (was `2·32·k·T_in/2 + 64` B at the plan's exact `k`); the phase CBs no longer depend on `k` (`Plan.nchw_k` only feeds the descriptor's `nchw_k_in / nchw_k_out` assertion) | — | as above |
| `cb_input_tiles` | one fill batch (`NGROUP_FILL_RING_MAX_BYTES = 0` → `fill_batch` blocks; one `in_ct_block`-tile block for C ≥ 512) instead of ≤ 256 KB | one unit per core (or few): the fill happens once per unit and the K-block × weight depth decides the step count, so the L1 goes there (cat1920: the freed 120 KB fits bm 3 / bn 8 / 5 groups at one unit per core) | none (concurrent with the window during a fill) |
| `cb_window_stage` (new; 2 pages × 16 B; only with `uiw_progressive`) | 2 token pages | progressive first fill: pack pushes one page after untilizing a stage's window rows, unpack waits / pops it before tilizing that stage — the pack → unpack fence for rows packed after the reader's window push | none: a compute-internal token (single producer / consumer: compute) |

**Data-movement budget (grouped plans).** Weights: each band's injector reads n-block g's K-blocks once per lockstep
step, so `upc · W` in total (L2 / cat1920: 1 · 29.5 / 44 MB; cat2560: 3 · 59 MB) instead of `num_m_blocks · W`
(1.9 GB on L2 at the Phase 0 plan). Cross-core: every core receives its band's n-block stream (`upc · W / nnb` bytes)
over the NoC. Activation: each band fills its own windows, `nnb ×` the R1 halo factor (L2: 5 · 5/3 · 5.2 MB ≈ 44 MB;
cat2560: 10 · 2 · 10.5 MB ≈ 210 MB over three rounds — now that cell's largest DRAM term). The cheapest-traffic
alternative for that term is a second multicast (each m-block's window read once and sent down the column of cores
that share it); not built (see op_design.md R13 "next levers").

### aten_conv2d Refinement 4 — exact float32 (the SFPU matmul, `TT_CONV2D_FP32_SFPU=1`) and the lean-profile fallbacks

Default float32 (and every bfloat16 plan) keeps the rows above: same CBs, same formats (float32 pages through the
matrix unit). With the exact-float32 knob the plan is solved and allocated with `Formats.sfpu` (`_cb_layout`'s NCHW
branch, the same function the solve budgets):

| CB / resource | On the SFPU path | Why (inventory before solve) | Shares with / why not |
|---------------|------------------|------------------------------|-----------------------|
| `cb_im2col_tiles` | **1 page** (was `block_m_tiles·block_k_tiles`) | nothing is tilized: the math RISC reads A straight from the window slots; the page only keeps the CB `compute_kernel_hw_startup` names | — |
| `cb_input_tiles` | one fill batch (`SFPU_FILL_RING_MAX_BYTES = 0`, as the grouped plans) | a unit's matmul runs milliseconds, so the fill never binds; the L1 goes to `block_n` (vae_512_128: `block_n` 1 → 4) | as above |
| `cb_weight_tiles`, `cb_input_tiles`, `cb_phase_in`, `cb_phase_rm`, `cb_phase_g` (the last two since Refinement 5; the phase tilizes take the lossless path) | unchanged sizes, tagged `UnpackToDestFp32` | their only compute consumers are `copy_tile` (weights → DEST for the SFPU), untilize and `transpose_tile` (DEST transpose): float32 moves bit-exact instead of through 19-bit SrcA | — |
| `cb_matmul_partials` | unchanged (`block_m_tiles·block_n_tiles` Float32, `UnpackToDestFp32`); software spill / reload (no packer L1 acc on this path), pages row-oriented between K-blocks | each subblock's C tiles spill after a non-last K-block and reload before the next | as above |
| DEST | full sync (`dst_full_sync_en`): 8 float32 tiles = `q` C tiles + `q` weight tiles, `q ≤ SFPU_MAX_Q = 4` | a splat feeds `q` SFPMADs (the binding cost is the math RISC's issue) | — |

Fallbacks (every plan that solved before is unchanged; they run only when nothing fits): `_solve` retries with a
one-output-row window (`(1, min(W_out, 32))`: the smallest window for narrow images), and `select_plan` retries a
TILE-input plan with the lean profile (one-batch `cb_input_tiles`). If even those do not fit (float32 at C_in = 2560
with a 3×3 kernel: the 3-row window alone is ~1 MB), Refinement 7's channel-chunked window solves it (below); only a
call that no chunk fits is a `SupportRefusal` (NotImplementedError), never a crash.

**Data-movement budget (SFPU path).** Per-core weight reads (no R4 multicast: its one-n-block cap left small-M shapes
on a third of the grid, and DRAM is not the bound at ~0.5–1 TMAC/s): weights cross DRAM once per unit (`units ×
K × block_n` tiles; f32_k2880 96 units × 91 × 4 tiles × 4 KB = 140 MB in 1.44 ms, ~100 GB/s, overlapped with the
SFPU), activation and output as the NCHW entry above.

### aten_conv2d Refinement 7 — sparse window rows and channel-chunked windows (fallback plans only)

A dense window holds `(block_h−1)·s_h + (kH−1)·d_h + 1` rows of every channel of the tap slot. At Panoptic-DeepLab's
dilations that overflows L1 for the smallest block (ASPP (1, 2048, 32, 64) d12: 25 rows × 56 columns × 4 KB = 5.6 MB),
so the solve refused. Two inventory changes, tried only when the dense solve returns nothing (`_solve_dilated_fallback`;
every plan that solved before keeps its CBs), both on the NCHW entry's one-band `untilize_into_window` path:

| Buffer | Dense (unchanged elsewhere) | Fallback plan | Why (inventory before solve) |
|--------|-----------------------------|---------------|------------------------------|
| `cb_window_cache` rows | `(bh−1)·s_h + (kH−1)·d_h + 1` | `(bh−1)·s_h + (kH−1)·win_d_h + 1`, `win_d_h = min(d_h, (bh−1)·s_h + 1)` (`Formats.win_sparse`) | the rows between two tap rows' runs are never read by any tap: the window keeps the kH runs of `(bh−1)·s_h + 1` rows (ASPP / res5 one-row blocks: 3 rows instead of 2d + 1). Columns stay dense (at `bw ≥ 32 > d` the kW column runs overlap into one) |
| `cb_window_cache` slot, `cb_fill_constants` zero row | `tap_stride·e_act` | `win_chunk·32·e_act` (`Formats.win_chunk`, a divisor of `tap_tiles`) | K order (chunk, tap): the window holds one channel chunk of every slot and is refilled per chunk, so a slot no longer spans C_in (ASPP: 2048 → 128 channels, 3 × 88 × 256 B = 66 KB, two pages) |
| `cb_input_tiles` / `in_ct_block` | the band's channel tiles | `win_chunk` tiles per fill block | the fill reads only the chunk's tiles (same bytes over the unit as one whole-slot fill) |
| `cb_im2col_tiles`, `cb_weight_tiles`, partials, output | unchanged formulas | unchanged formulas (`block_k = k_block_taps · win_chunk`, several taps of one chunk per K-block) | the freed L1 goes to the blocks: ASPP d12 `bm 2 / bn 4 / bk 36` vs the undilated cell's dense `bm 1 / bn 1 / bk 1` |

No new CB, no new semaphore. `_cb_layout` prices both modes (`_win_slot`, `_cache_extent(..., sparse)`), so the
solve and the descriptor agree as before.

**Data-movement budget (fallback plans).** Activation: sparse rows read each m-block's kH row runs once (a one-row
block reads 3 rows per output row; dense would read 2d + 1); chunking does not change the bytes (each chunk fill reads
its channel tiles once). A chunk-major plan refills every unit (the window ends a unit holding its last chunk), so a
core's consecutive n-blocks of one m-block re-read it: × `num_n_blocks` on non-grouped plans (the solve prices it;
n-grouped plans already re-read per group, and `fill_share` gathers it). Weights / output: as the plan's regime.

## Symbol table (every non-block parameter in a capacity expression)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `kH, kW, s_h, s_w, d_h, d_w` | Any. They enter only through `cache_rows`/`cache_cols`. | R1 predicate `r1_min_footprint_fits()` evaluates the total below at minimum extents; when it fails, R2 is selected and no window exists |
| `tap_stride` (`tap_tiles`) | `align_up(max lead + band_cin, 32)`, unbounded in C_in, but it enters only the window (R1-gated) and `cb_fill_constants` (`tap_stride·e_act` B zero row, ≈ C_in·e_act) | Window: the R1 predicate. Fill row: bounded by C_in/1024 tiles (4 pages at C_in = 4096). The extent solve includes it, and K-block chunking (`k_block_chunk_tiles ≤ block_k_tiles`) keeps every other CB independent of C_in. |
| `has_bias` | {0, 1} | — |
| depths `im2col_rows_depth`, `weight_depth`, `output_rows_depth` | 2 each (Phase 0 constants); `weight_depth` solved over {2, 3} for multicast plans (Refinement 5); Refinement 7: `weight_depth = num_k_blocks` (resident weights) when a non-multicast plan streams one K-block sequence and it fits the budget (`_with_resident_weights`) | host constants / `Plan.weight_depth` |
| `fill_batch`, `fill_tiles_ring`, `fill_rows_ring` (Refinement 7) | `fill_batch = max(1, 16 / in_ct_block)`; `fill_tiles_ring ≤ 256 KiB` of input tiles; `fill_rows_ring = 2·fill_batch` | host `_fill_batch` / `_fill_tiles_ring` / `_fill_rows_ring`, priced in `_cb_layout` |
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
| activation (tile-direct, regime "tiles", Refinement 7) | Interleaved TILE input: 1 crossing per n-block of a unit (each A tile is read once per n-block). Sharded: 0 DRAM crossings; the own shard's tiles are local reads, the rest remote L1 tile reads, coalesced per shard run. | Pointwise TILE input: the input tiles are the A tiles. No halo, no window, no RM detour. | sharded: the tiles of other cores' shards (BLOCK: the channel slices of the other grid columns) |
| weight (resident upgrade + partial-grid multicast, Refinement 7) | (a) `_with_resident_weights`: when a non-multicast plan streams one K-block sequence and `weight_depth = num_k_blocks` fits, each core reads the weight **once** (conv-009: 26 MB → 8.6 MB). (b) `WEIGHT_MCAST_PARTIAL_GRID`: when there are fewer units than grid cores, the multicast receiver set is the cores holding a unit. It requires ≥ 2 receivers and a per-core weight stream ≤ 8 MB, i.e. one injector reads the weight once instead of every core reading all of it (conv-015: 64 × 627 KB ≈ 40 MB → 0.6 MB; 144 → 45 µs). A resident weight ≤ 64 KB never takes the multicast. | (a) compute never writes `cb_weight_tiles`. (b) The receiver set is at most two row-major rectangles; the mcast helper supports up to 3. | (b) each receiver gets the weight stream over the NoC once per unit |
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
