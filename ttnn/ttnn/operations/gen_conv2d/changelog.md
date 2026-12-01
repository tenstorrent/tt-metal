# Changelog: gen_conv2d

## Phase 0 — Core Implementation
- **Date**: 2026-11-26
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). One `generic_op` dispatch per call:
  - on-device sliding-window gather (R1 window cache with bank-run DRAM staging; R2 direct gather);
  - tilize, as the matmul's `PreKBlockFn`;
  - K-blocked `matmul_block`, with bias folded in as one extra K-block;
  - `reblock_and_untilize` into row-major output.

  Work is split over the full grid as flat `(m_block, band, n_block)` units. The host extent solve is a cost model over the L1-feasible `(block_m, block_n, block_k)`.
- **SUPPORTED at Phase 0**:
  - dtype / weight_dtype / output_dtype = [float32, bfloat16]; layout / output_layout = [ROW_MAJOR]; memory_layout = [INTERLEAVED (DRAM)]
  - fp32_dest_acc_en = [True, False]; bias_mode = [with_bias, no_bias]; padding_mode = [zeros]; activation = [none]
  - every value of channel_alignment / kernel_mode / stride_mode / groups_mode / dilation_mode
  - EXCLUSION: float32 + fp32_dest_acc_en=False
- **Accuracy achieved**: measured on 4 shapes × 3 configs by `test_gen_conv2d_precision_baseline.py`, after the verifier fix.

  | Config | PCC | max_abs_err | rel-RMS | ratio median |
  |--------|-----|-------------|---------|--------------|
  | bf16, fp32 DEST, HiFi4 | ≥ 0.999999 | ≤ 0.51 | 0.0017 | 1.000 |
  | fp32, fp32 DEST, HiFi4 | 1.000000 | ≤ 0.22 | 0.0012 (= stock ttnn.matmul) | 0.999 |
  | bf16, bf16 DEST, HiFi2 | ≥ 0.9998 | ≤ 6.6 | ≤ 0.026 | ≤ 1.017 |

  The bf16-DEST row is identical to stock ttnn.matmul and is a hardware property.
- **Golden suite at Phase 0**: 11 / 11 in-scope cells pass. 36 xfail_expected; 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode (`verifier_report.json`). All 16 numerics regression tests pass.
- **Issues encountered** (verifier fixes):
  1. **Precision bug fixed.** With fp32 DEST, the spilled fp32 partials were reloaded through SrcA, which truncated the running K-sum to TF32 on every K-block. `cb_matmul_partials` is now tagged `UnpackToDestFp32`. fp32 rel-RMS went from 0.003–0.005 to 0.0012, and golden conv-023 from 0.0218 to 0.0011. Cost: 3–19% device time on the many-K-block cells (conv-025 crossed its bar). This is filed as perf Refinement 3, whose lever is packer L1 accumulation.
  2. DRY: CB sizes now come from a single `_cb_layout()`, read by both the extent solve and the CB allocation. Default-literal parameters were removed.
  3. The reader's im2col gather now reserves, barriers and pushes once per K-block instead of once per panel. Device-time effect: noise.
  4. `l1_ledger.md` corrected (`cb_fill_constants` size; partials unpack mode; K-block push granularity).
  5. Open, unreproduced: two sporadic corruptions seen once each by the implementer. A stress probe is kept.
- **Tests added**: test_gen_conv2d.py (acceptance, 54), test_gen_conv2d_debug.py (18), test_gen_conv2d_precision_baseline.py (12, verifier), stress_gen_conv2d_debug.py (manual stress probe).

## Refinement 1 — Channel-sliced shard placements: BLOCK_SHARDED + WIDTH_SHARDED
- **Date**: 2026-11-26
- **What was done**: Added `BLOCK_SHARDED` and `WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`. Both consume the activation from its L1 shards. Reused the R1 window path end to end: tilize, matmul_block, reblock_untilize, weight reads and the writer are unchanged. What changed:
  - **Window fill = row gather (R8 / R9 option A).** On a sharded input the window fill assembles each slot's band channels from the shard-grid channel slices.
    - The own slice is read in place from `cb_input_shard`, built with `ttnn.cb_descriptor_from_sharded_tensor` (zero-copy over the core's shard).
    - Other slices are remote L1 reads through the sharded `TensorAccessor`.
    - Halo pixels at pixel-band (grid-row) boundaries come through the same path. The input is immutable during the op, so there are no semaphores.
  - **Gather is pulled, not multicast.** Each core pulls the slices instead of each core pushing its own slice with a row multicast. Two reasons:
    1. Window halos cross grid rows, which a pure row multicast does not cover.
    2. A push-side full-C_in band buffer (1.26 MB on conv-028) cannot fit L1. Pulling into the window bounds residency by the existing extent solve.

    The NoC bytes are the same either way.
  - **Read order.** Per shard run, the per-slice source base is resolved once and reads step by the page stride. Order is pixel-outer / slice-inner, so consecutive reads hit different source cores. Measured on conv-028's geometry:

    | Read order | BLOCK | WIDTH |
    |---|---|---|
    | per-read accessor walk | 990 µs | 1305 µs |
    | slice-outer stateful reads | 927 µs | 1717 µs (source-core hot spot) |
    | **pixel-outer, hoisted bases** | **933 µs** | **1209 µs** |
    | interleaved DRAM, same shape | 890 µs | — |

  - **Sharded inputs always take R1.** No DRAM staging CB is allocated for them.
  - **Work split.** Units are split flat over the full compute grid. The golden WIDTH shard grids are 4–6 cores, and (num_slices−1)/num_slices of every window is remote anyway, so filling the machine wins over shard-grid locality. With h-fastest m-block order the split still lands roughly band-aligned on the BLOCK rows.
  - **Geometry.** `conv_geometry()` now carries `sharded`. `gather_align` was already `get_l1_alignment()` for sharded inputs, so `prepare_*` follow automatically through the single geometry source.
  - **validate().** Interleaved inputs must be DRAM. Sharded inputs must be L1 with a ROW_MAJOR shard orientation.
- **Accuracy achieved** (HiFi4, fp32 DEST):

  | Shape | Placement | Precision | PCC | rel-RMS |
  |---|---|---|---|---|
  | conv-028 (1,128,128,384)→384, bias | BLOCK | bf16 in, fp32 out | 1.000000 | 0.00031 |
  | conv-042 geometry (d=4), bf16 weights | WIDTH | bf16 | 0.999998 | 0.0017 |
  | 3×3 halo (1,16,32,64), bias | BLOCK | fp32 | 1.000000 | 0.0012 |
  | depthwise (1,10,10,64) | WIDTH | bf16 | 0.999999 | 0.0017 |
- **Golden test progress**:
  - conv2d-028 (BLOCK) now passes.
  - The other BLOCK / WIDTH cells (014–017, 021, 039, 041, 042, 045, 046) stay `xfail_expected` on axes owned by Refinements 2 / 4: bf8 / bf4 weights, TILE layout, relu, padding modes.
  - The golden BLOCK/WIDTH slice: 1 passed, 10 xfailed. test_regression.py: 16/16.
- **Issues encountered**:
  - WIDTH sharding through `auto_shard_config` uses many cores (48 slices of 8 channels for C_in = 384), so the fill does many 16 B reads. On conv-028's shape WIDTH costs 1.36× the interleaved path; BLOCK costs 1.05×. The golden WIDTH cells have 4–6 slices. Option B (partials + reduce-scatter) would avoid the small reads but moves more bytes on every golden WIDTH cell, so it was not built.
  - The weight column multicast of R8 is not built. Weights are still per-core DRAM reads; that is the R5 weight-multicast lever.
- **Tests added**: `test_gen_conv2d_sharded.py`:
  - 28 cases (7 geometries × bf16 / fp32 × BLOCK / WIDTH):
    - halo-crossing 3×3, 1×1, C_in slices not a multiple of 32, grouped, depthwise, strided + dilated, wide C_in.
  - conv-028-form fp32 output.
  - conv-042 / 046 / 021 geometries with bf16 weights.
  - An env-gated (`GEN_CONV2D_PERF_PROBE=1`) placement perf probe.

## Refinement 2 — TILE layout, block-float dtypes and fused ReLU (the Panoptic-DeepLab form)
- Date: 2026-11-26
- What was done:
  - **SUPPORTED** widened: `layout` / `output_layout` += TILE; `dtype` / `weight_dtype` / `output_dtype` += bfloat8_b, bfloat4_b; `activation` += relu. No new EXCLUSIONS were needed (conv-012's C_out = 19 is a HEIGHT cell; non-tile-aligned C_out with block-float TILE output passes on interleaved / BLOCK). `validate()` additionally rejects block-float with a ROW_MAJOR activation / output (the golden INVALID cells, which the harness skips anyway).
  - **Weight-only block float**: CB-format change only. `prepare_*` emit bf8_b / bf4_b with the same banded layout; `cb_weight_tiles` follows `weight_dtype`.
  - **TILE input = design regime R12.** Always R1 (pixels exist only after the on-device untilize). Per in-image window row and 32-column input tile-row, the reader fetches the band's `in_ct_block` tiles (interleaved: TensorAccessor; BLOCK / WIDTH TILE shards: own tiles from `cb_input_shard`, other tiles by remote L1 reads) into `cb_input_tiles`; compute untilizes them (untilize helper, in matmul_block's K-block-0 pre-hook of window-refilling units) into `cb_input_rows` in the window format (bf16 for block-float activations); the reader places the rows into the window slots (one NoC copy per tile-block when there is a single band, else per pixel at the band's `lead`), running one block ahead of compute. The untilize block count is derived on both sides from `kernels/gen_conv2d_common.hpp` (m-block decode + fill extent; new shared header). `conv_geometry()` takes `input_layout`: TILE input uses the window element size of the untilized format and the L1 gather alignment, and `prepare_*` follow through it.
  - **TILE output**: `LastBlockTarget::Out` + `OutputCBLayout::TileRowMajor` straight into `cb_output_rows` (tile pages, output format) + a tile writer; `reblock_and_untilize` is kept only for RM output. M blocks use a **row-pitch map** on this path (`block_m_tiles = block_h_out·ceil(block_w_out/32)`), so each matmul tile-row is exactly one output tile-row (W tile padding is per image row); the gather skips the padding rows. With 16-bit DEST the last-block hook re-points the packer at the output format (the helper only swaps interm→out format under fp32 DEST / L1 acc; bf16 partials → bf8 output would otherwise mis-pack).
  - **ReLU**: packer ReLU on the final pack only. TILE out: armed in the last-K-block post-compute hook, disarmed after the unit. RM out: armed around `reblock_and_untilize`. `LastBlockTarget::OutWithRelu` was *not* used: it arms the packer ReLU before the last K-block's pre-hook (which tilizes / untilizes and must not clamp) and never disarms it, so the next unit's spills would be clamped.
  - Kept: the `UnpackToDestFp32` partials tag and fp32-DEST partials format.
  - Reused: the R1 window / gather / K-blocked matmul / both placements' paths; Added: 2 CBs (`cb_input_tiles`, `cb_input_rows`), the tile writer branch, the shared header, the `Formats` bundle feeding the extent solve and the CB layout (single source).
- Accuracy achieved (golden runner, own tolerance table): every new unit case and golden cell passes its gate (bf8 / LoFi cells are PCC-gated at LOWER_FIDELITY_PCC; bf4_b cells pass the provisional (0.96, 0.30)).
- Golden test progress: all 11 non-HEIGHT, zero-padding cells pass (014, 015, 016, 017, 021, 027, 028, 039, 041, 042, 043). Remaining xfail_expected: HEIGHT_SHARDED cells and reflect / replicate / circular padding (Refinement 4).
- Measured device time (one fresh run each, `--profile`): 014 90.7 µs (bar 23.3), 015 149.4 µs (bar 34.7), 016 70.1 µs (bar 28.2), 017 61.9 µs (bar 13.7), 021 1120 µs (bar 170.7), 027 1269 µs (bar 870.3), 039 27.7 µs, 041 25.6 µs, 042 485 µs, 043 441 µs. The Panoptic BLOCK cells are 2.5–4.5× off their latency bars; Refinement 7 owns them. Likely levers (not measured here): for pointwise TILE input the window round trip (untilize → window → gather → tilize) can be replaced by feeding the input tiles to the matmul directly; weight multicast (R5); fewer cores per m-block on tiny shapes.
- Issues encountered: helper gaps worked around in the kernel (documented at the compute kernel head): `OutWithRelu` never disarms the packer ReLU and arms it before the pre-K-block hook; the Out target's interm→out pack-format swap is gated on fp32 DEST.
- Tests added: `tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_layouts.py` — 20 cases through the golden runner: all four layout pairs; bf16 / fp32 / bf8_b / bf4_b activations, weights and outputs; relu with RM and TILE output; 16-bit DEST with bf8 TILE output; W and C_out not multiples of 32; depthwise (multi-band) TILE input; a conv-043-like 16×16 patchify; interleaved R1 / R2, BLOCK and WIDTH TILE shards.

## Refinement 3 — Speed up the perf-flagged FLUX interleaved 3×3 profile (conv2d-001)
- Date: 2026-11-26
- What was done:
  - **Packer L1 accumulation (lamp L1) turned on.** `PACKER_L1_ACC = 1`. Root cause of the earlier wrong results / Inf: `matmul_block` arms the packer's L1 accumulation at its own packs and never disarms it. The next K-block's pre-hook tilize (and the TILE-input untilize) therefore *accumulated* onto stale CB contents. The compute kernel now disarms it (`pack_reconfig_l1_acc(0)`) at the top of the pre-K-block hook and after the matmul, before `reblock_and_untilize`. K-blocks accumulate in place in `cb_matmul_partials` in the partials format (fp32 under fp32 DEST), with no reload. conv-001: 2213 → 2083 µs.
  - **R4 weight multicast** (design regime R4, previously deferred), in the reader.
    - `load_weight_block` was factored out.
    - When every unit streams the same weight sequence (one band, one n-block) and every grid core holds a unit, one injector reads each weight K-block from DRAM. It multicasts the block into the same `cb_weight_tiles` slot on every core, using the kernel_lib mcast helper (`McastArgs` / `ttnn.Mcast`, pre-handshake).
    - Step `s` lands in slot `s mod weight_depth` on every core, so the landing address is identical everywhere.
    - Cores with fewer units than `mcast_units` run receive-only padding steps. These reserve the whole weight CB, so compute has drained every slot first, and push nothing.
    - Knobs: `WEIGHT_MCAST` (0 = per-core reads) and `WEIGHT_MCAST_ROTATE`. Rotating injectors measured flat (1584 vs 1550 µs), so the default is a fixed injector on the last core.
  - **Mcast-aware extent solve.** The per-core-read plan is solved as before. If its weight re-read bytes exceed the activation + output bytes (`_weight_dominated`), a second solve runs over the multicast-eligible plans only. That solve has the weight term removed and adds the activation traffic (window halo per fill / direct re-gather per unit), a per-unit overhead and a per-step lockstep cost (`UNIT_OVERHEAD_COST = 200`, `MCAST_STEP_COST = 50`, calibrated on conv-001 / 004 / 007 / 005).
    - Without the gate and the extra terms, the solve chose 1-row / 64-px blocks. conv-005 regressed 1.20×, conv-042 2.8× and 1024²×96→3 1.44×.
    - Without the gate, multicast at the old plans still cost 7–10% on the 1×1 / tiny-C_out cells, where the weights are a few tens of KB.
  - Reused: the reader's weight read, the weight CB and its depth, the extent solve, `split_work_to_cores`. Added: the multicast channel and its padding steps, the `Plan.weight_mcast` flag, the gate, and the mcast cost branch.
- Accuracy achieved: conv-001 PCC = 0.9999994, relative RMS = 0.00107 (before: ≈ 0.0011), shape (1, 258, 512, 256) → 256, 3×3, bf16, HiFi4, fp32 DEST. The precision-baseline unit test passes unchanged; L1 accumulation in fp32 is lossless.
- Golden test progress: the golden test_golden.py cells this run can reach (every non-HEIGHT cell) all pass: 22 passed, 3 xfail_expected (padding modes, Refinement 4). test_regression.py 16 / 16.
- Measured device time, one fresh run each, `--profile`, before (Refinement 2) → after:

  | Cell | Before (µs) | After (µs) | Ratio |
  |---|---|---|---|
  | conv-001 (perf target) | 2206 | **1563** | 0.71× |
  | conv-003 | 1244 | 1252 | flat |
  | conv-004 | 4426 | 2712 | 0.61× |
  | conv-005 | 1856 | 1825 | 0.98× |
  | conv-007 | 1162 | 766 | 0.66× |
  | conv-019 | 4893 | 3582 | 0.73× |
  | conv-020 | 3236 | 2647 | 0.82× |
  | 1024²×256→64 1×1 | 4764 | 4666 | 0.98× |
  | conv-023 | 8853 | 4909 | 0.55× |
  | conv-025 | 9729 | 7866 | 0.81× |
  | conv-027 | 1296 | 1282 | flat |
  | 1024²×96→3 | 2318 | 2078 | 0.90× |
  | conv-043 | 440 | 441 | flat |
  | conv-016 (BLOCK) | 71.5 | 36.1 | 0.50× |
  | conv-028 (BLOCK) | 934 | 680 | 0.73× |
  | conv-042 (WIDTH) | 487 | 482 | flat |
  | other BLOCK cells | — | — | within ±2% (re-measured) |

  The bar (1331.5 µs) is not reached.
- Bottleneck now:
  - Ablations at conv-001's chosen plan (2,32,8,24): stubbing weight delivery saves ≈300 µs and stubbing the matmul ≈230 µs. With every payload stubbed, the floor is ≈610 µs: activation halo DRAM traffic, the output write, and unit fill/drain that is not overlapped.
  - The weight term is now per-core NoC ingress: each core receives `mcast_units × W_band` ≈ 22 MB. It trades against the activation halo when block_m grows.
  - Next levers (scheme changes, not done):
    - per-n-group weight residency on a 2-D split;
    - a double-buffered window to overlap the next fill (lamp L2 / L5);
    - larger matmul subblocks.
- Issues encountered:
  - The helper's packer L1-acc state leak (see above). It is documented at the compute kernel head and worked around in the kernel; the helper itself is unchanged.
  - The first mcast-aware cost model regressed four cells by picking tiny blocks. Fixed with the weight-dominated gate and the activation / overhead terms.
- Tests added: `tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_weight_mcast.py`, 6 cases. Each asserts that the multicast plan was selected (descriptor semaphores) and checks the output through the golden runner. Covered:
  - bias K-block in the stream;
  - fp32 and bf16 DEST;
  - fp32 activation;
  - TILE output;
  - BLOCK-sharded input;
  - a ragged unit split (padding steps).

## Refinement 4 — HEIGHT_SHARDED placement + reflect / replicate / circular padding
- Date: 2026-11-26
- What was done:
  - **HEIGHT_SHARDED (design regime R7)** added to `SUPPORTED["memory_layout"]`. It is the one-column instance of the Refinement 1 shard gather: `_shard_map` gained a HEIGHT branch (one channel slice holding every channel, pixel-row shards over the grid cores in row-major order). Everything else is reused unchanged: the own shard is read in place from `cb_input_shard` (`ttnn.cb_descriptor_from_sharded_tensor`, zero-copy, never a `TensorAccessor` re-read of the own shard), halo pixels in neighbour shards come through the remote-read path, and RM and TILE (R12) shards, every dtype, relu, bias, the R4 weight multicast and the extent solve all work as they do for BLOCK / WIDTH.
  - **Padding modes** `reflect` / `replicate` / `circular` added to `SUPPORTED["padding_mode"]`. This is a knob-turn on the out-of-bounds coordinate map, done inside the gather, once per path:
    - `map_coord()` in `kernels/gen_conv2d_common.hpp` (CT `pad_mode`, torch semantics: reflect `−x` / `2(D−1)−x`, replicate clamp, circular `±D`), shared by the reader and compute.
    - R1 window fill: an out-of-image window row reads its mapped image row; out-of-image columns read their mapped pixel. Interleaved RM: one DRAM read of the band channels per mapped pixel (DRAM-congruent through `lead`). HEIGHT / BLOCK / WIDTH: per channel slice, own shard in place or a remote L1 read (a mapped pixel can live in a non-neighbour shard: circular wrap, reflect at an image edge).
    - TILE input (R12): the fetched tile range per window row is widened to cover the mapped columns; `fill_tiles()` derives the same count on both reader and compute. `place_rows` also places the out-of-image slots whose mapped pixel lies in the current tile column.
    - R2 direct gather: maps `(ih, iw)` instead of the zero copy.
    - Zeros mode compiles to exactly the previous code (`if constexpr`).
  - `validate`-side domain checks in the entry point: reflect pads `< H/W`, circular pads `<= H/W` (torch's domain).
  - Reused: the R1/R2/R12 gathers, the shard-gather remote-read path, `cb_input_shard`, all CBs. Added: the HEIGHT shard-map branch, `map_coord` + the padding-aware `fill_tiles`, the `read_pixel` mapped-pixel read in the fill, and the `pad_mode` CT arg. No new CB or kernel file.
- Accuracy achieved: every golden HEIGHT cell and padding cell passes its tolerance gate (`helpers.TOLERANCES`; LoFi / HiFi2 cells PCC-gated). The unit padding / HEIGHT cases (bf16 + fp32 DEST, HiFi4) pass PCC ≥ 0.995 and rel-RMS ≤ 0.05 on (1,12,40,32) asymmetric pads, (2,10,14,24) stride 2, (1,9,11,16) dilation 2, on every path.
- Golden test progress: HEIGHT cells 22/22 (002, 006, 008–013, 018, 024, 026, 030–038, 040, 044); padding cells 045 (BLOCK + reflect), 046 (WIDTH + replicate), 047 (interleaved TILE + circular) pass; BLOCK / WIDTH / conv-027 / conv-043 regression slice 13/13. xfail_expected is now 0 (SUPPORTED == TARGET on every axis). The 11 interleaved RM zero-padding cells were not re-run here: their path differs only by `if constexpr`-elided code and the unit suite (218 passed) covers it.
- Measured device time (one fresh run each, `--profile`), HEIGHT vs the same shape DRAM-interleaved:

  | Cell | HEIGHT (µs) | interleaved (µs) | bar (µs) |
  |---|---|---|---|
  | conv-002 | 750 | 758 | 665.8 |
  | conv-006 | 424 | 438 | 332.9 |
  | conv-008 (bf8 TILE, LoFi, relu) | 209 | 238 | 83.2 |
  | conv-009 (bf8 TILE, LoFi, relu) | 198 | 247 | 41.6 |
  | conv-010 | 35.6 | — | 54.7 (met) |

  Other HEIGHT cells: 011 9.0, 012 46.3, 013 87.7, 018 90.3, 024 378, 026 1011, 030 292, 031 7.5, 032 83.6, 033 15.4, 034 47.7, 035 115, 036 94.4, 037 40.3, 038 3.2, 040 39.4, 044 13.5.
- Findings (perf, not done here):
  - Ablation: stubbing every sharded-fill NoC read saves 40 µs on conv-002 (5%) and 44 µs on conv-006 (10%). So on the RM HEIGHT cells the shard gather is a minor term; matmul + weight delivery bind (Refinement 5's lever). The flat unit split is not shard-aligned (the solve picks ~5×32-pixel column-strip m-blocks for the lowest halo), so most window reads are remote L1. A shard-aligned split (full-width row bands) would make them local but roughly double the halo. It is bounded by that 5–10%, so it was not built.
  - On conv-008 the same stub saves 51 µs, but it saves the same on the interleaved TILE path (238 → 157). That cost is the per-tile-block fetch + barrier + untilize round trip of R12, not shard locality. It is Refinement 7's lever: feed resident shard tiles to the untilize directly / pointwise without the window.
- Issues encountered: the tracy (`--profile`) wrapper drops `-k` expressions that contain spaces (collects 0 items and silently reuses no CSV); use space-free filters.
- Tests added: `tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_padding_height.py`:
  - 72 padding cases: 3 modes × 3 geometries × 8 paths. The paths are interleaved window, forced R2 direct, interleaved TILE, HEIGHT RM / TILE, BLOCK RM / TILE and WIDTH RM. Many small HEIGHT shards mean the circular / reflect reads cross non-neighbour shards.
  - 4 HEIGHT zero-padding cases: fp32 halo, bf8 TILE relu, grouped, and pointwise RM→TILE.
  - An env-gated HEIGHT vs interleaved perf probe (`GEN_CONV2D_PERF_PROBE=1`).
  - Negative control: mapping reflect to replicate fails all 24 reflect cases numerically.

## Refinement 5 — Speed up the perf-flagged FLUX HEIGHT_SHARDED profile (conv2d-002): weight read-once + multicast
- Date: 2026-11-26
- Starting point: the read-once + multicast variant (design regime R4) already existed from Refinement 3, and conv-002 / conv-006 already ran on it (plan bm=5, bn=all of N, bk=one tap, weight depth 2, one fixed injector on the last core). This refinement measured what binds that topology and reworked its delivery and its plan.
- Measured bottleneck at the start (conv-002, 759 µs; ablations, one fresh run each):
  - Ideal HiFi4 matmul at this split is ≈ 546 µs (max 10 M-tiles per core × 16 × 72).
  - Stubbing weight delivery saved 55 µs, the tilize 29 µs, and the writer 73 µs.
  - The writer saving is the unoverlapped tail: lockstep makes every core finish its last unit together, so that unit's output (17.6 MB at bm=5) drains with nothing to overlap it.
  - Smaller m-blocks shrink the tail but are weight-delivery-bound. With the matmul stubbed, one injector delivers a 256 / 128 / 64 KB step in 11.6 / 7.4 / 4.8 µs (≈ 3.2 µs + 30 GB/s).
- What was done:
  - **Weight depth is a solved knob for multicast plans.** `Plan.weight_depth` is searched over `WEIGHT_MCAST_DEPTHS = (2, 3)` inside the L1 budget (`_cb_layout` / `_l1_total` take the depth; the CT arg `weight_depth` and the CB size derive from it). A third slot gives the step s+1 delivery two compute steps to land instead of one.
  - **Lockstep cost model (mcast solve only).** Each weight step costs max(step compute, step delivery = `MCAST_STEP_LATENCY` + bytes / `MCAST_BYTES_PER_UNIT`), plus `MCAST_SHALLOW_STALL` per step at depth 2, plus the last unit's output drain (`OUT_TAIL_BYTES_PER_UNIT`). Constants are calibrated on the stub fit and the writer ablation above. The per-core-read solve is unchanged and so are its plans: a dead TILE-input `tz` adjustment that was computed after its only use is removed, with no behavior change.
  - **Injector placement**: each group's first (top-left) core instead of the last core. NoC0 multicast runs +x/+y, so from the rectangle's origin it fans straight into the grid. From the bottom-right corner it wraps the torus. conv-002 at the new plan: 711 → 685 µs; conv-010 at its unchanged plan: 35.5 → 34.5 µs.
  - **Parked live knobs** (correct, unit-tested at their non-default value, defaults are byte-identical):
    - `WEIGHT_MCAST_PREFETCH = 0` (reader CT `weight_prefetch`): the injector issues step s+1's DRAM read before multicasting step s, opportunistically when the slot is already free. Measured flat on conv-002 (692 vs 693 µs) and +3–4% on conv-001 / 006. A blocking version (reserve two slots) regressed conv-028 by 36% because the send waited on the injector's own compute. So the DRAM read is not the serial term of a step.
    - `WEIGHT_MCAST_GROUPS = 1`: the grid splits into row-band receiver groups, each with its own first-core injector. conv-002 measured 685 µs with 2 groups and 950 µs with 5 groups. One injector pushes the whole block per step either way, so the step does not get shorter.
  - Reused: the R4 multicast channel, `load_weight_block`, the padding steps, the extent solve and `_cb_layout`. Added: the depth dimension of the solve, the lockstep / tail cost terms, the group / sender selection, the prefetch path (parked) and the perf-probe test.
- Measured device time (µs, one fresh `--profile` run each, before → after). These are all the cells whose plan or injector changed; non-mcast cells keep identical plans and code:

  | Cell | Before | After | Plan change |
  |---|---|---|---|
  | **conv-002** (target, bar 665.8) | 751.9 | **684.5** (0.91×) | bm 5→2, depth 3 |
  | **conv-006** (bar 332.9) | 409.1 | **389.1** (0.95×) | bm 5→2, bk 8→16, depth 3 |
  | conv-001 | 1555.7 | 1494.0 | bk 24→16, depth 3 |
  | conv-004 | 2712.4 | 2538.0 | depth 3 |
  | conv-007 | 766.7 | 699.4 | bm 5→3, depth 3 |
  | conv-008 | 207.1 | 206.6 | depth 3 |
  | conv-010 | 35.5 (3-run median) | 34.0 | injector only |
  | conv-018 | 95.9 | 88.8 | bk 10→5 |
  | conv-019 | 3584.6 | 3547.1 | bm 3→2, depth 3 |
  | conv-023 | 4894.8 | 4108.2 | bm 1→2, bk 3→2, depth 3 |
  | conv-025 | 7859.7 | 7350.3 | depth 3 |
  | conv-026 | 1022.8 | 1005.0 | bm 10→4, bk 13→25, depth 3 |
  | conv-028 (BLOCK) | 678.9 | 586.9 | bm 1→2, bk 12→6, depth 3 |
  | conv-034 | 47.8 | 47.0 | depth 3 |
  | conv-036 | 93.0 | 89.7 | bm 4→3, depth 3 |
  | conv-045 | 69.6 | 66.9 | bk 20→12 |
  | conv-047 | 61.6 | 53.6 | bk 27→9 |

  A first calibration (latency 320) moved conv-010 to bm=2. That measured +4.5% (3-run medians 35.5 → 37.1), because 4 vs 3 M-tiles per core outweigh one fewer step. Halving the latency term returned it to its old plan.
- Accuracy achieved: conv-002 and conv-006 PCC ≈ 1.0 (rounds to 1.0000000), relative RMS 0.00107 (bf16, HiFi4, fp32 DEST). All 17 changed cells plus conv-003 / 005 / 042 pass `helpers.TOLERANCES` through the golden runner.
- Golden test progress: changed-cell slice 20 / 20 through the golden runner. test_golden.py for conv-001 / 002 / 006: 3 / 3. Unit directory: 228 passed, 58 skipped (env-gated perf probes).
- Findings / remaining headroom (not done here):
  - conv-002 at 684.5 µs is 2.8% over the 665.8 µs bar. At bm=2 / depth 3 weight delivery (524 µs with the matmul stubbed) and the matmul (≈ 546 µs ideal) are **balanced**, so both have to shrink.
  - Where to shorten delivery:
    - A step is bound by one injector pushing the whole K-block, not by DRAM (prefetch flat) or by aggregate links (groups flat).
    - Next lever: two concurrent injectors, each multicasting half of the block to the whole grid. This needs a split ack/wait receive: the helper's `receive()` acks and waits in one call, so two cross-sending channels deadlock.
    - A dedicated non-computing injector measured 701 µs (worse) on conv-002, but 1438 vs 1494 µs on conv-001. It could be path-gated in a later round.
  - conv-006 (389 vs 332.9 µs) has the same structure at half the N; its tilize and tail are a larger share.
- Issues encountered: under `--profile` a host-side exception still reports PASS and leaves no CSV row for the op. Every number above comes from a session whose profiled op count matched the requested case ids; one early number from a broken experiment was discarded.
- Tests added:
  - `test_gen_conv2d_weight_mcast.py::test_gen_conv2d_weight_mcast_knobs`, 10 cases: depth 2 / 3, prefetch at depth 2 and 3 (bias K-block, ragged padding steps), and 2 groups, each on the wide and the ragged geometry. Each asserts the multicast plan and the solved depth.
  - `test_gen_conv2d_perf_guard.py`: an env-gated (`GEN_CONV2D_PERF_PROBE=1`) device-perf probe over any golden case by id.

## Refinement 6 — Speed up the perf-flagged DRAM-bound pointwise profile (conv2d-005)
- Date: 2026-11-26
- What was done:
  - **Bank-run pointwise gather** (`BANK_RUN_GATHER`, CT `bank_run`). Applies to R2 direct, 1×1 / stride-1 / unpadded, RM DRAM-interleaved input with one panel row per whole input page.
    - An m-block's pixels are consecutive pages `P0 …`. Its matmul rows are ordered bank-major: group g = local pixels `g, g+B, g+2B, …` (B = DRAM banks), and `gen_conv2d_common.hpp::bank_group` is the single map.
    - Each group is contiguous in one DRAM bank. The reader fetches it with runs issued in `BANK_RUN_PIECE_BYTES` (8 KB) pieces, round-robin over the banks, with a per-unit bank-start stagger. This replaces one 512 B read per pixel.
    - Rows are independent in the matmul, so compute is unchanged.
  - **Writer twin.**
    - The writer follows the same map. When a row is one output page (one full-width n-block, `bank_run_coalesced`), it writes each group segment with ONE write; otherwise it writes per pixel at the permuted page.
    - The writer waits / flushes / pops per batch of `OUTPUT_WRITE_BATCH` = 4 tile-rows (a divisor of block_m). `cb_output_rows` is sized 2 batches on pointwise geometries.
  - **Resident weights** (`WEIGHT_RESIDENT`, CT `weight_resident`). When every unit streams the same K-block sequence (one band, one n-block, no multicast) and `weight_depth % num_k_blocks == 0`, each weight slot keeps its K-block. The reader reads each block once per core and only re-pushes after that. This is general: it also applies to unchanged plans of other shapes, where it only removes DRAM reads.
  - **Extent solve (pointwise only).**
    - Whole-pixel K-blocks (`block_k = tap_tiles`, what the bank run needs) are tried first.
    - Resident weights are priced as read once per core, plus `UNIT_OVERHEAD_COST` per unit.
    - `_weight_dominated` returns False when the weights are resident.
    - Plan diff over all 47 golden cells: only conv-005 (bm 16 → 11), conv-022 (bm 32 / bk 4 → bm 16 / bk 8) and conv-027 changed.
  - Reused: the R2 gather loop, the K-block CB handshake, `_cb_layout` / `_l1_total`, the R1 bank-run idea. Added: the bank-group map, the gate functions `_pointwise_direct` / `_bank_run_applies` / `_bank_run_coalesced_write` / `_weight_resident`, the writer batch and the solve tweaks.
- Measured device time (µs, `--profile`):

  | Cell | Before | After |
  |---|---|---|
  | **conv-005** (bar 1123.7) | 1845.6 | **1084** (median of 1088 / 1084 / 1076) |
  | conv-022 (bar 3277) | 4676.8 | 1640 |
  | conv-027 | 1271.4 | 516.8 |

  - Lever steps on conv-005:
    - Bank-run gather + writes: 1846 → 1235.
    - Read pieces: reader-only 941 → 866, flat in the full op.
    - Writer batch 4: 1098 → 1067 at the time (batch 8: 1073).
    - Resident weights: 1235 → 1067.
    - Solve picks bm=11 (better balance across cores, 154 vs 160 tile-rows on the busiest core): 1038 in a single run, 1084 median later.
  - Ablations on conv-005 before any change: reader-only 1312, writer-only 645, compute-only 411, all stubbed 207. The reader was the binding stage.
- Accuracy achieved: all changed cells and the guard set pass `helpers.TOLERANCES` through the golden runner (bf16 HiFi4 fp32-acc; fp32 unit cases too).
- Golden test progress: slice of 15 / 15 through the golden runner (perf-guard probe): 005, 022, 027, 001, 043, 047, 002, 028, 042, 008, 011, 014, 019, 044, 031. Unit directory: 236 passed, 58 skipped.
- Issues encountered:
  - The first resident-weight pricing was not scoped to pointwise shapes. It re-planned 13 3×3 cells (fewer K-blocks, multicast off) without any measurement, so the solve-side change was scoped to `_pointwise_direct`.
  - Small pointwise shapes split N for occupancy, so the reader bank run was made independent of the n-split, and the writer falls back to per-pixel permuted writes.
  - The NoC-estimator CLI is not built on this box (`--build-tests`), so no NPE bracket.
- Findings / remaining headroom:
  - conv-005 is DRAM-throughput-bound at about 360 GB/s combined (peak 512). Reader-only reached about 300 GB/s even with 32 KB bank runs, so per-read size is no longer the limit. The likely limit is NoC0 link congestion near the DRAM columns.
  - Next lever: split reads across both NoCs. This needs a second producer handshake or `DM_DYNAMIC_NOC`, not done here.
- Tests added: `test_gen_conv2d_pointwise.py`, 8 cases: ragged bank groups + bias (two weight slots), multi-image-row blocks, multi-row coalesced writes, ragged w-block; bf16 and fp32. Each asserts the bank-run path was selected.

## Refinement 7 — Speed up the perf-flagged Panoptic-DeepLab profile (conv2d-008, conv2d-009; then the latency-bound 010–017)
- Date: 2026-11-26
- What was done (first located by ablation on conv-008 / 009, with temporary stub switches since removed; baseline 209 / 199 µs):
  - **One-time zeroing** (reader). `zero_l1` issued one 512 B read per 512 B, about 15–20 µs at kernel start on 008 / 009 (all-stubbed floor 25 / 29 µs → 5 / 14 µs without it). Now:
    - it zeroes the first 512 B from MEM_ZEROS, then doubles the zeroed prefix with local copies;
    - `cb_im2col_rows` is zeroed only where a byte can be read before it is written: the direct gather, or TILE output with `W_out % 32 ≠ 0` (host CT `zero_im2col_ring`);
    - the window is zeroed only when the band channels do not fill a slot (`window_slots_full`).
  - **Batched TILE-input fill.** The reader hands compute `fill_batch = 16 / in_ct_block` blocks per barrier instead of making a reader ↔ compute round trip per block. Block indices are tracked locally, so a batch may wrap the CB while pushes and pops stay per block. `cb_input_tiles` holds up to a whole fill (≤ 256 KB), so every read of the next fill is issued while compute still runs the previous unit. Knobs: `FILL_BATCH_TILES`, `FILL_RING_BATCHES`, `FILL_TILES_RING_MAX_BYTES`.
  - **Untilize lookahead** (compute). The next unit's fill is untilized in the pre-hook of this unit's last K-block, so the reader's placement and the next first gather overlap this unit's last matmul. The reader's order is unchanged.
  - **Partial-grid weight multicast** (`WEIGHT_MCAST_PARTIAL_GRID`). When there are fewer units than cores (the BLOCK cells, 64 units), the receiver set is the cores holding a unit. Before this, every core re-read the whole weight from DRAM (conv-015: 40 MB). Gated on ≥ 2 receivers and a per-core stream ≤ 8 MB (`MCAST_PARTIAL_MAX_STREAM_BYTES`): conv-021's 24.8 MB stream to 16 cores measured 1304 µs vs 1112 µs.
  - **Resident-weight upgrade** (`_with_resident_weights`). When a chosen non-multicast plan streams one K-block sequence and `weight_depth = num_k_blocks` fits, the weights are read once per core (conv-009: 26 MB → 8.6 MB). `_weight_dominated` prices resident plans per core, and a resident weight ≤ 64 KB never takes the multicast (`MCAST_MIN_RESIDENT_WEIGHT_BYTES`; conv-012 measured 20.3 µs per-core vs 26.1 µs multicast).
  - **Tile-direct regime "tiles"** (`TILE_DIRECT`, `_tile_direct_applies`). Applies to 1×1 / stride 1 / no padding on TILE input + TILE output, W and C_in 32-aligned, one band, no bias. The input tiles are the A tiles, so the reader copies them (coalesced per shard run) straight into `cb_im2col_tiles`. There is no window, fill, untilize, gather or tilize. `_act_bytes` counts no DRAM for an L1-sharded input.
  - **Stateful packet gather.** The strided / chunked window gather issues its per-pixel copies with `noc_async_read_one_packet_set_state` / `_with_state`. Size and source are set once per panel, and the copy address advances incrementally (conv-013: 48.8 → 42.5 µs).
  - Reused: the R1 window fill, the R4 multicast channel, the resident-weight reader path (R6), `_cb_layout` / `_l1_total`, and the matmul / tilize / untilize helpers. Added: the fill rings and queue, the lookahead hook, the tiles regime (reader branch + layout), the zeroing gates, the multicast / resident gates, and the env-gated plan log (`TT_GEN_CONV2D_LOG_PLAN`).
- Measured device time (µs; one fresh `--profile` run each, all 47 golden cells; R6 baseline → now):

  | Cell | Before | After | Bar |
  |---|---|---|---|
  | **conv-008** | 205.3 | **174.0** | 83.2 |
  | **conv-009** | 198.7 | **134.1** | 41.6 |
  | conv-010 | 34.2 | 31.9 | 54.7 ✓ |
  | conv-011 | 9.0 | 8.4 | 21.3 ✓ |
  | conv-012 | 47.9 | 20.0 | 189.5 ✓ |
  | conv-013 | 86.4 | 42.7 | 26.9 |
  | conv-014 | 91.0 | 24.0 | 23.3 |
  | conv-015 | 147.7 | 45.2 | 34.7 |
  | conv-016 | 34.6 | 21.9 | 28.2 ✓ |
  | conv-017 | 62.0 | 23.0 | 13.7 |

  Other cells moved too:
  - Faster: 003 1246 → 901, 026 1012 → 755, 043 441 → 270, 046 62 → 34, 035 115 → 82, 029 2115 → 1866, 028 588 → 515, 024 380 → 341, 030 282 → 237, 032 85 → 64, 036 93 → 74, 040 40 → 31, 033 14.6 → 7.7.
  - No cell is slower by more than the ~2% noise band. 021 / 031 / 038 regressed under an ungated partial-grid multicast, so the gate above was added, and they are back to 1071 / 7.0 / 3.3.
- Accuracy achieved: PCC 0.99976–0.99983, relative RMS 0.020–0.024 on conv-008, 009 and 012–017 (bf8 / LoFi / fp32 acc). Numerics are unchanged by construction: tile-direct feeds the same bf8 values the untilize → tilize path produced.
- Golden test progress:
  - The perf-probe runner (same `run_gen_conv2d`, same tolerances) passes all 47 golden cells.
  - `test_golden.py -k TILE` passes 39 / 39.
  - Unit directory: 236 passed, 58 skipped (env-gated perf probes), plus the 5 new cases.
- Issues encountered:
  - The first ablation hook for the fill hung (the compute stub still untilized), which was fixed in the hook.
  - Tile-direct first chose 512 tiny n-split units without multicast on conv-016 (34 → 96 µs), because its activation was priced as DRAM traffic. Fixed with sharded act = 0 in `_act_bytes`.
  - Full-sync DEST (to get 2×4 subblocks under fp32 acc) measured worse everywhere (it loses fast tilize and pack / math overlap); not kept.
- Findings / remaining headroom:
  - **conv-008** (174 µs): compute-only (tilize + matmul + L1-acc packs) measures 114 µs, reader-only 84 µs, and the multicast weights add ≈ 20 µs. The weight stream is delivered once per unit (2 units / core); keeping the whole 627 KB weight resident under the multicast would halve it, but needs the lockstep to skip re-delivery.
  - **conv-009** (134 µs) is output-DRAM-heavy (17.8 MB bf8 output to DRAM interleaved) and tilize-heavy: 702 A tiles per core vs only 4 N-tiles of reuse.
  - The fill is still serialized behind compute, because the untilize needs the compute engine. HEIGHT-shard locality is not used: 32-column strip m-blocks pull most window tiles from remote shards and fetch 3 tile-columns for 34 columns.
  - Next levers, not done because each is a scheme change:
    - shard-aligned flat m-blocks with a per-core window (one fill per core, mostly local reads);
    - a rolling window across vertically consecutive units;
    - L1-sharded output.
- Tests added: `test_gen_conv2d_tile_direct.py`, 5 cases. They cover interleaved bf16 (ragged H and C_out), interleaved bf8 + relu, HEIGHT, BLOCK (one K-block row split over several shard runs) and WIDTH. Each asserts that regime "tiles" was selected.

## Perf 1
- Date: 2026-11-27. Perf tournament, round 1 (three waves). `SUPPORTED` is unchanged.
- **Focus:** conv2d-009 (PERF FOCUS priority 1): (1,256,512,64), C_out 128, 3×3, s1, p1; bf8 act / weight / out; TILE in and out; HEIGHT_SHARDED input with DRAM output; fp32 DEST, LoFi, ReLU. Bar 41.6 µs.
- **Result on the focus:** 134.1 → **108.0–109.2 µs**, about 1.23× (3 runs, final commit). The bar is still not met.
- **Measurement:** device kernel ns via `--profile`, one fresh run per point. Contested cells were re-measured as alternating HEAD / candidate pairs on the same chip. Stage zones come from `MaybeDeviceZoneScope` (see Instrumentation).

### Instrumentation (permanent)
- **Header:** `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (new in this tree): `MaybeDeviceZoneScope` = `DeviceZoneScopedN`.
- **Always-on zones**, per unit or per fill:
  - reader: `reader_unit`, `reader_fill`, `reader_uiw_token`, `reader_w_bcast`;
  - compute: `compute_unit`, `compute_window_wait`, `compute_untilize_fill`;
  - writer: `writer_unit`, `writer_first_wait`, `writer_fill_reads`, `writer_final_barrier`.
- **Per-K-block zones are opt-in** through `ConvKBlockZone` in `gen_conv2d_common.hpp`. Set `TT_GEN_CONV2D_KB_ZONES=1` and the host defines `GEN_CONV2D_KB_ZONES`. Covered zones: `reader_w_reserve`, `reader_a_reserve`, `reader_gather_issue`, `reader_kb_barrier`, `reader_w_mcast`, `compute_tilize`.
  - Why opt-in: these zones run up to hundreds of times per core, and under the profiler they cost real time. Always on, they measured conv2d-031 6.93 → 7.64 µs and 012 20.3 → 24.7 µs; with them compiled out, both returned to baseline.

### Measured breakdown (conv2d-009, HEAD fead77c, 134.1 µs)
- **Plan:** window regime, bm=13 (13 output rows × 32 cols), bn=4, bk=6, 3 K-blocks, resident weights, 110 cores × 3 units.
- **Zones, p50:**
  - compute threads are the critical path at ~125 µs; the writer sat in `writer_first_wait` for 94 µs;
  - `compute_tilize` 29 µs, including its wait on the gather;
  - `compute_untilize_fill` 35 µs, including its wait on the reader's fill reads;
  - `reader_fill` 46, `reader_gather_issue` 23, `reader_w_reserve` 18 µs.
- **Cumulative peel** (payload stubbed, synchronization kept), µs: full 134.7 → −write 133.0 → −gather 127.3 → −fill reads 114.2 → −untilize 104.6 → −tilize 83.9 → −matmul 64.0.
  - Solo removals were all smaller: −matmul 118.9, −tilize 117.6, −gather+fill 122.5.
- **What the 64 µs floor holds:**
  - the fp32 partial packs: 3 K-blocks × 52 tiles per unit, ≈30 µs of matmul-loop time with the LLK matmul skipped;
  - a ≈22 µs reader ↔ compute fill ping-pong stall.
- **Ranked by measured headroom:**
  1. compute: partial spills and the fill chain;
  2. tilize, 20.7 µs;
  3. matmul, 19.8 µs;
  4. fill reads, 13 µs;
  5. untilize, 9.6 µs;
  6. gather, 5.7 µs;
  7. writer, 1.7 µs.
- **Ceiling:** no DM ceiling was needed. Compute was the critical path, and the output write (17.8 MB to DRAM) peeled for only 1.7 µs.

### Portfolio and verdicts (009 numbers are HEAD-of-that-wave → candidate, same chip)

**Wave 1** (base fead77c)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| fill_ahead: the reader issues the next fill early | NULL / regression in every variant (134.6–140.0) | — | The fill is NoC-throughput bound and the reader is near-critical. |
| → **writer_fill**: BRISC reads the fill a unit ahead, merging same-shard runs | **WIN** | 134.9 → 130.8 | All TILE-input window cells: 008 −8.6%, 013 −10%, 043 −7.6%, 045 −8.9%; RM flat. |
| fullk_row_stream: whole K per output block on the gather path | NULL | 134.8 → 133.7 | 013 −4.5%, 032 −7–10%. The fill path absorbed the gain. |
| **tilize_from_window**: compute tilizes A panels from the window; no gather | **WIN** | 134.2 → 128.1 | Every window cell, minus one carve-out (below). 013 −36%, 043 −46%, 032 −12.6%, 047 −12%, 008 −7.3%. |

**Wave 2** (base 16769b4)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| **fullk_on_tfw**: one whole-K block per unit; bf8 A; fill placed before the weight | **WIN** | 127.9 → 115.2 | 013 −9%, 047 −5%. Gates below. L1-inexpressible at the solved extents: 008, 015, 043. |
| untilize_into_window v1 | NULL on 009 (127.3 → 126.6) | — | 043 −24%. Re-done in wave 3. |
| **tail_balance**: cb_output_rows holds a whole unit | **WIN** at the time | 126.9 → 119.0 | Under whole-K, 009 is flat (114–117 either way) and 008 is −2–3%. Kept as the one path: it is correct and host-only, and flat is not a carve-out. |

**Wave 3** (base 5eaad7c)

| Idea | Verdict | 009 (µs) | Domain / notes |
|---|---|---|---|
| **weight_bcast_startup**: a resident weight is multicast once in a prologue | **WIN** | 114.5 → 109.5 | 012 −23%, 032 −22%, 003 / 027 −10%, 005 −5%. The per-step variant measured 133.8 µs and is deleted. |
| fill_overread: edge split | MIXED, not graduated | 117.3 → 110.1 | Measured regressions on 013 (+8.6%) and 015 (+3.8%). It rewrites the same fill path untilize_into_window replaces. |
| fill_overread: wider units | NULL | 110–111 | At a fixed bm the unit width does not matter. bm=20 (2 units/core) measured 102.6 µs, a lead for the extent solve. |
| **untilize_into_window v2** (ported on whole-K) | **WIN** | 115.4 → 108.9 | 043 −24%; 008 / 013 / 015 flat. Reflect and replicate added; bit-identical everywhere. |

**Precision:** every graduated path is bit-identical to its baseline under the same compute config, or (whole-K with bf8 A) has identical PCC and rel-RMS: 009 PCC 0.99976, rel-RMS 0.0242.

**Precision-trading option, recorded and not graduated:** whole-K on 16-bit DEST. conv2d-026 rel-RMS went 0.0143 → 0.0225 (within contract, 0.13) at flat device time.

### What graduated (commits 16769b4, 5eaad7c, 5387943)

Each pattern is the single path for its domain.

- **tilize_from_window.**
  - **Domain:** every window-regime cell whose M-tiles each lie in one output row.
  - **Deleted on that path:** the reader's im2col gather and cb_im2col_rows.
  - **Window:** whole-window CB pages, 2 deep when that fits the budget.
  - **Carve-out (inexpressible):** RM output where a 32-row M-tile spans two output rows (021, 031, 036–039, 042). Those panel rows are not at one uniform stride, so they keep the gather.
- **writer_fill.** The writer is the sole producer of cb_input_tiles for every TILE-input window cell. The reader's fill tile reads are deleted. No carve-out.
- **fullk_on_tfw.** On tfw cells, every unit is one K-block when that footprint fits, and the A block is bf8 for one-band bf8 TILE input. Carve-outs:
  - **16-bit DEST** (precision): measured 1.6× rel-RMS.
  - **Plans where whole K would cost the second tfw window** (measured regression): 029 went 1542 → 1884 µs.
  - **Reader order:** fill-before-weight only when there is a single weight slot. Weight-first with one slot deadlocks, and fill-first elsewhere was mixed (030 +7%, 015 +5%).
- **Whole-unit cb_output_rows.** Applies wherever it fits the budget; no carve-out.
- **untilize_into_window.**
  - **Domain:** TILE-input tfw cells with one channel band and zeros, reflect or replicate padding.
  - **Deleted on that path:** the reader's placement copies and the cb_input_rows ping-pong; cb_input_rows becomes a one-page token.
  - **Carve-outs (inexpressible):** circular padding (the mapped tile would be packed outside the window row) and multi-band input (an untilized row is not one slot).
  - **Shared budget:** `_tfw_window_cbs` is used by both the descriptor and `_fullk_plan`.
- **weight_bcast_startup.** Applies to every resident-weight plan on ≥ 2 cores.
  - **Carve-out (measured regression):** single-tile weights. conv2d-011 went 8.2 → 9.1 µs (+11%).

### Whole op and guard set

All 47 golden cells, one profiled run each on chip 0: fead77c baseline vs the final commit's code (µs).

**Focus and high-perf cells**

| Cell | Before | After | Change |
|---|---|---|---|
| 009 | 133.0 | 110.0 (108.0–109.2 on re-runs) | |
| 008 | 175.7 | 154.8 | −12% |
| 013 | 42.5 | 21.4 | now under its 26.9 bar |
| 015 | 45.2 | 41.4 | |
| 017 | 23.0 | 23.2 | flat; tiles regime, untouched |
| 005 | 1065 | 995 | |

**Largest other gains**

| Cell | Before | After |
|---|---|---|
| 026 | 755 | 238 |
| 043 | 269 | 95 |
| 030 | 244 | 126 |
| 032 | 64.4 | 43.1 |
| 024 | 353 | 275 |
| 029 | 1858 | 1464 |
| 041 | 26.1 | 18.7 |
| 034 | 42.8 | 34.1 |
| 044 | 12.3 | 9.7 |
| 027 | 517 | 458 |
| 003 | 900 | 802 |

**No-regression result.** Every cell flagged above +3% was re-measured as alternating HEAD / candidate pairs:
- 012 and 031: profiler zone cost, fixed by making the per-K-block zones opt-in.
- 016, 030, 040: noise. 040 over 4 pairs: 30.9 vs 30.1 µs median.
- 036 (untouched path): +1.1% median over 7 pairs.
- 038 is below the 32-tile measurement floor.

**Golden and unit tests:** golden 63/63 after every graduation and on the final commit. Unit directory: 241 passed, 58 skipped.

### Remaining headroom on 009 (108 µs vs the 41.6 µs bar)
- **Startup tail:** compute p50 85 µs vs max 107 µs. The slow cores wait in `compute_untilize_fill` (p50 25 / max 46 µs) on the writer's first fill reads (`writer_fill_reads` max 56 µs), which run under startup NoC contention.
- **Leads:**
  - fewer, larger units: bm=20 measured 102.6 µs, and the extent solve does not consider it yet;
  - splitting the first fill's reads between writer and reader;
  - a rolling window across vertically adjacent units.
- **Per unit:** tilize from the window is ≈7.5 µs per unit, and matmul plus output pack are ≈13 µs per unit.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::tilize | capability | The helper can only tilize from the front of its input CB: it waits and pops per block, and the unpack address is the CB read pointer. It has no way to tilize from an arbitrary L1 offset inside a resident CB page that must not be popped per panel, at a row stride (s_w × tap_tiles) different from the block width. Wanted: a tilize variant taking a source address and a row stride. | 134200 (gather + helper tilize, conv2d-009) | 128100 | kernels/gen_conv2d_compute.cpp:105 (`tilize_from_window_block`; unpack-pointer move at :147) |
| compute_kernel_lib::untilize | capability | The helper always packs at its own output CB's write pointer and reserves / pushes per block. It cannot pack a block to a destination address inside another CB's page (the window slot of an untilized tile-row). Wanted: an untilize variant taking a destination address and row pitch, with no CB push. | 115400 (helper untilize + reader placement, conv2d-009); 124700 on conv2d-043 | 108900; 94800 on conv2d-043 | kernels/gen_conv2d_compute.cpp:182 (`untilize_into_window`; pack-pointer move at :208) |

### Summary
All 9 ideas were measured. 6 graduated (tilize_from_window, writer_fill, fullk_on_tfw, whole-unit output CB, untilize_into_window, weight_bcast_startup). 2 were null (reader-side fill_ahead, fullk_row_stream on the gather path) and 1 mixed and not graduated (fill_overread edge split). conv2d-009 went 134.1 → 108–109 µs with no guard-set regression.

## Perf 1 (tournament 2 — conv2d-008 focus)
- Date: 2026-11-27. A second fan-out perf tournament (HEAD c278018); the "## Perf 1" entry above is the first. `SUPPORTED` is unchanged.
- **Focus:** conv2d-008 (PERF FOCUS priority 1): (1,128,256,256) → 256, 3×3, s1, p1; bf8 act / weight / out; TILE in and out; HEIGHT_SHARDED; fp32 DEST, LoFi, ReLU. Bar 83.2 µs.
- **Result on the focus:** 153.7 → **122.7–124.9 µs** (−20%), bit-identical output (PCC 0.99976, rel-RMS 0.0242 both). The bar is still not met.
- **Measurement:** device kernel ns via `--profile` and the golden-runner perf probe, one fresh run per point. Contested cells were re-measured as alternating HEAD / candidate pairs on the same chip. Tools: `perf_experiments/_r2_tools/` (`prof.sh`, `all47.sh`, `zones.py`, and `ablation.patch`, the temporary stub switches; not committed into the op).

### Measured breakdown (conv2d-008, HEAD c278018, 154.0 µs)
- **Plan:** window regime with tfw + uiw; bm=5 (5 rows × 32 px); bn=8; bk=8 (one tap); nkb=9; weights streamed by lockstep multicast (depth 3); 110 cores, 208 units (2/core); L1 1.117 / 1.302 MB.
- **Cumulative peel** (payload stubbed, synchronization kept), µs: full 154.0 → −output write 152.8 → −fill reads 125.8 → −untilize 119.0 → −weight read + multicast 119.0 → −tilize 100.9 → −matmul 54.1.
- **The 54 µs floor** is compute_unit at 53 µs with everything stubbed: 9 K-blocks × 40 fp32 packer-L1-acc partial packs per unit (360 packs, ~87 cycles each).
- **Ranked:**
  1. partial spills, ~47 µs;
  2. matmul (later measured at ~94% of LoFi FPU peak, see below);
  3. fill reads, 27 µs (3 tile-columns read for a 34-column window, ~4.2× overread, plus startup contention);
  4. tilize, 18 µs (360 panels per unit, of which only 168 are unique);
  5. untilize, 6.8 µs;
  6. write, 1.2 µs;
  7. weights, 0.
- **Ceiling:** no DM ceiling was needed. The partial spills were compute-thread work, and the matmul became the floor once they were gone.

### Portfolio and verdicts (008, HEAD → candidate, µs; chips 1–3)

| Idea | Verdict | 008 | Domain / notes |
|---|---|---|---|
| **rowstream_fullk** | **WIN** | 153.5 → 123.9 (3 runs) | Whole K in DEST per output subblock, so every output tile is packed once; resident weights via the one-shot broadcast; mode 2 tilizes the unit's unique window panels once (168 vs 360 on 008). Menu: per-M-tile dense A (helper-expressible) 136.0; dedup panel set 122.2–124.8; deferring the next fill's untilize was flat on 008 and worse on 009 (130 vs 119). The agent measured 009 +13% and 015 +6%. |
| kcol_dedup | WIN, superseded | 155.0 → 123.7 (7 runs) | Converged on the same design (whole K + panel dedup + resident weights). Intermediate menu: dedup on the 1-tap K-blocks 141.5; one kernel column per K-block without dedup 143.7; column K-blocks + dedup 136.4. It conflicts with rowstream (same stage, same mechanism) and is not graduated. Rowstream wins more elsewhere (032 −22% vs −5–7%, 047 −18% vs flat). |
| **fill_reads** (first fill split across NCRISC + BRISC) | **WIN** on per-step-multicast plans | 154.7 → 143.1 (3 runs) | 043 −7.5%, 047 −8.6% (047 now takes rowstream). Measured regression without the multicast lockstep: 009 108 → 111–119. NULL options: half-face side-tile reads 152.2 (≈18 small reads per row); fast block-address issue 153.4; batch 1 / 4 noise / 161. Regressions: trid lookahead 4 at 185–199 (congestion); wfast+rot unit order on 009. |

### What graduated
- **rowstream** (commit e99339a).
  - **Domain:** fp32-DEST, one-band tfw cells that fit the L1 budget. TILE or RM output; with or without bias, which is folded into the whole-K weight slot as an extra tile-row; any padding mode tfw takes.
  - **What it changes:** the panel-set A block, the raw-index whole-K matmul, and single output packs. The K-blocked tfw path stays for everything outside that domain.
  - **Carve-outs, both measured regressions** (`_rowstream_carved_out`, written as narrow exceptions):
    1. **No shared panels (block_h_out = 1, or no vertical tap overlap) and one unit per core.** Nothing is deduplicated, and the startup weight broadcast is exposed where the K-blocked plan streams weights under compute. 011 8.3 → 10.9, 015 41.5 → 43.8, 018 84.2 → 98.3, 044 9.7 → 11.7 µs. With ≥ 2 units it wins: 045 57.2 → 40.1, 010 30.4 → 29.1.
    2. **The K-blocked plan already has resident weights, with ≥ 3 units per core.** 009 108.3 → 115.5 / 123.0: compute p50 improved 83.7 → 77.9, but writer_fill_reads max grew 56.8 → 73.1 on the contended slow cores. 029 1461 → 1540. 003 falls in the same class and was flat (804 → 783).
  - **Not carved out:** 16-bit DEST was never in the domain (Perf 1's precision finding on whole-K, conv2d-026). L1-inexpressible cells (043, 001/002-class bf16 FLUX) fall back automatically.
  - **Instrumentation:** new zones `compute_rs_tilize`, `compute_rs_weight_wait`, `compute_rs_matmul` (per unit); the existing `compute_unit`, `compute_untilize_fill` and `compute_window_wait` are kept on the new path.
- **fill split** (commit 7e353a0).
  - **What it does:** on TILE-input window plans with the per-step weight multicast, the reader reads the second half of each core's first fill, handing each batch to the writer via a 16 B token CB. The writer stays the only producer of `cb_input_tiles`.
  - **Carve-out (measured regression):** plans without the multicast lockstep (009, above).
  - **Inexpressible:** a first fill larger than the tiles ring; the kernel falls back to the writer-only path.

### Whole op and guard set
All 47 golden cells, one profiled run each on chip 0: HEAD c278018 vs the final code. Changes beyond ±2.5% (µs), only cells over 32 tiles:

| Cell | HEAD | Final | Change |
|---|---|---|---|
| 008 (focus) | 153.7 | 122.7 | −20% |
| 020 | 2558 | 1550–1592 | −38% |
| 045 | 57.2 | 40.1 | −30% |
| 032 | 43.0 | 33.6 | −22% |
| 047 | 44.8 | 36.7 | −18% |
| 013 | 22.1 | 20.3 | −8% |
| 034 | 34.1 | 31.4 | −8% |
| 043 | 94.3 | 87.8 | −7% |
| 010 | 30.4 | 29.1 | −4% |

- **No-regression check:**
  - Flags on untouched paths were re-measured as 3 alternating pairs and are noise: 029 1477 vs 1485 (carved out); 041 19.9 vs 20.2; 036 73.2 vs 74.1; 012 tiles regime, 18–22 jitter.
  - 005, 027 and 030 moved −3% or less.
  - No other cell moved beyond ±2.5%.
- **Golden:** 63/63 after each graduation and on the final commit. Unit directory: 241 passed, 58 skipped.

### Remaining headroom on 008 (≈123 µs vs the 83.2 µs bar)
- **The matmul is at the FPU roofline:** compute_rs_matmul is 74 µs for 2 units, ≈17 cycles per LoFi tile-matmul against 16 ideal. 208 units on 110 cores leave ~6% imbalance.
- **What remains is serial with it on the compute threads:**
  - window tilize: 18 µs p50, 28 max;
  - fill untilize plus its wait on the fill reads: 25 µs p50, 36 max.
- **The startup weight broadcast** (29 µs, NCRISC) is hidden (weight wait 0.03 µs), but it shares the NoC with the first fill.
- **Leads:**
  - the centre tap column (j = 1, pad 1) of each panel row is exactly the input tile, already bf8. Copy it as an A page instead of untilize → tilize: −1/3 of the tilize;
  - a fill split adapted to the rowstream startup, with the broadcast and the first fill on different NoCs;
  - 009's fill-read contention tail is the blocker for extending rowstream there.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block | capability | in0 is read at consecutive tile indices from the CB front (`in0_index++` per K step); there is no per-K-step in0 index or offset hook. So it cannot read an in0 view whose rows overlap: M-tile r's K tile (i, j, c) is panel (r·s_h + i·d_h, wl, j) of a shared panel set. Wanted: an in0 index functor (or row stride < block_k) on the in0 side. | 136000 (helper-expressible per-M-tile dense A, conv2d-008); 153700 (HEAD helper, 9 K-blocks) | 122700 | kernels/gen_conv2d_compute.cpp:470 (`rs_matmul_row`; justification at :343) |
| compute_kernel_lib::tilize | capability | Same gap as Perf 1's tilize_from_window row: it tilizes only from the front of its input CB, with a wait / pop per block. Here every unique panel is tilized from an arbitrary slot inside the resident window page, at the window row stride. Wanted: a tilize taking a source address and row stride, with no CB pop. | 153700 (HEAD) | 122700 (shared with the row above; not separable) | kernels/gen_conv2d_compute.cpp:359 (`RsTilize`; unpack-pointer move at :372) |

### Summary
All 3 ideas were measured, plus their option menus. 2 graduated: rowstream (whole K + panel dedup + resident weights) and the first-fill split. 1 converged duplicate (kcol_dedup) was superseded. conv2d-008 went 153.7 → 122.7 µs (−20%), with wins on 020, 045, 032, 047, 013, 034 and 043, and no guard-set regression. The 83.2 µs bar is still not met: the matmul now runs near FPU peak, and the remaining gap is tilize / untilize compute-thread time plus fill-read contention.

## Perf 1 (tournament 3 — conv2d-017 focus, latency-bound Panoptic-DeepLab)
- Date: 2026-11-28. A third fan-out perf tournament (HEAD 4ab0dd1). `SUPPORTED` is unchanged.
- **Focus:** conv2d-017 (PERF FOCUS priority 1): (1,32,64,256) → 1024, 1×1; bf8 act / weight / out; TILE in and out; BLOCK_SHARDED; fp32 DEST, LoFi, no bias. Bar 13.72 µs (tt-metal's time).
  - Also targeted: 015 (priority 2, 3×3, bar 34.7) and 014 (priority 3, bar 23.3).
- **Result:** every focus cell now meets its bar, with output bit-identical to baseline or at identical PCC / rel-RMS.

  | Cell | Before (µs) | After (µs) | Bar (µs) | PCC / rel-RMS (after) |
  |---|---|---|---|---|
  | 017 | 23.2 | **11.9** (−49%) | 13.7 ✓ | 0.99983 / 0.0201 |
  | 015 | 41.7 | **29.0** (−31%) | 34.7 ✓ | bit-identical |
  | 014 | 24.0 | **15.3** (−36%) | 23.3 ✓ | 0.99976 / 0.024 |

- **Measurement:** device kernel ns via `--profile`, one fresh run per point. Contested cells were re-measured as 3 alternating old / candidate pairs on chip 0.
  - Ablation: `perf_experiments/_r2_tools/ablation_r3.patch` (temporary stub switches, not in the op). It adds `ABL_AREAD` for the tile-direct A copy.

### Measured breakdown (HEAD 4ab0dd1)
- **017 plan:** tiles regime, bm=1 × bn=32 × bk=8, one K-block. 64 units on the first 64 cores, row-major over the 11-wide grid, which has nothing to do with the 8×8 shard grid. A single injector multicasts the whole weight (278 KB) once.
- **Cumulative peel** (payload stubbed, synchronization kept), µs:
  - 017: full 23.1 → −output write 19.2 → −A reads 18.9 → −weight DRAM read 12.5 → −weight multicast 4.3 → −matmul 2.3.
  - 014: 24.0 → 23.6 → 23.0 → 15.3 → 5.2 → 1.3.
  - 015: 41.7 → −write 41.3 → −weight read 27.6 → −weight multicast 16.7 → −fill 16.4 → −untilize 16.2 → −tilize 14.3 → −matmul 6.9.
- **017 zones:** reader_w_mcast p50 10.7 / max 14.1 µs. Then compute ≈4.6 µs and the output write ≈4.6 µs, fully serial (one weight step, whole-unit output CB).
- **Ranked:**
  1. Weight delivery: one injector reads the whole block from DRAM and multicasts it to 64 cores. 14.7 / 18.4 / 25 µs on 017 / 014 / 015.
  2. Output write to remote shards / DRAM, serial after compute: 3.9 µs on 017.
  3. Matmul: 2–7 µs.
- **Roofline:** no DM ceiling was needed. The single injector's throughput (6.4 µs for 278 KB from DRAM, ≈33 GB/s for the multicast) is the bound, not the NoC or DRAM.

### Portfolio and verdicts (HEAD → candidate, µs; chips 1–3)

| Idea | Verdict | 017 | 014 | 015 | Domain / notes |
|---|---|---|---|---|---|
| **block2d**: tt-metal 2D split of the BLOCK shard grid | **WIN** | 23.2 → 11.9 | 24.0 → 15.4 | n/a (window regime) | 016 21.6 → 15.3. Inexpressible on the window regime, interleaved input, HEIGHT (one column). Option menu below. |
| **weight_pipeline**: finer weight steps + every step its own slot + injector's writer reads DRAM + early ack + rectangular receiver set | **WIN** | 23.2 → 14.5 | 24.0 → 16.9 | 41.6 → 28.9 | 043 −8%, 037 −8%, 044 −9%; 002 flat. |
| weight_multi_injector: G injectors, serial chain of linked multicasts | WIN, superseded | 23.2 → 19.5 | 24.0 → 19.4 | 41.7 → 29.8 | 035 80 → 58. Measured regressions: 018 +20–24%, 039 +4.5%, and the resident-weight broadcast 032 +6%. |

**block2d option menu (017):**
- The A side gathers, rather than multicasting along the row: rr 19.0, rm 19.3, mr 39.7, mm 41.6 µs. Eight concurrent row senders are 2–4× slower.
- Staging A per peer shard (one read per peer instead of per (row, peer)): rrs 15.8, rms 11.8 µs.
- Splitting the gather across both RISCs / NoCs: rms2 11.6 µs.
- An L1-sharded output (rms2_local) measured 8.7 µs. The golden runner allocates DRAM-interleaved output, so that number is not this cell.
- **Weights:** the column multicast beats per-core DRAM reads, which took 9–10 µs with 80 cores reading.
- **Row-group split** (n_parts):
  - the pure N split regressed 016 to 34.2 µs and 014 to 19.0;
  - choosing n_parts by the fewest tiles received per core gives 016 15.3 and 014 15.4, and picks the pure N split on 017.

**weight_pipeline option menu (017):**
- N-chunks alone: flat (23.1).
- Rectangular receiver set alone: flat (23.5).
- Rectangular set + bn=8: 18.4.
- Adding depth 4 and writer-side injector reads: 15.6.
- Adding early ack: 14.5.
- bn=16: 16.3; bn=4: 18.2. K-chunks at bn=32: flat (24.1 / 23.8). A rotating injector: 16.5.

**Conflict resolution:**
- block2d supersedes the other two on the BLOCK tile-direct cells (017, 014, 016).
- weight_pipeline and multi_injector rewrite the same weight-delivery stage. Combining them via a rotating injector measured worse (16.5 vs 14.5 µs).
- weight_pipeline graduated: wider wins, no raw NoC, fewer regressions. multi_injector is recorded and not graduated.

### What graduated

**weight pipeline** (commit 2a4aeac). Applies to every per-step weight-multicast plan.
- **Chunking:** a single weight step of ≥ 256 KB with one unit per core is split into 4 N-chunks (each ≥ 8 tiles wide) or else 4 K-chunks. Units are assigned n-block-aligned.
- **Slots and DRAM reads:** depth = number of steps where that fits L1. The injector's BRISC reads every step from DRAM (step 0, then the first window fill, then the rest) and hands each to the NCRISC with a 16 B token (cb 14). The NCRISC only multicasts.
- **Early ack:** receivers ack right after issuing their A reads.
- **Rectangular receiver set:** when the units leave a ragged row-major prefix of the grid, they are placed on a rectangle.
- **Carve-outs, both measured regressions:**
  - rectangle placement on HEIGHT_SHARDED input: 018 84 → 104–108 µs;
  - chunking a step under 256 KB: 044 9.8 → 11.2, 033 7.4 → 8.5.
- **Inexpressible:** writer-side reads when the steps outnumber the slots (several units per core) or there is a bias K-block. Those plans keep the reader-side reads.
- The `TT_WP_*` experiment knobs are deleted: one path.
- New zones: `writer_wl_reads`, and the opt-in `reader_w_recv_early`.

**block2d regime** (commit 07f4db7). Applies to every tile-direct cell (1×1 / s1 / unpadded, TILE in + out) on BLOCK_SHARDED input.
- **Split:** core (r, c) computes M-tiles of shard row r × an N-slice over the full K. The row-group split (m_parts × n_parts) is chosen to minimize the tiles each core receives.
- **A side:** each peer's shard rows are read whole into a staged cb_a. NCRISC on NoC1 reads its own shard and the peers to the east; BRISC on NoC0 reads the peers to the west.
- **Weights:** the top-row core of each column reads the column's slice and multicasts it down the column, followed by a semaphore.
- **Output:** compute packs one tile-row at a time, and NCRISC writes it out through the output accessor, so any output placement works.
- **Kernels:** `kernels/gen_conv2d_b2d_{reader,writer,compute}.cpp`; host side `_block2d_plan` / `_block2d_program`.
- **Carve-outs (inexpressible):** column-major shard orientation, a non-rectangular shard grid, or a footprint over the L1 budget. These fall back to the 1D tile-direct plan.
- **Untested, still on the path:** ragged K (shard width × columns > K tiles; the code handles it) and WIDTH_SHARDED does not apply (not BLOCK).
- **Tests:** `test_gen_conv2d_tile_direct.py` now expects `block2d` for BLOCK input. Two cases were added: bf16 / HiFi2 / 16-bit DEST with C_out = 100 (unaligned), and bf8 + ReLU on a 6×10 ragged grid with n_parts = 3.
- **Zones:** `b2d_a_gather`, `b2d_a_west_wait`, `b2d_out_write`, `b2d_w_read`, `b2d_w_send`, `b2d_a_west`, `b2d_w_wait`, `b2d_wait_inputs`, `b2d_matmul`.

**Deleted:** nothing beyond the experiment knobs. The 1D tile-direct path still serves HEIGHT, WIDTH, interleaved and the carved-out BLOCK cells.

### Whole op and guard set
All 47 golden cells, one profiled run each on chip 0: HEAD 4ab0dd1 vs final. Changes beyond ±2.5% (µs):

| Cell | Before | After | Change |
|---|---|---|---|
| 017 (focus) | 23.2 | 11.9 | −49% |
| 016 | 24.2 | 15.3 | −37% |
| 014 | 24.0 | 15.3 | −36% |
| 015 | 41.7 | 29.0 | −31% |
| 044 | 9.6 | 8.8 | −9% |
| 043 | 87.8 | 79.9 | −9% |
| 037 | 35.4 | 32.5 | −8% |
| 018 | 87.7 | 84.1 | −4% |
| 009 | 109.9 | 106.3 | −3% |

**No-regression check.** Flags were re-measured as 3 alternating pairs; medians, old vs final:
- 030: 122.9 vs 125.0 (+1.7%, spread 119–133);
- 041: 20.55 vs 20.76 (+1%);
- 005: 998 vs 993;
- 036 (flagged after the pipeline step): 75.5 vs 70.9.

All are noise. 012 is a HEIGHT tiles cell that neither graduation touches; its 18–22 µs jitter is known.

**Golden and unit tests:** golden 63/63 after each graduation and on the final commit. Unit directory 241 passed, 58 skipped before block2d; `test_gen_conv2d_tile_direct.py` 7/7 after it.

### Remaining headroom on 017 (11.9 µs vs 1.6 µs roofline)
- Inputs are in place by ≈3–5 µs: A gather p50 1.1 µs, weight read 1.6 µs plus the column send 1.1 µs.
- The matmul is 3.0 µs.
- NCRISC's output drain to DRAM is the tail: `b2d_out_write` p50 6.2 / max 9.4 µs, kernel max 11.7 µs.
- An L1-sharded output measured 8.7 µs, but the cell's output is DRAM.
- **Next lever:** split the output drain across both RISCs / NoCs, or write it in whole tile-rows per bank.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block | capability | in0 is read at consecutive tile indices from a row-major [m][k] block (`in0_index++` per K step). There is no in0 index functor or stride, so it cannot read A staged per peer shard ([c'][i][kl]), where K step k of row i is tile (k / sk)·mr·sk + i·sk + k % sk. That staging makes the gather one NoC read per peer instead of one per (row, peer). Same gap as tournament 2's rowstream row. | 15788–19259 (helper row-major A layouts rrs / rr / rm, conv2d-017) | 11598 | kernels/gen_conv2d_b2d_compute.cpp:60 (justification at :8) |
| ttnn.Mcast / dataflow_kernel_lib McastArgs | capability | The helper is one sender per receiver group, with a receiver-ready handshake on every step. block2d needs one single-shot multicast per grid column, all columns at once (nx injectors), into a CB that is free at program start, so there is nothing for the handshake to protect. Wanted: a "single-shot, no-handshake" multi-group mode (one sender per group, groups = grid columns). The helper path was not built for this; the measured alternatives were per-core weight reads (rr / rrs 15.8–19.0 µs) vs the raw column multicast (rms 11.8). | not built (per-core reads: 15788) | 11782 | kernels/gen_conv2d_b2d_writer.cpp:72 |

### Summary
All 3 ideas were measured, with their option menus. 2 graduated:
- **weight pipeline:** the one path for every per-step weight-multicast plan;
- **block2d:** the one path for tile-direct convs on BLOCK_SHARDED input.

1 (multi-injector) was a win but superseded, since it conflicts with the pipeline on the same stage. conv2d-017 went 23.2 → 11.9 µs, now under tt-metal's 13.7, and 015 and 014 also meet their bars. 016, 043, 037 and 044 are faster too, with no guard-set regression.

## Refinement 8 — Native ttnn.conv2d API (drop-in): signature, Conv2dConfig, raw / returned / native-prepared weights, return forms
- Date: 2026-12-01
- What was done:
  - `gen_conv2d` is now the native form: keyword-only, exactly `ttnn.conv2d`'s signature and return forms
    (output; `+ (H_out, W_out)`; `+ (weight, bias)`; both). `gen_conv2d_impl` is the op's own form, unchanged,
    and both run through one `_dispatch` (one `generic_op`). Golden / unit tests call `gen_conv2d_impl` (the unit
    tests were renamed at the import).
  - Input: `[N, H, W, C]` or flattened `[1, 1, N*H*W, C]`, ROW_MAJOR / TILE, DRAM / L1 shards, or a host tensor
    (uploaded DRAM interleaved, freed after the call). The flattened form is read in place: `_dispatch` takes the
    logical NHWC shape and the pages are the same. Input C > in_channels (padded channels) is taken with zero weight
    rows (groups = 1).
  - Weights, three forms (gated by `NATIVE_SUPPORTED["weight_form"]`): raw host OIHW (bf16 / fp32) prepared in
    the call by the op's `prepare_conv2d_weights` in `conv_config.weights_dtype`; op_prepared (what the op returned),
    recognized by a registry keyed by (buffer address, padded shape, dtype, layout) that holds the tensor, so a hit
    on an allocated entry is the same buffer; entries are dropped when the tensor is deallocated or only the registry
    still references it (ttnn.Tensor has no weakref). native_prepared: the layout is decoded by black box, once per
    call configuration: `ttnn.prepare_conv_weights` / `prepare_conv_bias` with the call's own arguments on an
    index-coded float32 tensor, read back **with its padded shape**. The native layouts keep real weights past the
    logical shape, e.g. DRAM C_in=32: logical 288 rows, data in 384. If the decoded matrix is the op's own layout
    (tap-major, C_in % 32 == 0: HEIGHT and WIDTH placements measured), the tensor is read in place, with no copy.
    Otherwise (DRAM interleaved: C_in blocks of 8 channels per kh row; BLOCK: blocks per core column; groups;
    C_in 16 / 48) it is relaid on the host once per tensor through the op's prepare, then cached by the
    native tensor. Native-prepared biases ([1, 1, 1, C_out], padded rows 0) are read in place.
  - Conv2dConfig: weights_dtype, activation (RELU; anything else raises UnsupportedAxisValue), output_layout (None
    config → TILE), padding_mode (Zeros / Replicate), deallocate_activation are honored. The rest are accepted
    hints. compute_config: the native DeviceComputeKernelConfig or a ComputeConfigDescriptor. None →
    `init_device_compute_kernel_config(arch)` (LoFi, fp32_dest_acc_en False, approx True). The native refusals
    are reproduced as RuntimeError with the native text (zero stride / kernel / channels / batch / groups,
    act_block_w_div 0, act_block_h_override % 32), probed from the native op.
  - `weight_form` is not added to the registry SUPPORTED. A registry axis must be tagged on every golden cell, and
    that adds `-weight_form=op_prepared` to every golden nodeid. The harness's no-regression check keys prior-passing
    cells by nodeid, so it would read all 63 as vanished. It lives in `NATIVE_SUPPORTED` and is gated by the native
    form only.
  - The parity unit test's module opens its device with l1_small_size 16384 (the native op needs it). The
    directory conftest now adds the module-device marker only where a module has not set its own.
- Divergences from the native op (recorded; tests read either):
  - output placement: DRAM interleaved unless memory_config. The native op's L1Full path returns L1 shards.
  - output_layout is honored. The native op's DRAM path returns TILE whatever output_layout says.
  - **a TILE output with W_out % 32 != 0 and N*H_out > 1 is returned as [N, H_out, W_out, C_out].** Its flattened
    TILE form packs pixels of different rows into one tile, which the writer does not produce. A flattened TILE input
    with W % 32 != 0 (N*H > 1) is refused with UnsupportedAxisValue for the same reason → Refinement 8a.
  - the `conv_config.shard_layout` hint for a host input is not used: the input is uploaded DRAM interleaved.
  - dilation 0 raises RuntimeError. The native op accepts it.
  - slice_config is ignored. The op streams from DRAM by itself.
- Accuracy achieved: PCC ≥ 0.99 against torch and against ttnn.conv2d (≥ 0.98 with bf8 weights) on all 44 parity
  cases (16×16 / 8×{16,32} images, C_in 16–128, C_out 64, 3×3, bias / no bias, ReLU).
- Golden test progress: slice of 8 / 63 (BLOCK bf8 pointwise, DRAM RM, TILE, depthwise bf4, regression set) passing
  through gen_conv2d_impl. The device program is untouched, so device times are unchanged.
- Swap plugin (`-p tests.ttnn.unit_tests.operations.gen_conv2d.native_swap_plugin
  tests/ttnn/unit_tests/operations/conv/test_conv2d.py`): **172 passed, 1 failed, 48 skipped** of 221.
  - The 48 skips are the test's own (`Row major layout not compatible with bfloat8_b`).
  - The 1 failure is L1: `test_conv_dram` 48×48 2904→2904 bf8 HiFi4, "Statically allocated circular buffers ...
    grow to 1671616 B". That is call 1 of Refinement 9's list, owned there.
  - No wrong values, no crashes, no refusals.
- Issues encountered:
  - native prepared weights read back by logical shape lost the rows past it. Fixed by reading the padded tensor;
    block-float tensors are widened to fp32 on the host first.
  - `ttnn.prepare_conv_bias` needs `conv_config.weights_dtype` set (bad optional access otherwise).
  - `ttnn.prepare_conv_weights` refuses bf8 weights for a DRAM input standalone. The parity test uses HEIGHT / BLOCK
    for the bf8 native-prepared cases.
- Tests added: `tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_native_parity.py` (44 cases: raw bf16
  / fp32 / weights_dtype bf8; returned weights passed back with no second preparation; native-prepared interleaved /
  height / width / block / groups 2 / C_in 16 / 48 and bf8; bias / no bias × none / ReLU; config None + compute None;
  output ROW_MAJOR / TILE × W 16 / 32; host / DRAM 4-D / flattened, RM / TILE, height-sharded inputs; all four
  return forms; deallocate_activation; the activation refusal and the 8 native argument errors with their texts).

## Refinement 8a — Flattened TILE activations / outputs whose rows are not tile-aligned (W % 32 != 0)
- Date: 2026-12-01
- What was done:
  - Input (CT `in_flat`): `gen_conv2d_common.hpp` gets `row_span(ft, n, ih)`. It returns a fetched image row's
    input tile-rows and the image column of each tile's row 0. In flat mode that is tile-row p / 32 with
    p = (n·H + h)·W + w, so t0 can be negative or not a multiple of 32. Per-image-row mode is unchanged.
    `FillTiles` now carries the image-column span, and in flat mode `fill_tiles(fx, n)` counts tiles per row.
    The writer's `fill_tiles_of`, the reader's first-fill split and placement queue (`pq_t0` replaces `pq_wt`)
    and compute's fill counts all use the one helper. untilize_into_window is gated off for flat input
    (`_uiw_applies`, static_asserts).
  - Sharded flat TILE input: the shard rows are flat tile-rows (`_shard_map`).
  - Output (CT `out_flat`): the flat M map (row_pitch 0, `_block_m(g, ...)`). `_spatial_shape` makes blocks
    whole output rows: block_h_out is a multiple of 32 / gcd(W_out, 32), or the whole image. Every block then
    starts on a 32-aligned flat pixel. The writer stores matmul tile-row mt at output tile-row q0 / 32 + mt,
    and no two blocks share a tile. tile-direct / block2d never see flat tensors (they need W % 32 == 0).
  - Native form: the UnsupportedAxisValue for a flattened TILE input with W % 32 != 0 is gone. The output is
    `[1, 1, N·H_out·W_out, C_out]` whenever N == 1 or H_out·W_out % 32 == 0.
  - Reused: the TILE fill (writer reads, compute untilize, reader placement), the RM output's flat M map, and the
    TILE-output writer loop. Added: `row_span`, two CT flags, the flat block-shape rule.
- Accuracy achieved: PCC 0.9998–0.9999 against torch on these shapes, all with flat TILE input:
  2×56×56 64→64 3×3; 1×7×7 256→128; 4×14×14 bf8 s2; 2×24×40 with replicate padding; 1×30×30 p2;
  2×15×15 2×2; 2×28×28 height-sharded. The parity test passes at PCC ≥ 0.99 against torch and ttnn.conv2d.
- Golden test progress: slice `TILE and windowed` 27/27 passing. Flag-off kernels are arithmetically
  identical to before; device time was not re-measured.
- Issues encountered:
  - Remaining divergence: N > 1 with H_out·W_out % 32 != 0 (7×7, 14×14, 28×28 at batch > 1) is still returned
    as `[N, H_out, W_out, C_out]`. Its image-boundary tiles are shared by two blocks → Refinement 8b.
- Tests added: `test_gen_conv2d_native_parity.py::test_flat_tile_unaligned`, 12 cases: W 16 / 48 / 20,
  stride 2, N 2, height-sharded flat input, RM and TILE output. The parity output-shape check is narrowed to the
  remaining divergence.

## Refinement 8b — Flat TILE output whose images start mid-tile (N > 1, H_out·W_out % 32 != 0)
- Date: 2026-12-01
- What was done:
  - Host: `_out_lead(g)` (out_flat and not `flat_output_alignable`) sets CT `out_lead` (+ `out_total_px`).
    `_block_m` adds up to one tile-row: `ceil((bh·bw + 31) / 32)`. `_spatial_shape` then allows any whole-row
    block (`_flat_rows` = 1), so the M split is no coarser than for other shapes. The descriptor assert that
    refused this case is gone, and the native form returns `[1, 1, N·H_out·W_out, C_out]` for every output.
  - Reader: lead map. `m_lead = flat start % 32`. Every gather path maps matmul row q to local pixel
    q − m_lead (rows below m_lead are never stored). So matmul tile-row mt is output tile-row start / 32 + mt.
  - Writer: interior tiles are written whole, as before. A block's first tile (rows ≥ lead) and last tile (rows
    < end) are shared with the neighbouring block, often on another core. Each block writes only its rows: per row
    half, both faces' row runs, and for bf8 also the rows' exponent bytes. The tensor's last tile is written
    whole. The two writers touch disjoint bytes, so this departs from the requirement's two options (L1 merge
    with core grouping, or a semaphore hand-off): no merge, no semaphore, and full M parallelism.
  - Reused: the flat M map, the gather loop, and the TILE writer loop. Added: one lead offset (reader), the
    row-range tile store (writer), and two CT args.
- Accuracy achieved: the new parity cases pass PCC ≥ 0.98 / 0.99 against torch and ttnn.conv2d, plus a
  per-pixel relative-error bound of < 0.1. Cases: 7×7 N8 (bf8 / bf16 / fp32 out, TILE and RM input), 14×14 N4
  C_out 96, 5×5 N3 bf8. Negative control: with the partial-tile writes dropped, all 5 fail (PCC down to NaN / 0.02).
- Golden test progress: slice `TILE and windowed` 27/27. The flag is off on every golden case, and its code is
  compiled out (constexpr), so device times are unchanged; not re-measured.
- Issues encountered: None. `--dev` (watcher NoC sanitizer) passes with the sub-16 B bf8 exponent writes.
- Tests added: `test_gen_conv2d_native_parity.py::test_flat_tile_mid_tile_images` (5 cases). The per-pixel check
  is on `test_flat_tile_unaligned` too. `w20_n2` (out_tile) now asserts `[1, 1, N·H_out·W_out, C_out]`. The
  parity / layouts / tile_direct files: 88 passed.

## Refinement 9 — L1 plan within the L1 the device leaves free: the CB overflows round 3 brought on tt-metal's conv2d tests
- Date: 2026-12-01
- What was done:
  - `free_cb_l1_bytes(device)` (`ttnn.get_memory_view(L1)`): measures from the CB base up to the lowest allocated L1
    address, within the L1 bank, which excludes L1_SMALL. Sharded inputs / outputs and any other L1 tensor count
    against it. The budget is `min(0.85 × unreserved, free)`, so every plan that fit before keeps its budget decisions.
  - `cb_l1_bytes(desc.cbs)`: the built descriptor's whole static CB set, at aligned sizes (the zero-copy shard CB
    takes none). `create_program_descriptor` checks it against the free L1 and re-plans when it does not fit:
    1. the same solve under a budget lowered by the overshoot (≥ 1/16 per step);
    2. one-batch TILE-fill rings (`Formats.shallow_fill`);
    3. for a flat TILE output, the 8b lead map on every flat output (`ConvGeometry.out_lead`: one-row blocks).
    If no plan fits, `L1PlanError` is raised on the host, before any dispatch.
  - Root cause of the 16 overflows: untilize_into_window's window page, `rows·(cols+31)+31` slots. With
    C_in 1280–4096 it reaches 1.2–1.4 MB, and it was never in the solve's footprint. It now applies only while
    its one-page CB set fits the free L1 (`_tfw_window_cbs(uiw_limit=free)`). Otherwise the plain tfw window is
    used; its footprint is the solved one minus cb_im2col_rows. The 7 clashes were the fixed budget ignoring
    the input shards.
  - Reused: the solve, `_tfw_window_cbs`, the fill-ring helpers, and the 8b lead map. Added: the free-L1 query, the
    CB-set measure, the fallback loop, `uiw_limit`, `shallow_fill`, `out_lead`, and an `L1PlanError` class.
- Accuracy achieved: the 23 calls pass check_output at their golden tolerances (bf8 / LoFi PCC-gated) at
  l1_small_size 0 / 16384 / 32768. The native c0084 flat form has PCC ≥ 0.99 vs torch.
- Golden test progress: sharded slice 33/33, interleaved slice 14/14. Plan lines of the sharded slice are identical
  to the pre-refinement code. Device times are unchanged (same programs), not re-measured.
- tt-metal tests with the swap plugin: 42/45. The 3 failures are the fp32 tt_forge_sweep calls with
  fp32_dest_acc_en=False, which hit Refinement 8's EXCLUSIONS refusal. Their L1 plan passes with fp32 accumulation
  (unit test). Probe `test_gen_conv2d_perf_probe_conv028[width]`: passes.
- Issues encountered: the native test_conv_dram (c0084) uses the flat TILE form with W_out 46. Its 32-pixel-aligned
  blocks are 16 output rows, a 5 MB window. Only the lead-map fallback with one-batch rings fits there.
- Tests added: `test_gen_conv2d_l1_plan.py`:
  - all 23 calls × l1_small 0 / 16384 / 32768;
  - 3 kinds (DRAM overflow, BLOCK clash, fp32) and golden conv2d-024 / -002 / -008, each with a 256 KB extra L1
    tensor at l1_small 16384 / 32768;
  - the native flat lead fallback;
  - a no-plan-fits case asserting the host error.
  The unit conftest leaves `device_params`-parametrized tests unmarked (they open their own device).

## Refinement 10 — The native parity gaps found by tt-metal's own conv2d tests
- Date: 2026-12-01
- What was done:
  1. **float32 with a 16-bit DEST config** (native form). The given fp32_dest_acc_en is honored and the kernel
     runs fp32 with a 16-bit DEST (PCC 0.99995). With compute_config None, fp32 x fp32 gets the native default
     (HiFi4, approx, fp32 DEST). The registry EXCLUSION still binds gen_conv2d_impl.
     `_gate_cell(native=True)` gates the fp32 activation as fp32 DEST.
  2. **deallocate_activation**: frees only an L1 input; a DRAM input stays allocated.
  3. **Fused SFPU activations**. `kernels/gen_conv2d_activation.hpp` (CT `sfpu_act`) runs on DEST after the bias
     K-block and before the final pack:
     - helper TILE out: `TileOutputPackPrep`;
     - helper RM out: the new `RmOutputPostCompute`;
     - rowstream and block2d: before `tile_regs_commit`.
     RM out with an SFPU activation turns packer L1 accumulation off (spill / reload), because L1 acc would
     leave only the last K-block in DEST. Supported: silu, gelu, sigmoid, tanh, sqrt, plus relu6, hardsigmoid,
     exp, log, abs, sign, recip, rsqrt and gelu_tanh (probed: the native op takes them). HARDSWISH is refused.
     ReLU keeps the packer ReLU. Math-thread SFPU rather than the helper's packer Activation slot: SQRT has no
     KernelActivation, and rowstream / block2d have no helper slot. The inits program only ADDR_MOD_7, which
     matmul does not use.
  4. **No L1 plan fits** (24 / 26). The binding term was the window: blocks of whole output rows (flat TILE
     output) span `(kH−1)d_h+1` rows × the whole image width × the tap slot. That is 1.6 MB for the 1k×1k
     images and 2–3 MB for the patchify folds. The new last fallback tier is narrow blocks: `block_h_out = 1`,
     `block_w_out` from W_out down to 1 (`ConvGeometry.narrow`, `_narrow_widths`). One output row is a
     contiguous flat range, which the 8b lead map stores (shared first / last tile by row range). A TILE output
     with W_out % 32 == 0 takes the flat map under narrow blocks, since its 4-D tile map is the flat map. A
     first version without that wrote whole shared tiles from several cores (PCC 0.01), caught by a forced-narrow
     probe. `TT_GEN_CONV2D_FORCE_NARROW` is a debug knob.
  5. **COL_MAJOR shard orientation**: the shard map swaps the grid's row / column roles (BLOCK) or walks the
     cores column-major (HEIGHT / WIDTH). block2d already declines COL_MAJOR.
  6. **L1-interleaved RM input**: one accessor read per stick into the slot (`stick_fill`). The DRAM bank-run
     staging assumes DRAM bank interleave, so its CB is not allocated.
  7. `test_conv2d_program_cache_keys_full_inner_dim`: failing by design (it checks the native op's
     `full_inner_dim` cache entries).
- Accuracy achieved:
  - Activations vs torch on TILE / RM out and DRAM / HEIGHT / BLOCK placements: PCC ≥ 0.99, and ≥ 0.99 vs the
    native op.
  - fp32 with a 16-bit DEST: PCC 0.99995–0.99998, rel RMS 0.0075–0.010 (fp32 DEST: 0.0012).
  - Narrow blocks: PCC 0.9999–1.0 (bf8 0.99994), per-pixel checked. Panoptic d6: PCC 0.99998.
- Golden test progress: slice of 7 cells on the edited paths (rowstream conv2d-008, RM HEIGHT relu, BLOCK TILE,
  patchify TILE, circular, WIDTH dilated) 7/7. Unit suite 437 passed / 58 skipped.
- tt-metal tests with the swap plugin:
  - the 340 previous failures: 337 pass;
  - remaining: program_cache_keys (by design) and Panoptic ASPP 2048ch d12 / d18, a one-pixel window of
    2.5 / 5.6 MB (Refinement 10a);
  - random sample of 300 previously passing tests: 256 pass, 44 skipped by the tests, 0 failed.
- Issues encountered:
  - The spec's "fp32_dest_acc_en as a hint" conflicts with `test_conv_fp32_accum_auto_default`, which requires an
    explicit False to differ from the default. The native behaviour (honor it) was implemented instead.
  - The native op refuses HEIGHT COL_MAJOR (not tested here).
- Tests added:
  - `test_gen_conv2d_activation.py`: 7 cases, regime asserted (window TILE / RM, dest16, rowstream TILE and RM,
    block2d, tiles).
  - `test_gen_conv2d_native_parity.py`: activations × 4 paths, the other native activations, fp32 dest16,
    COL_MAJOR BLOCK, L1 interleaved, deallocate on DRAM / HEIGHT, 3 item-4 shapes and forced narrow blocks.
  - `select_ids_plugin.py`: run a list of test ids from a file (ids with spaces).

## Refinement 10a — Dilated wide-channel windows that exceed L1 even for one output pixel (Panoptic ASPP)
- Date: 2026-12-01
- What was done:
  - **Dilation-compact window**, a new last L1 tier tried after every narrow tier fails, for a dilated kernel.
    The window keeps only the pixels the taps read. A block's tap span is `span = (b−1)·s + 1` per axis, and
    while `span <= d` the taps share no pixels. Window row r maps to image row `ih_base + (r / span_h)·d_h +
    r % span_h`, and column c to `iw_base + (c / span_w)·d_w + c % span_w`. The window is `kH·span_h × kW·span_w`
    slots instead of `((kH−1)d_h+1) × ((bw−1)s_w+(kW−1)d_w+1)`. The gather walks it at window dilation `span`.
  - Kernels: `gen_conv2d_common.hpp` has CT `win_compact`, the maps `win_row_off` / `win_col_off` /
    `win_run_end`, and `win_ih` / `win_iw`. `fill_extent` finds the in-image window range by search, which is
    still one range because the maps are monotone. `fill_tiles` takes its column span through the map. Every
    fill path walks image-contiguous runs or mapped columns:
    - TILE placement (`place_rows`), the HEIGHT / BLOCK / WIDTH shard row gather, the RM bank-run staging and
      the L1-interleaved stick fill walk runs;
    - the padding-mode mapped reads use the mapped columns;
    - the writer's tile reads and the first-fill split read rows through `win_ih`.
    tilize_from_window / untilize_into_window are off under compact (static_assert on both kernels).
  - Host: `ConvGeometry.compact`. `_cache_extent` gives the compact extent, `_narrow_widths` keeps widths
    whose span is at most `d_w`, and `_fill_tiles_ring` sizes the ring by the taps' image column spread.
    `_tfw_applies` is off under compact. The fallback walk gains `(narrow, compact)` tiers when
    `d_h > 1 or d_w > 1`, and `TT_GEN_CONV2D_FORCE_COMPACT` is a debug knob.
  - Reused: the narrow tier's 1-row blocks + flat lead map, every fill path, the gather. Added: the column / row
    maps and the run split.
- Accuracy achieved:
  - Panoptic ASPP swap-plugin calls: d 6 PCC 0.999999 / 0.99983 (plan unchanged), d 12 0.999999 / 0.99983,
    ch-split d 18 0.999999 / 0.99974 (threshold 0.996).
  - Forced compact on 7 fill paths × 4 dilated geometries (zeros) and × 3 padding modes, plus TILE-output bf8:
    51/51 within the golden tolerances.
- Golden test progress: 7-cell slice on the edited fill paths (TILE BLOCK / HEIGHT, RM HEIGHT / BLOCK /
  interleaved, grouped, depthwise) 7/7. Unit suite: 437 passed + 53 new. No existing plan changes: compact is
  tried only after every earlier tier fails.
- Device time (finding): Panoptic 2048 → 256 d 12 takes 1.37 ms and d 18 takes 1.28 ms on 110 cores. The blocks
  are one output row of 8 pixels, so 8 of each block's 64 matmul rows are valid. The next lever is compact blocks
  of several output rows (`span_h <= d_h`, e.g. 4 × 8). The narrow tier's lead map stores one output row per
  block.
- Issues encountered: a 4-D TILE output with W_out % 32 != 0 takes only whole-tile narrow widths, which a
  compact window (span <= d) never has. Such a cell gets no compact plan. The Panoptic shapes have W_out 64 and
  are unaffected.
- Tests added: `test_gen_conv2d_compact_window.py`:
  - forced compact: 28 zeros cases (7 paths × 4 geometries), 21 padding-mode cases, 2 TILE-output bf8 cases;
  - unforced Panoptic ASPP d 12 / 18, asserting the compact plan ran.

## Refinement 11 — Row-major output sharded along channels (BLOCK / WIDTH sharded memory_config)
- Date: 2026-12-01
- What was done: the ROW_MAJOR writer path treated an output row as one page of C_out elements. For a BLOCK
  (>1 channel shard) / WIDTH sharded RM output a page is one row of one shard. New CT arg `out_page_ch`
  (host `_out_page_ch`: shard width for channel-sharded RM output, else C_out); when it is below C_out the writer
  (`out_ch_paged`) stores each pixel's channel run as per-page pieces at page `pixel * pages_per_row + co / out_page_ch`,
  offset `co % out_page_ch`, and skips the `write_sticks_after_untilize` whole-row store. The bank-run writes are DRAM
  interleaved only (static_assert keeps them disjoint). Reused: the existing per-pixel RM run writer + output
  TensorAccessor. Added: one CT arg, one constexpr branch.
- Accuracy achieved: PCC >= 0.99 (0.98 for bf8 weights, bench 021) and per-pixel relative error < 0.1 on all 20
  repro cases (16x16 N=1 / N=2 16x16 1920->1280).
- Golden test progress: 63/63 passing
- Issues encountered: None. Paths that were right (interleaved / TILE / HEIGHT output) compile to identical code.
- Tests added: none (the queued repro `test_gen_conv2d_sharded_output.py` now passes 20/20).

## Perf 1 (tournament 4 — conv2d-009 focus, round 1 of 1)
- Date: 2026-12-01. HEAD 4c8b4f1. `SUPPORTED` is unchanged.
- **Focus:** conv2d-009 (PERF FOCUS priority 1): (1,256,512,64) → 128, 3×3, s1, p1; bf8 act / weight / out; TILE in and out; HEIGHT_SHARDED input, DRAM-interleaved output; fp32 DEST, LoFi, ReLU, no bias. Bar 41.6 µs. Every knob is in `SUPPORTED`, so the flagged config was measured as-is.
- **Result:** conv2d-009 went **106.7 → 80.0 µs (−25%)**, from 3 alternating HEAD / final pairs on chip 2 (HEAD 103.9 / 106.7 / 110.1; final 79.5 / 80.0 / 80.2). PCC 0.99976, rel-RMS 0.0243 (HEAD 0.0242). The bar is still not met.
- **Measurement:** device kernel ns via `--profile` and the golden-runner perf probe, one fresh run per point, chip 2. Tools are in `perf_experiments/_p4_tools/`:
  - `prof.sh`, `zones.py`, `percore.py`;
  - `ab.sh`, which alternates HEAD and the working tree;
  - `ablation.patch`, temporary payload stubs, never part of the op;
  - the ablation probe `tests/.../probes/test_abl_probe.py`.

### Measured breakdown (conv2d-009, HEAD, 105.9–107.9 µs)
- **Plan:** window regime, 13×32-px units (bm=13), bn=4, whole-K (nkb=1), tfw + uiw, 320 units on 110 cores (3 per core). Rowstream was off because carve-out (2) fired.
- **Unit order:** h-block fastest, so each core's fills hit about 17 different shards.
- **Zones, p50 / max (µs):**

  | Zone | p50 | max |
  |---|---|---|
  | compute_unit | 84 | 105 |
  | compute_untilize_fill (includes the wait on fill reads) | 24.6 | 45.6 |
  | compute_tilize (opt-in KB zones) | 22.7 | 23.4 |
  | writer_fill_reads | 34 | 54 |
  | writer_unit | 70 | 92 |
  | reader_uiw_token | 29 | 50 |
  | reader_w_bcast | 4.4 | — |

  The slow cores (x = 13–15, y = 5–10) are the ones waiting longest on the writer's fill reads.
- **Cumulative peel** (payload stubbed, synchronization kept), µs: full 107.9 → −output write 94.0 → −fill reads 76.2 → −untilize 68.9 → −tilize 54.9 → −matmul 20.9.
- **The 20.9 µs floor:** `writer_fill_reads` still takes 16.4 µs with no NoC reads issued (the fill loop's own instructions), plus the 4 µs weight broadcast.
- **Ranked by measured headroom:**
  1. Fill reads, 17.8 µs plus the loop.
  2. Tilize, 14 µs.
  3. Output write, 13.9 µs.
  4. Untilize, 7.3 µs.
  5. Matmul, 34 µs, already at the LoFi FPU peak: 3 × 936 tile-matmuls × 16 cycles ≈ 33 µs. No idea targeted it.
- **Data-movement ceiling, by hand:**
  - Fill: ~294 KB per core of L1-to-L1 reads, a few µs at NoC rate, so it is bound by overhead and contention, not bandwidth.
  - Output: 17.8 MB to DRAM, ~35 µs at ~512 GB/s, which hides under compute.

### Portfolio and verdicts (009, HEAD → candidate, µs; chip 2)

| Idea | Verdict | 009 | Domain / notes |
|---|---|---|---|
| **big_units**: solver prices the tile-granular TILE-input fill and offers the fewest-fill-tiles shape | **WIN** | 108.8 → 83.1 (3 runs) | Host only. Picks 5×128 (2 units per core); carve-out (2) no longer fires, so rowstream applies. Of the golden cells, only 009's plan changes (all 47 plans diffed). Option menu below. |
| shard_local: unit placement for local HEIGHT-shard reads | **NULL** (locality) | column-major vs w-fastest within ~3% once fills are decoupled | Found the slow-core cause: the writer issues the next fill only after draining the previous output on the same NoC1. Side win: the reader takes fills ≥ 1 plus the rowstream waiver, 107.9 → 76.5–77.4. Conflicts with out_drain (same stage) and not graduated (see aggregation). |
| fill_loop: cut the writer fill loop's RISC cost | **NULL / REGRESSION** | segment walk 108.4 → 115 (+5%); +TRID +14%; GB=1 −2.6% | Issuing the background fills faster deepens the NoC-contention tail. GB=1 regressed 041 by +5.4%. Not graduated. |
| **out_drain**: drain on the reader on NoC1; writer reads fills on NoC0 | **WIN** | 107.3 → 92.5 | 043 −14.8%, 047 −15.7%, 045 +3.2%. Drain on the reader but on NoC0: 152 µs. Forced onto fill-less plans: 003 +45%, 005 +50%, 002 +18%, so those keep the writer drain. |
| centre_tap: centre-tap A tiles taken straight from input tiles | **NULL / REGRESSION** | K-blocked 107.9 → 115.9; forced rowstream flat (118.6 → 119.1) | compute_tilize 22.7 → 16.1, but the fill-read tail grew. 008 flat (122.9 → 122.3). Bit-identical. Not graduated. |

**big_units option menu (009)**, units per core in brackets; K-blocked whole-K vs rowstream, µs:

| Shape | K-blocked whole-K | rowstream |
|---|---|---|
| 13×32 [3] (HEAD) | 108.8 | carved out |
| **5×128 [2]** | 83.5–84.4 | **83.1** |
| 10×64 [2] | 85.0 | 94.7 |
| 20×32 [2] | 90.5 | 91.7 |
| 10×128 [1] | 194 (whole K does not fit) | 85.6 |
| 5×256 [1] | — | 101.8 |
| 5×64 [4] | 113–116 | 107 |

**shard_local option menu (009)**, with the reader doing fills ≥ 1 and the rowstream waiver:

| Variant | µs |
|---|---|
| 13×32 | 76.9 / 77.4 |
| 5×64, forced | 72.6 |
| 4×64, forced | 73.1 |
| 7×32 | 78.4 |
| 6×64 | 79.8 |
| 5×128 | 81.6 |
| Reader does every fill | 91.7 |
| Fills ≥ 2 on the reader | 95–96 |

**Precision:** no option trades precision. The compute config is the user's (fp32 DEST, LoFi, bf8). out_drain, fill_loop and centre_tap are bit-identical. big_units / rowstream gives PCC 0.99976 and rel-RMS 0.0243 vs 0.0242.

### Aggregation (combinations measured in the op, 009, µs)
- big_units alone: 82.8.
- **big_units + out_drain: 79.4 / 79.9, then 79.5–80.2 on the final A/B.**
- out_drain + rowstream waiver at the HEAD shape: 13×32 81.7, 4×64 81.3, 13×32 without rowstream 92.3.
- shard_local (fills ≥ 1 on the reader + waiver) at 13×32: 76.9 / 77.4, and 72.6–73.1 at forced shapes the solver does not choose.
- shard_local's reader fill at big_units' 5×128: 81.6 (flat vs 82.8).

**Choice.** shard_local and out_drain rewrite the same stage, which RISC and NoC carry the fills vs the drain, so only one can be the path.
- shard_local is ~3% faster on 009 alone (the noise edge). Its domain is narrow: TILE uiw plans with ≥ 3 units per core, so 009 alone among the golden cells.
- out_drain also wins 043 and 047 by 15–16%.
- So big_units + out_drain graduated. shard_local's measured 72.6–77.4 is the lead for a next round: re-split fills and drain under the big_units solver.

### What graduated (one path each)

**big_units (extent solve)** — `gen_conv2d_program_descriptor.py`
- **New:** `_tile_fill` and `_fill_tiles_total` (:358), the whole input tiles each fill reads.
- **`_spatial_shape` → `_spatial_shapes`** (:376) returns the pixel-metric shape plus, for TILE-input window plans, the fewest-fill-tiles shape.
- **`_solve`** adds the fill term and, for non-multicast TILE-fill plans, the per-unit `UNIT_OVERHEAD_COST` term:
  - fill term = fills per core × tiles per fill × `FILL_TILE_COST` (8.0, :814; from zones, ~85 ns per fill tile vs 12.6 ns per tile-matmul);
  - without the per-unit term, the pick flips back to 13×32 between `FILL_TILE_COST` 4 and 8.
- **Domain:** every window solve. The two shapes are candidates, and the cost model decides. No carve-out.
- **Plan changes:** on the golden cells only 009's plan changes. 008 keeps 5×32 because the pixel shape stays a candidate; wider shapes there measured 151–197 vs 123.7 µs.
- **Unit-test plans that changed** (all correct): three tiny TILE layout cells moved off the weight multicast, and one L1-overflow case moved bk 5 → 10.
- **Deleted:** the single-shape `_spatial_shape`.
- **Thin margin:** the solve still prices a per-unit weight re-read that later becomes resident. With that term at zero, 5×128 still wins, by about 1%.

**out_drain (output drain placement)**
- **Kernels:** the writer's per-unit drain body moved verbatim into `kernels/gen_conv2d_drain.hpp` (`out_drain::drain_unit`). Both RISCs call it, selected by CT `drain_on_reader`:
  - writer: `gen_conv2d_writer.cpp:340`;
  - reader: `gen_conv2d_reader.cpp:346`, with the `reader_drain` zone.
- **Rule** (host, `gen_conv2d_program_descriptor.py` "Output drain placement"), for TILE-input window plans (the writer reads fills there):
  - with uiw: the reader drains each unit after its K-blocks (1);
  - without uiw but with a whole-unit output CB: the reader drains unit u−1 after unit u's first K-block (2);
  - in both cases reader and writer swap NoCs (reader NoC1, writer NoC0), and the weight multicast follows the reader's NoC (`_weight_mcast_cfg`).
- **Everything else** keeps the writer drain. Plans without fill reads have nothing to separate; moving the drain there measured 003 +45%, 005 +50%, 002 +18%.
- **Inexpressible:** the streamed reader drain without uiw deadlocks (hung on 047), so order (2) is used. With neither uiw nor a whole-unit output CB there is no reader-drain order; no golden cell hits this.
- **Carve-out, measured regression:** plans whose reader re-reads non-resident weights from DRAM every unit, with no multicast (`reader_reads_weights`, :1704). conv2d-041 (depthwise, 200 bands, nkb=2) went 18.8 → 28.0 µs (+49%) with the reader drain. It is back to HEAD after the carve-out: 20.5 / 20.6 / 20.8 → 19.9 / 20.5 / 20.6.
- **Not carved out:** conv2d-045, +3.0% (40.0 / 40.0 vs 41.2 / 41.2 / 41.3). This is at the stated 2–3% noise band and is not a material regression. The out_drain agent saw +3.2%; it is recorded here as an honest small cost.
- **Instrumentation:** the new `reader_drain` zone. `writer_first_wait` stays on the writer-drain path, and the other zones are unchanged.

### Whole op and guard set
All 47 golden cells, one profiled run each on chip 2, HEAD vs final before the 041 carve-out. The carve-out returns those plans to HEAD's drain. Changes beyond ±2.5%, µs:

| Cell | HEAD | Final | Change | Re-measure |
|---|---|---|---|---|
| 009 (focus) | 99.1 | 80.6 | −18.6% | A/B: 106.7 → 80.0 |
| 047 | 36.7 | 30.7 | −16.5% | A/B: 36.6 → 30.6 |
| 043 | 80.7 | 69.2 | −14.2% | A/B: 80.6 → 68.9 |
| 024 | 281 | 267 | −5.1% | untouched plan, noise |
| 012 | 20.6 | 19.7 | −4.3% | tiles regime, known jitter |
| 020 | 1643 | 1583 | −3.6% | — |
| 030 | 130.2 | 126.8 | −2.6% | — |
| 041 | 18.8 | 28.0 | +48.8% | carved out, now flat (above) |
| 040 | 29.2 | 30.4 | +4.3% | A/B medians 29.37 vs 29.81, one 34.6 outlier; noise |
| 029 | 1470 | 1529 | +4.1% | A/B 1482 vs 1474 medians; noise |
| 045 | 40.0 | 41.3 | +3.3% | A/B +3.0%, at the noise band (above) |

- Every other cell over 32 tiles moved within ±2.5%.
- 008 stayed at 123.2, flat. It is on rowstream and uiw, so it takes reader drain (1), which is neutral there.

**Golden and unit tests:** golden 63/63 after the graduation and again after the 041 carve-out. The unit directory, including `test_gen_conv2d_l1_plan.py` and `test_gen_conv2d_native_parity.py`, gave 510 passed, 58 skipped both times.

### Remaining headroom on 009 (80 µs vs the 41.6 µs bar)
- **Zones** (final, 5×128, 2 units per core):
  - compute_unit p50 68 / max 79;
  - compute_rs_matmul 37 µs on every core, so the matmul is at peak;
  - compute_rs_tilize p50 15 / max 28; TRISC0 is a flat 10.4, so the slow cores' math/pack wait;
  - reader_drain p50 53 / max 66.
- **Leads:**
  - the shard_local fill/drain split under the big_units solve (72.6–77.4 measured on the old shape);
  - an extent model that prices the fill/drain topology;
  - the output drain to DRAM: ~35 µs of the aggregate DRAM floor, now on the reader.

### Helper bypasses — none
Both graduations are host planning plus dataflow-RISC re-placement of existing code. No helper was bypassed and no raw LLK was added. The NoC choice is an explicit `DataMovementConfigDescriptor`; its measured reason is that the drain on NoC0 took 152 vs 92.5 µs.

### Summary
All 5 ideas were measured.
- **Graduated (2):** big_units (the extent solve prices the TILE-input fill) and out_drain (the reader drains on NoC1, fills on NoC0), with one measured carve-out (041).
- **Null (3):** fill_loop and centre_tap, plus shard_local's locality hypothesis. shard_local's reader-fill finding was a win superseded by out_drain on the same stage.
- **Results:** conv2d-009 106.7 → 80.0 µs (−25%), 043 −14.5%, 047 −16.4%. No guard-set regression beyond 045's +3.0% at the noise band.
