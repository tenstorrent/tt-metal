# Operation Requirements: conv2d_nhwc

## Definition
- **Formula**: `out[n,ho,wo,co] = act( bias[co] + Σ_{i<kH, j<kW, c<C_in/G} x_pad[n, ho·s_h + i·d_h, wo·s_w + j·d_w, g·C_in/G + c] · w[co, c, i, j] )`, with `g = co // (C_out/G)`. `x_pad` is padded according to `padding_mode`; `act` ∈ {identity, ReLU}.
- **PyTorch Reference**: `eval/golden_tests/conv2d_nhwc/helpers.py::pytorch_conv2d_nhwc` (NHWC → NCHW, `F.pad(mode=padding_mode)`, `F.conv2d`, bias, optional ReLU, back to NHWC).
- **Import Path**: `from ttnn.operations.conv2d_nhwc import conv2d_nhwc, prepare_conv2d_weights, prepare_conv2d_bias, default_compute_kernel_config`
- **Function Signature**:
  `conv2d_nhwc(input_tensor, weight_tensor, kernel_size, *, out_channels, bias=None, stride=1, padding=0, dilation=1, groups=1, padding_mode="zeros", activation=None, output_dtype=None, output_layout=None, memory_config=None, compute_kernel_config=None) -> ttnn.Tensor`.
  `prepare_conv2d_weights(torch_weight, *, input_shape, kernel_size, stride=1, padding=0, dilation=1, groups=1, input_dtype, input_layout, input_memory_config, weight_dtype, device)` takes the same keyword set as `prepare_conv2d_bias(torch_bias, ...)`.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape (verifier).** The first perf-flagged target, conv2d-001 (bf16 / bf16 / bf16, RM in and out, DRAM interleaved, `fp32_dest_acc_en=True`, HiFi4, no bias), is **already fully inside Phase 0 SUPPORTED**. So the anchor rule puts no constraint on Refinements 1–2, and the generality refinements are ordered hardest-first. The order is: 1) channel-sliced sharding (a cross-core scheme-change); 2) TILE layout + block-float + ReLU (a layout rewrite of the data-access boundary); 4) HEIGHT sharding + padding modes (local sharding, and a coordinate-map knob that must be added once, across every gather path built by then). Perf refinements sit on the 2:1 cadence (3), then fill the tail once generality is exhausted (5, 6, 7). Every perf target is a `# attention: PERF FOCUS` case, taken in file order and grouped by shared lever.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype / weight_dtype / output_dtype**: [float32, bfloat16] each, mixed allowed
- **SUPPORTED layout / output_layout**: [ROW_MAJOR]
- **SUPPORTED memory_layout**: [INTERLEAVED] (DRAM buffers only)
- **SUPPORTED op-specific axes**: fp32_dest_acc_en ∈ {True, False}; bias_mode ∈ {with_bias, no_bias}; padding_mode = zeros; activation = none
- **SUPPORTED shape-derived axes**: all values of channel_alignment, kernel_mode, stride_mode, groups_mode, dilation_mode
- **EXCLUSIONS**: `{dtype: float32, fp32_dest_acc_en: False}` (permanent)
- **Regimes**: R1 window-cache gather, R2 direct gather (non-overlap, or overlap fallback), R10 occupancy n-split
- **Cores**: full grid (110 / 110 on every golden cell); flat unit list `(m_block, band, n_block)`
- **Compute config**: honored verbatim. `default_compute_kernel_config()` = HiFi4, fp32_dest_acc_en=True. With fp32 DEST, the partials CB is `UnpackToDestFp32` (verifier fix).
- **Golden baseline**: 11 / 11 in-scope cells pass. 36 xfail_expected, 0 loud (`verifier_report.json`).

### [x] Refinement 1 — Channel-sliced shard placements: BLOCK_SHARDED + WIDTH_SHARDED

**Goal**: add `ttnn.TensorMemoryLayout.BLOCK_SHARDED` and `ttnn.TensorMemoryLayout.WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`, consumed natively from the L1 shards. This is the op-design regime R8 (BLOCK), with WIDTH as its one-pixel-band instance (R9 option A).
- Grid rows own pixel bands and grid columns own C_in slices.
- The reduced C_in axis is closed by **gathering the activation's C_in slices along the grid row** (row multicast).
- Each core computes its pixel band × its C_out slice.
- Window halo rows at pixel-band boundaries are read from the neighbouring grid row's shard. The input is immutable during the op, so this is a plain remote read with no semaphore.

WIDTH_SHARDED is the same topology with a single grid row (all pixels, a K split closed by the all-gather). Pick between option A (gather activation) and option B (per-core partials + reduce-scatter) using the design's `C_in·e` vs `C_out·4` byte comparison. If B wins for WIDTH, build B for WIDTH only.

**Verifier notes**:
- **Scheme-change, stands alone:** the cross-core topology (row gather + column halo) *is* the work. No implementation skill covers cross-core sharding. Topology contract: `ttnn.Mcast` + `McastArgs` (`mcast/kernel/mcast_args.hpp`) for the row gather; remote shard reads through the sharded buffer's address map for the halo.
- **Native shard use, mandatory:**
  - Each core's own shard is consumed in place: back the window / panel source on it with `ttnn.cb_descriptor_from_sharded_tensor`. Never re-read it through a `TensorAccessor` as if it were interleaved. Never `ttnn.to_memory_config` / `sharded_to_interleaved` in the entry point (prompt MUST).
  - Derive the work split from `input_tensor.shard_spec()`. The golden suite builds its shard specs with `eval.sharding.auto_shard_config`.
  - Output placement is the op's choice when `memory_config=None`.
- **`prepare_*` must change with it.** `gather_align` becomes `ttnn.get_l1_alignment()` for sharded inputs, which changes `lead[b]` / `tap_stride`. The per-column C_in slice may also not be a multiple of 32: conv-021 is 1920 / cols; conv-041 is depthwise C_in = 200. Keep `conv_geometry()` the single source for `prepare_*` and the op.
- **Build it performantly:** fill the shard grid, and batch both dataflow halves (per-K-block barriers, per-tile-row writes). Several BLOCK cells are perf-flagged (conv-014..017, latency-bound).
- **Hardest-first:** the halo read built here is reused as-is by Refinement 4 (HEIGHT_SHARDED, the one-column instance). The dtype / layout axes of the BLOCK golden cells arrive later, in Refinement 2, as extensions of this path.
- **Golden surface:**
  - conv2d-028 (BLOCK, bf16 RM, fp32 output, with_bias) becomes supported_pass here.
  - These BLOCK / WIDTH cells stay `xfail_expected` on other axes until R2 / R4: 014–017, 021, 039, 041, 045 (BLOCK) and 042, 046 (WIDTH).

**Done when**:
- Both values are in `SUPPORTED["memory_layout"]` and conv2d-028 passes.
- New unit tests on bf16 and fp32 RM pass for both placements. They must cover a 3×3 window whose halo crosses pixel-band (grid-row) boundaries, a 1×1, a C_in slice that is not a multiple of 32, and a grouped and a depthwise geometry on a sharded input.
- The acceptance suite is green and all three loud verifier categories are 0.

### [x] Refinement 2 — TILE layout, block-float dtypes and fused ReLU (the Panoptic-DeepLab form)

**Goal**:
- Add `ttnn.TILE_LAYOUT` to `SUPPORTED["layout"]` and `SUPPORTED["output_layout"]`.
- Add `ttnn.bfloat8_b` and `ttnn.bfloat4_b` to `SUPPORTED["dtype"]`, `SUPPORTED["weight_dtype"]` and `SUPPORTED["output_dtype"]`.
- Add `"relu"` to `SUPPORTED["activation"]`.

All of it must work on every placement path that exists at that point: interleaved R1 / R2, and BLOCK / WIDTH from Refinement 1. Cells that fail out of the box for structural reasons (most likely block-float output with non-tile-aligned C_out, e.g. conv-012's C_out = 19) go to `EXCLUSIONS`, not to a refinement of their own.

**Implementation skill**: /memory-layouts, /numeric-formats-metal

**Verifier notes**:
- **TILE input is design regime R12.** The window / panels become compute-produced: input tile-rows are untilized on device into the RM window. Block-float bytes cannot be sliced per pixel stick over the NoC.
- **TILE output** is `LastBlockTarget::Out` (TileRowMajor) plus a tile writer. Keep `reblock_and_untilize` only for RM output.
- **ReLU** is a knob-turn: packer ReLU on the final pack (`OutWithRelu` for TILE output; on the last K-block's pack or the untilize pack for RM output).
- **Weight-only block-float** is a CB-format change in `prepare_*` and `cb_weight_tiles`. It alone unlocks conv-027 (interleaved). `prepare_*` must emit the new weight dtypes with the same banded layout.
- MUST NOT call `ttnn.to_layout` / `tilize` / `untilize` in the entry point (prompt rule). There is no partial-tick wrapper escape hatch for this op. The block-float activations cannot be RM, so a host wrapper would not even be expressible.
- `bfloat4_b`'s tolerance in `helpers.TOLERANCES` is provisional. If bf4 cells fail on precision, record PCC / RMS rather than excluding them.
- Keep the `UnpackToDestFp32` partials tag and the fp32-DEST partials format.
- The design's R6 (packed narrow-C_in K, for conv-043's C_in = 3 patchify) is a waste-removal item, not needed for correctness. Tap-padded K already runs it correctly. Note it for Refinement 7 if needed.
- **Golden surface:**
  - With R1 landed: 014–017 (BLOCK, bf8, TILE, relu), 021, 027, 039, 043, plus 041 and 042 where padding is zeros.
  - Cells that still need HEIGHT_SHARDED or a padding mode stay `xfail_expected` until Refinement 4.

**Done when**:
- The listed axis values are in SUPPORTED, and every golden cell whose axes are now all supported passes (or sits in a documented structural EXCLUSION).
- The skill's precision-matrix unit tests pass on interleaved and on BLOCK / WIDTH placements.
- The acceptance suite is green and the loud verifier categories are 0.

### [x] Refinement 3 — Speed up the perf-flagged FLUX interleaved 3×3 profile (conv2d-001)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags conv2d-001 as the first mandatory perf target. It is `(1, 258, 512, 256) → 256, 3×3, stride 1, pad (0,0,1,1)`, bf16 / bf16 / bf16, ROW_MAJOR, DRAM interleaved, HiFi4, `fp32_dest_acc_en=True`, no bias. Bar: device time ≤ **1331.5 µs** (70% of the 932 µs roofline). Now: **2229 µs** (0.42 of roofline). Optimize this exact config; no SUPPORTED change.

The current plan is R1 window, `block_h_out=13 × block_w_out=32` (13 M-tiles), `block_n_tiles=4` of 8, `block_k_tiles=8` of 72, 9 K-blocks, 1×4 subblocks, 640 units on 110 cores (5.8 per core).

The region is **K-accumulation**:
- Every unit spills and reloads its 52 fp32 partial tiles 8 times.
- Since the verifier's precision fix, the reload goes straight to DEST (`UnpackToDestFp32`). That fix cost 3–19% on the many-K-block cells (conv-004 3724 → 4403 µs, conv-007 984 → 1162, conv-019 3959 → 4893, conv-025 8037 → 9618).

Relevant levers from `ttnn/ttnn/operations/examples/master.md`:
- **Lamp L1, packer L1 accumulation** (`eltwise_l1_vs_dest_accumulate`, 5× on the accumulator traffic). It removes the reload entirely and is lossless.
  - The parked `PACKER_L1_ACC` knob gave wrong results / Inf with `LastBlockTarget::Interm` and `out_buf == interm_buf`.
  - It needs a separate interm region, or the caller-owned / TileRowMajor layout the helper documents.
- **Fewer, coarser K-blocks** (`compute_block_size`), co-tuned with the L1 budget fraction and buffer depths.
- **Lamp L9:** reconfig elision between tilize and matmul.
- **Lamp L2 / L5:** overlap at the unit boundary.

**Done when**:
- Measured device-ns on conv2d-001 improves toward the 1331.5 µs bar.
- Its accuracy is not worse than now (rel-RMS ≈ 0.0011). Do not trade the fp32 accumulation precision back.
- The golden suite is green.
- There is no regression across the config-spanning guard set: one representative per kernel path × layout × placement:
  - R1 window 3×3, bf16 fp32acc (conv-003)
  - R2 direct 1×1 (conv-005)
  - with-bias + fp32 output (conv-029)
  - bf16 DEST and fp32 activation (acceptance geometries)
  - one BLOCK and one WIDTH cell from R1, and one TILE / bf8 cell from R2

Expected to also recover conv-004, 007, 019 and 025.

**Outcome**:
- **conv-001**: 2206 → **1563 µs** (0.71×, 0.60 of roofline). Bar 1331.5 not reached. rel-RMS 0.00107, unchanged. Golden and unit suites green.
- **Also recovered**: conv-004 4426 → 2712, 007 1162 → 766, 019 4893 → 3582, 023 8853 → 4909, 025 9729 → 7866, 028 934 → 680, 016 71.5 → 36 µs. No guard cell is slower outside the ~2% noise band.
- **Levers**: (1) packer L1 accumulation, fixed: the helper leaves L1-acc armed, which corrupted the next tilize. This alone was 2213 → 2083. (2) R4 weight multicast with lockstep padding steps, plus a mcast-aware extent solve. The multicast is gated on weight-dominated plans, because on 1×1 / small-C_out cells the lockstep cost 7–10%.
- **Ablations**: before R3 the binding stages were the weight DRAM re-read (377 MB, −512 µs when stubbed) and the matmul. Now, at the chosen plan (2,32,8,24), stubbing weight delivery saves ≈300 µs and stubbing the matmul saves ≈230 µs; with every payload stubbed the floor is ≈610 µs. That floor is window halo / activation DRAM traffic plus the output write, with unit fill/drain not overlapped.
- **Remaining bottleneck**: per-core NoC ingress of the multicast weights (`mcast_units × W_band` ≈ 22 MB per core at bm=2), balanced against the activation halo at larger bm. A rotating injector measured flat, so the injector's DRAM read is not the bound.
- **Next steps**:
  - weight residency per n-group, so a core never re-receives the band (needs a 2-D split);
  - a double-buffered window, overlapping the next m-block's fill with compute (lamp L2 / L5);
  - `dst_full_sync_en`-style larger subblocks for matmul efficiency.

  Not done here: each is a scheme change beyond this refinement's budget.

### [x] Refinement 4 — HEIGHT_SHARDED placement + reflect / replicate / circular padding

**Goal**:
- Add `ttnn.TensorMemoryLayout.HEIGHT_SHARDED` to `SUPPORTED["memory_layout"]` (design regime R7).
- Add `"reflect"`, `"replicate"`, `"circular"` to `SUPPORTED["padding_mode"]`.

**Verifier notes**:
- **HEIGHT_SHARDED is local sharding.**
  - Each core holds whole pixel rows with all channels. Its shard **is** the window: back it with `ttnn.cb_descriptor_from_sharded_tensor`, zero-copy, never a `TensorAccessor` re-read of the own shard.
  - The `(kH−1)·d_h` halo rows come from the neighbour shards via the remote-read path Refinement 1 built (the one-column instance).
  - The per-core block is the whole shard's output band (sharded block-size default), sub-chunked only under measured L1 pressure.
  - There is no dedicated skill for placement, so do not use `/memory-layouts`.
- **Padding modes** are a knob-turn on the out-of-bounds coordinate map.
  - Replace the zero copy with a read of the mapped in-bounds coordinate: reflect `−x` / `2(W−1)−x`, replicate clamp, circular `mod`.
  - Do it inside the gather (prompt "prefer"), once, in **every** gather path: the interleaved window fill and staging, R2 direct, the BLOCK / WIDTH halo, and the HEIGHT halo.
  - On sharded inputs a mapped coordinate can live in a **non-neighbour** shard: circular wraps the image, and reflect at an image edge in a band shard. Use the same remote-read path.
- Every SUPPORTED dtype / layout from Refinement 2 must work on the HEIGHT path. The Panoptic high-perf cells conv-008, 009, 012 and 013 are HEIGHT + TILE + bf8 + relu. Use structural `EXCLUSIONS` only, never for OOM or precision.
- **Build it performantly:** conv-002, 006, 010 and 011 are perf-flagged HEIGHT cells, and Refinement 5 optimizes conv-002 directly on this path.
- **Golden surface:** after this refinement every golden case is reachable:
  - 002, 006, 008–013
  - 018, 024, 026, 030–038
  - 040, 044 (HEIGHT)
  - 045 (BLOCK + reflect), 046 (WIDTH + replicate), 047 (interleaved + circular)

**Done when**:
- `SUPPORTED` reaches `TARGET` on every axis.
- All 47 golden cells pass. Any `supported_fail` left is `OOM` / `numerical-precision` and is named in a follow-up `Refinement 4b`. `xfail_expected` is 0, apart from documented structural EXCLUSIONS.
- Unit tests cover each padding mode on interleaved and on a sharded placement, including circular across shard boundaries.
- The acceptance suite is green and the loud categories are 0.

### [x] Refinement 5 — Speed up the perf-flagged FLUX HEIGHT_SHARDED profile (conv2d-002): weight read-once + multicast

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags conv2d-002 as the next mandatory perf target. It is `(1, 130, 256, 256) → 512, 3×3, pad (0,0,1,1)`, bf16, RM, HEIGHT_SHARDED, HiFi4, `fp32_dest_acc_en=True`. Bar: device time ≤ **665.8 µs** (70% of the 466 µs roofline). conv2d-006 is the same shape with C_out = 256, bar 332.9 µs, and shares the lever. No SUPPORTED change.

The weight is a **reuse-shared operand**: it does not vary along the pixel split. Every core re-reads its band's weights per m-block. That is the largest DRAM term in `l1_ledger.md` (conv-001: ≈ 300 MB of weight reads for a 1.2 MB weight; conv-003: ≈ 127 MB). The ledger's cheapest-traffic split, design row R4, is still deferred without a positive reason.

Build the read-once + multicast variant:
- one injector reads weight K-block k and sends it to every receiver's `cb_weight_tiles` slot, using `ttnn.Mcast` + `McastArgs` (catalog `mcast_topology`, `shared_input_reuse`; ⭐⭐⭐ T3, a whole phase on its own);
- lockstep needs equal per-core unit counts, so ragged cores run receive-only units.

Validate by building the variant and measuring device-ns, not by a remove-one-stage ablation.

**Done when**:
- Measured device-ns on conv2d-002 (and conv-006) improves toward the bar, and the golden suite is green.
- There is no regression across the guard set: one per kernel path × layout × placement. That means interleaved R1 (conv-001) and R2 (conv-005), HEIGHT (conv-002), BLOCK (conv-028), WIDTH, and TILE / bf8 (conv-008).
- Interleaved conv-001 / 003 / 004 are expected to improve as well. Report them.

**Outcome**:
- Measured: conv-002 751.9 → 684.5 µs (0.91×, bar 665.8) and conv-006 409.1 → 389.1 µs. Every multicast cell got faster or stayed flat: conv-001 1556 → 1494, conv-004 2712 → 2538, conv-028 679 → 587, conv-023 4895 → 4108. conv-003 runs per-core reads; its plan and code are unchanged.
- Levers:
  - The read-once multicast already existed (Refinement 3). It now gets a solved weight depth (2 or 3).
  - A lockstep cost model: each step costs max(compute, delivery), plus the last unit's output drain. It moves conv-002 from bm 5 to bm 2.
  - First-core injectors.
  - Prefetch and receiver groups are parked as live knobs (both measured flat).
- Bottleneck now: at conv-002's plan, weight delivery (524 µs with the matmul stubbed) and the matmul (≈ 546 µs ideal) are balanced. One injector pushes each 256 KB step in ≈ 11.6 µs (≈ 3.2 µs + 30 GB/s).
- Next, not done: two concurrent injectors each multicasting half a K-block. This needs a split ack/wait receive in the mcast helper; with the current combined call, two cross-sending channels deadlock. A dedicated non-computing injector could be path-gated (conv-001 −4%, conv-002 +2%).

### [x] Refinement 6 — Speed up the perf-flagged DRAM-bound pointwise profile (conv2d-005)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags conv2d-005. It is `(1, 512, 1024, 256) → 128, 1×1`, bf16, RM, DRAM interleaved, HiFi4, `fp32_dest_acc_en=True`, and DRAM-bound by the roofline. Bar: **1123.7 µs** (70% of 786.6 µs). Now: 1850 µs (0.43). No SUPPORTED change.

It runs R2 direct gather with `block_w_out=512` and `block_m_tiles=16`. Each pixel is one 512 B DRAM read with a barrier per K-block, and writes are per pixel stick. Small-read DRAM efficiency is the likely bound. The implementer measured exactly this cliff on R1's window fill and fixed it with bank-run reads: pages `p, p+B, …` are contiguous in one DRAM bank (`cb_window_staging`).

Relevant levers (several ⭐⭐ T2 from `master.md`, so one phase can try more than one):
- bank-run reads for runs of consecutive pixels in R2 (s_w = 1, contiguous output row);
- `trid_double_issue` / keeping more bytes in flight;
- `bank_stagger`;
- the writer side's per-stick writes (`noc_placement`).

conv-022 (1×1, 0.27 of roofline) shares the path.

**Done when**:
- Measured device-ns on conv2d-005 improves toward the bar, and the golden suite is green.
- There is no regression across the guard set: interleaved R1 3×3 (conv-001), R2 non-overlap strided / patchify, HEIGHT, BLOCK, WIDTH, and TILE / bf8 representatives.

**Outcome**: conv2d-005 went from 1845.6 to 1084 µs (median of 3 runs), under the 1123.7 µs bar (0.73 of the roofline). The pointwise cells sharing the path also moved: conv2d-022 4676.8 → 1640 µs, conv2d-027 1271 → 517 µs. Two levers did it. (1) The bank-run pointwise gather: the m-block's rows are ordered bank-major, so the reader fetches each bank's pages of the block as one run (8 KB pieces, round-robin over the banks), and the writer stores each group with one write per 4-tile-row batch. (2) Resident weights: the per-unit re-read of 64 MB of weights is gone. The op is now DRAM-throughput-bound. Ablations before the resident-weight lever: reader-only 866 µs (about 300 GB/s), writer-only 600 µs (about 220 GB/s), compute-only 411 µs. With reads and writes sharing DRAM, the op moves about 360 GB/s against a 512 GB/s peak. Next I would try splitting the DRAM reads across both NoCs (half the bank groups issued from BRISC, or `DM_DYNAMIC_NOC`) to cut the link congestion near the DRAM columns. I did not try it here: it needs a second producer into `cb_im2col_rows` (a semaphore handshake) or a NoC-mode change, and the bar was already met.

### [x] Refinement 7 — Speed up the perf-flagged Panoptic-DeepLab profile (conv2d-008, conv2d-009; then the latency-bound 010–017)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags the Panoptic-DeepLab cells, which run bf8_b / bf8_b / bf8_b, TILE in and out, LoFi, `fp32_dest_acc_en=True`, ReLU:
- conv2d-008 `(1,128,256,256) → 256 3×3`, HEIGHT, bar **83.2 µs**;
- conv2d-009 `(1,256,512,64) → 128 3×3`, HEIGHT, bar **41.6 µs**;
- then the latency-bound flagged cells 010–017, each timed against its `expected_device_us` (tt-metal's measured time).

Optimize those exact configs; no SUPPORTED change. At LoFi the matmul is cheap, so the fixed per-K-block and per-unit costs dominate.

Relevant levers from `master.md`:
- `compute_block_size` and lamp L9: reconfig elision, fewer and coarser passes;
- lamp L2: pipeline fill / drain when a core owns about one unit;
- lamp L4: bias / K-pad folding;
- the design's R6 packed narrow-C_in K for small C_in;
- `split_reader` for gather-issue-bound shapes.

If 008 / 009 and the latency-bound group turn out to need different levers, file them as `Refinement 7b`.

**Done when**:
- Measured device-ns improves on conv2d-008 and conv2d-009 toward their bars, and the soft precision gate (PCC-only below HiFi4) still holds.
- The golden suite is green.
- There is no regression across the guard set: one per kernel path × layout × placement.

**Outcome**:
- **Measured** (device µs, R6 → now): conv-008 205 → **174**, conv-009 199 → **134** (bars 83.2 / 41.6, not reached); 013 86 → 43, 014 91 → 24, 015 148 → 45, 016 35 → **22** (bar met), 017 62 → 23, 012 48 → 20. 010 and 011 improved slightly.
- **Guard set**: all 47 golden cells pass, and none is slower beyond noise. Many 3×3 cells got faster (003 −28%, 026 −25%, 043 −39%).
- **Levers**:
  - init-zeroing removal / doubling;
  - a batched, whole-fill-ring TILE fill plus untilize lookahead;
  - partial-grid weight multicast (gated);
  - a resident-weight upgrade;
  - the tile-direct regime for pointwise TILE input;
  - stateful packet reads in the strided gather.
- **Bottleneck now**:
  - 008: compute-only 114 µs (tilize + LoFi matmul + fp32 L1-acc packs) plus about 20 µs of per-unit multicast weight re-delivery.
  - 009: compute (702 tilized A tiles per core against 4 N-tiles of reuse) plus 17.8 MB of DRAM output.
  - In both, the TILE fill is still serialized behind compute, because only the compute engine can untilize.
- **Next**:
  - shard-aligned flat m-blocks with one per-core window (mostly local, no repeated halo);
  - a rolling window;
  - multicast weights kept resident across units.

  Not done: each is a scheme change beyond this refinement.
