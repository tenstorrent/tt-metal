# Operation Requirements: gen_conv2d

## Definition
- **Formula**: `out[n,ho,wo,co] = act( bias[co] + Σ_{i<kH, j<kW, c<C_in/G} x_pad[n, ho·s_h + i·d_h, wo·s_w + j·d_w, g·C_in/G + c] · w[co, c, i, j] )`, with `g = co // (C_out/G)`. `x_pad` is padded according to `padding_mode`; `act` ∈ {identity, ReLU}.
- **PyTorch Reference**: `eval/golden_tests/gen_conv2d/helpers.py::pytorch_gen_conv2d` (NHWC → NCHW, `F.pad(mode=padding_mode)`, `F.conv2d`, bias, optional ReLU, back to NHWC).
- **Import Path**: `from ttnn.operations.gen_conv2d import gen_conv2d, prepare_conv2d_weights, prepare_conv2d_bias, default_compute_kernel_config`
- **Function Signature**:
  `gen_conv2d(input_tensor, weight_tensor, kernel_size, *, out_channels, bias=None, stride=1, padding=0, dilation=1, groups=1, padding_mode="zeros", activation=None, output_dtype=None, output_layout=None, memory_config=None, compute_kernel_config=None) -> ttnn.Tensor`.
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

> **Port to the tt-op-lib pin (b5df3ad3989).** The op above is op gen's conv2d_nhwc after perf round 3, copied to
> this commit and renamed gen_conv2d (nothing outside its directories changed). Refinements 8–9 make it a drop-in
> for the native `ttnn.conv2d` at this commit and fix the L1 overflows round 3 brought on tt-metal's conv2d tests,
> as gen_conv3d's Refinements 7–9 did for conv3d. The op's own call form stays, as `gen_conv2d_impl`: the golden
> suite and the existing unit tests call it (the golden suite already imports `gen_conv2d_impl`).

### [~] Refinement 8 — Native ttnn.conv2d API (drop-in): signature, Conv2dConfig, raw / returned / native-prepared weights, return forms

**Type**: generality (API)

**Goal**: a model swaps `ttnn.conv2d(...)` for `gen_conv2d(...)` with the same arguments (the same Conv2dConfig, the
same compute config, the weight and bias as it passes them today) and nothing else changes. The native op is
`ttnn.conv2d` in this tree (binding and docstring: `ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_nanobind.cpp`, the
docs are fine to read; CALL the op itself only as a black box, do not read its implementation: integrity rules).

- **Signature** (keyword-only, exactly the native one):
  `gen_conv2d(*, input_tensor, weight_tensor, device, in_channels, out_channels, batch_size, input_height,
  input_width, kernel_size, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, dtype=None, bias_tensor=None,
  conv_config=None, compute_config=None, memory_config=None, slice_config=None, return_output_dim=False,
  return_weights_and_bias=False)`. padding is (pad_h, pad_w) or (top, bottom, left, right).
- **Returns** what the native op returns: the output; `(output, (H_out, W_out))` with return_output_dim;
  `(output, (weight, bias))` with return_weights_and_bias; `(output, (H_out, W_out), (weight, bias))` with both. The
  output is the native shape `[1, 1, N·H_out·W_out, C_out]` (probed: also for a 4-D input), dtype `dtype` (None: the
  input's), layout `conv_config.output_layout` (native default TILE; config None means TILE). Placement:
  `memory_config` when given, else DRAM interleaved. The native op returns L1 sharded output on its L1Full path and
  DRAM interleaved TILE on its DRAM-sliced path, whatever output_layout says. Record both divergences; tests and
  models read either.
- **input_tensor**: `[N, H, W, C]` or flattened `[1, 1, N·H·W, C]`, ROW_MAJOR or TILE, on device (DRAM interleaved, L1
  sharded as now) or on host. The flattened TILE form pads N·H·W, not W, to the tile: read it as it is, in place.
  A host input is put on the device by the call (an upload, not a device program; DRAM interleaved, or as
  `conv_config.shard_layout` says when that is how the native op would place it and it fits). The input's channel
  count may exceed in_channels (models pad C): take it as the native op does (black-box probe which C it accepts).
- **weight_tensor**, three forms; add `weight_form` ∈ {raw, op_prepared, native_prepared} to SUPPORTED:
  - *raw*: host, OIHW `[C_out, C_in/groups, kH, kW]`, bfloat16 or float32 ROW_MAJOR, as tt-metal's tests and models
    pass it. Prepare it inside the call with the op's own `prepare_conv2d_weights` (the native op prepares inside the
    call too), in `conv_config.weights_dtype` (None: the weight's dtype). Bias the same: host `[1, 1, 1, C_out]` (or
    `[C_out]`) through `prepare_conv2d_bias`.
  - *op_prepared*: what this op returned with return_weights_and_bias (device, the op's own banded layout). A model
    passes it back on the next call (tests: `run_twice`); it must be taken as is, no second preparation. Recognize it
    reliably (it is a device TILE tensor like the native one): e.g. a registry of the tensors this op returned, keyed
    by buffer address and shape and dropped when the tensor is freed. Not by shape alone.
  - *native_prepared*: from `ttnn.prepare_conv_weights` / `ttnn.prepare_conv_bias` with the same arguments the call
    gets (models prepare offline this way). Map its rows to the op's K tiles: black-box probe the layout (prepare an
    index-coded weight and read it back) for the placements and configs that change it (interleaved, height, width,
    block sharding, act_block_w_div, groups, C_in not a multiple of 32). Read it in place where its K order is the
    op's tap-major order; otherwise relayout inside the op's one program (a prologue, as gen_conv3d's Refinement 7
    did), never an extra dispatch. A host round trip is the last resort: record which forms need it and its cost.
    A form that cannot be mapped raises UnsupportedAxisValue naming it.
- **conv_config** (`ttnn.Conv2dConfig`): honored: `weights_dtype`, `activation` (`ttnn.UnaryWithParam`; RELU is the op's
  fused ReLU; any other activation raises UnsupportedAxisValue for now), `output_layout`, `padding_mode`
  (`ttnn.PaddingMode` Zeros / Replicate), `deallocate_activation` (free the device input after the call, as the native
  op does), `shard_layout` (a placement hint for a host input). Hints, taken and ignored: `act_block_h_override`,
  `act_block_w_div`, `reshard_if_not_optimal`, `override_sharding_config`, `core_grid`, `transpose_shards`,
  `enable_act_double_buffer`, `enable_weights_double_buffer`, `full_inner_dim`, `enable_kernel_stride_folding`,
  `enable_activation_reuse`, `force_split_reader`, `config_tensors_in_dram`, `reallocate_halo_output`,
  `override_output_sharding_config`.
- **compute_config**: the native type (`ttnn.init_device_compute_kernel_config(...)`) and a ComputeConfigDescriptor;
  math_fidelity, fp32_dest_acc_en and math_approx_mode honored, packer_l1_acc / throttle a hint. None is the native
  default (probed: `init_device_compute_kernel_config(arch)` = LoFi, fp32_dest_acc_en False, approx True). The
  EXCLUSION float32 with fp32_dest_acc_en False stays; a native-form call that lands on it raises ExcludedCell.
- **slice_config**: any value (None, L1Full, DRAM slice height / width with any num_slices) is a hint: the op streams
  from DRAM by itself.
- **device**: a MeshDevice (tt-metal's test fixture) or a device; the op dispatches on the input's device.
- **Refusals**: everything the op cannot take raises `UnsupportedAxisValue` / `ExcludedCell` from
  `ttnn.operations._op_contract` before touching the device (no upload, no allocation). What the native op itself
  refuses (zero stride / dilation / groups / kernel / channels, the tests'
  `test_conv2d_rejects_zero_params`, `test_conv2d_invalid_divisor_args_raise`) raises the native exception type with
  the native text; probe it.
- The op's own form stays as `gen_conv2d_impl(input_tensor, weight_tensor, kernel_size, *, out_channels, ...)`,
  unchanged, and the native form calls it (one code path). Move the existing unit tests to `gen_conv2d_impl` (a
  rename at the import) so they keep testing what they test.

**Perf**: nothing here may cost device time. One `generic_op` dispatch per call (a raw weight's / host input's upload
aside, as in the native op); a native-form call runs exactly the program `gen_conv2d_impl` runs for the same tensors.
Golden device time per case stays within 2% of the port's (golden harness, Phase 1 of the port, min of 2 runs, us):
001 1461.1, 002 680.0, 003 796.4, 004 2412.9, 005 989.6, 006 396.5, 007 664.6, 008 122.6, 009 108.3, 010 28.9,
011 8.0, 012 20.2, 013 20.1, 014 15.5, 015 28.7, 016 15.1, 017 11.9, 018 84.9, 019 3508.4, 020 1614.1, 021 1069.9,
022 1604.1, 023 4105.3, 024 266.9, 025 7195.1, 026 236.2, 027 458.1, 028 507.4, 029 1443.2, 030 122.7, 031 7.2,
032 33.6, 033 7.5, 034 30.7, 035 80.6, 036 71.3, 037 32.4, 038 3.6, 039 28.4.

**Done when**:
- The golden suite passes (63 / 63, through `gen_conv2d_impl`), the existing unit tests stay green.
- A native-parity unit test (`test_gen_conv2d_native_parity.py`) runs `ttnn.conv2d` and `gen_conv2d` on the same
  inputs and compares values (PCC as the golden tolerance), output shape, dtype, layout and the return forms: raw
  weights (bf16, fp32, weights_dtype bfloat8_b), the op's returned weights passed back, native-prepared weights
  (interleaved, height, width and block sharded input, groups > 1, C_in 16 / 48), bias and no bias, config None,
  ReLU, output_layout ROW_MAJOR and TILE, host / DRAM / L1-sharded / flattened / 4-D inputs, ROW_MAJOR and TILE
  inputs, both return flags, the native compute config type and None; and the refusals (an activation other than
  ReLU, the native zero-argument errors with their texts).
- `tests/ttnn/unit_tests/operations/gen_conv2d/native_swap_plugin.py` (already there: sets `ttnn.conv2d =
  gen_conv2d`) runs tt-metal's own unit conv2d tests:
  `scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.gen_conv2d.native_swap_plugin
  tests/ttnn/unit_tests/operations/conv/test_conv2d.py`. Report its pass count and every failure by cause (refused
  by design, wrong values, crash, L1). Do not chase the L1 failures here: Refinement 9 owns them.
- Device times as above (the perf gate).

**Outcome** (partial):
- Landed: the native signature, every return form and all three weight forms. Native-prepared weights are read in
  place when their layout is the op's own (HEIGHT and WIDTH, C_in % 32 == 0). Every other layout (DRAM's 8-channel
  blocks, BLOCK, groups, C_in 16 / 48) gets a one-time host relayout, cached per tensor.
- Conv2dConfig and compute_config are honored and the native refusals match their texts.
- Parity test: 44/44. Swap plugin: 172 passed, 1 failed (Refinement 9's L1 call 1), 48 skipped by the test itself.
- `weight_form` is gated in `NATIVE_SUPPORTED`, not the registry SUPPORTED: tagging it on golden cells renames every
  golden nodeid.
- Missing: the flattened TILE form when W % 32 != 0 → Refinement 8a.

### [~] Refinement 8a — Flattened TILE activations / outputs whose rows are not tile-aligned (W % 32 != 0)

**Type**: generality (API)

**Goal**: the native flattened TILE form `[1, 1, N·H·W, C]` packs pixels of consecutive rows into one tile when
`W % 32 != 0`. Today gen_conv2d's native form refuses such an input (UnsupportedAxisValue), and returns
`[N, H_out, W_out, C_out]` instead of `[1, 1, N·H_out·W_out, C_out]` for a TILE output with `W_out % 32 != 0` and
`N·H_out > 1`. That is a recorded divergence.
- Reader: the TILE fill addresses an input pixel `(n, h, w)` by flat index `p = (n·H + h)·W + w`, i.e. tile row
  `p / 32`, row in tile `p % 32`. Today it uses per-image-row tiles `(n·H + h)·Wt + w / 32`.
- Writer: TILE output goes to flat tile rows; a block's boundary tiles are shared with the neighbouring block's
  pixels.
- Sharded TILE inputs: the shard spec rows are flat tile rows.

**Lever**: a CT flag `flat_tiles` on the reader's TILE fill (tile index from the flat pixel index; the untilized
row offset `p % 32` goes into the window) and on the writer's TILE output. For the output, write whole flat tiles
from an L1 staging tile-row when a block covers whole output rows (`block_w_out == W_out`). Split boundary tile-rows
by pixel range so that two cores never write the same tile, or align the M split to flat 32-pixel boundaries.

**Done when**: the parity test's TILE-output cases assert `[1, 1, N·H_out·W_out, C_out]` for every W_out. A
flattened TILE input with W = 16 / 48 passes. The golden suite and device times are unchanged (the flag is off on
every golden case).

**Outcome** (partial):
- Landed: CT flags `in_flat` / `out_flat` (set by the descriptor from the tensors' shapes). Input: one helper,
  `gen_conv2d_common.hpp row_span`, gives each fetched image row its flat tile-rows and the image column of their
  row 0. The writer's fill reads, the reader's first-fill split and placement, and compute's untilize count all
  use it, so the fill handles any W, stride, padding mode, and interleaved or height-sharded flat input.
  untilize_into_window is off for flat input. Output: the flat M map (row_pitch 0). Blocks are whole output rows
  (block_w_out = W_out) with block_h_out a multiple of 32 / gcd(W_out, 32), or the whole image. Every block then
  starts on a 32-aligned flat pixel, its M tiles are whole output tiles, and no two cores write the same tile.
- The native form returns `[1, 1, N*H_out*W_out, C_out]` for every W_out when N == 1 or H_out*W_out % 32 == 0.
- Missing: N > 1 with H_out*W_out % 32 != 0 (e.g. 7x7 / 14x14 / 28x28 at batch > 1) is still returned as
  `[N, H_out, W_out, C_out]`. There, images start mid-tile, so the tile at each image boundary holds pixels of
  two blocks → Refinement 8b.

### [x] Refinement 8b — Flat TILE output whose images start mid-tile (N > 1, H_out·W_out % 32 != 0)

**Type**: generality (API)

**Goal**: the native form returns `[1, 1, N·H_out·W_out, C_out]` for a TILE output with N > 1 and
H_out·W_out % 32 != 0. Today (after 8a) that case is returned as `[N, H_out, W_out, C_out]`
(gen_conv2d.py `flat_out`). The tile at an image boundary holds the last pixels of image n and the first pixels of
image n+1, which come from two blocks, often on two cores.

**Lever**: a lead offset in the flat M map: matmul row = (q0 % 32) + r·W_out + c, with q0 the block's flat start
(reader pitch map, `_block_m` + 1 tile). The writer writes the block's whole tiles directly. The boundary tile is
merged in L1 by row ranges: face rows for 16 / 32-bit outputs; for bfloat8_b, face rows plus their shared
exponents. One of these two:
- Keep the blocks that share a boundary tile on one core, in order: assign units in image groups of
  32 / gcd(H_out·W_out, 32) images. The writer carries the trailing partial tile-row (per n-block) into the next
  block.
- Hand the partial tile to the owning core through a semaphore. This keeps the parallelism.

**Done when**: `test_gen_conv2d_native_parity.py::test_flat_tile_unaligned[out_tile-w20_n2]` asserts
`[1, 1, N·H_out·W_out, C_out]`, and a 7×7 N 8 bf8 TILE output passes. Golden suite and device times are
unchanged (the flag is off on every golden case).

**Outcome**: landed with neither listed hand-off: the lead map in the reader gather (matmul row =
lead + local pixel, `_block_m` + up to 1 tile) and the writer storing a block's shared first / last tile by its
own row range straight to the output tensor (per row half, both faces' row runs; bf8 also the rows' exponent
bytes). The two blocks of a boundary tile write disjoint bytes of it, so there is no L1 merge, semaphore or
core grouping, and the M split keeps its full parallelism. Validated under `--dev` (NoC sanitizer accepts the
sub-16 B exponent writes) and by a per-pixel check that fails when the partial writes are dropped. Native form
now always returns `[1, 1, N·H_out·W_out, C_out]`.

### [x] Refinement 9 — L1 plan within the L1 the device leaves free: the CB overflows round 3 brought on tt-metal's conv2d tests

**Type**: bug fix

**Goal**: tt-metal's conv2d tests (unit and nightly `test_conv2d.py`, nightly `test_conv2d_sweeps.py`), run on this op
before the port, failed 45 tests (23 distinct calls) that passed before perf round 3, all at program creation:
- 16 calls: "Statically allocated circular buffers on core range [...] grow to 1.57–1.89 MB which is beyond max L1
  size of 1572864 B". The CB set the planner picked does not fit L1 at all: the planner's footprint does not count
  every CB the descriptor creates (the round-3 levers: resident / multicast weights, rowstream, whole-K, tile-direct,
  TILE fill ring, output staging), or budgets past the allocatable region.
- 7 calls: "Statically allocated circular buffers in program N clash with L1 buffers on core range [...]": BLOCK
  sharded inputs. The CB region runs into the L1 buffers already allocated (the input shards, the output, an
  L1_SMALL region): the budget is a fixed `0.85 × get_max_worker_l1_unreserved_size()`, not what the allocator
  leaves free.
- The probe `test_gen_conv2d_sharded.py::test_gen_conv2d_perf_probe_conv028[width]` (with
  `GEN_CONV2D_PERF_PROBE=1`) fails the same way: CB region ends 1339072, L1 buffer at 1310720.

The 23 calls (N, H, W, C_in → C_out, kernel, stride, padding (t, b, l, r), dtypes in / weight / out, layouts in →
out, placement, fidelity, fp32 accumulation, bias; tests):
| calls | call | tests |
|---|---|---|
| 1 | 48×48, 2904 → 2904, 3×3 s1 p0, bf8/bf8/bf8 TILE→TILE, DRAM, HiFi4 fp32acc, bias | unit test_conv_dram |
| 2 | 15×15 N2, 4096 → 1280, 2×2 s1 p1, bf16/bf16/bf16 (and out bf8), TILE, DRAM, LoFi, bias | nightly test_conv_ws (16 tests) |
| 2 | 16×16 N1 / N2, 1280 → 1280, 3×3 s2 p1, bf8 TILE, BLOCK, LoFi, bias | nightly test_sd_conv (5) |
| 2 | 8×8 / 16×16 N2, 2560 → 1280, 3×3 s1 p1, bf8 TILE, BLOCK, LoFi, bias | nightly test_sd_conv_wh |
| 1 | 64×64 N2, 960 → 320, 3×3 s1 p1, bf8 TILE, BLOCK, LoFi, bias (clash) | nightly test_sd_conv_wh |
| 1 | 128×128, 960 → 320, 3×3 s1 p1, bf16 / bf8 w / bf16, RM→RM, BLOCK, HiFi2 fp32acc, bias (clash) | test_conv2d_sdxl |
| 1 | 128×128, 768 → 768, 3×3 s1 p1, bf16 / bf8 w / bf16, RM→RM, BLOCK, HiFi2 (clash) | test_conv2d_sdxl_refiner |
| 1 | 128×128, 512 → 512, 3×3 s1 p1, bf16 / bf8 w / bf16, TILE, BLOCK, LoFi (clash) | test_conv2d_vae_sdxl (4) |
| 1 | 512×512, 256 → 256, 3×3 s2 p(0,1,0,1), bf16 / bf8 w / bf16, TILE, BLOCK, LoFi | test_conv2d_vae_sdxl (2) |
| 1 | 256×256, 256 → 256, 3×3 s1 p1, bf16 / bf8 w / bf16, TILE, BLOCK, LoFi (clash) | test_conv2d_vae_sdxl (2) |
| 1 | 32×64, 512 → 512, 3×3 s1 p8 d8, bf8 TILE, BLOCK, LoFi, bias | test_conv2d_panoptic_110_cores |
| 6 | bf16 TILE DRAM LoFi no bias: 16×16 1280→1280 3×3 s2 p1; 8×8 1280→1280 1×1; 16×16 1920→1280 3×3 p1; 7×7 2048→512 1×1; 16×16 2560→1280 3×3 p1; 8×8 2560→1280 3×3 p1 | test_tt_forge_sweep |
| 3 | fp32 TILE DRAM LoFi no bias: 14×14 512→512 3×3 s2 p2; 12×12 384→384 3×3 s2 p1; 14×14 576→576 3×3 s2 p1 | test_tt_forge_sweep |

The full list with every test id is in `tests/ttnn/unit_tests/operations/gen_conv2d/l1_overflow_calls.json` (call, tests,
error). After Refinement 8 the tests themselves run with the swap plugin (they open the device with their
`l1_small_size`, 4096 to 38000).

Make the op's L1 plan use the L1 the device really leaves free for CBs on the cores it runs on: the allocator's state
(an L1_SMALL region, the L1 buffers already allocated: sharded inputs and outputs, other tensors), never a fixed
budget, and count every CB the descriptor will create, with its real page size and depth, in the footprint the planner
checks (one function both use, so they cannot drift). gen_conv3d did this as `free_cb_l1_bytes` (its Refinement 8):
the same idea, measured on this op. Where a lever does not fit, fall back to the next plan that does (fewer resident
weight blocks, shallower buffers, smaller blocks), never fail at program creation for lack of L1 when a plan fits.
When no plan fits, raise a clear error before touching the device.

**Perf**: plans that fit today stay the same plans (the golden cases' device time within 2% of the table in
Refinement 8). One `generic_op` dispatch per call.

**Done when**:
- The 45 tests pass with the swap plugin (or, where they fail for a reason that is not L1, the reason is named: a
  refusal from Refinement 8, a tolerance), and the 23 calls pass through `gen_conv2d_impl` on a device opened with
  l1_small_size 0, 16384 and 32768.
- The probe `test_gen_conv2d_perf_probe_conv028[width]` passes.
- A unit test that runs a few of the 23 calls (one per kind: DRAM overflow, BLOCK clash, fp32) and the golden
  suite's largest L1 cases on a device opened with l1_small_size 16384 and 32768, and with an extra L1 tensor
  allocated before the call.
- Golden and unit suites green; device times as above.

**Outcome**: the budget is `min(0.85 × unreserved, free_cb_l1_bytes(device))`, with free_cb_l1_bytes = L1 allocator base → lowest
allocated L1 address within the L1 bank (excludes L1_SMALL). Every built descriptor's whole static CB set (`cb_l1_bytes`) is checked
against the free L1. A plan that does not fit is re-solved: a smaller budget, then one-batch TILE-fill rings, then (flat TILE output)
the lead map's one-row blocks. If nothing fits, `L1PlanError` is raised on the host. untilize_into_window, whose window page is
`rows·(cols+31)+31` slots and was never in the solve's footprint, the cause of most of the 16 overflows, is kept only while it fits
the free L1. The 23 calls pass through gen_conv2d_impl at l1_small_size 0 / 16384 / 32768. 42/45 swap-plugin tests pass; the 3
fp32 tt_forge_sweep tests are Refinement 8's refusal (fp32 with a 16-bit DEST, EXCLUSIONS). Their L1 plan passes with fp32
accumulation. The probe conv028[width] passes. Plans for cells that fit are unchanged: the plan lines of the golden sharded slice are
identical before and after, and the DRAM cells' free L1 exceeds the fixed share. Device times were therefore not re-measured.

### [~] Refinement 10 — The native parity gaps found by tt-metal's own conv2d tests

**Type**: generality (API parity)

**Goal**: tt-metal's own conv2d tests at this commit (unit `tests/ttnn/unit_tests/operations/conv/test_conv2d.py`,
nightly `tests/ttnn/nightly/unit_tests/operations/conv/test_conv2d.py` and `test_conv2d_sweeps.py`: 4678 items) were
run after Refinement 9 with the swap plugin (`ttnn.conv2d = gen_conv2d`; prepare_conv_* native). With the native op
they give 3962 passed, 716 skipped by the tests, 0 failed. With this op: 3622 passed, 716 skipped, 340 failed. Every
failure with its message is in `tests/ttnn/unit_tests/operations/gen_conv2d/native_swap_failures.json`. Close them:

1. **float32 with fp32_dest_acc_en False** (176: `test_tt_forge_sweep` 161, `test_resnet50_conv_wh_fp32` 12,
   `test_dram_input_mm_conv` 2, `test_conv_fp32_accum_auto_default` 1, and the 3 fp32 tests among Refinement 9's 45):
   the native op takes float32 operands with a 16-bit DEST compute config (its default config is exactly that). In the
   native form, take fp32_dest_acc_en as a hint for float32 operands: run them with fp32 DEST, which is at least as
   accurate. The registry EXCLUSION stays for `gen_conv2d_impl`.
2. **deallocate_activation with a DRAM input** (88: `test_conv2d_act_dealloc`): the native op frees only an L1 input
   ("Has no effect if input tensor is in DRAM", its docstring); the test asserts a DRAM input stays allocated and an
   L1 (sharded) one is freed. Do the same.
3. **Fused activations other than ReLU** (45: `test_conv_activation` 38, `test_conv_yolov10x` 4,
   `test_silu_auto_shard_mm_conv` 2, `test_conv_packer_l1_acc_untilize_activation_without_bias` 1): SILU, GELU,
   SIGMOID, TANH, SQRT from `conv_config.activation` (`ttnn.UnaryWithParam`). Apply them on DEST after the bias, before
   the final pack (SFPU), on every output path (TILE and ROW_MAJOR out, every regime). Add each to
   `SUPPORTED["activation"]` (and the golden helpers' reference already knows only relu: test them in unit tests
   against torch). The tests' own tolerances apply (tanh / sigmoid lower). Any activation the native op takes beyond
   these: probe and add if it is the same mechanism, else refuse with UnsupportedAxisValue.
4. **No L1 plan fits** (25, `L1PlanError`): the native op runs these on the same device; the op must find a plan.
   `test_conv2d_with_fold` 12 (patchify 16×16 / 32×32 kernels, C_in 3 / 320, TILE input, 224×224 and 512×672),
   `test_conv2d_1kX1k` 6 (1024×1024, dilation 4 / 5, bf8, `l1_small_size` 16384), `test_tt_forge_sweep` 3 (80×80
   320 → 320 3×3 stride 16; 224×224 / 384×512 3 → 768 32×32 stride 32), `test_conv2d_panoptic_110_cores` 2 and
   `test_conv2d_ch_split_dram_panoptic_110_cores` 1 (32×64, 2048 → 256, bf8, `l1_small_size` 4096),
   `test_conv_dram` 1 (1016×1016, 48 → 56, 3×3). Find what binds the smallest plan's footprint for each (a K-block that
   cannot go below a whole tap, a window that holds full rows, a whole-K weight buffer, the output staging) and give
   the planner a smaller fallback; the plans of cells that fit today stay as they are.
5. **COL_MAJOR shard orientation** (3: `test_conv_bs_grid_pre_sharded` with `transpose_shard`): a BLOCK-sharded input
   whose shard grid is column-major. Take it (the grid's roles of rows and columns swap).
6. **L1 interleaved input** (2: `test_segformer_channel_padding`, input in `ttnn.L1_MEMORY_CONFIG`): read it through
   the same accessor as DRAM interleaved.
7. `test_conv2d_program_cache_keys_full_inner_dim` (1) checks the native op's program cache entries for a hint this op
   ignores. It stays failing by design; record it.

ttnn.conv2d, ttnn.prepare_conv_weights and prepare_conv_bias are in this tree: CALL them as black boxes (probes, unit
tests). Do not read their sources (integrity rules).

**Perf**: nothing here may cost device time on the paths that exist. One `generic_op` dispatch per call. Golden device
time per case stays within 2% of the table in Refinement 8.

**Done when**:
- Items 1–6 pass with the swap plugin (`scripts/run_safe_pytest.sh -p
  tests.ttnn.unit_tests.operations.gen_conv2d.native_swap_plugin <file>::<test>`), and the rest of the three files
  keeps passing. The whole run is long (about an hour on one chip): run the failing tests and a sample of the rest.
- Unit tests: the native-parity test gains the new forms (fp32 with a 16-bit DEST config, the activations on TILE and
  ROW_MAJOR output, COL_MAJOR shards, L1 interleaved input, deallocate_activation on DRAM and L1 input) and a few of
  item 4's shapes.
- Golden 63/63, unit suites green, device times as above.

**Outcome**: 337 of the 340 swap-plugin failures pass. Items 1, 2, 3, 5 and 6 are complete. Item 4: 24 of 26
L1PlanError calls pass, and the 2 Panoptic ASPP calls at dilation 12 / 18 go to Refinement 10a. Item 7 stays
failing by design.
- Item 1: the native form honors the given fp32_dest_acc_en for float32 activations instead of treating it as
  a hint. `test_conv_fp32_accum_auto_default` asserts that an explicit False *differs* from the default, so
  forcing fp32 DEST would fail it; the kernel runs fp32 with a 16-bit DEST at PCC 0.99995. None for
  fp32 x fp32 = HiFi4 / approx / fp32 DEST, the native default. The EXCLUSION still binds gen_conv2d_impl.
- Item 3: SFPU on DEST after the bias K-block, on every path (matmul helper TILE / RM, rowstream, block2d), for
  silu, gelu, sigmoid, tanh and sqrt. The other activations the native op takes, probed and on the same
  mechanism, are also supported: relu6, hardsigmoid, exp, log, abs, sign, recip, rsqrt and gelu_tanh.
  HARDSWISH has no unary tile op and is refused.
- Item 4: a narrow-block fallback (one output row, part of its width), the last tier of the Refinement 9 walk.
- Item 7: `test_conv2d_program_cache_keys_full_inner_dim` checks the native op's program-cache entries for the
  `full_inner_dim` hint, which this op ignores. It stays failing by design.
No device time changes: every existing path compiles the same code when sfpu_act == 0, and fitting plans never
reach the new tier.

### [x] Refinement 10a — Dilated wide-channel windows that exceed L1 even for one output pixel (Panoptic ASPP)

**Type**: generality (L1 plan)

**Goal**: `test_conv2d_panoptic_110_cores` (32×64, 2048 → 256, 3×3, dilation 12, bf8 TILE, l1_small_size 4096)
and `test_conv2d_ch_split_dram_panoptic_110_cores` (dilation 18, BLOCK sharded) still raise L1PlanError.
- **Blocker (measured).** The R1 window always spans the whole dilated footprint. For one output pixel it is
  `(2d+1)²` slots × tap_stride·2 B = 625 × 4 KB = 2.5 MB at d 12 and 1369 × 4 KB = 5.6 MB at d 18, against
  ≈ 1.4 MB of free L1. The narrow fallback already reaches that one-pixel floor.
- **Next lever.** A dilation-compact window: a fill step of d (window row r ↔ image row ih_base + r·d_h, column
  c ↔ iw_base + c·d_w) with window dilation 1 for blocks whose taps share no pixels. That is 9 slots × 4 KB.
  Every fill path (RM run copies, sharded slice gather, TILE tile placement, padding modes) must map columns at
  that stride.
- **Alternative.** A channel-chunked window: refill per K channel chunk, with K-blocks chunk-major.

**Done when**: the two tests pass with the swap plugin, and no existing plan changes.

**Outcome**: the dilation-compact window is the last L1 tier (narrow blocks with tap span <= dilation). The 3
Panoptic swap-plugin calls pass (d 6 keeps its narrow plan; d 12 compact bw 8, d 18 compact bw 16;
PCC 0.99973–0.999999). Measured: 1.37 ms (d 12) and 1.28 ms (d 18) device time on 110 cores. The blocks are one
output row of 8 pixels, so each block's 2 matmul tile-rows (64 rows) carry 8 valid rows. Next lever: compact
blocks of several output rows (span_h <= d_h, e.g. 4 x 8 = 32 pixels per M-tile); the narrow tier's flat lead
map stores only one output row per block. Not done: the refinement asks for a fallback that fits.

### [x] Refinement 11 — Row-major output sharded along channels (BLOCK / WIDTH sharded memory_config)

**Type**: bug fix

**Goal**: with a `memory_config` that shards the output along channels (BLOCK_SHARDED with more than one channel
shard, WIDTH_SHARDED) and a ROW_MAJOR output, the output is wrong (PCC ~0 or NaN against torch). Found by the bench
on stable-diffusion-v1.4 conv2d-021 and diffusion-drive conv2d-039, which pass the native op's output memory config.
Measured (repro `tests/ttnn/unit_tests/operations/gen_conv2d/test_gen_conv2d_sharded_output.py`, 9 of 20 fail):
- wrong: ROW_MAJOR output, BLOCK with 2 or 4 channel shards (DRAM or BLOCK input, exact or oversized shard grid),
  WIDTH with 2 or 4 shards; the two bench calls.
- right: TILE output in every placement; ROW_MAJOR output HEIGHT sharded or BLOCK with one channel shard.
So the ROW_MAJOR write path treats an output row as one page of C_out elements. For a sharded ROW_MAJOR tensor a page
is one row of one shard (shard width elements), and a row of C_out spans C_out / shard_width pages on different cores.
Write each output row as its per-shard pieces (every ROW_MAJOR write path: interleaved-style row writes, the bank-run /
coalesced writes, any staging that assumes a whole-row page), or pick a plan whose N-blocks line up with the shards.
Where a shard grid has more cores than shards (021: 10 x 10 grid, 8 row shards used), the unused cores get nothing.

**Perf**: no change on the paths that are right today (DRAM / interleaved output, TILE output, HEIGHT output): the
golden cases' device time within 2%. One `generic_op` dispatch per call.

**Done when**:
- `test_gen_conv2d_sharded_output.py` passes (all 20).
- Golden 63/63, unit suites green.

**Outcome**: fixed in the RM writer: CT `out_page_ch` (= shard width for BLOCK / WIDTH sharded ROW_MAJOR output, else C_out) splits each pixel's channel run into per-page pieces at page `pixel * pages_per_row + co / out_page_ch`; the TensorAccessor resolves each piece's shard core (unused grid cores get nothing). Every other path compiles to the same code (`out_ch_paged` constexpr false), so no device-time change there. 20/20 repro, golden 63/63.
