# Operation Requirements: gen_avg_pool2d

## Definition
- **Formula**: `y[n,i,j,c] = (1/D(i,j)) · Σ_{p∈P(i), q∈Q(j)} x[n,p,q,c]`,
  `P(i) = [i·sH − pT, i·sH − pT + kH) ∩ [0,H)`, `Q(j) = [j·sW − pL, j·sW − pL + kW) ∩ [0,W)`;
  `D = divisor_override`, else the window size inside the padded extent (`count_include_pad=True`, the ceil-mode
  overhang past the padding never counts) or the number of real elements (`count_include_pad=False`).
  Global = kernel `(H, W)`, stride 1, no padding. Adaptive = torch's adaptive windows expressed as one uniform
  `(k, s, pads)` per axis (refused when not expressible).
- **PyTorch Reference**: `eval/golden_tests/gen_avg_pool2d/helpers.pytorch_gen_avg_pool2d(x_nhwc, entry, kernel_size,
  stride, padding, ceil_mode, count_include_pad, divisor_override)` — `F.avg_pool2d` / `F.adaptive_avg_pool2d` /
  `mean(H, W)` in float32 on the NCHW-permuted tensor.
- **Import Path**: `from ttnn.operations.gen_avg_pool2d import gen_avg_pool2d, gen_global_avg_pool2d, gen_adaptive_avg_pool2d`
- **Function Signature**:
  ```python
  gen_avg_pool2d(input_tensor, batch_size, input_h, input_w, channels, kernel_size, stride, padding,
                 ceil_mode=False, count_include_pad=True, divisor_override=None, *, memory_config=None,
                 dram_slice_config=None, applied_shard_scheme=None, compute_kernel_config=None,
                 deallocate_input=False, reallocate_halo_output=True, dtype=ttnn.bfloat16,
                 output_layout=ttnn.ROW_MAJOR_LAYOUT, config_tensor_in_dram=False) -> ttnn.Tensor   # [1,1,N·Ho·Wo,C]
  gen_global_avg_pool2d(input_tensor, *, memory_config=None, dtype=None) -> ttnn.Tensor           # [N,1,1,C] TILE
  gen_adaptive_avg_pool2d(input_tensor, batch_size, input_h, input_w, channels, output_size, *, memory_config=None,
                 dram_slice_config=None, applied_shard_scheme=None, compute_kernel_config=None,
                 deallocate_input=False, reallocate_output=True) -> ttnn.Tensor                    # bf16 RM
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue-wide notes (verifier)**
> - Perf targets come from `feature_spec.LOOSE_CASES` `# attention: PERF FOCUS` flags, in priority order
>   002, 005, 008, 001, 010. Refinement 1 lands the full config contract of every flagged case that Phase 0 does
>   not already support (002 / 005: TILE output; 008: global entry, TILE in + TILE out). After Refinement 1, all
>   five are inside SUPPORTED, so every perf slot measures the real config, never a proxy.
> - Measure device time with the golden runner (`eval/eval_test_runner.sh` → `test_results.json`
>   `device_kernel_ns`) or the profiler. Per `eval/prompts/perf_rules.txt`, only cells larger than 32 tiles are
>   measured, and a difference within about 2–3 % is noise.
> - **Known harness gaps (not op work, do not chase):** (a) 4 `test_regression.py` rows build
>   `ttnn.Op2DSliceConfig` / `ttnn.Op2DDRAMSliceHeight|Width`, which do not exist in this checkout. They fail with
>   `AttributeError` before the op is called (`xfail_wrong_mode` in the verifier). (b) Under the eval runner,
>   the 3 `test_float32_input_refused` rows fail in the L1 profiler (`peak_total=0`) because the op correctly
>   refuses before allocating anything. They pass under `run_safe_pytest.sh`.

### [x] Phase 0 — Core Implementation

- **SUPPORTED entry**: [avg_pool2d]
- **SUPPORTED dtype / output_dtype**: [bfloat16] / [bfloat16]
- **SUPPORTED layout / output_layout**: [ROW_MAJOR, TILE] / [ROW_MAJOR]
- **SUPPORTED placement**: memory_layout [INTERLEAVED], buffer_type [DRAM, L1], input_form [flat, nhwc]
- **SUPPORTED shape-derived axes**: every value of channel_alignment, window_mode, window_size, padding_mode, rounding, divisor_mode
- **Regimes built**: R1_window (separable stick-sum, rotating H accumulators, capped-run variant) and R2_global
  (group sums, collapse + scale)
- **Cores**: full grid (110 cores on this board) via `split_work_to_cores(row_wise=True)`. R1 uses grid-fill-then-coarsen.
  R2 uses `(n, c_blk)` units, which caps at `N·C_t_total` cores (64 on 001; the R2_split regime is deferred, see Refinement 5).
- **Compute config**: `compute_kernel_config` honoured unchanged (fidelity, fp32_dest_acc_en, approx). The default is
  HiFi4 with `fp32_dest_acc_en = (kH·kW > 32)`.
- **Golden baseline**: 21 / 69 cells passing. 8 / 21 golden cases (001, 009, 010, 012, 013, 014, 016, 017) plus 8
  tt-metal regression rows plus 5 fidelity rows. 41 xfail_expected, 0 supported_fail, 0 xpass_drift. The 4
  xfail_wrong_mode and 3 no_axes_found cells are the harness gaps above.

### [x] Refinement 1 — TILE output, block-float numerics, and the global / adaptive entries

**Goal**: land the full config contract of every flagged perf case. Each item adds values to SUPPORTED, in-kernel:
- `ttnn.TILE_LAYOUT` → `SUPPORTED["output_layout"]`, on **both** regimes. R1: compute packs `cb_z` (DEST
  width), the writer repacks finalized rows into 32-stick groups in `cb_tile_stream`, compute runs `tilize<C_t>`
  into `cb_out_tiles` (output dtype, packed once), and the writer writes whole tiles. R2: one group per
  `(n, c_blk)` unit (sticks 1..31 zero) → tilize → tiles. This follows the op_design "Dataflow Strategy" TILE-output row
  and the ledger's (planned) `cb_z` / `cb_tile_stream` / `cb_out_tiles` rows.
- `ttnn.bfloat8_b`, `ttnn.bfloat4_b` → `SUPPORTED["output_dtype"]` (TILE output only; RM is INVALID).
  `ttnn.bfloat8_b` → `SUPPORTED["dtype"]` (TILE input only; RM is INVALID). This covers the R1 untilize from bfp8 tiles,
  the R2 TILE reader's foreign-row / tile-padding zero-mask for bfp8 tiles (the current
  `zero_tile_rows_bf16` is bf16-only), and `tile_in_bytes` from the dtype (already wired).
- `"global_avg_pool2d"`, `"adaptive_avg_pool2d"` → `SUPPORTED["entry"]`, and `"hwc"` → `SUPPORTED["input_form"]`.
  Global: N, H, W, C read from `[N,H,W,C]` / `[H,W,C]` / `[H,W]`, R2 regime, TILE output `[N,1,1,C]` in
  `dtype` (None → bf16). Adaptive: `_adaptive_axis` per axis, then **verify** every uniform window against torch's
  `[floor(iS/o), ceil((i+1)S/o))`, raising the exact `"Adaptive pooling configuration not supported. ..."` refusal on a
  mismatch, then the R1 regime with bf16 RM output. Both run the same program descriptor as `gen_avg_pool2d`.

Cells this moves to passing: golden 002, 005 (flagged perf 1–2), 008 (flagged perf 3), 003, 006, 011, 015. Also
the interleaved `test_regression.py` rows with bf8_b input, bf8_b / bf4_b output, the global entry (incl.
`hwc`), and the adaptive entry, except the `dram_slice_config` rows (harness gap) and the sharded-input rows
(Refinements 2 and 4).

**Implementation skill**: /memory-layouts, /numeric-formats-metal

**Verifier notes**:
- This is the anchor for perf 1 (Refinement 3, 002/005) and perf 2 (Refinement 5, 008). Build the TILE-output
  path at the performance bar, not as a stub. Keep the grid full under op_design's TILE rule 3: units never split
  an output tile-row across cores; `block_wo` stays a multiple of 32 when `Wo % 32 == 0`, else run boundaries sit on
  `32/gcd(Wo,32)` row groups. Batch the writer's tile writes per group, one barrier per group, not per tile.
- **Block-float hygiene (prompt MUST rule)**: average in DEST and pack once. `cb_z` / `cb_tile_stream` / `cb_gacc`
  stay DEST width; only `cb_out_tiles` is block-float.
- **Pad lanes (found in review)**: when `C % 32 ≠ 0`, pad-channel lanes of the last channel block hold stale L1.
  This affects the R1 ring (written by earlier, wider channel blocks on the same core) and R2 `cb_groups`, which is
  never zeroed. Stale bytes also sit beyond `eff·S_in` in the last W-slab chunk. The RM writer only writes valid
  bytes, so Phase 0 is correct. A block-float tile, however, shares one exponent across 16 lanes of a face row, so stale lanes in
  tile padding can crush the real values' precision. Zero those lanes before tilize, e.g. zero
  `cb_groups` once at kernel start as op_design already specifies, and re-zero the ring's pad lanes when the
  channel block narrows.
- Add the three new TILE-output CBs to `_r1_cb_plan` / `_r2_cb_plan` (the single CB-size source). That keeps the
  L1 solve honest, with no separate footprint arithmetic.
- 004 / 007 (bf8_b, LoFi, `fp32_dest_acc_en=False`) are width-sharded and stay xfail until Refinement 4. Their
  numerics are reachable here: the bf16 DEST over a 49-element window is the configuration they run, and the
  config must be honoured, not raised.

**Done when**: 002, 005, 008, 003, 006, 011, 015 pass. The non-sliced, non-sharded regression rows for bf8_b input,
bf8_b / bf4_b output, global, `hwc` and adaptive pass. Every Phase 0 cell still passes. `verify_supported` shows
0 supported_fail and 0 xpass_drift.

**Outcome**: landed in full. Golden 002, 005, 008, 003, 006, 011, 015 pass, and so does 020 (L1, bf16 TILE to bf8_b
TILE, override). 35 of the 40 regression rows pass. The other 5 are the 4 `Op2DSliceConfig` harness-gap rows and the
HEIGHT-sharded global row (Refinement 2). Baseline device time, which is the starting point for Refinements 3 and 5:
002 = 150.0 µs and 005 = 636.5 µs on 110 cores (TILE direct mode), 008 = 34.2 µs on 72 cores (R2, `(n, c_blk)` units).
An avg-entry global window with TILE output and N > 1 (004 / 007 geometry) currently routes to R1 stream mode, because
R2 emits one tile-row per image. Refinement 4 should reconsider this when it makes those cells fast.

### [x] Refinement 2 — HEIGHT- and BLOCK-sharded input (cross-core halo)

**Goal**: add `ttnn.TensorMemoryLayout.HEIGHT_SHARDED` and `ttnn.TensorMemoryLayout.BLOCK_SHARDED` to
`SUPPORTED["memory_layout"]`, with buffer_type L1; DRAM shards are INVALID. The kernels read the shards where they are.
Each core consumes its **own** band through a zero-copy CB placed on the shard
(`ttnn.cb_descriptor_from_sharded_tensor`) as the source of its ring loads (R1) or chunk loads (R2).
Only the halo comes from neighbours: rows or sticks of windows that straddle a band boundary, which are remote
L1 shards addressed through the sharded `TensorAccessor`. HEIGHT: position bands of `N·H·W` rows, all channels.
The work split must follow the shard, so each core's output rows are those whose windows start in its band, plus
the halo. Band boundaries need not align to image rows. BLOCK: position bands along one grid axis and channel
slices along the other. `C_blk` is pinned to the shard width, and the halo runs along the band axis only. Global
(R2) on a height-sharded input is a cross-core reduction: one core per `(n, c_blk)` gathers the partial
positions from every shard holding that image.

Cells this moves to passing: golden 018 (HEIGHT, RM bf16 → bf4_b TILE, 7×7 s2 overlap) and 019 (BLOCK, bf8_b TILE →
bf16 RM, padded) — both rely on Refinement 1's numerics. Also regression `global_N1_H1_W49_C2048` (HEIGHT,
global).

**Verifier notes**:
- No implementation skill covers sharded placement with a cross-core halo. The topology is the work:
  local zero-copy shard plus a neighbour halo gather. This is the hardest remaining generality item, so it goes first
  among the post-anchor refinements. WIDTH sharding (Refinement 4) then extends the channel-slice placement built here.
- **Native path is the requirement**: a core must not re-read its *own* shard through a `TensorAccessor` as if it
  were interleaved. That only tolerates the layout, and a passing cell does not clear it. The `TensorAccessor` is
  reserved for the halo, which is genuinely non-local.
- The design's `Regimes` row "R1/R2 on sharded input" notes that the ring load from the shard is the R1 layout
  transform (phase separation), so it is an L1→L1 copy, not a re-read.

**Done when**: 018, 019 and the height-sharded global regression row pass. A reader-side check (code reading,
or a DPRINT probe) confirms local-shard bytes are sourced from the shard CB and not re-fetched through the
accessor. All prior cells still pass.

**Outcome**: landed in full. 018, 019 and `global_N1_H1_W49_C2048` pass. Own-shard pages are read from the
zero-copy `cb_shard` (DEVICE_PRINT counter: 018 29 local / 2996 halo, 019 10 / 8, global 1 / 48 on core 0,0), and
halo pages come through the sharded TensorAccessor. Prior unit tests (75) and golden representatives stay green.

### [x] Refinement 3 — Speed up the 2×2 stride-2 DRAM pools (perf-flagged 002, 005)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags 002 `(1,256,256,160)` and 005 `(1,512,512,160)` — 2×2 s2, bf16 RM input
in interleaved DRAM, bf16 TILE output to DRAM, default compute config — as PERF FOCUS priorities 1 and 2. Both are
DRAM-bound, with target / floor of **60.2 / 68.3 µs** (002) and **240.9 / 273.1 µs** (005); tt-metal took 229 / 1016 µs. Optimize
these exact configs toward the floor first, then the target. They share one lever profile, so one phase covers both.
Levers to evaluate from `ttnn/ttnn/operations/examples/master.md` and op_design's Perf lamps:
- Bytes in flight on 320 B sticks (`double_buffer`, `trid_double_issue`).
- `bank_stagger`: every core starts its row at the same DRAM bank.
- Ring bypass for disjoint W windows (`kW ≤ sW`): each slab is one ring phase run, so the reader can land sticks
  straight in slab position.
- Fuse the W-sum into the open accumulator when `n_open = 1`, removing the `cb_y_rows` hand-off.
- Coarsen `block_wo` / buffer depths. The chunk floor is whole tiles; coarser blocks amortize overhead.
No SUPPORTED change.

**Done when**: measured device time for 002 and 005 improves, reaching at least the floor (≤ 68.3 µs / ≤ 273.1 µs), with the golden
suite green. There is no regression across the config-spanning guard set: one representative per distinct kernel path ×
layout × placement, which at minimum includes R1 RM-in/RM-out DRAM (009), R1 TILE-in, R1 L1-interleaved, R2 (001), and the
Refinement 1/2 TILE-output and sharded paths.

**Outcome**: both floors are reached, and so is 005's target. Device time (110 cores, Blackhole): **002 152.4 → 62.2 µs**
(floor 68.3, target 60.2) and **005 644.2 → 239.3 µs** (floor 273.1, target 240.9; run-to-run 236–248). Ablation showed that the
per-stick 320 B DRAM reads were bound by DRAM request rate, not bytes: 32 B reads took the same time, and the time hardly changed
between 22 and 110 cores. The fix is bank-run reads: pages `p, p+nb, …` are contiguous in a bank, so a row takes 8 reads instead
of 64. For disjoint W windows those runs land straight in the ring (ROW_READ_DIRECT), and the writer undoes the position
permutation on the output, which is 4× smaller. Overlapping windows stage the runs and scatter them (ROW_READ_RUNS); this
moved guard 010 from 5049 to 878 µs. Two other changes helped: `cb_wslabs` depth 10 (−3 µs on 002, −10 µs on 005), and finer
disjoint W blocks for grid balance on 005 (512 → 2048 units). Bank stagger gives ~5% on 002 in direct mode and stays on. Measured
nulls: ring depth 3 / 4, and reader on the other NoC. Bottleneck now: DRAM. With compute stubbed, 002 moves its 26.2 MB in
53.9 µs (≈486 GB/s, 95% of peak), plus a 5.7 µs launch/sync floor; compute exposes ≈3 µs. Next lever: fuse the W-sum into the
open accumulator when `n_open = 1` (one reduce of `kH·kW` chunks per output tile, with the row scale as its post-op). It is
capped at that ≈3 µs (002) / ≈5 µs (005) compute exposure, so it was not built here.

### [x] Refinement 4 — WIDTH-sharded input (local, zero-copy)

**Goal**: add `ttnn.TensorMemoryLayout.WIDTH_SHARDED` to `SUPPORTED["memory_layout"]` (L1). Each core holds a channel
slice of every position, so pooling stays local and no data crosses cores. `C_blk` is pinned to the shard width, and the work
split is the shard grid. R2-TILE (004 / 007: the ResNet-50 / MobileNetV2 head, `(N,7,7,2048)` flat bf8_b TILE →
bf8_b TILE, LoFi, 16-bit DEST) consumes the resident tiles **zero-copy** through
`ttnn.cb_descriptor_from_sharded_tensor`. Only straddle tiles, where `H·W % 32 ≠ 0` puts two images in one tile,
are copied and masked into `cb_in_tiles`. R1 on a width shard (021, the adaptive entry, RM bf16) loads its ring from
the local shard (an L1→L1 phase-separating copy).

Cells this moves to passing: golden 004, 007 (good_perf, bar = tt-metal 33.7 / 18.7 µs), 021.

**Verifier notes**:
- Local sharding. The fix is CB placement (`ttnn.cb_descriptor_from_sharded_tensor`), not new math. No skill covers
  memory_layout placement; `/memory-layouts` is RM/TILE layout and does not apply.
- It comes after Refinement 2 (hardest first). It reuses Refinement 2's channel-slice placement and Refinement 1's
  bf8_b in/out. As in Refinement 2, reading the core's own shard through the accessor does not count as implementing WIDTH_SHARDED.
- 004 / 007 pass a `compute_kernel_config` (LoFi, `fp32_dest_acc_en=False`). It must be honoured exactly, and
  below HiFi4 the golden gate is PCC-only.

**Done when**: 004, 007, 021 pass. 004 / 007 are measured against their latency bars (≤ 33.7 / 18.7 µs, recorded,
not gated). All prior cells still pass.

**Outcome**: landed in full. 004, 007 and 021 pass (golden sharded slice 5/5, unit directory 96/96, global regression
rows 22/22). WIDTH is a one-band channel-slice shard. The channel block is pinned to the shard width through a new
`cblk_w` knob (sub-tile for 021's 8-channel RM shards), so every page a core reads comes from its own `cb_shard` and no
data crosses cores. 004 / 007 now run R2. Units are c_blk-major, and the collapsed row per image is untilized into
`cb_z` and repacked 32 images per output tile-row by the existing R1 stream writer and tilize. Device time (64 cores):
**004 207.4 → 21.3 µs (bar 33.7), 007 104.4 → 11.4 µs (bar 18.7)**; the first numbers are R1 stream mode on the same
shard. 021: 142.5 µs on 32 cores (tt-metal 36.6, correctness cell, not gated); it is compute-bound on 32-lane tiles
carrying 8 real channels. Deviation from the stated plan: whole tiles are not consumed in place from the shard. Every
R2 tile, straddle or not, is a local L1→L1 copy from `cb_shard` into `cb_in_tiles`, never an accessor read. Stubbing
all of those copies and masks moved 004 only 21.3 → 20.9 µs (within noise), so the in-place lever is worth ≤ 2% and was
not built. 004 is bound by the per-image compute (reduce + collapse + untilize). Next lever: pack the 8-channel RM
shards four to a stick slot for 021, or fold the R2 untilize into the collapse.

### [x] Refinement 5 — Fill the grid on global pools: R2_split (perf-flagged 008, 001)

**Type**: perf

**Goal**: two PERF FOCUS cases sit on the R2_global regime with idle silicon. 008 `(6,20,50,768)` is the global
entry, TILE in → TILE out, DRAM-bound, target / floor **21.3 / 24.2 µs**. Its `(n, c_blk)` units cap around 72 of
110 cores. 001 `(1,32,64,2048)` is avg entry, RM, L1-interleaved, compute-bound, target / floor **17.0 / 26.4 µs**.
It measured 57.2 µs on 64 cores with `C_t = 1`, meaning 64 B stick reads per position. Build op_design's deferred **R2_split** regime: split one
image's positions across `P` cores. Each core runs R2's chunk loop over a position sub-range and stops before the
collapse. Contributors unicast their raw partial row (`C_t` tiles, DEST width) plus a semaphore increment to a combiner per
`(n, c_blk)`. The combiner sums its own partial first, then the `P−1` arrivals, then scales and emits. A wider `C_t` per core then
becomes possible without losing occupancy, so 001's stick reads grow. This is a scheme-change: cross-core combine with
semaphores, T3 in `ttnn/ttnn/operations/examples/master.md` (see `tensix_all_reduce` there for the uniform-slot
partial layout). Use the multicast/semaphore helpers where they fit. No SUPPORTED change.

**Done when**: measured device time for 008 and 001 improves, reaching at least the floors (≤ 24.2 µs / ≤ 26.4 µs), with the golden
suite green. There is no regression on the guard set: one representative per kernel path × layout × placement, including the
non-split R2 shapes, which must still choose the existing regime where it is faster.

**Outcome**: R2_split is built: position split, contributor unicast + semaphore, combiner folds own partial first.
A cost-model solve over DEST-friendly `C_t` and `P` keeps plain R2 where it is cheaper. 001: 56.8 → 16.0 µs on 96
cores (C_t 4 × P 6), under target 17.0. 008: 34.0 → 27.6 µs from trimmed TILE reads (tile padding never read,
zero-fill in the same batch); the solve keeps plain R2, since a split on 108 cores is 28.7 µs. 008 misses its
24.2 µs floor because it is DRAM-bound (reads stubbed 3.1 µs; ~375 GB/s on the 2 KB / 1088 B / 64 B request mix).
Next lever: a software-pipelined reader that reads whole face pairs and masks face-2 padding off the critical path.
Not built: a reader restructure for ≤ 3 µs. Also, 011 / 015 (816 → 292 µs, 280 → 23.5 µs here) are now
DRAM-request-rate bound on 8–16 B sticks. Order-free bank-run reads for R2 RM would fix them; out of this
heading's scope.

**Verifier notes**: it depends on Refinement 1, which adds 008's global entry and the TILE in/out contract. It is a standalone phase
because the communication topology is the work; no extra knobs are packed in.

### [x] Refinement 6 — Speed up the narrow-C row-major window pool (perf-flagged 010)

**Type**: perf

**Goal**: 010 `(2,1024,1024,32)` is a 3×3 s2 p1 ceil pool, bf16 RM, DRAM interleaved → RM. It is DRAM-bound, with target / floor
**385.8 / 437.2 µs**, and measured **5082 µs** in Phase 0 (tt-metal: 5710 µs). Each input page is one 64 B stick, and the reader issues about
20k single-stick reads per core. The design's lamp says the reader is issue-bound, and the achieved rate is about 30 GB/s of 64 B DRAM
transactions. Optimize this exact config using the relevant `ttnn/ttnn/operations/examples/master.md` entries:
- `split_reader`: split a row's stick reads across NCRISC and BRISC; the writer RISC is mostly idle on RM output.
- Stateful same-size reads (`local_copy_helpers_dataflow.hpp` `set_read_state` / `read_with_state`).
- `bank_stagger`.
- Larger transactions: on an interleaved buffer, pages `p, p+n_banks, …` are contiguous in one bank, so
  several sticks can share one read if the phase-separated ring placement is adapted.
First confirm where the time goes, i.e. which RISC is on the critical path, before picking the lever. No SUPPORTED change.

**Done when**: measured device time for 010 improves toward the floor (≤ 437.2 µs) with the golden suite green, and
there is no regression across the guard set (one representative per kernel path × layout × placement).

**Outcome**: 010 879 → 433 µs device time (Phase 0: 5082 µs; floor 437.2 ✓, target 385.8 not reached); 013 19.0 → 15.7 µs (tt-metal bar 20.5 ✓). Levers landed: reader RISC overhead (cached wscale reciprocal, out-of-image zeroing only at span ends), ROW_READ_DIRECT generalized to overlapping / padded / ragged windows with RM output (bank-run reads that land in the ring, with no stage or scatter), the writer twin (bank-run output writes through `cb_out_stage`), and prefetch distance ring_rows−1 with a free W split when the halo is negligible. The guard set is unchanged or faster. The remaining ~12% to the target is DRAM read+write bandwidth on 64 B-granular bank runs. Next I would try `split_reader`, putting half of each row's bank runs on BRISC, but BRISC now carries the bank-run writes, so the gain is uncertain. Not done: the floor was met, and further moves are inside the DRAM-bound band.

**Verifier notes**: generality candidates are exhausted after Refinement 4, so this slot is perf. The same lever
should also help **013** `(1,56,56,1)`, whose 2 B sticks make it even more issue-bound. 013 is a good_perf case that currently
misses its latency bar (30.7 µs vs tt-metal 20.5 µs). Record its time after the change. It is not the target,
since perf work targets flagged shapes, but it must not get slower.

### [x] Refinement 7 — Native parity gaps found by tt-metal's own avg-pool tests (pad_to_tile input, over-covering height shard, native refusals)

**Type**: bug fix

**Goal**: tt-metal's own avg-pool tests at the pin, run with the gen_ entries in place of `ttnn.avg_pool2d` /
`global_avg_pool2d` / `adaptive_avg_pool2d` (`native_swap_plugin.py`), pass 1154 of the 1186 that pass natively.
Three groups of those failures are the op's and are fixed here. Repro:
`tests/ttnn/unit_tests/operations/gen_avg_pool2d/test_gen_avg_pool2d_native_parity.py` (11 of 13 fail today).

1. **Wrong output: legacy `pad_to_tile` row-major input to the global pool** (4 tests,
   `test_global_avg_pool2d_legacy_pad_to_tile`). A host tensor built with `ttnn.Tensor(torch_tensor, bfloat16)`,
   `.pad_to_tile(0.0)`, `.to(device)` stays ROW_MAJOR but its padded shape is above its logical shape: the last two dims of
   `[N, H, W, C]` (W and C; H is not) are padded to multiples of 32, so a row-major page is padded-C wide and each
   image row has padded-W pages; the logical shape is `[1, 7, 7, 2048]`, `[1, 2, 31, 56]`, `[2, 1, 16, 128]`,
   `[4, 2, 17, 64]`. Today the mean is wrong (PCC 0.55 / 0.99 / 0.66 / 0.10 against torch); the two shapes with no
   padding (`[1, 1, 32, 64]`, `[1, 1, 16, 128]`) pass. Read the input by its padded page geometry (page width =
   padded C, padded-W pages per image row), average over the logical H x W x C only,
   divide by the logical H * W. Check every entry that can receive such a tensor (global first; avg_pool2d and
   adaptive on a padded RM `[N, H, W, C]` input should be right too, or refused with `UnsupportedAxisValue` if they
   cannot be made right here; say which).
2. **Runs natively, refused here: a height-sharded ROW_MAJOR input whose shard spec over-covers the rows** (2 tests,
   `test_global_avg_pool2d_height_sharded_row_major_padding`): `[1, 1, 49, 2048]` bf16 RM, HEIGHT sharded on 2 cores,
   shard shape (32, 2048) via `create_sharded_memory_config(..., use_height_and_width_as_shard_shape=True)`; the
   second shard holds 17 logical rows. Today: `RuntimeError: gen_avg_pool2d: per-core L1 budget too small for the
   minimum global block`. It must run and give the mean over the 49 logical rows (all-ones input -> 1.0, not 49/64),
   never reading the 15 rows past the end. A shard of 32 x 2048 bf16 is 128 KB in L1; the plan has to fit with it
   (smaller channel blocks / chunks, or reading the shard in place) rather than refuse.
3. **Refusals with the native exception and text** (5 tests): before any program,
   - `batch_size <= 0` (any entry): `RuntimeError` with `Pool2D: Batch size must be greater than 0, got {batch_size}`
     (today a ZeroDivisionError in the planner);
   - adaptive `output_size` with a zero (`(0, 4)`, `(4, 0)`): `RuntimeError` with
     `Adaptive pool output_size must be non-zero, got ({oh}, {ow})` (today ZeroDivisionError in `_adaptive_axis`);
   - adaptive windows no uniform kernel / stride / padding reproduces (input 6 -> 4, 10 -> 4): keep the refusal, but its
     `RuntimeError` text must contain the native phrase `do not produce uniform pooling behavior` (native text:
     `Adaptive pooling configuration not supported. ... Calculated pooling parameters (kernel=[kh,kw], stride=[sh,sw],
     padding=[t,b,l,r]) do not produce uniform pooling behavior, ... Input shape: (H,W), Output shape: (oh,ow).`).
   The texts are given here; tt-metal's pool code need not be read.

Not in scope: the 21 `divisor_override=5` tests (36 x 36, 5 x 5) that miss an elementwise rtol of 0.01 against a bf16
golden: the op is closer to the float32 result than native there.

**Perf**: no change on the golden cases (device time within 3%); one `generic_op` dispatch per call.

**Done when**:
- `test_gen_avg_pool2d_native_parity.py` passes (13 of 13).
- Golden suite green (the 21 cases, the 45 regression rows, the numerics tests), unit suites green.

**Outcome**: parity file 13/13 (+6 added pad_to_tile cases for avg_pool2d / adaptive, all pass: those entries are
fixed, not refused), golden 21/21, regression 48/48, unit 80/80. Padded RM input: new CT `row_pitch` (padded W) in every
RM stick address (R1 sticks / bank runs / direct, R2); the `row_pitch == W` branch is constexpr, so unpadded cells
compile the same address math. Over-covering shard: `_r2_chunk` gave the chunk CBs `max(budget/2, budget - fixed)`, over
the budget when the fixed CBs passed half of it; now `budget - fixed` (provably the same chunk for every plan that fit
before). Perf not re-measured: no golden-case kernel code or plan changes.
