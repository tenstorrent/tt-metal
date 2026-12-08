# Changelog: aten_batch_norm

## Phase 0 — Core Implementation (regime `eval_outer_stream`: eval, bf16 x and parameters, weight and bias, channels outer)
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
- **SUPPORTED at Phase 0**: mode=[eval], dtype=[bfloat16], param_dtype=[bfloat16], layout=[TILE],
  affine=[weight_bias], channel_dim=[outer], alignment=[tile_aligned, non_aligned]
- **Accuracy achieved**: out PCC=0.999999, max_abs_err=0.0186, mean_abs_err≈1.3e-3, relative rms_err=0.00166, ULP p99=0
  vs the bf16-rounded reference; save_mean exact, save_invstd ≤ 1 fp32 ULP (measured on 5 shapes via
  test_aten_batch_norm_precision_baseline.py; got/true ratio median 1.0000, p5/p95 ±0.26 %: no scale error)
- **Golden suite at Phase 0**: 13 / 35 passing, 22 xfail (`verifier_report.json`: supported_pass 12, xfail_expected 22,
  loud categories 0; the contract test test_invalid_call_raises_value_error passes but is failed / `no_axes_found`
  under the eval runner's L1 capture, which rejects a test that dispatches nothing — harness issue)
- **Issues encountered**: verifier code review: one DRY fix (writer's save-scratch page count literal → shared
  `bn::SAVE_SCRATCH_PAGES`); no drift fixes needed
- **Tests added**: test_aten_batch_norm.py (acceptance, planner), test_aten_batch_norm_perf.py (implementer),
  test_aten_batch_norm_precision_baseline.py (verifier)

### Implementer notes (Phase 0 build)

Built as designed (op_design.md): one `generic_op` program per call; contiguous tile-granular runs of the
flattened x tile axis over row-major cores; per-core channel windows (parameter row-0 chunks staged in the 64-B
slot layout, fp32 scale/shift table derived on device, scalars read by value with `read_tile_value`); masks
built once per core; valid-face-row reads of edge tiles; whole-tile writes; save tiles assembled by one owner core
per page. All knobs are module constants of `aten_batch_norm_program_descriptor.py` read at call time.

Tests: acceptance 19 passed / 22 xfailed (dev and production mode); golden suite 13 passed / 22 xfailed.

Deviations from the design (advisory items only):
- Kernel files are named `aten_batch_norm_{reader,compute,writer}.cpp` (task's naming); `channel_window.hpp` as designed.
- `cb_save_tiles` is reserved once by the writer and used as scratch (no per-page push/pop): writer is its only user.
- The table / save chains compute only the staging pages a window actually fills
  (`staged_tiles(pt_count)`), then publish the rest of the nominal `table_tiles` quantum uncomputed
  (ring-wrap rule kept; nothing reads those pages). Saved 5-11 us per call (exact rsqrt over 3 empty pages).

### Device kernel duration (p150b, 1350 MHz, one fresh-cache run each; ttnn.clone of x alongside)

| x shape | target | SOL whole-tile / valid-row | first build | + used-pages-only table | clone |
|---------|--------|----------------------------|-------------|-------------------------|-------|
| (16, 256, 56, 56) | <= 196 us | 131-150 | 187.4 | **180.5** | 168.5 |
| (16, 1024, 14, 14) | <= 196 us | 131-150 / 80-92 | 156.8 | **146.5** | 161.9 |
| (16, 2048, 7, 7) | <= 391 us | 262-301 / 145-167 | 296.7 | **285.6** | 325.3 |
| (16, 64, 112, 112) | <= 196 us | 131-150 | 177.6 | **172.3** | 166.8 |
| (1, 64, 112, 112) | — | 8.2-9.4 | 24.6 | 20.6 | 11.4 |
| (1, 2048, 7, 7) | — | 16.4-18.8 | 26.6 | 21.8 | 22.2 |

All four gated shapes meet their targets.

### Ablations (findings for the perf round; numbers in us, after the used-pages fix unless noted)

| x shape | full | chain compute skipped (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`, before the fix) | no `read_tile_value` | no mask (copy + `Mask`) |
|---------|------|-----|-----|-----|
| (16, 256, 56, 56) | 180.5 | 158.9 | 181.5 | 171.7 |
| (16, 1024, 14, 14) | 146.5 | 108.6 | 142.7 | 126.2 |
| (16, 2048, 7, 7) | 285.6 | 212.5 | 277.4 | 246.6 |
| (16, 64, 112, 112) | 172.3 | 149.4 | 171.8 | 164.4 |

- Compute is on the critical path on every shape (~1 us per tile at 7x7 / 14x14, where every tile is its own
  (channel, class) run). The mask select (mask-tile copy + `Mask` SFPU pass) is the largest single piece
  (~39 us at 7x7); the scalar reads are minor (~8 us at 7x7).
- With compute skipped the 7x7 floor is ~212 us for 64 MiB of whole-tile writes + 7 MiB of valid-row reads
  (~335 GB/s): the write half binds there.
- Next levers (op_design.md lamps): L4 — one fused SFPU pass (x * scale + shift and the select in one pass) or
  hoisted inits (L4 b); L6 — write-barrier granularity; L2 — `MIN_TILES_PER_CORE` for batch-1 shapes.

### Verification (2026-12-05)

- Acceptance 19 passed / 22 xfailed (`--dev`); golden 13 passed / 22 xfailed (`--dev`); verifier CLI clean.
- Device kernel duration reproduced within 1-3 %: (16, 256, 56, 56) 181.6 us, (16, 1024, 14, 14) 147.7 us,
  (16, 2048, 7, 7) 278.8 us, (16, 64, 112, 112) 170.9 us, (1, 64, 112, 112) 21.8 us, (1, 2048, 7, 7) 22.2 us.
- Extra probes passed: C = 1, L1-placed x and outputs, C = 3000 streaming windows, rank 5, H-only / W-only ragged,
  W = 1, B = 32, B = 8 at depth 3, whole-tile reads at 7×7.
- Refinement queue (op_requirements.md): R1 float32 / mixed / optional affine; R2 training (outer); R3 perf b16 eval
  compute; R4 BatchNorm1d layouts; R5 perf training; R6 perf batch-1 and float32 eval.

## Refinement 1 — Eval inputs: float32 x, float32 parameters, optional weight / bias
- Date: 2026-12-05
- What was done: SUPPORTED `dtype` += float32, `param_dtype` += float32 (float32 x with float32 parameters; mixed:
  bf16 x with float32 parameters), `affine` += weight / bias / none, on `eval_outer_stream`. Reused: the whole Phase 0
  path — dtype-derived CB page formats and element sizes (already generic: `x.dtype`, `param_dtype`, 64-B slots with
  `slot_elems = 16` for fp32, face-aligned partial reads of 4-byte tiles), the table / save / affine chains, the writer.
  Added: (1) compile-time parameter presence `has_weight` / `has_bias` (CT args of reader and compute; host
  `ParamSlots` / `assign_param_slots` give only the given parameters a staging slot, an absent one binds x's accessor
  args as placeholder with address 0 and is never read); (2) the table chain's `Optional<has_weight, …>` multiply and
  `Optional<has_bias, …>` subtract / `Optional<!has_bias, Negative>` (absent weight = 1, absent bias = 0, shift =
  −(rm·scale)), one chain for every variant; (3) `unpack_to_dest_mode = UnpackToDestFp32` on `cb_x_tiles` (float32 x)
  and `cb_param_rows` (float32 parameters, also on the mixed path) — both are read by CopyTile only. The bf16
  weight_bias kernels are unchanged in code (the all-Default unpack vector is equivalent to none in the JIT build).
- Accuracy achieved (test_aten_batch_norm_precision_baseline.py::test_precision_dtypes, vs float64):
  float32 x / float32 parameters out PCC=1.000000, relative RMS ≈ 1e-7 .. 3e-6, ULP p99 24-35 on (2, 64, 56, 56),
  (16, 256, 28, 28), (2, 64, 128, 128), (2, 48, 30, 40) weight only; 536 on (8, 112, 14, 14) small_var; 1.9e3-2.5e3
  on (4, 16, 20, 20) shifted (|mean| 30-100, max_abs 1.3e-5). Mixed (16, 128, 56, 56), bias-only mixed (3, 24, 17,
  50), bf16 affine none (4, 192, 35, 35): out PCC=0.999999, relative RMS 0.0017, ULP p99 0 vs the bf16-rounded
  reference. save_mean exact, save_invstd ≤ 1 fp32 ULP everywhere.
- UnpackToDestFp32 ablation (tag removed, float32 x): (4, 16, 20, 20) shifted PCC 0.99981 / relative RMS 0.020 (fails
  float32's 0.01), (8, 112, 14, 14) small_var relative RMS 0.0062; with the tag 2.7e-6 / 1.0e-6.
- Golden test progress: R1 golden cases 6/6 pass (slice with 3 P0 representatives: 9/9) → expected 19 passed / 16
  xfail for the whole suite (13 Phase 0 + 6 R1; the full suite is the harness's run).
- Perf (device kernel ns, p150b): b16 bf16 eval shapes (16, 256, 56, 56) 181.8 us, (16, 1024, 14, 14) 146.2 us,
  (16, 2048, 7, 7) 286.6 us, (16, 64, 112, 112) 174.4 us. Same-session A/B against the Phase 0 kernels (3 runs each,
  median): 7×7 285.0 → 286.6 us, 112×112 172.3 → 174.2 us — within the run-to-run spread (7×7 spans 282-291 us in
  both), no regression. New variants on (16, 256, 56, 56): float32 350.0 us (clone 328.1 us, floor 262-301 us; the
  Refinement 6 baseline), mixed 182.9 us, bf16 affine none 181.3 us (bf16 clone 163.4 us). The float32 path keeps the
  Phase 0 grid fill (110 cores), block size and batched reads / writes; 4-KB tiles halve the tiles per L1 byte
  (398 KB per core at the defaults).
- Issues encountered: the verifier note "`Mask<DataFormat, D0>` takes the DEST data's format: the fp32 variant must
  pass the fp32 format" is wrong for this LLK — `mask_tile(…, DataFormat::Float32)` matches neither the
  Float16/Float16_b branch nor the Int32 one, so no select would run and NaN / stale padding would leak. `Float16_b`
  selects the float `mask == 0` compare, which is what every float variant needs (comment in the compute kernel,
  precision row in op_design.md). `--no-py-zones` is not accepted by this checkout's run_safe_pytest.sh; `-k`
  expressions with spaces break under `--profile` (pass node ids instead).
- Tests added: test_aten_batch_norm_precision_baseline.py::test_precision_dtypes (10 cases: float32, mixed, weight
  only, bias only, affine none, shifted, small_var, tile-aligned); test_aten_batch_norm_perf.py::test_perf_dtype
  (float32 / mixed / affine none on (16, 256, 56, 56), with clone references).

## Refinement 2 — Training, channels outer (batch statistics, in-place running stats, InstanceNorm)
- Date: 2026-12-05
- What was done: SUPPORTED `mode` += train, train_no_stats; `param_dtype` += "none" (InstanceNorm: no parameter
  tensor at all), for channels outer with every dtype pair and affine value already supported. Regimes
  `train_outer_resident` (channel of ≤ `TRAIN_RESIDENT_TILES_MAX` = 128 tiles stays in L1: x read once) and
  `train_outer_stream` (x read twice), selected on the host per call; one program per call.
  - Topology (verifier's scheme-change): whole channels per core (`num_cores = min(grid, C)`, contiguous channel
    ranges); each channel owner sends a 16-B fp32 record `{mean, invstd, running_mean_new, running_var_new}` by NoC
    write into its 32-channel group writer's L1 gather page (`cb_stat_gather`, slot `c % 32`) and increments that
    core's arrival semaphore; the group writer (owner of channel 32g) waits for all its groups' records after its own
    channels (no core waits on anything remote before its own work: deadlock-free), writes save_mean / save_invstd
    pages whole (lanes ≥ C and rows 1-31 zero) and the running stats in place as 16-channel face-row chunks (bf16
    rounded RNE on the writer; lanes ≥ C zeroed; a chunk with no channel < C is not written).
  - Statistics (padding removed by `Mask` select before accumulating, n = logical count): per-lane fp32 partials by
    packer L1 accumulation (S1 = Σ(x − a), S2 = Σ(x − a)²), `reduce_mean` (AccumulateViaAdd, REDUCE_SCALAR: fp32
    copy_tile seed of the UnpackToDestFp32-tagged partial + SFPU within-tile sum) for S/n, then mean = a + S1/n,
    var = max(S2/n − (S1/n)², 0). Resident: a first pass of S1 only (a = 0), then a centered pass (a = that mean);
    stream: one pass shifted by a sample of the channel (element (0, 0) of its first tile). (count, S1, S2) per channel
    stay combinable (Chan merge) for the deferred `train_split_combine`.
  - Per-channel scalars: invstd, scale = [w ·] invstd, shift = [b −] mean · scale and the running updates
    rm + m(mean − rm), rv + m(var · n/(n−1) − rv) in two 1-tile chains (momentum, eps, n/(n−1) runtime args); the
    parameters are read by value from the staged row-0 chunks (`read_tile_value`, bf16 → fp32 by bit shift).
  - Normalize: per block, one `eltwise_chain` per class grid (`bn::walk_block` + `bn::affine_grid`: blocks are whole
    (H, W) tile grids when one grid fits `BLOCK_TILES_MAX`, so a block's tiles of one mask class form a strided grid
    over all its images), packed out of order into the reserved out block; tile-order runs otherwise. The stats passes
    use the same walk. `block_tiles` always divides `channel_tiles` (no ragged push mid-run).
  - Reused: channel-window rule, slot layout, valid-row read runs, masks, the affine chain, the save-tile assembly,
    `ParamSlots`, CB helpers, compute config. Added: `kernels/aten_batch_norm_train_{reader,compute,writer}.cpp`
    (structural justification: channel-major work unit with reductions, a second x read in the stream regime and the
    cross-core gather; the eval kernels stay a separate compile-time variant), shared headers `bn_dataflow.hpp`
    (param row reads, mask segments, save-row copies — moved out of the eval reader/writer unchanged) and
    `bn_compute.hpp` (the eval affine run, plus `affine_grid` / `walk_block`), host `_create_train_program_descriptor`,
    `train_split` / `TrainSplit`, `train_block`, `param_staging`, the knob `TRAIN_RESIDENT_TILES_MAX`.
- Accuracy achieved (test_aten_batch_norm_precision_baseline.py::test_precision_train, vs float64): bf16 train
  (16, 64, 56, 56): out PCC 0.999999 / relative RMS 0.00166 (bf16 rounding floor), saves relative RMS < 1e-6,
  running_mean 0.00157, running_var 0.00511 (bf16 storage); float32 (8, 32, 28, 28), shifted (8, 16, 20, 20) resident
  and stream, small-var BatchNorm3d (2, 32, 4, 14, 14): every output PCC 1.000000, relative RMS < 1e-5 (out max abs
  error 1.7e-5 / 2.6e-5 at means ±30-100); mixed (4, 80, 20, 20) out 0.00166; InstanceNorm (1, 256, 64, 64) out 0.00166.
- Golden test progress: R2 golden cases 6/6 (train_resnet50_layer1, train_f32_28, cyclegan_instance_norm,
  instance_norm_affine, train_bn3d_eps, train_mixed) and test_dead_channels[train], test_shifted_channels[train],
  test_inputs_untouched[train] pass (slice with P0 / R1 representatives: 14 passed, 2 xfail = R4's BatchNorm1d items)
  → expected 28 passed / 7 xfail for the whole suite. Acceptance: 35 passed / 6 xfail (the 6 BatchNorm1d cases),
  incl. the 8 R2 cases and test_regime_pinned[train_stream].
- Perf (device kernel duration, p150b): train bf16 (16, 64, 56, 56) 100.5 us on 64 cores (stock ttnn composite 576 us
  in 23 programs; ttnn.clone 43.1 us; floor 33-38 us) — first build with tile-order runs 136.8 us, class-grid walk
  116.5 us, S1-only first pass 100.5 us; stream (16, 64, 112, 112) 296.4 us; InstanceNorm (1, 256, 64, 64) 31.7 us on
  110 cores; (8, 32, 28, 28) 27.8 us on 32 cores. Ablation (eltwise_chain compute skipped): (16, 64, 56, 56) 55.3 us,
  stream 230.3 us, InstanceNorm 15.3 us — compute is ~45 % of the 56×56 training call (two stats passes + normalize,
  ~10 SFPU passes and 3 fp32 L1-acc packs per tile); the rest is one channel per core read → stats → normalize →
  write with nothing to overlap across channels, on 64 of 110 cores (R5's levers: `train_split_combine`, cheaper
  stats accumulation). Eval unchanged: b16 (16, 256, 56, 56) 183.1 us, (16, 1024, 14, 14) 141.0 us, (16, 2048, 7, 7)
  277.7 us, (16, 64, 112, 112) 172.0 us, float32 (16, 256, 56, 56) 347.0 us (R1: 181.8 / 146.2 / 286.6 / 174.4 /
  350.0 us).
- Issues encountered: `ReduceFp32Mode` lives outside `compute_kernel_lib` (compile error, fixed). Profiling with `-k`
  expressions containing parentheses breaks under `--profile` (pass node ids). No hang, no numerical failure.
- Tests added: test_aten_batch_norm_train.py (8 knob-pinned training paths: one core with several parameter windows
  and gather groups bf16 / fp32, groups straddling cores (C = 80 on 7 cores), stream fp32 with ragged planes and
  several channels per core, stream mixed no-stats, resident depth with shifted fp32, a prime plane tile count
  (tile-order-run walk), InstanceNorm rank 5; plus a program-cache re-run with new values checking the arrival
  semaphores), test_aten_batch_norm_precision_baseline.py::test_precision_train (7 cases),
  test_aten_batch_norm_perf.py::test_perf_train (4 shapes with clone references).

## Refinement 3 — Speed up ResNet-50 inference (eval, bf16, channels outer) at batch 16
- Date: 2026-12-05
- What was done: the eval affine_block (op_design.md lamp L4) rebuilt as ONE eltwise_chain per block,
  `CopyTile(x) → bn::AffineSelect → PackTile`. `AffineSelect` (new custom chain element, `kernels/bn_sfpu_affine.hpp`)
  is one fused SFPU pass per tile: `x · scale + shift` as one fp32 MAD plus a positional padding select — each face is
  compile-time specialized from the tile's class and `(h_valid_last, w_valid_last)` into full (MAD), empty (store 0.0)
  or partial (MAD + predicated 0.0 past the valid rows / columns, lanes located through `vConstTileId`). The compute
  kernel first walks the block (window opens and table builds at their first tile, scalars by `read_tile_value` once
  per channel change, class per tile into a `block_tiles` array), then runs the chain once over the block, so every
  init is emitted once per block (the Phase 0 chain `CopyTile + MulUnary + AddUnary [+ CopyTile(mask) + Mask]` was
  non-uniform — two CopyTile types, two SFPU types — and re-initialized per tile; at 56×56 / 14×14 / 7×7 every tile was
  its own run). Full / empty face loops unrolled. Writer: flush per block + one final write barrier
  (`WRITE_FLUSH_PER_BLOCK`, lamp L6, live knob).
  Reused: the walk, window rule, table chain, CB layout, reader / writer structure; eltwise_chain still owns CB sync,
  DEST sync, init and reconfig. Added: `bn_sfpu_affine.hpp`, `bn::AffineSelect` / `bn::affine_block`, compute CT args
  `h_valid_last` / `w_valid_last`, writer CT arg `flush_per_block`. Removed from eval: `cb_pad_masks`, the reader's
  mask build (its CT arg `mask_page_bytes`), `bn::affine_run` — a documented helper substitution (compute kernel head):
  no library element fuses a scalar MAD with a positional select, and the Mask path's second CB operand is what made
  the chain re-init per tile. Training is untouched (it keeps `affine_grid` + `Mask`; R5 can reuse `AffineSelect` for
  its normalize pass).
- Perf (device kernel duration, p150b, same-session before = R2 kernels / after; guard set in the same run):

  | x shape | before | after | change |
  |---------|--------|-------|--------|
  | (16, 256, 56, 56) | 178.7 | 164.2 | −8.1 % |
  | (16, 1024, 14, 14) | 144.9 | 112.0 | −22.7 % |
  | (16, 2048, 7, 7) | 278.2 | 224.6 | −19.3 % (noise band 214-230 over the session) |
  | (16, 64, 112, 112) | 170.4 | 150.5 | −11.7 % |
  | (1, 64, 112, 112) | 20.6 | 16.6 | −19 % |
  | (1, 2048, 7, 7) | 22.1 | 18.4 | −17 % |
  | (2, 64, 128, 128) tile-aligned | 26.5 | 25.1 | −5 % |
  | (2, 64, 16, 56, 56) rank 5 | 96.0 | 79.2 | −17.5 % |
  | (2, 64, 56, 56) L1 out (32 cores) | 19.4 | 9.2 | −53 % |
  | (16, 256, 56, 56) float32 | 343.9 | 326.0 | −5.2 % |
  | (16, 256, 56, 56) mixed | 181.1 | 164.4 | −9.2 % |
  | (16, 256, 56, 56) bf16 affine none | 178.7 | 162.3 | −9.2 % |
  | (16, 64, 56, 56) train | 100.9 | 100.2 | unchanged (train untouched) |

  Same-session ttnn.clone of x: 165.0 / 164.4 / 330.3 / 163.9 us — the op now matches the clone at 56×56 and
  112×112 and beats it by 32 % at 14×14 and 32 % at 7×7 (valid-row reads).
- Bottleneck now (ablations on the four b16 shapes, after the fusion): out writes stubbed 98 / 58 / 106 / 95 us; x
  reads stubbed 126 / 125 / 246 / 127 us (writes alone ≈ 265-275 GB/s); compute alone 43 / 47 / 87 / 49 us; compute
  skipped (DM floor) 157 / 108 / 204 / 148 us; SFPU exec stubbed 157 / 108 / 210 / 150 us. The op is DRAM-write bound
  (out is whole tiles: 64 MiB at 7×7, structural — the padding must be written as zeros) and runs within 2-5 % of its
  own DM floor. Tried and reverted (measured): writer on NoC0 / reader on NoC1 (2× slower: 211-414 us), a third of the
  writes on NoC0 under DM_DYNAMIC_NOC (7×7 254 us), per-core rotated write order (no change), no save prologue (no
  change: not on the critical path). Knob sweep (lamp L1, `probes/sweep_r3_knobs.py`): BLOCK_TILES_MAX {8, 16, 32} ×
  X_CB_DEPTH {2, 3} × OUT_CB_DEPTH {2, 4}, medians of 3: best settings 0-4.5 % (8 / 3 / 4: 14×14 −4.5 %; 16 / 3 / 4:
  56×56 −3.4 %), the rest inside the 2-3 % noise; defaults kept (the knobs are shared with the training regimes).
- Accuracy achieved: out PCC=0.999999, relative RMS=0.00165-0.00166, ULP p99 0 (bf16) on (2, 64, 56, 56),
  (2, 64, 128, 128), (16, 256, 56, 56), (16, 2048, 7, 7), (8, 112, 14, 14) small_var; float32 PCC=1.000000, relative
  RMS < 1e-5, ULP p99 28-31 (shifted 1.4e3, small_var 434 — slightly better than R1's 1.9e3-2.5e3 / 536: one fused
  MAD instead of a multiply then an add); saves unchanged (exact / ≤ 1 ULP).
- Golden test progress: eval slice (16 eval loose cases incl. the 5 ResNet-50 b16 / 2 b1 cells, plus
  train_resnet50_layer1) 17/17 passed; test_regression eval / contract items 6 passed, 2 xfail (R4's BatchNorm1d)
  → expected 28 passed / 7 xfail for the whole suite (unchanged).
- Issues encountered: `sfpi::vConst0` does not exist in this SFPI (use `0.0f`); the noc_estimate CLI is not built in
  this checkout (ceiling taken from the measured writes-only ablation instead).
- Tests added: test_aten_batch_norm_eval_affine.py (10 cases: every positional-select face kind — rows_left 1..3,
  column-parity limits, empty halves, rank 5 — for bf16 / float32 / mixed, and WRITE_FLUSH_PER_BLOCK = False);
  test_aten_batch_norm_perf.py::test_perf_guard (tile-aligned, rank 5, L1 output); probes/sweep_r3_knobs.py (knob
  sweep driver, not collected). Acceptance 35 passed / 6 xfail; unit directory 76 passed / 6 xfail.

## Refinement 4 — BatchNorm1d layouts: channel_dim last and second_last, eval and training
- Date: 2026-12-05
- What was done: SUPPORTED `channel_dim` += last ((N, C): a channel is a tile column), second_last ((N, C, L): a channel
  is a tile row), for every mode, dtype pair and affine value (regimes `eval_rowcol` / `train_rowcol`, one program per
  call). The kernels keep the outer structure with the channel axis replaced by the 32-channel block (block b =
  parameter page b = save page b), chosen by a compile-time `layout`:
  - Host (`derive_geometry`): rank 2 / 3 map onto the kernels' images × units × planes walk — second_last: N images ×
    Ct planes of Lt tiles (outer page order); last: the plane is a block's whole tile column of Nt tiles, walked
    column-major (page `l · Ct + b`, `bn::x_page` in the four dataflow kernels) so an eval core's run stays on few
    blocks.
  - Parameters as vectors: a window stages each block's parameter page as its row vector (last: 2 row-0 reads) or
    column vector (second_last: row moved into column 0 in place, 31 element moves); the unchanged elementwise table
    chain computes scale / shift vectors; `bn::ReplicateVec` (fp32 SFPU broadcast LLK, `sfpu_binary_bcast.h`)
    replicates them over a tile into resident operand CBs; `bn::AffineSelectTiles` = `x · scale + shift` + positional
    padding select from three DEST tiles (one fused SFPU pass; out's padding zero by select, never by multiply — the
    parameters' NaN padding included).
  - eval_rowcol (eval kernels): window rule over blocks (`open_block_window`, `ROWCOL_TABLE_TILES_MAX` = 8), operand
    tiles built per window, one affine chain per run of one block's tiles (class per tile), save windows unchanged.
  - train_rowcol: the outer training reader / writer with the block as the channel (writer: the 32 records come from
    the block's vector tiles into a local record page and `store_group` — factored out of the gather path — writes
    the save and running-stat pages; no gather); new `aten_batch_norm_train_rowcol_compute.cpp` (structural reason:
    every per-channel quantity is a vector tile, not a scalar, and the statistics reduce within the tile): shift = the
    block's first tile's row 0 / column 0 replicated (a valid sample of each channel; one stats pass), per-lane S1 /
    S2 by packer L1 accumulation with `bn::SelectValid` before accumulating, `reduce_mean` REDUCE_COL / REDUCE_ROW,
    mean = a + S1/n, var = max(S2/n − (S1/n)², 0), vector chains for invstd / scale / shift / running updates
    (unbiased n/(n−1) only in the running variance), normalize with operand tiles. Resident / stream as R2.
  - Reused: channel-window rule, read runs, cursor, table chain, save-tile path, eval writer, train reader / writer,
    `ParamSlots`, compute config. Added: `kernels/aten_batch_norm_train_rowcol_compute.cpp`, layout helpers in
    `channel_window.hpp`, `stage_param_vecs` / `row0_to_col0` (`bn_dataflow.hpp`), `ReplicateVec` /
    `AffineSelectTiles` / `SelectValid` (`bn_compute.hpp`, `bn_sfpu_affine.hpp`), knobs `ROWCOL_TABLE_TILES_MAX`,
    `ROWCOL_MIN_TILES_PER_CORE`, `ROWCOL_TRAIN_TABLE_TILES`.
- Accuracy achieved (test_aten_batch_norm_precision_baseline.py rowcol cases, vs float64): bf16 out PCC 0.999999 /
  relative RMS 0.00166-0.00167 on (16, 2048) eval, (8, 64, 100) train, (64, 512) train_no_stats (ULP p99 0 vs the
  bf16-rounded reference); float32 out PCC 1.000000 / relative RMS < 1e-5 on (8, 64, 1000) eval, (4, 100) train,
  shifted channels (256, 32) eval / train_no_stats and (4, 40, 70) eval / train stream (max abs 1.1e-5-1.5e-5 at
  means ±30-100); saves exact / ≤ 16 ULP, running stats PCC ≥ 0.99999 (bf16 storage).
- Golden test progress: the 5 R3-labelled golden cases (bnneck_bn1d, pointnet_bn1d, mlp_train_batch4, seq_train_bn1d,
  mlp_train_aligned) and test_dead_channels / test_shifted_channels [train_no_stats_bn1d] pass; slice with P0 / R1 /
  R2 representatives and every regression item: 18 / 18 → expected 35 / 35 for the whole suite (34 supported + the
  contract test, no xfail left). Acceptance 41 / 41 (the 6 BatchNorm1d cases included); unit directory (acceptance,
  train, eval_affine, rowcol, rowcol_debug) 89 passed.
- Perf (device kernel duration, p150b): eval (16, 2048) 6.3 us on 64 cores (14.4 us with 4 tiles per core; clone
  1.5 us), (8, 64, 1000) float32 21.3 us (clone 12.8), (4096, 1024) 53.7 us (123 us with the row-major walk; clone
  43.3), (32, 256, 1024) 99.3 us (clone 85.2); train (64, 512) 11.1 us, (8, 64, 100) 42.5 us on 2 cores, (2048, 512)
  68.1 us on 16 cores, (32, 128, 512) stream 459 us on 4 cores (clones 1.2-22 us). Findings: training occupies only
  Ct cores (a block's statistics stay on one core; splitting a block over cores is R5's `train_split_combine`) and
  pays R2's per-tile cost (packer L1 accumulation per tile, non-uniform chains re-initialized per tile: one chain per
  block instead of per class run measured 45 → 42.5 us only). Protected path unchanged: b16 eval 163.2 / 111.7 /
  227.5 / 151.8 us (R3 164.2 / 112.0 / 224.6 / 150.5; 7×7 within its 214-230 band), batch-1 16.5 / 18.6, guard set
  aligned 24.9 / rank 5 79.1 / L1 out 9.3 / float32 324.2 / mixed 162.9 / affine none 161.4 us; outer train 100.1 /
  294.4 / 31.2 / 27.6 us.
- Issues encountered: (1) the fp32 SFPU column broadcast isolates column 0 by multiplying with a 0/1 lane mask, so
  NaN / stale bytes in the source's other columns spread over the row (second_last eval: NaN rows) — the source is
  cleared to column 0 first (`keep_col0_face`). (2) `reduce_mean` over both partial pages in one call (batches = 2,
  as R2's REDUCE_SCALAR does) reduced the first page and left the second uncollapsed for REDUCE_COL / REDUCE_ROW
  (DEVICE_PRINT: S1 / S2 partials right, S2 / n wrong → var 0 on tile-aligned bf16 shapes) — one call per page.
  (3) `kernel_main` is not a template: its discarded `if constexpr` branches are still instantiated (a layout
  static_assert in a chain element broke the outer build).
- Tests added: test_aten_batch_norm_rowcol.py (17 knob-pinned rowcol paths: streamed / full-table block windows,
  mid-column and mid-row run starts with ragged blocks, whole-tile reads, dead channels, train stream, mixed,
  float32, affine variants, no parameters, many blocks on one core), test_aten_batch_norm_rowcol_debug.py (12
  deterministic ramp cases), precision baseline rowcol cases (9), test_aten_batch_norm_perf.py::test_perf_rowcol,
  probes/sweep_r4_rowcol_knobs.py (knob sweep driver).

## Refinement 5 — Speed up training of a ResNet layer (train, bf16, channels outer)
- Date: 2026-12-05
- What was done (no SUPPORTED change; region (16, 64, 56, 56) train bf16, 4096 tiles):
  - Baseline and classification: R2/R4 kernels 99.9-100.2 us on 64 cores. Device zones: the resident regime's
    centered second statistics pass ran after all reads (≈ 25 us on the critical path), stats compute 0.25 us/tile.
  - Lever A — statistics and normalize compute: one sample-shifted stats pass in every regime, fused into ONE SFPU
    element per tile (`bn::ShiftedMoments`: `d = select(x − a)`, `d²`, positional padding select, class per tile) into
    the packer-L1-accumulated S1/S2 partials, running as the resident tiles arrive; normalize = R3's fused
    `AffineSelect` (one chain per block). Removed from training: `cb_pad_masks`, the reader's mask build, the class-grid
    walk (`walk_block` / `affine_grid`) — a documented helper substitution (kernel head). `TRAIN_CENTERED_PASS` keeps
    R2's centered second pass as a live knob (default off). 100.2 → 55.7 us.
  - Data-movement levers, measured: parameter rows under their own transaction id, pushed after the x reads they used
    to delay (64 cores read the same parameter pages: the first x read started 3.5-15 us late; `cb_param_rows` holds
    two windows, compute opens a window at its first derive); train writer flush-per-block (shared
    `WRITE_FLUSH_PER_BLOCK`); knobs `TRAIN_READ_DEPTH` (trid x pipelining), `TRAIN_READ_GROUPS` (staggered start),
    `TRAIN_SPREAD_CORES` — all inside the noise band, left at their trivial defaults.
  - Lever B — regime `train_split_combine` (op_design.md's deferred regime, now built): when C is below the cores the
    work fills, the channel-major tile axis is split evenly over the grid (`UnitSplit`, 110 cores at the region); a
    core's slices (≤ 2 channels) are read once into a unit-sized x ring; each slice's `(S1/n, S2/n)` — every slice of a
    channel shifted by the same sample, so they add exactly (Chan's merge with a common shift) — goes as a 16-B NoC
    record into the channel root's inbox (`SEM_MOMENTS`); the root's writer adds them into `cb_moments_sum`, its
    compute derives, and `(scale, shift)` returns to every slice (`SEM_SCALARS`). Group gather with ownership = roots.
    Ragged slice blocks: tile-based x ring accounting in the reader, per-tile out pushes, ring-addressed writer.
    Selected first when `C < K` and the unit fits `TRAIN_SPLIT_RESIDENT_BYTES` (768 KB); `TRAIN_SPLIT_COMBINE`,
    `TRAIN_SPLIT_MIN_TILES` knobs. 55 → 51 us.
  - Lever C — derive: `bn::ChannelDerive` computes a channel's mean, var, invstd (the LLK rsqrt body, kernel APPROX
    mode as the library element), scale, shift and running updates on ONE SFPU vector, one chain, the six values as
    one packed tile (words `derive_word(k)`) — replacing three full-tile chains (≈ 40 tile passes, 4.3 us per
    channel). The group writer stores its save / running-stat pages as soon as its records are in (polled between out
    blocks; flush instead of barriers). 51 → 47.4 us.
  - Reused: the train reader / compute / writer structure, the gather, `AffineSelect`, `reduce_mean`, the window rule,
    ParamSlots, read runs. Added: `ShiftedMoments`, `ChannelDerive`, `affine_block_resident`, `UnitSplit` /
    `unit_split`, CBs 19-23 (`cb_moments_inbox`, `cb_scalars_inbox`, `cb_moments_sum`, `cb_part_scalars`,
    `cb_samples`), semaphores 1-3.
- Perf (device kernel duration, p150b, same-session A/B against the R4 kernels, one run each):

  | shape | before | after | change |
  |-------|--------|-------|--------|
  | (16, 64, 56, 56) train bf16 | 99.9 | 48.4 (47.4 own run) | −52 % (clone 41.9) |
  | (8, 32, 28, 28) train float32 | 30.6 | 12.3 | −60 % |
  | (8, 32, 28, 28) train bf16 | 27.7 | 11.4 | −59 % |
  | (1, 256, 64, 64) InstanceNorm | 31.3 | 18.5 | −41 % |
  | (16, 64, 112, 112) train (was stream, now split + resident) | 294.1 | 177.2 | −40 % (clone 165) |
  | (16, 128, 112, 112) train stream | 638.1 | 478.6 | −25 % |
  | rowcol train (64, 512) / (8, 64, 100) / (2048, 512) / (32, 128, 512) | 11.0 / 42.4 / 68.0 / 458.0 | 10.8 / 42.7 / 68.5 / 457.9 | unchanged |
  | eval b16 (16, 256, 56, 56) / (16, 1024, 14, 14) / (16, 64, 112, 112) | 163.9 / 112.0 / 150.9 | 163.2 / 111.5 / 150.6 | unchanged |
  | eval (16, 2048, 7, 7) / (1, 2048, 7, 7), 3-run medians | 228.4 / 18.53 | 226.8 / 18.19 | unchanged |
  | eval guard aligned / rank 5 / L1 out / float32 / mixed / affine none | 24.8 / 78.5 / 9.24 / 325.0 / 164.0 / 163.9 | 25.2 / 78.1 / 9.24 / 326.0 / 162.5 / 162.3 | unchanged |

- Bottleneck now (zones, (16, 64, 56, 56)): DRAM / NoC — reads ≈ 16 us (DRAM-bound), combine ≈ 5 us (slice records,
  root derive ~1 us, scalars back), writes ≈ 11 us; stragglers by physical position (top rows read late, east columns
  write slowly) end ~9 us after the median core. Not done: waves of channels inside the split to overlap the write
  phase with the reads (each wave pays its own combine: ≤ 2 us modeled), a position-weighted unit split (arch-layout
  specific).
- Accuracy achieved (test_aten_batch_norm_precision_baseline.py, vs float64): bf16 (16, 64, 56, 56) train out PCC
  0.999999 / relative RMS 0.00166 (bf16 floor), saves relative RMS < 1e-6 (invstd ULP p99 6), running stats 0.00157 /
  0.00511; float32 (8, 32, 28, 28), shifted (8, 16, 20, 20) resident and stream, small-var BatchNorm3d: PCC 1.000000,
  relative RMS < 1e-5; mixed (4, 80, 20, 20) out 0.00166; InstanceNorm out 0.00166.
- Golden test progress: training slice 17/17 (every R2 golden case, dead / shifted / untouched [train], BatchNorm1d
  training), eval + rowcol + regression slice 24/24 → 35/35 expected for the whole suite (unchanged). Unit directory
  173 passed.
- Issues encountered: a fused derive struct declared inside `#ifdef TRISC_MATH` (compile error on the other TRISCs);
  a too-early `static_assert(block_tiles | channel_tiles)` in the reader for ragged split slices; one host edit landed on
  the eval descriptor first (caught by the eval unit tests). Staggered reads did not pay: the read phase is DRAM-bound
  and compute (then the combine) bound the rest. No hang.
- Tests added: test_aten_batch_norm_train.py +8 pinned cases (read depth 2 + stagger + spread, stream depth 2 fp32
  shifted, centered pass fp32 shifted, split: ragged blocks bf16, shifted fp32, no parameters, two 32-channel groups
  mixed, split off); test_aten_batch_norm_perf.py::test_perf_train + (16, 128, 112, 112) (stream regime guard);
  probes/sweep_r5_train_knobs.py (knob sweep driver).

## Refinement 6 — Speed up batch-1 and float32 ResNet inference (eval, channels outer)
- Date: 2026-12-05
- What was done (no SUPPORTED change; regions (1, 64, 112, 112) bf16 and (16, 256, 56, 56) float32):
  - Classification first (device zones, per-core kernel spans). (1, 64, 112, 112) on 64 cores: the reader's first
    barrier (x block 0 + the window's parameter rows) took 5.7 us of the 16.4 us call; without any parameter read it
    took 2.2 us (13.5 us call). Every core reads row 0 of the SAME parameter pages (C = 64: two pages per tensor, page
    p of every tensor on DRAM bank p % 8), so 64 × 8 small reads serialize on two banks — more cores made it worse
    (110 cores 19.4 us). float32 (16, 256, 56, 56): DRAM-bound (compute skipped 324 us of 327; clone 332).
  - Lamp L5 → regime `eval_outer_param_mcast` (op_design.md's deferred regime, now built): when the whole parameter
    table fits `PARAM_MCAST_TABLE_TILES_MAX` (1) staging tiles per parameter and no core's run exceeds
    `PARAM_MCAST_MAX_CORE_TILES` (48), every core's window is the whole table and the grid's first core reads the rows
    once and multicasts them (`ttnn.Mcast`, explicit fixed sender, NoC0, no handshake; `McastArgs` named args
    `param_mcast_*`, absent channel otherwise) into every other core's `cb_param_rows`. The save windows moved to their
    own CB (`cb_save_rows`, slot 5) so `cb_param_rows` is untouched until the window opens (no handshake needed).
    The whole-page-read variant of L5 was prototyped as one read per page (face 0 row 0 .. face 1 row 0, 544 B):
    −1 us vs the multicast's −4 us on 64 cores (the hot bank is byte-bound too; a 2 KB page is 4× worse) — not kept.
  - Lamp L2: `MIN_TILES_PER_CORE` 16 → 6 (110 cores at (1, 64, 112, 112); 4 and 8 within noise of 6, 6 best on the
    256 / 512-tile shapes). `MAX_CORES` 77-110 flat on float32 (DRAM-bound).
  - Lamp L1 (block / depth, double_buffer) measured, defaults kept: float32 (16, 256, 56, 56) BLOCK_TILES_MAX 8 / 32,
    depths 3 / 3, out depth 4, 8 / 4 / 4, write barrier per block: 320.6-336.5 us vs 324.0 default (noise or worse);
    batch-1 X_CB_DEPTH 4 (+ OUT 4): 12.51 → 12.25 / 11.98 us, (1, 128, 56, 56) 8.48 → 7.93 / 8.08 — 2-6 %, at the
    noise band, and the knobs are shared with training and the b16 shapes (R3's sweep: neutral) — left at 2 / 2.
  - Gate measured: the multicast on runs of 74 tiles per core is 5-7 % slower ((16, 128, 56, 56) 84.7 / 85.6 vs
    80.8 / 78.3 us, (8, 256, 56, 56) 87.1 / 85.4 vs 81.3 / 81.8) and +4 % at (16, 64, 112, 112) (157-158 vs 151 us,
    three alternations): the staggered start the hot spot gives long runs shares the DRAM / NoC better than every core
    starting its x stream at once (per-core end-time maps change shape). At 37 tiles per core within noise.
  - Reused: the reader's row staging (now one lambda for the window and the injector), the window rule (full table
    via planes_remaining = C), the table / save chains, the writer. Added: `PARAM_MCAST_TABLE_TILES_MAX`,
    `PARAM_MCAST_MAX_CORE_TILES`, `CB_SAVE_ROWS` / `bn::cb_save_rows`, reader / compute CT arg `param_mcast`.
- Perf (device kernel duration, p150b; before = R5 kernels in the same session):

  | shape | before | after | change |
  |-------|--------|-------|--------|
  | (1, 64, 112, 112) bf16 | 16.83 | 12.80 | −24 % (clone 11.25; compute-skipped floor 11.9) |
  | (16, 256, 56, 56) float32 | 327.4 | 326.3 | unchanged (clone 332; DRAM-bound) |
  | (1, 64, 112, 112) float32 (sweep) | 28.8 | 23.1 | −20 % |
  | (2, 64, 128, 128) aligned / (2, 64, 56, 56) L1 out | 24.9 / 9.2 | 22.5 / 7.9 | −10 % / −14 % |
  | (2, 64, 56, 56) / (1, 128, 56, 56) / (1, 256, 28, 28) (sweep) | 9.8 / 9.7 / 9.9 | 8.4 / 8.4 / 8.0 | −14 .. −19 % |
  | (1, 2048, 7, 7) | 18.40 | 18.30 | unchanged |
  | b16 bf16 (16, 256, 56, 56) / (16, 1024, 14, 14) / (16, 64, 112, 112) | 164.4 / 111.2 / 150.1 | 163.5 / 112.1 / 150.7 | unchanged |
  | (16, 2048, 7, 7), 3 alternations | 222 / 226 / 231 | 220 / 216 / 221 | unchanged (band 214-231) |
  | mixed (16, 256, 56, 56) / train (16, 64, 56, 56) | 163.5 / 49.9 | 162.5 / 47.0 | unchanged |
  | rowcol (4096, 1024), 3 alternations | 53.4 / 53.6 / 54.2 | 53.9 / 54.6 (CB appended last) | unchanged |

- Bottleneck now: batch-1 is data-movement bound (compute skipped 11.9 us, everything stubbed 2.9 us, full 12.8 us;
  the remaining compute exposure is the ~1.6 us table chain before the first affine). float32 (16, 256, 56, 56) is
  DRAM-bound at the clone's level: 120 MiB in 326 us ≈ 387 GB/s; per-core end times spread 1.4× by position (east
  columns last), and an oracle position-weighted split (weights from the measured per-core durations) gave 318 us
  (−2 %): the slow cores stay slow with fewer tiles — their rate is set by link contention while the others run, not
  by their share of the work. Whole-tile reads (READ_VALID_ROWS off) are no slower: the writes (64 MiB of whole
  tiles, structural) bind.
- Accuracy achieved: (1, 64, 112, 112) bf16 PCC=0.999999, relative RMS=1.65e-3; (2, 64, 128, 128) bf16 0.999999 /
  1.66e-3; (1, 256, 28, 28) mixed 0.999999 / 1.66e-3; (1, 64, 112, 112) float32 1.000000 / 5.4e-8; (16, 256, 56, 56)
  float32 1.000000 / 5.9e-8 (vs float64 native_batch_norm).
- Golden test progress: 35 / 35 passed (the eval slice's `-k` matched the whole suite).
- Issues encountered: the first gate-less build regressed (16, 64, 112, 112) by 4 % (fixed by the run-length gate);
  `DeviceZoneScopedN` in a compute kernel needs `api/debug/kernel_profiler.hpp`. No hang, no numerical failure.
- Tests added: test_aten_batch_norm_param_mcast.py (24: one / two / three receiver rectangles, a one-tile table at
  C = 512 bf16 and C = 1024 float32, a two-tile table with the knob raised, every parameter-presence variant, mixed,
  rank 5, knob off on a multi-core small-C shape, C = 513 past the cap, host regime selection incl. the run-length gate,
  program-cache re-runs with new parameter values); probes/sweep_r6_knobs.py (knob sweep driver, not collected).

## Perf 1 — perf tournament (no SUPPORTED change)
- Date: 2026-12-05
- Focus: no LOOSE_CASE is perf-flagged (no `attention:` note, no perf extras), so the targets were chosen by measured
  headroom against a same-session `ttnn.clone` of x over every golden cell of more than 32 tiles (25 cells,
  tests/ttnn/unit_tests/operations/aten_batch_norm/test_aten_batch_norm_perf_golden.py, full config of each case).
  The ResNet-50 b16 eval cells already ran at or below the clone (DRAM-bound): no idea was spent on them.
- Instrumentation (permanent, commit d70d2958178): `MaybeDeviceZoneScope` at every stage boundary of all seven
  kernels, waits split from work (reader reserve / barrier, compute waits, writer wait / flush / final barrier);
  `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` was absent from this checkout and was added (the shared one-line
  alias). Host knob `ABLATE` (compute / x_reads / out_writes) stubs a payload with its sync kept, for cumulative peel
  ablation; probes/zone_breakdown.py and probes/op_durations.py read the profiler logs. Marker budget: max 64 of 250
  per RISC on the cells measured.

### Measured breakdown (p150b, zones on, one fresh-cache run; ablation peeled cumulatively, us)

| cell (> 32 tiles) | op | clone | compute stubbed | + x reads | + out writes (all) | dominant zones |
|---|---|---|---|---|---|---|
| seq_train_bn1d (8, 64, 100) train bf16, 2 cores | 43.1 | 1.5 | 14.0 | 10.3 | 8.9 | compute_stats 14.9 + compute_normalize 15.1 (0.45 us / tile each), per-block vector chains ~12 |
| train_resnet50_layer1 (16, 64, 56, 56) split | 48.7 | 42.1 | 46.8 | 34.5 | 13.2 | reads 7-28 us by core position (DRAM), stats 11.3, reduce 2.6, normalize 6.7 |
| cyclegan_instance_norm (1, 256, 64, 64) | 19.0 | 11.9 | 17.3 | 12.8 | 8.6 | 1-tile read blocks, one in flight (x_barrier 7.5); reduce ~1 us / channel |
| train_mixed (4, 80, 20, 20) | 13.4 | 3.6 | 12.7 | 8.8 | 8.3 | reduce 1.3, store_group 1.5, parameter hot spot up to 3.4 |
| pointnet_bn1d (8, 64, 1000) eval f32 | 21.8 | 12.9 | 16.2 | 12.1 | 8.7 | reader_window_rows 8.7 (110 cores staging the same 8 pages), table 2.0, operand tiles 1.35 |
| bnneck_bn1d (16, 2048) eval | 7.0 | 1.5 | 4.3 | 3.9 | 3.5 | save chain + table 1.7 + operand tiles 1.0 |
| bias_only (3, 24, 17, 50) eval | 7.5 | 2.2 | 4.9 | 3.7 | 3.5 | table chain 1.7 / 2.6 (unpack / math) before the first affine, save derive 2.0-2.8 |
| weight_only (2, 48, 30, 40) eval f32 | 8.7 | 5.0 | 6.3 | 4.9 | 3.7 | as bias_only |
| resnet50_stem_b1 (1, 64, 112, 112) | 12.7 | 11.2 | 12.2 | 9.4 | 3.8 | DM-bound; ~1.6 us table chain before the first affine |

Ranked (roofline-gated): (1) train_rowcol per-tile passes and per-block vector chains (compute ~29 of 43 us);
(2) training's fixed per-channel costs (reduce_mean ~1-2.4 us per call, serial 1-tile reads, gathers); (3)
eval_rowcol per-core parameter staging (DRAM hot spot); (4) the eval table / save chains over whole staging tiles
in every small call's prologue. At their DRAM floor, not targeted: the b16 eval cells, float32 (16, 256, 28, 28),
train_resnet50_layer1's read phase (R5/R6 already measured stagger / spread / oracle splits there).

### Portfolio (six perf-part-optimizer subagents, two waves of three; bench numbers are the subagents')

| idea | target | verdict | focus before -> after | domain / exceptions |
|---|---|---|---|---|
| rowcol_tile_passes: train_rowcol stats + normalize per-tile passes (DEST-resident accumulators / operands, LREG group loads) | seq_train_bn1d | WIN | stats 14.53 -> 5.61 us / pass, normalize 13.13 -> 5.03 (bench); whole op 42.8 -> 24.1 | train_rowcol everywhere; eval_rowcol affine flat on golden, -4..-8 % large |
| rowcol_vector_chains: per-block vector chains on the vectors that hold them + x-first parameter landing | seq_train_bn1d | WIN | 43.05 -> 33.76 us (option C); eval bnneck 6.64 -> 5.38, pointnet 21.46 -> 18.33 | train_rowcol + eval_rowcol everywhere, no exception |
| eval_table_scoped: eval table + save derive on the staged SFPU vectors only; save pages off the injector | bias_only | WIN | 6.69 -> 5.42 us (bit-identical), 4.85 with save-last | eval outer everywhere; save-last measured +7.7 % on per-core windows ((1, 2048, 7, 7)) |
| rowcol_param_mcast: eval_rowcol parameter rows read once + multicast (reuse-shared broadcast) | pointnet_bn1d | WIN | 21.28 -> 15.40 us (bit-identical) | Ct <= 8 and > 1 core; Ct > 8 measured +5.4 / +7.5 % / 2.8x; 1 core inexpressible |
| train_read_pipeline: small resident channels read as one block | cyclegan | WIN | 18.21 -> 16.57 us (bit-identical) | whole-channel training; single-channel cores measured +22 % / +14 % -> legacy rule kept there |
| train_stats_reduce: channels-outer stats folded in LREGs, accumulated in DEST, one lane sum | train_resnet50_layer1 | WIN | 49.9 -> 47.2 us (DRAM-bound); part alone stats 10.0 -> 4.9, reduce 2.6 -> 0.15 us / core | every channels-outer training regime, no exception |

No NULL, REGRESSION or BLOCKED verdicts. Options measured but not graduated (menus in the experiment dirs):
rowcol pair variants dest_pre2 / resident_lreg2 (+3-7 % in the bench, not ported to the op); eval_table `scoped`
(fused b - rm * scale MAD: same speed, out within 1 bf16 ULP — the bit-identical variant was taken) and `scoped_merged`
(flat); train_read_pipeline `depth4` (-7.6 %, superseded by the channel block) and a fixed 1 us read-priority delay
(-7.4 % more, a hack, not graduatable); rowcol_param_mcast `cmp_rx0` (faster median, high variance from the DRAM race);
train_stats_reduce `lreg_acc` (flat vs the interleaved variant, which was taken for its better precision). No option
traded precision: none was taken that misses the golden tolerance.

### Graduated (all six; one path each, the code it replaced deleted)

- train_read_pipeline (95ed186f658, host only): whole-channel training blocks are the largest divisor of channel_tiles
  up to BLOCK_TILES_MAX. Carve-out (measured): a core owning a single channel keeps `train_block` (its only read /
  compute overlap).
- train_stats_reduce (093dea36e0a): `stats_range` is raw LLK (bn_stats_lreg.hpp); deleted ShiftedMoments (element
  and SFPU body), the packer-L1-accumulated partials and reduce_mean in channels-outer training; cb_stat_partials is
  BatchNorm1d-only.
- eval_table_scoped (d6a0ad2ef4e): bn::TableDeriveScoped / SaveInvstdScoped (bn_table_scoped.hpp), bit-identical;
  the library table chain deleted. Save pages on the last cores in the multicast regimes; carve-out (measured): per-core
  windows keep them first.
- rowcol_param_mcast (34616d7ad3c): eval_rowcol multicast through a landing CB (cb_param_landing, slot 24), compute
  and window rule unchanged. Carve-outs: Ct > ROWCOL_TABLE_TILES_MAX (measured regression), one core (inexpressible).
- rowcol_vector_chains + rowcol_tile_passes (adda0754ff0; both rewrite train_rowcol compute and were merged, measured
  together): SampleRep, raw DEST stats, ONE derive chain (bn_vec_fused.hpp), raw resident normalize, x-first parameter
  landing (train reader), one record page (train writer); eval_rowcol EvalDerive + bn::affine_tiles_run_resident.
  Deleted: reduce_mean and the moments / derive / table chains in both BatchNorm1d regimes, ReplicateVec,
  AffineSelectTiles, SelectValid, affine_tiles_run and their SFPU bodies (sfpu_bcast is no longer included); the
  rowcol programs no longer allocate cb_moments_raw / cb_moments / cb_channel_scalars or the eval table CBs.
- Fix found on the way (52aaeaf4349, not a perf change): the training writer popped train_split_combine's ragged out
  blocks across the ring end (the --dev cb_pop_front ASSERT fired since Refinement 5); it now pops one page at a time
  (measured flat).

### Whole op before / after (p150b, zones on, median of 3 runs alternated d70d2958178 / adda0754ff0, us)

| cell | cores | before | after | change |
|---|---|---|---|---|
| seq_train_bn1d (8, 64, 100) | 2 | 43.47 | 17.92 | -58.8 % |
| pointnet_bn1d (8, 64, 1000) f32 | 110 | 21.70 | 13.63 | -37.2 % |
| cyclegan_instance_norm (1, 256, 64, 64) | 110 | 19.37 | 14.74 | -23.9 % |
| weight_only (2, 48, 30, 40) f32 | 32 | 8.79 | 6.68 | -23.9 % |
| bias_only (3, 24, 17, 50) | 24 | 7.66 | 5.84 | -23.8 % |
| bnneck_bn1d (16, 2048) | 64 | 6.76 | 5.20 | -23.2 % |
| instance_norm_affine (1, 96, 24, 24) f32 | 96 | 8.91 | 7.38 | -17.2 % |
| train_f32_28 (8, 32, 28, 28) | 32 | 13.44 | 11.77 | -12.4 % |
| train_bn3d_eps (2, 32, 4, 14, 14) | 32 | 12.17 | 10.73 | -11.9 % |
| train_mixed (4, 80, 20, 20) | 80 | 13.48 | 11.94 | -11.4 % |
| resnet50_stem_b1 (1, 64, 112, 112) | 110 | 12.99 | 11.94 | -8.1 % |
| resnet50_layer4_b1 (1, 2048, 7, 7) | 110 | 18.94 | 17.41 | -8.1 % |
| pooled_1x1 (16, 80, 1, 1) | 110 | 14.61 | 13.63 | -6.7 % |
| resnet50_layer2_bn1_mixed (16, 128, 56, 56) | 110 | 81.40 | 77.81 | -4.4 % |
| train_resnet50_layer1 (16, 64, 56, 56) | 110 | 49.05 | 47.66 | -2.8 % (noise band; DRAM-bound) |
| mobilenetv3_eps (8, 112, 14, 14) f32 | 110 | 21.25 | 20.66 | -2.8 % |
| resnet50_layer4_b16 (16, 2048, 7, 7) | 110 | 229.38 | 223.56 | -2.5 % |
| unet_aligned (2, 64, 128, 128) | 110 | 23.16 | 22.64 | -2.2 % |
| resnet50_stem_b16 / layer1 / layer2 / layer3 (b16) | 110 | 152.03 / 164.59 / 83.61 / 113.01 | 150.90 / 164.88 / 83.51 / 112.95 | flat |
| resnet50_layer3_bn1_f32 / inception_affine_none | 110 | 86.62 / 34.03 | 86.38 / 34.05 | flat |
| r2plus1d_bn3d (2, 64, 16, 56, 56) | 110 | 78.85 | 80.49 | +2.1 % (noise band; the same shape in the guard set +0.3 %) |

Guard set (one representative per kernel path x layout x placement beyond the golden cells; same runs):
float32 / mixed / affine-none (16, 256, 56, 56) 329.98 / 163.76 / 164.54 -> 329.18 / 163.38 / 163.98 (flat);
train (16, 64, 56, 56) 49.34 -> 46.73 (-5.3 %), stream (16, 64, 112, 112) 178.13 -> 164.52 (-7.6 %), stream
(16, 128, 112, 112) 482.03 -> 457.02 (-5.2 %), (1, 256, 64, 64) 19.38 -> 14.59, (8, 32, 28, 28) bf16 12.55 -> 10.82;
aligned (2, 64, 128, 128) 23.24 -> 22.24, rank 5 79.31 -> 79.58 (flat), L1 out (2, 64, 56, 56) 8.51 -> 6.82
(-19.8 %); BatchNorm1d (16, 2048) 6.87 -> 5.14, (8, 64, 1000) f32 21.66 -> 13.96, (4096, 1024) 54.05 -> 49.60,
(32, 256, 1024) 101.32 -> 89.39, train (8, 64, 100) 43.49 -> 18.00, (2048, 512) 70.06 -> 26.33 (-62 %),
(32, 128, 512) stream 465.02 -> 163.78 (-65 %). No measured regression anywhere: the largest increase is
r2plus1d_bn3d's +2.1 %, inside the 2-3 % band. (Zones add a few % on the small cells; the release build compiles them
out.)

- Accuracy: golden 35/35 after every graduation, release and --dev (watcher, NoC sanitizer, asserts, LLK asserts);
  functional unit tests 152/152 release, 151/151 --dev (see below). Bit-identical to the previous kernels: the eval
  table / save values, the eval_rowcol multicast, the training block rule. BatchNorm1d training: saves and running
  stats within 9.1e-7 relative of the previous kernels (summation order), out within one rounding of x's dtype on
  8 of 51,200 elements at (8, 64, 100). Channels-outer training: the LREG fold changes only the summation order
  (two-level: per tile, then across tiles); the subagent measured its errors at or below the previous kernel's on
  21 cells incl. the shifted, dead and small-variance channels.
- Pre-existing, found, not fixed (reported): test_aten_batch_norm_train.py::test_train_paths[resident_depth2_stagger_
  spread] hangs under --dev at 7eccf2207fc as well (the reader waits at kernel end for its posted semaphore write to
  the staggered-start successor; non-default knobs TRAIN_READ_GROUPS / TRAIN_SPREAD_CORES / TRAIN_READ_DEPTH; passes in
  release). TRAIN_READ_DEPTH > 1 regresses the stream regime +10..29 % (the host cap allows depth = buffer blocks; it
  should be buffer blocks - 1); the knob's default 1 is unaffected.
- Bottleneck now: BatchNorm1d training uses only Ct cores (2 at (8, 64, 100): 17.9 us vs a 1.5 us clone) — a
  split-combine over the block's tiles is the next structural lever; channels-outer training is DRAM-bound on large
  calls and compute-bound on its 3-channel cores at (1, 256, 64, 64); train_mixed's cores all read the same parameter
  pages (a training parameter multicast); on small eval calls the multicast injector (core 0) still finishes last
  (push its rows right after the send).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| eltwise_chain + reduce_mean (AccumulateViaAdd, REDUCE_SCALAR) | capability | the chain acquires / releases / clears DEST per tile and hands results only to the packer, so no accumulator can stay in DEST across tiles; reduce_mean re-unpacks each fp32 partial and runs two full-tile SFPU reduce passes to collapse a tile that is one channel | 12590 (stats 10000 + reduce 2590, per core, DRAM stubbed, (16, 64, 56, 56)) | 5070 (4920 + 148) | aten_batch_norm_train_compute.cpp:178 (stats_range), bn_stats_lreg.hpp |
| eltwise_chain library elements AddUnary -> Rsqrt<Exact> -> MulBinary -> MulBinary -> SubBinary / Negative (eval table, save chain) | capability | no SFPU element takes a vector count (every element is a 32-vector whole-tile pass with its own init) and none fuses the derive; a staging tile holds channels in 2-8 of its 32 vectors | 6694 (whole op, (3, 24, 17, 50)) | 5415 | aten_batch_norm_compute.cpp:172 (derive_channel_table), :162 (save chain), bn_table_scoped.hpp |
| eltwise_chain (CopyTile x + CopyTile sample + SubBinary + SelectValid + MulBinary + 2 L1-accumulating packs) | capability | CopyTiles of two CBs make the chain re-init every element and reconfig srcA per tile; it re-unpacks the operand tile per tile and cannot keep accumulators or an operand in DEST across tiles | 14530 (per 32-tile block, bench) | 5610 | aten_batch_norm_train_rowcol_compute.cpp:190 (stats_pass), bn_rowcol_sfpu.hpp |
| eltwise_chain (CopyTile x + CopyTile scale + CopyTile shift + AffineSelectTiles) | capability | no input mode keeps an operand tile resident in DEST across a run (Scalar inputs are re-unpacked per tile) and every section release clears DEST; the resident path needs `_llk_pack_dest_section_done_<..., false>` (Blackhole LLK only) | 13130 (per 32-tile block, bench) | 5030 | aten_batch_norm_train_rowcol_compute.cpp:274 (normalize), bn_compute.hpp:120 (affine_tiles_run_resident) |
| reduce_mean (REDUCE_COL / REDUCE_ROW, two calls) + moments / derive chains + bn::ReplicateVec (sfpu_bcast) | capability | library elements are whole-tile passes with no vector scope, reduce_mean costs a pack + unpack per call, and the sfpu_bcast broadcast leaves SFPU state (its replay program / the LREG6 lane mask) that a later element's init does not reset — it measurably slowed the following per-tile chains (stream (32, 128, 512): 394 vs 446 us with the old sample chain) | 6959 (reduce + moments + derive + operand tiles per block, math thread, (8, 64, 100)) | 2089 | aten_batch_norm_train_rowcol_compute.cpp:251 (DeriveAc chain), :184 (SampleRep), bn_vec_fused.hpp |
| table chain + bn::ReplicateVec chain (eval_rowcol operand tiles) | capability | as the row above: the per-block scale / shift are one vector, the library computes and broadcasts whole tiles through an intermediate table page | 6636 (whole op, (16, 2048)) | 5378 | aten_batch_norm_compute.cpp:258 (EvalDerive), bn_vec_fused.hpp |
