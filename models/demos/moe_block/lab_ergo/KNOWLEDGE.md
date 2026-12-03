# Ergo lab: knowledge and experience

What we learned on the way: facts, traps, tools, where things are. Results (numbers per experiment) live in
`PLAYBOOK.md` Results and `results/E<n>.md`; this file keeps what is true beyond one experiment.

**Rules for adding:** append, don't rewrite (several agents write at once: add with one `cat >> KNOWLEDGE.md <<'EOF'`
under the right heading, or a new heading at the end). Each entry: the fact, the evidence (file:line, a measurement,
an experiment id), the date. If an entry turns out wrong, don't delete it: strike it (`~~...~~`) and add the
correction under it with its evidence.

## Measuring

- **Slow dispatch skews multi-core timings.** The host launches the cores one by one: FIRST TO LAST START is ~770 us
  (100 cores) to ~910 us (120 cores, ~7.6 us a core), and it is inside DEVICE KERNEL DURATION. Subtracting it gives
  only a lower bound. Time multi-core ops with fast dispatch + `--profile` (FIRST TO LAST START <= 2 us). Single-core
  ops are fine under `--slow` (~0.1 us). (E1, E0, E2; 2026-12-01)
- **p300c grid:** fast dispatch 11 x 10, slow dispatch 12 x 10 (a Galaxy chip's). The flat expert uses the same 100
  cores on both, so 11 x 10 fast numbers stand for it. (smoke test, E1; 2026-12-01)
- **Tracy and pytest selection:** with `--profile`, pass a node id (`file::test[id]`). A quoted `-k "a and not b"` is
  split by tracy and collects nothing. (E1; 2026-12-01)
- **Always print FIRST TO LAST START next to a duration**; parsers: `e0_parse.py` (by signpost), `e2_parse.py` (CSV
  rows mapped to the run log). (E0, E2; 2026-12-01)
- Medians of >= 5 calls after 1 warm-up; spreads were < 0.5% on one core. (E2)

## Platform facts (Blackhole, p300c QuietBox)

- **Fabric max payload 15232 B** (`tt_metal/fabric/erisc_datamover_builder.hpp:384`: 16 KB channel buffer less the
  header), default 4352. It can't be raised. Tests set `rc.max_packet_payload_size_bytes`. A bf16 row at H 8192 + trailer
  (16416 B) doesn't fit: the combine rejects it at `combine_program.cpp:169`, the dispatch at
  `sparse_dispatch_2d_device_operation.cpp:94`. (2026-12-01)
- **L1 bank 1452096 B** measured (chip 3); the combine's arena budget is 1415168 B (1382 KB) a core. (E3)
- **TRISCs have no FPU**: float adds on a TRISC are software float (adding 4 partials a row cost +6.9 us a block).
  Keep float math on the FPU / SFPU. (E2)
- One core reads a 16 KB row from DRAM in ~0.66 us. (E2)
- Under load a p300c sits at its power limit (~122 of 125 W), AICLK ~1300-1325 instead of 1350 MHz.
  (weight_streaming/README.md)

## Compute (LLKs, generic ops)

- ~~**Blaze's RMS norm** = `models/demos/deepseek_v3_b1/unified_kernels/rmsnorm.hpp` ...~~ **Wrong: that is tt-metal's
  deepseek_v3_b1 (decode) code, not tt-blaze.** It is built on metal's `api/compute/experimental/{mul_reduce_scalar,
  add_rsqrt, rmsnorm, pack_block}.h` + `mul_reuse_dest`; E2 measured those pieces. As an op (`RMSNormSingleCore`, one
  row [1, W] as W/1024 32x32 tiles, one core): 0.52 / 0.81 / 1.38 us a call at W 1024 / 4096 / 8192 (bf16 or fp32
  DEST about the same), and the output scale is 0.2-2.3% low vs torch (`test_e2b_blaze_rmsnorm.py`, chip 2). (2026-12-01)
- **tt-blaze is a separate repo**: github.com/tenstorrent/tt-blaze, cloned at `/localdev/mstaletovic/tt-blaze`
  (e3ded59, 2026-12-01). Its RMS norm: custom SFPU LLK `batched_row_norm`
  (`blaze/kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/batched_row_norm.h`, "temporary public LLK
  pending upstream"): a single-pass in-DEST per-row RMS norm over <= 8 tiles, a (32,32) tile viewable as one row's 1024
  values, stats as fp32 or hi+lo double-bf16 (~15 bits). Ops: `blaze/ops/micro/{rmsnorm, sum_of_squares,
  rmsnorm_dist_rsqrt_scalar, rmsnorm_dist_scale_apply}`, `blaze/ops/fused/{row_rms (deferred: gamma folded into the next
  matmul, partial sums by a matmul against ones, gathered, RsqrtScalar), rmsnorm_chunked (a row's columns over C cores,
  hi+lo partial pages exchanged), distributed_rmsnorm, ...}`. Not yet measured by us. (2026-12-01)
- **`mul_reduce_scalar` truncates**: it moves fp32 products through srcA in the unpacker's srcA format (bf16), so
  sum(y^2) is ~0.5% low. Reconfiguring srcA on the unpack side brings it to -0.3% (the math-side reconfig alone does
  nothing). A fully fp32 sum needs the SFPU. (E2)
- In a per-row norm, the sum itself is ~25 ns a tile. The cost is the serial reduce -> rsqrt -> pack -> unpack
  chain each row; batch the rsqrt over 32 rows if it matters. (E2)
- `ttnn.rms_norm` on interleaved input uses only R/32 cores (~126 us per expert at H 8192); block-sharded is 8x faster.
  (E0)
- `ttnn.matmul(..., activation="relu")` on the auto path runs a separate relu op; `fused_activation` in a program config
  fuses it. 1D configs win at small M, 2D multicast at large M; `1d16` at M 640 x K 8192 clashes CBs. (E0)
- bf4 weights alone bring the expert PCC to ~0.985 against fp32 weights; ops against bf4-rounded weights are 0.9997+.
  (E0)

## Flat routed expert

- **Sub-block rows follow the x ring:** `gu_dst` (`flat_routed_expert_plan.cpp:62`) allows full 8-tile DST row passes
  only if the x ring holds a sub-block's whole K (Ht/8 <= x_slots). The ring tops out at 24 slots; H 8192 has 32
  K-blocks, so it drops to 64-row sub-blocks, ~2x the cost a row. (E1)
- A sub-block size can be forced for A/B through `arena_bytes`. (E1)
- At H 8192 (gated proxy) the flat expert takes 101 of 120 cells: 64 gate/up, 32 down, 4 relays, 1 spare. (E3)
- `y_quant.hpp` (branch `flat-expert-quantize-lb`) already reduces each row on the down compute's SFPU (amax); a sum of
  squares rides the same pass for ~+1.74 us a 32 x 256 block. (E2)

## Combine

- **Accumulators: `A = min(kAccMax, cells, kHandoffDests - ports)`** (kHandoffDests = `L1_MAXD` = 32 in
  `y_row_major.hpp`). At H 8192 that gives 19 cells: A = 11 with ports apart, 19 on the ports. Not 32. (E3)
- What binds is the fp32 sums a core, `ceil(o/A) x H x 4`, not kAccMax. (E3)
- `ttnn.experimental.moe_block.combine_auto` plans on the host; `combine_plan_model.py` mirrors it (9000/9000 cases).
  (E3)
- kAccMax 64 touches: kPlanWords 2048 -> 4096, kPlanWant >= 80, the head's planner, `accumulator_reader.cpp`
  136-143 scratch, kHandoffDests / L1_MAXD arrays, `kFlatYL1Args` -> 328 runtime args. (E3)
- bf16 sums break snap determinism (exact only in fp32 while |sum| < 2^24 q). (E3)
- The combine can't be built on one chip (the block's resources need a 2D fabric). (E3)

## Process

- Agents sharing one build: no C++ rebuilds, no edits to shared files (kernels are JIT: new kernel files are fine). C++
  work goes in its own worktree + build. (2026-12-01)
- One chip per agent via `scripts/run_safe_pytest_fanout.sh --chip N`. (2026-12-01)

## Targets

- **The main target is the half Galaxy 4x4** (SP 4 on the ring x TP 4 on a line, 16 experts a chip); the 8x4 is
  secondary. Size experiments to the 4x4 per-chip load: 16 experts, T/2 rows a chip, T/16 tokens owned; QuietBox proxy
  Ergo-64 on the 1x4 at T/4. (user, 2026-12-01)

## Flat expert: the K block and the 128-row sub-block (coordinator, from the code, 2026-12-01)

- The K block is fixed: `kKBlk = 8` tiles (256 K values) per x block and per gate/up weight block
  (`flat_routed_expert_plan.hpp:26`). H 8192 -> Ht 256 tiles -> 32 K blocks per sub-block. An x slot = mt x 8 tiles
  (mt row tiles, up to `MT_MAX` 4 = 128 rows); x tiles are bfp8, 1088 B (2048 with `x_bf16`). x ring sizes tried:
  24 / 16 / 12 slots (`flat_routed_expert_plan.cpp:276`).
- Why 128 rows needs the whole K resident: fp32 DEST holds 4 tiles in half sync; 128 rows x 2 tiles (a gate/up pair)
  = 8 output tiles. "Row passes" (`gate_up_compute.cpp:142`) run the K loop once per pass over the SAME x blocks,
  so every K block of the sub-block stays in the x ring until the last pass (X_SLOTS >= NK_GU).
- A finer K block does not help: the condition is in bytes. 128 rows of x over the full K = 4 x 256 x 1088 = 1.11 MB,
  whatever the block size; with the weight ring (2 x Ht x 2 x 576 = 590 KB) that is 1.70 MB > the 1.38 MB arena.
  Even 24 slots (835 KB + 590 KB = 1.43 MB) is just over the budget.
- Ways back to 128 rows without full-K x residency: (1) full-sync fp32 DEST (8 tiles, one pass over K, x blocks
  popped as used): it exists, but only for the units path (`gu_full_sync`, plan.cpp:345: gwt > 4). It loses pack/math
  overlap, but the pack happens once per 32 K blocks. (2) K outer, row passes inner, with partial outputs packed with
  packer L1 accumulation (8 fp32 tiles = 32 KB a core): x for one K chunk resident. (3) bf16 DEST (8 tiles a half):
  bf16 accumulation over 256 K tiles, probably too lossy. Not measured yet.

## Full-sync gate/up (E1b, chip 1, 2026-12-01)

- **Full-sync fp32 DST (8 tiles, no row passes) restores 128-row sub-blocks at H 8192**, with x streamed. Ergo proxy
  -24 / -27% at 2500 / 5034 rows a chip, now 1.29x GLM a row (the H ratio). It is also not worse for GLM (-3 / -9 / -1% vs
  row passes). The pack is once per 32 K blocks, so losing the math/pack overlap of half sync costs nothing visible.
  Lab switch: `FLAT_LAB_GU_FULL_SYNC=1` (+ `FLAT_LAB_XSLOTS=n`) in flat_routed_expert_plan.cpp. (results/E1b.md)
- With full-sync the x ring size (8-24 slots) matters < 7%; at 24 slots the flat arena hits 1.448 MB of the 1.452 MB
  bank, at <= 16 it is 1.247 MB (the down side sets it). Keep the ring small; the L1 goes to the combine.
- **Installing a rebuilt ttnn:** Python loads `build/lib/_ttnncpp.so` (the installed copy, via `ttnn/ttnn/_ttnn.so`'s
  rpath), not `build/ttnn/_ttnncpp.so`. `cmake --build` alone doesn't update it. With other agents running, swap it
  by rename (`cp build/ttnn/_ttnncpp.so build/lib/.tmp && mv -f build/lib/.tmp build/lib/_ttnncpp.so`): running
  processes keep the old inode, and an in-place overwrite could crash them. lld writes its output by temp + rename too, so an
  incremental relink is safe for running processes.
- **p300c: 2 chips a board** (chips 0+1, 2+3 here). After a hang, resetting one chip alone left it failing
  "failed to initialize FW"; resetting the board (both chips) fixed it. The fan-out runner now resets the board and treats
  "failed to initialize FW" / "device timeout, potential hang detected" in the log as a hang.
- `test_e1_plan` under fast dispatch hits a teardown device timeout (the plan-only test); run it with `--slow` as E1 did.

## tt-blaze RMS norm (E2b, 2026-12-01, chip 2)

- **Using tt-blaze headers from our JIT kernels works unmodified**: pass `compiler_include_paths=[<tt-blaze root>]` to
  `ttnn.KernelDescriptor` (the nanobind takes it; the JIT adds `-I` for it and for the kernel's own directory) and include
  `blaze/kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/{batched_row_norm,bcast_col_dest_reuse}.h`,
  `blaze/kernels/{accumulate_squares_partial,bcast_fidelity}.hpp` by their blaze paths. No copy, no adaptation needed:
  tt-blaze pins tt-metal 11b61c1f (2026-11-30, submodule not checked out); our branch (merge base 94430e9, 2026-11-06)
  already has everything they use (`_calculate_sqrt_body_`, 8-arg `subvec_transp`, `get_dest_max_tiles[_rt]`,
  `experimental/llk_unpack_A_rmsnorm_api.h`). (`kernels/e2b_*.cpp`, `test_e2b_*.py`; E2B_BLAZE_ROOT overrides the path.)
- **batched_row_norm handles at most 8 independent rows a tile** (NUM_ROWS in {1,2,4,8}; a (32,32) tile is "stacked"
  (M,32) tiles). A standard 32-token tile (32 independent rows, our down core's y block) is not a layout it supports.
  For a combine row (1 row = 8 flat 32x32 tiles) it is NUM_ROWS 1, TILE_H 32, NUM_TILES 8. (ckernel_sfpu_batched_row_norm.h:1-25)
- **blaze's own RMSNorm op does not use the SFPU single pass for 32x32 tiles**: it squares on the FPU into one DEST tile
  (`accumulate_squares_partial`), reduces + rsqrt that one tile on the SFPU (`batched_row_reduce_scale_add_rsqrt`, result
  in face 0 column 0), then multiplies on the FPU with `bcast_col_dest_reuse` (srcB = that DEST column). The SFPU
  single pass (`batched_row_rmsnorm`) is only for short (M,32) tiles. (blaze/ops/micro/rmsnorm/kernels/op.hpp:405-447)
- **SFPU single pass over a 8-tile row is SFPU-bound: 1.42 us a row** (copy + sum + scale, bf16 half or fp32 full sync
  the same), ~ +0.9 us over the FPU accumulate, no better than E2's mul_reduce_scalar two-pass (1.46). But it is exact:
  fp32 DEST scale error 1e-7, bf16 DEST 1.5e-5 (stats in fp32 LREGs). (E2b S_*)
- **`bcast_col_dest_reuse` (and any DEST->srcB/srcA move) truncates to the srcB/srcA format the unpacker set** (bf16 =
  the row CB's): 1/RMS lands -0.27% low (mean). `reconfig_data_format_srcb(<an fp32 CB>)` before the bcast init brings it
  to -0.036% (tf32). Same for `mul_reuse_dest<DEST_TO_SRCA>` (g multiply): reconfig srcA to an fp32 CB first (-0.27% ->
  -0.07%). Reconfigure back to the row CB before the next chunk's unpack of the row, or the output is garbage. (E2b F/T/G)
- **Math fidelity is the biggest lever on the combine's FPU work**: HiFi4 -> HiFi2 takes today's accumulate (A) from 515
  to 286 ns a row and the FPU-path norm (F_bf16) from 1193 to 622; but HiFi2 biases bf16 x bf16 products ~-0.3..-0.4%
  (scale), LoFi -2.4%. Check which fidelity the real accumulator runs. (E2b, `E2B_FID`)
- **g multiply via `mul_reuse_dest` costs ~105 ns a tile at HiFi4** (~850 ns a row of 8, more than the norm), ~65 at HiFi2. (E2b *_g)
- **fp32 x bf16 matmul (fp32 in0, bf16 ones in1) gave NaN**; fp32 x fp32 works (tf32 srcA). (E2b P1)
- `copy_tile` of an fp32 CB truncates to tf32 (-1.7e-4 on a scale) unless the CB is `UnpackToDestFp32`
  (`ComputeConfigDescriptor.unpack_to_dest_mode`, a 64-entry list): then exact to 1e-7. (E2b P0_sfpu_u2d)
- **Trap, unexplained**: in `test_e2b_combine.py` every variant with the g multiply (an L1-backed 64-page g table pushed
  once by the feed) hangs under fast dispatch and passes under `--slow` (E2's C, the same pattern, passes fast). Single
  core, so all E2b timing is `--slow --profile` (as E2). Each hang = a chip reset.
- blaze's distributed pieces: `SumOfSquares` = mul_reduce_scalar (E2's B pass 1, same truncation); `RsqrtScalar` sums
  partial tiles elementwise (add_reuse_dest) then add_rsqrt (whole tile); `ScaleApply` = bcast scalar from a CB;
  `RowRms` = squares (bf16, packed) + matmul against bf4 ones -> (M,32) partial tile, gather, RsqrtScalar.
  On our down block RowRms costs +1.01 us a 32x256 block vs +0.33 for E2's diag(Y Y^T) (and 5x the error: +3.5e-4
  bias from the bf16 squares). (E2b D4)
- **Combine scalar path, batched (E2b, 2026-12-01)**: with the down cores' partials, 32 routes' w x rsqrt(sum/H+eps)
  in one tile costs 14-21 ns a route (SFPU row sum + `_calculate_sqrt_body_`, exact with UnpackToDestFp32), and the
  per-row apply via an SFPU-filled DEST column + `bcast_col_dest_reuse` costs A + 31..81 ns. Whole norm on the combine:
  ~+50..100 ns a row (~1% of the 4x4's 8.5 us), vs +1.1 us for E2's per-row scalar chain. (results/E2b.md 2b)

## metal's experimental rmsnorm.h (coordinator, 2026-12-01; user's pointer)

- `tt_metal/hw/inc/api/compute/experimental/rmsnorm.h` (Blackhole only) has two pieces E2/E2b did not use:
  `rmsnorm_mul_bcast_scalar_reuse_tiles<num_tiles>` (multiply each unpacked row tile by a scalar that STAYS in DEST,
  DEST->SRCB reuse: no pack -> CB -> unpack round trip for the scale, which E2 found dominates its pass-1 ~1 us), and
  `mul_reduce_scalar_chunked_tile<num_tiles, dst_capacity>` (sum of products for rows longer than DEST, one DEST slot as
  the accumulator: our 8 fp32 tiles vs 4 a half). `_fidelity` variants and an fp32 input-scale toggle came in #57943.
  Users: deepseek_v3_b1 rmsnorm.hpp / sampling.hpp; tests: tt-llk `rmsnorm_bcast_scalar_dest_reuse_test.cpp`,
  `mul_reduce_scalar_chunked_test.cpp`, `tests/tt_metal/tt_metal/test_kernels/compute/rmsnorm_chunked.cpp`.
  It doesn't solve g (per element, not foldable). Measured in E2c.

## Non-gated flat expert (E4 v0, chip 1, 2026-12-01)

- **Non-gated maps onto the pairs layout with np = up tiles a core**: a core's h K-tiles are `cg * np + p` as for pairs,
  so the reader, the h exchange and the down side need no change; only the gate/up width (`gw = np`), `h_slot(j) = j`,
  the activation (relu2 in place) and the weight packing (up tiles only) differ. Switch `FLAT_LAB_NONGATED=1`.
- **At I 4096 the down core is L1-bound**: one expert's down slice = It x pcd tiles x 576 B = 128 x 8 x 576 = 590 KB,
  and the down ring must hold >= 1 whole expert (every sub-block of the expert reuses it; `dring` default 2 with pin,
  1.5 without). One 128-row h buffer = It x 4 x 1088 = 557 KB. So v0 runs `dring` 1.0, pin 0 and 64-row sub-blocks.
- SFPU element-wise activations on the gate/up compute's PACK thread go through `SFPU_BINARY_CALL(..., fn, (fp32, 8),
  t, t, t, VectorMode::RC)` with an `fn(src, unused, out)` that walks 8 dst_reg rows (see relu2_sfpu.hpp / glu_faces.hpp).
- Editing plan.hpp (a header) rebuilds ~20 targets in ~15 s; a nanobind change also needs `ttnn/ttnn/_ttnn.so`
  swapped (it is a copy too, not a symlink), by rename like `build/lib/_ttnncpp.so`.

## metal rmsnorm.h on the combine (E2c, 2026-12-01, chip 2)

- **`rmsnorm_mul_bcast_scalar_reuse_tiles<N, clear_dest>`** (api/compute/experimental/rmsnorm.h; LLK
  tt-llk/tt_llk_blackhole/llk_lib/experimental/llk_math_rmsnorm_bcast_scalar_dest_reuse.h): MOVD2B moves row 0 of the
  DEST tile `src_index` into srcB, then an ELWMUL MOP with SRCB_BCAST_ALL over N tiles unpacked from the CB
  (element [0][0] is the scalar). `clear_dest=true` ZEROACCs the whole half/full section AFTER the MOVD2B, so src may
  equal dst (the scalar's slot is overwritten): that is how deepseek_v3_b1 fits row + scalar in one section. ELWMUL
  accumulates into DEST, so with `clear_dest=false` clear the output slots yourself
  (`_llk_math_rmsnorm_clear_product_tile_<cap, fp32>(j)`, needs a zero-increment ADDR_MOD_1, which the rmsnorm init sets).
  Cost: given a ready scalar, it is A + 35 ns (fp32 half) / + 16 ns (bf16) a row at HiFi4, ~ +0 at HiFi2: cheaper than
  blaze's `bcast_col_dest_reuse` + SFPU face fill (E2b T: +81 / +31). (results/E2c.md R2t)
- **The scalar move DEST -> srcB truncates to the srcB format the unpacker set** (bf16 from the row CB): scale -2.7e-3.
  `reconfig_data_format_srcb(<fp32 CB>)` before the rmsnorm init -> -3.6e-4 (tf32). Same fix as E2b's bcast_col.
  #57943 does not touch this. (E2c TF32B)
- **#57943's fp32 `input_scale` on `add_rsqrt_tile`** only replaces the reduce's scaler (1/sqrt(H) through a bf16 srcB
  fill, applied twice) by an fp32 1/H in the SFPU: worth ~3e-4 of scale error at H 8192 (one-tile sum: +1.71e-3 ->
  +1.38e-3). It does NOT remove the DEST -> srcA / srcB truncations. With every fix (input scale, srcA and srcB in fp32
  CB format) a mul_reduce_scalar sum is still ~0.27% low (scale +1.3e-3); without the srcA fix +2.3e-3. (E2c)
- **`mul_reduce_scalar_chunked_tile` is slow**: 8 tiles at cap 4 = 3 batches, each with per-tile products, a scaler fill,
  and a full-tile SFPU `fill_tile` / `add_binary_tile` for the cross-batch accumulator: R1 with it costs +2.25 us a row
  (HiFi4) vs +0.96 us with `mul_reduce_scalar_tile<.., accumulate_in_one_tile=true>` (fp32 DEST accumulates the 8
  products in one slot, no DEST capacity limit). Use the one-tile form; the chunked one only matters for bf16 DEST,
  where one-tile accumulation rounds each running sum to bf16 (R1o_bf16 scale -6e-3 vs chunked -2e-3). (E2c)
- **Multi-tile `rmsnorm_*_reuse_tiles<N>` (N > 1) on Bfp8_b rows gives garbage** (1e38): the unpack MOP walks N tiles
  by Z increments; with N = 1 per call it is correct (R2s1_int8), at ~+100 ns a row for the per-call overhead. (E2c)
- `static_assert` inside an `if constexpr` branch of the non-template `kernel_main` is not discarded: it fires for every
  variant. Use a comment or a dependent condition. (E2c)
- The sum of squares of a landed row costs what `mul_reduce_scalar_tile` costs at the program fidelity (PR #57943's table:
  8 tiles one-tile 908 cycles HiFi4, 484 HiFi2): that is ~93% of the combine-side norm's extra cost once the scalar stays
  in DEST. Summing 32 fp32 partials per row on the FPU (1-tile mul_reduce x ones) is ~290 ns (HiFi4) a pass: batch it
  (E2b P0, 21 ns a route) rather than per row. (E2c R2p)

## Flat expert internals learned in E4 v1 (2026-12-01)

- **Wait accounting recipe**: `DeviceTimestampedData("NAME", cycles)` from any RISC lands in the device profiler log as
  TS_DATA rows (zone name = NAME, `data` = value); read the wall clock with `RISCV_DEBUG_REG_WALL_CLOCK_L`. Lab
  macros in `flat_routed_expert/device/kernels/lab_prof.hpp`, analyzer `e4_timeline.py` (per-role, per-RISC).
  cb_wait_front is the UNPACK thread's wait (TRISC_0), cb_reserve_back the PACK thread's (TRISC_2).
- The profiler log's core_x / core_y are the virtual (translated) coords = `device.worker_core_from_logical_core`.
  (A stale e4_roles json from another plan mixes the roles up: delete them per run.)
- Down compute runs one row tile at a time (rt 1, ct pcd), re-unpacking the expert's whole slice per row tile, so the
  down sub-block size barely changes its compute; it sizes only h buffers and the h exchange's granularity.
- **The h exchange is lockstep**: a gate/up core may send h(v) only once EVERY down core is done with down(v - HBUF)
  (the coordinator's GO = min of the done words). One slow down core (DRAM weight stalls) stalls all.
- **se_dyn_build sorts experts by sub-block count** (most first): every role must use the same key, or the roles list
  the experts differently (`SE_SORT_RPS` when roles' sub-blocks differ).
- The planner's arena budget is the whole L1 bank (1,460,288 B on p300c chip 1 at the time); the down core's L1 =
  ring (dring x It x pcd x 576 B) + hbuf x It x mt_d x 1088 B + out; the gate/up core's = 2 experts' slices + x ring.
- Slow dispatch "last kernel start -> last kernel end" is a usable 12 x 10 metric (all cores block on each other);
  it reads ~170 us below fast dispatch's span for the same 11 x 10 plan at T 5120 (bias, compare within one mode only).
- Blackhole ETH dispatch is not available here ("No core coordinate found ... ETH"): fast dispatch means 11 x 10.

## deepseek_prefill routed-expert ops on the p300c (E5, chip 0, 2026-12-01)

- **Harness:** `test_e5_deepseek_re.py` (case id `<op>-<model>-<E>-<R>-<nd|il>[-m<cap>]`), parser `e5_parse.py`. It calls
  `unified_routed_expert_moe`, `moe_fused_swiglu` and `hybrid_routed_expert_moe` directly with E local experts, x the bf16
  ROW_MAJOR dispatch buffer (their production path), weights placed like `TtRoutedExpert` (as_tensor host bf4 once,
  `to_device` E times with `routed_expert_weight_memory_config`, ND-sharded = Blackhole default).
- **Trap: keep device tensors and the device in the same scope.** With the default function-scoped `device` fixture a
  module-level weight cache ends up on a closed device: `moe_fused_swiglu: w_gate[0] must be on the activations
  device`, then a segfault (exit 139). Use `pytestmark = pytest.mark.use_module_device` (as their tests do).
- **Trap: `moe_fused_swiglu` on its DEFAULT grid (core_grid=None = the full 11 x 10 fast-dispatch grid) HANGS** (device
  timeout on the first call, GLM shape, 2 experts x 160 rows, ND weights). On 11 x 8 (`ttnn.UNIFIED_ROUTED_EXPERT_CORE_GRID`,
  what TtRoutedExpert / the hybrid pass) it runs. Don't run it at 11 x 10 (each hang = a board reset, chip 1 too).
- `hybrid_routed_expert_moe` requires `hybrid_token_threshold < max_dispatched_tokens_per_expert` (hybrid_routed_expert_ffn.cpp:99).
- All three are gated SwiGLU only (Silu / SituGlu / SwiGluOai / ClampedSiluGlu): no non-gated relu2. LoFi, bf16 DEST
  (moe_fused_swiglu rejects fp32 DEST / packer_l1_acc), bf8 x and h, bf4 weights.
- **The deepseek ops reproduce their p150b perf gates on our p300c (fast dispatch, chip 0) within ~1%**, e.g. unified GLM
  1 expert 1024 rows 232.4 us (gate 232.4), swiglu GLM 128 rows 65.6 (65.6). p150b numbers in their perf tests transfer.
- **No cross-expert overlap in unified / moe_fused_swiglu / hybrid**: 16 experts cost 16 x one expert, less 1-5%
  (GLM R 160: unified 86.9 us alone vs 82.4 an expert in 16). Each expert is a closed fill -> compute -> drain. The flat
  expert overlaps the weight stream with compute across experts: GLM 16 experts R 164: flat 964 us vs unified 1319 /
  swiglu 1321 (E5).
- **Weight-stream efficiency at ~32 rows an expert (16 experts, ND / bank-packed weights)**: flat 82-83% of the DRAM
  floor, moe_fused_swiglu 77-79% (every core reads its own resident slice, no multicast), unified 51-61% (11 column
  senders multicast double-buffered K blocks with a per-block handshake). ND-sharded vs interleaved: -12..-27% time at R 160.
- **unified's compute efficiency is the best seen**: 73-74% of the 88-core LoFi peak at 5120 rows (GLM, dsv3); marginal
  ~0.23 us a row at H 8192 / I 2048 gated (~90% of 88-core peak). Every core does gate/up AND down (M over 8 rows,
  N over 11 columns; h all-gathered within the 11-core row by multicast).
- moe_fused_swiglu's per-core L1 at H 8192 I 4096 is 1678 KB (> 1460 KB budget): resident gate+up (2 x kr_pad 32 x
  hn_pad 12 tiles), resident down, x 8 x 32 tiles, H 3 x Ht. Its capacity arg (input_m_tiles) > 8 tile rows adds a 2nd
  x slot (557 KB at H 8192) and costs +13% at ergo2k R 160 through L1 fallbacks. (E5, results/E5.md)

## QuietBox as one 1 x 4 mesh (E6, 2026-12-02)

- Mesh descriptor: `lab_ergo/qb_1x4_ring_mgd.textproto` (dims [1, 4], [LINE, RING], 2 channels) with
  `torus_x_device_params` (FABRIC_2D_TORUS_X). A [LINE, LINE] descriptor with fabric2d also opens.
- **After a single-board reset (the fan-out runner's `tt-smi -r <chip> <peer>`) the inter-board Ethernet links do not
  train**: a later 4-chip mesh fails "Fabric Router Sync: Timeout ... Ethernet handshake likely failed" (or the ring
  descriptor "has no embeddable MGD fallback"). A full `tt-smi -r` (all 4 chips) fixes it. Take the global lock first:
  `flock -x /tmp/tt-device.lock tt-smi -r`.
- 4-chip runs go through the plain `scripts/run_safe_pytest.sh` (it takes /tmp/tt-device.lock exclusive and waits for
  the fan-out runs).

## Fused shared-expert RMS norm (E7, 2026-12-02, chip 2)

- **A CB ring used with multi-page reserve/push must have a capacity that is a multiple of every chunk size, odd tails
  included**: `cb_reserve_back(cb, n)` + n contiguous packs/writes from the write pointer do not wrap inside the
  chunk. E7 v0 had cb_out = 8 pages, chunks of 4 with a 3-tile tail (23 column tiles a core): the 2nd row tile's
  chunks straddled the ring end and wrote past it (garbage/NaN in 19 of 23 tiles). Make such CBs resident (no wrap)
  or keep the chunk size a divisor of both the capacity and every chunk. (E7)
- **ELWMUL accumulates into DEST** (Blackhole; `llk_math_eltwise_binary.h` comment, no ZEROACC on the standard path):
  `mul_tiles(cb_x, cb_x, j, j, 0)` over j inside one acquire gives sum_j x_j^2 element-wise in fp32 DEST - a cheap
  sum of squares with no pack per tile. Verified numerically (PCC 0.999997 for the full norm). (E7)
- p300c fast-dispatch virtual NoC x of logical columns 0..10 = 1..7, 10..13 (8, 9 are not Tensix), y 2..11.
  A multicast rectangle across x 8-9 works (num_dests = the Tensix count). `generic_op(io, ProgramDescriptor)` on the
  `device` fixture runs as a 1x1 MeshDevice (SPMD form). (E7)

## The Ergo block on the QB (E6, 2026-12-02)

- **QB per-op rooflines**: `e6_roofline.py` (dispatch, experts + combine, tail: the artifact's resource model, tail =
  each chip's H / TP block of its owned rows) and `e6_artifact_head.py` (the head: the artifact's schedule() ported
  verbatim - x all-gather overlapped with gate / up as shards land, RS streamed behind down). QB links measured
  22.7 GB/s a link direction (all-gather 16 MB a chip, test_e6_linkrate.py): 200G, the model's 25 GB/s holds.
- **Block perf on the QB = tracy eager** (`test_e6_profile` + `e6_parse.py`: each op's k-th occurrence on each device is
  one call, the slowest chip). The real-time profiler (op_checks.op_device_times / traced_op_device_times) returns no
  records on this QB build.
- **Rows > the fabric payload**: dispatch (`row_part_bytes`, CT arg 8, pieces on one connection, header flushed
  between) and combine (`REC_PIECE_BYTES` / `REC_PIECES`, each piece its own rotation header, trailer in the last
  piece, the send window reserves a row's headers). Pieces on one connection land in order (fabric VC ordering), so the
  receivers are unchanged. Head and tail move tiles: no row limit. The mesh's payload: `moe_block_fabric_payload` capped
  (the lab test's E6_PAYLOAD, 12288 default: the tail is ~5% faster than at 15232).
- **The combine's expert id**: routing_planner.hpp's header word now carries the GLOBAL expert (chip x epc + local) in
  bits 24..31 (no other reader of those bits); `source` there is the token's HOME chip, not the expert's.
- **Per-route norm** (since E6d one path; registry `_lab_set_route_norm(addr, eps)` on the raw binding
  `ttnn._ttnn.operations.experimental.moe_block`, set before the block is planned): the down cores multiply y by g[e]
  and send each row's partial sum of squares in the slot's 1 KB partials area; the accumulator reader sums the
  partials (integer-aligned, soft float) and puts s = w x rsqrt(sum / H + eps) in word 0 of an fp32 page (CB 9); the
  compute multiplies the row by s on the SFPU. It needs <= 6 down columns a core (`kRnMaxCols`): the planner takes
  >= 43 down cores when the norm is on. (Before E6d: a combine-side path that read g[e] rows from DRAM.)
- **A discriminating norm test needs scaled experts**: with plain random weights the norm barely changes the output
  (PCC 0.984 without it vs 0.989 with); scaling each expert's down weights by 2^(e%5-2) (exact on bf4) makes a missing
  norm 0.70.
- **The MoE head requires a shared expert** (model_checks); its cost at Ergo's Is 8192 is the shared expert's weight
  stream (the head's cost model: 'wnoc' weight NoC multicast from the column leads, 'w' DRAM). A relu-GLU with
  duplicated gate weights (Relu kind) works but streams 1.5x; the non-gated mode (Relu2 kind, HeadShape/SharedExpertArgs
  non_gated, SE_HEAD_NG) streams up + down only: 513 -> 319 us at chunk 640. bf4 shared weights halve the stream again
  and lift the L1-forced row chunks at 1280: 1298 -> 642 us (PCC 0.9915 -> 0.985).
- **The block splits a chunk when the combine's fp32 sums don't fit** (MoEBlock _plan_splits warns loudly): with 64 up
  cores only 9 cells were left -> chunk 1280 ran as 2 splits (every expert's weights read twice). 32 up cores x 4 tiles
  (FLAT_LAB_GU_PER=4, x ring 8) frees 32 cells: A 28, no splits.
- ttnn.rms_norm / rms_norm_pre_all_gather allocate whole-row CBs: past L1 at H 8192 ("Statically allocated dataflow
  buffers ... grow to 1.78 / 2.2 MB").
- The QB tail is ~50 us at chunk 640 whatever its knobs (worker columns, staging 96-384 KB, payload): DRAM staging +
  zero gates over 5 row tiles; MOE_LAB_TAIL_WC / MOE_LAB_TAIL_STAGE_KB exist (192 KB: -2 us).
- **Trace hazard from generic ops in the forward** (E6 determinism, 2026-12-02): the composite shared norm (mean /
  rsqrt / multiply) allocates and frees intermediates INSIDE the captured trace; tensors allocated after capture (the
  DeterminismMarker's ne / max) land on those addresses and the next replay overwrites them -> "outputs differ" though
  eager calls and blocking replays read back are bit-identical (test_e6_detdiag, E6_DET_TRACE=1). Any op added to
  MoEBlock._forward must write a persistent buffer (allocate nothing it frees within the forward).
- **DRAM interleaved bandwidth depends heavily on which NoC moves the pages** (p300c chip 2, 110 cores, 2 KB tiles,
  E7): reads all on NOC 0 ~275 GB/s vs all on NOC 1 noticeably slower (R 160 op 20.1 vs 24.4 us); writes all on
  NOC 1 ~330 GB/s vs all on NOC 0 ~175 GB/s (op 23.3 vs 30.0 us). Best: reads on NOC 0, writes 2/3 on NOC 1 + 1/3 on
  NOC 0 (both DM RISCs move pages; each RISC moves only its NoC's share). Choosing per page by the bank's side
  (banks 0-3 at x 0, 4-7 at x 9 on BH) lost to that. Per-core finish times show strong grid gradients (funnels toward
  the DRAM columns). For scale: `ttnn.clone` of [320, 8192] bf16 runs at ~367 GB/s read+write (28.6 us). (E7)
- **TensorAccessor DRAM NoC coords on BH are translated**: banks 0-3 x 17, banks 4-7 x 18, a different y per NoC per bank
  (`kernels/e7_probe.cpp`, `test_e7_probe_banks`). Page p is in bank p % 8. (E7)
- **Many-sender multicast into a 2-row rectangle stalls** (E7): 22 cores each multicasting (4 KB, or 2 x 64 B + barrier)
  into the same 11 x 2 rectangle -> single cores stuck 30-50 us; 11 senders into a 1-row rectangle ~1.3 us; one sender
  per 11 x 2 rectangle is fine. For an all-to-all of small partials use a coordinator: unicast rows + count semaphore to
  core 0 (same path / VC, so no barrier needed), core 0 multicasts the gathered tile + `noc_semaphore_set_multicast`.
- **Per-call runtime-arg flags break under trace** (frozen args): signal with semaphores (re-initialized every launch,
  also in a trace replay) instead. E7's op replays correctly under trace with only buffer addresses as runtime args. (E7)
- Row sums as a contiguous row: `matmul_tiles(ones, S, transpose=1)` (J x S^T) puts the 32 row sums of S in EVERY row;
  row c is 2 x 64 B (face 0 / 1, fp32) - cheap to send. Back to a column: `transpose_tile` (fp32 CB with
  UnpackToDestFp32) + REDUCE_ROW. (E7)
- Two RISCs writing one resident CB: let both write tiles at base + i * page, only one RISC pushes (after the other's
  progress word in a semaphore); several consumers may `cb_wait_front` / `cb_pages_available_at_front` a resident CB with
  cumulative counts and never pop. (E7)
- ttnn.generic_op works on a MeshDevice: `generic_op(io, ProgramDescriptor)` runs SPMD over the tensors' mesh
  (generic_op.cpp:14); per-device programs via MeshProgramDescriptor ranges. (E7)
- **Uneven up split** (FLAT_LAB_NG_SPLIT, E6b): the flat expert's up side can run any per-core tile counts as long as
  each weight slot has the same composition (the slot's DRAM region stays uniform). It needs one kernel set and CB 1 / 3
  per np: a CB's FIFO must be the size its kernels wrap at. The h position is the core's first K-tile (RT 1 under
  SE_LAB_IT). The down side already took uneven columns (pcds).
- **Non-gated balance:** up work = down work, so U ~= D cores. The even planner offers U in {16, 32, 64} only.
- **The x snake's rate binds once the up cores have fewer tiles:** compute per x byte is proportional to np.
  FLAT_LAB_XDEPTH (pieces in flight a hop) 3 -> 6 fixed it (2560: 2506 -> 2053 us); 10 is worse.
- **The combine's y-writer cap** (32) comes from port-reader arrays and the landed words at MISC 128 (160 with
  accumulators on the ports). With accumulators apart, 64 is safe.
- **Per-op "slowest chip" times move skew into the next cross-chip op:** a chip whose combine ends early waits in the
  tail's all-to-all. Read per-chip durations before calling an op slower.
- **The Ergo test routing is unbalanced across chips** (seed 7, chunk 1280: rows per chip 2454 / 2581 / 2496 / 2709).
- **The route norm's cost in the block is the g-row fetch, not the norm math** (E6, 1280: ~150-180 us). Rows land
  ~2560 a chip; a 16 KB DRAM read each competes with the DRAM-bound weight stream, and the original per-row
  noc_async_read_barrier also drained the pool path's in-flight row reads.
  - A 4-row g cache in the accumulator reader hit 69 % (rows come grouped by expert, ~4 sources).
  - The real fix: g and the partial sum of squares on the down cores (E6c; the combine-side path deleted in E6d).
- **Combine backpressure reaches the weight stream:** the down core's y writer and down weight reader share its NCRISC
  (y_row_major SE_Y_NC), so slow combine grants stall the down weight reads (DN_WAIT_W 190 -> 500 us).
- **Never use reuse-dest compute calls** (user, 2026-12-02: slow and lossy). For row x g x s: mul_tiles from the CBs,
  then an SFPU mul_unary_tile with the scalar's bits (read_tile_value of an fp32 CB tile gives its bits).
- **DeviceTimestampedData works in dataflow kernels too** (TS_DATA rows in profile_log_device.csv): cheap counters
  such as cache hits.
- **Concurrent `--profile` runs on different chips need different tracy ports** (`python -m tracy -t PORT`); the
  fan-out runner uses 8100 + chip. Otherwise tracy-capture crashes with exit 3.
- **Down-core route norm (E6c) works and beats the accumulator-side norm**: g x y and the partial sums of squares in
  the down cores' fp32 DEST, partials carried in the combine slot, s computed by the accumulator's reader.
- **Combine compute traps** (both hangs, both diagnosed from tt-triage callstacks in
  generated/tt-triage/triage.csv):
  - FPU REDUCE_SCALAR (fp32 srcA) followed by a bcast-scalar multiply hung the unpacker in the next
    reconfig_data_format;
  - SFPU sfpu_reduce (COL + ROW) followed by add_rsqrt / mul_unary hung in mul_unary.
  - The SFPU reduce owns replay slots [0, 9) and LREG12-14; mix it with other SFPU ops only where proven (on the
    down cores: rn_sq_g then sfpu_reduce ROW, fine).
- **These RISCs have no FPU** (`__riscv_float_abi_soft`). A per-row scalar on a data movement core is fine with an
  integer sum of aligned mantissas plus a few soft-float ops (~1 us a row, in the noise for the combine reader).
- **SFPU binary custom kernels:**
  - `SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, in0, in1, out, VectorMode::RC)`, with fn
    looping 8 x over dst_reg[idx * 32] (a face a call), after mul_binary_tile_init().
  - copy_init / mul_binary_tile_init can be hoisted out of a copy_tile + SFPU loop (verified on the down cores).
- tt-triage's CSV: the callstack section header row starts with "Dev,Loc,RiscV"; group by kernel + top frames.

## The dispatch column (E9, 2026-12-03)
- The p300c compute grid is 11 x 10 under FD. The FD column is logical x 11 (virtual x 14; logical y 0..9 = virtual
  y 2..11).
  - FD takes (11,0) prefetcher and (11,1) dispatcher + dispatch_s.
  - `dispatch_core_manager.cpp` reserves (11,9) for the RT profiler whenever dispatch is on Tensix cores and no
    fabric Tensix mux is on. This happens even with the profiler off.
  - (11,2..8) are claimable service cores (`tt_metal/api/internal/service/service_core_manager.hpp`, Blackhole only):
    `claim` + `allocate_l1`, top-down, 1460288 B a core.
- Lab bindings: `ttnn._ttnn.operations.experimental.moe_block._lab_svc_cores(mesh, row, col)` returns (claimable,
  claimed) lists of (lx, ly, vx, vy, bytes_available). Also `_lab_svc_claim(mesh, r, c, [[x, y]])`,
  `_lab_svc_alloc(mesh, r, c, x, y, size)` and `_lab_svc_release`. Allocations are lock-step across the chips of a
  mesh.
- `get_claimable_cores` TT_FATALs when none is left (the binding catches it). Claimed cores refuse FD programs
  (no-mixing rule), but worker kernels may read and write their L1 freely over the NoC.
- Free L1 there: 7 x 1424 KB claimed + profiler core (0x20000..top) 1408 KB + dispatcher above 0xc0000 768 KB =
  11.86 MB a chip. All of it held a pattern through matmuls (one chip) and all_gather + matmul (1x4 fabric).
- **One core's L1 caps at ~80 GB/s over the NoC** (any distance, NoC or sender count). Into a column: write on NOC1
  (413 GB/s for 7 targets) and read on NOC0 (332). The opposite NoCs give 100-120 GB/s (one vertical link).
- The stream services' program CBs grow bottom-up and are not in the claim allocator, so `bytes_available()` on a
  service's core overstates what is free by the CB size. H2D's data CB is min(64, L1 / page) x page.
- H2D / D2H stream services can't start on the QB: "Failed to pin pages for DMA buffer" (#47909).
