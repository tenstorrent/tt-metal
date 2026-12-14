# ttnn.bringup.ds41.moe_block

- Origin: moved from the legacy flat fork `ttnn/ttnn/bringup/moe_block_ttnn` (DS41 its only user; the legacy folder and its bind deleted) @ `5773b543f62`
- Made for: deepseek_v41_flash_d_p DS.4

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41::moe_block`, `ttnn::prim::bringup::ds41`,
CMake target `ttnn_op_bringup_ds41_moe_block`, kernel paths and includes pointing at this folder, the ops' registration
prefix `"ttnn.bringup.ds41.moe_block."`. By hand: fork_op.py's nesting rewrote `tt::tt_metal` / `tt::tt_metal::distributed`
(as in the legacy fork's first entry): restored; the extra top-level `bind_flat_routed_expert` it registered dropped (the
flat expert binds inside the moe_block submodule).

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.4)
- What: the copy, bound as the submodule `ttnn.bringup.ds41.moe_block`; the Python weight prep
  `flat_routed_expert/flat_routed_expert_weights.py` moved to `ttnn/ttnn/bringup/ds41/host/moe_weights.py` (binds
  `ttnn._ttnn.operations.bringup.ds41.moe_block`); new `common/pinned_limit.{hpp,cpp}` + their two bindings
  (`pinned_memory_limit`, `set_pinned_memory_limit`, copied from flat_routed_expert_ttnn/device/flat_pinned.cpp: the
  routed-expert upload window, ds41/host/expert_upload.py; the legacy flat_routed_expert_ttnn stays for glm53). No code of
  the ops is removed: DS41 reaches every delta.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41 (DS.1 B6). The
  model's Python block moved with it (models/demos/moe_block -> models/demos/deepseek_v41_flash_d_p/tt/moe_block, no
  run-time swap of ttnn.experimental.moe_block).
- Tests: tests/test_shared_scatter_columns.py moved to models/demos/deepseek_v41_flash_d_p/tests/moe_block/ (the folder
  name is the op's nanobind submodule `ttnn.bringup.ds41.moe_block`, so `<folder>/tests` cannot be imported as a package:
  test_tree_imports' ModuleNotFoundError). tests/source.yaml stays.
- Weight cache: unchanged keys (`<prefix>.moe_blk.<packing key>`: the plan's facts, not the folder).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.4_report.md).
- Needed by: deepseek_v41_flash_d_p DS.4
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/moe_block_ttnn` (its entries below).

### shared_owner_tail: moe_tail's owner-rows tail for the columns scatter (2026-12-04, deepseek_v41_flash_d_p MX.1)
- What: `MoEBlockConfig.shared_owner_tail` (default false; with `shared_scatter_columns`, no latent): `moe_tail(y_own,
  shared_expert [1, 1, S/SP, H/TP], resources=, row_blocks=1, output=)` returns this chip's owner rows [1, 1, S/N, H] =
  tilize(y_own) + the shared expert's values of those rows. The all-to-all plan of moe_tail run the other way: each
  port reads its chip's column block of every other TP chip's owner rows straight from the head's output (no staging,
  no z-ready words) and sends it into that chip's landing buffer (a persistent `moe_tail/owner_rows_landing` tensor of
  the resources) with the same runs, readies and arrival counts; once a port's arrivals are in it bumps the landed
  semaphore (id 1) of the workers whose column block is another chip's. The workers (new kernels
  `all_to_all/owner_worker_reader.cpp`, `owner_tilize_add_compute.cpp`, `owner_worker_writer.cpp`) tilize y_own up to
  `tilize_ahead` row tiles ahead (<= 256 KB of L1), then add each row tile's shared expert (their own chip's block from
  the head's columns, the others' from the landing buffer read through NoC 1, the routers' endpoint) and write the
  owner rows. The add is worker_tilize_add_compute's (fp32_dest_acc_en off): the values of
  all_to_all_async_generic(in_dim 3, out_dim 2) + to_layout + ttnn.add, bit for bit. Port kernels: compile-time
  `owner_rows` / `hidden_tiles` (off: the programs as before). One row block, no padded span (TT_FATAL otherwise).
  Nothing else changes: the head, dispatch and combine programs never read the option.
- Why: OWNER 2026-12-04 (PK.1 fix 1): the free-order shared expert paid a separate TP all_to_all a layer (20 a packed
  chunk, ~0.72 ms exposed) plus to_layout and add; the move now overlaps the tilize inside the tail, 3 ops -> 1.
- Tests: models/demos/deepseek_v41_flash_d_p/tests/moe_block/test_shared_owner_tail.py (via tests/
  test_moe_tail_owner_rows.py, the model's mesh, BATCH_SHARED): chunk 8192 / 5120 on 8x4 (Blackhole, FABRIC_2D_TORUS_XY):
  byte-equal to the all_to_all + to_layout + add path on every chip, the placement equal to the host's owner rows, three
  calls byte-equal (re-armed words). Option off: no program of the fork changes (no regression suite run, per the task).
- Core map (rule 18): no matmul; workers hidden_tiles / worker_columns (20 at H 5120) cores tilize / add, the ports one
  a (direction, link) as the all-to-all tail's.
- Needed by: deepseek_v41_flash_d_p MX.1 (MOE_SHARED_OWNER_MOVE=fused)
- Files: common/{moe_block_config.hpp,common_nanobind.cpp}, moe_tail/{moe_tail.cpp,device/moe_tail_device_operation.cpp,
  device/moe_tail_device_operation_types.hpp,device/moe_tail_program_factory.cpp,device/kernels/tail_named_args.hpp,
  device/kernels/all_to_all/{port_common.hpp,port_staging_reader.cpp,port_fabric_sender.cpp,owner_worker_reader.cpp,
  owner_tilize_add_compute.cpp,owner_worker_writer.cpp}}, moe_tail/README.md, README.md

## History of the legacy fork (moe_block_ttnn)


<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### weights_nk: [N, K] weight tiles, transposed back in the matmuls (2026-11-18, deepseek_v41_flash_d_p MOE_PORT; moe_block_main's entry re-applied)
- What: `FlatLayoutOptions.weights_nk` (default false = the source's program and key): the gate/up and down computes
  get `SE_W_NK` and pass transpose = true to every `matmul_block_init` / `matmul_block` (in1 = the weight tile);
  `flat_weight_regions(W_l, lay, nk=True)` takes nn.Linear's [N, K] matrices and lays every tile out transposed;
  `pack_flat_weights` / `FlatRoutedExpert` pass `layout.weights_nk`. In `FlatLayoutOptions::key()` (plan key and
  program hash) only when on (a tagged word).
- Why: DeepSeek-V4.1's routed experts are e2m1 with a ue8m0 scale per 32 K values; a bfp tile shares an exponent per
  16 values along its rows, so [N, K] tiles keep a group inside one K block (bfp4_mse rounds in the checkpoint's
  groups). Also keeps the model's weight preparation (and, where the plan lays them out the same, its cached files).
- Needed by: deepseek_v41_flash_d_p (DS41_MOE_BLOCK_SRC=block)
- Files: flat_routed_expert/device/{flat_routed_expert_device_operation_types.hpp,flat_routed_expert_options.cpp,
  flat_routed_expert_program_factory.cpp}, flat_routed_expert/device/kernels/{gate_up_compute,down_compute}.cpp,
  flat_routed_expert/{flat_routed_expert_nanobind.cpp,flat_routed_expert_weights.py}

### set_max_grid: the block's programs inside a capped core grid (2026-11-18, deepseek_v41_flash_d_p FIX.15; moe_block_main's entry re-applied)
- What: `common/core_grid.{hpp,cpp}` (moe_block_main's, same code): `set_max_grid(max_x, max_y)` / `max_grid()` (bound
  in the module) and `block_grid(full)`. Every planner's grid read that places programs goes through it: port
  placement (`all_worker_cores`), the head's shape and model (`moe_head.cpp`, `head_model.cpp`), the flat expert's plan,
  the combine's free cores and pool, the tail's workers and engine. Not the words' slab or the call's arena (memory on
  every core, no program). Default (0, 0): no cap. A cap different from the one the first plan saw raises.
- Why: owner rule 18 (FIX.15): the model keeps every op within 110 Tensix cores of a chip on a Blackhole Galaxy.
- Needed by: deepseek_v41_flash_d_p (MAX_WORKER_CORES)
- Files: common/{core_grid.hpp,core_grid.cpp,sources.cmake,common_nanobind.cpp,port_placement.cpp},
  moe_head/{moe_head.cpp,device/head_model.cpp}, flat_routed_expert/device/flat_routed_expert_plan.cpp,
  routed_experts_combine/{routed_experts_combine.cpp,device/combine_program.cpp}, moe_tail/device/moe_tail_plan.cpp

### The flat expert's x snake pieces of at least N bytes (2026-11-18, deepseek_v41_flash_d_p P.59; moe_block_main's entry re-applied)
- What: `FlatLayoutOptions.x_min_piece_bytes` (default 0 = the source's 4 / 2 / 1 aligned pieces): > 0 = the most of
  4 / 2 / 1 pieces of at least that many bytes each (Marko Staletovic's 1e2ab798da1 threshold, 8 KB). In the key only
  when set. The factory's log line prints the piece bytes.
- Why: the forwarder keeps 3 pieces in flight; at 64-row sub-blocks 3 x 4.3 KB starve the gate/up cores (P.59: the flat
  op -17 % at M 256..1024 on the old block, bit-identical).
- Needed by: deepseek_v41_flash_d_p P.59 (EXPERT_X_PIECES=min8k)
- Files: flat_routed_expert/device/{flat_routed_expert_device_operation_types.hpp,flat_routed_expert_options.cpp,
  flat_routed_expert_program_factory.cpp}, flat_routed_expert/{flat_routed_expert_nanobind.cpp,flat_routed_expert_weights.py}

### Not re-applied from moe_block_main (2026-11-18)
- `combine_snap_split` (FIX.23 / P.50): the source's combine now snaps to int32 counts of q (Marko's a7c1a9d78c0, in the
  source SHA above): order-free up to (2^31 - 1) q; the model runs q = 2^-15 (65536 > its largest routed sum, 21376).
- `cached_slots` (P.63): the source's ops keep per-core values in a DRAM args table (common/args_table.hpp); a cache hit
  rewrites only common args, one program for the mesh - the per-core patch loop cached_slots shortened is gone.
- `MoEDtypes.shared_activations` bf8 / `shared_pack_precise` (P.37): the new moe_head is a different engine; not ported
  (the shared expert's x / h stay bf16 - more precise than the reference's fp8, the model's ladder decides).

### shared_scatter_columns: the shared expert reduced by columns without a latent (2026-11-20, deepseek_v41_flash_d_p PB.7)
- What: `MoEBlockConfig.shared_scatter_columns` (default false = the source's rows scatter, same programs and plans):
  true = `HeadShape.scatter_columns` -> `reduce_scatter_dim()` -1 without a latent (the columns scatter Kimi-K3's latent
  path already runs: y [rows, H / TP]), and `ReduceScatterPlan(column_halves)`: the RingBalanced halves split by matmul
  core column (`half_split_column` over the block columns' widths, as the rows scatter splits its columns) instead of
  by core index (= by core row, i.e. by the row again). `row_block_counts` sizes y's pages as x's then. The caller turns
  y into owner rows itself (a TP all-to-all); MoEBlock's tail takes the rows scatter only. With padding rows
  (actual_start / actual_end) the port kernels' skip of an all-padding sub-block (x_gather_block_real) reads a column
  block as every row of the core (named arg `reduce_scatter_columns`), not as a row block.
- Why: DS41-339. The rows scatter adds a row's TP partials in its destination chip's ring order (bf16 relays), so the
  same token row gives other bits (1 bf16 ulp) when it lands on another TP chip: a packed chunk's segment placed off
  a mesh-row boundary differs from the same request alone. By columns every output column's adds run in its column
  block's ring order whatever row it is.
- Measured (8x4, DeepSeek-V4.1 dims, chunk 2048 / 8192, rows rolled 32 inside every SP row): off 1024 of 2048 rows
  differ (0.015625); on 0 rows, determinism 0, PCC vs torch 0.99956 (off 0.99957), one row block, 88 matmul cores
  (11 x 8, as off).
- Needed by: deepseek_v41_flash_d_p PB.7 (Setting MOE_HEAD_ORDER=free)
- Files: common/{moe_block_config.hpp,common_nanobind.cpp}, moe_head/moe_head.cpp, moe_head/device/{head_plan.hpp,
  head_plan.cpp,head_model.cpp,head_sizing.hpp,head_sizing.cpp}, tests/test_shared_scatter_columns.py

### router_canonical_sum: the router's TP logits partials summed in chip order (2026-11-20, deepseek_v41_flash_d_p PB.7)
- What: `MoEBlockConfig.router_canonical_sum` (default false = the source's sum) -> `HeadShape.router_canonical_sum` ->
  router_compute's named arg `router_canonical_sum`: the arrivals are waited for as before (the reader's fixed order) but
  not added as they come; the score pass sums ((chip 0's + chip 1's) + ...) in fp32 DEST, the owner's own partial
  (cb_logits) at its chip's turn, chip c's arrival from slot c < owner ? c : c - 1. Off: the owner's partial first,
  then the arrivals in the owner's predicted landing order (head_model.cpp arrival_order).
- Why: DS41-341. The source's order depends on the chip that owns the token, so a token's fp32 logits differ in the last
  bits with its TP chip; now and then a gate weight's bf16 rounding (or a near-tied pick) flips: deepseek_v41_flash_d_p's
  glued segment differed from alone in 1 of 1600 rows at layer 20 (0.031) after shared_scatter_columns fixed the rest.
- Measured: op test (tests/test_shared_scatter_columns.py, both options): routing rows of rows moved across TP chips
  identical (0 of 2048 / 8192); model probe layer 20: 0 rows differ (was 1). Cost: the adds after the last arrival
  instead of as they come (expert_tiles fp32 adds a row tile).
- Needed by: deepseek_v41_flash_d_p PB.7 (Setting MOE_HEAD_ORDER=free sets both options)
- Files: common/{moe_block_config.hpp,common_nanobind.cpp}, moe_head/moe_head.cpp, moe_head/device/{head_plan.hpp,
  head_router_program.cpp,kernels/head_named_args.hpp,kernels/compute/router_compute.cpp}

### main's MoE race fixes cherry-picked: router packer drain (#67047) + two NoC write-cmd-buffer drains (2026-12-01, deepseek_v41_flash_d_p P1.3)
- What: no option (a race fix, always on). router_compute.cpp: after `cb_push_back(cb_best)` PACK drains the packer
  (`TTI_STALLWAIT(STALL_PACK, PACK)` + `tensix_sync`) before it signals BRISC / NCRISC / MATH and reads cb_best itself
  (main 7e66f54c54a, #67047). down_core_writer.cpp: the h forward waits `noc_cmd_buf_ready(write_cmd_buf)` before
  polling a transaction id's flush; y_row_major.hpp `retire()`: the same before the landed-count / page-free check
  (main's flat kernels at origin/main, `ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert`).
- Why: the router's row builders read cb_best with plain loads while the push was still queued behind the packer
  (stale expert id -> wrong score; Kimi-K3 nondeterminism on main); a trid reads "done" while its last write still sits
  in the command buffer, so the successor / combine could read a partial h or y row.
- Measured (8x4, resident runner): models/demos/deepseek_v41_flash_d_p/tests/test_moe_head_scatter_columns.py
  (this model's dims, 2048 / 8192): determinism 0.0, PCC 0.999575 / 0.999560 / 0.999556 as before; moved rows as before.
  Cores unchanged (no program change).
- Needed by: deepseek_v41_flash_d_p P1.3 (owner Phase 1: up to date with main)
- Files: moe_head/device/kernels/compute/router_compute.cpp, flat_routed_expert/device/kernels/{down_core_writer.cpp,
  y_row_major.hpp}

### Rebased onto main's experimental/moe_block (2026-12-01, deepseek_v41_flash_d_p P1.7; overseer OV-96 / OV-97 / OV-99)
- What: the fork is now main's `ttnn/cpp/ttnn/operations/experimental/moe_block` at origin/main `df3639eede3` (the merged
  stack #64985-#64990, #66675 one combine program a mesh, #67047, #67012, #67433, #67454, #67650, #67449 the combine's
  single-path int32 snap and early token write, #67450 placement, #66944's moe_block part) plus only these deltas:
  weights_nk, x_min_piece_bytes, shared_scatter_columns, router_canonical_sum (all re-applied, defaults = main's
  programs), split rows (re-applied, below), FlatLayoutOptions.down_banks_nearest (new, below), and a single-host
  stand-in for #66944's mesh_chip_exchange (below). Delta table with lines and retire conditions:
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/P1.7_report.md.
- Method: mechanical copies (fork_op.py rewrite + isolate_namespaces, with this fork's namespace hand fixes) of
  71ba9f6c9b6 (the stack without split rows / snap), 5fac00ddff4 (the old base) and df3639eede3; split rows extracted
  from 125b39f54bd as a semantic patch: that commit is ~3,400 changed lines but ~89 lines of logic - the rest renames
  the stack's identifiers (cfg -> block_config, in -> inputs, ...); the renames were reverted with a word-diff pass and
  dropped (only hunks whose tokens differ beyond a rename were kept). Then a 3-way merge of the fork's options onto
  main + split rows (base 5fac00ddff4); 6 conflicts, all formatting or set_max_grid.
- Split rows (kept: main's combine refuses a payload below a row + 32 B, combine_program.cpp; tt-metal#64573 open):
  `row_pieces` in sparse_dispatch_2d_plan.hpp / combine_program.{hpp,cpp} (2 packets a row when the payload is below
  a row + its trailer: 6208 B for DeepSeek-V4.1's 10240 B rows), the dispatch port writer's and the combine port
  writer's piece loops (the trailer rides the last piece on the same connection and route), the head's fp32-tile
  payload check. #66675 / #67449 / #67450 did not touch the row sends (the combine port writer's send_row is the one
  row sender; the moe_tail and head senders already size by the payload).
- Dropped (main has it, or the rule no longer asks for it): our int32 snap (5fac00ddff4) -> main's #67449 form (one
  SFPU path, ties away from zero: a token's sum can differ from the old records by up to top_k x q); the P1.3
  cherry-picks (#67047 packer drain, the two NoC write-cmd-buffer drains) are main's code now (no delta);
  set_max_grid / block_grid (common/core_grid.{hpp,cpp}) and the 11-column flat plan fix: owner rule 18 of 2026-12-01
  caps matmul cores only, and main's plans keep them within 110 on the 12 x 10 grid (DeepSeek-V4.1 8x4: routed experts
  48 gate/up + 32 down = 80, the head's shared expert 11 x 8 = 88 at chunk 8192 and 11 x 10 = 110 at 5120; before,
  capped: 80, 10 x 8, 10 x 10). Every other role (ports, relays, injectors, movers, accumulators) now takes the whole
  grid, as main places it.
- FlatLayoutOptions.down_banks_nearest (new, default false): #67450's nearest-bank down-weight patterns. Off = the
  layout before #67450 written as bank patterns (core d's block k in bank (d + k) % banks, one region a bank at base d,
  flat_routed_expert_plan.cpp), which main's down_weight_reader reads unchanged - so every cached .moe_blk weight file
  stays valid (rebuilding them: ~1.8 h, ~306 GB). On = main's. In the key only when on.
- common/mesh_chip_exchange.{hpp,cpp} (new): main's moe_block plans through #66944's
  ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp, which this tree's main (d8954a394ca) lacks along with
  MeshDevice::coowner_context(); a single-host stand-in with its API (every chip local: each chip's record computed
  here, as main's single-host path does). Retire on the next rebase onto a main with #66944.
- Measured (8x4, FABRIC_2D_TORUS_XY, 6208 B payload, resident runner, no model load):
  tests/test_p17_moe_block_fork.py (the block's dsv41_flash model case on the fork, rows split into 2 packets): PCC vs
  the fp32 host reference 0.99419 / 0.99415 / 0.99415 at chunk 2048 / 5120 / 8192 (floor 0.98), 3 / 5 / 5 repeats
  bit-identical. tests/test_moe_head_scatter_columns.py: off reproduces (1024 of 2048 moved rows differ by 1 ulp: main has
  no equivalent), on 0 rows and 0 routing rows at 2048 / 8192, determinism 0, PCC 0.99956. tests/test_p17_x_pieces.py
  (flat op, 12 experts x M a chip): x_min_piece_bytes 8192 vs main's 4 pieces -1.2 / -15.3 / -11.3 / -10.4 % at M 64 /
  256 / 512 / 1024, bit-identical - kept (#67451, which reworks the x path, is not in main). down_banks_nearest on:
  flat op -2.4 / -0.1 / -0.4 / -0.2 % (min8k), bit-identical sides. tests/test_p17_moe_plan.py: the routed-weight
  packing facts equal before and after (packing key pe43c82f09b5): the cached files are reused.
- Needed by: deepseek_v41_flash_d_p P1.7 (owner Phase 1 step 7: up to date with main, a thin fork)
- Files: every file (re-synced); fork deltas in common/{moe_block_config.hpp,common_nanobind.cpp,mesh_chip_exchange.*,
  port_placement.cpp}, flat_routed_expert/{device/flat_routed_expert_device_operation_types.hpp,
  device/flat_routed_expert_options.cpp,device/flat_routed_expert_plan.cpp,device/flat_routed_expert_program_factory.cpp,
  device/kernels/gate_up_compute.cpp,device/kernels/down_compute.cpp,flat_routed_expert_nanobind.cpp,
  flat_routed_expert_weights.py}, moe_head/{moe_head.cpp,device/head_plan.{hpp,cpp},device/head_model.cpp,
  device/head_sizing.{hpp,cpp},device/head_gather_program.cpp,device/head_router_program.cpp,
  device/kernels/{head_named_args.hpp,x_gather.hpp,compute/router_compute.cpp}}, routed_experts_combine/{device/
  combine_program.{hpp,cpp},device/kernels/{combine_names.hpp,dataflow/combine_port_writer.cpp}}, sparse_dispatch_2d/
  {device/sparse_dispatch_2d_plan.hpp,device/sparse_dispatch_2d_device_operation.cpp,
  device/sparse_dispatch_2d_program_factory.cpp,device/kernels/{sparse_dispatch_2d_names.hpp,
  dataflow/sparse_dispatch_2d_port_writer.cpp}}, the registration prefixes in the *_nanobind.cpp files,
  tests/test_shared_scatter_columns.py (no core cap)

### kernel_lib copies (MT.1)
- What: includes only (no behaviour change): the moe_tail owner / worker tilize_add computes include ds41/common/kernel_lib/tilize_helpers.hpp (ds41_compute_kernel_lib::tilize); moe_head's shared_expert_row_dataflow.cpp includes ds41/common/kernel_lib/mcast/kernel/mcast_args.hpp (ds41_dataflow_kernel_lib::McastArgs). The host (head_program_common.hpp, head_workload.cpp) keeps main's mcast.hpp.
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: moe_tail/device/kernels/all_to_all/owner_tilize_add_compute.cpp, moe_tail/device/kernels/all_to_all/worker_tilize_add_compute.cpp, moe_head/device/kernels/dataflow/shared_expert_row_dataflow.cpp

### Synced to origin/main's MoE: #67451 (flat routed expert), #68418 (rows at any payload), #67593 / #67595 parts (2026-12-07, deepseek_v41_flash_d_p MO.1)
- What: main's moe_block commits since the P1.7 base df3639eede3, no main rebase: f5150b88a56 (#67451: flat_routed_expert
  gate/up compile-time row counts and matmul_block_k, row passes, x moved a row pass's rows at a time with one piece a
  row tile, forwarder depth 6 / 3 by schedule-entry rows, VC 3 for x, weight-stream start-up cap, 1 read in flight at
  16+ local experts, combine hand-off trailers by turns),
  e2f4dec3817 (#68418: dispatch and combine send a row above the payload as the fewest equal 64 B-multiple pieces, the
  combine's trailer with the last piece; the combine port writer counts its ring pages itself, scans landed counters
  to the first writer not landed, polls credits every 8th turn; 16 rotating headers when rows are split), and the
  cleanups 8d386b87371 / 0ca592301f0 (alignments from the op's device: get_device_properties; Program(device, desc)).
  Not taken: 5a110567cd8 (#66116, deprecates TensorAccessorArgs::create_*_interleaved; needs
  ttnn/tensor/tensor_utils.hpp, absent in this tree; no behaviour); #67451's Python-only FLAT_PACKING_FIELDS /
  same_packing in the standalone FlatRoutedExpert wrapper (ds41/host/moe_weights.py): DeepSeek-V4.1's MoE never
  builds FlatRoutedExpert from packed weights (tt/moe_block_v2_adapter keys the packing itself, _ROUTED_PACKING, the
  same fields), so the gate's isolation tests cannot reach it (F339) - merged, then left out.
- Method (P1.7's): mechanical copies of main's moe_block at df3639eede3 (base) and origin/main with #66116 reverted
  (theirs) through fork_op.rewrite + isolate_namespaces + this fork's namespace fixes + clang-format (the base copy
  equals this fork up to its deltas), then git merge-file per file (fork / base / theirs): 25 clean, 7 conflicted.
- Split rows retired: main's #68418 sends DeepSeek-V4.1's 10240 B rows at the 6208 B payload as 2 pieces of 5120 B
  (the combine's 32 B trailer with the second), the same split as ours; our row_pieces code in combine_program /
  combine_port_writer / sparse_dispatch_2d_{plan,device_operation,program_factory,port_writer} / the names headers is
  replaced by main's text (only the error string's op name stays the fork's). The head's fp32-tile payload check
  (head_gather_program.cpp) stays: main does not have it.
- x_min_piece_bytes kept as an option, now a no-op at DeepSeek-V4.1's shapes: with #67451 the x block is a row pass's
  rows (XR 1 of MT 2: 8704 B), one piece a row tile, so both sides pick 1 piece of 8704 B (log "1 pieces a block, 6 in
  flight ..."). The option, when > 0, filters main's candidates (XR / 4 / 2 / 1) by piece size.
- weights_nk re-applied on main's new matmul_x_block / matmul_x_block_short (matmul_block_k's transpose = kWT).
- Weight layout: unchanged for DeepSeek-V4.1 (tests/test_p17_moe_plan.py: packing key pe43c82f09b5 at 8192 and 5120,
  as before): the cached .moe_blk files are reused, no rebuild.
- Measured (8x4, FABRIC_2D_TORUS_XY, 6208 B payload, resident runner, no model load): tests/test_p17_moe_block_fork.py
  PCC 0.99419 / 0.99415 / 0.99415 at chunk 2048 / 5120 / 8192 (as P1.7), 5 / 5 / 5 repeats bit-identical, no hang.
  tests/test_p17_x_pieces.py (flat op, 12 experts x M a chip, shipped x_min_piece_bytes 8192): M 64 / 256 / 512 / 1024
  0.545 / 0.764 / 1.434 / 2.748 ms (P1.7) -> 0.541 / 0.721 / 1.337 / 2.571 ms (-0.7 / -5.6 / -6.8 / -6.4 %);
  x_min_piece_bytes 0 vs 8192 within 0.08 %, bit-identical.
- Core map (rule 18): unchanged: routed experts 48 gate/up + 32 down = 80 matmul cores; head 88 (8192) / 110 (5120);
  ports, relays, injectors, accumulators: the whole grid as main places them.
- Needed by: deepseek_v41_flash_d_p MO.1 (owner 2026-12-07: main's latest MoE in the fork, our deltas kept)
- Files: flat_routed_expert/{device/flat_program.hpp, device/flat_routed_expert_device_operation_types.hpp,
  device/flat_routed_expert_plan.{hpp,cpp}, device/flat_routed_expert_program_factory.cpp, device/kernels/{expert_schedule.hpp,
  flat_options.hpp, gate_up_compute.cpp, gate_up_core_reader.cpp, gate_up_x_forwarder.cpp, x_injector_helper_writer.cpp,
  x_injector_reader.cpp, x_injector_tilize_compute.cpp, x_injector_writer.cpp, y_row_major.hpp},
  flat_routed_expert_nanobind.cpp}, moe_head/device/moe_head_device_operation.cpp, moe_tail/device/moe_tail_program_factory.cpp,
  routed_experts_combine/device/{combine_host.{hpp,cpp}, combine_program.{hpp,cpp}, routed_experts_combine_program_factory.cpp,
  kernels/combine_names.hpp, kernels/dataflow/{combine_formats.hpp, combine_port_reader.cpp, combine_port_writer.cpp}},
  sparse_dispatch_2d/device/{sparse_dispatch_2d_plan.hpp, sparse_dispatch_2d_device_operation.cpp,
  sparse_dispatch_2d_program_factory.cpp, kernels/sparse_dispatch_2d_names.hpp, kernels/dataflow/sparse_dispatch_2d_port_writer.cpp}

### Synced to main's MoE head #68566 + the #66734 / #66282 parts at 05a10441d31 (2026-12-14, deepseek_v41_flash_d_p MO.2)
- What: main's moe_block commits after MO.1's base (0ca592301f0) up to 05a10441d31: 09ef5b5c508 (#68566, Pavle
  Josipovic: the shared expert's half-sync DEST - kDestTiles 4 a half, wide passes of 8 output tiles accumulated in L1
  by the packer; deferred relay finishes, ReduceScatterPlan::defer_relay_finishes; port groups by free packet headers,
  up to 8; router logits in whole fabric payloads, 64 B aligned, the route reused across a unit's packets), 0b4017db0ce
  (#66282: args_table writes through ttnn::core::current_mesh_command_queue), 6b3b3383965 (#66734 Mistral Large 4:
  RouterScoreFunc::Softmax, the flat planner's 1-expert gate/up ring and 1.25 / 1-expert down ring fallbacks - they run
  only where the old plan does not fit; DeepSeek-V4.1's plan is unchanged). #66116 still not taken (as MO.1).
- Method (MO.1's, DS41-559): mechanical copies of main's moe_block at 0ca592301f0 (base) and 05a10441d31 (theirs),
  #66116 reverted from both, through fork_op.rewrite + isolate_namespaces + the namespace fixes + clang-format 19.1.4;
  the base copy equals this fork up to its deltas (649 changed lines, MO.1: 645); git merge-file per changed file: 24
  files, 18 clean, 6 conflicted (head_gather_program.cpp, head_model.cpp, head_plan.cpp, head_sizing.{hpp,cpp},
  router_compute.cpp).
- Resolutions: (1) the head's fp32-tile payload check retired: main's logits stream now splits a sub-block by bytes,
  so a payload below an fp32 tile no longer overruns the router's slot. (2) ReduceScatterPlan takes main's
  defer_relay_finishes and the fork's column_halves (MoEBlockConfig.shared_scatter_columns), both callers pass both.
  (3) router_compute: the fork's canonical sum (router_canonical_sum) kept over main's text (main changed only the
  comment; its reduction order and the arrival slot layout - unit_slot x the sub-block's bytes - are unchanged, so
  the canonical sum reads the same slots). (4) New fork delta: with column_halves (the columns scatter) the relay
  finishes are not deferred: measured on 8x4, 8192 tokens, moe_head 0.264 ms (committed) -> 0.289 with deferral ->
  0.262 without; the rows scatter keeps main's deferral (0.286 -> 0.273). Main's deadlock rule (only trailing finishes
  deferred, farthest block first) is untouched where it is on.
- Weight layout: unchanged (tests/test_p17_moe_plan.py: packing key pe43c82f09b5, full plan key 101f3992dbfe at 8192 and
  5120): the cached .moe_blk files are reused.
- Measured (8x4, 6208 B payload, resident runner, no model load; tests/perf/test_mo2_head_probe.py, the real-time
  profiler, 100 calls): moe_head 8192 rows scatter 0.286 -> 0.273 ms (-4.6 %), columns scatter + canonical sum 0.264 ->
  0.262 ms (-0.8 %); outputs and routing rows bit-identical to the committed fork, deterministic, PCC 0.99961 vs fp32.
  tests/test_moe_head_scatter_columns.py: 0 moved rows / routing rows differ at 2048 / 8192, PCC 0.99956.
- Core map (rule 18): unchanged: head 11 x 8 = 88 matmul cores (8192, 2 row chunks) / 11 x 10 = 110 (5120); routed 80.
- Needed by: deepseek_v41_flash_d_p MO.2 (owner 2026-12-14: port main's MoE changes since MO.1, keeping every delta)
- Files: common/{args_table.cpp, kernels/expert_activation.hpp, moe_block_config.hpp},
  flat_routed_expert/device/flat_routed_expert_plan.{hpp,cpp}, moe_head/moe_head.cpp, moe_head/device/{head_engine_program.cpp,
  head_gather_program.cpp, head_model.{hpp,cpp}, head_plan.{hpp,cpp}, head_program.hpp, head_program_common.hpp,
  head_router_program.cpp, head_sizing.{hpp,cpp}, kernels/{head_named_args.hpp, head_shared_words.hpp, router_fabric_sends.hpp,
  compute/router_compute.cpp, compute/shared_expert_compute.cpp, dataflow/fabric_port_sender.cpp,
  dataflow/shared_expert_row_dataflow.cpp}}
