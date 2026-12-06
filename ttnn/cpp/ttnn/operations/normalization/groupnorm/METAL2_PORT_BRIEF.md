# Metal 2.0 Port Brief — `ttnn/cpp/ttnn/operations/normalization/groupnorm`

> Audit cleared all gates. This is your actionable input; the full record is in `METAL2_PREPORT_AUDIT.md`.

**Gates cleared:** Device 2.0 ✓ · Features ✓ · TTNN factory concept ✓ · Offset base pointers ✓ · TensorParameter Case 2 ✓ · TensorAccessor 3rd arg ✓

**Recipe docs:** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` *(carry this line into the port report's Provenance section)*

Port unit: `GroupNormDeviceOperation` with all three factories — `GroupNormMcastProgramFactory`, `GroupNormNoMcastProgramFactory`, `GroupNormShardedProgramFactory`. Mcast and no-mcast bind the same kernels, so port them together.

## TTNN factory analysis

These facts feed the port's TTNN ProgramFactory wiring (→ `ttnn_factory.md`). Carry them forward:

- **Current concept:** `descriptor` (all three factories; `device/groupnorm_device_operation.hpp:31-50`)
- **Op-owned tensors:** none
- **Target concept:** `ProgramSpecFactoryConcept` (all three). No `override_runtime_arguments` to translate.
- **Custom hash:** present at `device/groupnorm_device_operation.cpp:151` — leave it exactly as it is. On interleaved Welford it adds two replay-plan flags that depend on live L1 state (`select_interleaved_plan`, `:52-149`); they must stay in the key.
- **Pybind `create_descriptor`:** none (nothing to delete).
- **Gate-cleared, confirmed absent:** a `TensorParameter relaxation` that is neither `none` nor an analysis pointer · `get_dynamic_runtime_args`.

## Construct — to do

**Tensor bindings** (per binding):

- `input` — interleaved factories: **Case 1** → `TensorParameter`; readers build `TensorAccessor(tensor::<name>)` (today RTA 0 → `TensorAccessor(src0_args, src_addr)`, e.g. `reader_mcast_sender_unary_gn.cpp:118, 347, 362`; `welford_reader_mcast_sender_unary_gn.cpp:70, 193`). Sharded: **clean** — borrowed-memory DFB on `c_0` (`groupnorm_sharded_program_factory.cpp:906, 925`) → `DataflowBufferSpec::borrowed_from`.
- `output` — interleaved: **Case 1** (reader RTA 1 for the re-read path, `reader_mcast_sender_unary_gn.cpp:119, 455`; writer RTA 1, `writer_unary_gn_rm_gb.cpp:100, 343`, `welford_writer_unary_gn_rm_gb.cpp:91, 241`). Sharded: **clean** — borrowed DFB on `c_16` (`:946`; in-place shares the input's buffer, `:892`).
- `gamma`, `beta`, `input_mask` — **Case 1**, all factories (writer RTAs → `TensorAccessor`).
- `negative_mask` — **Case 1**, sharded non-Welford only (`writer_unary_sharded_gn_rm_gb_v2.cpp:96, 137`).
- `gamma`, `beta`, `input_mask`, `negative_mask` are optional (pushed as `0u` when absent today, e.g. `groupnorm_sharded_program_factory.cpp:1358-1373`): bind them only when present.

**TensorParameter relaxation:** `none`.

**TensorAccessor 3rd arg:** none — no accessor passes one.

**CB endpoints:** no multi-binding flag anywhere. Full per-`(CB, config)` census is in the audit's Port-work summary; the actions are:

- **1P+1C** on every CB with one locked producer and one locked consumer (most of them) — roles are already fixed by the FIFO calls.
- **Self-loop** the one-toucher CBs, e.g. interleaved `c_17`, `c_24`, `c_25`, `c_27`, `c_7`, `c_11`, and `c_15`/`c_14` on non-Welford senders and in no-mcast; sharded `c_0`/`c_29`/`c_16` (borrowed), `c_1`, `c_31`, `c_30`, `c_13`, `c_17`, `c_19`, `c_20`, `c_21`; `c_4` where the writer pushes and nothing pops (interleaved mcast receivers; sharded receivers and no-mcast).
- **Make the DFB spec conditional** (dead under one config, live under another — do **not** drop):
  - Interleaved: `c_16` (dead with no gamma and no beta); `c_29` (live only for non-Welford with both gamma and beta; `groupnorm_mcast_program_factory.cpp:917`); `c_22` (dead under Welford with gamma or beta); `c_10`, `c_9`, `c_13` (dead on mcast receivers, live on senders); `c_9` (dead under Welford, live under non-Welford mcast senders; `:1175`).
  - Sharded: `c_9` and `c_10` (live only for non-Welford sender + mcast; `:1149`, `:1125`); `c_15` (dead only for non-Welford no-mcast); `c_26` (dead under Welford; `:1184`); `c_1` (dead for TILE input with no gamma/beta, and for Welford TILE input); `c_31` (dead for Welford fp32-alias TILE input).
  - These are all allocated unconditionally today, so the condition is new host-side structure.
- **No confirmed dead-CB drops.** No-mcast `c_9`/`c_13` (`groupnorm_no_mcast_program_factory.cpp:1431`, ~1453) look dead in every config, but only if the no-mcast group size is always 1 (derived, not asserted). Treat them as conditional, not dropped, unless the ops team confirms.

## Watch for

- **CB endpoints (multi-binding):** none. The hidden-second-writer hunt came back empty.
- **Shared-allocation CB indices — keep the layout.** Several indices sit on one allocation: interleaved `c_0`/`c_19`, `c_15`/`c_9`/`c_7`, `c_14`/`c_13`, `c_27`/`c_11`; sharded `c_0`/`c_16` (in-place)/`c_29`, `c_15`/`c_9`/`c_20`, `c_11`/`c_12`, `c_17`/`c_21`, `c_1`/`c_31`. The non-Welford sender multicasts from its own `c_9` (`c_13`) read address into receivers' `c_15` (`c_14`) — that only lands correctly because those indices share one allocation (`reader_mcast_sender_unary_gn.cpp:510-551`; `reader_mcast_sender_unary_sharded_gn_v2.cpp:229`). Welford senders read and multicast into receivers' `c_15` directly (`welford_reader_mcast_sender_unary_gn.cpp:358-466`). If the DFB spec can't express the same sharing, stop and report rather than re-plumb the multicast.
- **Handles built for CBs that become conditional:** e.g. `welford_groupnorm.cpp:189` builds `DataflowBuffer dfb_in(c_29)` unconditionally; non-Welford compute builds `dfb_outgamma`/`dfb_outbeta` even when unused. A conditional DFB needs the matching kernel-side guard on those constructions.
- **Cross-op / shared kernels — four are lent:** `dataflow/welford_reader_mcast_sender_unary_gn.cpp`, `dataflow/welford_reader_mcast_receiver_unary_gn.cpp`, `dataflow/welford_writer_unary_gn_rm_gb.cpp`, `compute/welford_groupnorm.cpp` are also bound by `experimental/ccl/dit_fused_distributed_groupnorm` (`dit_fused_distributed_groupnorm_program_factory.cpp:526, 537, 579, 682`, legacy `CreateKernel`). No `_metal2` fork exists yet → **rung 2**: create `<stem>_metal2.cpp` beside each original, add the pointer comment to each original, bind the forks. Name bindings for the kernel, not for groupnorm's factory. Leave the `#ifdef GN_DISTRIBUTED_AG` blocks to the legacy copy's consumer. **Sunset list, not authorization to convert in place:** `dit_fused_distributed_groupnorm`. That op also includes `device/groupnorm_program_utils.hpp` (`groupnorm_needs_fp32_reconfig`) — don't change those host-helper signatures.
  - All other kernels are bound only by this op's factories and convert in place.
  - Don't use anything under `experimental/quasar/` as a source or template.
- **`generate_bcast_col_scalar(CircularBuffer(eps_dfb_id), …)`** at `writer_unary_gn_rm_gb.cpp:288`, `writer_unary_sharded_gn_rm_gb_v2.cpp:279`, `welford_writer_unary_gn_rm_gb.cpp:152`, `welford_writer_unary_sharded_gn_rm_gb_v2.cpp:78`: **rung 1** — include the existing fork `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp` (takes `DFB&`; already used by layernorm kernels) and pass a named `DataflowBuffer`. Don't re-fork.
- **Indexed-collection args:** all four sender readers read `noc_coord_x` and `noc_coord_y` as blocks of `num_mcast_cores` RTAs via `get_arg_addr` pointers (`reader_mcast_sender_unary_gn.cpp:166-191`, `welford_reader_mcast_sender_unary_gn.cpp:142-143`, `reader_mcast_sender_unary_sharded_gn_v2.cpp:83-108`, `welford_reader_mcast_sender_unary_sharded_gn_v2.cpp:79-104`) → **two array RTAs**, length = CTA `num_cores_per_mcast_group` (set from `mcast_groups[0].size()`, e.g. `groupnorm_mcast_program_factory.cpp:443`).
- **Conditionally-present RTA fields:** in the same sender readers, RTAs 12-21 hold the first-group and/or last-group multicast rectangles, present per node according to `has_mcast_first_group` / `has_mcast_last_group` (RTAs 5-6), so index 12 means different fields on different nodes (`reader_mcast_sender_unary_gn.cpp:153-191`). These are named fields, not a collection: name both blocks (`first_group_*`, `last_group_*`) and make sure each node supplies what the kernel reads under its flags.
- **Kernels are already Device 2.0 and use `DataflowBuffer` objects** (constructed from CB-index CTAs). The port is mostly a binding-layer change — swap index-based construction for `dfb::name` tokens and RTA addresses for `tensor::name` — not an idiom rewrite.
- **`GN_DISTRIBUTED_AG` code paths** in `welford_reader_mcast_sender_unary_gn.cpp` (fabric, extra semaphores and CBs) are never enabled by groupnorm's factories. Don't plumb them into the groupnorm specs.
- **Unreachable `READER_REPACK` path in the interleaved factories** (`groupnorm_mcast_program_factory.cpp:1041-1044`, no-mcast `:1268`): never active, because the geometry forces tile-aligned widths. Port it as-is (zero functional change), or ask the ops team before touching it; don't fix it in the port.
