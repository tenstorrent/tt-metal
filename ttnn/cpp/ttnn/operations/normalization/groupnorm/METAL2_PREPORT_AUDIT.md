# Metal 2.0 Audit Findings — `ttnn/cpp/ttnn/operations/normalization/groupnorm`

- **`GroupNormDeviceOperation`** (`device/groupnorm_device_operation.{hpp,cpp}`)
  - `GroupNormMcastProgramFactory` (`device/groupnorm_mcast_program_factory.cpp`)
  - `GroupNormNoMcastProgramFactory` (`device/groupnorm_no_mcast_program_factory.cpp`)
  - `GroupNormShardedProgramFactory` (`device/groupnorm_sharded_program_factory.cpp`)
  - Shared host helpers: `device/groupnorm_program_utils.{hpp,cpp}`

Kernels used (all in `device/kernels/`):
- Interleaved (mcast + no-mcast): `dataflow/{reader_mcast_sender_unary_gn, reader_mcast_receiver_unary_gn, writer_unary_gn_rm_gb}.cpp`, `compute/groupnorm.cpp`; Welford variants `dataflow/{welford_reader_mcast_sender_unary_gn, welford_reader_mcast_receiver_unary_gn, welford_writer_unary_gn_rm_gb}.cpp`, `compute/welford_groupnorm.cpp`. No-mcast uses only the sender reader (two core groups).
- Sharded: `dataflow/{reader_mcast_sender_unary_sharded_gn_v2, reader_mcast_receiver_unary_sharded_gn_v2, writer_unary_sharded_gn_rm_gb_v2}.cpp`, `compute/groupnorm_sharded_v2.cpp`; Welford variants `dataflow/welford_*_sharded_gn_v2.cpp`, `compute/welford_groupnorm_sharded_v2.cpp`.
- In-op helpers: `groupnorm_zero_fill.hpp`, `groupnorm_reader_rm.hpp`, `groupnorm_mask_synthesize.hpp`, `two_pass_read_stats.h`, `welford_combine.h`, `groupnorm_constants.hpp`.

Not the same op: `moreh/moreh_group_norm` and `experimental/ccl/dit_fused_distributed_groupnorm` (the latter borrows this op's kernels; see coupling). No `experimental/quasar/` copy of this op exists.

**Scope:** TTNN op, Gen1 (WH/BH) target — within scope of `audit/metal2_audit.md`.

**Recipe docs:** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

**Readiness sheet:** fetched fresh this session (2026-11-30), 3 rows for `normalization/groupnorm` (sheet rows 406-408). Rows re-read live after the `Custom hash` correction below.

**Re-audit (2026-11-30, same session, code at `fd2f1209496`):** the first pass was RED only on the readiness sheet's `Custom hash` cell. The user corrected column H to `yes` on rows 406-408; `Op Classification` re-derived to `PD Op (pointer-patching) + hash`, `Porting Target` stayed `ProgramSpecFactoryConcept`, `Is able to port?` stayed `yes`. No op code changed between passes (`git status` clean apart from this file), so every other finding below carries over unchanged.

## Status summary

| Field | Value |
|---|---|
| **Op directory** | `ttnn/cpp/ttnn/operations/normalization/groupnorm` |
| **Overall** | **GREEN** |
| **DOps / Factories** | `GroupNormDeviceOperation` → `GroupNormMcastProgramFactory`, `GroupNormNoMcastProgramFactory`, `GroupNormShardedProgramFactory` |
| *Prereqs* — Device 2.0 (every kernel used) | Yes |
| *Prereqs* — Cross-op escapes | Ok (one `CircularBuffer` donor; a `_metal2` fork taking `DataflowBuffer` already exists) |
| *Feature Support* — overall | GREEN (all N/A) |
| *Feature Support* — Variadic-CTA | Ok |
| *TTNN Readiness* — `Is able to port?` (the gate) | Yes (all 3 rows; primary cross-check clean after the `Custom hash` correction) |
| *TTNN Readiness* — Concept (current) | `descriptor` (all 3; confirmed) |
| *TTNN Readiness* — Execution Model | `SPMD` |
| *TTNN Readiness* — Custom hash | Yes (not a gate; port leaves it intact): `device/groupnorm_device_operation.cpp:151`. Sheet corrected from `no` to `yes` this session |
| *TTNN Readiness* — `get_dynamic_runtime_args` | No |
| *TTNN Readiness* — `override_runtime_arguments` | No |
| *TTNN Readiness* — Pybind `create_descriptor` | No |
| *TTNN Readiness* — Op-owned tensors | No |
| *TTNN Readiness* — Target concept | `ProgramSpecFactoryConcept` |
| *Port work* — Offset base pointer | none |
| *Port work* — Tensor bindings (per binding) | input/output: Case 1 (interleaved) / clean borrowed-DFB (sharded); gamma, beta, input_mask, negative_mask: Case 1 |
| *TTNN Readiness* — TensorParameter relaxation | `none` (clears) |
| *Port work* — TensorAccessor 3rd arg | none — no accessor passes a 3rd arg |
| *Port work* — CB endpoints | self-loop / 1P+1C / conditional DFB; no multi-binding flag; open questions on two possible dead indices |

## Result

**GREEN → brief issued** (`METAL2_PORT_BRIEF.md`). All three factories clear every gate.

History: the first pass this session was RED on the TTNN factory concept gate because the sheet's `Custom hash` column read `no` while the device-op defines `compute_program_hash` (`device/groupnorm_device_operation.cpp:151`, added by #54786 on 2026-10-01). That was a stale sheet cell, not an op problem, and not part of the #57409 PD batch. The user corrected the cell; the re-check is clean.

## Gate detail

- **TTNN factory concept (`Is able to port?`):** GREEN — `Is able to port?` == `yes` on all three rows, cross-check clean. Cross-check results:
  - `Concept` = `descriptor` — matches: each factory defines `create_descriptor(...)` returning `ProgramDescriptor` with no `MeshCoordinate` parameter (`groupnorm_device_operation.hpp:31-50`).
  - `Custom hash` = `yes` — matches `compute_program_hash` at `groupnorm_device_operation.cpp:151-164` (first pass found `no`, a primary-column conflict; corrected on the sheet this session). `Backdoor custom hash` = `no` — matches (no `attribute_values` / `to_hash` found).
  - `Runtime-args update (get_dynamic_runtime_args)` = `no` — matches.
  - `Override runtime args method?` = `no` — matches.
  - `Pybind descriptor` = `no` — matches (`groupnorm_nanobind.cpp` binds only the `group_norm` function, line 127).
  - Factory-set match — 3 rows ↔ 3 factories, one-to-one.
  - Invariants — no violation. `Known op issues` empty; `TensorParameter relaxation` = `none`; `Smuggled pointer` = `no` (agrees: every address RTA is a `Buffer*` binding).
- **Device 2.0 (every kernel used):** GREEN. Every data-movement kernel uses `Noc`, `DataflowBuffer`, `Semaphore<>`, `UnicastEndpoint`, `TensorAccessor`. No raw `noc_async_*`, no address generators, no `get_semaphore`, no `cb_*` free functions. Sanctioned free functions only: `get_tile_size(cb_id)` (e.g. `welford_reader_mcast_receiver_unary_gn.cpp:81-82`) and `get_local_cb_interface(dfb_id)` (`groupnorm_zero_fill.hpp:38`). `CircularBuffer(eps_dfb_id)` passed to `generate_bcast_col_scalar` (`writer_unary_gn_rm_gb.cpp:288`, `writer_unary_sharded_gn_rm_gb_v2.cpp:279`, `welford_writer_unary_gn_rm_gb.cpp:152`, `welford_writer_unary_sharded_gn_rm_gb_v2.cpp:78`) is a Device 2.0 wrapper, so compliant (it is a coupling item, below). Donors `kernel_lib/reduce_helpers_dataflow.hpp` and `kernel/dataflow/generate_bcast_scalar.hpp` are Device 2.0.
- **Feature compatibility:** GREEN — no gate fired.

  | Feature | Status | Notes |
  |---|---|---|
  | GlobalCircularBuffer | N/A | |
  | CBDescriptor `address_offset` (non-zero) | N/A | no `address_offset` anywhere in the op |
  | GlobalSemaphore in a compute kernel | N/A | |
  | Caller GlobalSemaphore not re-applied on a cache hit | N/A | |
  | Fabric mux | N/A | |
  | RPCM with per-route or auto-selected links | N/A | |
  | MeshSocket | N/A | |
  | Fused CCL op signalers | N/A | |

  The fabric/semaphore code under `#ifdef GN_DISTRIBUTED_AG` in `welford_reader_mcast_sender_unary_gn.cpp:47-69, 195-210, 476-520` is never enabled by this op's factories; only `experimental/ccl/dit_fused_distributed_groupnorm` sets that define (`dit_fused_distributed_groupnorm_program_factory.cpp:505`).
- **CB endpoints (GATE-free):** no multi-binding flag needed in any config; dispositions are self-loop, 1P+1C and several conditional DFBs (inventory under Port-work summary).
- **Offset base pointers:** GREEN. No `->address()` in host code; every tensor address reaches a kernel as a bare `Buffer*` RTA (e.g. `groupnorm_mcast_program_factory.cpp:1256-1257, 1315-1316, 1356-1368`; `groupnorm_no_mcast_program_factory.cpp:1520-1521, 1618-1630`; `groupnorm_sharded_program_factory.cpp:1357-1372`), with no host-side offset. Sub-page offsets in the row-major reader are applied kernel-side via `offset_bytes` (`groupnorm_reader_rm.hpp:51-56`), not folded into the base. Op not in the 2026-07-19 triage tables — agrees.
- **TensorParameter analysis (Case 2):** GREEN — no Case 2 binding. Every address RTA feeds a `TensorAccessor`.
- **TensorAccessor 3rd argument:** N/A — no accessor in the op passes a 3rd argument.

## Port-work summary  *(mirrors what the brief will carry)*

- **Tensor bindings** (per binding):
  - `input` — interleaved factories: **Case 1** (`reader_*_gn.cpp` RTA 0 → `TensorAccessor(src0_args, src_addr)`, e.g. `reader_mcast_sender_unary_gn.cpp:118, 347, 362`; `welford_reader_mcast_sender_unary_gn.cpp:70, 193`). Sharded: **clean** (borrowed CB `c_0` with `.buffer = a.buffer()`, `groupnorm_sharded_program_factory.cpp:906, 925`).
  - `output` — interleaved: **Case 1** (reader RTA 1 for the re-read path, `reader_mcast_sender_unary_gn.cpp:119, 455`; writer RTA 1, `writer_unary_gn_rm_gb.cpp:100, 343`; `welford_writer_unary_gn_rm_gb.cpp:91, 241`). Sharded: **clean** (borrowed `c_16`, `groupnorm_sharded_program_factory.cpp:946`).
  - `gamma`, `beta`, `input_mask` — **Case 1** in all factories (writer RTAs 1-4 → `TensorAccessor`).
  - `negative_mask` — sharded non-Welford only: **Case 1** (`writer_unary_sharded_gn_rm_gb_v2.cpp:96, 137`).
  - Optional tensors are pushed as `0u` when absent (e.g. `groupnorm_sharded_program_factory.cpp:1358-1373`); their bindings are optional.
- **TensorParameter relaxation:** none.
- **TensorAccessor 3rd arg:** none.
- **CB endpoints** (census per `(CB, config)`, per node; P = locked producer, C = locked consumer):
  - **Interleaved (mcast; no-mcast matches the sender column):**
    - 1P+1C: `c_0` in0, `c_19` in0 Welford alias, `c_30`, `c_20`, `c_2`, `c_3`, `c_5`, `c_6`, `c_28` mask, `c_8`, `c_21`, `c_23` (TILE out), `c_4` (senders; all cores in no-mcast), `c_10` (senders; all cores in no-mcast), `c_15`/`c_14` (non-Welford receivers; all Welford cores), `c_9`/`c_13` (non-Welford mcast senders, group size > 1), `c_16` (TILE out with gamma or beta), `c_22` (no gamma/beta, TILE out).
    - Self-loop: `c_17`, `c_24`, `c_25`, `c_27`, `c_7`, `c_11`; `c_15`/`c_14` on non-Welford senders and in no-mcast; `c_4` on mcast receivers (writer pushes, nothing pops); `c_16`, `c_22`, `c_23` in the configs where only compute touches them; `c_29` (non-Welford with both gamma and beta).
    - **Conditional DFB:** `c_16` (dead with no gamma and no beta); `c_29` (live only for non-Welford with gamma and beta; allocated always at `groupnorm_mcast_program_factory.cpp:917`); `c_22` (dead under Welford with gamma or beta); `c_10`, `c_9`, `c_13` (dead on mcast receivers, live on senders); `c_9` (dead under Welford everywhere, `groupnorm_mcast_program_factory.cpp:1175`; live under non-Welford mcast senders — keep it, make it conditional).
    - **Not dropped — question:** no-mcast `c_9`/`c_13` (`groupnorm_no_mcast_program_factory.cpp:1431`, ~1453) look dead in every config because the no-mcast group size works out to 1, but that was derived from geometry, not an assert (Questions #2).
  - **Sharded:**
    - 1P+1C: `c_2` (non-Welford), `c_3`, `c_4` (sender + mcast), `c_5`, `c_6`, `c_7`, `c_14`, `c_18`, `c_11`/`c_12` repack, `c_8` (mcast or Welford), `c_10` (non-Welford sender + mcast), `c_15` (non-Welford receivers; all Welford), `c_9` (non-Welford sender + mcast), `c_26` (non-Welford).
    - Self-loop: borrowed `c_0` / `c_29` alias and `c_16` (one toucher each in each config), `c_1`, `c_31`, `c_30`, `c_13`, `c_17`, `c_19`, `c_20`, `c_21`, `c_2` (Welford scratch), `c_8` (non-Welford no-mcast), `c_15` (non-Welford sender + mcast), `c_4` (receivers, no-mcast).
    - **Conditional DFB:** `c_9` (live only for non-Welford sender + mcast; on the shared `c_15` descriptor, `:1149`); `c_10` (same, `:1125`); `c_15` (dead only for non-Welford no-mcast); `c_26` (dead under Welford; allocated always at `:1184`); `c_1` (dead for TILE input with no gamma/beta, and for Welford TILE input); `c_31` (dead for Welford fp32-alias TILE input).
    - Questions on `c_0`/`c_29` under Welford fp32-alias and `c_12` under repack + TILE output (Questions #3, #4).
  - All conditional DFBs are allocated unconditionally today; the condition is new host-side structure.

## Heads-ups  *(mirrors what the brief will carry)*

- **CB endpoints (multi-binding shapes to watch):** none. Hidden-second-writer hunt found none: every raw write by a data-movement kernel is by that CB's own FIFO producer (`c_10`, `c_28`, Welford `c_15`, sharded `c_11`) or by its only toucher (sharded `c_16` under repack).
- **Cross-core writes that depend on shared CB addresses:** the non-Welford sender multicasts from its `c_9` (`c_13`) read address into the receivers' `c_15` (`c_14`), which works only because those indices share one descriptor (`reader_mcast_sender_unary_gn.cpp:510-551`; sharded `reader_mcast_sender_unary_sharded_gn_v2.cpp:229`). Welford senders read and multicast into receivers' `c_15` (`welford_reader_mcast_sender_unary_gn.cpp:358-466`). Several indices share one allocation (`c_0`/`c_19`, `c_15`/`c_9`/`c_7`, `c_14`/`c_13`, `c_27`/`c_11`; sharded `c_0`/`c_16`(in-place)/`c_29`, `c_15`/`c_9`/`c_20`, `c_11`/`c_12`, `c_17`/`c_21`, `c_1`/`c_31`). The port must keep these layouts.
- **Kernels construct handles for CBs that may become conditional:** e.g. `welford_groupnorm.cpp:189` builds `DataflowBuffer dfb_in(c_29)` unconditionally; non-Welford compute builds `dfb_outgamma`/`dfb_outbeta` even when unused. If those DFBs become conditional, these handles need the matching guard.
- **Cross-op / shared kernels:** four kernels are also instantiated by `experimental/ccl/dit_fused_distributed_groupnorm` (legacy imperative `CreateKernel`): `dataflow/welford_reader_mcast_sender_unary_gn.cpp`, `dataflow/welford_reader_mcast_receiver_unary_gn.cpp`, `dataflow/welford_writer_unary_gn_rm_gb.cpp`, `compute/welford_groupnorm.cpp` (`dit_fused_distributed_groupnorm_program_factory.cpp:526, 537, 579, 682`). No `_metal2` fork exists yet — this port creates them beside the originals. **Sunset list, not authorization to convert in place:** `dit_fused_distributed_groupnorm`. The `GN_DISTRIBUTED_AG` blocks in the sender reader belong to that op and stay in the legacy copy. That op also includes `device/groupnorm_program_utils.hpp` (`groupnorm_needs_fp32_reconfig`), so host-helper signatures must not change.
- **`generate_bcast_col_scalar(CircularBuffer(...))`** (four writer sites listed in Gate detail): bind the existing fork `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp`, which takes a `DataflowBuffer`; don't re-fork.
- **Indexed-collection args:** all four sender readers read `noc_coord_x` / `noc_coord_y` as blocks of `num_mcast_cores` RTAs through `get_arg_addr` pointers (`reader_mcast_sender_unary_gn.cpp:166-191`, `welford_reader_mcast_sender_unary_gn.cpp:142-143`, `reader_mcast_sender_unary_sharded_gn_v2.cpp:83-108`, `welford_reader_mcast_sender_unary_sharded_gn_v2.cpp:79-104`). Dispatch: RTA. **Array** (two arrays, length = CTA `num_cores_per_mcast_group`, set from `mcast_groups[0].size()`, e.g. `groupnorm_mcast_program_factory.cpp:443`). The blocks before them (first/last mcast-group rectangle, RTAs 12-21) are present or absent per node depending on `has_mcast_first_group` / `has_mcast_last_group` (RTAs 5-6), so the same index means different fields on different nodes. They are fixed named fields, not a collection — but the porter has to name both blocks and decide how absent ones are filled.
- **Row-major interleaved input reads by sub-page offset** (`groupnorm_reader_rm.hpp:51-56`, `{.page_id = rm_row, .offset_bytes = col_off_bytes}`): this is kernel-side and stays as it is; noted so the porter doesn't mistake it for an offset base.

## Team-only

- **Out-of-directory coupling & donor shape** — roll-up: **⚠ workable**.

  | Op kernel(s) | Donor file | Class | Function / shape | Status |
  |---|---|---|---|---|
  | writer (interleaved non-Welford, sharded non-Welford) | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp` | shared lib | `prepare_reduce_scaler<dfb_id,…>`, `calculate_and_prepare_reduce_scaler<dfb_id,…>` — `uint32_t cb_id` template | ✓ |
  | all four writers | `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp` | shared pool | `generate_bcast_col_scalar(CircularBuffer, uint32_t)` | ⭐ flag (`CircularBuffer`) — **mitigated**: `generate_bcast_scalar_metal2.hpp` takes `DataflowBuffer` (✓) |
  | compute kernels | `kernel_lib/{tilize,untilize,reduce}_helpers*`, `kernel_lib/eltwise/*` | shared lib | CB-index templates | ✓ (lib team) |
  | all | `tt_metal/*` (`api/dataflow/*`, `api/compute/*`) | LLK/HAL | — | ✓ |

  Borrowed kernel files: none — every kernel `.cpp` the factories instantiate lives in this op. Outbound borrowing by `dit_fused_distributed_groupnorm` as listed under Heads-ups.
- **Relaxation candidates** (FALLIBLE): none from the custom hash. It hashes exactly what the default does (`operation_attributes` + every tensor's full `TensorSpec`; storage hashes to nothing, so no addresses) and, for interleaved Welford only, adds two booleans from `select_interleaved_plan` (`groupnorm_device_operation.cpp:52-149`). Those booleans depend on live L1 allocator state (`usable_program_l1_capacity` → `lowest_occupied_compute_l1_address`, `core/program_cache_l1.hpp:27-41`), not just on the specs, so they genuinely pick a different program and must stay in the key. The hash makes the key stricter than the default, never looser — consistent with the sheet's `TensorParameter relaxation` = `none`. `eps` is hashed (via attributes) but also delivered as writer RTA 0; with no `override_runtime_arguments`, it must stay in the key.
- **TTNN factory analysis:** concept `descriptor` (all three); op-owned tensors none; execution model SPMD; pybind `create_descriptor` none; custom hash yes at `groupnorm_device_operation.cpp:151` (port leaves it alone); `get_dynamic_runtime_args` none; `override_runtime_arguments` none; target `ProgramSpecFactoryConcept`.

## Misc anomalies

- **Unreachable `READER_REPACK` code in the interleaved factories, and it looks broken.** The interleaved geometry forces `per_core_width % tile_width == 0` (`groupnorm_program_utils.cpp:63-66`), so `reader_repack_output` is never true and `c_26`/`c_31` (`groupnorm_mcast_program_factory.cpp:1041-1044`; no-mcast `:1268`) are never allocated. If it were reached: under `TILIZE_IN` the reader peeks `c_0` that nothing fills (`reader_mcast_sender_unary_gn.cpp:236`); under `UNTILIZE_OUT` the reader writes straight into `c_16` (`:605`) while the writer waits on `c_30` that nothing pushes. Candidate for removal by the ops team.
- **Sharded writer pushes a scaler tile nothing pops on receivers**: `c_4` on receiver and no-mcast nodes (writer push, compute never pops). Harmless but wasted.
- **Sharded factory pushes the compute-receiver kernel descriptor with an empty core range** when `use_mcast` is false (`groupnorm_sharded_program_factory.cpp:1406`); no-mcast pushes group-2 CB descriptors with an empty core list when group 2 is empty (e.g. `groupnorm_no_mcast_program_factory.cpp:1078, 1116`).
- **Welford sharded writer skips RTA 4** (negative mask) that the host still pushes; harmless because negative mask is rejected under Welford (`groupnorm_device_operation.cpp:381, 403`).

## Questions for the user

1. ~~**Readiness sheet `Custom hash` cell**~~ — resolved: corrected to `yes` on rows 406-408 this session.
2. **No-mcast `c_9`/`c_13`** (`groupnorm_no_mcast_program_factory.cpp:1431`, ~1453): dead in every config only if the no-mcast mcast-group size is always 1. That was derived from geometry, not an assert. Ops team to confirm before the porter drops them; until then treat them as conditional.
3. **Sharded `c_0`/`c_29` under Welford fp32-alias:** the two indices share the borrowed input buffer and exactly one carries real accesses per config; `c_0` is named only in `compute_kernel_hw_startup` (`welford_groupnorm_sharded_v2.cpp:159`) in the TILE case. Does a format-only reference need a binding? If not, each index is conditional.
4. **Sharded `c_12` under repack with TILE output:** no toucher; probably an unreachable config. Ops team to confirm.

## Recipe notes

- **Custom hash: "not a gate" vs "conflict gates."** The recipe says `Custom hash` "is not a portability question" and the port leaves the hash alone, yet a sheet-vs-code mismatch on that same column is a spreadsheet-broken GATE. Here the only RED in the op is exactly that. The rule is clear as written, but worth confirming it's intended that a non-gating column's staleness alone blocks a port.
- **Shared-allocation CB indices** (several DFB indices over one descriptor, used for cross-core multicast addressing) aren't covered by the CB-endpoints subject or Appendix A, so per the recipe they're supported. A one-line pointer to how the port expresses them would help auditors decide whether to flag them.
- **Conditionally-present RTA blocks** (fields at the same index meaning different things per node, selected by flag RTAs) sit between the recipe's "data-selected element" and "distinct field with runtime-dependent offset" cases. Recorded as a heads-up rather than an array.
