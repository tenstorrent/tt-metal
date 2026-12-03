# DS4.1 (models/demos/deepseek_v41_flash_d_p): what a mainline PR truly needs from outside the model folder

Read-only study; nothing in ~/repos/tt-metal was modified. Prior work reused, not redone: `kernel_lib_audit.md` (reduce / tilize
helpers).

Refs:
- branch `dnijemcevic/model_bringup` = e5f5cd4bd70
- merge-base with main = d8954a394ca. origin/main (fetched 2026-12-02) = d20579bf5ff. Main has changed 1499 files since the base.
- `origin/llk_helper_library` = 110f5ad9536 (merge-base 338f065afb6)
- diff base..HEAD outside the model folder: 3410 files. Of these, 499 sit outside `models/demos/**`, `ttnn/ttnn/bringup/**` and the
  helper-library examples/toys.

Method:
1. Python import closure of `tt/` (lazy imports included), done with an AST walker.
2. A device-side `#include` closure of every op folder the model calls, resolved against HEAD's tree. It filters out the infra
   headers every op reaches (`device_operation.hpp`, `program.hpp`, ...) and treats those separately.
3. The two closures intersected with the base..HEAD diff, then checked against origin/main and origin/llk_helper_library.
4. "Default path" means the defaults in `tt/settings.py` and the provenance page's 25 entry points: 6 forks, the 4 MoE-block entry
   points, rms_norm, mhc_pre_xing, mhc_pre_xing_pack and mhc_post, and 9+2 native C++ ops. Call-site guards were read where this
   report says so. Everything else is marked "inferred".

Origin legend:
- **HL**: identical in origin/llk_helper_library.
- **HL+**: the helper library touched the file and this branch changed it further.
- **BU**: a bring-up commit (task id given).
- **P.17**: the MoE drop from model_bringup_lowbit, commit 9e48698e32a.
- **MS**: Marko / Milos Staletovic carry-overs.
- **PR**: an open upstream PR.

## Headline findings

1. **Two items are hard semantic dependencies that code reading can show.**
   - (a) The `ckv_bfp4_rows` compute kernel builds its own PACR MOP. It relies on the cherry-picked Blackhole
     `_llk_pack_untilize_configure_addrmod_()` from PR #59149. With main's LLK it would still compile but write wrong bytes.
     ckv_bfp4_rows is the default history pack, `HISTORY_FORMAT=bfp4`.
   - (b) `ttnn.bringup.rms_norm` (`NORM_IMPL=on`) needs the branch's reduce API (audit). mhc_pre needs the new
     `kernel_lib/matmul_block_helpers.hpp`. rms_norm also needs `tilize_helpers_dataflow.hpp`.
   - Both can be made fork-local, so main's tt-llk and kernel_lib stay untouched.
2. **The C++ runtime needs almost nothing from the tt_metal / ttnn core changes.**
   - No allocator, precompile, JIT-server, graph or real-time-profiler change is needed by the model at runtime.
   - The only core-API dependency is the 2-line precompile hook in the bring-up rotary fork. Delete it.
   - `Program::append` is needed only if the whole `flat_routed_expert_ttnn` fork is carried. DS4.1 uses that fork only for a
     load-time pinned-memory-limit helper.
3. **The biggest non-op dependency is Python.** The model's own code imports the bring-up framework `models/demos/common/bringup`,
   which is absent on main.
   - Model core: 4 modules, about 1.1k lines (`model_settings`, `reference.interface`, `testing.profiler`, `testing.weights`).
   - Serving adapter `tt/runners/adapter.py`: also golden / contract / batch. Transitive closure: 48 modules, 14.7k lines.
   - Serving also needs Jonathan Azpur's DG.1 prefill glue in `models/demos/common/prefill`: the H2D token window for engram
     `prev_token_ids`. Main does not have it.
4. **Two of the 11 native C++ ops under `ttnn/cpp/ttnn/operations` are dead duplicates.**
   - `chunk_program` and `layer_send` are registered as `ttnn.chunk_program` / `ttnn.layer_send`; nothing calls them. The model
     calls the C++ forks `ttnn/ttnn/bringup/{chunk_program_ttnn,layer_send_ttnn}`, which are newer (P1.8 / PK8.1).
   - The other 9 are reached through thin Python wrappers in `ttnn/ttnn/bringup/*_ttnn`. Each wrapper is `ttnn.<op>` re-exported
     as `ttnn.bringup.<op>`.
5. **The MoE fork needs nothing from outside its folder that main lacks**, apart from things it can keep inside the fork.
   - `models/demos/moe_block/tt/moe_block.py` is main's `models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py` plus a 15-line
     `self.mb` injection. Main's file has not changed since the base.
   - Main's `experimental/moe_block` has moved on since the base (#67449/#67450/#67451, +1439/-514). The fork, which P1.7
     re-based on the base's version, must be re-synced.

---

## Table A: runtime, default path (single request, chunk 5120, settings.py defaults)

| file or file group | needed by (op) | change vs main | origin | main has equivalent? | action |
|---|---|---|---|---|---|
| `ttnn/ttnn/bringup/` registration: `CMakeLists.txt` (23, globs every fork), `bringup_nanobind.cpp` (108), `__init__.py` (104: PYTHON_OPS wrappers, RETIRED_OPS, stable reprs) | every `ttnn.bringup.*` call | new | BU | no | **carry**, trimmed to DS4.1's forks (drop combine, dispatch, moe_ag, offset_cumsum, prepare_chunk_recurrence, unified_routed_expert_ffn from the binding list; the glob picks up only folders that are present) |
| `ttnn/CMakeLists.txt` (+2: `TTNN::Ops::Bringup`, `add_subdirectory(ttnn/bringup)`) | all forks | +2 | BU | no | **carry** |
| `ttnn/ttnn/__init__.py`, bring-up block (+18: `import ttnn.bringup`, copy enums and submodules into `ttnn.bringup`) | all forks; enums such as `ttnn.bringup.SparseKVFormat`, `IndexerScoreProgramConfig` | +18 | BU (HL+ file) | no | **carry**. The +1 `get_neighbor_eth_directions` import goes with Table B |
| `ttnn/cpp/ttnn-nanobind/__init__.cpp`: `bringup` submodule + `ttnn::bringup::py_module` decl (~8 lines) | all C++ forks | part of +59 | BU | no | **carry** |
| same file + `ttnn/cpp/ttnn/operations/CMakeLists.txt`: 9 native op registrations (grouped_matmul, fabric_reduce_scatter, pair_pool, pack_fp8_rows, unpack_fp8_rows, ckv_bfp4_rows, block_gather, block_keys, block_max_bf16) | those 9 ops | ~36 + 27 lines | BU (NC.* series) | no | **carry**, or better **move** the 9 ops into `ttnn/ttnn/bringup/<op>_ttnn` as C++ forks (as chunk_program_ttnn is): this keeps `ttnn.<op>` top-level names out of main |
| 9 native op dirs `ttnn/cpp/ttnn/operations/{grouped_matmul 2226, fabric_reduce_scatter 2742, pair_pool 942, pack_fp8_rows 766, unpack_fp8_rows 1174, ckv_bfp4_rows 1220, block_gather 820, block_keys 708, block_max_bf16 1043}` (11.6k lines) + their Python wrappers `ttnn/ttnn/bringup/{grouped_matmul_ttnn 329 (bank.py, supported: imported top-level by attention.py), fabric_reduce_scatter_ttnn 1197 (prepare, `fabric_all_gather_py._num_banks`), pair_pool_ttnn, fp8_rows_ttnn, block_select_ttnn, ckv_bfp4_ttnn 1018}` | wo_a GMM (ATTN_ROOFLINE), TP sums (CCL_IMPL=fabric_bf16), compressor pool (TINY_KERNELS), index key pack / unpack (INDEX_K_SERVED / INDEX_K_SOURCE), history pack (HISTORY_FORMAT=bfp4), block select (INDEXER_BLOCK_SELECT) | new | BU (NC.1 to NC.9) | no | **carry** (or move, as above). Their external includes are on main, except the next row |
| `ttnn/ttnn/bringup/ckv_bfp4_ttnn/kernels/ckv_round_bfp4.hpp` (cross-fork header) | unpack_fp8_rows compute, rotary fork's chain compute (ROPE_CHAINS) | new | BU | no | **carry**. Fork-to-fork include: copy it into each op, or keep ckv_bfp4_ttnn |
| **Blackhole pack-untilize address modes**: the semantics of `_llk_pack_untilize_configure_addrmod_` (ADDR_MOD_0 z_src+1; ADDR_MOD_1 y_src+1, y_dst+1, z clr) | **ckv_bfp4_rows** (`ckv_bfp4_compute.cpp:56` calls it, then builds its own MOP that expects those modes). Also the Python `ckv_bfp4` (Table B) | tt-llk `llk_pack_untilize.h` +313/-112, `llk_pack_untilize_api.h` +47 | PR #59149 (open), partial cherry-pick 839e1f47eee (MS) | **no**: main's ADDR_MOD_0 has no Z step and ADDR_MOD_1 no y_dst step | **move fork-local**: program the 2 addr_mods in the kernel (~20 lines, both kernel copies) and stop calling the LLK internal. Then **revert both LLK files to main** (see 4a) |
| `kernel_lib/reduce_helpers_{compute,dataflow}.{hpp,inl}`, the subset rms_norm uses (~350 + 30 lines of the +1307) | `ttnn.bringup.rms_norm` (q/kv/compressor/final norms; NORM_IMPL=on) | +1307/-80 (whole files) | HL | no (#57717 open, different API) | **move fork-local** (`rms_norm_ttnn/kernels/…_local.hpp`); revert the 6 files to main (audit sections 4 and 6) |
| `kernel_lib/tilize_helpers_dataflow.{hpp,inl}` (382) | rms_norm reader / writer (`read_sticks_for_tilize`, `write_sticks_after_untilize`) | new | HL (033c3e855cd) | no | **move fork-local** (or upstream as its own helper-library PR) |
| `kernel_lib/matmul_block_helpers.{hpp,inl}` + `matmul_block_constraints.hpp` + `buffer_compat.hpp` + `sfpu_activation_helpers.hpp` (1168) | mhc_pre_xing / _pack compute (`matmul_block<…>` at mhc_pre_compute.cpp:1401) | new | HL | no | **move fork-local** (or upstream with the helper library) |
| `ttnn/ttnn/operations/_op_contract.py` (32) | mhc_pre / mhc_post: nanobind refusal path imports `UnsupportedAxisValue`; their Python twins import it top-level | new | HL | no | **carry** (tiny), or move into `ttnn/ttnn/bringup/` |
| DS4.1 forks `ttnn/ttnn/bringup/{sdpa, indexer_score, rotary_embedding_indexed, embedding, update_padded_kv_cache, topk_large_indices, moe_block_ttnn, rms_norm_ttnn, mhc_pre_ttnn, mhc_post_ttnn, chunk_program_ttnn, layer_send_ttnn}` | the default entry points | new (not on main) | BU / fork drops | no | **carry**. Trim: the sdpa fork binds 12 ops (50.6k code lines) and DS4.1 calls only `sparse_sdpa` (lanes variant on the packed path), so trimming it is a large saving (inferred safe) |
| rotary fork's precompile hook (`#include "ttnn/up_front_compile.hpp"` + `should_defer_compile()` + 3-arg `Program(…, defer)`, device_operation.cpp:29,878-879) | none at runtime (the collector is never active outside the precompile pytest plugin) | 4 lines | BU (copied from the stock op) | n/a | **delete the 4 lines**. Then no up_front_compile / defer_compile API is needed |
| pinned upload window: `flat_routed_expert_ttnn/bank_major.py` (466) + `device/flat_pinned.cpp` (52) + its 3 nanobind defs | `model.py:1334 with pinned_upload(mesh)` at load (sets tt-metal's pinned-memory limit; uses only main APIs: rtoptions getters, PinnedMemoryCache) | new | BU | no (helper) | **move** `pinned_upload` + flat_pinned into moe_block_ttnn or the model, and **drop** the 26k-line `flat_routed_expert_ttnn` fork (MOE_IMPL=block is the only path since CL.1). Dropping the fork also drops the need for `Program::append`. Alternative: drop the window (load-time host speed only; inferred) |
| `models/demos/moe_block/tt/moe_block.py` (438) | MoE block (MOE_BLOCK_SRC=block) via `moe_block_v2_adapter.py` | new path; content = main's `deepseek_v3_d_p/tt/moe_block/moe_block.py` + `self.mb = ttnn.experimental.moe_block` injection (15+/21-) | MS (Marko's stack) | **yes** (main's file, unchanged since base) | **not needed**: import main's file and either upstream the tiny `mb` injection or patch `moe_block_utils` + `ttnn.experimental.moe_block` in the adapter (the adapter already swaps `ttnn.experimental.moe_block`) |
| `models/demos/common/bringup` core runtime: `core/model_settings.py` (79; settings.py), `reference/interface.py` (126; model.py `Ctx`, `run_block`), `testing/profiler.py` (762; signposts in 7 modules), `testing/weights.py` (129; lazy) | model code itself | new | BU framework | no | **carry these 4** (stdlib-only imports), or move them into the model / `models/demos/common` |
| `models/demos/common/bringup` serving-adapter deps: `reference/golden.py` (`load_spec`, `hf_path`), `testing/contract.py` (`layer_ids_from_env`, `gap_feed`), `testing/batch.py`, `core/metrics.py`, and their transitive closure (48 modules, 14.7k lines in all with the 4 above) | `tt/runners/adapter.py` (tt-d-gen entry) | new | BU framework | no | **decouple**: spec path, checkpoint path and served layer ids are a few lines each; `gap_feed` is None when served; `batch` is bring-up model sharing. Otherwise carry the framework as its own PR first |
| `models/demos/common/prefill/adapter.py` `ADAPTER_PATHS["deepseek_v41_flash_d_p"]` (1 line) | `get_adapter` (serving) | +1 of +22 | BU | no | **carry** (the line only; `acks_in_kv_slot_space` and the other models' entries are not DS4.1's) |
| `models/demos/common/prefill/{prefill_chunk.py +110/-33, runners/prefill_producer.py +34/-6, runners/prefill_runner.py +46/-14}` (DG.1: `token_window` / `cached_prefix` H2D layout, `PrefillChunk.prev_token_ids`) | serving: engram tails (`adapter.prefill_chunk(prev_token_ids=)`) | ~+190/-53 | Jonathan Azpur's jazpur/dsv41-prefill-engram (DG.1, 5d11f9c5f5c) | no (`token_window` absent on main) | **upstream separately first** (Jonathan's glue), then depend on it |

Not on this table, because they need nothing from the branch: the stock ops the model calls are on main. These are
high_bw_all_gather, all_to_all_async_generic, slice_write, nlp_concat_heads, nlp_create_q_heads_split, minimal_matmul,
deepseek_prefill.{rotary_embedding_indexed, per_token_cast_to_fp8, mhc_split_sinkhorn, outbound_socket_service_sync},
disaggregation.*, topk_large_indices, DRAMZeroFill, `deepseek_v3_d_p` `tt_mhc` / `init_helpers` / `tt_ccl`, `ttnn.tile_size`, and
`allocate_tensor_on_host`. All headers DS4.1's op folders include exist on current main, except the 11 kernel_lib files above plus
`up_front_compile.hpp`. Script check: `#include` closure vs `git ls-tree origin/main`.

## Table B: showcase-only (8192 chunks, DS41_PACKED*) or behind a non-default switch

| file or file group | needed by | change vs main | origin | main equiv? | action |
|---|---|---|---|---|---|
| `ttnn/ttnn/bringup/gather_engine_ttnn` (1271 code) + its binding | gather engine (SINGLE_GATHER_ENGINE needs chunk ≥ SINGLE_GATHER_MIN_CHUNK=8192; PACKED_GATHER_ENGINE needs PACKED=on) | new | BU (GR.1) | no | carry with the showcase, or leave it for a second PR. No external needs |
| `ttnn/ttnn/bringup/high_bw_all_gather_ttnn` (3266) | `history_gather.prefetch_gather_range` (PACKED_LONG_HIDE=off by default) | new | BU | partly (stock high_bw_all_gather lacks `gathered_dim_start`, inferred) | showcase PR |
| `ttnn.get_neighbor_eth_directions` Python binding (`ttnn-nanobind/fabric.cpp` +21, `ttnn/__init__.py` +1) | `tt/mesh_plan.py` → gather_engine, packed_glued, engram_device (ENGRAM_DEVICE=off), tail_send (DECODER_SKIP=off); also `fabric_all_gather_py.plan` (Python prototype, not on the default path) | +22 | BU (735771c18cc) | C++ yes, binding no | upstream separately (tiny) or carry with the showcase |
| sparse_sdpa lanes variant (`sparse_sdpa_lanes_device_operation.cpp`) | packed attention one-call (PACKED_ATTN_ONECALL) | inside the sdpa fork | BU | no | keep if the showcase ships |
| Python `ttnn.bringup.ckv_bfp4` / `bfp_round` (`ckv_bfp4_ttnn/ckv_bfp4.py`, `kernels/ckv_bfp4_compute.cpp`) | CKV_FORMAT=bfp4_rows, WINDOW_KV_FORMAT=bfp8_*, `indexer._round` paths. settings.py:1145: "ckv_bfp4 / bfp_round run on no shipped path" (inferred from that statement plus the guards read) | new | BU | no | if kept, apply the same addr-mod fork-local fix as ckv_bfp4_rows |
| packed-path model modules (packed_*.py, lane_rows, glued_derive, owned_*) | PACKED=on | model folder | BU | n/a | in the model folder; no outside need beyond the rows above |

## Table C: tests / bring-up framework (separate from runtime)

| file or file group | needed by | change vs main | origin | action |
|---|---|---|---|---|
| `models/demos/common/bringup` beyond the runtime set: harness, profile, contract, determinism, serving, b2b, dgen_engine, smoke, intake, plan/op_request, tests/all_gather_exact, … (test closure 63 modules, 18.5k lines; the framework is 276 files, +61k lines) | almost every `models/demos/deepseek_v41_flash_d_p/tests/**` (harness.spec, mesh_parametrize, begin_chunk, profile_rung, Golden) | new | BU framework (shared by 8 bring-up models) | its own PR first (or ship DS4.1 tests that do not use it) |
| `models/demos/common/prefill/runners/prefill_runner.py` (DG.1 part) | serving tests (and the serving runtime, Table A) | +46/-14 | DG.1 | with Jonathan's PR |
| fork unit tests (`ttnn/ttnn/bringup/<fork>/tests`) + `ttnn/ttnn/bringup/_testing/{__init__,mesh}.py` (46) | fork tests (fabric_reduce_scatter_ttnn tests import `_testing`) | new | BU | carry with the forks |
| `tests/ttnn/unit_tests/operations/{grouped_matmul 1054, fabric_reduce_scatter 979, pair_pool 774, pack_fp8_rows 900, unpack_fp8_rows 1035, ckv_bfp4_rows 1268, block_gather 774, block_keys 827, block_max_bf16 947, ds41_ckv_bfp4 514, ds41_lowbit 154, ds41_topk 44}` | native op tests | new | BU | carry (move next to the ops if they move into bringup) |
| real-time profiler `core_count` (`ttnn-nanobind/device.cpp` +4, `realtime_profiler.hpp`, `realtime_profiler_manager.cpp`, `data_collector`) | `tests/perf/test_core_audit.py`, `tests/test_skip_hang_loop.py`, `common/bringup/tests/test_realtime_probe.py` | small | MS PR #55753 (HL) | not on main yet: tests that read `core_count` need it upstream first, or skip those tests |
| `scripts/validate_no_global_torch_imports.py` (+4: exempts `ttnn/ttnn/bringup`) | pre-commit on fork test files | +4/-1 | BU | carry if the fork tests import torch at top level |
| `setup.py` (copy `operations/**/kernels/**`) | wheel installs of Python-tree ops (bringup kernels are not under `operations/`, so this does not cover them) | +11/-3 | HL | not needed for source-tree CI; a wheel would need a `bringup/**/kernels/**` pattern (inferred) |
| `scripts/run_safe_pytest.sh`, `tt_safe_run.sh`, `tt_device_pool.sh`, `safe_pytest_warm.py`, `tests/plugins/up_front_collect.py` | the bring-up framework's gated runner (`metrics.py` only recognises `*up_front_collect` names) | new | HL / BU | not needed (plain pytest runs the tests) |

## Table D: differs from main, DS4.1 does not need it (one line per group, with the evidence)

1. **Up-front precompile**: `ttnn/{api/ttnn/up_front_compile.hpp, core/up_front_compile.cpp}`, the hooks in `device_operation.hpp`
   and `mesh_device_operation_adapter.hpp`, `Program` / `MeshWorkload` `defer_compile`, `CompileProgram`, `is_compiled`, graph
   `block_alloc`, `graph_nanobind` `up_front_*`, `ttnn/graph.py`, the stock `deepseek_prefill/rotary_embedding_indexed` hook, and
   the up_front tests and plugin. Origin: HL (7f29aeeeab5, b684f532c7d). Evidence: the collector is active only inside
   `up_front_begin_collect` (pytest plugin). The only DS4.1 reference is the rotary fork's 4 lines (delete them).
2. **JIT compile server / remote compile**: `tt_metal/impl/jit_server/*` (incl. `server_cache_pruner` 837), `tools/jit_compile_server`,
   `program.cpp` (client_root, remote fallback, zone harvest), `jit_build/{build.cpp, jit_build_utils}`, `impl/sources.cmake`,
   scripts and tests. Origin: HL. Evidence: infra for compile speed; no op or model code calls it.
3. **Allocator `all_cores_have_bank` + `buffer.cpp`** (+32/+4). Origin: P.17 (9e48698e32a). Evidence: its only caller is
   `validate_buffer_parameters`. It caches "every shard core has a bank" (~100 µs a sharded allocation on 32 chips). Host perf only;
   no DS4.1 / MoE-fork caller. Upstream separately if wanted.
4. **`dfb_spec_from_sharded_tensor`** (`tensor_utils.{hpp,cpp}` +52/+111, `ttnn-nanobind/program_specs.{cpp,hpp}`). Origin: HL
   (c2f3b1db3ac). Evidence: callers are the nanobind, `toy_variance` and its own test only. No DS4.1 fork or model reference.
5. **kernel_lib local-copy promotion** (`local_copy_helpers_dataflow.{hpp,inl}` 278, pool `experimental_device_api.hpp` -58).
   Origin: HL (3ec8cbe475b). Evidence: a pure move with `using` aliases. sparse_sdpa's 16 call sites use the `experimental::` names,
   which main's pool header still defines (19 hits on origin/main).
6. **Other helper-library kernel_lib content**: `ccl/*` (2820), `bias_add`, `reblock_untilize`, `common_types.hpp` (comes with the
   new reduce), the tilize static_asserts and doc, reduce extras (Skip, reduce_mean, …), `agents/*.md`, `docs`, `*_plan.md`,
   `tests/ttnn/unit_tests/kernel_lib`, `ttnn/ttnn/operations/{examples,toy_*}`. Origin: HL. Evidence: the include closure of DS4.1's
   op folders reaches none of them (audit for reduce / tilize).
7. **Pack-untilize LLK rewrite for the non-ckv users** (topk_large_indices, sparse_sdpa, rms_norm, rotary chain, indexer_score, MoE
   head and down). Origin: PR #59149. Evidence: these use the public `pack_untilize_*` / `compute_kernel_lib::untilize` API. The PR
   claims bit-identical output ("y bit-identical") and changes speed only. `llk_pack_untilize_at_col` and the fp8 guard have no
   caller. Revert once ckv is fork-local, after the A/B in 4a.
8. **Nanobind and API extras**:
   - `ccl_host.{cpp,hpp}` (no Python caller in the DS4.1 closure).
   - `metal2_casters.hpp` + `program_spec.cpp` refactor.
   - `mcast_host.cpp` ProgramSpec `attach` / `attach_absent_mcast` (the DS4.1 forks use the descriptor `attach`, which is on main).
   - `tensor_accessor_args.cpp` init.
   - **`tensor.cpp` `tile_size` / `element_size`: already on current main**, so carrying them would bind them twice.
9. **`Program::append`** (program.hpp/.cpp; e16c7d706dc). Evidence: its only caller is `flat_routed_expert_ttnn`'s
   `flat_with_program`, which is off DS4.1's path (MOE_IMPL=block). Not needed once the pinned helper moves (Table A).
10. **SYS-1419 fabric-writer NoC fix**: 8 stock ccl writers + `ttnn/core/tensor/kernels/d2d_relay_common.hpp`. Origin: MS
    (4d490609b27). Evidence: DS4.1 calls none of neighbor_pad / slice_reshard / send_direct / ring_attention / gemma halo /
    all_to_all_dispatch_metadata. The D2D relay serves only the multi-rank prefill runner; DS4.1 serving is single-rank (inferred).
    It is a real hang fix: upstream separately.
11. **`moe_grouped_topk` `fp32_selection`** (10 files). Origin: MS (25fceb9fceb; GLM-5.3 router). Evidence: DS4.1 retired its
    router fork and does not call the op (the MoE block's fused head does the routing).
12. **`matmul_reduce_scatter` op + `kernel_lib/perf_instrumentation.hpp`** (a0eb0c5ea51, Marko) and the layernorm feasibility md.
    Evidence: no DS4.1 reference.
13. **`genfiles.cpp` `get_vararg_addr`** (31ef7decbd2), **sim cycle timeout** (`rtoptions`, `llrt.cpp`), `tools/triage/*`,
    `tools/tracy`, `tt_py_test_utils_common`. Evidence: no caller in the DS4.1 closure.
14. **Dead native duplicates** `ttnn/cpp/ttnn/operations/{chunk_program 2103, layer_send 2329}` + their 2 registrations. Evidence:
    nothing references `ttnn.chunk_program` / `ttnn.layer_send` / `_ttnn.operations.{chunk_program,layer_send}`. The model calls
    the newer bring-up C++ forks.
15. **Other models' content**:
    - models/demos/{glm53_flash_d_p(_lb), hy4_preview_d_p, xing40_a4b_d_p(_8x4), gemma4_a4b_d_p, mimo_v2_6_d_p(_2x2), ernie45_d_p};
      deepseek_v3_d_p kimi_k3 / galaxy textprotos.
    - Their forks: combine, dispatch, moe_ag, offset_cumsum, prepare_chunk_recurrence, unified_routed_expert_ffn (0 DS4.1
      references; mesh_plan's 1 "combine" hit is a comment).
    - Their prefill `ADAPTER_PATHS` entries, `acks_in_kv_slot_space`, `tests/ttnn/unit_tests/operations/{glm53_box,
      intentional_hang}`, `models/demos/moe_block/tests/*`.
16. **Repo tooling and docs**: `.github` CODEOWNERS (-899) / workflows / time_budget, `pytest.ini`, `.gitmodules` + `tt_ops_code_gen`
    submodule, the `.claude` / skills / agents / deploy / eval / references links, top-level prompt / findings md and html,
    `DEEPSEEK41_README.md`, `docs/NOC_*.md`, scripts (tt-probe, multidevice sim, update_llk_server, watchdog).
17. **The bring-up skill tooling** `ttnn/ttnn/bringup/{fork_op.py 370, INDEX.md 133}`. Not runtime. Optional: INDEX.md is useful
    as documentation.

---

## Answers to the open items

**4a. Blackhole pack-untilize LLK (#59149 partial).**
- **Who reaches it.**
  - ckv_bfp4_rows (default) and the Python ckv_bfp4 (non-default) call the LLK-internal `_llk_pack_untilize_configure_addrmod_()`
    directly. They then program a MOP whose PACRs use ADDR_MOD_0 and ADDR_MOD_1 and depend on the branch's semantics: Z step
    per PACR, row close stepping the face row and the L1 row, Z cleared (`ckv_bfp4_compute.cpp:48-80`, comment "stepping Z over
    the band's tiles").
  - Public `pack_untilize_*` / `compute_kernel_lib::untilize` users:
    - topk_large_indices `compute.cpp` 591-784, `pack_untilize_dest<tps<K>, tps<K>>`
    - MoE `moe_head/shared_expert_compute.cpp` 570-596 (`pack_untilize_block<block, full>`) and
      `flat_routed_expert/down_compute.cpp` 103/172 (`pack_untilize_dest<pass_columns, columns>`)
    - sparse_sdpa (`untilize<vDHt>`)
    - rms_norm (`untilize<WT_CHUNK>`)
    - the rotary chain (`untilize<WT>`)
    - indexer_score (`untilize<k_tiles_per_unit>`)
  - Every one of these runs the edited MOP/init code on BH, so the edited path is used.
- **Does main's LLK give the same?**
  - For ckv: **no**, decided by code reading. Main's `_llk_pack_untilize_configure_addrmod_` sets only y_src (ADDR_MOD_0 incr 0,
    ADDR_MOD_1 incr 1): no Z step and no y_dst step. The kernel would compile and write wrong records.
    **Fix:** set the two (or three) `addr_mod_pack_t` in the ckv kernel itself.
  - For the public-API users: the PR states bit-identical output and only speed changes (commit: flat routed expert -3.6% / -4.0%
    expert time at M 2048 / 5120). Code reading cannot prove the hardware address-mode equivalence.
- **A/B that decides it.** Build once with the two LLK files reverted to main, ckv made fork-local; build once with the branch LLK.
  Compare outputs byte-for-byte, and time them:
  - (1) topk_large_indices at the indexer's shapes (rows 5120/SP, K=512, its 2048-wide score strips)
  - (2) the MoE block at chunk 5120 on the 8x4: moe_head dispatch prep + routed_experts_combine down; check y and time
  - (3) sparse_sdpa ROW_BFP4 + kv_window, head dim 512 (vDHt 16)
  - (4) rms_norm ROW_MAJOR output at the q_norm / kv_norm widths
  - (5) the rotary chain
  - (6) ring_indexer_score_dsa
  - (7) ckv_bfp4_rows vs the host packer (`tests/ttnn/unit_tests/operations/ckv_bfp4_rows`, `ds41_ckv_bfp4`)
  - Then the model gates `cross_branch_mismatch_5120 == 0` and `determinism_max_abs_diff == 0`.
  - If (1)–(6) are bit-identical, revert the LLK and accept the ~4% expert-time loss until #59149 merges.

**4b. tt_metal/impl/allocator (+32).**
- What it adds: `AllocatorImpl::all_cores_have_bank()` with a 16-entry cache of validated grids.
- Who calls it: only `buffer.cpp` `validate_buffer_parameters`, which skips the per-core bank lookup for a known-good L1 shard grid.
- Origin: P.17 (9e48698e32a), taken with the MoE drop of model_bringup_lowbit, whose MoE code CL.1 later deleted.
- Not needed at runtime by the MoE fork or anything else; no direct caller. Host-time perf only (~100 µs per sharded allocation on
  32 chips, per its comment). Upstream separately if wanted.

**4c. ttnn/core/tensor/tensor_utils.cpp (+111, `dfb_spec_from_sharded_tensor`).**
- Callers: `ttnn-nanobind/program_specs.cpp`, `ttnn/ttnn/operations/toy_variance`, `test_dfb_spec_from_sharded_tensor.py`.
- No user on DS4.1's path (no fork or model reference). Not needed. Origin: HL (c2f3b1db3ac).

**4d. Local L1 copy helpers (3ec8cbe475b; pool `experimental_device_api.hpp` -58).**
- DS4.1 users: the sparse_sdpa reader / writer kernels include the pool header and call `experimental::set_read_trid` /
  `async_read_barrier_with_trid` (16 sites).
- Main's pool header still defines these, so the refactor is not needed. Revert both and drop `local_copy_helpers_dataflow.*`.

**4e. Precompile hook / JIT / graph tracing / real-time profiler.**

| part | model runtime | tests / framework |
|---|---|---|
| precompile | no; the collector is active only under the precompile pytest plugin | the bring-up framework's `run_safe_pytest` collect pass only |
| JIT server | no | no |
| graph tracing (`graph_trace_utils` L1-peak fix #56091; `graph_processor` `block_alloc` for precompile) | no | no |
| real-time profiler `core_count` (#55753) | no | needed only by 2 DS4.1 perf tests and a framework self-test |

- Precompile: the bring-up rotary fork contains a copy of the stock op's hook (4 lines). Delete it, together with the stock op's
  hook and everything up_front_*.

**4f. CMake / nanobind registrations.**
- Needed:
  - `ttnn/CMakeLists.txt` +2 (Bringup target and subdirectory)
  - `ttnn/ttnn/bringup/CMakeLists.txt` and `bringup_nanobind.cpp`, trimmed to DS4.1's forks: layer_send, chunk_program,
    moe_block, topk_large_indices, rotary_embedding_indexed, update_padded_kv_cache, indexer_score, sdpa, rms_norm_ttnn,
    mhc_post_ttnn, mhc_pre_ttnn, embedding; for the showcase also gather_engine and high_bw_all_gather
  - `ttnn-nanobind/__init__.cpp`: the `bringup` submodule, and the 9 native registrations (grouped_matmul, fabric_reduce_scatter,
    pair_pool, pack_fp8_rows, unpack_fp8_rows, ckv_bfp4_rows, block_gather, block_keys, block_max_bf16)
  - `ttnn/cpp/ttnn/operations/CMakeLists.txt` entries for those 9
  - `ttnn/ttnn/__init__.py` bring-up block
- Not DS4.1's:
  - chunk_program / layer_send native registrations (dead duplicates)
  - `ccl_host`, `program_specs`, `up_front_compile.cpp` / `.hpp` in `ttnn/sources.cmake`
  - `server_cache_pruner` in `tt_metal/impl/sources.cmake`
  - the other models' forks in `bringup_nanobind.cpp`: combine, dispatch, moe_ag, offset_cumsum, prepare_chunk_recurrence,
    unified_routed_expert_ffn, and flat_routed_expert if the pinned helper moves
  - `get_neighbor_eth_directions` (showcase / non-default only)

**4g. The MoE block fork (`ttnn/ttnn/bringup/moe_block_ttnn`).**
- Every outside include is on main: kernel_lib mcast host, `ccl_common.hpp`, `creation.hpp`, `moe_gpt/swiglu_sfpu.h`, C++
  `tt_fabric::get_neighbor_eth_directions`, tensor_accessor and fabric headers.
- From the branch it reaches only:
  - `pack_untilize` (public API; same numerics on main per the PR, about 4% slower expert time, so A/B (2) in 4a)
  - the tilize_helpers static_asserts (not needed)
- Its Python weight prep `flat_routed_expert/flat_routed_expert_weights.py` is inside the fork.
- It does not use `Program::append`, the allocator change, or any precompile / JIT API.
- What main lacks is outside the fork:
  - `models/demos/moe_block/tt/moe_block.py`: replace it with main's identical file plus a tiny injection.
  - `model.py`'s pinned-upload helper from `flat_routed_expert_ttnn`: move it.
- Caveat: main's experimental/moe_block moved after P1.7's re-base (#67449, #67450, #67451, #66116; fork vs current main is
  175 files +1847/-1359 raw), so the fork needs a re-sync before mainlining.

---

## Minimal mainline set

Sizes are lines added. Code means no tests or docs.

**Model and its forks (must carry)**
1. `models/demos/deepseek_v41_flash_d_p` (tt/, reference/, a chosen subset of tests; the bring-up ledgers / results are optional).
2. The DS4.1 bring-up forks (code, approximate):

   | fork | lines |
   |---|---|
   | sparse_sdpa (sdpa fork; 50.6k as is, much less if trimmed to sparse_sdpa + lanes) | ~50.6k |
   | indexer_score | 8.3k |
   | rotary_embedding_indexed (minus the 4-line hook) | 2.9k |
   | embedding | 3.6k |
   | update_padded_kv_cache | 2.2k |
   | topk_large_indices | 2.6k |
   | moe_block_ttnn | 39.5k |
   | rms_norm_ttnn | 15.7k |
   | mhc_pre_ttnn | 8.0k |
   | mhc_post_ttnn | 7.2k |
   | chunk_program_ttnn | 2.1k |
   | layer_send_ttnn | 2.4k |
   | Python wrapper folders: grouped_matmul_ttnn, fabric_reduce_scatter_ttnn, pair_pool_ttnn, fp8_rows_ttnn, block_select_ttnn, ckv_bfp4_ttnn | ~2.7k |

3. 9 native C++ ops, 11.6k (keep under `ttnn/cpp/ttnn/operations` with 9 registrations, or move into `ttnn/ttnn/bringup`).

**Infrastructure to carry**

4. Bring-up registration infra: `ttnn/ttnn/bringup/{CMakeLists.txt, bringup_nanobind.cpp, __init__.py}` (~235, trimmed),
   `ttnn/CMakeLists.txt` +2, `ttnn/ttnn/__init__.py` +18, `ttnn-nanobind/__init__.cpp` ~+44, `operations/CMakeLists.txt` +27.
5. `ttnn/ttnn/operations/_op_contract.py` (32), or move it.

**Fork-local copies (instead of changing main's tt-llk / kernel_lib)**

6. rms_norm reduce subset (~380), `tilize_helpers_dataflow` (382), mhc_pre `matmul_block_helpers` set (1168), and the ckv
   addr-mod setup (~20 × 2).
7. `pinned_upload` + `flat_pinned` moved out of `flat_routed_expert_ttnn` (~520), or dropped.

**Python framework and serving glue**

8. `models/demos/common/bringup`, 4 runtime modules (~1.1k). Decouple the serving adapter from golden / contract / batch, or carry
   the framework as its own PR (closure 14.7k runtime / 18.5k with tests).
9. Serving glue, upstreamed separately first: Jonathan's DG.1 prefill-chunk token-window glue (~+190/-53), plus the 1-line
   `ADAPTER_PATHS` entry.

**Revert to main / delete**
10. Everything else in Table D, including the tt-llk pack-untilize files once ckv is fork-local and A/B 4a passes, all kernel_lib
    edits, allocator, tensor_utils, precompile / JIT / graph / profiler / sim changes, ccl helpers, the nanobind extras (tile_size
    is already on main), `Program::append`, SYS-1419 (upstream on its own), moe_grouped_topk, matmul_reduce_scatter, the
    chunk_program / layer_send native duplicates, `models/demos/moe_block`, and the other models and tooling.

**Showcase PR, later:** gather_engine_ttnn (1.3k), high_bw_all_gather_ttnn (3.3k), the `get_neighbor_eth_directions` binding
(+22), the sparse_sdpa lanes variant, the packed modules, and the Python ckv_bfp4 / bfp_round (with the addr-mod fix).

**Tests where code reading was not enough**
- 4a A/B, to decide the non-ckv pack-untilize users: ops (1)–(7) at DS4.1 shapes, byte-exact and timed. Then the model gates
  `cross_branch_mismatch_5120 == 0` and `determinism_max_abs_diff == 0` on main's LLK.
- After the fork-local moves: the rms_norm fork tests incl. the DS41 cases, the mhc_pre tests, the ckv_bfp4_rows tests vs the host
  packer, and the model's norm / layer tests on the stripped tree.
- After the MoE fork re-sync onto current main's experimental/moe_block: the MoE block at chunk 5120 (y vs the branch) and the
  model gates.
- Whole-tree build on current main (d20579bf5ff). Main changed core headers the forks include (`device_operation.hpp`,
  `tensor_accessor_args.hpp`, `compute_kernel_api.h`, `dataflow_api.h`, `ccl_common.hpp`, `fabric_edm_packet_header.hpp`, …), so
  expect API fixes.

**Labelled "inferred" in the tables above (no call site traced)**
- Default-path status of layer_send and chunk_program (taken from settings and the provenance page).
- The Python ckv_bfp4 / bfp_round being off the shipped path (taken from the settings.py statement).
- DS4.1 serving being single-rank (used for the D2D relay row).
- The speed side of the pack-untilize change.
- The sdpa fork trim being safe.
- Dropping `pinned_upload` costing only load time.
