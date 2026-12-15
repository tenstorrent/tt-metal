## CU.1 (fix.1, 2026-12-02): cleanup step 1, Python and tests

- What was done:
  - 69 Settings were removed. Every item, with its last commit (0907aa07265), is in bringup/REMOVED.md; the details
    are in results/CU.1_report.md.
  - The method had two phases. Phase A folded every read of a removed switch to its shipped value. That is
    bit-identical by construction. Phase B then deleted the unreachable arms (rope / q / output, WINDOW_KV_KEEP full,
    the engram device path, DEEP_LAYERS, LaneRows, the dead ProgramDescriptor builders, wo_a interleaved).
- Kept with one value, because tests read them (DS41-461):
  - WINDOW_KV_KEEP=snapshot128 and PREFILL_END=cap: the frozen contract helper tests/bringup/contract/caches.py reads
    them.
  - PACKED_CHIPS=on: CU.1P's gate tests read it.
- Kept with every value:
  - HISTORY_GATHER and HISTORY_GATHER_HIDE: VF.1's test_compress_kv_served reads them, and test_skip_hang_loop flips
    gather_rows.
  - PACKED_HOST_FAST, PACKED_LANE_BALANCE and PACKED_GLUED_DYNAMIC: the 5120 single path reads their off value, and
    the packed gates set them on.
- hooks.devfmt_component now rounds the expert weights with tt/experts.expert_weight_round(), which applies every
  EXPERTS_IMPL value's rounding. Before, bfp4_mse got none.
- batch_call_settings: the 18 call-time switches that remain, plus DECODER_SKIP unless it is replay128.
- Gotchas:
  - A "cut between two markers" edit dropped indexer.force_block_select, bsel_blocks and use_block_select. They were
    restored and are byte-equal to HEAD. After a bulk deletion, diff the module-level names against HEAD.
  - git stash also stashes the orchestrator's ledger files; do not use it while a task runs.
- The full model was not loaded for iteration. Only CPU import checks ran; the gate runs the device units.
- Rule 20: no per-chunk value is new or changed, because each folded switch was a host-side constant.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.1 --spec $BRINGUP_SPEC --check`.

## CU.2 (fix.1, 2026-12-02): cleanup step 2, C++ (native ops, fork copies, fork options)

- Removed (each item with its last commit, 38cc2102a44, in bringup/REMOVED.md; details in results/CU.2_report.md):
  - native `ttnn.chunk_program` / `ttnn.layer_send` (ttnn/cpp/ttnn/operations/{chunk_program,layer_send}, their
    nanobind registration and CMake wiring) and tests/native. The forks chunk_program_ttnn / layer_send_ttnn have
    their own kernels and headers; grep found no include or link of the native copies.
  - the high_bw_all_gather_ttnn fork (`gathered_dim_start`): its only caller was a non-owned bfp4 history.
    PACKED_CHIPS=on makes every packed chunk chip-aligned, so bfp4 histories are always owned groups (owned_range).
    bf16 histories have no records (src None) and take `_gather_full`. prefetch_gather_range now asserts src None.
  - chunk_program_ttnn kind IDS_REORDER (NATIVE_FUSIONS=off) and derive.cpp's `#elif D_CKEEP` (CWRITE_FAST=off).
  - native block_max_bf16's reduce (factor) path: strip_major=True is required.
  - native grouped_matmul's interleaved path: w_layout is required.
- Kept, and why:
  - moe_tail: `MoEBlock.__init__` (models/demos/moe_block/tt/moe_block.py) calls `mb.plan_moe_tail` on every block
    build. `_own_rows` also falls back to `blk()` (moe_tail) for splits, row blocks or pad rows. That file is outside
    this task's paths.
  - ckv_bfp4 `prepared=`: tt/history_gather.py:364 still passes it, and fork_calls_block.json records it.
  - fabric_reduce_scatter exact_fp32_add: tt/ccl.py still calls it; CU.1 left that arm for a follow-up.
  - derive.cpp ALIGN_ROWS=0 arms; flat_routed_expert down_weights_bf4 (MoE, owner: do not touch); grouped_matmul
    one_group=False (a bank option with a default).
- Gotchas:
  - `git rm` stages the deletions. The clang-format hook then refuses ("files would be modified but have unstaged
    changes"). Fix: `git reset -q`, then run clang-format -i on the changed C++, then the hooks again.
  - After clang-format, run an incremental build_metal.sh (3 units, under a minute) so the binary matches the source.
  - `ttnn.chunk_program` still resolves after the deletion: it is the fork's op. The fork binds under the native
    name, and ttnn/__init__ attaches it at the top level too.
- Build: one full ./build_metal.sh (rc 0), plus one incremental rebuild after the formatter.
- Rule 20: no per-chunk value changed. The removed paths were unreachable, so the shipped programs and their runtime
  args are the same (glued ids: the same descriptor).
- No full model load for iteration: the checks were CPU-only (py_compile, ttnn import and binding checks, model
  imports). The gate runs the device units.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.2 --spec $BRINGUP_SPEC --check`.

## MN.1 (fix.1, 2026-12-02): DS4.1 standalone on main's kernel_lib and LLK

- What moved where (kernel_lib/* and tt_metal LLK untouched):
  - rms_norm_ttnn: the AccumulateViaAdd reduce subset (BulkWaitBulkPop, REDUCE_ROW SUM, cross-chunk fp32 carry with
    CopySeedSfpuAdd / CopySeedPairs) from kernel_lib/reduce_helpers_compute.inl -> `kernels/rms_norm_reduce_local.hpp`
    (`rms_norm_reduce::accumulate_via_add`); TILE `read_sticks_for_tilize` / `write_sticks_after_untilize` from
    kernel_lib/tilize_helpers_dataflow.inl -> `kernels/rms_norm_sticks_local.hpp`. ReduceTile path = main's
    `ckl::reduce<8 targs>(shape, layout, Accumulate::at(cb, b), post)`. Partial-width branch dropped (kernel
    static_assert PARTIAL_W == 0, Python ValueError): every DS4.1 norm width is a multiple of 32.
  - mhc_pre_ttnn: `compute_kernel_lib::matmul_block<...>` (one call, project_block) -> direct
    `ckernel::matmul_block_init` / `ckernel::matmul_block` / `pack_block`, the same calls in the same order; include
    kernel_lib/matmul_block_helpers.hpp -> api/compute/{compute_kernel_api,cb_api,matmul}.h.
  - ckv_bfp4 (fork kernel and native op ckv_bfp4_rows kernel): `_llk_pack_untilize_configure_addrmod_()` (its slots
    differ on main) -> local `ckv_rows_pack::configure_addrmod()` with the branch's ADDR_MOD_0/1/2 values.
- (4) survey, every fork under ttnn/ttnn/bringup and the branch-added native ops (ckv_bfp4_rows, pair_pool,
  unpack_fp8_rows, pack_fp8_rows, block_*, grouped_matmul, fabric_reduce_scatter): after the change no kernel or host
  file names a symbol main's kernel_lib / LLK lacks (grep of the identifiers the 6 edited kernel_lib files add, the
  branch-only kernel_lib files and the pack-untilize LLK additions; no `reduce<` call with > 8 template args). Left
  as is, with the reason: the sdpa fork's sparse readers / writers include the stock
  `operations/pool/device/kernels/experimental_device_api.hpp`, which the helper library migrated onto
  kernel_lib/local_copy_helpers_dataflow.hpp; the names the fork uses (`experimental::read_with_state`, ...) are the
  same on main (defined in that header there), so the fork depends on a stock header, not on the branch.
  The other kernel_lib headers DS4.1 includes (mcast/, eltwise/, dest_helpers, l1_helpers, untilize_helpers,
  reduce/tilize helpers' main API) are on main.
- Bit identity: every change issues the same compute-API / LLK calls with the same arguments in the same order; the
  gate's cross-branch check (0 diffs) and determinism (0) are the proof.
- Rule 20: no per-chunk value touched (kernel internals only). Rule 18: no new matmul cores (mhc_pre's projection on
  its existing cores).
- Iteration: no op-level device run (owner: no fork suites on the 8x4); the gate's model-level checks need the full
  model because they compare the whole model's records across branches.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MN.1 --spec $BRINGUP_SPEC --check`.

## FIX.49 (overseer, 2026-12-03): MN.1 follow-up, the last two llk_helper_library-only dependencies

- (a) `ttnn/api/ttnn/up_front_compile.hpp` (absent on origin/main): the rotary fork
  (`ttnn/ttnn/bringup/rotary_embedding_indexed/device/rotary_embedding_indexed_device_operation.cpp`) now includes it
  under `#if __has_include("ttnn/up_front_compile.hpp")` and only then calls `should_defer_compile()` and the
  3-argument `Program(mesh, spec, defer_compile)`; otherwise the 2-argument `Program(mesh, spec)` (exists on main),
  no deferral. On this branch the header exists, so the compiled code is the same as before (deferral schedules
  compiles only, output-neutral).
- (b) `ttnn/ttnn/operations/_op_contract.py` (absent on origin/main): new shared `ttnn/ttnn/bringup/_contract.py`
  re-exports `SupportRefusal` / `UnsupportedAxisValue` / `ExcludedCell` from `_op_contract` when it exists (the very
  same class objects: checked `is` on this branch) and else defines the same hierarchy (SupportRefusal <-
  NotImplementedError). mhc_pre.py, mhc_post.py, rms_norm_ttnn.py, their three unit tests and the three nanobind
  exception translators (`nb::module_::import_("ttnn.bringup._contract")`) use it. Host check with `_op_contract`
  blocked (as on main): the three fork modules import, `UnsupportedAxisValue.__mro__` = [.., SupportRefusal,
  NotImplementedError, ..].
- Survey (MN.1 entry addendum): `git ls-tree` of origin/main vs origin/llk_helper_library -> 425 llk-only files;
  every `#include` / `import` / `import_module` / nanobind `import_` of every file this branch adds over main under
  ttnn/ttnn/bringup, ttnn/cpp/ttnn/operations and models/demos/deepseek_v41_flash_d_p/tt (1347 files) matched against
  them: only the two above were real. Left as is (no dependency): comments naming `_op_contract` in
  pack_fp8_rows / fabric_reduce_scatter nanobind and block_gather / block_keys types (they translate to
  AssertionError, never import it); the stock `experimental/deepseek_prefill/rotary_embedding_indexed` op includes
  up_front_compile.hpp on this branch but is a stock op (main's version has no include), DS4.1 calls the fork;
  `sparse_kv_push` (llk/main-shared GLM op) is only named in a comment in tt/gather_hide.py.
- Gotcha: a bulk sed of `from ttnn.operations._op_contract import` also rewrote the new module's own try-import into a
  self-import (circular ImportError -> silent fallback, so the classes were NOT the branch's). Fixed; check
  `ttnn.bringup._contract.UnsupportedAxisValue is ttnn.operations._op_contract.UnsupportedAxisValue` -> True.
- Rule 20: no per-chunk value touched. Rule 18: no core change. One rebuild (`./build_metal.sh`, rc 0).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.49 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS FIX.49 (cross-branch 5120: 0 mismatches / 0 repeat / 91 compared; determinism 0 on every variant; contract 0 failed).

## FIX.48 (overseer, 2026-12-03): test_cache_starts under WINDOW_KV_KEEP=snapshot128 (owner-approved frozen-test edit)

- Why: the test treated 0_window_kv as a linear [0, end) cache through state.served (tt/model.py served ->
  TtWindowCache.to_host = the 192-row ring in natural order, zeros where it evicted). It went stale at P.42
  (09295c85752); diagnosis results/analysis_20261202/cache_starts_diag.md (layer 0 PCC ~0.17 over [0, 6089), 192 /
  128-row "changed" counts = ring eviction exactly).
- Change (tests/bringup/contract/parts.py, test_cache_starts.py), branched on the config's `snapshot` flag only
  (caches.served_configs; a config without it behaves as before):
  - new parts.snapshot_records(state, layer, cfg, end): every chip's `snapshot_host()` [128, 512] bf16; chip 0's bytes
    as the table's 4 records {(layer, pos): bytes}; fails if the chips differ, `snap_cap != C.snapshot_cap(end)`, or
    `snap_missing` is set.
  - parts.check_turn(..., snapshot=None): a snapshot config skips the three per-position rules (rows below start, rows
    vs golden, pad rows) and runs C.snapshot_failures(kvc, gk, cfg, snapshot, layer, C.snapshot_cap(end), thr, ..).
  - test: logs the per-position window rules n/a once per scenario (as test_runner_contract ~361); skips the window
    config in the pulled-back "rows of [start, lo) unchanged" rule and layer 0's same-bytes rewrite; compressed KV /
    index K rules unchanged.
  - Optional ring check (last min(192, end - start) rows of to_host vs golden) NOT added: the ring of the main state
    does not hold the last rows on a replay128 decoder-tail chunk (tt/model.py layer(): the tail state's ring), and
    the ring only holds [ceil32(end) - 192, end) by 32-row blocks (_ring_natural), so the rule would need model
    internals per path; the snapshot is what is served.
- First device run (snapshot rules only): every per-position compressed / index check and every snapshot comparison
  passed; the only failures were golden COVERAGE (116 lines): (a) 0_window_kv of the 32 layers without dumps in
  cold_mid_end / follow_block / follow_tile: the golden holds their window rows only at [4992, 5120) and
  [10016, 10240) (ring snapshots at 5120, 10208, 10240), and those turns' snapshot ranges ([5952, 6080),
  [2368, 2496), [5888, 6016), [2688, 2816)) hold none; pulled_back (cap 10112) covers all 40. (b) 4_index_k_r1 of
  the re-index layers 24 / 28 / 32 / 36 in every scenario: P.39 puts them in served_configs' index config (``of``),
  but layer_configs(i) / state.served give them no index_k (their rows are layer 20's): stale since P.39, unrelated to
  snapshot128. Fix: test_cache_starts.coverage_configs drops both kinds from the coverage list, each printed with
  its reason; no comparison rule changed.
- serving_contract.md: the Input "Tests" line (seed and galaxy_8x4 starts), the KV cache Tests line and the
  test_cache_starts plan line (galaxy_8x4 plans: cold (0,5120)(5120,6089); 2536 then (2496,6072); 2866 then
  (2848,6073); 2536 then (2496,7616)(5120,10144)).
- Rule 20: no per-chunk value or model code touched (tests and docs only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.48 --spec $BRINGUP_SPEC --check --unit VF.1`.
- Gate --check --unit VF.1: PASS (958 s, safe runner: the test builds its own 40-layer model, not BATCH_SHARED):
  cold_mid_end / follow_block / follow_tile / pulled_back 0 failures each; snapshot compared for all 40 layers at
  every turn's cap; golden coverage n/a printed for 32 window layers (no golden row in range) in the first three and
  for index layers 24/28/32/36 in all four. FIX.48#test_determinism not run here (brief: VF.1 only on the device).

## CU.3 (fix.1, 2026-12-03): dead arms deleted, single-valued switches folded (OWNER "I don't need dead code")
- Deleted (one row each in bringup/REMOVED.md, last commit c2b9d61951b): mhc fpu Sinkhorn + TP gather; norm off
  branch; residual addcmul / unfolded arms; engram_add non-fused arms; common tp_sum(how) / bf16_activations /
  attn_sp32 / own_rows / sum_cols; ccl prepared / fabric / bf16_sums / sum_cols and the stock arms; lean set_mode;
  CHEAP_CCL legacy snapshot gather (_snapshot_rows etc.); WindowTables._carry (now `keeps_tail`); attention _out_wo
  non-sp32 / glue arms; indexer candidates_of / bias_of; rope / compressor / kv / q_a stock arms; packed_glued's
  back-to-back layout (rolls, phases, passes, rows_map, kv_lane_rows); chips_on; GluedIdsReorder's gather; Settings
  PACKED_CHIPS, MOE_IMPL, MOE_HEAD, MOE_BLOCK_SRC. C++: sdpa fork kv_lane_rows; chunk_program derive ALIGN_ROWS 0 +
  phase tables, glued_ids ALIGN 0. One rebuild (+ an incremental one after clang-format).
- Kept on purpose: the exact fabric_reduce_scatter (`tp_sum(exact=True)`): the component harness builds engram_add
  with own_rows=False and TP_SUM_BLOCKS=rows takes it. The MoE adapter is untouched (owner), so `lean.ON`,
  `ccl.glue_fold()` and EXPERTS_PRECISION stay. WINDOW_KV_KEEP / PREFILL_END stay (frozen caches.py, DS41-461).
  WO_A_GMM_DEPTH stays (free-valued; mm.gmm_knobs still returns it, the bank path uses mm.woa_bank_knobs' depth).
  tt/packed.py's GluedChunk align-0 host arms stay (host descriptor; as_run_desc always aligns).
- Reachability: under chip-aligned lanes GluedGeo has one pass and off % R == 0, so Call.roll is False and every
  phase 0; _index_dynamic runs only with PACKED_GLUED_DYNAMIC=on, where self.dv is set; the derive's phased tables
  equal the plain ones. ChipRows keep copies stay (several ring calls a layer on the static path).
- Broken tests: tests/woa/test_woa_probe.py deleted (WA.2 step 0, decided; helpers -> tests/woa/probe_common.py for
  test_qbob_bank_probe); tests/packed/test_chunk8192_ops.py deleted (PB.2, decided; imported a fork test CU.2
  deleted); tests/perf/test_matmul_sweep.py `_sweep_gmm` ported to bank.upload on tt/attention.woa_layout (bank.plan)
  with w_layout / one_group and the model's woa_bank_knobs; it imports and lists its 4 tests on the CPU.
- Rule 20: no per-chunk value changed path; the glued ids input is each mesh row's own page (as before under align),
  the derive tables are device data from the chunk header, the sdpa lane map a runtime arg (kv_lane_map_runtime).
- Core map: no op added; sparse_sdpa keeps max_grid 11 x 10 (110 cores run its matmuls); the derive / glued ids
  programs are data movement only.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.3 --spec $BRINGUP_SPEC --check`.

## PM.1 (perf.1, 2026-12-03): mhc_post's FFN_FEED port cores past the matmul cap (FFN_FEED_PORTS)
- Expected saving (written before measuring), from the fork's own plan (device/mhc_post_stats_device_operation.cpp
  mhc_post_stats_plan, which already sizes B for 110 cores, not 106): attn_residual [160, 5120] a chip: B = 8, NB = 20,
  RT = 5 -> 100 units, already ONE unit a core on 100 cores with the ports inside (v2's 21 port-free column
  segments >= NB = 20: columns 0-9 hold the 20 segments either way, roots on column 10's spare cores either way). So
  beyond changes only where the 4 port cores sit ((10, 6..9) -> (11, 6..9)): expected device ~0 us a call (+-1-2 us of
  NoC distance for the landing writes / fabric sends), host 0. Packed 8192 [256, 5120]: RT = 8, 160 units, at most
  2 a core on 106 or 110 cores (54 -> 50 cores with 2): the slowest core's work unchanged, expected ~0. No B < 8 fits
  110 cores (B = 7: 115 units at 5120), so there is nothing to re-tune. Expected total: ~0 ms a chunk device and host.
  Kill criterion (brief): the op probe not faster -> report, no change.
- Op probe (tests/perf/test_mhc_post_probe.py, new MHCP_PORTS=both; MHCP_SITES=attn MHCP_FAST=v2 MHCP_T=160,256
  MHCP_CALLS=6; 8x4, FABRIC_2D_TORUS_XY, device profiler, slowest chip, median of 6): [160, 5120] grid 136.6 ->
  beyond 136.2 us (noise, as estimated); [256, 5120] (packed 8192) 239.0 -> 209.3 us (-29.7 us, -12 %). Every output
  bit-identical (X', stats, hc, y, feed). The estimate missed the 8192 case: the plan picks B = 6 there (cost
  2 x (6 + 4) < 2 x (8 + 4)), so 27 blocks x RT 8 = 216 units sized for 110 cores (<= 2 a core); with the ports inside
  only 106 cores are free, so 4 cores ran 3 units and the rows' roots waited on them (rd_rootwait median 37.8 -> 12.2
  us, c_root 22.5 -> 10.3 us). Beyond: 110 cores, at most 2 a core. Expected per chunk: 40 attn_residual calls x
  ~30 us = ~-1.2 ms device at 8192, ~0 at 5120; host 0 (one more bool in the hash).
  The device probe opened its own mesh through the safe runner (the profiler must be on at the open; not
  BATCH_SHARED), one open.
- Model A/B at 8192 needs the packed model (DECODER_SKIP=decode, 21 layers) because the saving is ~30 us on each of the
  executed layers' attn_residual calls and the owner decides on the packed chunk wall; one position (139264), the
  OV-114 cases 4x2k,4x1792s,8x1k, steady + resumed (OV-115), LADDER_SERVING=0, FFN_FEED_PORTS=grid then beyond.
- Change: fork option `feed_ports_beyond` (mhc_post_ttnn CHANGELOG 2026-12-03): ports at (grid.x, full.y - 1 - s)
  when the device grid has a column past max_grid, else in the grid as before; grid_ports = 0 so the v2 W segments and
  the non-v2 split see all of max_grid. Feed table / fabric channels / semaphores / landing all follow the `ports`
  vector: no kernel change; the MoE head's arrival contract is unchanged (the op still returns once feed_output is
  complete). Model: Setting FFN_FEED_PORTS (beyond default | grid), tt/ffn_feed.ports_beyond() (beyond and not in a
  gather-hide region, DS41-382: an op spanning both sub-devices fails there), tt/model.py _ffn_feed_kwargs passes
  `feed_ports_beyond`; tt/ffn_feed.prepare makes the 2 global semaphores over the whole compute grid (setting-
  independent, so both values share one load's addresses).
- Not done: listing FFN_FEED_PORTS in bringup/hooks.py batch_call_settings (outside this task's paths): a held model
  keeps the load's value (F269 reloads for the other), reported in results/PM.1_report.md.
- Core map (8x4, attn_residual, feed 2 links): ports 4 cores (11, 6..9), fabric reader + sender, no matmul; units
  inside 11 x 10: [160, 5120] 100 unit cores + 5 spare-core roots, [256, 5120] 110 unit cores (roots on unit cores).
  At most 110 cores run the stats matmul (rule 18).
- Rule 20: no per-chunk value touched; the new flag is an op attribute fixed per load / call kind (hashed once), the
  port placement is fixed per program; no host table.
- Model A/B 8192 (p139264, grid -> beyond): 4x2k steady 99.4 -> 98.4, resumed 99.4 -> 98.1 ms; 4x1792s 100.0 -> 98.9 /
  101.1 -> 100.1; 8x1k 104.7 -> 101.7 / 104.0 -> 101.8; attn_residual section 4x2k 5.87 -> 4.91 / 6.01 -> 5.10 ms
  (results/PM.1_report.md).
- Checks: test_mhc_post_ports_beyond (resident) 4/4 bit-identical; packed fast tier PASS (129.5 s with the model held;
  a first run with the model load inside the test's clock took 450 s > 330: the load, not the change); strict
  no-rebuild PASS (0 builds, 3 layouts); `measure --task PM.1` rc 0 (F285: only test_skip_positions under the runner).
- Re-run: op probe `MHCP_SITES=attn MHCP_FAST=v2 MHCP_PORTS=both MHCP_T=160,256 MHCP_CALLS=6 scripts/run_safe_pytest.sh
  --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_mhc_post_probe.py` (own open, profiler); bit-identity
  `resident submit --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_ports_beyond.py"`; gate
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate PM.1 --spec $BRINGUP_SPEC --check`.

## CC.1 (fix.2, 2026-12-03): no op but matmuls on the 110-core cap (OWNER 2026-12-03)
- Attempt 1 was interrupted with no change in the tree; this attempt started clean.
- Audit (tests/perf/test_core_audit.py, now BATCH_SHARED / BATCH_LAYERS executed): every row classified matmul
  (whole: every core runs a matmul phase; fused: matmul + other roles, only the matmul cores capped: MoE block, ring
  indexer score, mhc_post with the feed) or not, and capped by the grid argument the call passed (a sub_core_grids /
  max_grid / core_grid of max_worker_cores cores, or any grid inside a gather-hide region, counted apart); a call with
  no grid argument on exactly 110 cores also counts (a fork capping itself). Metrics cores_over_cap,
  cores_nonmatmul_capped, cores_nonmatmul_capped_outside_regions, cores_nonmatmul_in_regions,
  cores_unclassified_on_cap (+ CORES_TAG). CORES_AUDIT_REGIONS=report: region-only rows do not fail. Packed mode
  (PACKED=on, chunk 8192): one glued CORES_PACKED_CASE chunk (lanes4x2k default) at CORES_PACKED_POS (1024000, capped
  at the load's max_seq) through the serving runtime's held model, after its previous chunk.
- Audit bugs fixed on the way (DS41-465): the records' runtime_id is 16 bits (F262), so every stock op fell into
  "(no call)"; the ids are unwrapped from the first marker. Records give a core count only: three indexer
  conversions at 160x7040 ran on exactly 110 cores from their own split (1100 tiles, 10 a core) with the whole grid
  passed: not capped.
- Found (5120, before): topk_large_indices (indexer.py, both sites, mm_cores), mhc_pre_xing_pack engram mode
  (engram_add.py, max_grid). Code read (every max_grid / mm_cores / worker_grid / rope_grid / nonmm_on_mm_grid use in
  tt/*.py): also compressor.ckv_records' ckv_bfp4 (max_grid; not on the audited chunk). Everything else with max_grid
  is a matmul program (grouped_matmul, sparse_sdpa, the RoPE fork, the rms_norm fork, mhc_post with stats, the ring
  score's matmul cores, mm_configs' worker_grid, host_alloc's plan mirrors of rms_norm / mhc_post).
- Fix: top-k on sub_cores (12 x 10; the region grid inside a region), the engram pack on nonmm_grid, ckv_bfp4 on
  dm_grid. NONMM_MAX_CORES removed (only 0 was used; REMOVED.md), cores.nonmm_max_cores with it;
  tests/test_skip_hang_loop.py watches non-matmul programs against the chip's grid; tests/test_topk_resync.py's stock
  comparison on sub_cores. No new switch.
- DS41-427 / DS41-464: the same top-k site runs in a gather-hide region (11 x 10) on some chunks and outside (12 x 10)
  on others (runtime data): the held-process strict packed no-rebuild built 1 top-k program on lanes4x1600s. Fix:
  runtime.compile runs under indexer.warm_topk_grids (each top-k also builds its other grid: the 11 x 10 twin on the
  same input outside a region, the whole-grid twin on zeros of the in-region call's spec after the warm-up). Cold
  (--fresh) strict packed no-rebuild: 9 / 9 paths PASS, 0 builds, runtime.compile 91.9 s.
- Packed 8192 audit (lanes4x2k at 1024000, report mode): 0 non-matmul rows capped outside regions, 0 matmul rows over;
  8 non-matmul rows also run inside gather-hide regions on the 11 x 10 compute sub-device (ckv_bfp4_rows,
  unpack_fp8_rows, block_max_bf16, topk_large_indices, block_gather, block_keys, multiply, typecast): they are the
  regions' cover; a program runs on one sub-device, so none can use column 11 while the gathers run (DS41-382).
- Rule 20: no per-chunk value touched; the twins run in runtime.compile only.
- Core map after (rule 18): topk_large_indices 120 cores, rows split over cores, 0 matmul; mhc_pre_xing_pack engram
  mode 120 cores, SFPU sums, 0 matmul; ckv_bfp4 (ckv_records) the whole grid, 0 matmul. Inside a region all three
  keep the compute sub-device's 110.
- Bits / accuracy: cross_branch bt_cc1_5120 vs mb_cl1_5120 87 of 91 differ from layer_L01 (engram pack, then the
  top-k's ties from L02); determinism all 0, repeat mismatch 0, contract 0, outside history 0; ladder err_final_hidden
  0.1334 -> 0.1351 (limit 0.2422), L39 0.523 -> 0.768 (limit 1.533), window_kv_L20 0.126 -> 0.135 (limit 0.151).
  Device ms of the moved ops at 5120: top-k 0.5474 -> 0.5473 (4 calls) and 0.0501 -> 0.0499, engram pack 0.3359 ->
  0.3332 (2 calls): no speed change. Gate CC.1 --check PASS. results/CC.1_report.md.
- Re-run: audit `resident submit --cmd "BRINGUP_CHUNK=5120 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident
  BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode CORES_TAG=_cc1_5120 scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_core_audit.py"`; gate
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CC.1 --spec $BRINGUP_SPEC --check`.

## DS.1 (fix.1, 2026-12-03): ds41 op folder inventory and move plan (report only)

- What: results/DS.1_report.md. It has one row per custom op folder DS41 calls (20), the 9 native ops and the binding
  the branch added outside ttnn/ttnn/bringup, the Python-built programs, how `ttnn.bringup.ds41` registers, and a move
  plan in 8 batches (B0-B7). No code change, no device.
- Method: AST scan of every `ttnn.bringup.*` call in tt/ (kwargs and file:line); kwargs passed through dicts read by
  hand (mhc.py collapse_kwargs / feed_kwargs, norm.py `_fork`). Other users from a grep of `models/demos/*/tt`. Stock
  means origin/main d20579bf5ff (merge base d8954a394ca; the branch's own C++ = `git diff d8954a394ca HEAD`).
  Shipped = the settings.py defaults plus CC.1P's packed switches.
- Gotchas found: the spec has no `forks.namespace`; doc-string probes (DS41-466); the core audit's name classifier
  and package shadowing (DS41-467); `ckv_bfp4` / `bfp_round` still `generic_op` but off the shipped paths (P1.8);
  `grouped_matmul_ttnn/bank.py:32` imports moe_block_ttnn; `ckv_round_bfp4.hpp` is included from 3 places by root path.
- `bringup/results/fork_calls.json` is from 2026-11-18 (stale); B0 records it again before any cleaning.
- Untracked leftovers `ttnn/ttnn/bringup/{fabric_all_gather_ttnn,moe_grouped_topk}/` (only `__pycache__`), not touched.
- Rule 20: no per-chunk value touched (report only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.1 --spec $BRINGUP_SPEC --check`.
- Gate: `gate DS.1 --check` FAIL, not from this step's files. tree_import_errors = 0 (ok, 1658 modules), but the
  test's dead-MoE-reference check finds `"combine_rf"` in `tests/perf/test_core_audit.py:75` (added by CC.1
  910018dc83c), on this checkout and on model_bringup (DS41-468). The fix is a one-word test edit outside DS.1's paths.

## DS.2 (fix 1): ds41 folder B0 + B1 (topk_large_indices, update_padded_kv_cache, embedding, rotary_embedding_indexed)

- Full load check (owner rule, iteration time): the B0 capture needs the full model because it is the record of every
  layer's fork calls at the shipped settings (5120: test_cross_branch, 40 layers; packed 8192: test_packed_fast_tier);
  a piece would miss the per-layer-type calls (compress ratios, indexer layers, the packed sites). Run directly on the
  safe runner under devjob: the resident runner refuses a command with `-p` (core/batch.py FLAGS), and the capture is a
  pytest plugin.
- B0 capture, tree d952ddb31f3, before any change. The 5120 run (test_cross_branch, CROSS_REF_LABEL=bt_cc1_5120): 0 of
  91 entries differ, 191 distinct fork calls. The packed 8192 run (test_packed_fast_tier with CC.1P's switches): 1123
  calls; every isolation check 0, only the 330 s wall assert failed under the plugin (370 s). Merged into
  results/fork_calls.json, folded on integer scalars to 267 entries / 413 KB, because 2.1 MB fails the 500 KB hook
  (DS41-470).
- B1: four copies made with `fork_op.py --from ttnn/ttnn/bringup/<op> --model ds41 --task DS.2`; the first one created
  the ds41 namespace. What each copy lost, on the capture's evidence:
  - embedding: `runtime_rows` (its factory and 3 kernels) and the tilized-indices program (every call's ids are uint32
    ROW_MAJOR).
  - rotary_embedding_indexed: `row_major_output`, and the up_front_compile `__has_include` arm (no such header here).
    ROW_MAJOR_OUTPUT stays defined "0", because the reused llama compute kernel reads it with `#if`.
  - topk_large_indices and update_padded_kv_cache: nothing. 8192 uses topk's `valid_length_tensor`, and both upkv
    forms plus the input row window. upkv's rope / scales arms are woven through the kernels' compile-time arg
    positions: a later cleanup.
- Shared kernel header: ds41/common/kernels/ckv_round_bfp4.hpp, included by the rotary chain compute kernel. The
  unpack_fp8_rows / ckv_bfp4 includers stay on the legacy path until their batch.
- The legacy folders, their binds in bringup_nanobind.cpp and their INDEX.md entries are gone. The model and its tests
  call `ttnn.bringup.ds41.*` (/scratch/$USER/ds2/switch_model.sh: one sed over tt/ and tests/). fork_scope went from
  203 to 180 refusals: the 23 lines of these four ops.
- DS41-466 (doc probes): none of the six probes names one of these four ops, so nothing changed. DS41-468: "combine_rf"
  dropped from test_core_audit._MM_FUSED.
- Gotcha (DS41-471): tests/ttnn/unit_tests/operations/ds41_topk/test_profile_topk.py names the deleted legacy op at
  import, and its folder is outside DS.2's paths.
- Gotcha: perf/c12_idle_column.py matches the old names "bringup.rotary_embedding_indexed" / "bringup.topk_large_indices"
  against the November X.7 / X.8 profile records, so it was left as is. New profiles name the ops bringup.ds41.*.
- Tests:
  - The 4 DS41-shape resync tests on the resident runner: 4 passed.
  - The ds41 fork tests on the safe runner (one open; the resident runner shares only models/ tests): 25 passed on
    8x4, 109 skipped. The skips are the seed's 2x2 / 2x4 cases, which need exactly that device count.
- Rule 20: no per-chunk value changed. The same ops, options and runtime args, under new names.
- Re-run:
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.2 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.
- Gate `DS.2 --check` (one open, one load): 7 of 8 units PASS. cross_branch_mismatch_5120 0 of 91, repeat 0,
  determinism 0, contract 0, outside_history 0, ladder within noise. test_tree_imports: tree_import_errors 0, but
  dead_moe_refs_mb 1. On this checkout MB_REF is HEAD, which still has "combine_rf" until the commit (DS41-472).

## DS.3 (fix 1): ds41 folder B2-B5 (chunk_program, layer_send, gather_engine; the DS41 natives; rms_norm, mhc_pre, mhc_post; sparse_sdpa, ring indexer score, fabric_reduce_scatter)

- No full load was needed for the moves. The one full load was for the check: test_cross_branch at 5120 compares all
  40 layers against bt_cc1_5120. It ran twice on the resident runner, after B2 + B3 and after B4 + B5: 0 of 91 entries
  differ both times. Report: ledgers/galaxy_8x4-full/results/DS.3_report.md.
- Copies: `fork_op.py --from <legacy> --model ds41 --task DS.3` (B2, B4, B5), `fork_op.py ttnn/cpp/ttnn/operations/<op>
  --model ds41` (B3 natives). The B4 sources are Python packages, so fork_op refuses the op's own name: copied as
  `<op>_cp`, cleaned to C++ only, then renamed. Per-op notes:
  - The scripts that switched the model to the ds41 names (tt/, tests/, hooks): /scratch/$USER/ds3/{switch,switch3,switch45}.py.
  - Natives (DS41-473): fork_op leaves the API in `namespace ttnn` and leaves relative `operations::<op>::` names. Fixed
    by moving the API to `ttnn::bringup::ds41` and giving every bind_function the prefix "ttnn.bringup.ds41.". Without
    the fix, the fabric_reduce_scatter copy would have run the native's device op.
  - fork_op also nested the kernel namespace (`ckernel::sfpu::bringup::ds41`) of ckv_bfp4_rows' private header. That
    copy now uses ds41/common/kernels/ckv_round_bfp4.hpp, as unpack_fp8_rows and bfp_pack do.
  - mhc_pre: the copy has no `deepseek`, `clamp_min` or `clamp_max`; `deepseek = !coefficients_given`, as every DS41
    call (capture 74 / 74). tt/mhc.py drops `deepseek=True`.
  - fabric_reduce_scatter: no cache_descriptors / program_hash / prepared. tt/ccl.py calls
    `ttnn.bringup.ds41.fabric_reduce_scatter_prepare`, and its link count reads `mesh.dram_grid_size()` instead of
    fabric_all_gather_py._num_banks.
- DS41-466, the doc probes: all six are deleted. The values are now constants: index_keys `cv = whole`,
  owned_keys.on() True, packed_glued MAX_BUFS [8] / RANGES [True], packed_onecall LANE_KV / ONE_RING [True]. On the
  legacy ops the probes returned these same values (checked on the legacy docs this session).
- DS41-467: test_core_audit has no mhc_pre rule now. DS41-471: test_profile_topk moved to
  ds41/topk_large_indices/tests/perf and names the ds41 op.
- Gotcha (DS41-475): ckv_bfp4_ttnn, block_select_ttnn and the natives ckv_bfp4_rows / block_* stay. The legacy sdpa
  test test_sparse_sdpa_row_bfp4 loads ckv_bfp4_ttnn/tests/reference.py at import (tree_import_errors 1 without it),
  and the legacy indexer test_block_max_compute calls ttnn.bringup.block_max_bf16. F327 forbids editing those forks.
- Gotcha (DS41-474): a model test wrapper must load a fork test by path. `from ttnn.bringup.ds41.<op>.tests...` would
  turn the folder into the `<op>` attribute and hide the op.
- Gotcha (DS41-476): DS.2's fork_calls.json misses fabric_reduce_scatter / chunk_program / layer_send / gather_engine,
  whose Python names were `ttnn.<op>`. The ds41 bindings fix that for the next capture.
- Deleted test suites: the natives' pre-migration suites (their Python routes are gone; the golden suites moved), and
  the ds41_ckv_bfp4 probes.
- Rule 20: no per-chunk value changed. These are the same ops, options and runtime args under new names; the removed
  options were no-ops or never passed.
- Tests:
  - DS41-shape op tests, resident runner: 26 + 12 passed. test_indexer_resync's fork case and
    packed/test_ring_ranges_ops need the 8192 chunk (Sq 256, T 65536); they were not run at 5120.
  - fork_scope: 180 -> 15 refusals, all MoE (B6).
- Re-run:
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.3 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.
- Final gate DS.3 --check (after the last edit and the hooks): PASS. Determinism 0, cross-branch 0 of 91, tree imports 0.

## DS.4 (fix attempt 1): the ds41 op folder, B6 + B7 (MoE, rule-21 ports, close)

- MoE: `fork_op.py --from ttnn/ttnn/bringup/moe_block_ttnn --model ds41 --task DS.4 --name moe_block`. Legacy folder and
  bind deleted. Two hand fixes (DS41-477): sed `tt::tt_metal::bringup::ds41(::distributed::bringup::ds41)` back to
  `tt::tt_metal(::distributed)`, and drop the fake top-level `bind_flat_routed_expert` from namespace_nanobind.cpp.
  Python weight prep -> ds41/host/moe_weights.py (DS41-474). pinned_upload -> ds41/host/expert_upload.py plus the two
  limit bindings in the moe_block module. DS41 never fills bank_major's stager (the old log said "0.0 GiB staged"
  too).
- Python block: `git mv` to tt/moe_block/moe_block.py (calls ttnn.bringup.ds41.moe_block; no run-time swap) and
  tests/moe_block/. flat_gather + its test, Kimi's moe_block_ffn.py and test_moe_block_ffn_packing deleted.
  test_p17_moe_block_fork keeps a test-local `_fork_ops` (main's block on the fork).
- Ports (rule 21, hand port; the NC.5 / NC.3 ops were the template):
  - ckv_bfp4 / bfp_round: native ops in ds41/bfp_pack.
  - TailSend / ChipRows: layer_send kinds TAIL (6) and CHIP_ROWS (7); kernels moved verbatim to device/kernels.
  - The Python routes are kept only for tests/test_ds4_native_ports.py, in tests/ds4_python_routes.py.
- Gotcha DS41-478: the Python TailSend's generic_op route fails on a second (a, n) pattern. The parity test clears
  the program cache before each Python pattern.
- Gotcha DS41-479: the ttnn target's unity batches shifted. update_padded_kv_cache.hpp needed its own includes, and
  the bfp_pack nanobind file is built outside the batches.
- get_neighbor_eth_directions: ttnn.bringup.ds41.get_neighbor_eth_directions is in namespace_nanobind.cpp and
  tt/mesh_plan.py calls it. The core binding stays: ttnn/ttnn/__init__.py:170 is outside the paths, and glm53's legacy
  planner calls it (owner: report).
- fork_scope 0: the 9 left were test tools walking `ttnn.bringup` (fresh_common, glued_dynamic_probe, core_audit,
  gr1_region_map, pk82_seg_profile). They now walk ttnn.bringup.ds41; they had wrapped no DS41 op since DS.2 / DS.3.
- One line before any full load: needs the full model because the bit-identity bar is the 40-layer cross-branch
  record. Op parity ran mesh-only (no load).
- Results:
  - cross_branch 5120 (MoE move): 0 of 91.
  - cross_branch 8192: 0 of 91.
  - cross_branch 8192 decode: 0 of 140.
  - test_ds4_native_ports: 63 / 63 zero.
  - test_ds4_switch_parity (CKV_FORMAT=bfp4_rows, WINDOW_KV_FORMAT=bfp8_blocks, STATIC_TABLES=on,
    INDEX_K_SOURCE=private, one 5120 chunk): 84 ckv_bfp4 + 4 bfp_round calls, 0 of 91 entries differ Python vs native.
  - test_p17_moe_block_fork: PCC 0.9942, repeats identical.
  - test_moe_head_scatter_columns: as P1.3.
  - test_glued_ops: device PASS. Its CPU test_glued_region_lists_cpu fails at packed_glued.py:154 (GluedGeo, untouched).
- Not run: the model-level check of DECODER_SKIP=replay128 (TailSend: the tail model) and of PACKED_GLUED_DYNAMIC=off
  (ChipRows: the packed 8192 path). Op-level parity covers both at the model's shapes, on every chip.
- Rule 20 (per-chunk values): TailSend's a / n reach the device as a plan per (a, pieces), made once per pattern and
  cached (as before: a program per pattern); the buffer addresses are patched. ChipRows' table offset and byte count
  are per-call values (runtime args). ckv_bfp4's row0 and bfp_round's page0 are runtime args (before: frozen with
  compact). No new per-chunk value.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.4 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`;
  op parity: `scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_ds4_native_ports.py`
  (resident submit).

## NB.1 (perf): high_bw_all_gather on the gather-hide column sends / writes on NoC0 (HBAG_SEND_NOC), attempt 1

- Expected saving, written before any measurement:
  - By reading the code, the 8x1k chunks of the gate (51,200 and 1,024,000) run no high_bw_all_gather on the
    gather-hide sub-device. Chip-aligned packed chunks take owned sends (chunk_program, tt/owned_gather.sender) for
    histories, tails and keys, and the gather engine from 384k (DS41-480).
  - Expected: device 0 ms and host ~0 a chunk (one settings.get per hbag call, a few us), so the A/B should be flat.
  - If some region call does reach hbag (a non-owned source's tail via tails_gather): the column-11 gather ran 1.6-2.4x
    serial (DS41-286, DS41-337). The flip can save at most the exposed part of those gathers, ~0.1-0.5 ms a chunk, and
    nothing where the gather is hidden.
- The fork: `fork_op.py ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather --model ds41 --task NB.1` makes
  ttnn/ttnn/bringup/ds41/high_bw_all_gather.
  - Cleaned at the Python / C++ entry to DS41's arguments. Device op, factory and kernels are stock; the dropped
    arguments go in at their stock defaults.
  - Deleted the copied `ttnn::experimental` alias (DS41-338: it does not build).
  - Built clean: ./build_metal.sh, rc 0.
- Option `send_noc` (default 1 = stock), hashed:
  - 0 puts the sender and the local-copy writer on NoC0 (factory .noc at the former :941-943 / :956-958), the reader
    on NoC1, and places link workers by NoC0 hops (get_closest_worker_to_eth_core / get_worker_noc_hop_distance with
    the senders' NoC, former :595-607).
  - The reader moves too because two DM kernels of a core must not share a dedicated NoC. They would share its
    command buffers and its NIU ack counters, which every barrier reads. This is also the owner's "reads NOC0 / writes
    NOC1 is the slow pairing for a column".
- Model:
  - tt/ccl.hbag wraps every high_bw_all_gather call: ccl.all_gather plus 4 calls in tt/history_gather.
  - send_noc=0 only for calls with sub_core_grids (the gather-hide sub-device, column 11) and HBAG_SEND_NOC=noc0.
    Every other call keeps the stock NoCs.
  - HBAG_SEND_NOC (noc1 | noc0, default noc1 = today) is a Setting in tt/settings.py, read per call. It is in
    hooks.batch_call_settings and refreshed in batch_call_apply's snapshot, so both A/B sides share one load.
  - Diagnostic: ccl.HBAG_STATS {region, serial} counts calls since load. A loguru line "[NB.1] first
    high_bw_all_gather call of kind region|serial (send_noc n)" appears once per kind and NoC. If the A/B run's log
    has no "kind region" line, the switch reached no call.
- Rule 20 (per-chunk values): none added. send_noc is in the program hash, so each NoC value has one cached program.
  It is fixed per run, and flipping it in a held process builds the other program once, in the first (warm-up) chunk.
- Test added: tests/test_hbag_send_noc.py, mesh only, BATCH_SHARED.
  - Records over the whole mesh, a prefix of them (gathered_dim_size), and a bf16 SP-axis tail.
  - Each with send_noc 1 and 0, on the gather sub-device and on the full grid, byte for byte vs the host on every chip.
  - Then the per-call time on column 11 for both NoCs.
- NOT RUN, infrastructure:
  - The resident runner restarted after the C++ build and the safe runner refused to start it: "host memory too low;
    MemAvailable 238.3 GiB - expected load 200.2 GiB = 38.0 GiB left, reserve 40 GiB; unaccounted (driver leaks)
    90.0 GiB ... The fix is a REBOOT of the node".
  - A direct safe-runner run of the mesh-only test got the same refusal (the preflight takes the 200 GiB need).
  - Not run: the op test, the gate units, `orchestrator measure --task NB.1`. Nothing about the change was measured.
  - Needs a node reboot, then:
    `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py"`,
    then `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NB.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`
    and `python -m models.demos.common.bringup.orchestrator measure --task NB.1`.
- Not done (brief: no fork regression suites): the source-test baseline. tests/source.yaml lists the stock fabric
  suite without test_metadata_traced, for F.1 to record.

## PK.1 (fix role, investigation, OWNER 2026-12-03): 1x8k vs one 8192 request on the single path, op by op

- No model change. Probe: tests/perf/test_pk1_single_vs_packed.py (BATCH_SHARED, through the resident runner; one
  device open, one model load, three passes, ~18 min of device time in all). Report: results/PK.1_report.md. Raw
  json: /scratch/dnijemcevic/pk1/profile*.json (analysis scripts /scratch/dnijemcevic/pk1/an/).
- Full 21-layer load needed: the question is the whole chunk's per-layer ops at 51k / 1M histories (the gate shape);
  one load served every pass.
- Cases: single_priv (PL.3's single ladder loop over a private new_state), single_slot (runtime._run over slot 0, the
  serving entry without acks), 1x8k / 2x4k / 4x2k / 4x1792s / 8x1k (ladder harness chunks). Every call tagged with its
  layer (model.layer wrapped), so ops match by (layer, op) whatever the sections say.
- Findings:
  - Most of PL.3's gap is the single ladder's private state (DS41-481 / DS41-482): the served single path is +1.9..3.5
    ms device (unwritten history) and +5..10 ms wall over it.
  - Against the served single path, 1x8k is +0.7..2.5 ms device and -0.1..-4.1 ms wall. Two items:
    - MOE_HEAD_ORDER=free's extra TP all_to_all a layer: ~1 ms, every packing (DS41-483).
    - At >= 393216, whole-mesh history gathers without a gather engine (DS41-484).
  - PL.3's section labels: the one-segment path runs attention inside q_a's override; indexer_topk stays open over the
    next attention ops.
- K-83 applied: rt-summed device overstates chunks with gather-hide regions; walls are the judge. No device-profiler
  run (another device open).
- Gotchas:
  - `_env_list` returns the default for an empty value: use PK1_CPROF=none to skip the cProfile.
  - PK1_FILL at 1M with 8 slots takes ~125 s (1116 chunks at ~0.11 s).
  - With real 1M history every path's wall - device rose 5-9 ms with device flat; not traced to the model's Python
    (cProfile: ttnn dispatch and sync rose). Open.
- Per-chunk values touched (rule 20): none (no model code changed).
- Re-run: see the report's "Re-run" (PL.3's packed env + PK1_* vars, submitted to the resident runner).

## PF.0 (fix role, OWNER 2026-12-03, PK.1 fix 8): the single ladder measures the serving entry

- tests/test_skip_positions.py gained SKIP_ENTRY: served (default), private, or both.
  - served: runtime.prefill_chunk over slot 0 of the adapter's runtime. The slot is a real slot's capacity (deploy in
    whole chunks). The engine payload is made before the clock. No D2H ack.
  - private: today's private new_state(p + chunk). Its metrics carry a `_private` suffix.
  - both: served then private, in one load. It also records `skip_entry_diff`.
  - Test change only. Report: results/PF.0_report.md.
- DS41-481 is why the default changed. DS41-359 is why the private run now sets `model.state = state` itself and the
  served call puts model.state back.
- The runtime and the KV cache are built when SKIP_ENTRY needs served even with LADDER_SERVING=0. The cache has 1 slot
  then, and 1 + SPLIT_RUNS with the serving column. The private state is allocated only for the private entry, or for
  PB.9C's host split at SPLIT_POS.
- serving_extra_ms_p<p> is now measured over the first entry's steady wall: the D2H ack's cost under served.
- Gate check: PASS, 527 s, model loaded once. Served is +3..9 ms wall and +1.8..3.8 ms device over private, as PK.1
  found.
- Needs the full 21-layer load because the gate unit is the whole chunk at 51k / 1M. It ran once.
- Per-chunk values (rule 20): none changed. The test passes the chunk start, end and global_write_start to
  prefill_chunk as the engine does.
- Re-run: `gate PF.0 --check` (the spec above), or the gate env with SKIP_ENTRY=served|private|both.

## PF.2 (perf, OWNER 2026-12-03, PK.1 fix 6): sparse_sdpa over a slot's history buffer

- Expected (written late: after the op probe and the code change, before any model-level measurement of it): device -1.3..-2.3 ms a chunk at 51,200 on both
  serving paths (the brief's range; probe: -0.13 ms a call on layer 2 x 18 compressed layers ~ -2.3 ms), ~0 at 1M
  with real history (wide owner bands cover every bank already); host 0 (no op added on the default path).
- Iteration on a piece: the op probe (tests/perf/test_pf2_sdpa_capacity.py) captures ONE layer's sparse_sdpa inputs
  from a held-model chunk and times the op alone (seconds); the full gate measure only once at the end. "Needs the
  held 21-layer model because the inputs are the real slot / private tables and ids at 51,200."
- Finding (DS41-485, closes DS41-482's open cause): the buffer's capacity is not the cost, its owner stride is.
  Layer 2 at 51,200, the op alone, 20 calls: private 0.574 ms, slot 0.684-0.705, the private ids in a 524288-row
  buffer 0.574, the slot rows compacted to the private layout 0.571. Stride sweep (same rows and ids): 1024 0.575,
  2048 0.560, 4096 0.567, 8192 0.614, 16384 0.702, +8 0.720, +64 0.666, +256 0.557, +512 0.559, +1024 0.575,
  +2048 0.560. 32 owner bands of ~460 rows at a power-of-two stride alias onto the same DRAM banks; the reader, the
  top-k range and the buffer size play no part (the reader's work is index-driven: nothing scales with T).
- So the fix is in the gathered history's layout, not in sparse_sdpa (the brief: "if the cost is elsewhere, fix it
  there under the same switch"): SDPA_HIST_READ=history (default) puts owner q at q (R + 256); capacity = q R (today).
  - tt/history_gather.HistoryBuffer: a history buffer (owners > 1) is allocated once with owners x (R + 256) rows
    (+2.6 MiB a bfp4 buffer); `stride(buf)` gives R + OWNER_SKEW or R per SDPA_HIST_READ, read per call; every writer
    and reader takes it: the full / prefetch gathers (high_bw_all_gather output_rank_stride), the tails (the 4-D view
    has R + 256 rows an owner: slice_write as before on the default side; capacity: one strided page_copy), the owned
    sends and both gather engines (eng.piece / OwnedSend R = the stride; their record buffers keep R rows), and the
    table rows (gather() returns the stride: _topk_rows, packed lane strides).
  - Fork ds41/high_bw_all_gather: `output_rank_stride` (a ninth common geometry word, runtime, not hashed; one program
    for both strides). CHANGELOG / README / INDEX updated. Test: tests/test_hbag_rank_stride.py (mesh only).
  - Bits: the same rows and ids under either stride: attention bit-identical (the probe compares every layer's
    sparse_sdpa output, history vs capacity).
- Per-chunk values touched (rule 20): the owner stride is a per-buffer constant chosen per call from a setting (not a
  per-chunk value): the gather's stride is a common arg (runtime), the tail page_copy's offsets runtime args, the
  engines' R a table word; the index arithmetic's stride scalar as before. No allocation or program per history.
- Re-run the probe: the gate's packed env + `PF2_POS=51200,1024000 PF2_SIDES=history,capacity` (optional
  `PF2_STRIDES=...`) through the resident runner, scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf2_sdpa_capacity.py.
- Measured (PK.1 probe, one load, capacity then history; results/PF.2_report.md): sparse_sdpa -1.4..-3.6 ms a chunk
  and device -1.2..-4.4 ms in every case (single slot, 1x8k, 4x2k, 4x1792s, 8x1k), kind (steady, resumed) and
  position (51,200 / 262,144 / 1,024,000; the ladder's unwritten history); walls -0.5..-7 ms. Served slot path: every
  layer's sparse_sdpa output bit-identical between the sides.
- `measure --task PF.2 --part test` then `measure --task PF.2`: the change-on side's frozen walls, no_rebuild and
  skip_positions all rc 0, no failed check.
- Gotchas: tests/packed/packed_common.switch is a generator context manager (enter it once: build one per run);
  PK1_SIDES keys are setting names without the DS41_ prefix (the probe adds it); a probe hook that clones / reads back
  inside a gather-hide region (1M) is refused (sub-device manager loaded): skip those calls.

## PF.3 (perf, PK.1 fix 7): the single serving entry reads the chunk's ids back once

- Expected (written before the code change): host -1.5..-3 ms exposed a single chunk (PK.1 section 6: the 8 blocking
  `to_torch` per SP row of `adapter._host_ids` cost 2.0-3.7 ms before the engram job starts; enqueued back to back
  with one wait, as `packed_device.ids_from_input` under PACKED_HOST_FAST=on, they cost one round trip + 8 small
  copies). Device 0 (no op added or removed; the same reads). Packed path unchanged (it never calls `_host_ids`).
- The engine's prev window (`prev_token_ids`, serving_contract.md: PREFILL_TOKEN_WINDOW=3) is the 3 ids BEFORE the
  chunk, not the chunk's ids: the engram hash still needs the chunk's own ids, so the readback stays; only its form
  changes.
- Change: `tt/runners/adapter.py::_host_ids` under SINGLE_IDS_READBACK=once (default) enqueues column 0's SP row reads
  back to back (`ttnn.from_device(..., blocking=r == sp - 1)`), one wait; per_row = the old blocking to_torch loop.
  Setting in tt/settings.py; call-time (hooks.batch_call_settings + the batch_call_apply snapshot refresh, DS41-314).
- Iteration on a piece: the readback alone on the held model's runtime (tests/perf/test_pf3_ids_readback.py, no
  forward, no KV: seconds after the load). The PK.1 probe ran only single_slot for the walls.
- Measured: readback alone 1.70 -> 0.62 ms (51,200) / 1.53 -> 0.58 ms (1,024,000), ids identical. Serving-entry
  device times unchanged; walls within noise (results/PF.3_report.md). The saving is ~1 ms, not the brief's 1.5-3 ms:
  the first read still waits for the device's backlog. Only the 7 later round trips go.
- Per-chunk values touched (rule 20): none reaches the device differently. start / end feed only the host un-shuffle
  (server_rows(start), PAD tail), as before. No program, allocation or op changed.
- Gotcha (DS41-314): a probe that flips a call-time switch on the held model sets settings.snap[key] only. My first
  probe run called settings.refresh(); that was harmless only because the model had loaded in that same request's
  environment. The probe was fixed before the measure.
- `measure --task PF.3 --part test`: test_no_rebuild rc 0, test_skip_positions rc 0, no failed check.
- Re-run: see results/PF.3_report.md "Re-run".
- `measure --task PF.3` (final, after the last code edit): test_no_rebuild rc 0, test_skip_positions rc 0, no failed check.

## PF.4 (perf, PK.1 fix 4): a packed chunk's per-segment served writes and history packs in one call each

- Expected saving per chunk (written before measuring; perf_guide s3: launch count is the hard number, it shows in
  the wall only where the chunk is host-bound): PK.1 counts update_padded_kv_cache 8 a segment (32 on 4 x 2k, 64 on
  8 x 1k), ckv_bfp4_rows 6 a segment (24 / 48), per-segment slices ~3 a segment, plus the DeviceScalars picks (page
  copies) of each metadata-path write. Multi: update_padded_kv_cache_targets one call a cache role and layer (8 a
  chunk), ckv_bfp4_rows_targets one a group (6 a chunk), no slice, no pick. Launches -50 to -70 (4 x 2k) and
  -110 to -150 (8 x 1k) a chunk at ~25-50 us host each: host -1.5..-3 ms (4 x 2k), -3..-6 ms (8 x 1k); device
  -0.1..-0.3 ms (fewer program starts; the bytes are the same). Wall: only 8 x 1k (sync wait 7.8-10 ms of a 105 ms
  wall, host-bound spans), ~-1..-3 ms; 4 x 2k / 4 x 1792s small (device-bound). 1 x 8k: none (one segment).
- What changed:
  - ttnn.bringup.ds41.update_padded_kv_cache_targets (fork option targets): n windowed writes into one cache in ONE
    program; each target's slot / start / valid / input row offset are common runtime args (only n in the program
    key, rule 20a). Kernels loop the single-target body (define NUM_TARGETS). Distinct slots a call.
  - ttnn.bringup.ds41.ckv_bfp4_rows_targets (fork option targets): n packs (src, record table, rows) in ONE program;
    the targets' bands as one band list over the grid; addresses / rows per-run common args.
  - tt/compressor.TtServedRows._write_lanes_multi (PACKED_SEG_WRITES=multi, cr % 32 == 0, any ratio): one row gather
    and one encode a group as before, then one update_padded_kv_cache_targets per (served tensor, layer row, input):
    no per-segment slice (ratio 1's write_lanes sliced a segment) and no DeviceScalars picks (ratio > 1).
  - tt/history_gather._pack_targets: owned_prepare / owned_tails_prepare pack every segment of a group in one call
    (dyn("hist") path, every loc its own buffer, one slab / record spec; else per entry as before).
  - Setting PACKED_SEG_WRITES (multi default / per_segment), read per call (hooks.batch_call_settings, refreshed in
    batch_call_apply's snapshot like POS_DYNAMIC).
- Per-chunk values this touches (rule 20) and how they reach the device: each segment's slot, write start
  (max(start, gws), tokens or start / r), valid end (end or ceil32(end) / r) and its input row offset (j W / r):
  common runtime args of update_padded_kv_cache_targets (were 1-element DeviceScalars page copies or scalar args);
  each pack's source row (slot batch x rows + a), row count and record row, and the slab / record buffer addresses:
  common runtime args of ckv_bfp4_rows_targets (were the same values in one call each). No program key holds any of
  them (the op tests rerun a second value set of the same count: no program built); the target count is the
  segment count (a bounded set, as the glued path's other per-count programs). Nothing derived on the host beyond
  the integers the per-segment path already passed.
- Byte identity: models/demos/deepseek_v41_flash_d_p/tests/test_pf4_seg_writes.py (the two fork tests by path, the
  held mesh, 0 model loads): 5 passed (every chip byte-equal to the per-segment calls, deterministic).
- Core map (rule 18): no matmul in either op; update_padded_kv_cache_targets uses the single form's split on the
  max_grid rectangle (dm_grid, 11 x 10), ckv_bfp4_rows_targets every core of dm_grid.
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_pf4_seg_writes.py"`; the model's checks
  through `python -m models.demos.common.bringup.orchestrator measure --task PF.4 --part <stem>`.
- Gotcha: a C++ fork change makes the resident runner start a new process (one device open) and drop the held model.
- Rule 20 finding (DS41-487): the first ckv_bfp4_rows_targets keyed its program on the target count. test_no_rebuild
  then built 1 program on fresh chunks in 4x1600s / 6mix / 8mix (packs run in and out of gather-hide sub-device
  grids, so (count, grid) pairs exceed runtime.compile's warm-up). Fix: the count is a runtime value (32 arg slots,
  zeros past n, only the option's presence hashed); test_no_rebuild PASS in every layout. update_padded_kv_cache_
  targets keeps its count key: its input [1, 1, n W / r, w] is hashed anyway (the window path's per-count programs,
  warmed as before; the probe never flagged it).
- Measured (one load, tests/perf/test_pk1_single_vs_packed.py with PK1_SIDES=per:PACKED_SEG_WRITES=per_segment,
  PK1_CASES=4x2k,4x1792s,8x1k, PK1_POS=51200,262144,1024000, PK1_RUNS=2, PK1_WALLS=5; out /scratch/$USER/pf4/
  pk1_ab.json): launches -47..-49 (4 x 2k), -64..-66 (4 x 1792s), -108..-110 (8 x 1k) a chunk; changed ops' device
  -0.5..-0.7 / -0.6..-1.0 / -1.0..-1.7 ms (mostly the packs: one program spreads every segment's bands over the
  grid); host write_lanes 4.8 -> 3.4 ms (4 x 2k), 8.1 -> 4.9 ms (8 x 1k); walls lower in all 18 cells (-0.1..-3.0 ms).
  Report: results/PF.4_report.md. Accuracy: fast tier, deep sweep (484 segments), no_rebuild all PASS on the final code.

## PK.2 (investigation, OWNER 2026-12-03, PK.1 fix 5): exposure of the packed owned history / key sends at short histories

- Needs the held 21-layer model, because the sends, regions and plans exist only inside a real packed chunk. One load,
  three probe passes on the resident runner (0 extra device opens after the first; 0 program builds in every cell).
- Probe: tests/perf/test_pk2_send_exposure.py, using GE.1 / GZ.1's gather_hide stamps.
  - Each region gather is named by the sends it enqueued: owned_range -> hist:s, owned_tails_send -> tail:s,
    Keys._send -> keys:s, matched by device-operation ids.
  - Serial windows stamped around: Hide.flush, Hide.before_keys, Keys.finish, and their sends inside.
  - Region switch: a stamp before load_sub_device_manager and after the clear.
  - Optional call-time sides: PACKED_GATHER_HIDE=off.
  - Tables: tests/perf/pk2_tables.py.
- Gotcha (DS41-489): Split.region logs a gather's "ids" before its "after" stamp, so the stall measured around gather
  j's launch is the column still busy with gather j-1. Pass 1 charged it to j; pk2_tables remaps old json
  (meta.blame absent). The probe now writes meta.blame = "previous".
- Results (results/PK.2_report.md):
  - Exposed sends 0.53-0.60 / 0.80-1.00 / 1.08-1.82 ms at 51k / 131k / 262k, plus 0.24-0.49 ms of region switches.
    Equal for 2x4k..8x1k (one send a source for every segment).
  - Hide off: +1.4..+21 ms device.
  - The rt chunk_program delta (+1.0..+3.3) is K-83 booking.
  - Named: serial key tails 0.35-0.50 (source 2's send 0.20-0.28, DS41-491). hist:8 behind / before keys:2 in attn 1
    at 131k: 0.37-0.48 (DS41-490). place_joint over-fill at 262k: 0.64-1.35 (DS41-490).
  - Per-segment growth is mostly inherent decodes, layer_send fan-out, glue and host launches, not the owned sends.
- Ranked fixes in the report: snapshot fan-out (PK.1 #3); the 262k cover / latest-fit; the 131k tie-break / keys
  phase; source 2's key tail / tails-region send; the switches' host gaps; glued-path launches.
- Per-chunk values (rule 20): no model change. The probe reads only. The proposed fixes move existing native sends
  between regions of the same kinds (runtime args), with the plan made from the chunk header's segment starts as today.
- Re-run: see results/PK.2_report.md "Re-run" (raw json under /scratch/$USER/pk2/).

## MX.1 (perf, OWNER 2026-12-04, PK.1 fix 1): the free-order shared expert onto its owner rows without the TP all_to_all

- Expected saving (written before the code change). Today, per MoE layer on a packed chunk (PK.1 1x8k 51,200,
  slowest chip): se all_to_all 35 us (93 us on the worst chip), to_layout(y_own) 51 us, add 19 us. The change
  replaces all three with one moe_tail program (MOE_SHARED_OWNER_MOVE=fused: the se column blocks move to their owner
  chips while the workers tilize y_own, then the add). Expected: device -0.6..-1.2 ms a chunk (20 layers x 30-60 us),
  the same at every packing and history (the move is 1024 x 1280 bf16 a chip whatever the segments). Host: -40
  launches a chunk (2 fewer a layer), ~-1..-2 ms of dispatch on a host-bound span.
- Needs the full 21-layer model for the exposure probe (the move's exposure is only defined inside a real chunk);
  the op's own byte-equality test runs on the mesh alone (no model).
- Done: the move inside moe_tail (fork option MoEBlockConfig.shared_owner_tail, moe_tail's owner-rows tail; native
  C++). Adapter: tt/moe_block_v2_adapter._own_rows takes it when the block is free-order and MOE_SHARED_OWNER_MOVE=fused
  (`owner_move()`, `force_owner_move`). The free-order block always sets the option: it changes no other program, so
  one block serves both values. Setting MOE_SHARED_OWNER_MOVE (all_to_all default until accepted, the owner's words)
  is call-time (hooks batch_call_settings; batch_call_apply refreshes it in a frozen snapshot). runtime.compile runs
  the first glued layout again with the other value, so both paths' programs are built at warm-up.
- Why the tail and not the head or the combine: results/MX.1_report.md section 3. In short, the head's final sums sit on
  matmul cores without fabric, the same bytes would go through the RS ports, and the head would end later. The combine
  would hide the move, but it needs a new DRAM landing path and keeps to_layout + add.
- Gotchas:
  - DS41-149 hit again: with LEAN_PY the op must return the pinned "moe.out" object itself (`out = ob`). The op's new
    wrapper of the same buffer was freed by ccl.dealloc downstream ("Input Tensor is not allocated" in the next
    layer's moe_tail).
  - DS41-492: a timing-only skip side changes the MoE's own time through the data (routing), unwritten or zero alike.
    Use stamps and a same-values A/B.
  - The box is Blackhole: the landing buffer is read on NoC 1, the fabric routers' endpoint (the cross-port stale read
    the all-to-all factory's notes describe).
- Measured (results/MX.1_report.md): the all_to_all's exposure 0.71-0.73 ms a chunk in all 16 cells (stamps, two
  loads). Fused vs all_to_all: changed ops -0.6..-0.7 ms (median chip), chunk device -0.25..-2.56 ms (15 of 16 cells
  lower), -40 launches. Op test byte-equal at 8192 / 5120.
- Per-chunk values (rule 20): none. moe_tail's program depends on (mesh, chunk) only; no segment, position or slot
  reaches it; addresses patch on a hit; persistent words re-arm every call.
- Re-run: results/MX.1_report.md "Re-run".
- Accuracy with MOE_SHARED_OWNER_MOVE=fused (gate --check --unit with DS41_MOE_SHARED_OWNER_MOVE=fused in the
  environment; the request env carries it): determinism, chunk8192_reference, fast tier (26 segments, outputs 0) and
  deep sweep (484 segments, outputs 0, served 0) PASS. orchestrator measure --task MX.1: no_rebuild and the 4 walls
  rc 0.
  - Gotcha: the fast tier's first try after the C++ rebuild failed only its 330 s wall (356 s, compile 93.9 s on a
    cold JIT kernel cache; PF.4 had 375.8 s the same way). It passed at 136.4 s on the re-run.
- Default: MOE_SHARED_OWNER_MOVE=all_to_all, as the owner's task text says ("the default until accepted"). The
  orchestrator sets the value for both A/B sides. Accepting the change = flipping the Setting's default to fused.
- Gate: `DS41_MOE_SHARED_OWNER_MOVE=fused gate MX.1 --check` PASS (219 metrics ok; err_layer / err_final / top5 within
  their noise floors, no_rebuild 1, 0 builds after warm-up, determinism 0) on the final code.

## GP.2 (perf, OWNER-delegated, PK.2 fix 6): the glued path's per-segment calls PF.4 left, batched (PACKED_GLUE_BATCH)

- Census (no new device run: PK.2's recorded rt-profiled calls, /scratch/$USER/pk2/exposure.json and PF.4's
  /scratch/$USER/pf4/pk1_ab.json, steady and resumed 51,200; per-op launches 1x8k / 2x4k / 4x2k / 4x1792s / 8x1k):
  - unpack_fp8_rows 6 / 12 / 24 / 30 / 48: 3 index-key history prefetches (layer 1's engram wait) + 3 tail decodes
    (the indexer layers 2 / 8 / 14) a segment. Host 26-85 us a call (8x1k: 2.6 ms), device 1.14 vs 0.14 ms.
  - compressor encode groups (slice + to_layout + per_token_cast_to_fp8 + pack_fp8_rows + one more
    update_padded_kv_cache_targets each): 2x4k 0, 4x2k 1, 8x1k 4 extra groups. Cause: _glued_write caps a group at
    cast_core_limit // blocks (120 // 16 = 7 segments at layers 2 / 8 / 14, 120 // 32 = 3 at layer 20); the stock cast
    already loops several 32-row blocks a core (split_work_to_cores), so the cap only matters inside a gather-hide
    region (its sub-device); these writes run outside one.
  - Not per segment: the row masks (multiply, +27 a glued chunk, ONE a layer on that layer's rows: nothing to batch
    across layers), chunk_program (+12 a glued chunk, constant 2..8 segments), the id tables (one derive a chunk).
- Expected saving per chunk (perf_guide s3, launches are the hard number):
  - launches: 8x1k -42 (decodes) -20 (encode groups) = ~-60; 4x2k -18 -5 = ~-23; 4x1792s ~-29; 2x4k -6.
  - host: 8x1k -2.5..-4 ms, 4x2k -1..-1.5 ms; device: 8x1k -0.3..-0.7 ms (24 decodes in one program over the grid
    instead of 8-24 small programs; the bytes the same), 4x2k -0.1..-0.3.
  - wall: 8x1k -1..-3 ms (host-bound spans), 4x2k ~0..-1 (device-bound).
- Needs the full model only for the A/B and the gate units; the op's byte equality runs on the held mesh (0 loads).
- What changed (switch PACKED_GLUE_BATCH, multi default / per_segment = the old path; read per call: hooks
  batch_call_settings + batch_call_apply's snapshot refresh, as PF.4):
  - Fork option targets on ttnn.bringup.ds41.unpack_fp8_rows (`unpack_fp8_rows_targets`, native C++): n decodes (rows
    tensor of one spec, batch, range, bfp8 out buffer, out row) in ONE program on the whole grid with common values;
    the targets' bands one list over the grid (reader / writer define UNPACK_TARGETS, 32 common-arg slots, zeros past
    n). Key: grid, rows spec, the option's presence (not n, not the out shapes: interleaved outs, DS41-487).
  - tt/index_keys.batched(): `_decode` calls inside the block are collected and enqueued as one targets call a
    served-rows spec at the block's end (holds records set at once, nothing reads a buffer before). Used by
    packed_device.prefetch (the history prefetches: the region's step list keeps its length, the first step does
    every segment's decodes, the rest are no-ops, so Split.region places its gathers as before; GZ.1's per-source
    groups the same per source) and packed_glued._index / _index_dynamic (the tail decodes of every segment).
  - packed_glued._glued_write: outside a gather-hide region the served fp8 encode of every segment is ONE stock
    per_token_cast_to_fp8 (+ one to_layout, one pack_fp8_rows, one update_padded_kv_cache_targets a role) instead
    of groups of cast_core_limit // blocks segments (compressor.fp8_rows(loop_blocks=True) skips the block <= cores
    assert outside a region; inside one the groups stay).
  - Not changed, why: the row masks (one multiply a layer on that layer's rows, +27 a glued chunk whatever the
    segment count: no per-segment call to batch, and no chunk-level batching across layers); chunk_program /
    the id tables (+12 a glued chunk, constant 2..8 segments); layer_send (PK.1 fix 3, its own pick); the MoE.
- Per-chunk values this touches (rule 20) and how they reach the device: each segment's served rows address, slot
  batch x rows + row_lo, band count, lane buffer address and out tile row: common runtime args of
  unpack_fp8_rows_targets (were the same values as common args of one unpack_fp8_rows a segment). The encode's row
  count is n x W / r (the segment count, a bounded set warmed by runtime.compile's glued kinds, as the per-count
  encode groups were); no value enters a program key. No host table: the ranges come from each segment's start
  (index_keys._span), as before.
- Core map (rule 18): no matmul. unpack_fp8_rows_targets: every core of dm_grid() (12 x 10 outside a region, the
  region's 11 x 10 compute sub-device inside), reader / compute / writer per core. The one encode: the stock cast's
  split_work_to_cores over the whole 12 x 10 grid (several blocks on some cores) outside a region only.
- Byte checks (held mesh, 0 loads): tests/test_gp2_glue_batch.py 11 passed: unpack_fp8_rows_targets == single calls
  on every chip (two grids, three value sets / counts, an empty range, two targets into one buffer), no program
  built after the first a grid, deterministic; the one-cast encode == the grouped encodes at 8 x 512, 8 x 1024,
  4 x 2048 rows; the fork's own regression (test_unpack_fp8_rows.py, option off) unchanged.
- Accuracy (change on, gate --check --unit / orchestrator measure --part test): determinism PASS, chunk8192_reference
  PASS, deep sweep PASS (484 segments vs alone: outputs / served / acks / bystanders 0, max |diff| 0.0), no_rebuild
  PASS (0 builds after warm-up in every layout, on vs off max |diff| 0.0), walls 4x2k / 4x1792s / 8x1k rc 0. Fast
  tier: first try in a fresh process FAIL on its 330 s wall only (354.8 s, compile 95.5 s; isolation all 0), PASS on
  the held model at 133.1 s (DS41-488's case).
- Re-run: op checks `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd
  "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gp2_glue_batch.py"`;
  the A/B: results/GP.2_report.md "Re-run".
- Measured (one load, tests/perf/test_pk1_single_vs_packed.py, PK1_SIDES=per:PACKED_GLUE_BATCH=per_segment, 51,200 /
  262,144 / 1,024,000, steady + resumed; results/GP.2_report.md): launches 8x1k -69..-74, 4x1792s -30..-34, 4x2k
  -23..-26, 2x4k -6..-9 a chunk (8x1k decodes 48 -> 4, encode calls 18 -> 8); the changed calls' host -3.6..-6.0 ms
  (8x1k), median -1.6 / -1.1 (4x1792s / 4x2k); their device -0.75..-2.3 ms (8x1k); walls 8x1k median -1.1 ms
  (5 of 6 cells -1.0..-1.3), 4x2k ~0 (device-bound). The low end of the estimate: part of the removed host time was on
  spans where the device was busy.
- Gotcha: `orchestrator measure --part <stem>` only knows the A/B's runs (no_rebuild, walls); the accuracy units
  (determinism, chunk8192_reference, fast tier, deep sweep) go through `gate GP.2 --check --unit GP.2#<stem>`.
- Default: PACKED_GLUE_BATCH=multi (the brief: the change is the default; the orchestrator sets both sides).

## SN.1 (OWNER-delegated perf, PK.1 fix 3): the window snapshot fan-out once a layer for every segment

- Why it grows today (read from tt/snapshot_send.py and snap_*_multi.cpp, before any change): SnapshotSend.multi is
  already ONE program a layer, so the per-segment cost is the transport. Each (segment, block) of 32 rows crosses a
  worker relay tree (column first, then rows) one hop a block: a relay chip's home core waits for the whole block,
  then its port core re-reads it from the slab and sends it on, over link 0 of the direction only. On a chip-aligned
  packing every segment's last 128 rows sit in mesh column 3 (8 x 1k: chips (j, 3)), so the X ports of column 3 carry
  every segment's 4 blocks to their rows: 32 blocks in series on one link at 8 segments (~2 us a block, plus the
  tree's depth of 6 store-and-forward hops). 0.87 / 2.10 / 3.47 ms a chunk over 40 layers = ~22 / 53 / 87 us a layer.
- Change (PACKED_SNAPSHOT_SEND=once): a new layer_send kind SNAP_ONCE. Each block's owner sends its rows ONCE as a
  2D fabric multicast (the gather engine's F_MCAST shape, DS41-441: the N / S Y trunks with E / W teeth, the E / W
  half-rows) from 4 directions x every link of each direction (rows striped over the links), straight into every
  chip's slab rows. No relay: no wait-forward chain, no slab re-reads. Every chip's home core writes its zero / local
  / own blocks and counts arrived pages (one counter). One program for any segment count (io padded to MAX_SEGS by
  repetition, the count and the blocks as runtime values).
- Expected saving a chunk (40 layers; device): 1 segment ~22 -> ~8-10 us a layer (no store-and-forward depth,
  4 links), 8 segments ~87 -> ~20-30 us a layer (1 MB into a column-3 row over 4 links): 8x1k -2.0..-2.6 ms,
  4x2k / 4x1792s -1.0..-1.6 ms, 1x8k (the single path, same kind with one item) -0.4..-0.6 ms. Host: ~0 (one call a
  layer either way; a few us more Python a call for the padded values).
- Built (C++ kind + Python): ttnn/ttnn/bringup/ds41/layer_send kind SNAP_ONCE (8): device/kernels/snap_home_once.cpp
  (zero / local / own blocks ring -> slab, then wait for the expected pages on one global semaphore and take them back
  by an atomic add), snap_port_once.cpp (a port core a (neighbour, link): the blocks this chip owns, groups of k = 4
  rows striped g % L == link, each its direction's branch of a 2D multicast; reads of the next half overlap the
  sends), program_factory snapshot_once (the call's head [n, (ring, slab, page0, rows, codes) x M] as COMMON runtime
  args of both kernels: the first version had it per core and its host cost was +15..+50 us a call, 17 cores x 41
  args x 32 chips patched). tt/snapshot_send.py: once / once_ok / send_batch / force_snapshot_send / mode; __call__
  routes to once (one item) when on, so the single path and a trivial packed chunk take it too. tt/model.layer_packed
  calls send_batch. Setting PACKED_SNAPSHOT_SEND (once default, per_segment), call-time (hooks.batch_call_settings +
  batch_call_apply's snapshot refresh). runtime.compile warms the other value: every single kind and every glued
  layout again under force_snapshot_send(other) (fast tier compile 17.6 s held, 100 s in a new process).
- Decisions: the brief's "gather into one staging buffer, then one fan-out" was not built: multi is already one
  program a layer; the cost was transport (a relay tree, link 0, store-and-forward a hop, column 3 holding every
  owner). A single staging root would put all segments' bytes through one tree again. Each owner multicasting its
  own rows on 4 links removes the relay and spreads the bytes; one call, one program for any count, as asked.
  Line meshes (loudbox / quietbox FABRIC_2D): the extents run to the edges, the N / E side read from a unicast route
  to the next chip (DS41-224); only the 8x4 torus was run here.
- Core map (rule 18): home (0, 0) + port cores (1 + dir, link index), up to 4 x 4 = 16 + 1 cores a chip, data
  movement only, no matmul.
- Per-chunk values (rule 20): the segment count, each segment's slab batch row (page0 = (slot, layer) batch x 128),
  its 4 ring rows and 4 block codes (owner chip / zero / local), and the ring and slab addresses: common runtime args
  of the cached program, patched each call (override_runtime_arguments); io padded to MAX_SEGS by repetition, so no
  value enters the program key. No host table: the codes come from WindowRing.own as before.
- Gotcha: test_pk1_single_vs_packed keeps the calls of the median run only (runs[mid]); the other run's calls list is
  empty. Per-op sums must read runs[mid].
- Accuracy (final code, gate --check --unit / measure --part test): determinism, chunk8192_reference, deep sweep (484
  segments vs alone: outputs / served / acks / bystanders 0), runner_dsv4disag, no_rebuild (0 builds), walls 1x8k /
  4x2k / 4x1792s / 8x1k rc 0: PASS. Fast tier: in a new process FAIL on its 330 s wall only (358 s: load 150 s +
  compile 100 s in the timer, every isolation check 0; DS41-488), PASS on the held model (144.7 s).
- Op test: tests/test_sn1_snapshot_once.py (fork wrapper layer_send/tests/unit/test_snapshot_once.py): bytes == host
  == per_segment on all 32 chips, 1 / 2 / 4 / 8 segments, chip-aligned and random owners, 32-row / 2-row ND shards and
  interleaved; one program a geometry; repeat identical.
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_sn1_snapshot_once.py"`; the A/B:
  results/SN.1_report.md "Re-run".

## RS.1 (perf, OWNER 2026-12-04, PK.2 fix 5 + OV-121): region-switch host work (PACKED_REGION_PREP)

- Expected saving a chunk, written before measuring (perf_guide s2/s3). The early layers (0-2) are host-bound at these
  histories (KT.1: layer 2's tails region "computes" 1.3 ms for ~0.21 ms of device work), so the wall moves by the
  host work REMOVED from that span; host work only MOVED into begin_packed stays in the same host-bound prefix
  (DS41-442: host work before layer 0 lands on the wall). Hence:
  - owned-send geometry key cached (OV-121, `_geom_fast`): ~30-45 us x ~12 owned sends = host -0.3..-0.5 ms a chunk,
    of which the 4-6 sends in layers 0-2 (hist:2, hist:8 / keys:2, tail:2, key tail 2) are on the host-bound span:
    wall -0.15..-0.3 ms; device ~0 directly, the early switches' idle gaps -0.03..-0.05 ms each.
  - first region's plan + packs at begin_packed: host 0 (moved, not removed); device: attn 0's switch gap
    (0.08-0.12 ms) loses the plan + pack enqueue (~0.05-0.1 ms) only if the device has backlog at the switch; with the
    prefix host-bound I expect ~0 on the wall, a few tens of us on attn 0's stamped switch.
  - Net expectation: wall -0.1..-0.4 ms, device -0.0..-0.1 ms, inside the wall noise; judged by host breakdown,
    stamps and ABBA walls.
- Full model loaded once on the resident runner (needs the full 21-layer packed model because the switch gaps depend
  on the real host / device interleave of layers 0-20; a piece cannot show them).
- Built: `PACKED_REGION_PREP` (ahead default / inline), call-time (hooks.batch_call_settings + batch_call_apply).
  - tt/owned_gather.py: `_geom_fast`, a per-buffer geometry cache keyed by (id, buffer address), re-read when shape /
    dtype / layout differ, bounded at 512. Entries are checked by shape / dtype / layout (OV-121).
  - tt/gather_hide.py: `Hide.__init__` takes and packs the first attention region's items when ahead (short plan
    only, not long / engine); `attention` consumes them; `flush` sends any unconsumed ahead plan serially (a guard).
- Measured (results/RS.1_report.md, tests/perf/test_rs1_region_prep.py, 18 cells, ABBA):
  - geometry key host 0.43-0.78 -> 0.13-0.18 ms a chunk;
  - walls median -0.18 ms (14 / 18 lower), host -0.35, exposure -0.03;
  - attn 0's switch flat: DS41-495, the stamps bracket only the load / clear calls, so the moved plan / packs could
    not show there.
- Decisions:
  - No region merge or serial send. Serial owned sends cost 0.05-0.36 ms of device against a region's 0.010. Moving
    hist:2 into attn 1 recreates the 131k keys:2 stall (DS41-490), and GP.1's region-reuse plan was rejected.
  - Per DS41-442 the move into begin_packed was expected to be host-neutral, and it measured so (hide_init +0.17,
    the region path -0.17).
- Per-chunk values (rule 20): none new. The plan comes from the chunk header's segment starts (host, as before). The
  sends' ranges, map and addresses are OwnedSend's common value slots (runtime). The record buffers are the same held
  ("slot", k) buffers. No region (count, grid) pair changes, so 0 builds after warm-up in every probe cell.
- Gotchas:
  - A test module importing another test module must not `importlib.reload` it on the resident runner: "module ...
    not in sys.modules".
  - tt/snapshot_send.py has its own `_geom` with str(memory_config()) per item (SN.1's path; not changed here: another
    switch).
- OV-122: test_packed_fast_tier's budget is now wall - bench.compile_s (packed_fast_tier_serving_s); DS41-488 updated.
- Re-run: results/RS.1_report.md "Re-run" (~4 min on the held model); the accuracy side:
  `python -m models.demos.common.bringup.orchestrator measure --task RS.1 --part test`.

## GE.2 (perf, OWNER 2026-12-04): the single path's gather-engine host work (GATHER_ENGINE_HOST v1 / v2)

- Expected saving a chunk, written before the change (perf_guide s2/s3), from a v1 profile on the held model
  (tests/perf/test_ge2_host.py, served single entry, 1024000 steady, 8192 chunk): the engine's host calls are ~2.4 ms a
  chunk here, not PF.1's 5.5 (that was the packed 1x8k path): begin 0.59 (table 0.32, first pack 0.20), 7 regions
  1.50 (engine launch 0.118 a call: 32 per-chip programs; signal 0.043; sub-device load 0.026, clear 0.027), 3 drains
  0.33. The host finishes enqueueing ~39 ms before the device (cProfile: model.sync 39 ms), so only host work where the
  device waits lands on the wall: the layer-1 engram window (begin + the idle region, while the engram worker runs and
  contends for the GIL, DS41-442) and the first layers after it.
  - v2 cuts (Python, host only; the same pieces, slots, ready bits, launches and bytes): the table staged in place in
    one reused host buffer (no torch rows, no from_torch a chunk; the copy releases the GIL), the per-source piece words
    cached per plan and only h patched, begin's per-source lookups cached, region / drain Python trimmed.
  - Expected: host -0.4..-0.7 ms a chunk (of ~2.4); wall -0.2..-0.6 ms at 917k-1M, inside the wall noise (judged by
    host breakdown and ABBA walls); device 0. The launches themselves (engine 32 per-chip programs, ~80 % of the region
    cost) stay: cutting them needs the engine as one mesh program (kernel rework), not in this step.
- Needs the full 21-layer load: the question is where the engine's host calls fall against the device across layers
  0-20 at 917k-1M on the serving entry. One load on the resident runner served the profile, the sensitivity probe and
  the A/B (no extra device open).
- Built: `GATHER_ENGINE_HOST` (v2 default / v1), call-time (hooks.batch_call_settings + batch_call_apply, read per
  single chunk in SingleEngine.__init__).
  - tt/gather_engine.py: `Engine.write_table_staged`. One host buffer is shared by every chip's shard (from_host_shards
    of one tensor repeated; a uint32 numpy view over its dlpack bytes, made once). The chunk's pieces are written in
    place, every other row zeroed, then one copy_host_to_device_tensor (it copies into the CQ before returning).
  - tt/single_gather.py: `SingleEngine._phase_v2`, the same calls in the same order as `phase`, without per-call
    imports or the stamp log. TRACE runs take v1's `phase`, so the stamped probes are unchanged.
- Measured (results/GE.2_report.md, tests/perf/test_ge2_host.py):
  - 0 of 21 layers differ, table piece rows equal (chips 0 / 31), 0 builds.
  - Table 0.27-0.92 -> 0.14-0.19 ms. Engine host 2.5-4.4 -> 2.3-2.7 ms a chunk.
  - Walls median +0.26..+1.70 ms better, p90 much tighter. v2 lower in only 10-14 of 20 pairs: noise level.
- Decisions:
  - Not built: the engine as one mesh program, the only lever left on the engine's host time (DS41-496: 32 per-chip
    programs, 0.118 ms a launch, 10 launches a chunk; about -0.7 ms host). The sensitivity probe shows the wall
    ignores +1..1.4 ms of host in these spots at 1M. A <1 ms host-only win is the owner's call (skill rule), and it
    means fabric kernel rework with hang risk on the Galaxy.
  - The first pack stays before the first region. Moving it inside needs a dyn launch plus a ready_bits launch (+1
    launch) for no wall effect: the device idles at the engram wait anyway.
- Per-chunk values (rule 20): no new ones. The table's words are the same runtime data (buffers, h, slots) written
  through a different host path, in one host-to-device copy a chunk, as before. Both switch values use the same
  programs (0 builds after warm-up on both sides), so adapter.compile needs no extra warm-up.
- Gotchas: a dlpack view of a mesh host tensor's shard is uint8 bytes. View it as uint32 with numpy
  (`.numpy().view(np.uint32)`).
- Re-run: results/GE.2_report.md "Re-run"; the accuracy side:
  `python -m models.demos.common.bringup.orchestrator measure --task GE.2 --part test`.
- Gate: `measure --task GE.2 --part test` rc 0 (no_rebuild, skip_positions); `gate GE.2 --check` PASS (131 metrics).

## EG.1 (fix 1; investigation): the gather engine as one mesh program, and a survey of per-chip ds41 programs

- Needs the full model because host launch costs and walls are only real on the served path with every layer; one
  load on the resident runner (three tests `&&`-joined: the batch form; `--one-process` is refused by
  `resident submit`).
- New probe `tests/perf/test_eg1_survey.py`: wraps every `ttnn.bringup.ds41.*` / `moe_block.*` callable (perf_counter,
  per caller via sys._getframe, span from a model.layer wrapper). Timing only, nothing switched but the engine
  thresholds on side `eng`.
- Findings (results/EG.1_report.md):
  - The engine's 32 programs differ only in runtime-arg values (me, peer, fabric connection). Main's
    merge_per_device_program_descriptors via moe_block/common/chip_program.cpp merge_chip_workload makes it one
    program with no kernel change (DS41-497). DS41-225's chip-independent table gives the same host cost for ~2.5x
    the work.
  - Expected: region 115-184 -> ~40-60 us, drain 80-128 -> ~40-60 us. Packed >= 393k: -0.8..-1.6 ms host a chunk;
    single 1M: -0.6..-0.8.
  - A cheaper engine does not pay below 393216 / 917504 (DS41-498). Keep both thresholds.
  - Survey ranking (early host saving): owned sends > engine > glued derive > layer_send (largest total, 40 calls) >
    packed indexer lanes > embedding / glued rows (8 programs, a row each). fabric_reduce_scatter: 0 calls in these
    paths.
- Per-chunk values (rule 20): none touched (no model change).
- Re-run: results/EG.1_report.md "Re-run"; tables: /scratch/$USER/eg1/tables.py, savings.py.

## OP.1 (perf 1): gather_engine, chunk_program (OWNED_SEND, DERIVE) and layer_send as mesh programs (FABRIC_PROGRAMS)

- Expected saving a chunk (written before the code change; EG.1 report s2 / s4, DS41-497):
  - device: 0 (the same kernels, the same bytes, the same cores; only the host's dispatch changes).
  - host: -0.8..-1.7 ms in layers 0-2 of a packed chunk (owned sends 0.4-0.9, engine 0.4-0.7 at >= 393k, derive
    0.26-0.41, layer_send 0.15-0.38); -2.6..-4.2 ms host in total; single path at 1M -0.6..-0.9 ms (engine) plus
    layer_send's -0.9..-1.6 ms total (~0.2 early).
  - wall: only the early share shows (host-bound span layers 0-2, DS41-308): -0.5..-1.5 ms packed at short
    histories, ~0 at 1M single (host ~39 ms ahead, DS41-496).
- Needs the full model only for the final measure (walls are only real on the served path with every layer); the
  byte checks run op-level on the mesh (a fork unit test, no model load).
- What changed:
  - `ttnn/ttnn/bringup/ds41/common/mesh_program.hpp` (new, header-only; the MoE's moe_block/common untouched):
    `chip_rectangles` merges a kind's per-chip ProgramDescriptors with main's `merge_per_device_program_descriptors`
    into as few mesh rectangles as merge (whole mesh first, else greedy row-major). A rectangle merges only when every
    chip's patch slots (kernel, core, index, source) are equal and no slot lies in a per-device field (DS41-422's trap:
    a hit patches the program's own words only). `add_range_program` adds it with `apply_per_device_runtime_args`.
    Build statistics: `ttnn.bringup.ds41.mesh_program_stats()`.
  - gather_engine (ENGINE), chunk_program (OWNED_SEND, DERIVE), layer_send (every kind): option `mesh_program`
    (keyword, default False, in the program key). Kernels unchanged.
  - Switch FABRIC_PROGRAMS (mesh / per_chip; default mesh, the change: the brief's generic rule; ab.env pins
    per_chip for the old side), read per call through `tt/settings.fabric_mesh()` at: tt/gather_engine.Engine.region /
    drain, tt/owned_gather (owned send), tt/glued_derive, tt/window_send.fused, tt/snapshot_send.once,
    tt/packed_glued GluedSend. Call-time (hooks batch_call_settings / batch_call_apply).
- Programs on the 8x4 torus (op tests, stats): engine, owned send, derive, SNAP_ONCE one program a build; GLUED 5
  (chip 0 and chip 31 differ in the G_SEND / G_RECV defines: (0,0), (0..6,1..3), (1..7,0), (7,1..2), (7,3)).
- Byte checks: `tests/test_op1_mesh_programs.py` (mesh only, resident runner, 0 extra opens): the model's op tests
  (engine, owned send, derive, GLUED, SNAP_ONCE vs host and vs the per-segment kinds) pass with FABRIC_PROGRAMS=mesh,
  every chip; the forks' tests/unit/test_*mesh_program.py wrap the same. The derive test needs the walls env (it
  asserts PACKED_GLUED=on and takes the held model's indexers).
- Host (tests/perf/test_eg1_survey.py, sides pc / mesh, one load, 5 runs; /scratch/$USER/op1/survey.json): the
  merged ops' host a chunk 4.4-9.1 -> 1.8-4.9 ms (-2.5..-4.6), in pre + layers 0-2 -0.4..-2.0 ms. Walls (5 runs)
  -0.3..+1.4 ms better, within noise. Per op: results/OP.1_report.md.
- Accuracy (switch on): `measure --task OP.1 --part test` rc 0 (no_rebuild all pass, 0 builds; walls 1x8k / 4x2k /
  4x1792s / 8x1k; skip positions).
- Per-chunk values (rule 20): none new. The ops' per-call values stay runtime-arg patches on the program's own words
  (the same slots as before; per-device fields are build-time constants: chip index, peers, fabric connections).
  Each switch value is its own cached program (op key); the warm-up builds the run's value, 0 builds after warm-up
  (test_no_rebuild).
- Rule 18: no core change (data movement only, the same cores). Rule 21: native C++ only.
- Gotcha: fork tests under ttnn/ttnn/bringup cannot run on the resident runner (core/batch.shareable takes
  models/**/tests only); a models/ twin with BATCH_SHARED = True does.
- Re-run: byte tests `resident submit --cmd "<walls env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_op1_mesh_programs.py"`; host table `<walls env>
  EG1_CELLS=single|51200,single|1024000,4x2k|131072,4x2k|524288,8x1k|131072,8x1k|524288 EG1_SIDES=pc,mesh EG1_HOST=5
  EG1_OUT=/scratch/$USER/op1/survey.json ... tests/perf/test_eg1_survey.py`, then
  `python3 /scratch/$USER/op1/tables.py /scratch/$USER/op1/survey.json`.
- Gate: `measure --task OP.1 --part test` rc 0; `measure --task OP.1` rc 0 (reused); `gate OP.1 --check` PASS (255
  metrics, determinism 0). Report: results/OP.1_report.md.

## OP.2 (fix 1): is 1x8k slower with FABRIC_PROGRAMS=mesh? No; nothing changed

- Needs the full model (21 layers held) because the walls are only real on the served path; the device was opened once
  and the model loaded once, on the resident runner. 7 requests on the held model: 3-5 min of device time in total.
- New `tests/perf/test_op2_ab.py` (BATCH_SHARED):
  - The ladder's 1x8k chunk, as `ladder_common.packed_ladder`'s harness: GluedChunk of one segment, PACKED=on,
    PACKED_GLUED=on, slot 0, the real previous chunk untimed first.
  - The sides OP2_SIDES (A per_chip, B mesh), interleaved: ABBA, or OP2_ORDER=shuffle for a seeded random order.
  - Each timed run's wall and host enqueue.
  - OP2_PROF real-time-profiled chunks a side: every ttnn.bringup.ds41 call's host us, device us (slowest chip) and
    the device's idle gap before it.
- Result (results/OP.2_report.md):
  - 7 of 8 cells are noise (pooled 293/544 pairs mesh slower, p 0.08, +0.2 ms).
  - Resumed 262,144 leaned toward mesh in fixed-order ABBA (74/120). It did not hold with a shuffled order: 72/144
    pairs, +0.26 / -0.21 ms.
  - The 1x8k walls are bimodal (DS41-500).
  - Device ms and the merged kinds' device us a call are unchanged. Host is cut, as OP.1 found.
- Locating it: a temporary FABRIC_PROGRAMS_ONE_SEG switch (window / snapshot kept per-chip on one-segment calls) was
  measured and reverted. The brief says "if it is noise, change nothing".
- Gotcha: the ladder's 1x8k (PACKED=on, a lone segment) never runs the gather engine, even at 1,024,000:
  `single_gather.begin` is reached only from the PACKED=off single chunk (`model._sg_start`). The engine's 1M numbers
  are OP.1's survey `single|1024000` (GE2.Cell, PACKED=off).
- Per-chunk values (rule 20): none touched (no model change).
- Re-run: results/OP.2_report.md "Re-run"; pooling script /scratch/$USER/op2/pool.py.

## DT.1 (perf 1, OWNER 2026-12-04 serving rule): the gather engine's table derived on the device (GATHER_TABLE_SOURCE)

- Expected saving a chunk, written before the change (perf_guide s2/s3; GE.2 / EG.1 numbers):
  - Single path (>= 917504, table staged in place since GE.2): table 0.14-0.19 ms host -> one derive launch (one
    program for the mesh, one core: ~0.04 ms, the signal's cost) + the cached template's lookup: host -0.1..-0.2 ms.
  - Packed path (>= 393216, `Hide._e_init`: v1's torch rows + from_torch replicate, 0.27-0.92 ms, plus ~0.1-0.2 ms of
    piece words in Python): host -0.3..-0.8 ms. `_e_init` runs at the chunk's start (GluedCall), before layer 0,
    where the device waits for the host (DS41-442), so part of it can reach the wall.
  - Device: +~0.01 ms a chunk (one one-core program reads a 12 KB template + the 192 B header and writes the 8 KB table,
    instead of a host-to-device write of the same bytes). Below the thresholds nothing changes (no engine).
- Iteration plan (owner rule, smallest piece first): the derive's bytes on random plan shapes and headers need the mesh
  only (tests/test_gather_table_derive.py, 1.4 s on the resident runner's open mesh: 24 tables, 0 differ on 32 chips,
  0 builds after each kind's first launch). Needs the full 21-layer load once because the engine's tables only arise
  from real served chunks at >= 393216 (packed) / >= 917504 (single), and their host cost lands only on the served
  path: tests/perf/test_dt1_table.py (bytes vs the host table on every chip, ABBA host times, builds) in one load.
- Built: `GATHER_TABLE_SOURCE` (device default / host), call-time (hooks.batch_call_settings + batch_call_apply).
  - ttnn.bringup.ds41.gather_engine kind 2 DERIVE (kernel ds41/gather_engine/device/kernels/engine_derive.cpp): one
    core a chip (the signal core (0, 0), outside every region), one program for the mesh. io [table, template,
    (header)], values [header byte offset, start]. It copies the template's rows, rewrites each derived entry's
    [lo, hi) from its segment's actual_start (header word 2 + 4 seg) or the start value, clears empty entries,
    recomputes [a, b). Program key: plan hash + io page sizes (header page fixed per load); nothing per chunk.
  - tt/gather_engine.py: `Engine.dpiece` (the static key of a piece, no words built), `Engine.template` (one device
    template a plan shape, LRU of TEMPLATES_MAX = 64, built by `piece` with placeholder ranges + a descriptor page a
    piece), `write_table_derived`, `CHECK` (diagnostic: read back every chip, compare with the host pieces).
  - Single path (tt/single_gather.SingleEngine): entry H = [0, (start // chunk) (stripe // ratio)), start = launch
    value (the single path has no device header; its other per-chunk values are runtime args too, POS_DYNAMIC).
  - Packed path (tt/gather_hide.Hide._e_init): K = [0, ((start // geo.chunk) (geo.w // ratio) >> 5) band),
    H = [0, (start // chunk) M), T = [(start // chunk) M, ceil((start + chunk) / chunk) M), each entry's start the
    header segment `lane` (OwnedGroup.lanes, new; keys.segs[e].lane). Header = tt/glued_derive.Derive.hdr; without one
    (non-dynamic packed) the host table as before.
- Decisions:
  - What stays on the host: which pieces exist (max(h) > 0, max(top) > 0), the region launch estimates
    (GATHER_ENGINE_SKIP=est), the key finish's predicted rows (e_kpred) and the tails' (h, local rows): they decide
    which programs the host enqueues (a device-side decision would need a program per chunk or device-side dispatch).
    These are a few ints a source from the descriptor the host holds, no table.
  - GH.1's plan below GATHER_ENGINE_MIN_HIST (host-launched owned-send pieces) is unchanged: its pieces are separate
    launches whose count and order are the op sequence; their row ranges are already runtime args of each launch.
  - The template key is the pieces' static inputs (buffer addresses, R, axis, page, dest maps, ready bits, slots,
    quantum, flags): any new buffer or layout makes a new template (a host write, no program build).
- Per-chunk values (rule 20) this change touches: each entry's row range (from the header's actual_start on the device;
  single: the start as a runtime arg of the DERIVE launch); the header's byte offset (runtime arg, fixed per load);
  piece count / tag (host scalars as before, launch values of the engine). No program key holds any of them; a new
  layout costs a template write (no build).
- Gotchas: the resident runner restarts itself on a C++ build or a new kernel source (no manual restart needed);
  `ChunkDescriptor.packed` 4x2k cells in PK2.Cell are fixed-lane descriptors (use GluedChunk cases: 8x1k, 4x1792s).
- Re-run: op bytes `resident submit --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_gather_table_derive.py"`; model bytes + host A/B `resident submit
  --cmd "<gate env> DS41_PACKED=off scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_dt1_table.py"` (DT1_CELLS, DT1_RUNS; /scratch/$USER/dt1/table.json).
- Measured (tests/perf/test_dt1_table.py, 6 ABBA pairs a cell, medians, host -> device): bytes equal on all 32 chips
  in 5 of 5 cells, 0 builds. Table ms: single 1M 0.149 -> 0.049, single 917k 0.153 -> 0.051, 8x1k 524k 0.282 -> 0.066,
  4x1792s 1M 0.279 -> 0.068, 8x1k 393k 0.278 -> 0.069. Engine init (table + plan + first pack): single 0.38-0.42 ->
  0.20, packed 0.76-0.83 -> 0.36-0.43. Walls within noise (single 1M 113.3 -> 110.7, 917k 115.0 -> 112.7, packed
  +-0.5 / +2.9 (one 124 ms outlier) ms).
- Gate: `measure --task DT.1 --part test` rc 0 (no_rebuild, walls 1x8k / 4x2k / 8x1k, skip_positions); `measure --task
  DT.1` rc 0 (reused); `gate DT.1 --check` PASS (163 metrics, determinism 0). Fork regression (test_gather_engine_op,
  test_single_gather_op): 2 passed. Report: results/DT.1_report.md.

## EA.1 (perf 1, OWNER 2026-12-04): the gather engine at every history (GATHER_ENGINE_ALWAYS)

- Expected a chunk, written before the change (perf_guide s2; EG.1 report s3 measured the engine forced on below the
  thresholds before OP.1 / DT.1; OP.1 then cut the engine's launch 0.45-0.9 ms host a chunk and the owned sends
  GH.1 uses by a similar share; DT.1 cut the table 0.1-0.4 ms):
  - device: -0.3..-1.1 ms at 131k-524k (EG.1: the engine leaves 0.6-0.9 ms exposed where GH.1 leaves 0.8-1.9);
    ~0 at 51,200 (little history to hide).
  - host: +0.5..+1.5 ms net a chunk (EG.1's +1.3..+2 net of the owned sends, minus OP.1's / DT.1's engine-only
    share; GH.1's owned sends got OP.1's cut too).
  - wall: single 262k ~+0.5, 524k ~0, 51k ~-0.3 (host-bound span, DS41-442); packed -0.5..+0.7 ms. Inside the owner's
    +-0.5 ms band in most cells; the risk cells are the shortest histories (51,200) where the engine's regions and
    host calls have the least to hide.
- Needs the full 21-layer load once: walls are only real on the served path with every layer (DS41-496 / -498), and
  the engine's short-history plans only arise from real chunks. Iteration on pieces: none needed (no kernel change;
  a host decision per chunk only).
- Built: `GATHER_ENGINE_ALWAYS` (on default / off), call-time (hooks.batch_call_settings + batch_call_apply).
  - `tt/gather_engine.always()`; `gather_engine.use(hist)` = on() and (always or hist >= GATHER_ENGINE_MIN_HIST).
  - `tt/single_gather.use(start, chunk)` = on, chunk >= SINGLE_GATHER_MIN_CHUNK, and (always or start >=
    SINGLE_GATHER_ENGINE_MIN_HIST). SINGLE_GATHER_MIN_CHUNK is a chunk-size rule, not a history threshold, so it stays
    (GS.1: the engine lost at 5120). begin() still skips a chunk with no history (start < chunk).
  - No warm-up change: runners/adapter.compile already builds both paths (single: force("all") and force(False);
    packed: every engine-taken warm layout again with force(False)). test_no_rebuild and the A/B: 0 builds.
- New `tests/perf/test_ea1_ab.py` (BATCH_SHARED):
  - Packed cells use the walls ladder's chunk; single cells use the serving entry (test_ge2_host.Cell, PACKED=off).
  - Per cell and kind: EA1_N rounds in a seeded random side order, the real previous chunk untimed first.
  - Per-layer output digests of the same chunk on both sides; EA1_PROF rt-profiled chunks a side; a build count.
  - `seq` in the json keeps every timed run's (side, wall, host, the engine's host breakdown).
- Measured (results/EA.1_report.md; /scratch/dnijemcevic/ea1/ab.json, recheck.json):
  - Bytes identical in 24 of 24 cells (0/21 layers differ), 0 builds, engine on 20/20 on-side chunks.
  - Walls within +-0.5 ms except single 262,144 resumed: +1.01 / +0.96 ms (20 and 40 rounds; host +1.7, device
    -0.2). 8x1k 131,072 is mixed (steady +0.74 in run 1, resumed +0.59 / +0.91 paired in the recheck).
  - Device time: single 524k -0.7 / -1.1 ms; elsewhere within the profiler's noise (K-83).
- Decision: the owner's rule fails in that cell, so the thresholds and the short-history plan code stay. Nothing was
  deleted. The switch ships on, per the brief; the owner decides. Deletion scope if the owner keeps it is in the report:
  the serial prefetch must stay for 5120 loads, boxes with no gather column and bf16 history.
- Gotcha: host stalls of +20-35 ms hit single chunks at random, on both sides. A 2-round smoke run read +6.8 ms
  for the engine; 20-40 shuffled rounds and medians are the minimum.
- Per-chunk values (rule 20): none new. The switch is a host decision on runtime data: the chunk header's / the
  request's start, as before with the thresholds. Both paths' programs are built at warm-up.
- Re-run: results/EA.1_report.md "Re-run". Accuracy with the switch on: `measure --task EA.1 --part test` rc 0
  (no_rebuild, walls 4x2k / 4x1792s / 8x1k, skip_positions).
- **Gate: FAIL** (`gate EA.1 --check`). test_determinism (max abs diff 0), test_chunk8192_reference, no_rebuild,
  walls and skip_positions pass. **test_packed_fast_tier fails with the switch on:**
  - `FAIL packed_fast_output_mismatches: 12 (need == 0)`, `packed_fast_served_mismatches: 120 (need == 0)`,
    `packed_fast_output_max_abs_diff: 8.97 (need == 0)`, `packed_fast_program_builds_after_warmup: 1 (need == 0)`.
    The test asserts "slot isolation broken" before recording; the numbers are its ISOLATION line.
  - Where: chunk 2 = G[0,2048) (history 0), A[8192,10240) (history 8192), D[1536,2560) (history 1536). With the
    switch on, the engine takes this chunk (largest history 8192); with it off, GH.1's plan does.
  - A's outputs differ from A alone at layers [2, 3, 14, 19], the KV-source layers' readers. Its served window_kv /
    snapshot differ from layer 3 on. Chunks 3-4 (A again) carry the wrong KV.
  - The build is `bringup.ds41.unpack_fp8_rows` at index_keys.py:189 `_decode`, first call at this site. Warm-up
    (runners/adapter.compile) does not run the engine path at these mixed short histories.
  - The uniform-history A/B cells (51k-524k, every segment at the same history) were byte-identical. The bug needs
    segments with different, short histories in one engine chunk.
  - Not localized: the brief says stop on an accuracy failure. Next check (one fast-tier run, ~3 min held):
    GATHER_TABLE_SOURCE=host with the switch on separates DT.1's device derive from the engine plan itself. Candidate
    (code reading only): the per-segment ranges are derived as (start // chunk) x rows. A segment whose history is
    not a whole number of chunks (D at 1536) or is 0 (G) is where host plan and engine table can disagree
    (gather_hide._e_init, tt/gather_engine DERIVE).
  - Per the brief, the switch stays default on (the owner decides). GATHER_ENGINE_ALWAYS=off is today's path and passes.

## FIX.50 (overseer, OWNER 2026-12-05): slot isolation with the gather engine on (EA.1's failure)

- Reproducer: EA.1's change applied (pending/ea1_always_on.patch + tests/perf/test_ea1_ab.py), test_packed_fast_tier's
  chunks with GATHER_ENGINE_ALWAYS=on at their short histories (OV-124: no long histories built). One load on the
  resident runner; a temporary diagnostic test re-ran the packed world per variant (kept at
  /scratch/dnijemcevic/fix50_diag_test.py, not in the tree).
- Located (DS41-504): only chunk 2 fails (G@0 lane 0, A@8192 lane 1, D@1536 lane 2); A's outputs from layer 2.
  - The device-derived table equals the host-built one on all 32 chips in every chunk (gather_engine.CHECK): not DT.1.
  - Per piece: Keys.finish sending every key row itself -> 0 mismatches; owned history + tails sent serially -> 4;
    no region skip -> 4; no lookahead -> 4. The index-key pieces K(s).
  - After K(2)'s drain, A's chips 8-15 hold wrong rows [0, 512) for all 8 owners, the home core's own copy included.
    K(2) was walked in region ('attn', 1), after the decode region was joined (progress 0 -> 1 there): not a race.
  - The table's source for A's entry: the key buffer of key_layer 2 (lane 0). The decode wrote (2, "lane", 1).
- Root cause: TtDS41Model.begin_packed built PackedChunk, whose __init__ builds GluedCall -> gather_hide.Hide ->
  _e_init (the engine table, each segment's key buffer resolved through ik.key_layer) BEFORE pk.bind() rebinds lanes
  >= 1. GH.1's plan resolves the buffers at send time (after the bind), so it was right. EA.1's A/B missed it: every
  packed cell's segments carry the same text.
- Shipped path: exposed (yes, by the code). The same _e_init runs whenever the engine takes a packed chunk
  (GATHER_ENGINE_ALWAYS=off: longest segment >= GATHER_ENGINE_MIN_HIST 393216). Every lane >= 1 segment with a key
  history (start >= 8192) got lane 0's keys for [0, c wr): the wrong top-k, and another request's keys (leakage).
  No 393k history built (OV-124); the engine's table code does not depend on the history length.
- Fix (tt/packed_device.py): PackedChunk.__init__ binds the lanes before GluedCall
  (bind(owned=history_gather.owned_on()), GluedCall's own PB.HG switch). bind is once a chunk (begin_packed's call is
  then a no-op) and is undone if GluedCall raises.
- Second fix, the EA.1 build (`unpack_fp8_rows` first call at index_keys._decode): KEYS_EARLY batches the decodes per
  source. A source with one segment's decode (one long request beside fresh ones) flushed it as the single-target op
  inside the region: a program the warm-up never built (the shipped path too, for such a chunk).
  `index_keys.batched(multi=True)` in that path keeps unpack_fp8_rows_targets, whose key has no target count, so it
  hits the program the warm-up built for the region. Same bytes (each row decodes on its own).
- Measured (diagnostic, engine forced on, fast tier chunks 0-4): 0 output / 0 served mismatches; A's drained keys equal
  the senders' buffers on every owner; 0 builds after warm-up in a fresh process.
- Permanent tests (run by the packed gates' units with --run-all, next to the default run):
  test_packed_fast_tier.py::test_packed_fast_tier_engine and test_packed_deep_sweep.py::test_packed_deep_sweep_engine
  (GATHER_ENGINE_ALWAYS=on through packed_common.switch; the same == 0 checks, builds == 0, engine chunks > 0).
- GATHER_ENGINE_ALWAYS ships default off (the brief; always-on is re-measured as its own pick).
- Per-chunk values (rule 20): none new. The bind is host metadata (which lane buffer a cache reads) set before the
  chunk's first program, as before but earlier. The engine template key holds the lane buffers' addresses: a new lane
  rotation is a new template (a device tensor written once, DS41-501), not a program. The decode count is a runtime
  value of the warmed targets program.
- Re-run: `gate FIX.50 --check` (the fast tier / deep sweep units run both tests). Report:
  ledgers/galaxy_8x4-full/results/FIX_engine_isolation_report.md.
- Gate: `gate FIX.50 --check` **PASS** (determinism 0, chunk8192 reference, no_rebuild, walls 1x8k / 4x2k / 8x1k,
  skip_positions all ok). Isolation (outputs / served / acks / bystanders, max |diff|, builds after warm-up):
  - packed_fast (default) 0 / 0 / 0 / 0, 0.0, 0 (26 segments).
  - packed_fast_engine (engine forced on) 0 / 0 / 0 / 0, 0.0, 0 (26 segments).
  - packed_deep (default) 0 / 0 / 0 / 0, 0.0, 0 (484 segments, 1051 s).
  - packed_deep_engine (engine forced on) 0 / 0 / 0 / 0, 0.0, 0 (484 segments, 1045 s).

## WD.1 (overseer 2026-12-05): where a chunk's time goes (investigation, no model change)

- Report: ledgers/galaxy_8x4-full/results/WD.1_report.md. Probe tests/perf/test_wd1_chunk_time.py (20 cells: 4x2k,
  8x1k, 4x1792s, 1x8k, single x 131072 / 1024000 x steady / resumed, one load, ~15 min), tables
  tests/perf/wd1_tables.py, mesh-only clock / sync probe tests/perf/test_wd1_sync_probe.py. Raw:
  /scratch/dnijemcevic/wd1/wd1.json.gz, clock_ghz.json.
- Needs the full model because the host / device interplay of all 21 layers is the question; the iteration loop ran
  on 1-2 cells (smoke runs, seconds after the load), the full matrix once.
- Ladder device ms = Σ rt program spans per chip, slowest chip (ladder_common._device); rt never holds two programs of
  a queue open, so union == sum (measured).
- 131k split (packed): prologue 2.6-3.4 + L0 1.3-2.4 + L1 0.4-1.0 + L2 0.9-3.2 (host-bound) + layers 3-20 gaps 1.2-2.8
  + clock deficit 1.6-3.0 (DS41-505) + sync 0.17. Host leads by 2-43 ms from L3 on (DS41-507).
- 1M: the ladder's exposed host is K-83 booking (DS41-506); use the stamps.
- Gotchas: (1) the rt profiler with calls=True doubles the wall (212 vs 92 ms) and the light rt run stalls too, so
  idle comes from clean stamped runs, busy from rt. (2) The stamp clock is AICLK: per-chip rates differ 1.5-3 % under
  load, idle rates equal (DS41-505). (3) In the resident runner a test helper module may be gone from sys.modules:
  use importlib.import_module, not importlib.reload, for a module imported inside the test.
- Picks ranked in the report section 3 (pipelined prologue under the previous chunk 5-8 ms; ring indexer score head
  reduction on the FPU -1.6 / up to -11 at 1M; Galaxy matmul re-sweep; attn_index native op; mhc_post; RoPE chain
  fusion; mesh_partition; prologue Python; compressor fusion; sparse_sdpa row reuse).
- Per-chunk values (rule 20): no model code changed; the probes only stamp and time.
- Re-run: see the report's "Re-run" block.

## IS.1 (perf, WD.1 pick 2): the ring indexer score's head reduction on the FPU (INDEXER_HEAD_REDUCE)

- Expected saving (written before the change): the score's work unit on 8x4 is one 32 x 32 tile (Q_CHUNK 32 by
  DS41-117, K_CHUNK 32): per output tile 128 tile matmuls (32 heads x 4 dim tiles) + 32 relu(q.k) tiles packed to L1 as
  FP32 (4 KB each, fp32 DEST) + 32 fp32 unpacks + 32 bcast-col ELWMULs (FPU eltwise, not SFPU) + an eltwise<->matmul
  reconfig. ~19.5k cycles a tile measured (1.09 ms / ~75 tiles a core) vs ~4.1k of HiFi2 matmul: the fp32 pack /
  unpack of the 32 intermediate tiles is the largest item. Change: relu(q.k) packed as bf16 (the official model.py
  holds the index-score tile in bf16: reference/ds41_ref.py:1002, so this is the reference's own width, rule 7) and
  the 32-head weighted sum as a second matmul, sum_h diag(w_h) @ relu(q_h k^T) (K = 32 heads, the reader writes the
  diagonal gate tiles once per q group): no eltwise mode, half the intermediate bytes. Expect -25..-40 % of the
  score: device -1.0..-1.6 ms a chunk at 131k, -6..-9 ms at 1M (3 calls); host 0 (same launches, same args).
- Bytes: NOT identical (bf16 intermediate, another accumulation order): scores move within bf16 noise; the top-k
  overlap and the gate's accuracy limits decide. Deterministic (fixed order).
- Built: fork option `head_reduce_fpu` (ttnn.bringup.ds41.ring_indexer_score; define INDEXER_SCORE_FPU_HEAD_REDUCE):
  cb_qk bf16; the reader's gate expansion writes diag(w[:, h]) tiles; the compute's gate phase is matmul_block(cb_w,
  cb_qk, transpose 0, ct = cols, kt = heads), heads accumulated in DEST, both the per-column (KC 1) and head-major
  (KC > 1) paths; set_matmul_mode reconfigures unconditionally in this mode (cb_qk shares bf16 with the mask: a
  guarded reconfig could skip a real change after the untilize). Hashed. Setting INDEXER_HEAD_REDUCE (fpu default,
  sfpu = before), call-time (hooks batch_call_settings / batch_call_apply), read per call by tt/indexer.head_reduce_fpu
  at the three call sites (TtIndexer.scores, packed_glued lanes ring, packed_glued ranges / keys_gathered score).
- Core map: unchanged. Both matmuls run on the score cores (inside max_grid, 11 x 10 = 110 on the Galaxy); the
  all-gather workers stay in column 11 (ccl_beyond_grid); the reader / writer roles are the same cores' data movers.
- Needs the full model? No: the op-level probe (tests/perf/test_is1_score_probe.py) runs on the held model's
  indexer objects with random data at the model's shapes (seconds a run; the load once in the resident runner).
- Measured (probe, ms a call; DS41-508 has the table): sfpu k32 -> fpu k32: single 131k 1.12-1.15 -> 1.24-1.28,
  ranges 1.49-1.53 -> 1.55-1.58, owned 1.21 -> 1.26-1.31; 1M single 8.81 -> 10.80-10.83, ranges 10.24-10.56 ->
  11.67-11.72, owned 8.81-8.84 -> 10.51-10.54. The expected saving (-1.0..-1.6 ms a chunk at 131k, -6..-9 at 1M) did
  not come: +0.3..+0.5 ms a chunk at 131k, +3.4..+6 ms at 1M (3 calls). Why: the old gate multiply was already on the
  FPU (bcast-col eltwise MAC, not SFPU); the head sum has no dense matmul form (the token is a batch index of both
  operands), so the matmul runs 32 tile matmuls a score tile with 31/32 zero MACs; the bf16 pack saves little.
- Accuracy (probe, vs the CPU score of the device's rounded inputs): rel 4.5-4.7e-3 (sfpu 4.7-4.8e-3; one bf16
  rounding 1.7e-3); top-512 overlap 0.989-0.993 (sfpu 0.991-0.994, the bf16-rounded reference 0.990-0.994).
  Deterministic. The fork check (tests/unit/test_head_reduce_fpu.py, run on the 8x4 through the probe's
  test_is1_fork_check): 192 cases within 4 x one bf16 rounding (worst 3.08 x).
- Side finding: K-13's "k_chunk > 32 ignores fidelity in the gate multiply" is out of date (the blackhole
  _llk_math_bcast_cols_reuse_custom_ walks the fidelity phases; the probe's k128 scores equal k32's). k_chunk 64-128
  saves 0.1-0.25 ms a call in the packed forms at 131k but costs +1.4..+1.8 ms at 1M (both modes): not taken here.
- Bytes: not identical (stated up front): bf16 relu(q.k) and the matmul accumulation; |fpu - sfpu| rel 2.7e-3.
- Per-chunk values (rule 20): none new. head_reduce_fpu is a hashed op attribute fixed by a setting (not a chunk
  value); starts, kv_lens and ranges stay runtime args as before.
- Switch kept: INDEXER_HEAD_REDUCE=sfpu is the path before, both programs in one load (call-time).
- Re-run: probe `IS1_KCHUNKS=32,64,128 IS1_CHECK_K=128 <walls env> scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_is1_score_probe.py` through the resident runner;
  `orchestrator measure --task IS.1`; `gate IS.1 --check`.
- Lanes form (lane_rows, the PACKED_GLUED_DYNAMIC=off glued path): fpu vs sfpu rel 2.7e-3, deterministic; 131k
  1.42 -> 1.40, 1M 10.53 -> 11.51 ms a call.
- Gate (`gate IS.1 --check`, after the code edits): every metric ok (determinism 0, chunk8192 reference err / top5,
  no_rebuild 0 builds, walls 1x8k / 4x2k / 4x1792s / 8x1k, skip positions; fast tier and deep sweep rc 0), FAIL only on
  the F339 isolation reach: (1) tt/packed_glued.py GluedCall._index line 951 (the lanes-ring call of the
  PACKED_GLUED_DYNAMIC=off path; the isolation units run DYNAMIC=on) is not reached; (2) the fork-folder test file I
  had added (moved into tests/perf/test_is1_score_probe.py::test_is1_fork_check: test code, outside the reach roots).
  (1) is not hidden: the switch must switch every call site; an isolation test forcing the lanes ring (e.g.
  packed_glued.RANGES[0] = False, as FIX.50's *_engine tests force their path) belongs in a frozen isolation file or
  the owner waives the item (spec tests.isolation_waivers). Neither is this step's to edit.
- Attempt 2 (overseer OV-126): stopped at op level, as the overseer asked. The FPU head sum is slower at every shape
  (131k +0.03..+0.16 ms a call; 1M +1.0..+2.0; lanes -0.02 / +0.98). No device run, no gate, no A/B in this attempt.
  Report: ledgers/galaxy_8x4-full/results/IS.1_report.md (numbers, why it is slower, what bounds the op). Fixed the
  DS41-508 entry (Found:, detail heading). The code stays behind INDEXER_HEAD_REDUCE (fpu default, sfpu = before)
  for the owner's decision.

## MP.1 (perf, WD.1 pick 5): mhc_post to its DRAM floor. Stopped at the probe (no gain, OV-125)

### Before the probe
- Expected saving, written before any change: WD.1's -2..-3.5 ms a chunk (attn 210 / ffn 140 us a call against a
  64 us floor). OV-125 asked to first probe what bounds each call and to stop below ~1 ms realistic.
- Bytes: no change was built, so nothing changed.
- Full load: not needed. An op-level probe at the model's shape answers the question; no model load.

### Probe (op level, 4 fresh opens through the safe runner)
- Why the safe runner: the device profiler must be on at the open, which the resident runner cannot do.
- Tests: tests/perf/test_mhc_post_probe.py and the new tests/perf/test_mp1_mhc_post_probe.py.
- Shape: [256, 5120] bf16 a chip, fast + v2, ports beyond the cap.
- ffn call: 156.1 us. attn call: 210.3 us.
- Units' phase: 2 units on every core. The DRAM read order follows the NoC grid row: row 11's first unit lands in
  ~10 us, row 2's in ~75 us. All reads land by ~92 us, then the last unit's mix (~23 us). Units end 78 .. 131 us.
- Root chain after the units: ~24 us.
- attn only: the feed's sends end ~55 us after the last y write (DS41-355).
- Not the bound: the fp32 stats (c_mm 3.5 us a unit), the core grid, the writer.
- New entry: DS41-509; detail in known_issues_detail.md.

### Diagnostics tried (temporary fork env knobs, reverted with `git checkout`, rebuilt)

| variant | ffn (us) | attn (us) |
|---|---|---|
| base | 156.1 | 210.3 |
| reads on NoC 1 | 173.9 | 238.4 |
| columns in flight by row (5 / 3 / 1) | 156.5 | 210.8 |
| uniform windows 1 / 3 / 6 | lost | lost |

The uniform windows gave bit-identical outputs, but the profiler readback aborted at the close: several env
variants with clear_program_cache in one process. Run one env variant a process.

### Decision
- Reachable: ~15-20 us a call (a faster mix, a shorter root chain) x 40 calls = ~0.6-0.8 ms a chunk, below the
  1 ms bar.
- Probe record: verdict no_gain.
- Report: results/MP.1_report.md (with the next levers: feed sends, a row-aware plan).
- No model code, no setting, no fork change left in the tree. The new probe test stays.
- Per-chunk values (rule 20): none touched.
- Core map: unchanged.

### Re-run
```
MHCP_SITES=ffn,attn MHCP_FAST=v2 MHCP_PORTS=beyond MHCP_T=256 MHCP_CALLS=4 scripts/run_safe_pytest.sh --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_mhc_post_probe.py
```
Row table: `scripts/run_safe_pytest.sh --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_mp1_mhc_post_probe.py`.

## AS.1 perf (attempt 1): attention matmuls re-swept on the Galaxy up to 110 matmul cores (ATTN_MM_SWEEP)

- perf_guide read. Expected saving per chunk, written before any device run: device -0.3..-0.8 ms (wq_b -15..-25 us a
  call x 20 from the bank path on 110 instead of 88 cores, columns a core 12 -> 10; wo_a -0..-10 us x 20; wo_b and q_a
  ~0: DS41-191 / DS41-306 / PB.MM256 already swept their stock configs on the 11 x 10 grid, and their 80-88 cores come
  from Mt = 8 / Nt = 160 / 56 tile geometry, not from a missed config); host 0 (configs and layouts are fixed at load).
  Below the brief's -1.5..-2.5 ms: FIX.42's stub numbers say wq_b's no-weight floor is 0.77x of the stock call, so
  "53-70 % of the DRAM floor" does not mean that 30-47 % can be won back with configs.
- Why 80-88 cores today: the bank layouts (gmm_bank.plan) put one grid row (row / rect, <= 11 wide) or one 2-row band
  (<= 10 a bank on the 11-wide grid) under each of the 8 DRAM banks, so 8 x 11 = 88 is the most they can use; rows
  8-9 of the 11 x 10 matmul grid stay idle. New: plan(fill=True) hands those free rows to the banks as extra one-row
  clusters (own rectangle, own x sender), up to MAX_WORKER_CORES (110). A bank's columns are spread over all its
  cores; the K order (block_w) and tiles stay the same, so outputs should stay bit-identical.
- Probe first (F340): tests/perf/test_as1_attn_mm_probe.py (mesh only, no model): shipped vs fill (wq_b, wo_a) and
  >88-core stock configs (wo_b, q_a) at 256 / 160 rows; rt device us, queued wall a call, diff vs shipped, repeat.
- Loads: none ("needs no model: an op probe on the resident runner's held mesh, fixed-seed bfp8 tensors of the real
  shapes"). 1 device open (the runner was down), 0 model loads, 1 probe run of 2 min.
- Probe (8x4, rt slowest chip, min of 2 x 20 calls; queued wall over 50 calls; us; every candidate repeat 0, and
  diff vs shipped 0, i.e. bit-identical):

  | site, rows | shipped dev / wall | best candidate (dev) | dev x |
  |---|---|---|---|
  | wq_b 256 | 203.5 / 220.9 (bank rect 11, 88 cores) | fill_rect bw4 d3 wi2 203.4 (110 cores; wall 224.1) | 1.00 |
  | wq_b 160 | 152.8 / 161.9 (bank row 11) | fill_rect bw4 d4 wi1 175.1 | 1.15 |
  | wo_a 256 | 130.3 / 143.7 (bank band 10, 80 cores) | fill_row d2 wi1 185.1 | 1.42 |
  | wo_a 160 | 111.2 / 119.1 | fill_rect d4 wi2 148.4 | 1.34 |
  | wo_b 256 | 156.9 / 175.7 (1D, 80 cores) | minimal M1 K8 N8 226.9 (110 cores) | 1.45 |
  | wo_b 160 | 137.2 / 150.7 | minimal M1 K8 N8 227.0 | 1.65 |
  | q_a 256 | 50.2 / 91.4 (2D 10x8) | 2d 7x8 pn8 63.7 | 1.27 |
  | q_a 160 | 44.3 / 89.6 (1D) | 2d 7x5 pn8 62.1 | 1.40 |

  q_a's queued walls (~86-91 us for a 44-75 us op) are host dispatch on 32 chips, so device time decides there. The
  probe's 2D wo_b rows were refused (my out subblock 1x5 > 4 DEST tiles at fp32); P.81 measured wo_b's 2D variants
  slower before (0.168 vs 0.142 ms), so I did not re-run them.
- Verdict no_gain (results/probes/AS.1.json): 110 cores add clusters whose senders each read all of x, and far
  clusters read across the chip; 80-88 cores is the optimum of these layouts (DS41-510; DS41-405 / DS41-191 /
  DS41-306 hold). No ATTN_MM_SWEEP Setting was added and no model code changed (nothing to switch on). No model-level
  cells were run: no candidate is faster at op level, so the on side would equal the off side. No accuracy run and no
  gate --check (F340: no_gain stops the pick).
- Tree: ttnn/ttnn/bringup/ds41/host/gmm_bank.py plan(fill=True) (default False; the orchestrator reverts it),
  the grouped_matmul CHANGELOG entry, the probe test (it runs without `fill` too: _fill_plan).
- Per-chunk values (rule 20): none touched; a bank layout is a load-time constant of the rows a chip.
- Core map (rule 18) of the probed layouts: fill = 110 cores, all matmul (8 bank rows x 11 + 22 cores of rows 8-9);
  shipped 88 (wq_b) / 80 (wo_a, wo_b, q_a).
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_as1_attn_mm_probe.py"` (~2 min;
  AS1_SITES / AS1_ROWS narrow it).

## AS.1 perf (attempt 2): no_gain re-recorded, no new device run

- Attempt 1 was refused only for `ledgers/galaxy_8x4-full/pending/hp1.py` and `mp2.py`. Those are ledger patches the
  overseer queued at 09:53 (HP.1 / MP.2 tasks, "apply when no orchestrator runs"), not written by the agent.
  Attempt 2 did not touch them. They were gone from the tree by the end of attempt 2 (removed outside this agent; no command of this attempt deletes files).
- Code is unchanged since attempt 1's probe run: HEAD is 8e75b6c0420, and gmm_bank.py was last edited at 09:47, before
  the run. Rule 22 / F31 say not to run it twice, so attempt 1's op numbers (table above) were re-recorded as
  results/probes/AS.1.json with verdict no_gain (attempt 2). Loads: none. Device runs: none.
- Bandwidth check, the bfp8 weight bytes against the measured call times: wo_b 44.6 MB in 157 us (~284 GB/s), wo_a
  35.7 MB in 130 us, and wq_b at 160 rows 44.6 MB in 153 us are already at the chip's DRAM peak. Only wq_b at 256 rows
  (203.5 us) has ~40 us a call of headroom, about 0.8 ms a chunk, and 110 cores did not close it (fill 203.4 us).
  Anything beyond configs (LoFi, a grid-wide x multicast for the bank path, DS41-405) is outside this pick's
  "configs only" scope.
- Per-chunk values (rule 20): none touched. No ATTN_MM_SWEEP Setting was added, since nothing gained.

## HS.2 perf (attempt 1): the chunk's ids readback off the main thread (IDS_READ_ASYNC)

- perf_guide read (section 3: host work off the critical path). Bytes: meant to stay identical (the same ids, tails,
  history and engram rows; only when the host waits for the ids moves).
- Expected saving per chunk (written before the first device run): device 0. Host critical path: the ids read's
  round trip on an idle device, ~0.6 ms (DS41-486: 0.58-0.62 ms after PF.3), on a ladder-style chunk (sync before
  the entry): layer 0 should start ~0.5 ms earlier on the device clock and the wall drop ~0.3-0.6 ms if layer 1's
  engram job (now started at the read's completion instead of after it plus the setup) still hides behind layer 0.
  Back to back (the engine's case, no sync between chunks): the read waits for the previous chunk's device tail, so
  the whole prologue before layer 0's launches (DS41-507: 2.6-3.4 ms packed) can hide under it: up to ~1-3 ms a chunk
  where the chunk's start is host-bound. 1M: smaller (host leads the device there, DS41-496).
- Note: the expectation above was written after the code edits but before any device run.
- Loads: "needs the full model because the owner's probe is the full-model wall (layers 0-20)". One device open and one
  model load (the runner had a 40-layer model from HS.1; request 20261205-140143). Three requests on that load: a smoke
  run (2 cells, 1 round), the off/on probe (16 cells x 10 rounds, 22 min), and the off/on/main probe (5 cells, 10 min).
- Change: IDS_READ_ASYNC (on / off / main), tt/ids_read.PendingIds (non-blocking reads of column 0 + a host event on
  CQ 0, `get()` waits on the event and un-shuffles once, thread-safe). Uses: adapter._run (_pending_ids) and
  prefill_packed (packed_device.pending_ids_from_input). Model: _ids_prep (the worker's first job: wait,
  note_history), _single_job / _glued_job (tails made on the worker). note_tokens is split into note_history and
  note_tail. main = resolved on the main thread after the setup, before the engram jobs are built.
  embed() resolves a PendingIds when no device ids are given.
- Quick accuracy: 0 of 21 layers differ off/on (and off/main) in every cell, back-to-back stress 0 bad, 0 builds.
- Probe: no_gain (results/probes/HS.2.json, results/HS.2_report.md). on: L0 starts 0.9-1.3 ms earlier (stamps), but
  the first engram wait is +2.3..+4.7 ms. Sync walls: 131072 -0.2..-2.7 ms, 1M packed +0.65..+0.98, single 1M
  -1.7/-2.9. Median -1.40 ms. main: median -0.07 ms. DS41-511 (GIL hand-offs on the worker; inferred).
- Per-chunk values (rule 20): ids, start, end, segment rows are read on the host as before; no new device data, 0 builds.
- Core map: unchanged. MoE untouched. Stopped after the probe (OV-127): no gate --check, no measure.
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<the gate's walls env>
  HS2_SIDES=off,on,main HS2_N=10 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs2_ids_async_probe.py"` (~22 min for 16 cells x 2 sides).

## HS.3 perf (attempt 1): ids read async, the engram chain in one GIL-free C++ job (IDS_READ_ASYNC)

- perf_guide read (section 3: host work off the critical path; the GIL trap). DS41-511 decides the design: HS.2's
  worker took the GIL back for each Python step (event wait, to_torch, un-shuffle, tails), so its first job started
  2.3-4.7 ms late. Here no Python thread runs between the read's completion and the staged rows.
- Bytes: meant to stay identical (the same ids, history, tails and engram rows; only when and where they are made).
- Expected saving per chunk (written before the first device run): device 0. Host: layer 0's launches start ~1 ms
  earlier (HS.2 measured 0.9-1.3 ms on the stamps), and layer 1's rows are ready no later than today (the chain starts
  at the read's completion instead of after the setup + a GIL hand-off). Sync wall: -0.5..-1.2 ms where the chunk start
  is host-bound (131072, single and packed), ~0..-0.5 ms at 1M (the device leads there, DS41-496 / DS41-507).
- Loads: "needs the full model (layers 0-20 under DECODER_SKIP=decode) because the owner's binding probe for this
  pick is the full-model 10-round wall with device-clock stamps"; one load serves the smoke (quick bytes check) and
  the probe. The ttnn binding change (events.cpp) needs a fresh runner process (its .so changed).
- Change (IDS_READ_ASYNC on / off, call-time, default on):
  - The ttnn hook `ttnn._ttnn.events.mesh_event_wait_handle` (events.cpp, built with ./build_metal.sh, rc 0) gives
    event_synchronize as a C function pointer.
  - tt/ids_read.PendingIds: non-blocking reads of column 0, a mesh event, the buffers' addresses, the un-shuffle map
    (single: server_rows; packed: _nat_from_rows of an iota).
  - engram_host.cpp chain_start / chain_wait: one persistent C++ thread waits on the event, then makes the natural
    ids, the history, every new tail, and the first engram layer's hash + gather (glued_core, refactored out of
    engram_glued_job).
  - model._chain_plan starts it at the top of begin_chunk / begin_packed, before the setup (host-only plan). The
    device rows are still allocated where the off path allocates them. _chain_job waits for the chain and uploads.
    The later layers' jobs are unchanged and run after it (FIFO).
- DS41-511 decided the design: no Python on the chain. DS41-512 is the new entry: a chain started after the setup lost.
- Quick accuracy (smoke, 3 cells x 1 round, then again after the fix): 0/21 layers differ, stress 0 bad, 0 builds.
  CPU: tests/test_ids_chain_cpp.py (4 cases, bit-identical to fill_job / glued_job) and test_engram_host_cpp.py
  (12 pass after the glued_core refactor).
- Probe: pays (results/probes/HS.3.json, results/HS.3_report.md).
  - b2b (the engine's pattern) faster in all 16 cells, +0.8..+6.3 ms, median +3.34.
  - sync median +0.27: 131072 better in 7 of 8; 1M packed 4x2k / 8x1k -0.4..-0.6 within the spread.
  - Layer 0 earlier in every cell by 0.11-0.65 ms. The first engram wait is longer only in the single-request cells
    (3 of 16).
  - The expectation (sync -0.5..-1.2 at 131072) was met in 5 of 8 cells.
- Stopped after the probe as the brief says: no gate --check, no measure.
- Gotchas:
  - A HostBuffer's DLPack export is uint8: view it as int32 before reading ids (test_hs3_ids_read_probe).
  - pre-commit's clang-format refuses unstaged files: apply `git-clang-format --diff HEAD` output with git apply.
  - The resident runner does not take `--one-process`: submit one request per test file.
- Per-chunk values (rule 20) this change touches, and how each reaches the device:
  - ids, start, end, segment rows: read back on the host as before;
  - the un-shuffle map: host, from the chunk header;
  - the slots' tails / history: host;
  - engram rows: the existing upload.
  No new device data and no op attribute: 0 builds.
- Core map: unchanged (no device op). MoE untouched. tt-d-gen contract unchanged.
- Loads: 1 device open and 1 model load (the runner restarted for the new _ttnn.so). Requests on that load: 2
  smokes, 2 timelines, 1 op probe, 1 full probe (23 min).
- Re-run the probe: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task HS.3 --cmd "<the
  gate's walls env> HS3_N=10 HS3_STRESS=6 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs3_ids_chain_probe.py"` (HS3_CELLS / HS3_KINDS narrow it).
  Timeline: tests/perf/test_hs3_timeline.py (HS3T_CELLS, HS3T_N). Op probe: tests/perf/test_hs3_ids_read_probe.py.

## IT.1 (fix 1): slot isolation through both served entries with HS.3 on

- New test `tests/packed/test_served_isolation.py` (ISOLATION_TEST, BATCH_SHARED; test code only, no model change).
  Both entries with the engine's device input: `prefill_packed` (runtime.make_packed_input) and `prefill_chunk` with
  `prev_token_ids` (server_rules.server_payload + caches.payload_tensor). IDS_READ_ASYNC=on (asserted, and
  runtime._ids_async() True).
- Seven calls (3 packed: up to 3 segments, lanes 1-2 with histories 2048 / 4096, a 1-token acks-only segment, a 1-chip
  segment; 4 single: fresh, continued, padded 800, resumed with global_write_start 2048) in three worlds: alone
  (references, slots 6-11), synced mixed (slots 0-5: warm-up junk; sync + served read after each call, host ack sink),
  back to back (the same calls in the reused slots 0-5, no sync, no ack sink so no per-layer device sync, no host read;
  the captured layers' rows cloned on the device and read after the series; each slot's served records / host state
  read after the series against its last chunk alone). Canary slot 12: whole slabs unchanged.
- Compared bit-exact: captured layer outputs, served records [0, cap), engram tails, packed slots' id history [0, cap),
  acks (synced world). Path: one PendingIds and one chain start per serving call (27 / 27); packed fallback 0;
  builds after runtime.compile 0 (the test's own clone programs subtracted).
- Gate: PASS IT.1 (526 s with the gate's determinism re-run). Test wall 163 s (compile 76.7 s); alone 13 calls 33 s,
  synced 7 calls 24.5 s, b2b 7 calls 1.1 s; every mismatch count 0, max |diff| 0.
- DS41-513: model.sync() does not wait for the C++ chain; the test calls model.wait_engram() before reading tails /
  history. isolation_common.Bench.served (fast tier) reads tails after sync only.
- Per-chunk values: none changed (test only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IT.1 --spec
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.

## IT.2 (fix 1): served isolation on layers 0-20, resident engram table, IDS_READ_ASYNC on and off

- Load check: needs the executed-layers load (0-20) with the resident table because HS.3's staged chain
  (_chain_job, chain_stage, upload) runs only with ENGRAM_TABLE=resident (DS41-245 / DS41-325: a test process
  unset reads mmap); a full 40-layer load plus the ~189 GiB table does not fit host RAM.
- `tests/packed/test_served_isolation.py`: `BATCH_LAYERS = "executed"` (batch.run_layers), asserts
  ENGRAM_TABLE=resident and DECODER_SKIP=decode (the gate sets both; not set in the test, OV-61). The IT.1 worlds
  (alone, synced, b2b) now run once per side, `SIDES = ("on", "off")`, under `Side` (call-time switch: the env and,
  when the load froze the settings, only `snap["IDS_READ_ASYNC"]`, DS41-314). On: one PendingIds and one chain a call;
  off: none. Each side vs its own alone references; the two sides' alone references compared too (outputs, served,
  acks). Canary digest taken before the first side, checked after each side's b2b. Builds counted over both sides.
- `isolation_common.Bench(..., layers=None)`: the executed-layers subset (default: every spec layer, as before).
- Per-chunk values: none changed (test only).
- Gate: PASS IT.2 (697 s with determinism, determinism_max_abs_diff 0). Test: layers 0-20, ENGRAM_TABLE=resident,
  wall 364 s (compile 102 s); per side alone 13 calls ~31 s, synced 7 calls ~22 s, b2b 7 calls ~1 s. Both sides: 26
  segments, outputs / served / acks / canary 0, max |diff| 0, fallback 0; on: PendingIds 27 / chains 27, off: 0 / 0;
  alone references on vs off identical; builds after warm-up 0 in 54 calls. No HS.3 mismatch.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IT.2 --spec
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.

## IT.3 (fix 1): served isolation through HS.3's fallback branches

- Load check: no new load; the IT.2 load (layers 0-20, resident table) is the one where HS.3's branches run.
- `tests/packed/test_served_isolation.py`: a third side `FB` ("fb", IDS_READ_ASYNC=on, the same alone / synced / b2b
  worlds and checks, requests G / H / I in slots 0-2 / 6-8) over `FB_CALLS`: three `packed1` calls (prefill_packed
  with a one-lane `ChunkDescriptor.single`: not glued, as_run_desc runs it as itself), one glued 2-segment chunk and
  one single. The one-lane chunk reaches begin_packed's `tokens.get()` (non-glued) and, since glued_dev_ids is None
  for a non-glued header, model.embed's `resolve(tokens)` with a PendingIds (the "no device ids" branch; prefill_chunk
  under POS_DYNAMIC=on always hands the reorder's ids). Each segment's `DS41DeviceState.to_torch(1, cap)` (the
  engram_tail branch, before any explicit wait_engram) is digested into its served records. Count also counts
  PendingIds.get and resolve-with-PendingIds; asserts resolves == one-lane calls, get >= 2 x, readouts == wanted,
  builds 0 per side.
- Not reachable (DS41-514): begin_packed with a PendingIds and no engram layers: the runtime makes PendingIds only
  when model._engram_pool exists (adapter._ids_async), which needs model.engram non-empty (model.py:1032).
- Gate: PASS IT.3 (750 s with determinism, determinism_max_abs_diff 0). Test wall 419 s (compile 92 s); fb side
  alone 6 calls 15 s, synced 5 calls 14 s, b2b 5 calls 0.6 s: 12 segments, outputs / served / acks / canary 0, max
  |diff| 0, PendingIds 16 / chains 16 in 16 calls, one-lane calls 9, PendingIds.get 18, host resolves 9, to_torch
  readouts 15 / 15, builds 0; on / off sides as IT.2. No HS.3 mismatch.
- Cosmetic: the fb side's per-world progress lines print "[on]" and its summary "IDS_READ_ASYNC=fb" (metrics are
  served_iso_fb_*); left as is to keep the recorded pass valid.
- Per-chunk values: none changed (test only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IT.3 --spec
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.

## BB.1 (fix 1): back-to-back steady walls in the ladders (test only)

- Load check: no extra load. The gate's own units ran once on the resident runner (one load for both perf units).
- What (OWNER 2026-12-05): the steady chunks measured BACK TO BACK, the engine's pattern, beside the synced steady wall.
  Every existing metric name is unchanged.
  - `tests/packed/ladder_common.py`: `b2b_n` (LADDER_B2B_N, default 3), `b2b_base`, `time_b2b`, `packed_b2b`.
    packed_ladder runs it per rung after steady / resumed. Metrics: ladder_<path>_b2b_{wall_ms, wall_ms_runs,
    wall_ms_spread, warm_runs, new_programs, first_start, tok_s}_p<h>, plus ladder_<path>_b2b_chunks. The table has
    two new columns.
  - `tests/test_skip_positions.py`: `_b2b_single`, served entry only. Metrics: b2b_{wall_ms, wall_ms_runs,
    wall_ms_spread, warm_runs, new_programs, first_start, tok_s}_p<p>, plus b2b_chunks. The table has one new column.
  - `tests/packed/test_packed_walls.py`: the docstring, LADDER_B2B_N in BATCH_ITEM_VARS, and the ladder text long
    enough for N x the longest segment. It is the same prefix (texts repeat), so the existing cells' ids are unchanged.
- Method, one timed run:
  - The real previous chunk runs untimed and synced.
  - Then N chunks of the same requests: segment k of chunk j sits at base + j x len_k, so every chunk is at a new
    position and carries from the one before.
  - Every engine input is made before the clock. No sync between chunks, one sync at the end. The wall is wall / N.
  - Warm-up: at least 2 runs, and until a run adds no program-cache entry. Then WALL_RUNS (10) timed runs with misses
    refused, and the median.
  - base = h. It is pulled back (32-aligned) only where h + N x len passes the slots' capacity; never needed at the
    gate's points.
- Why the serving entry (prefill_packed / prefill_chunk with acks off) and not the harness: DS41-507. The harness's
  PD.ids_from_input is a blocking read on CQ 0, which syncs every chunk. The serving entry's IDS_READ_ASYNC read does
  not. With acks off there is no per-layer host sink sync. The synced steady wall stays the harness number as before.
- DS41-513: the run ends at a device sync. The next run's first call goes through the serving entry, which waits for
  the engram chain first.
- Gate results (BB.1 check, 4x2k packed / single served, chunk 8192). Format: back to back vs synced steady, ms a chunk.
  - Packed 131072: 90.9 vs 92.9 (device 80.5).
  - Packed 1024000: 114.4 vs 115.1 (device 107.6). The b2b spread is 24.0, with two outlier runs.
  - Single 131072: 90.4 vs 90.9 (device 80.8).
  - Single 1024000: 113.1 vs 111.9 (device 100.5). The synced runs' spread is 24.7.
  - Every timed b2b run built 0 programs.
  - The b2b wall stays ~10 ms (131k) / ~7-13 ms (1M) above the profiled device ms. Back to back hides little of the
    exposed host at these shapes.
- Per-chunk values (rule 20): none changed (test only). Positions, slots and the header travel in the engine input as
  in the serving column.
- Gate: PASS BB.1 (698 s with determinism, determinism_max_abs_diff 0; 1 device open).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate BB.1 --spec
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.

## FIX.51 (overseer): ladder_common._engram_ms tolerates HS.3's chain times

- What: `tests/packed/ladder_common.py::_engram_ms` sums only numeric entries (int / float, not bool) of each
  `model.engram_times` dict, counts a dict once even when it is stored under two keys, and counts as "layers" every
  key except "ids". The output keys are the same (`job`, `wait`, `layers`). No model change.
- Why (DS41-515): HS.3's C++ chain (`tt/engram_host_cpp.Chain.wait`) returns `chain_t`, a tuple of steady-clock
  stamps. `model._wait_job` stores it under the layer and also under "ids" (the same dict). The old
  `float(x)` crashed on the tuple. Without the dedupe, the chain's ms would have been counted twice.
- PL.7S failed at p139264, not at >= 262144. That point is `LC.SPLIT_POS`, the only point `_single_split` runs at,
  and the log shows p139264's SPLIT section never finishing. BB.1's own points (131072, 1024000) never reach it.
- Check: the smallest run that reaches `_single_split` is PL.7S's command with `SKIP_POS=139264` on the resident
  runner (needs the full model because `_single_split` runs only inside the served single ladder): 1 passed, 224 s.
  Results: SPLIT harness wall 88.01 ms, engram job 19.15 / wait 2.53 ms; serving 89.28 ms; serving_noack 90.78 ms;
  harness_fresh 89.54; serving_fresh 92.55. Served steady 90.2 ms, resumed 92.5 ms, b2b 90.8 ms (0 programs built).
- Per-chunk values (rule 20): none touched (test helper only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.51 --spec
  models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.

## HS.4 perf (attempt 1): the chunk setup before layer 0 in one C++ call (HOST_SETUP_CPP)

- perf_guide read (section 3: host work; a cut on a host-bound span shows only where that span is the wall).
  Bytes: meant to stay identical (the same ids, map, tails, history and engram rows; only who computes them).
- Stamps first (tests/perf/test_hs4_setup_stamps.py, one load, 5 rounds, 131072, steady / resumed): host ms from the
  entry to layer 0's call, the device idle until then (device-clock L0 = host L0 + 0.04):
  - single 2.15-2.18: embed 0.52-0.57, PendingIds issue 0.47-0.51, take_engram_tail 0.21-0.22,
    _begin_engram_chain 0.16-0.18 (allocate_tp 0.11-0.13), _chain_plan 0.14 (incl. PendingIds.start 0.08).
  - 4x2k 2.75-3.02: begin_packed 1.34-1.56 (PackedChunk / GluedCall 0.60, of it gather_hide.Hide 0.30 and
    derive.begin 0.12-0.16; _begin_engram_glued 0.23; _window_policy 0.07-0.22; _chain_plan 0.18; note_tail 0.12),
    pending_ids_from_input 0.63-0.71 (issue 0.43-0.48, _nat_from_rows 0.10-0.11), embed 0.40, glued_dev_ids 0.12.
  - 8x1k 3.31-3.73: begin_packed 1.84-2.27 (PackedChunk / GluedCall 0.78, Hide 0.38; _window_policy 0.13-0.49;
    _begin_engram_glued 0.31-0.33; _chain_plan 0.23; note_tail 0.20), pending_ids_from_input 0.68, embed 0.42.
  - Most of the span is ttnn calls (the ids issue, the embedding, the gather plan's buffers, allocations). Pure Python
    bookkeeping (tails, map, chain plan, window policy, per-segment fields) is ~0.4 / 0.8 / 1.3 ms.
- Op probe (tests/perf/test_hs4_op_probe.py, mesh only, 60 rounds): the C++ setup (map + tails + history notes +
  chain start) saves 0.10 (single), 0.12 (4x2k) and 0.20 ms (8x1k). On top of that, the map's Python build drops
  (_nat_from_rows 0.10-0.14 ms, server_rows ~0.05). The ids issue as one Tensor.cpu_shards call is no cheaper than the
  8 from_device calls: 0.278 vs 0.256 ms. That cost is ttnn's read enqueue, so not taken.
- Expected saving per chunk (written after the code and the op probe, before the full-model probe): device 0. Layer 0
  launches earlier by ~0.15 (single), ~0.25 (4x2k) and ~0.35 ms (8x1k). The sync wall moves by that much at most
  (HS.3: L0 0.11-0.65 earlier gave a median sync gain of +0.27). b2b ~0: the prologue already hides there. Likely below
  the 0.5 ms no_gain line.
- Loads: "needs the full model (layers 0-20 under DECODER_SKIP=decode) because the owner's binding probe for HS.4 is
  the full-model 10-round wall with device-clock stamps". Model loads:
  - the stamps;
  - the smoke after the op probe's process (that one failed on its first chunk, DS41-517);
  - one fresh process for the smoke and the probe.
  Device opens: 3 (the op probe's process, the resident's restart, the fresh one).
- Change (HOST_SETUP_CPP on / off, call-time, default on, with IDS_READ_ASYNC=on):
  - tt/csrc/engram_host.cpp `chunk_setup`: one call makes the map, the tails before the chunk for every
    (layer, item), the history notes, the chain's tails and first-layer job tables, then submits the chain.
    Tail modes: fresh; window (take_engram_tail); history (note_tail); carried (the slot's tail).
  - tt/engram_host_cpp.setup_chain, tt/ids_read.PendingIds.start_setup (a PendingIds made with src None; `src_ready`
    guards the Python start path), tt/model._setup_plan (the same plan dict as _chain_plan; the slots take the tails
    the chain writes).
  - Callers: adapter._run (single: window or history), adapter._host_ids_packed / packed_device.
    pending_ids_from_input(cpp=) and begin_packed (glued chunks running their own layout).
- (3) of the brief, the single path's embedding from the device ids, is already the serving path: POS_DYNAMIC=on
  hands reorder_ids' ServerIds to embed (NC.9; the stamps show reorder_ids x1, no upload). Nothing to change.
- Not ported: the window policy and the per-segment fields read the window rings (Python state). GluedCall /
  gather_hide.Hide and the ids issue are ttnn calls. One Tensor.cpu_shards call for the issue: 0.278 vs 0.256 ms, so
  not taken.
- Quick accuracy (CPU): tests/test_hs4_setup_cpp.py, 14 cases bit-equal to the Python path (single window / history
  at fresh, continued, padded and resumed starts; glued 1-8 segments; a bad window id refused). Device smoke (fresh
  process): 0/21 layers differ in 6 cells, stress 0 bad, 0 builds.
- Probe: pays (results/probes/HS.4.json, results/HS.4_report.md). 16 cells x 10 rounds, 22.5 min:
  - bytes identical everywhere, 0 builds, stress 0 bad;
  - layer 0 earlier in all 16 cells by 0.10-0.65 ms (median 0.37);
  - single served entry: sync -1.9..-2.9 ms in all four cells (end stamp earlier by the same: the chain gates
    layer 1's engram wait);
  - packed: median +0.27, within noise;
  - 16-cell sync median +0.45 ms.
  The expectation (0.15-0.35 ms earlier L0, wall within noise) held for packed. Single beat it.
- Stopped after the probe, as the brief says: no gate --check, no measure.
- Per-chunk values (rule 20) this change touches, and how each reaches the device:
  - start, valid rows, segment offsets / rows, prev_token_ids: host values already read from the engine's header
    and window. They now go to one C++ call instead of Python.
  - the map, tails and history: host data the chain reads, as before.
  No new device data, no op attribute: 0 builds.
- Isolation reach (F339): the serving isolation tests run the default (on). The packed tiers' glued chunks take
  begin_packed's C++ branch. test_served_isolation's single calls pass prev_token_ids (window mode). The history mode
  (no window) runs where the engine sends none; the CPU test covers it bit for bit.
- Core map: unchanged (no device op). MoE untouched. tt-d-gen contract unchanged.
- Gotchas:
  - pre-commit's prefer-expect-error refuses pytest.raises even in a --noconftest CPU test: use try / except there.
  - clang-format: `git-clang-format --diff HEAD -- <file> | git apply`.
- Re-run:
  - probe: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task HS.4 --cmd "<the
    gate's walls env> HS3_N=10 HS3_STRESS=6 scripts/run_safe_pytest.sh --run-all --no-precompile
    models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs4_probe.py"` (HS3_CELLS / HS3_KINDS narrow it);
  - stamps: tests/perf/test_hs4_setup_stamps.py (HS4S_CELLS, HS4S_SIDES=off,on);
  - op probe: tests/perf/test_hs4_op_probe.py;
  - CPU: `python_env/bin/python -m pytest --noconftest -q models/demos/deepseek_v41_flash_d_p/tests/test_hs4_setup_cpp.py`.

## FIX.52 (overseer fix): served isolation counts HS.4's chain entry
- What: tests/packed/test_served_isolation.py `Count` now also wraps `PendingIds.start_setup` (HS.4, HOST_SETUP_CPP=on:
  setup + chain in one C++ call) and counts it as a chain start, next to `PendingIds.start`. Wrapped only when the class
  has it (getattr), restored on exit. All isolation checks and the assertion "started == calls on the on side" are unchanged.
- Why: HS.4's served isolation failed only on the counter: 'IDS_READ_ASYNC=on: 0 chains started in 27 calls'
  (logs/HS.4.shared/HS.4_test_served_isolation.log); the model started each chain through start_setup, which the
  counter did not hook. No double count is possible: start asserts src_ready and start_setup asserts not src_ready, and
  both assert `_chain is None` (tt/ids_read.py).
- No model change (HS.4's tt/ edits in the tree belong to HS.4).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.52 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`
- Result (gate FIX.52 --check, HS.4 on in the tree): PASS. Determinism max |diff| 0.0. IT.3 served isolation: on side
  PendingIds 27 / chains 27 in 27 calls (was 0 chains before the fix); off 0 / 0; fb 16 / 16; every output, served,
  ack and canary diff 0; builds 0.

## MP.2 (perf.1, 2026-12-06): mhc_post's tail (MHC_POST_TAIL v2 / v1)

### Before measuring
- perf_guide read. Bytes: meant to stay identical (every sum keeps its order; y from the SFPU's own copy of the
  packer's rounding). The stats order does not change.
- Expected saving, written before any device run, from MP.1's zone table (ffn [256, 5120]: last partial 131.3 us,
  y written 155.0 us; attn the same tail, then the feed's sends):
  - root tail: partials summed in block order as they land (L1 landing, groups of up to 7) instead of 1.8 us of DRAM
    reads + 7.4 us of summing after the last one; no 2.1 us per-unit rstd word layout (the root's SFPU writes the
    tile); the hc transpose after the rstd (~1 us); ffn roots on the free cores past the cap (no Sinkhorn before a
    root core's own norm, ~3 us). Expected -10..-15 us a call on ffn, -8..-12 on attn (its roots stay on unit cores:
    6 free cores past the cap for 8 rows).
  - mix: the y collapse in the mix's window (-4 tile unpacks and one DEST window a column, +8 SFPU integer ops a
    vector): -0.2..-0.4 us a column, x 12 columns on the late cores: -2..-5 us a call.
  - Total -12..-20 us a call x 40 calls = -0.5..-0.8 ms device a chunk; host 0 (two bools in the hash, the same
    launches and args). Kill criterion (brief): under ~10 us a call at op level -> no_gain.
- Full load: not needed for the op probe (op shapes [256, 5120] / [160, 5120], own open for the profiler). The
  model-level probe uses layers 0-2 (BATCH_LAYERS executed) because every layer runs both calls.

### Change (fork option tail_v2 + roots_beyond; setting MHC_POST_TAIL, read per call)
- Mix: a column's y in the mix's DEST window (pre-block tile over DEST 0 after both halves, `tail2_sfpu::ymix_rnd` =
  HcK::ymix on the fp32 X' rounded as the packer rounds: magnitude bits + 0x8000, low half cleared = nearest, ties
  away, test_mhc_post_bf16_streams' `_rna_bf16`). The second window (5 unpacks a column) is gone.
- Units in reverse grid order (`std::reverse(avail)`): the late NoC rows hold the last blocks and the remainder's
  one-unit cores.
- Partials: with max_rooted == 1, unit writer -> root's cb_part page b + barrier + inc of the root's flag word b
  (cb_pflag, CB 27). The root's reader clears its flags at start and then arms each unit owner (SEM_ARM = 7, one inc
  a unit; a writer waits for `count` arms before its first partial; CB memory is not cleared at launch). The root
  pushes partials one at a time in block order; the compute sums groups (DEST 0..7, then 1..7; `sum_into0<G>`, the
  same left-to-right fp32 order). max_rooted > 1 (the 2x2's [1280, 5120]): the DRAM scratch path as before.
- rstd: `tail2_sfpu::rstd_tile` (DEST 1 vectors 0..7 = the units' layout, lane broadcasts of column n (n + 2) + 1),
  sent as the first 1 KB of cb_nrs to page j offset 0; the units push cb_nr with no layout. The hc's rows_to_soa in a
  second window on cb_rowc (CB 28), after cb_nrs is pushed.
- Roots (roots_beyond, tt/mhc.tail_kwargs: `not in_region()`): spare cores of the cap plus the free cores of column 11,
  one row a core, as many rows as fit (ffn: all 8 at 8192; attn: 6 free cores for 8 rows -> unit-core roots).
- hooks.batch_call_settings / batch_call_apply list MHC_POST_TAIL (a held model takes the run's value).

### Core map (rule 18)
- Units (matmul: c_mm on every unit core): <= 110 = max_grid (11 x 10), unchanged count; reversed order only.
- Roots past the cap (ffn, roots_beyond): 8 cores (11, y) running the partials' sum, rstd, Sinkhorn: no matmul.
- Feed ports (attn): 4 cores (11, 6..9), unchanged.

### Per-chunk values (rule 20)
None touched. tail_v2 / roots_beyond are op attributes fixed per call kind (hashed once); the flag / arm handshake is
in-program (L1 words and a program semaphore); no host table, no runtime arg changes per chunk.

### Gotchas
- The resident passes `--cmd` env values literally: `HS3_CELLS='a|b'` keeps the quotes (KeyError "'4x2k").
- My first op probe lost its zone tables (setdefault before the "first call" test); fixed in the probe file.
- Running scripts/run_safe_pytest.sh directly made the resident yield; `resident start` brings it back (one open).

### Re-run
- Bytes (resident mesh, 0 loads): `resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_tail.py"`.
- Op probe (own open, profiler): `MP2_CALLS=6 MP2_T=256,160 scripts/run_safe_pytest.sh --run-all
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mp2_mhc_post_tail_probe.py`.
- Model probe (held model, the gate's walls env): `<walls env> HS3_CELLS=4x2k|131072,8x1k|1024000,single|131072
  HS3_KINDS=steady HS3_N=6 HS3_STRESS=1 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mp2_model_probe.py`.
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MP.2 --spec $BRINGUP_SPEC --check`.

### Checks (change on)
- Bit identity on the resident mesh: tests/test_mhc_post_tail.py 2 passed (10 cases x 3 repeats + the refusal).
- `measure --task MP.2 --part test`: no_rebuild, the 4 wall cells, skip_positions rc 0.
- `gate MP.2 --check`: PASS (determinism_max_abs_diff 0, chunk8192 reference, packed fast tier, deep sweep, strict
  no-rebuild, every wall rung, skip positions; F339 isolation reach: 3 changed functions, all reached). A first check
  failed only F339: the new fork unit test file's helpers counted as model code (core/isolation.py roots include the
  whole fork folder); the bit-identity test now lives in the model's tests/ only, no fork test file added.

## IZ.1 (investigation, 2026-12-06): where the ring indexer score's time goes inside its kernels

- Report: ledgers/galaxy_8x4-full/results/IZ.1_report.md (per-phase tables, config measurements, ranked fixes).
- Full model load: not needed. The op probe at the model's shapes and configs answers it (random data; no model,
  own open: the device profiler must be on at the open, and the resident runner refuses TT_METAL_* variables,
  core/batch.py). 3 profiled opens (~1 min of device each) + 1 that failed to JIT-compile; the fork check ran on the
  resident mesh (0 loads).
- Diagnostic timers (fork ds41/indexer_score, off by default): kernels/indexer_score_zones.hpp. Cycle sums per phase a
  RISC, emitted once at the end as timestamped data `IZ-<phase>`. Per-tile DeviceZoneScopedN would overflow the
  125-zone L1 buffer (~1500 tiles a core). The define INDEXER_SCORE_ZONES is set by the ring factory only on env
  DS41_INDEXER_SCORE_ZONES=1 (diagnostic) and compiles only under PROFILE_KERNEL. To switch it within one process,
  clear the program cache.
- Gotchas:
  - A compute kernel does not see kernel_profiler.hpp before its body (trisck.cc includes it after chlkc_list.h), so
    the timer header includes it itself.
  - The input conversions (from_torch to bfp4 / bfp8) launch programs on >= 100 cores. The score programs are the ones
    with more BRISC cores than TRISC cores (the gather's 4 worker cores).
  - The safe runner's pre-pass prints an empty analysis first.
- Findings:
  - ~6900-7000 cycles a score tile on every form (not IS.1's ~19.5k).
  - Math thread: qk matmul 3986 (the HiFi2 floor, 58 %), gate MAC 1304 (19 %), mode sets 510 (7.4 %), block max 504
    (7 %, 1M only).
  - The reader keeps up (cb_k waits 46-74 %; unpacker key waits 0.1-2 %). The ring gate is hidden (worst core 32 us at
    1M).
  - At 256 rows a chip only 88 of 110 cores run (DS41-519).
  - Plain LoFi is inexact and, at 88 cores, slower (DS41-520).
- Measured configs (256 rows, ms a call 131k / 1M): model 1.024 / 7.426; q chunk 128 0.943 / 6.414 (110 cores,
  bit-identical); LoFi + q 128 0.836 / 5.228 (inexact in today's operand order).
- Ranked fixes (report): (1) q chunk 128 at 256 rows, -3.0 ms a chunk at 1M, 2-4 h. (2) Exact LoFi (q in srcA) + bf16
  relu tiles, -3.6..-5.7 ms a chunk at 1M, 20-30 h. (3) The per-row switch overhead at q chunk > 32, -1.6. (4) The k
  multicast chain (only without 1). (5) The duplicate eltwise init. (6) The block max from the bf16 copy.
- Per-chunk values (rule 20): none touched. The timers are a build-time define, off by default; no runtime args, no
  host tables.
- No model change: the probe and the fork check live in tests/perf; the kernels' default path is unchanged (fork check:
  2 passed, exact on 32 chips).
- Re-run: `TT_METAL_DEVICE_PROFILER=1 IZ1_VARIANTS=off,on scripts/run_safe_pytest.sh --run-all
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_score_zones.py` (configs: IZ1_VARIANTS=off,lofi,qc128,
  lofi+qc128; phases of configs: on,on+lofi,on+qc128,on+lofi+qc128). Gate: `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate IZ.1 --spec $BRINGUP_SPEC --check`.

## IQ.1 (perf, 2026-12-06): the ring indexer score at q chunk 128 where a chip holds 256 rows (INDEXER_QCHUNK256)

- Bytes: meant to stay identical (each score is one row's products and head sum in the same order on any q chunk;
  IZ.1 measured 0 differing bytes at 131k and 1M). Any differing byte is a bug.
- Expected saving (before measuring), per 8192-token chunk = 3 score calls at 256 rows (layers with an indexer on the
  packed / single path): device -0.24 ms at 131072, -3.0 ms at 1024000 (IZ.1: 1.024 -> 0.943 / 7.426 -> 6.414 ms a call
  against q chunk 32, the dynamic glued call's config; the single path was at 64: 0.998 / 7.160 -> -0.17 / -2.2 ms a
  chunk). Host: 0 (same launches, same runtime args; the range table is the one the host already builds).
- Check plan (owner rule, iteration time): needs no full model for the op probe (the held model's indexer objects
  only, one ring call a case); the model probe on the held layers 0-20 (BATCH_LAYERS executed), never a full load.
- What changed: setting INDEXER_QCHUNK256 ("128" default / "64" the path before; call-time: hooks.batch_call_settings
  and batch_call_apply's refresh). tt/indexer.py: score_qchunk(sq, wide) (the DS41-117 rule, cap = the setting at
  256 rows), TtIndexer.score_cfg is a property (one config object a q chunk, score_cfg_for), class flag QCHUNK256
  (TtIndexer True; TtCandidateIndexer / TtReindexer False). tt/packed_glued.py: the dynamic call's config
  ix.score_cfg_for(_ranges_qc(ix)) (128 at R 256 for a QCHUNK256 kind, else 32 as before; _cfg32 went) and
  _ranges(qc=): a segment's range ends at its rows rounded up to qc (chip-aligned lanes: (0, b) + filler; the pad
  rows of its last q chunk scored with its geometry, never kept, as the filler was).
- Decision, measured: the candidate source (layer 20) got slower at 1M with q chunk 128 (24.25 -> 24.91 ms a call;
  DS41-521), so only the plain indexer takes it; the re-index layers do not run on the held layers 0-20 and stay too.
- Gotchas: block-max strips must be compared as bytes (DS41-522: uninitialized pages hold NaN patterns); the HS.3
  wrapper probe loses a packed_common.switch patch when the wrapped probe first imports test_packed_walls (DS41-523;
  MP.2's wrapper had the same pattern: its on / off was real only if those modules were imported earlier).
- The brief assumed chip-aligned 256-row lanes are whole q chunks; they are not when a segment ends inside its last
  chip (any multiple of 32): hence the range rounding.
- Probe (F340, verdict pays, results/probes/IQ.1.json): op (sync wall a call, TtIndexer, dynamic glued call)
  131072 1.35-1.44 -> 1.16-1.24, 1024000 10.24-10.48 -> 9.03-9.25, 0 bytes differ (single / 4x2k / mid-chip ends);
  model (layers 0-20, 10 rounds) 1024000 sync -2.4..-4.6 ms a chunk, device-clock end -2.5..-4.5 (4x2k / 8x1k /
  single, steady and resumed), 131072 -0.2..-1.8; 0 of 21 layers differ, 0 builds, stress equal.
- Per-chunk values (rule 20): the q chunk is a program attribute from a setting and the chip's row count (load-time
  shapes), never from the chunk; the range table (lane_ranges, runtime common args, not hashed) is the one the host
  already built from the layout, rounded; no new host work, no new program a layout (test_no_rebuild).
- Core map (rule 18): ring_indexer_score unchanged per role: score (matmul) cores within max_grid 11 x 10 = 110 (now
  all 110 at 256 rows instead of 88), the all-gather workers in the 12th column (ccl_beyond_grid), or none with
  keys_gathered.
- Re-run: probes `<walls env> IQ1_N=6 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_iq1_qchunk_probe.py` and `<walls env> HS3_CELLS=... HS3_N=10
  HS3_STRESS=2 ... tests/perf/test_iq1_model_probe.py` (through resident submit); gate `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate IQ.1 --spec $BRINGUP_SPEC --check`.
- Isolation reach (F339): the first gate check passed every metric but failed the reach check on the dynamic
  call's non-owned-keys branch (k_extra buffers: HISTORY_FORMAT=bf16 only, never run by the isolation tests). That
  branch now keeps q chunk 32 and its old ranges unchanged (`qc = ... if keys is not None else 32`), so the change
  is only on the owned-keys (shipped) path the isolation tests run. HISTORY_FORMAT=bf16 does not get the speed-up.

## WD.2 (overseer 2026-12-06, for the perf page): WD.1's split and non-MoE op rows on the current head (no model change)

- Report: ledgers/galaxy_8x4-full/results/WD.2_report.md. 4x2k steady at 131072 and 1024000, harness + serving entry,
  head 7084c33ec09 (HS.3, HS.4, MP.2, IQ.1 in). Raw: /scratch/dnijemcevic/wd2/wd2.json.gz (+ wd2_prof3.json.gz: 3 more
  profiled runs a cell), printed tables /scratch/dnijemcevic/wd2/tables.md.
- Needs the full model because the question is the 21-layer host / device interplay (as WD.1). One load (F269 sent
  the chunk-8192 request to a fresh process), cells 92 s + 42 s after it.
- Test change: test_wd1_chunk_time.py `WD1_ENTRY=harness,serving`. serving = runtime.prefill_packed(acks=False) for
  the timed chunk (the previous chunk stays harness), key suffix `|serving`. Reason: HS.3 / HS.4 act only in the
  serving entries; WD.1's harness clock (ids_from_input + run_chunk) never reaches them.
- tests/perf/wd2_tables.py: WD.1's section 1 columns (reproduces WD.1's summary rows exactly from wd1.json.gz: every
  interval idle clipped at 0, over-booked = the negatives, deficit = end -> sync - 0.17, eff GHz = stamp ticks over
  wall - 0.17 - begin's host time) and per-op medians over every profiled run of a cell (row ops' target count 24/12
  normalised to N).
- Results: harness wall 92.8 -> 91.3 (131k), 114.1 -> 110.7 (1M); serving 90.4 / 110.1. Device: ring score (IQ.1)
  -0.37 / -2.85 ms a chunk, mhc_post (MP.2) -0.8. Serving prologue 2.0 / 2.15 ms (2.76 / 3.30). Harness L1 engram wait
  0.94 -> 2.94 ms (DS41-524).
- Gotchas: (1) one per-call profiled run at 1M can book +5 ms (serving 104.9 vs 99.3-99.5 in its other runs, DS41-506):
  take medians of >= 3. (2) WD.1's 1M indexer 30.2 included 7.1 ms of mesh_partition booking (K-83); the real score
  delta is 22.2 -> 19.3.
- Per-chunk values (rule 20): no model code changed; the probe only stamps and times.
- Re-run: the report's "Re-run" block.

## RB.1 (OWNER 2026-12-06): resumed chunk measured back to back; steady = back to back only (test code only)

- Files: tests/packed/ladder_common.py (packed_resumed_b2b, resumed_share, rb_bases; chunk(..., group)),
  tests/packed/test_packed_walls.py (KV cache 2 x the segments' slots, text + SHIFT / 2), tests/test_skip_positions.py
  (_b2b_resumed_single, _other_slot, _entry_kinds(kinds, given)). No model change.
- Resumed b2b: two request sets (packed: slots [0, n) and [n, 2n), set 1's text k x SHIFT + SHIFT / 2; single served
  entry: slot 0 and the KV cache's last slot, ids chunk / 2 further), each a chain of contiguous chunks whose kinds
  alternate; round j = [steady chunk of set j % 2, resumed chunk (write_start = start + 128) of set 1 - j % 2], N =
  LADDER_B2B_N rounds, no sync between, one at the end. So every steady chunk continues its own set's previous chunk
  (real window / engram carry), and every timed chunk is in another slot set and at a new position than the one before.
  Each timed run starts 64 x (run mod 16) rows lower (no position repeats run to run). Share = round wall - the rung's
  b2b steady wall (resumed_b2b_wall_ms / _tok_s over len - 128 a segment; _pair_wall_ms = the round). Warm-up and
  build check: time_b2b (timed runs refuse misses; _new_programs recorded).
- Steady: the synced steady timing (warm-up + WALL_RUNS synced runs) is gone from the packed ladder and from the served
  entry of test_skip_positions; the steady names (ladder_<path>_steady_wall_ms / ladder_<path>_tok_s / _host_exposed_ms,
  steady_wall_ms / steady_tok_s / steady_host_ms) now carry the b2b wall (record extra source="back to back";
  steady_wall_source_p<p>). Steady device ms / phases / gathers: one profiled synced chunk after the b2b runs. The
  synced resumed wall stays (diagnostic). serving_extra_ms = serving wall (synced, acks) - the b2b steady wall. The
  private entry (SKIP_ENTRY=both) keeps its synced walls (it has no b2b path).
- DRAM: the ladder's KV cache now holds 2 x nmax slots (0.14 GiB a slot a chip, HS.4: >= 8.27 GiB free); the DRAM
  probe gets nslots = 2 x nmax, so its serving figure still subtracts the unused slots.
- Per-chunk values (rule 20): positions, slots, write_start of every timed chunk reach the device as the engine input
  (make_packed_input / payload_tensor, before the clock) and the chunk descriptor of prefill_packed / prefill_chunk;
  no test-side slicing, nothing new on the model path.
- Host-only mock check of the chain (fake runtime, no device): slots / starts / write_starts as above.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate RB.1 --spec $BRINGUP_SPEC --check`.

## IL.0 (perf, 2026-12-06): the plain indexer's ring score at LoFi (INDEXER_QK_FIDELITY, a config)

- Bytes: NOT identical by design. LoFi with today's operand order truncates the keys in srcA to 4 explicit mantissa
  bits (DS41-520, K-30) and the gate multiply runs at LoFi too (the compute config is the whole kernel's). Judged by
  the noise floor (rule 14), never by bit identity. Determinism (same path, same bytes) still required.
- Scope: TtIndexer (the plain enc_source indexers) only, class flag QK_LOFI; TtCandidateIndexer (layer 20's block
  selection) and TtReindexer keep ATTN_FIDELITY (their selections at LoFi are unmeasured; IZ.1 measured the plain
  kind's config).
- Expected saving (before measuring; IZ.1's op numbers at 256 rows, q chunk 128, the current default): 0.943 -> 0.836
  ms a call at 131072, 6.414 -> 5.228 at 1024000. Per 8192-token chunk (3 plain score calls, IQ.1's count): device
  -0.3 ms at 131072, -3.6 ms at 1024000; 50k ~-0.1. Host 0 (same launches, same args; the config object picked per
  call from two built at load). Wall: the score is on the device-bound path at 1M (WD.2), so ~the device figure there.
- Check plan (iteration time): no full load for the accuracy probe: the held model's TtIndexer objects only (0 loads,
  op-level: tests/perf/test_il0_qk_lofi_probe.py, random q / keys / gates, the CPU native score over the decoded key
  order). Then test_chunk8192_reference (the frozen 8192 check) before any ladder.
- What changed: setting INDEXER_QK_FIDELITY ("lofi" default / "hifi2" the path before; call-time: hooks
  batch_call_settings + batch_call_apply's refresh). tt/indexer.py: qk_lofi(); TtIndexer builds both compute configs
  at load (_score_ckc_hifi = attn_compute_config, _score_ckc_lofi = the same at MathFidelity.LoFi) and score_ckc is a
  property picking one per call; class flag QK_LOFI (TtIndexer True, TtCandidateIndexer / TtReindexer False). Every
  ring-score call site (TtIndexer.scores, packed_glued's static and dynamic calls) already reads ix.score_ckc.
- Accuracy (step 1, cheap): tests/perf/test_il0_qk_lofi_probe.py on the held model (0 loads). The keys_gathered
  buffer is block-cyclic, so the probe first decodes the key order on the device (keys = bits of the row, q one-hot
  heads, gates 2^h: 3 exact HiFi2 calls -> 24 bits a column), then scores random q / keys against the CPU at fp32.
  Top-512 overlap vs native: 131072 lofi 0.849 / hifi2 0.853 (official 0.794, limit 0.587); 1024000 0.813 / 0.814
  (official 0.748, limit 0.497); lofi vs hifi2 0.972 / 0.960; score rel vs the device-format CPU lofi 0.043 / hifi2
  0.0049. LoFi deterministic. test_chunk8192_reference (gate unit, on): all 146 err_* / top5 within limits, worst
  0.63 x limit (L07 last), final hidden 0.141 / 0.135 (limits 0.259 / 0.242), top5 1.0; within 0.3 % of IQ.1's values.
- Probe (verdict pays, results/probes/IL.0.json): op 131072 1.170 -> 1.036 ms a call, 1024000 8.660 -> 6.261. Model
  (measure --part test, change on, one load; off = results/RB.1.json + the RB.1 4x2k 262k re-run): 1024000 device
  -3.5..-4.0 ms a chunk in every packing (single served -4.2), steady b2b walls -5.6..-6.8 (single served 110.2 ->
  103.5), resumed b2b -3.0..-9.7 except 4x2k +0.5 (device -4.05); 262144 device -0.4..-2.1; 131072 / 51200 device
  -0.1..-0.7, walls within their spread. 4x2k resumed b2b at 262144 / 51200 is bimodal on both sides (RB.1's own run
  163.7, on 166.2, device 84.85 -> 84.72): host-side wall noise, not this change. Strict no-rebuild 9/9, 0 builds after
  warm-up, served isolation 0 mismatches (on / off / fb sides).
- Gotcha: an op probe of the keys_gathered ring score cannot score its CPU reference in buffer order (block-cyclic
  layout + invP remap); decode the order on the device (DS41-525). A `timeout` around `gate --check --unit` killed
  only the client: the unit kept running on the resident runner and was filed.
- Per-chunk values (rule 20): none. The fidelity is a program attribute from a setting (two configs built at load,
  both hashed once); no runtime args, no host tables, no new launches.
- Core map (rule 18): unchanged: ring_indexer_score's score (matmul) cores within max_grid 11 x 10 = 110, the gather
  workers past it (or none with keys_gathered).
- Bytes: differ from hifi2 by design (not a timing-only change); determinism holds (lofi twice: equal bytes).
- Re-run: `<walls env> IL0_N=6 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_il0_qk_lofi_probe.py` (resident submit); model cells
  `PYTHONPATH=$PWD python -m models.demos.common.bringup.orchestrator measure --task IL.0 --part test`; gate
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IL.0 --spec $BRINGUP_SPEC --check`.
- `gate IL.0 --check`: PASS (319 metrics ok: determinism_max_abs_diff 0, the 8192 reference, packed fast tier, deep
  sweep, strict no-rebuild, every wall rung, skip positions, served isolation; F339 reach: 3 changed functions,
  reached by the fast tier, deep sweep and served isolation).

## IV.1 (fix 1, OWNER 2026-12-06): LoFi at 51k / 128k interleaved; where the b2b variance comes from (investigation)

- Report: ledgers/galaxy_8x4-full/results/IV.1_report.md. No model change. New test files only:
  `tests/perf/test_iv1_interleave.py`, `tests/perf/iv1_telemetry.py` and `tests/perf/iv1_tables.py` (offline).
- Needs the full model because the questions are wall effects of the 21-layer host / device interplay. One load on
  the resident runner. Six requests on the held model, 1869 timed runs, 0 builds after warm-up.
- Method:
  - the ladder's own b2b chunks through the serving entry;
  - 21 rounds a cell, each running hifi2 / lofi / synced-lofi in a seeded random order (DS41-500);
  - stamp level rotating chunk / layer / fine by round;
  - main-thread rusage on every layer and chunk call;
  - a separate telemetry process (sysfs AICLK / power, vmstat / PSI / TLB, the main thread's CPU and frequency).
- Results:
  - (1) No cell is slower with LoFi. Every paired CI contains 0 or is negative. 4x1792s resumed 131k reads lofi
    -4.6 ms a round (DS41-530). IL.0 stands.
  - (2) Not throttle (OV-128). Stall runs have the same stamp clock (1.321 vs 1.319 GHz) and the same AICLK telemetry.
  - (3) The stalls are host side: the layer-1 engram wait (DS41-526, structural), process-wide host CPU windows
    (DS41-527) and a rare swap class (DS41-528).
  - (4) The 51k < 128k dip is real and device-side (DS41-529).
- Fix tasks: in the report, section 5.
- Gotchas:
  - py-spy --native (blocking) makes the walls 5-10x longer. Use it for stacks only, never for timing.
  - /proc/interrupts needs a read loop: one pread returns a partial page.
  - perf_counter, time.monotonic and std::chrono::steady_clock share CLOCK_MONOTONIC, so the HS.3 chain_t stamps,
    the telemetry rows and the run's host marks align directly.
  - Stamp-to-host conversion drifts ~1.5 % at the idle-calibrated clock (DS41-505). Convert with the run's
    effective clock.
  - A faulthandler watchdog at +20 ms shows where the thread is, not where the time went.
- Per-chunk values (rule 20): none touched (test files only).
- Re-run: the report's "Re-run" block. Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IV.1 --spec
  $BRINGUP_SPEC --check`.

## MS.1 fix 1: robust back-to-back timing (21 runs, stall rate, per-run resumed share)
- Test harness only. Changed `ladder_common.time_b2b`, `resumed_share`, `packed_resumed_b2b` and `test_skip_positions._b2b_resumed_single`, plus the ladders' recording.
- B2B_RUNS = 21. Every b2b median gets `_wall_ms_q25` and `_stall_rate` beside it; a stall run is one above q25 + 5 ms (DS41-527 / DS41-530).
- Resumed share (DS41-530's Fix):
  - Each timed run times its pair rounds, then N more rounds of steady chunks continuing both chains, behind its own sync and clock. The run's steady chunk is that wall / 2N.
  - share = the median of the per-run differences.
  - The rung's b2b steady wall stays as `steady_b2b` on the record. The resumed base is `b2b_base(h, span, 2N, cap)`, which equals h at 131k. The text / ids are extended to 2N chunks.
- Every existing metric name is kept.
- Needs the full model because the question is the 21-layer wall's run-to-run spread. One load for the walls in the gate, then 2 resident submits on the held model (2 min each).
- Result: the gate passes. Three runs at 131k agree within 1 % only on 4x2k steady. The resumed pair medians spread 2.6-2.8 % (stall rate 38-52 %) while their q25 agree within 0.7 % (DS41-531). Numbers: results/MS.1_report.md.
- Gotcha: the first gate attempt had determinism run in a fresh resident process. The gate then saw the runner as "dead after 0 s" and refused the shared walls process (F286). A plain re-run of `--check` went through (determinism reused).
- Per-chunk values (rule 20): none touched (timing harness only; positions shift as before, 64 x run mod 16).
- Also fixed 3 repo_map paths (the iv1 test files) to full paths.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MS.1 --spec $BRINGUP_SPEC --check`.

## HW.1 (perf, IV.1 fix 3): host thread placement vs the DS41-527 CPU windows
- Mechanism found before coding (the live resident process, /proc/<pid>/task):
  - tt-metal pins one dispatch worker per chip to one CPU each: 32 busy workers on CPUs 0-31 (utime 1000-1700 ticks each); 32 more pinned on 32-63 never run.
  - The 24 engram pool threads, the chain thread, the engram worker and ~250 other threads float over 0-63 (Cpus_allowed 0-63).
  - The host is an EPYC 9354P: 1 socket, 32 cores, SMT siblings c / c+32, 8 CCDs of 4 cores, each CCD with its own 32 MB L3.
  - So a floating engram thread that lands on a busy worker's CPU shares it with that worker. The worker waits up to an EEVDF slice (3 ms on 6.8). Every mesh op waits for all 32 workers, and the main thread spins meanwhile (user CPU, 0 switches).
  - That matches IV.1 3b: ops take ~3 ms instead of ~0.05, the main thread is on CPU at 3.79 GHz with no switches, and it happens only while the 24-thread lookups run.
- Change: `ENGRAM_POOL_AFFINITY` = on / pool / off (call-time; tt/host_affinity.py; tt/csrc/engram_host.cpp `set_affinity` / `thread_ids`):
  - BUSY = the CPUs of threads pinned to one CPU that have run (tt-metal's chip workers).
  - MAIN = one CPU outside BUSY, its core's sibling not in the pool.
  - POOL = the rest.
  - `pool` places the engram threads on POOL. `on` also puts the dispatching thread on MAIN and moves every other multi-CPU thread to POOL. `off` = the committed path.
  - Everything is read from the live process (rule 15); a 2x2 box gets MAIN 63, POOL 4-62 minus 31.
- `HOST_HIDE_THREADS` is now read per chunk (model._hide_threads property; a test's assignment still wins), so the probe can switch 24 / 12 / 8 in one load.
- Expected saving (before measuring): the stall runs (28 %, +10.7 ms a chunk) mostly gone, so about -3 ms a chunk on the b2b mean and the median's cluster flips gone. The steady median: 0..-1 ms. Device time: 0 (host only). lookup_pack median: equal or lower (the pool no longer competes with spinning workers).
- Probe needs the held layers 0-20 (not 0-2): the windows land in layer calls 2 / 8 / 14 while layer 14's and the later engram jobs run, so a 0-2 subset has none. The resident model already holds 0-20 (0 loads).
- Quick accuracy probe (host, no device): /tmp/hw1/acc_check.py. pack + tile bytes are identical under every mask and at 8 / 12 / 24 threads; thread placement touches no data.
- Probe (resident, one load, held layers 0-20; `tests/perf/test_hw1_affinity.py`):
  - Design: 131072, cases 4x2k / 8x1k / single, steady and resumed, 21 rounds, variants off / on / pool / t12 / t8 interleaved (seeded), 630 runs, 0 builds.
  - Live check: the placement read busy = CPUs 0-31, main = 63, pool = 32-62; `on` moved ~230 threads; `off` restored them.
  - Result: **no_gain**. `on` lowers pooled stalls 23.8 -> 15.1 %, but the paired median is +0.49 ms, lookup_pack 3.96 -> 4.84 ms, and the slow layer-call windows stay (39 vs 46 % of runs).
  - 12 / 8 threads: +3.7 / +7.5 ms (DS41-532 / DS41-533).
  - Probe record: results/probes/HW.1.json. Report: results/HW.1_report.md.
- Gotchas:
  - A wrapper test around test_iv1_interleave needs its own `@pytest.mark.timeout`: pytest-timeout's 300 s default killed the first submit.
  - SCHED_IDLE / nice cannot be reverted (RLIMIT_NICE 0, DS41-534), so they cannot be A/B'd within one load.
  - The per-run IV1 lines go to resident/logs/<id>.run0.log, not server.log.
- No gate --check, accuracy suites or ladder were run (the probe said no_gain; owner order 2026-12-05). The orchestrator reverts the change.
- Per-chunk values (rule 20): none. The placement is a per-process host setting, applied when the mode changes (a settings read and a compare per chunk); no device input or program changes.
- Re-run: see results/HW.1_report.md "Re-run".

## HW.2 (fix 1, investigation): the mechanism of the DS41-527 host stall windows
- Report: results/HW.2_report.md. Probe: tests/perf/test_hw2_stall.py (IV.1's interleaved probe plus engram stamps by thread, the native sampler, per-run vmstat / TLB / fault counters, variants via HW2_VARIANTS). Tables: tests/perf/hw2_tables.py --syms.
- Needs the held layers 0-20 because the windows land in layer calls 2 / 8 / 14 while layer 14's engram job runs. The resident model held them, but the runner restarted before each request (DS41-538), so each of the 4 requests (smoke, hw2a, hw2b, hw2c) paid an open and a load.
- Tools: perf_event is closed (paranoid 4, no sudo), so I wrote a signal sampler and read the clock with RDPRU (DS41-537).
- Found:
  - (1) schedutil drops a core to P1 / P2 while its thread sleeps; the main thread and the engram pool then run at 2.30 / 1.50 GHz for ms after each wait (DS41-535).
  - (2) Fetch-queue MMIO stores back-pressured 0.25-2 ms in slow L2 / L8 / L14 calls (DS41-536).
  - (3) The engram upload holds the mesh API mutex (`enqueue_write_shards`), and L0's dispatch waits on it. The main thread sleeps in `__lll_lock_wait`; it does not spin behind workers, which are parked 96-98 %.
  - (4) Rare late lookups. They are not compaction: 0 migrations in slow-lookup runs.
- Ruled out: L3 eviction. Main thread alone on one CCD: stall rate 26.2 vs 26.2 %.
- Prototype (probe only, not shipped): uclamp_min 1024 on every thread (`uca`). Interleaved 21 rounds x 4 cells:
  - walls -0.7..-3.0 ms a cell (16-18 / 21 rounds faster);
  - lookup_pack 4.69 -> 3.61 ms;
  - device L1 -> L2 8.12 -> 6.73 ms;
  - stall rate 25.0 -> 17.9 %.
  - Main thread only (`ucm`) is not enough.
  - Proposed perf task: Setting HOST_UCLAMP applied at load to every thread. Owner alternative: governor `performance`.
- Per-chunk values (rule 20): none. Probe-only changes in tests/perf; uclamp / affinity are process thread attributes, set before each run and reset after.
- Re-run: see results/HW.2_report.md "Re-run".

## UC.1 (perf 1): HOST_UCLAMP, uclamp_min 1024 on every thread (HW.2 fix, DS41-535)
- Expected saving per chunk (before the probe): host -0.7..-3.0 ms of wall a chunk (hw2c: walls -0.7 / -3.0 / -1.5 / -2.6 ms in
  4x2k / single, steady / resumed; lookup_pack 4.69 -> 3.61 ms; stall rate 25 -> 18 %); device time per program 0 (no
  device change; the device's idle wait at layer 1 shrinks, L1 -> L2 8.12 -> 6.73 ms in hw2c). The 1M cells and 8x1k
  were not in hw2c: expected the same absolute host gain (the host part does not scale with history).
- Probe plan: (a) tests/perf/test_uc1_host_clamp.py (host only: checks + the engram C++ pack after a blocking sleep,
  on / off interleaved); (b) tests/perf/test_hw2_stall.py with HW2_VARIANTS=hcoff,hcon (the shipped switch, call-time,
  one load). Needs the held layers 0-20 because the stall windows land in layer calls 2 / 8 / 14 while layer 14's
  engram job runs (HW.2); fewer layers would not run the code path the clamp acts on.
- Done:
  - Setting HOST_UCLAMP (default on, call-time).
  - tt/host_clamp.py `ensure()`:
    - called at model load (TtDS41Model.__init__), at every begin_chunk / begin_packed and in hooks.batch_call_apply;
    - unchanged value: a compare; changed value: one sweep of /proc/self/task.
  - on: sched_setattr util_min 1024 (KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN), each thread's previous util_min
    kept. off: every thread back to that value.
  - The engram C++ pool workers and the chain thread set the clamp on themselves at start
    (tt/csrc/engram_host.cpp apply_uclamp_self + set_uclamp_min, pushed by engram_host_cpp.build).
  - Fail-soft: one RuntimeWarning if the kernel refuses.
  - HW.2's probe takes variants hcoff / hcon (the shipped switch through packed_common.switch); they do not mix with
    ucm / uca.
- Probe result (pays, small):
  - Op level: the engram C++ pack after a blocking sleep 0.49 -> 0.42 ms (5 ms) and 0.70 -> 0.55 ms (30 ms).
  - Model level, 12 cells x 21 rounds: on faster 143/252 rounds (p 0.037), median -0.28 %.
  - Lookups -22 %. Stall rate not reduced (21.0 -> 24.6 %).
  - Details: results/UC.1_report.md, DS41-539.
- Decisions:
  - The Python sweep uses ctypes: it runs once a switch, never per chunk.
  - Native only where the threads are native (the engram pool / chain thread start lazily).
  - No /proc rescan per chunk: new threads inherit the clamp from their creator.
- Gotcha: DS41-538 again. The runner restarted the process before the accuracy request.
- Per-chunk values (rule 20): none. ensure() reads one setting and compares it; nothing reaches the device.
- Re-run: see results/UC.1_report.md "Re-run".
- Accuracy and gate (switch on):
  - `measure --part test`: 7 / 7 rc 0.
  - `gate UC.1 --check`: all 11 units rc 0, every threshold ok (determinism_max_abs_diff 0, builds 0).
  - FAIL only on the F339 isolation reach (DS41-540):
    - host_clamp._restore / _fail / applied (the off side, fail-soft) are never run by units that run the shipped on;
    - the native engram_host.cpp change needs `isolation_reach` in tasks.yaml.
  - Not hidden by restructuring; that would also have voided the 11 passes.
  - Added tests/perf/test_uc1_host_clamp.py with ISOLATION_TEST = True. It reaches all three and forces the
    fail-soft path with a value the kernel refuses (EINVAL); passes on the runner.
  - Needs the overseer:
    - add `UC.1#test_uc1_host_clamp` to UC.1's gate;
    - add `isolation_reach: [models.demos.deepseek_v41_flash_d_p.tt.engram_host_cpp:build]` (hit at every engram
      load; it pushes the value into the C++ pool / chain-thread hook).

## EC.1 (perf, attempt 1): IDS_READ_EARLY, read a chunk's ids before the device reaches it (IV.1 fix 2): not built

- Expected saving, written before any code: serving 0 ms device and 0 ms host, because the serving call already
  starts with CQ 0 idle (below). b2b walls: -1.5..-3.5 ms a chunk per IV.1, but only through an unsafe read (below).
- Read: DS41-526 (the wait), DS41-412 (second-CQ idea for the uploads), DS41-512 / DS41-513 (the chain and its
  wait), the serving runner (common/prefill/runners/prefill_runner.py, runner_utils.py), the contract doc.
- Why no change (details in results/EC.1_report.md, DS41-541):
  - 1 CQ only. Spec device_params (read-only here) and tt-d-gen's `open_mesh_device` set no `num_command_queues`.
  - A CQ 1 read must wait for a CQ 0 event recorded at the call. In serving, a CQ 0 op writes the input
    (`inbound_socket_service_sync`). That event fires after the previous chunk, the same time as today's read.
    Skipping it is correct only because the walls write their inputs before the clock: test traffic only (rule 20 d).
  - The host does not hold the ids in serving: they arrive through the H2D socket into device DRAM.
  - Serving: `_socket_next` reads the drained metadata blocking before every forward. CQ 0 is idle at every call, so
    IDS_READ_ASYNC's read does not wait there (IV.1 synced: host in L1 3.4-5.2 ms vs b2b 23.8-41.1).
- No device run (rule 22: IV.1's recorded synced / b2b split answers the question). No Setting added, no code
  touched.
- Probe record: not written. `core.probe write --verdict no_gain` refuses a record without on/off numbers, and there
  is no on side to measure. The orchestrator / owner must close the pick.
- Per-chunk values (rule 20): none touched.
- For the owner: an early read needs a contract change. Either the runner gets a second CQ and hands the runtime the
  input write's own completion event, or the runner pipelines forwards. Otherwise the b2b walls overstate serving by
  the synced prologue (1.8-3.5 ms a chunk).

## IL.1 (perf, attempt 1, 2026-12-07): the ring indexer score as transposed tiles, its qk matmul at exact LoFi (INDEXER_QK_LOFI)

- Bytes: meant to stay identical to the HiFi2 path (INDEXER_QK_FIDELITY=hifi2) with INDEXER_QK_LOFI=exact; =on adds
  one bf16 rounding of each head's relu(q.k) (the reference's bf16 einsum), so on is NOT byte-identical by design.
- Expected saving (before measuring), per 8192-token chunk = 3 plain score calls at 256 rows, vs today's committed
  IL.0 (plain LoFi): IZ.1 measured plain LoFi + q 128 at 5681-6086 math cycles a tile, bound by the 32 fp32 relu packs;
  bf16 packs halve the packer bytes (est. 4700-5200 cycles a tile): -0.3..-0.8 ms a call at 1024000 (-1..-2.4 ms a
  chunk), -0.03..-0.06 at 131072 (-0.1..-0.2 ms a chunk). The exact (fp32 pack) form: ~IL.0's speed (same packer
  bound) plus the transpose pass (~150 cycles a tile). Host: 0 (the same launches; two options on the same call).
- Step 0 (FPU question, before kernel work; tests/perf/test_il1_fpu_order_probe.py, stock ttnn.matmul, no model):
  integers exact in both bfp orientations: new order (k in srcB, q in srcA) LoFi == old order (q srcB, k srcA) HiFi2,
  bit for bit, and == float64. With a power-of-two scale per 16-dim block (exponent spread): new LoFi == new HiFi2 bit
  for bit, but new vs old order differ on 17347 / 262144 fp32 outputs (rel 3.3e-8; the new order is closer to float64:
  9266 vs 18828 off). So the products are exact at LoFi in the new order; the FPU's in-tile fp32 sum order follows the
  operand roles. Bit identity with the old HiFi2 path therefore holds only after the bf16 output rounding (fork test:
  0 of 42M scores differ), not in fp32.
- Check plan (iteration time): the fork check needs no model (tests/perf/test_il1_fork_check.py, held mesh: 0 loads);
  the op probe at real shapes uses the held model's TtIndexer only (needs the model's indexer objects: dtypes, ring,
  grid, key layout; BATCH_LAYERS executed = the layers 0-20 load the later model probe also uses).
- What changed: fork ttnn.bringup.ds41.ring_indexer_score options qk_transposed / qk_lofi / qk_bf16 (native C++,
  default off = the program unchanged; CHANGELOG / README / INDEX updated; tests/unit/test_qk_transposed.py). Model:
  setting INDEXER_QK_LOFI (on = transposed + LoFi qk + fp32 relu tiles: byte-identical to INDEXER_QK_FIDELITY=hifi2;
  bf16 = + bf16 relu tiles; off = the path before, INDEXER_QK_FIDELITY decides), call-time (hooks batch_call_settings
  + batch_call_apply). tt/indexer.py qk_mode(), TtIndexer.score_qk (options a call), score_ckc (ATTN_FIDELITY while
  on / bf16). Every ring-score call site passes **score_qk (TtIndexer.scores, packed_glued static + dynamic calls).
  QK_LOFI kinds only (TtIndexer; candidate source and re-index layers unchanged).
- Decisions, measured: (1) operand swap (K-30 bit budget): the products are exact at LoFi (FPU probe; fork test LoFi ==
  HiFi2 transposed bit for bit). (2) The transposed tile is copied to bf16 by the unpacker's transpose into srcA, not
  transpose_tile (fp32 unpack-to-DEST + DEST transpose on the math thread): same bytes, cheaper. (3) Gates: a word-pair
  row expansion in the reader (the first, per-element version made compute wait +270 cycles a tile at 131k). (4) A
  4-deep key CB measured no change (reverted). (5) on = fp32 relu tiles: bf16 relu tiles measured no speed-up (LoFi is
  unpacker-bound, DS41-542) and move bytes; the brief's packer-bound premise (IZ.1, DS41-520) did not hold.
- Bytes: on == HiFi2 path: op 0 / 4.2e9 score bytes and 0 block-max bytes at 1M (0 / 570M at 131k), model 0 / 21 layers
  in 16 cells, stress 0, 0 builds (tests/perf/test_il1_model_probe.py IL1_OFF=hifi2). Determinism: equal bytes twice.
- Probe (results/probes/IL.1.json, pays): owner criterion "bit-identical to HiFi2 and not slower than IL.0": device span
  1M -2..-3.5 %, 131k +0..+4 % (zones); model layers 0-20 device-clock end stamps 1M -0.14..-1.3 ms a chunk in 6 of 8
  cells (+0.2 / +0.35 in 4x1792s), 131k within +-0.3. Report: results/IL.1_report.md.
- Gotchas: (a) the resident runner shares only model test files: the fork test runs through the wrapper
  tests/perf/test_il1_fork_check.py (as IZ.1). (b) The zones probe needs the device profiler at the open, so it ran on
  the safe runner (own open; the resident refuses TT_METAL_* variables) and the resident then yielded: start it again.
  (c) The HS3-based model probe needs another model than BATCH_LAYERS executed op probes (F269: a fresh process, a
  second load). (d) MATH_FIDELITY exists only in the math / unpack threads' builds: a per-op fidelity is a macro used
  inside MATH(...) (compute_indexer_score.cpp QK_FIDELITY). (e) A CPU bfp rounding model can disagree with the device's
  by a step on both device paths alike: anchor byte checks on the device's other path.
- Per-chunk values (rule 20): none touched. The options are program attributes from a setting (hashed; both values'
  programs built once a load); no runtime args added, no host tables, no new launches.
- Core map (rule 18): ring_indexer_score unchanged per role: the score (matmul) cores within max_grid 11 x 10 = 110,
  the gather workers past it or none with keys_gathered.
- Re-run: results/IL.1_report.md "Re-run"; accuracy `PYTHONPATH=$PWD python -m models.demos.common.bringup.orchestrator
  measure --task IL.1 --part test`; gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IL.1 --spec
  $BRINGUP_SPEC --check`.

## HW.3 (fix 1, investigation, 2026-12-07): MMIO back-pressure and the upload mutex (DS41-536 / DS41-527)
- Report: results/HW.3_report.md. Test files only (no model change):
  - tests/perf/hw3_mmio.c / hw3_mmio.py: an in-process GOT hook timing tt-metal / UMD MMIO and CQ calls;
  - tests/perf/test_hw3_stall.py: HW.2's interleaved probe + the hook + device stamps around every upload;
    variants off / um / pm / p8 / wk / wkum;
  - tests/perf/hw3_tables.py.
- Needs the held layers 0-20: the slow calls land in L0 / L2 / L6 / L8 / L14 while L1's and L14's engram uploads run
  (HW.2). Two requests (hw3a, hw3b), one load each, 672 timed runs, 0 builds after warm-up. HOST_UCLAMP on.
- Why a GOT hook: perf_event is closed (DS41-537), and the HW.2 sampler's attribution is what was in question. The
  hook times each call directly, on the probe's clock.
- Found:
  - (1) Fetch-queue stores never stall (q99 0.2 us, max 38 us). DS41-536 was the sampler's attribution (DS41-544).
  - (2) The worker's upload enqueue holds the mesh mutex and all 32 dispatch workers (0.88 ms a 26.8 MB piece, q99
    3.8). It makes the L0 slow calls and, new, the L6 / L7 ones (L14's rows) (DS41-545).
  - (3) L2 / L8 / L14 slow calls: neither MMIO nor uploads (open).
  - (4) Weka's root busy pollers sit on CPUs 1 / 2, where tt-metal pins two chip workers: 28 ms a run of runqueue
    wait (DS41-546).
- Candidates (21 rounds, interleaved, seeded):
  - um (main-thread enqueue at layer starts): removes class (2), slow-call runs 71 -> 29 %, walls +-0.5 %;
  - pm / p8 (8 pieces): +1.0..+1.7 % (p <= 0.006);
  - wk (re-pin the contended workers): their wait 28 -> 0.9 ms a run, resumed cells -2.5..-3.1 ms (14/21), steady
    equal, pooled -0.15 %;
  - wkum: pooled -0.61 % (48/84).
  - Proposed perf task: wk as a Setting (live detection, reversible). Owner alternative: move the Weka cores.
- Knowledge used:
  - DS41-538: every variant in one request.
  - DS41-530: >= 21 interleaved rounds, seeded.
  - DS41-534: affinity is reversible within a load (nice is not).
  - DS41-532: HW.1 had fenced the floating threads, so this targets the pinned workers.
- Gotchas:
  - `issue_queue_reserve` returns a pointer; a void hook segfaulted the first submit and the runner died.
  - The resident runner wants `&&` between runs, not `;`.
  - "dead after 0 s" after `resident start` can be stale (F286); check `resident status`.
  - The hook's clock reads add 1-2 % to the absolute walls (paired comparisons unaffected).
- Per-chunk values (rule 20): none touched. The probe's variants only change who enqueues an upload, when, and in how
  many pieces, plus thread affinity. No runtime args, no host tables, no builds.
- Re-run: results/HW.3_report.md "Re-run". Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate HW.3 --spec $BRINGUP_SPEC --check`.

## WR.1 (perf, attempt 1, 2026-12-07): HOST_WORKER_REPIN, the dispatch workers off CPUs a foreign busy-poller holds (HW.3 wk, DS41-546)
- Expected saving per chunk (written before any code): device 0 (no device input, no program). Host: the two workers
  on the Weka CPUs 1 / 2 wait 28 ms a b2b run in the runqueue (0.9 ms after the move); every parallel_for (upload
  enqueue, mesh-wide dispatch) waits for the slowest worker. HW.3 wk: resumed cells -2.5..-3.1 ms a round (5 chunks:
  ~-0.5 ms a chunk), steady equal, pooled -0.15 %. Expect -0.0..-0.6 ms a chunk, at 131k and 1M alike (host only).
- Needs layers 0-20 (BATCH_LAYERS executed of the walls' probe): the re-pin acts on every parallel_for, including the
  engram uploads at L1 / L14 (HW.3); fewer layers would leave out the uploads the slow worker delays.
- Done:
  - Setting HOST_WORKER_REPIN (default on, call-time) and tt/worker_repin.py `ensure()`.
  - ensure() is called at model load (TtDS41Model.__init__), at every begin_chunk / begin_packed and in
    hooks.batch_call_apply. HOST_WORKER_REPIN is in batch_call_settings and the snapshot refresh.
  - on (only when the value changes) reads the live box:
    - contended CPUs: a foreign thread pinned to that one CPU and >= 50 % on-CPU over 0.25 s (schedstat);
    - our pinned threads that have run, sitting on a contended CPU, are moved with sched_setaffinity;
    - the destination is uncontended and its SMT sibling is uncontended. The least loaded by our pinned threads goes
      first, one moved thread a CPU.
  - off: back to the original CPU.
  - Fail-soft: one RuntimeWarning, nothing moved, no retry.
  - On this box: Weka on CPUs 1 / 2, workers moved to 58 / 39. The scan takes ~0.35 s at load.
- Decision (DS41-548): the destination rule differs from HW.3's prototype.
  - The process pins a thread to every CPU 0-63. Right after the mesh opens: workers 0.3 ms, the 32-63 threads
    0.02-0.09 ms on-CPU.
  - So neither "ticks > 50" nor "no pinned thread of ours on it" works at load. The rule is least-loaded and
    uncontended instead.
- Gotcha (DS41-547): after a resident reload, `from ..tt import X` returns the purged old module.
  - The probes now use importlib.import_module: test_wr1_worker_repin._wr, test_hw3_stall,
    test_iv1_interleave's `_pc` reload.
- Probe (results/probes/WR.1.json, pays, small; results/WR.1_report.md):
  - Op: an upload piece, +0.03 ms paired (10/21), no signal in an idle loop.
  - Model (12 cells x 21 rounds, rpoff / rpon, one load, 0 builds):
    - the moved workers' runqueue wait drops from 15-37 to 0 ms a run;
    - all threads' wait drops 39 -> 8 ms (resumed) and 19 -> 3 ms (steady);
    - steady cells are faster in 6/6 (-0.05..-0.77 ms a chunk, 78/126 rounds);
    - resumed cells are neutral (61/126; 8x1k 131k +3.9 ms, single 131k -2.15);
    - pooled median -0.13 %, 139/252 rounds faster, stall rate 21.0 -> 24.6 %.
- For the overseer: add `WR.1#test_wr1_worker_repin` (ISOLATION_TEST) to WR.1's gate, as UC.1's (DS41-540).
  - The shipped-on units never reach worker_repin's off path, restore or fail-soft.
- Per-chunk values (rule 20): none. ensure() reads one setting and compares it. Nothing reaches the device, no program,
  no runtime arg.
- Core map (rule 18): no op added or changed.
- Re-run: results/WR.1_report.md "Re-run". Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1
  --spec $BRINGUP_SPEC --check`.

## WR.1 (perf, attempt 2, 2026-12-07): resumed after the node loss
- Attempt 1 was cut at 08:46 by a node loss during its gate check (supervision), not by its probe. Its edits are in
  the tree unchanged: tt/worker_repin.py, the call sites, the Setting, and the tests.
- Expected saving per chunk: as in attempt 1 (device 0; host -0.0..-0.6 ms a chunk).
- Probe: not re-measured (owner 2026-12-06 reuse: same code). Attempt 1's record was re-written for attempt 2 with
  core.probe write (results/probes/WR.1.json, pays).
  - The box state was rechecked with a host-only scan: busy_foreign_cpus() = [1, 2] (wekanode 99 %).
- results/WR.1_report.md was gone after the restart. It was rebuilt from attempt 1's raw records
  (/scratch/$USER/wr1/wr1a.json.gz, tests/perf/wr1_tables.py) and its probe record.
- The gate still lacks `test_wr1_worker_repin` (ISOLATION_TEST), unlike UC.1's. tasks.yaml is not ours to edit, so
  this is repeated for the overseer.
- Per-chunk values (rule 20): none (ensure() is one settings read and a compare a chunk).

## WR.1 (perf, attempt 4, 2026-12-07): re-apply per owner, gate only
- The overseer stopped attempt 3 (OV-131: host memory reserve lowered to 25 GB). The tree still holds attempt 2's
  change unchanged (re-applied in attempt 3): tt/worker_repin.py, HOST_WORKER_REPIN (default on), the call sites in
  tt/model.py / hooks.py, tests/perf/test_wr1_worker_repin.py (ISOLATION_TEST, BATCH_SHARED).
- Expected saving per chunk: device 0; host -0.0..-0.6 ms (steady), as recorded in attempt 1.
- Not re-measured (owner 2026-12-07): probes/WR.1.json re-written (pays) from attempt 3's record's numbers.
- Fixed DS41-548 (lacked a Cause:; that failed attempt 3's knowledge check).
- Per-chunk values (rule 20): none. Core map (rule 18): no op added or changed.
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1 --spec $BRINGUP_SPEC --check`.
- Gate (first try) failed only on F339 isolation reach: the per-chunk `worker_repin.ensure()` lines in
  TtDS41Model.begin_chunk / begin_packed were reached by no isolation test (UC.1's gate had the packed suites; WR.1's
  has only the unit test). Fix (test only, the call sites stay where they are): test_wr1_worker_repin.py calls the real
  begin_chunk / begin_packed on a stand-in model that raises at its first attribute read (right after the ensure) and
  checks each one applies on (moves the worker) and off (restores it). No model load.
- Host memory: the safe runner's reserve defaults to 40 GiB (core/hostmem.py RESERVE_GB_DEFAULT); OV-131's 25 GB is
  `BRINGUP_HOST_MEM_RESERVE_GB=25` on the gate command (39.7 GiB was left, so 40 refused the run).
- Gate --check: PASS (determinism_max_abs_diff 0.0; isolation reach 21 changed functions, all reached). The unit's
  upload piece in this run: enqueue off 0.558 / on 0.509 ms, paired -0.053, on faster 18/21 (not a probe record).

## WR.1 (perf, attempt 5, 2026-12-07): re-apply per owner, gate only
- The tree held attempt 2's change (tt/worker_repin.py, HOST_WORKER_REPIN default on, call sites in tt/model.py /
  hooks.py, tests/perf/test_wr1_worker_repin.py ISOLATION_TEST + BATCH_SHARED); not redesigned, not re-measured.
- Expected saving per chunk (recorded, attempt 1): device 0; host -0.05..-0.77 ms steady, resumed neutral.
- probes/WR.1.json re-written (pays, attempt 5) from results/probes/WR.1.attempt1.json's numbers.
  results/WR.1_report.md is not in the tree any more (the revert removed it); the attempt-1 record holds the numbers.
- Attempt 4's agent process was still alive during this attempt. Its gate run (wr1gate4b) FAILED isolation reach
  (DS41-549). It then changed the unit test (stand-in model through begin_chunk / begin_packed) and re-ran the gate
  (wr1gate4c): PASS WR.1, determinism_max_abs_diff 0, isolation reach OK, 2 device opens. That run used the code now
  in the tree and the attempt-5 probe record. This attempt started no device run of its own.
- Per-chunk values (rule 20): none (ensure is a settings read + compare per chunk). Core map (rule 18): no op added.
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1 --spec $BRINGUP_SPEC --check`.

## SB.1 (fix 1, OWNER 2026-12-07, measurement only): why the host stalls started (interleaved on / off of every host-threading change since 12-04)
- Needs the held layers 0-20 (one load) because the stall windows land in layer calls 2 / 8 / 14 while layer 1's and
  layer 14's engram jobs run (HW.2 / HW.3); a smaller piece would not run the code the switches change.
- Report: ledgers/galaxy_8x4-full/results/SB.1_report.md. Test files only: tests/perf/test_sb1_stall.py (probe),
  tests/perf/sb1_tables.py (offline tables). No model change.
- Probe: 6 variants (def; ida = IDS_READ_ASYNC off; cpp = HOST_SETUP_CPP off; uc = HOST_UCLAMP off; rp =
  HOST_WORKER_REPIN off; old = all four off) x {b2b, sync}. Cells 4x2k / single x 131072 / 1024000, 21 seeded rounds.
  1,008 timed runs, 0 builds. Resident runner: 1 device open, 1 model load (smoke, then the full request, 9 min held).
- Result (DS41-550): no change since 12-04 raises the stall rate.
  - b2b stall (own q25): def 9.5 %; ida 19.0, cpp 16.7, uc 10.7, rp 16.7, old 14.3 %.
  - sync: 5.6-9.5 % in every variant.
  - old is +2.2..+4.4 ms a chunk (76 / 84 rounds slower).
  - History: synced walls stall 9-16 % a day since 11-22. b2b timing began with BB.1 (12-06).
- Box: MemAvailable 42-45 GiB in runs, swap 7.8-8.0 / 8 GiB, driver unaccounted 91 GiB, MemTotal 377 GiB (566 until
  11-23). Memory PSI / swap-ins do not mark the stall runs (b2b 22 vs 17 %; clean runs have more swap-ins).
  - The Weka pollers started 12-05 21:00. HS.2's 14:29 probe already stalled 26 % b2b on the pre-12-05 code.
- (c) = (b): HOST_HIDE has no setting (always on since P.78), and the chain thread exists only under IDS_READ_ASYNC=on.
  Unswitched code: HS.3's glued_core refactor. Rebuild-free test: CPU bench of the pre-HS.3 engram_host.cpp (report).
- Knowledge used:
  - DS41-530: interleaved, 21 seeded rounds, stall rate beside the median.
  - DS41-538: every variant in one request.
  - DS41-547: importlib.import_module for host_clamp / worker_repin / ids_read in a resident process.
  - DS41-534: no nice / SCHED_IDLE variant (cannot be undone in a load).
- Gotcha: the run was ~0.5 s a timed run (9 min for 1,008), much shorter than HW.2-style probes with stamps.
- Per-chunk values (rule 20): none touched (test files only).
- Re-run: the report's "Re-run" block.

## LC.1 (fix 2-3, OWNER 2026-12-07, cleanup): qk_bf16 and the plain-LoFi path removed
- Attempt 1 was stopped by the overseer before any change (gate trimmed, OV-132); this attempt did the work.
- Fork ttnn.bringup.ds41.ring_indexer_score: option `qk_bf16` removed (attribute, hash entry, API / nanobind
  argument, the cb_qk bf16 branch in ring_indexer_score_dsa_program_factory.cpp). No kernel code was specific to it
  (the compute kernel reconfigures from the CB formats). CHANGELOG "Option qk_bf16 removed (LC.1)", README, INDEX.md.
  Fork test test_qk_transposed.py: the bf16-tile checks removed, the block-max case on qk_transposed + qk_lofi.
- Model: Setting INDEXER_QK_FIDELITY removed (tt/settings.py, hooks batch_call_settings / batch_call_apply);
  tt/indexer.py: `qk_lofi()`, `_score_ckc_lofi` and the `score_ckc` property gone, `score_ckc` is the ATTN_FIDELITY
  config built once; `score_qk` returns {} (off: the HiFi2 path, as before IL.0) or qk_transposed + qk_lofi (on).
  INDEXER_QK_LOFI values: on (default) / off. Note: before LC.1, off fell back to INDEXER_QK_FIDELITY (default lofi),
  so "off" meant plain LoFi; now off = HiFi2.
- Probes: tests/perf/test_il0_qk_lofi_probe.py deleted (measured only hifi2 vs lofi). test_il1_qk_probe.py: forms
  hifi2 / exact, a byte difference now fails, sha256 of each form's bytes in the json. test_il1_model_probe.py: off =
  INDEXER_QK_LOFI=off (HiFi2). test_iv1_interleave.py / iv1_tables.py: sides INDEXER_QK_LOFI off / on.
  test_iz1_score_zones.py: variant xb removed. REMOVED.md: two rows.
- Bytes before / after (one load, the probe): the HiFi2 call (no qk option) is untouched by the change (qk_bf16 was
  False on it, the same CB format and hash inputs), and the shipped call (qk_transposed + qk_lofi) is compared to it
  byte for byte at 131072 and 1024000; IL.1 recorded the same 0-difference before the change, so the shipped bytes
  are unchanged. Result (resident request 20261207-103451-87eac1, 1 model load): scores differ 0 / 570425344 (131k),
  0 / 4227858432 and block maxes 0 (1M); deterministic; top-512 vs native 0.8527 / 0.8143 on both forms (IL.0 / IL.1
  recorded HiFi2 0.853 / 0.814); sha256 131k 40819916..., 1M 86ce9839... (json /scratch/$USER/lc1/op_probe.json,
  copied into results/LC.1_report.md). Fork checks on the held mesh (test_il1_fork_check.py, 6 tests incl. refusals
  and the default-path block_max_compute): passed. Measured after (resident request 20261207-103451-87eac1, one load, /scratch/dnijemcevic/lc1/op_probe.json):
  131072 scores differ 0 / 570425344, sha256 4081..eff8 both forms; 1024000 0 / 4227858432, block maxes 0, sha256
  86ce..402f both; exact deterministic; top-512 overlap vs native 0.8527 / 0.8143 (limits 0.5872 / 0.4966), as IL.1.
  Fork checks (test_il1_fork_check.py, held mesh): 7 passed (lofi == hifi2 bit for bit on 32 chips, refusals).
- Gate --check: 4 of 5 units recorded PASS (determinism 0.0, no_rebuild, fast tier, chunk8192 reference); served
  isolation PASSED in pytest but was recorded "not run" (DS41-551: the two one-process groups share one plan.json);
  re-run alone with --unit: PASS. All 5 units now PASS on this code.
- Per-chunk values (rule 20): none touched (an option removed; the score call's runtime args are unchanged).
- Core map (rule 18): unchanged.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate LC.1 --spec $BRINGUP_SPEC --check`; the probe:
  resident submit --cmd "<walls env> IL1_N=1 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_qk_probe.py models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fork_check.py".

## LS.1 (fix 1, OWNER 2026-12-07, harness only): the ladder times chunks as tt-d-gen runs them
- What changed:
  - `tests/packed/ladder_common.MetaRead` is tt-d-gen's per-forward metadata read: a uint32 ROW_MAJOR DRAM tensor
    replicated on the mesh, read with `ttnn.to_torch(ttnn.get_device_tensors(t)[0])` as
    `prefill_runner._decode_metadata` reads it.
    - Its size is `prefill_chunk.metadata_size_bytes(segments, token_window=3, cached_prefix=True)`, from DS41-458's
      runner settings: 28 B single, 120 B for 4x2k, 232 B for 8x1k.
  - It is called before every timed forward in four loops: `packed_b2b`, `packed_resumed_b2b`, and
    test_skip_positions' `_b2b_single` and `_b2b_resumed_single`. The tensor is made once per timing.
  - Chains, resumed rounds, 21 runs, q25 and stall rate are unchanged. Every metric name is kept, and the b2b
    metrics now mean the runner pattern (docstrings updated).
- OV-133:
  - The three test modules call `os.environ.setdefault("TT_METAL_SHM_TRACKING_DISABLED", "1")`.
  - New metric `shm_tracking` from `ladder_common.shm_tracking()`: the /tt_device_*_memory mapping in
    /proc/self/maps.
  - DS41-553: in the resident runner only the launch env counts. Export the variable when you submit or run the
    gate; the runner then restarts once.
- Results (131072; details in results/LS.1_report.md):
  - Off runs, 4x2k steady q25: 88.9 / 88.6 / 90.2. 8x1k steady q25: 91.3 / 91.2 / 91.2.
  - Pair q25: 4x2k 177.8-178.4, 8x1k 181.0-182.8.
  - Runs 2 and 3 agree within 0.3 % on every q25, and within 1.0 % on the steady medians.
  - The runner pattern is within ~1 ms of the old queued b2b (DS41-552). Tracking on vs off is not resolvable above
    the run spread.
- Gate: `gate LS.1 --check` PASS. determinism 0, 0 builds after warm-up, 3 device opens (F269 config, the SHM
  restart, determinism's fresh process).
- Per-chunk values (rule 20): none in the model. The harness adds one D2H read per timed chunk, on a buffer made
  before the timing.
- Re-run: `export TT_METAL_SHM_TRACKING_DISABLED=1; PYTHONPATH=$PWD python -m models.demos.common.bringup gate LS.1
  --spec $BRINGUP_SPEC --check`.

## WD.3 (fix 1, 2026-12-07, measurement only): WD.2's split and non-MoE op rows on the current head

- Report: ledgers/galaxy_8x4-full/results/WD.3_report.md. 4x2k steady at 131072 and 1024000, harness + serving entry,
  head 5722a6cfbb2 (IL.0/IL.1/LC.1 exact LoFi, UC.1, WR.1, LS.1 in). Raw: /scratch/dnijemcevic/wd3/wd3.json.gz;
  printed tables /scratch/dnijemcevic/wd3/tables.md (vs WD.1), tables_vs_wd2.md.
- Needs the full 21-layer model (the host / device interplay over the layers, as WD.1 / WD.2). It reused the
  chunk-8192 model PL.11 left on the resident runner: 0 device opens, 0 loads, 89 s of device time. One request with
  WD1_PROF=4 (WD.2 needed two requests: 1 + 3 profiled runs).
- No code or test change. The probe and wd2_tables.py were used unchanged.
- Results:
  - Walls: 131k 89.4 harness / 88.9 serving (WD.2 91.3 / 90.4); 1M 105.3 / 106.9 (110.7 / 110.1).
  - Device: 131k 80.8 / 80.5; 1M 96.0 / 95.7 (WD.2 99.8).
  - Ring score: 826 / 5243 us a call (WD.2 957 / 6443).
  - The harness L1 engram wait is gone: 2.94 -> 0.01 ms (DS41-554, replaces DS41-524's observation).
  - Host prefix: 131k 6.31 / 5.16 ms.
  - attn_residual mhc_post at 131k is 4.14 ms (WD.2 3.67). It has no code change and spreads 3.82-4.42 over runs.
- Gotcha: `TT_METAL_*` inline in `resident submit --cmd` is refused ("not a command of runs that may share a
  process"). Export it in the submit's env (DS41-553); it must match the held process's launch env, or the runner
  restarts.
- Per-chunk values (rule 20): none touched (measurement only).
- Re-run: the report's "Re-run" block.

## MT.1 (fix 1): self-contained model PR maintenance (events binding + kernel_lib copies)

- Events binding: `mesh_event_wait_handle` and its C wait `mesh_event_synchronize_c` moved from
  `ttnn/cpp/ttnn-nanobind/events.cpp` into `ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp` (`bind_event_helpers`), bound
  as `ttnn.bringup.ds41.mesh_event_wait_handle`; events.cpp is `origin/main`'s content again (git diff origin/main: empty).
  Caller: `tt/ids_read.PendingIds` (the engram chain gets the (fn, event) addresses; tt/csrc/engram_host.cpp unchanged).
  DS41-512 / repo_map row updated. Built with ./build_metal.sh (rc 0).
- kernel_lib copies (ds41/common/kernel_lib/README.md, DS41-555): the branch's content, in namespaces
  `ds41_compute_kernel_lib` / `ds41_dataflow_kernel_lib` with a using-directive to main's namespace for the shared
  helpers. Copied: reduce_helpers_compute.hpp/.inl (reduce(), both forms, with its detail; reduce_mean not copied),
  common_types.hpp (NoAccumulation, NoOp), tilize_helpers.hpp/.inl (tilize(), tilize_config, its detail), the device
  mcast: mcast/kernel/mcast_args.hpp/.inl (McastArgs) + pipes/pipe_common.hpp, chain_pipe.hpp/.inl, mcast_pipe.hpp/.inl.
- Includes switched: indexer_score compute_indexer_score.cpp (reduce); rms_norm rms_norm_ttnn_compute.cpp (reduce,
  tilize; `ckl` = ds41_compute_kernel_lib), rms_norm_ttnn_reader.cpp / _writer.cpp (mcast_args); sparse_sdpa
  sparse_sdpa_compute.cpp, embedding tilize_chunked.cpp, rotary compute_rope_chain.cpp, moe_block moe_tail
  owner_tilize_add_compute.cpp / worker_tilize_add_compute.cpp (tilize); moe_block moe_head
  shared_expert_row_dataflow.cpp (mcast_args). MoE: includes and the qualified names only.
- Kept shared (decision, evidence in results/MT.1_report.md): reduce_helpers_dataflow (the branch only adds functions;
  the ds41 kernels call calculate_and_prepare_reduce_scaler / prepare_reduce_scaler, identical on main);
  tilize_helpers_dataflow (no ds41 includer); host mcast/host/mcast.hpp (compiled into ttnn; main only adds a defaulted
  `observers` argument to attach(), empty in every ds41 call, and writes the same wire).
- Check that nothing else differs: the include closure of every ds41 source (results/MT.1_report.md) reaches only
  kernel_lib files identical to origin/main, apart from the two shared ones above.
- Per-chunk values: none touched (headers and a binding move; no op attribute, runtime arg or host transfer changes).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MT.1 --spec $BRINGUP_SPEC --check`.

## IL.2 (perf, attempt 1, 2026-12-07): IL.1's exact LoFi for the candidate source (L20) and the re-index layers 24-36 (INDEXER_QK_LOFI_ALL)

- Bytes: meant to stay identical (scores, L20's block maxes, the candidate pool, every layer) to the HiFi2 path.
- Expected saving (before measuring): the fork's writer epilogues (8-key fp32 max + pin, block bias) read the
  untilized strip in L1, after compute's transposed-back bf16 tile, so no kernel change. IL.1 cut the plain score
  2-3.5 % a call at 1M (DS41-542: LoFi unpacker-bound). L20's call is ~24 ms at 1M (IQ.1, ratio 1, q chunk 32/64), likely
  writer-bound by the fp32 epilogue: expected 0..-0.7 ms a call; re-index calls (bias epilogue) 0..-0.7 ms each x 4.
  Per request's LAST chunk (DECODER_SKIP=decode runs L20's indexer and L21-39 only there): ~-1..-3 ms at 1M, ~0 at
  131k. Non-last chunks (every packed ladder cell, layers 0-20): 0, since the changed calls do not run. Host 0 (the
  same launches; two options on the same call).
- Finding (DS41-556): under DECODER_SKIP=decode (serving, every packed ladder / skip-positions cell, the isolation
  units) the candidate source's indexer and the re-index layers never run in prefill (adapter: last=False every
  chunk; run_layers 0-20). The change reaches DECODER_SKIP off / exact runs only (the accuracy units, the 8192
  reference, a decoder pass). Serving walls are unchanged by construction: PL.11 stands for the on side there.
- What changed: Setting INDEXER_QK_LOFI_ALL (on / off, call-time: hooks batch_call_settings + batch_call_apply).
  tt/indexer.py: `qk_all_mode()`; TtIndexer.QK_SWITCH (the switch a kind reads in `score_qk`); `_QkAllKind` mixin of
  TtCandidateIndexer / TtReindexer: QK_SWITCH = INDEXER_QK_LOFI_ALL and QCHUNK256 a per-call property (on: q chunk 128
  at 256 rows, INDEXER_QCHUNK256's cap; off: the old 32 dynamic / 64 single). Every call site already passes
  `**ix.score_qk` and reads `ix.QCHUNK256` (TtIndexer.scores, packed_glued static + dynamic, _ranges_qc). No fork
  kernel change: the writer epilogues (8-key fp32 max + pin, block bias) read the untilized strip of the
  transposed-back bf16 tiles. Fork test test_qk_transposed.py case 6 (both epilogues on the transposed LoFi path);
  fork README / CHANGELOG / INDEX updated.
- Bytes: identical. Op (tests/perf/test_il2_qk_probe.py, held L20 indexer, dynamic glued call): 0 bytes differ in
  scores and block maxes, every chip, 131072 / 1024000, single / 4x2k / mid, q 32 / 64 / 128, deterministic. Model
  (tests/perf/test_il2_model_probe.py, DECODER_SKIP=off, every layer's output sha1, off vs on): layers 0-25 0/26
  (4 cells), 40 layers chunk 8192 0/40 (single and 4x2k at 131072 / 1024000), 40 layers chunk 5120 0/40 (single at
  131072 / 1024000); 0 builds after warm-up in every cell. Fork check (test_il1_fork_check.py, held mesh): 6 passed.
- Speed (sync wall a call, op): candidate 131k 3.63 -> 3.37, 1M 23.0 -> 19.8 (-14 %); re-index 2.83 -> 2.35, 22.1 ->
  17.5 (-21 %). HiFi2 at q128 alone is slower at 1M (DS41-557): the gain needs both. Model, device end stamp a chunk
  (off -> on): 40 layers 8192 single 182.69 -> 182.11 / 294.49 -> 286.16 (131k / 1M), 4x2k 188.08 -> 185.98 /
  302.22 -> 289.99; 5120 single 132.41 -> 131.15 / 194.21 -> 185.78. Probe record results/probes/IL.2.json (pays,
  layers 0-25 cells).
- Gotchas: (a) L20's `_kbuf` is empty on a decode-skip load (no setup): the op probe sizes T as IQ.1 (a 1M slot in
  whole stripes). (b) The served runtime's last layer is KV-only (kv_only_last_layer): layers 0-25 to run L24's
  indexer. (c) DECODER_SKIP=off refuses a chunk whose window carry another cell overwrote: fresh KV a cell. (d) A
  model probe at 5120 needs max_seq in whole 5120 chunks (the deployment's 1044480), not the 8192 ladder cap.
- Isolation (F339): the gate's isolation units run DECODER_SKIP=decode; they reach `score_qk` (every plain indexer
  call) and `_QkAllKind.QCHUNK256` / `qk_all_mode` (L20's construction at load), not the changed calls, which serving
  never runs. No isolation test covers the decoder layers under DECODER_SKIP off (before this change too).
- Per-chunk values (rule 20): none touched. The options and q chunk are program attributes from a setting (hashed,
  both values' programs built at warm-up: 0 builds); no runtime args, host tables or launches added.
- Core map (rule 18): ring_indexer_score unchanged per role: the score (matmul) cores within max_grid 11 x 10 = 110;
  q chunk 128 lights all 110 at 256 rows (IQ.1), gather workers past it or none (keys_gathered).
- Re-run: probes `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<walls env>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il2_qk_probe.py"`;
  model: `<walls env with DS41_DECODER_SKIP=off> IL2M_LAYERS=40 ... tests/perf/test_il2_model_probe.py` (BRINGUP_CHUNK
  unset for 5120); accuracy `python -m models.demos.common.bringup.orchestrator measure --task IL.2 --part test`.

## MO.1 (perf, attempt 1): main's latest MoE (#67451, #68418, #67593 / #67595 parts) ported into ttnn.bringup.ds41.moe_block

- Expected saving a chunk (written before the model-level probe; the op checks ran first): device -1.5 to -3 ms at
  8192 (the "experts" section is 34.7 ms at 131k / 32.6 at 1M, WD.3 4x2k): #67451 on the flat routed expert (forwarding
  depth 6 on entries of 6+ row tiles, x per row pass, VC 3 for x, trailers by turns; DS41 has 12 experts a chip and
  half-width units, so "1 read in flight" and the start-up cap do not apply) and #68418's cheaper combine port-writer
  loop at 2 pieces a row (DS41 runs 6208 B payloads: every row is split; GLM-5.3 2-piece combine 1599 -> 1400 us).
  Host ~0 (no launch added or removed; the combine and dispatch stay one program a mesh).
- Needs the full 21-layer load (layers 0-20, DECODER_SKIP=decode) for the model probe because its off side is WD.3's
  record of the same load and cells (tests/perf/test_wd1_chunk_time.py) and the gate's units reuse that load.
- Taken from main (git log df3639eede3..origin/main -- .../experimental/moe_block): f5150b88a56 (#67451), e2f4dec3817
  (#68418), 8d386b87371 / 0ca592301f0 (build against this tree: get_device_properties, Program(device, desc) exist).
  Not taken: 5a110567cd8 (#66116; needs ttnn/tensor/tensor_utils.hpp; no behaviour): reverted (patch -R) from the
  "theirs" copy before merging.
- Method (scripts /tmp/mo1_sync, not kept): mech.py = `git archive <sha> ttnn/cpp/ttnn/operations/experimental/moe_block`
  into a fake root, fork_op.rewrite (mns ds41, name moe_block) + isolate_namespaces("bringup::ds41") +
  fix_relative_includes, then the hand fixes `tt::tt_metal::bringup::ds41(::distributed)` /
  `tt::tt_metal::distributed::bringup::ds41` -> `tt::tt_metal(::distributed)`, `ckernel::sfpu::bringup::ds41` ->
  `ckernel::sfpu`, and clang-format 19.1.4 (pre-commit's binary under ~/.cache/pre-commit) on every C++ file (DS41-559).
  Checked: the base copy (df3639eede3) differs from the fork only by its deltas. Then `git merge-file --diff3` fork /
  base / theirs per file changed upstream: 25 clean, 7 conflicts: flat plan include (kept the stand-in + main's
  mesh_device_properties include), program factory x pieces (main's + x_min_piece_bytes as a size filter on main's
  candidates), gate_up_compute (main's loops; kWT into matmul_x_block / _short), and the split-rows files (main's text
  wholesale, then the dispatch error string's op name). host/moe_weights.py (main's FLAT_PACKING_FIELDS /
  same_packing, Python-only) merged cleanly, then reverted: the first gate --check passed every unit's metrics but
  failed F339's isolation reach on same_packing / FlatRoutedExpert.__init__ - the model never builds FlatRoutedExpert
  (the adapter's _ROUTED_PACKING keys the packing), so that hunk is dead code for DS41; the gate ran again.
- Split rows: retired (main's #68418 does 2 x 5120 B at 6208 B, the trailer with the last piece: the same split). The
  head's fp32-tile payload check stays (main has none).
- x_min_piece_bytes vs #67451's x path: at DS41's shapes the plan has row passes (MT 2, RP 1), the x block is 8704 B and
  main sends one piece a row tile; min8k picks the same 1 piece (program log "1 pieces a block, 6 in flight for
  schedule entries of 6+ row tiles, else 3"). Op level 0 vs 8192 within 0.08 %, bit-identical (DS41-558): main's
  path is the one that runs either way; the option and EXPERT_X_PIECES stay (owner may retire them).
- Weight cache: test_p17_moe_plan on the new build: packing key pe43c82f09b5 at 8192 / 5120 (unchanged): no rebuild.
- No switch for the old behaviour: a C++ sync, the A/B off side is the committed code (ab.before); the probe's off
  sides are P1.7's op record and WD.3's model record of the same tests (one build cannot hold both kernels).
- Op checks (resident runner, mesh only, 0 loads, 1 device open for the C++ change): test_p17_moe_block_fork PCC
  0.99419 / 0.99415 / 0.99415 at 2048 / 5120 / 8192 (= P1.7), 5/5 repeats bit-identical each, rows split at 6208 B, no
  hang; test_p17_x_pieces flat op M 64/256/512/1024 0.541 / 0.721 / 1.337 / 2.571 ms (P1.7: 0.545 / 0.764 / 1.434 /
  2.748). test_p17_x_pieces fixed for DS.4 (ad._ForkMoEBlock -> tt/moe_block.MoEBlock) and its stale pieces predictor
  relabelled (pieces_pre_mo1_rule).
- Model probe (test_wd1_chunk_time, layers 0-20, 4x2k steady, WD1_PROF=2 FINE=0 RTL=0; off = WD.3): device 80.79 ->
  79.76 (131k), 96.00 -> 95.60 (1M); routed_experts_combine -0.90 / -0.78 ms; wall 89.42 -> 89.55, 105.25 -> 105.65
  (flat). Host enqueue +5 ms both cells is the process env (no TT_METAL_SHM_TRACKING_DISABLED in the restarted
  runner, DS41-553), not the change: the MoE ops' host times are flat. results/probes/MO.1.json (pays; "MO.1 is not a
  perf pick; nothing reads its probe record").
- Core map (rule 18): unchanged (routed 48 + 32 = 80 matmul cores; head 88 / 110).
- Per-chunk values (rule 20): none touched; row pieces / header count are compile-time from the payload at open.
- Gotcha: the restarted resident process (C++ change) runs without TT_METAL_SHM_TRACKING_DISABLED / the 25 GB host
  reserve unless the supervisor was started with them: compare host times only within one process env.
- Re-run: op checks `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "P17_CHUNKS=2048,5120,8192
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_p17_moe_block_fork.py"`
  (likewise test_p17_x_pieces.py, test_p17_moe_plan.py with P17_PLAN_DUMP=<json>); model probe: WD.3's re-run command with
  `WD1_ENTRY=harness WD1_PROF=2 WD1_FINE=0 WD1_RTL=0`, tables /tmp/mo1_sync/cmp2.py logic (per-op device from recs);
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MO.1 --spec $BRINGUP_SPEC --check`.

## WD.4 (fix 1, 2026-12-07, measurement only): WD.3's split and non-MoE op rows on the head with MO.1

- Report: ledgers/galaxy_8x4-full/results/WD.4_report.md. 4x2k steady at 131072 and 1024000, harness + serving entry,
  head aae21931bb4 (MO.1 MoE port in). Raw: /scratch/dnijemcevic/wd4/wd4.json.gz; tables /scratch/dnijemcevic/wd4/
  tables.md (vs WD.1), tables_vs_wd3.md; host rows /scratch/dnijemcevic/wd4/host_rows.py (mark durations and engram
  job times; reproduces WD.3's host rows from wd3.json.gz).
- Needs the full 21-layer model (host / device interplay over the layers, as WD.1-WD.3). The runner was stopped: one
  request, 0 device opens, 1 load (130 s), 128 s of cells. No code or test change.
- Results: walls 88.0 / 90.0 (131k harness / serving), 105.4 / 105.6 (1M); device 79.6 / 79.7 and 95.8 (1M serving
  101.1 median: 3 of 4 runs booked mesh_partition, K-83 / DS41-506; clean run 95.7). The device drop at 131k (-1.1 ms)
  is the experts section (MO.1: -0.6..-1.0 ms); no non-MoE row moved by code.
- Gotchas: (1) wd2_tables.py labels the new record's column "WD.2" whatever run it is. (2) Its serving rows compare
  against the reference record's harness cell (WD.1 has no serving cell). (3) `resident start` may print "dead after
  0 s" while the supervisor is still opening the mesh; `resident status` then says "starting".
- Per-chunk values (rule 20): none touched (measurement only).
- Re-run: the report's "Re-run" block.

## MG.1 (perf role, attempt 1, 2026-12-14): merge of green main 05a10441d31 (d51c8e8e72d): rebuild, fix breaks, full gate

- Expected saving a chunk (written before any device run): none intended. A merge, not a perf pick: device 0 +- 1 ms
  (main's MoE / LLK / dispatch changes since 11-30 are not ported into the ds41 forks here; the stock ops the model
  still calls may move a little), host 0 +- 2 ms. The probe checks for a regression, not a gain.
- Needs the full 21-layer load (layers 0-20, DECODER_SKIP=decode) for the model probe because its off side is WD.4's
  record of the same load and cells (tests/perf/test_wd1_chunk_time.py, no model code changed since WD.4: git diff
  aae21931bb4 4dfab5a6150 -- tt ttnn/ttnn/bringup ttnn/cpp is empty) and the gate's units reuse that one load.

## MG.1 (perf role, attempt 2, 2026-12-14): build of the merged tree + ONE case (8192 golden, 4x2k at 1M)

- Kept from attempt 1: the build (./build_metal.sh EXIT 0, no `error:` in /tmp/mg1/build1.log, _ttnn.so 14:10 after
  the merge commit 14:03; submodules umd 16c7199c2 / tt-cluster-descriptors aa1c279a5 = the tree's gitlinks) and the
  #65815 fix (`SrcA`/`SrcB` -> `p_srcs::` in ds41/sparse_sdpa and legacy sdpa kernels; JIT kernels, not ninja).
  Deprecations (#66116, #66282, #67593...) are warnings only (CMakeLists.txt -Wno-error=deprecated-declarations).
- Expected saving a chunk: none (a merge, not a pick; ab_mode none, no probe record needed): device 0 +- 1 ms, host
  0 +- 2 ms vs PL.13; identical err values expected (no model code changed since MO.1).
- Needs the full model load because the one case is the full-model golden check and the 4x2k wall at 1M (both units
  share one load through the gate).
- Gate --check (1025 s, one load for the walls + one for the golden/determinism): every metric ok; 148 of 148
  err / top5 values of the 8192 golden check bit-identical to MO.1 (err_final_hidden from0 0.1387470026021835, last
  0.13377364837023156, top5 1.0); 4x2k @ 1,024,000 b2b 106.8 ms / 76.7k tok/s (PL.13 109.7, MO.1 109.2), resumed
  103.9 ms, device 95.74 ms (MO.1 95.94), 0 new programs; determinism 0.0. Verdict FAIL only on F339 isolation reach
  (no isolation test in the reduced gate; DS41-560): owner decides waiver vs adding test_served_isolation.py.
- Per-chunk values (rule 20): none touched (enumerator rename in kernels).
- Report: results/MG.1_report.md; non-model: results/NONMODEL_inventory.md (legacy sdpa fork kernels).

## MG.2 (perf role, attempt 1, 2026-12-14): merged tree's full check (kernel-library sanity group + full model gate)

- Expected saving a chunk (written before any device run): none. A full check of the merge, not a pick (ab_mode none:
  core/probe.is_perf_pick is false, no probe record needed or written). Expected device 0 +- 1 ms and host 0 +- 2 ms
  vs PL.13 / PL.14 on 20bac00bffe (MG.1: 4x2k @ 1M device 95.74 vs MO.1 95.94, wall 106.8 vs PL.13 109.7).
- Needs the full model load because the gate is the model's full gate (every ladder cell, isolation, determinism);
  no code changed since MG.1 (ccb52cbdf05), so no piece answers it.
- Gate run 1 (merged tree as committed): every model unit passed; the sanity group failed with
  `9 failed, 1482 passed, 6 skipped, 49 deselected`, all in `toy_reduce_partial[reduce_w__*partial*]` (MAX, row
  reduce, partial width): each returned the 99.0 padding fill.
- Diagnosis (DS41-561): main #60736 (018da2428e9, BH fast reduce) unpacks only scaler face 0 for MAX REDUCE_ROW
  (llk_unpack_AB_reduce.h `per_face_scaler = REDUCE_COL`). The branch-only partial scaler masks columns 16-31 in faces
  1/3, so that mask is lost. Main has no partial row-scaler callers, so main itself is unaffected.
- Fix (NON-MODEL, results/NONMODEL_inventory.md): BH LLK template flag `per_face_row_scaler` (default false) on the
  unpack/math reduce init plus the BH llk_api wrappers. kernel_lib `reduce_init_partial_row_scaler` sets it only for
  partial MAX REDUCE_ROW calls (after reduce_init and after an accumulator reload). Decision: opt-in rather than
  changing #60736's default, so main's faster path and every model kernel stay as they were (the ds41 sparse_sdpa
  relies on the reduce MOP; the comment is in llk_math_reduce.h).
- Gate run 2: PASS, all 12 units. Sanity `1491 passed, 6 skipped, 49 deselected` (Blackhole Galaxy, one chip;
  Wormhole unverified until CI). The 306 err/top5/determinism values are bit-identical to MG.1. Every ladder b2b
  cell is 0.2-2.0 ms faster than PL.13, with 0 new programs. Report: results/MG.2_report.md.
- Per-chunk values (rule 20): none touched (JIT LLK / kernel_lib init, default off on every model path).
- Gotchas: (1) the sanity group rewrites tracked report.md files under tests/ttnn/unit_tests/operations/examples and
  ttnn/ttnn/operations/examples; restore them with git checkout after a run (they are outside the task's paths).
  (2) Any tree change reruns every unit (code key = whole tree), and the gate runs the model units before the sanity
  group, so a sanity-group fix costs the whole gate again (~2 h 15 min).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MG.2 --spec $BRINGUP_SPEC --check`.

## SP.1 (perf role, attempt 1, 2026-12-14): ds41 sparse_sdpa onto main's sparse_sdpa @ 05a10441d31

- Expected saving a chunk (written before the first device run of the new code): device -1 to -2 ms (the compressed
  layers' ROW_BFP4 sparse_sdpa, ~0.45 ms a call (DS41-378) x the compressed layers of a chunk, -5 to -10 %: main's
  QK / PV / SALAD batches over DEST columns, the q_groups == 1 exp on MATH, the split first-Q fetch; main's sink-free
  normalize and its KV staging (scaled-FP8 only) do not apply to DS41's calls, which all carry a sink); host 0 (same
  launches, same program count).
- Needs no full load for the op probe: tests/perf/test_sp1_sdpa_probe.py is mesh-only (BATCH_SHARED, synthetic DS41
  shapes); the ladder cells need the model because the walls are model-level (MG.1's ladder is the 'before' side).
- Method (DS41-559): `git archive` of stock sdpa at d8954a394ca (base) and 05a10441d31 (main) into /tmp/sp1/{base,theirs},
  each through fork_op.rewrite + isolate_namespaces("bringup::ds41") + fix_relative_includes (script /tmp/sp1/rw.py,
  not kept). The base copy equals the fork on every file the fork never changed, so `git merge-file` per file was
  exact: 2 clean, 9 with conflicts; resolved by taking main's file and porting each fork delta by hand.
- Decisions: (1) main's `sparse_sdpa::tuning` un-nested (DS41-563). (2) A per-chunk K CB on main's template-CB
  matmuls: UNPACK from the runtime CB, MATH with cb_k_in's geometry (DS41-562; replaces the fork's full_tiles variant
  in sdpa_streaming_common.hpp, DS41-414). (3) The request struct got a `window` word (TOPK / WINDOW), set on every
  request (send_gather_request writes every field: DS41-425's lesson). (4) Writer accessors: out, kv, sink, q (main),
  then the window; the staging xy words after the last accessor. (5) KV staging left scaled-FP8 only (DS41-564,
  hot131k). (6) The precision-only options (high_precision, fp32_output, fp32_scores, bf16_probs) dropped with their
  fork test: no caller since FIX.8, and main rewrote the code they patched; the output is BF16 for every q (main).
- Gotchas: (1) one build per side: the resident runner restarts on any C++ / kernel change (a device open each); the
  off side = `git stash push -- ttnn/ttnn/bringup/ds41/sparse_sdpa` + move the new untracked sparse_sdpa_tuning.hpp
  away + ./build_metal.sh, and back. Never leave sources and the built .so on different sides (the runner would JIT
  the new kernels against the old host code). (2) `resident submit --cmd` joins runs with `&&`, not `;`. (3) The
  commit-hook run (pre-commit stashes unstaged changes) lost an untracked results/*.md once: write reports after it
  or re-check they exist.
- Probe: results/probes/SP.1.json (pays): op -3.1 to -4.1 % a compressed-layer call, -1.5 % window-only, every
  output bit-identical to the committed fork; model (layers 0-20, 4x2k steady) device 79.28 -> 79.26 / 96.69 -> 96.01,
  wall flat. results/SP.1_report.md has the delta table and both tables.
- Core map (rule 18): unchanged: the op's reader / writer / compute on max_grid 11 x 10 = 110 cores (matmul on all
  110, as before); main's staging multicast is not built for DS41's formats.
- Per-chunk values (rule 20): kv / window / q / index / output addresses and KV_ROWS are common runtime args refreshed
  on a cache hit (main + the fork's window slot); the lane map is a runtime value (kv_lane_map_runtime); main's new
  program-key words (k_slabs, stage_pages, block_shift) are 0 for every DS41 call, so no program per position.
- Re-run: op probe `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "SP1_SIDE=new
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp1_sdpa_probe.py"`;
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SP.1 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS, all 11 units (~70 min; the deep sweep 33 min). 305 / 306 accuracy metrics bit-identical to
  MG.2 (determinism_s differs: a duration); device -0.34 ms a chunk mean over the 16 ladder cells, walls in noise,
  0 new programs. Ladder side by side with MG.2 in results/SP.1_report.md.

## MO.2 (perf, attempt 1, 2026-12-14): main's MoE head (#68566) + #66734 / #66282 parts ported into ttnn.bringup.ds41.moe_block

- Expected saving a chunk (written before the first timing): device -0.4 to -1.0 ms (moe_head ~0.6-0.9 ms a MoE layer
  x 20 layers; #68566 is -3..-7 % on GLM-5.3 / K3 heads at 6-7 KB payloads: half-sync DEST lets the packer overlap
  the next window, deferred relay finishes free the 2nd row chunk's gate / up (DS41's 8192 head has 2 row chunks),
  port groups of up to 8 packets at the 6208 B payload, logits in whole 6208 B packets, not 4096 B fp32 tiles);
  host 0 (same launches, one program a mesh as before).
- Needs no model load for the op probe and the accuracy regression (mesh-only tests: tests/perf/test_mo2_head_probe.py,
  tests/test_moe_head_scatter_columns.py, tests/test_p17_moe_plan.py); the model cells need layers 0-20 because every
  MoE layer runs the head (the changed op), and the gate's walls reuse that load.
- Taken from main (git log 0ca592301f0..05a10441d31 -- .../experimental/moe_block): 09ef5b5c508 (#68566), 0b4017db0ce
  (#66282: the fork's args_table.cpp still used the deprecated no-arg mesh_command_queue), 6b3b3383965 (#66734:
  Softmax router score, flat planner ring fallbacks; DS41's plan unchanged). #66116 left out (as MO.1).
- Method (DS41-559, scripts /tmp/mo2/{mech.py, fix.py, resolve.py}, not kept): mechanical copies of 0ca592301f0 (base)
  and 05a10441d31 (theirs), #66116 reverted (patch -R) in both, fork_op.rewrite + isolate_namespaces + the
  `tt::tt_metal(::distributed)::bringup::ds41` / `ckernel::sfpu::bringup::ds41` un-nesting + clang-format 19.1.4. Base
  vs fork 649 lines (MO.1: 645): only deltas. git merge-file on the 24 changed files: 18 clean, 6 conflicts.
- Decisions: (1) the head's fp32-tile payload check retired (main's logits stream splits by bytes). (2) ReduceScatterPlan
  takes both main's defer_relay_finishes and the fork's column_halves. (3) router_canonical_sum kept: #68566 does not
  change the router's reduction order or the arrival slot layout. (4) New delta: no deferred relay finishes with
  column_halves (DS41-565): the columns scatter (packed chunks) measured +9 % with them, -0.8 % without.
- Weight cache: test_p17_moe_plan packing key pe43c82f09b5 (full key 101f3992dbfe) unchanged: no rebuild.
- Gotchas: (1) one build a side (SP.1's recipe: `git stash push -- ttnn/ttnn/bringup/ds41/moe_block`, build, probe,
  `git stash pop`, build); the resident runner restarts itself on each build. (2) Per-call wall of moe_head (~0.3 ms)
  is close to its host enqueue: time it with the real-time profiler (testing/profiler rt), not the wall. (3) The first
  mech.py run left the `::bringup::ds41` nesting in 7 files though the same replace ran: re-run fix.py and diff the base
  against the fork before merging.
- Probe: results/probes/MO.2.json (pays): moe_head 0.286 -> 0.273 ms (rows scatter), 0.264 -> 0.262 (columns scatter),
  bit-identical; model 4x2k steady device 79.26 -> 79.08 (131k), 96.01 -> 95.68 (1M), walls within noise.
- Core map (rule 18): unchanged (head 88 / 110 matmul cores; routed 80).
- Per-chunk values (rule 20): none touched; port group, logits packet bytes and deferred flags are plan / compile-time
  values fixed at open.
- No switch: a C++ sync; the off side is the committed code (as MO.1).
- Re-run: op probe `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "MO2_ITERS=100
  MO2_SAVE=/scratch/$USER/mo2/out/new scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mo2_head_probe.py"`; regression tests/test_moe_head_scatter_columns.py,
  plan tests/test_p17_moe_plan.py (P17_PLAN_DUMP); model probe: MO.1's command with WD1_OUT=/scratch/$USER/mo2/mo2_on.json.gz;
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MO.2 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS, all 11 units (4457 s); err_final_hidden_c8192 0.1387470026021835 / 0.13377364837023156 (= SP.1),
  determinism 0.0, 0 builds after warm-up; ladder device -0.07 ms a cell mean vs SP.1 (noise).
- OUTPUT CHANGE (owner rule 2026-12-05, reported, not reverted): test_chunk8192_reference's err_state_topk_idx at the
  re-index layers L28 / L32 / L36 moved (0.13317502 -> 0.13317460, 0.13470972 -> 0.13471472, 0.12271196 ->
  0.12271661; a re-run on the same build repeats MO.2's values: deterministic). Every other state, every err_layer and
  the final hidden bit-identical; the moe_head op bit-identical. Not isolated (DS41-566); serving never runs those
  layers (DS41-556). Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task MO.2
  --results /scratch/$USER/mo2/rerun --cmd "BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_chunk8192_reference.py"`.

## SP.2 (perf, OWNER 2026-12-14): sparse_sdpa fork = main's sparse_sdpa + a thin diff; ROW_BFP4 in main's KV staging
- Expected saving (the estimate from SP.1's data, written down only after the op probe: an omission): device only,
  and only if the model's picks repeat:
  SP.1's synthetic hot131k (every pick in one block) bounds it at ~-4 % a compressed call (~-0.3 ms a chunk on 19
  calls), minus staging's own sample / plan / copy / two barriers; host 0 (no launch, no host work added).
- What: (1) `gather_bfp4_records` takes main's KvStage: a pick inside a staged block reads its copy in a core's L1 (a
  record = a kv page = a staged slot), the rest DRAM; the reader / writer pass `stage`; the sampler reads the top-k part
  of `[window | top-k]` lists (`window_keys`). (2) select_plan stages any kv gathered row by row from its pages
  (`OpDims::stage_row_bytes`: scaled FP8 as main, ROW_BFP4 records); main's sampler / planner / cost model / copy /
  table unchanged; the K FIFO depth sweep stays scaled-FP8 only. (3) `max_grid` left the device op: the host API turns
  it into main's `sub_core_grids` (same program; out of params / hash). (4) `kv_staging` op option (default True) +
  Setting SDPA_KV_STAGING (on): the A/B switch, read per call in tt/packed_onecall.sdpa_lanes and
  TtSparseAttention._sdpa (ROW_BFP4). NOT in hooks.batch_call_settings (bringup/hooks.py is outside SP.2's paths): a
  held model takes the value its load froze unless a test flips it (packed_common.switch, as the probe does).
- Probe (results/probes/SP.2.json, pays): synthetic random picks (test_sp2_sdpa_probe.py) +3 to +9 % with staging on;
  the model's real picks (test_sp2_model_probe.py, layer 2 captured in the chunk, 4x2k): in the chunk 0.5679 -> 0.4414
  ms (-22 %) at 131k, 0.5665 -> 0.5444 (-4 %) at 1M; walls (layers 0-2, 2 calls) paired -0.11 / -0.15 ms (noise
  +-0.8). Every layer byte-identical off / on; 0 builds after warm-up. DS41-567 (real picks are bank bound).
- Decision: SDPA_KV_STAGING default on (main's planner decides per call, no format special case). Off = SP.1's bytes
  and time (kv_staging=False: c131k 0.4171 vs SP.1 0.4162, c1m 0.4129 vs 0.4125).
- Gotcha: the 1x8k packed cell never calls sdpa_lanes (its compressed attention goes another way); the probe's
  capture only covers sdpa_lanes cells.
- Per-chunk values (rule 20): none added. The staged block list is device data (core 0's plan, multicast); the plan's
  stage_pages / block_shift depend on free L1 and the lane buffer's fixed capacity (532480 rows), not on the chunk:
  0 program builds after warm-up in the probe.
- Core map (rule 18): unchanged (110 cores, max_grid 11 x 10; staging copies are data movement on the same cores).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task SP.2 --cmd
  "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp2_sdpa_probe.py"`;
  model: the same with the gate's packed env (test_packed_walls' unit) + `SP2M_LAYERS=3 SP2M_N=10` and
  tests/perf/test_sp2_model_probe.py; gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SP.2 --spec
  $BRINGUP_SPEC --check`.
- Gate --check: PASS, all units (4633 s); all 297 accuracy metrics = MO.2 (the committed code) bit for bit;
  determinism 0.0; 0 builds after warm-up; ladder device -1.00 ms a cell mean vs MO.2 (14 of 16 lower), walls in noise
  (results/SP.2_report.md). Diff vs main: main's copy built as DS41-559 / DS41-563 (/tmp/sp2/main, not kept).

## IX.4 (perf, attempt 1): indexer_score + topk_large_indices = main @ 05a10441d31 + a thin diff

- Expected saving (written before measuring): the block path (plain indexers at >= 196608 / 262144 keys) goes from 5
  ops (PB.FBM compute maxes -> block_max_bf16 -> top blocks -> block_gather -> top-k -> block_keys) to 2 (the score with
  main's block_max_output -> main's two-level topk_large_indices): host -4 launches a block-path indexer call (~0.2-0.3
  ms host a call, ~3 plain indexer layers a chunk at 1M: ~0.5-1 ms host a chunk); device: the block top-k ~0.75 ms a
  call committed vs main's two-level (#68623: 671 us, 160 rows, 1M random) ~0.6-0.8 ms; the score's maxima main's pool
  + L1 slices vs PB.FBM's ~0.36 ms a call at 1M: +-0.2 ms. Net expected 0 to -1 ms a chunk at 1M, 0 below the block
  threshold (the plain path's programs only change by main's #68916 row MOP on the HiFi2 path, unused by default).
- What: (1) both forks re-based by a 3-way merge (DS41-559's method): base = main @ d8954a394ca (the forks' last
  sync) through fork_op's rewrite + isolate_namespaces + fix_relative_includes, theirs = main @ 05a10441d31 likewise,
  ours = the committed forks; git merge-file; topk 2 conflict hunks, indexer_score 18 (resolutions:
  results/IX.4_report.md "Mapping"). Main's block_max_output (#68623), matmul_block_k row MOP (#68916), fence per DRAM
  bank (#67984), two-level topk_large_indices come in. (2) Fork deltas on main: topk `selection_k` (two-level for any
  k <= 2048 at K' 2048); indexer_score: main's maxima pool reads the transposed-back bf16 tiles under qk_transposed
  (exact, DS41-389); the writer epilogue on main's LogicalRuns, its args after main's maxima words (CT `ep_arg0`).
  PB.FBM's block_max_compute KEPT next to main's block_max_output (main's measured slower, DS41-568).
  (3) Model: Setting INDEXER_BLOCK_TOPK (load-time; fbm default = the committed path; chain = main's maxima + the
  chain; two_level = main's maxima + main's two-level top-k), tt/indexer.py (block_topk_mode, two_level_fits,
  TtIndexer.main_maxima / bsel_epilogue / block_topk). (4) Fork tests: tests/unit/test_block_max_output.py (new),
  test_held_mesh.py runs both maxima checks; model wrapper tests/perf/test_il1_fork_check.py likewise.
- Probes: op tests/perf/test_ix4_probe.py (committed build vs rebased build, one process each: every score / epilogue /
  top-k byte equal; fbm time = committed; chain +0.6..+0.8, two_level +0.8..+0.9 ms a call at 1M); model
  tests/perf/test_ix4_model_probe.py (layers 0-2, steady + resumed, all three modes one load: chain == fbm bytes, 0
  builds; chain / two_level +0.1..+0.5 ms a 1M cell). Numbers: results/IX.4_report.md.
- Verdict: NOT written. `probe write --verdict pays` refused (summed model cells not faster: the 1M cell +0.44 ms vs
  SP.2's record is cross-load noise); the change is a merge (time-neutral, byte-identical default), the case for an
  owner / overseer `waived`; no_gain would revert the owner-mandated rebase. Gate not run (it needs the record).
- Gotchas: kernels JIT-compile from the tree: capture the committed op's numbers BEFORE switching the fork sources
  (done: /scratch/dnijemcevic/ix4/op_committed.json). Fork-folder test files are refused by the resident runner
  (plan_from_cmd): run them through a model test wrapper (tests/perf/test_il1_fork_check.py). bringup/hooks.py is not
  in this task's paths: INDEXER_BLOCK_TOPK is load-time; the probes flip the snapshot (packed_common.switch).
  ttnn.bringup.ds41.block_max_bf16 stays (fbm). Random-data block-vs-plain overlap is ~0.99 from bf16 ties at the
  512th score: judge with the tie-aware count (ids differing beyond ties = 0), K-42.
- Per-chunk values (rule 20): none added. chain / two_level: main's maxima buffer is allocated at load (setup) when the
  mode is not fbm; the two-level top-k takes each chip's valid length as the existing device tensor (packed) or the
  scalar kv_len (single, as the plain top-k), cutover 0 (a constant); 0 program builds after warm-up (model probe).
- Core map (rule 18): unchanged (the score's matmul cores within max_grid 11 x 10; main's maxima pool runs on the same
  compute cores, its slice writes are data movement; topk_large_indices has no matmul).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task IX.4 --cmd
  "IX4_OUT=<json> <test_packed_walls' env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix4_probe.py"`; model: the same with
  tests/perf/test_ix4_model_probe.py (IX4M_CELLS, IX4M_N); fork checks: tests/perf/test_il1_fork_check.py; gate (after
  a waiver): `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IX.4 --spec $BRINGUP_SPEC --check`.

## IX.4 (perf, attempt 2): the isolation test for the off-by-default INDEXER_BLOCK_TOPK modes

- Attempt 1's gate passed all 11 units and failed only on F339's isolation reach: tt/indexer.py two_level_fits and
  TtIndexer.main_maxima (INDEXER_BLOCK_TOPK chain / two_level, default fbm) are never run by the gate's isolation units
  (fast tier, deep sweep, served isolation: histories far below the block path's 196608-key threshold, mode fbm). No
  model or fork code changed in this attempt (F348); the 11 units stay kept (`gate --status`).
- Added tests/packed/test_ix4_block_topk_isolation.py (ISOLATION_TEST = True, BATCH_SHARED): the fast tier
  (test_packed_fast_tier.run_tier: its requests, chunks, bystanders and == 0 checks) with indexer.force_block_select(True)
  and indexer.block_topk_mode patched to "two_level" (monkeypatch) for the tier; bench + runtime.compile built inside.
  Why a patch, not packed_common.switch: DS41-570 (INDEXER_BLOCK_TOPK is in hooks.batch_settings, not
  batch_call_settings, so flipping its env made batch.shared_model ask for a fresh process and a 40-layer load).
- Result (8x4, resident runner, the fast tier's gate env + the gate's tracer env): 26 segments vs alone: outputs 0
  (max |diff| 0.0), served 0, acks 0, bystanders 0, fallback 0, one-ring layers [2, 8, 14], 0 programs built after
  warm-up in 31 serving calls (453 s); hits two_level_fits 254 / 256, main_maxima 468-476. (The first, switch-based
  version passed the same way in a fresh process.)
- `gate IX.4 --check`: every unit reused; still FAIL on reach, because the gate judges reach only from its own units
  and the new file is not one. NEEDS THE OVERSEER: add to IX.4's gate cmd (tasks.yaml) `BRINGUP_CHUNK=8192 <the fast
  tier's env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_ix4_block_topk_isolation.py`. The other way, a test added to
  test_packed_fast_tier.py (FIX.50's pattern), stales all 11 kept units (F175: the under-test key covers every gate
  test file; checked with `gate --status`).
- Per-chunk values (rule 20): none (a test only).
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task IX.4 --cmd
  "BRINGUP_CHUNK=8192 <test_packed_fast_tier's gate env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_ix4_block_topk_isolation.py"`.

## FK.1 (perf, attempt 1): the remaining ds41 forks of main ops = main @ 05a10441d31 + a thin diff

- Expected saving per chunk: 0 device, 0 host (a merge of main's sources; owner rule 24). The probe checks it is not
  slower and byte-identical.
- Forks with a main source not yet synced: update_padded_kv_cache (d8954a394ca -> 05a10441d31: #67064) and
  high_bw_all_gather (31ede48ef96 = main d8954a394ca content -> 05a10441d31: #66944, #67595, #68624). embedding and
  rotary_embedding_indexed: main unchanged since their d8954a394ca sync (already main + deltas; CHANGELOG note only).
  indexer_score / topk_large_indices (IX.4), sparse_sdpa (SP.1), moe_block (MO.2) were done; the rest are own ops
  (list in results/FK.1_report.md).
- Method (DS41-559): fork_op.rewrite copies of main at base and theirs (/tmp/fk1/tools/mkcopy.py), base vs fork =
  the deltas, `git merge-file` per file. upkv: 1 conflict (writer; main's shared local_cache_offset used by the PF.4
  loop); main's read_padded_kv_cache carried unchanged (needs DS41-419's qualified chip_lookup_table /
  chip_mapping_hash). hbag: main's #68624 and PF.2 both took common-arg word 8 -> main keeps 8 (active_below), the
  rank stride moves to 9; #66944's placement lambda reads send_noc's NoC from GatherPlan.placement_noc (main's capture list unchanged); main's full Python API restored
  (the cleaned entry point dropped), the fork's two options appended.
- Gotcha (DS41-571): `rsync -a` back of the rebased folders after the committed-side build kept old mtimes; ninja did
  not rebuild the host .so, the JIT did take the new kernels: host / kernel common-arg mismatch -> per-run hbag bytes,
  test_hbag_send_noc failures and a model-probe hang (box recovered by the safe runner's triage). `touch` + rebuild
  fixed it; those records are in /scratch/dnijemcevic/fk1/invalid_mixed_build/.
- Probe: op level bytes identical 26 / 26 (both rebased runs), hbag -0.2 % summed, upkv noise; model level (layers
  0-2) within the load-to-load band. The model probe's layer digests are not stable between two runs of the same
  build (rebased vs rebased_b): do not use them across builds. No probe record written (merge, time-neutral: the
  overseer's / owner's waiver, as IX.4). `gate FK.1 --check` did not refuse and ran: PASS (11 units, 319 checks,
  determinism 0.0, isolation reach ok). Never wrap `gate --check` in `timeout`: a cut client leaves its submitted
  units running in the resident and unfiled (they ran twice here).
- Per-chunk values (rule 20): none touched (hbag gathered_active_below = 0, hashed; output_rank_stride stays a
  common arg; upkv targets / windows unchanged).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task FK.1 --cmd
  "FK1_SIDE=<side> scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_probe.py
  models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py models/demos/deepseek_v41_flash_d_p/tests/test_hbag_rank_stride.py
  models/demos/deepseek_v41_flash_d_p/tests/test_upkv_resync.py"`; model: `<test_packed_walls' env> FK1_SIDE=<side>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_model_probe.py`;
  the committed side = `git checkout HEAD -- <the two fork folders>` + ./build_metal.sh (then restore WITH touch).
