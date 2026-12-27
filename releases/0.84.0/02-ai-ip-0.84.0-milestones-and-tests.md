<!--
AI-IP SW milestones and tests, cumulative through the Dec-15 release (v0.84.0).
The release combines v0.83.0 and v0.84.0, since v0.82.0. v0.83.0 is not a
customer AI-IP release (release owner, 2026-12-01).

Sources, in order of authority:

  1. The emulator release runs on tt-metal c40b7c5b150 (v0.84.0, = v0.84.0-rc1),
     2026-12-09 and 2026-12-10. Results are the per-test JSON blocks of the GitHub
     checks "Quasar Release" (148863705878, tt-umd-simulators pipeline 1354073),
     "Horizon Release" (148792291704, pipeline 1354075) and "Trinity Release"
     (148921465750, pipeline 1355361).
     Many emulator sessions of these runs got no emulator: the Zebu pool was full,
     or the farm gave the modules but refused the Zebu tokens. A session that got
     no emulator is not a result. Those entries were run again on the same
     tt-metal commit, without a new check: pipelines 1360355, 1360359, 1360362
     (2026-12-10), 1361758, 1361761, 1361763, 1362097, 1366810, 1366812 and
     1368078 (2026-12-11 and 12). The rule of 0.82.0 is kept: the best result of
     all attempts on the release commit is used.
     The first release runs of 2026-12-03 (pipelines 1325257, 1325259, 1325261) ran
     while the Zebu farm was offline and have no results. They are not used.
     No "RTL Sim CI test" run on c40b7c5b150 is recorded.

  2. Try runs on c40b7c5b150 with lists that the release pipeline does not run
     yet (tt-umd-simulators branch dgnidash/try-gaps-v084):
       - pipeline 1365787, job 13803867: gpt_oss_ops 112 passed, 3 skipped (61 min)
         and panoptic_deeplab_ops 50 passed (30 min), with
         TTNN_GRAPH_OPS_BF8_AS_BF16=1 (AIIPSW-142, AIIPSW-143).
       - pipeline 1372107, job 13852322: Trinity panoptic_deeplab_ops 50 passed,
         with TTNN_GRAPH_OPS_BF8_AS_BF16=1 (AIIPSW-46). Six earlier tries got no
         emulator (pipelines 1361647, 1365188, 1365789, 1368022, 1371419).
       - pipeline 1372105, job 13852285: Trinity
         test_conv2d_layer_conv2_modelcfg[quasar-layer1-abh0] passed, run alone with
         pytest -o timeout_func_only=true, so that the pytest timeout does not count
         the wait for the emulator.
       - pipeline 1361654, job 13784588: Quasar op-copy tests; 2 cases of
         test_quasar_adaptive_pool2d give wrong data (AIIPSW-146).
       - pipeline 1365186, job 13800997: QuasarDFBPlacementHardwareTest, 2 tests
         fail (AIIPSW-154).
     Slow dispatch runs on c40b7c5b150 (tt-umd-simulators MR !257, 2026-12-15):
     Quasar job 13910118 (yolo_ops 139 passed, 5 skipped; qwen3_vl_ops 72 passed,
     7 skipped), Horizon job 13909090 (qwen3_vl_ops 72 passed, 7 skipped), Trinity
     job 13910119 (yolo_ops 139 passed, 5 skipped, test_conv2d.py included).
     Trinity qwen3_vl_ops in slow dispatch: pipeline 1385181, no result yet.

  3. Jira epic AIIPSW-19 (Dec-15 Release) and its 6 child tickets, read
     2026-12-15. The tickets give no test; the evidence is in the comments of
     AIIPSW-41, AIIPSW-142 and AIIPSW-143 (2026-12-12) and in the runs above.

  4. The v0.82.0 document for the owner-verified rows and for the IP-partition
     tt-metal tests (see below).

Editorial rules for this document (customer-facing):
  - A requirement whose tests did not run in this release has a blank Status
    cell (release owner, 2026-12-15). A test with no v0.84.0 result is named in
    its row.
  - A requirement whose tests ran only in a try run on the release commit has
    the status "Verified on the emulator (try run)".
  - Only final results are shown. Transient failures and sessions that got no
    emulator are not mentioned as failures.
  - Internal process state (pipeline backlog, Zebu queue, tooling gaps, ticket
    churn, development emulator tags) is not mentioned.

Failures are reported at issue level (RELEASE and AIIPSW Jira tickets, status read
2026-12-15).
Left out on purpose:
  - RELEASE-146: the Trinity hang of test_embedding_token is in the Llama debug
    directory models/experimental/llama32_1b_quasar/tests/ops/. The owner (Borys
    Bradel, 2026-12-11): some tests in that directory are not supposed to work.
  - RELEASE-145: the 56 SFPU variants that test_sfpu_compute.cpp skips on purpose
    ("not tested on this arch").
  - Horizon test_custom_cycle_count_slow_dispatch: its session got no emulator; no
    valid v0.84.0 result.
  - Horizon IP-partition tt-metal tests: CI built them with tt-umd main, which does
    not build with stable tt-metal (TTDevice::get_arc_core() removed in tt-umd
    #4143). This is a CI version mismatch, not a tt-metal defect. The rows show the
    v0.82.0 results for these tests.
  - The pytest-timeout failures of one case of test_conv2d_layer_conv2_modelcfg
    (Quasar, Horizon; on Trinity a run of that case alone passed) and of
    test_reshape_tiled (Quasar): the timeout counted the wait for the emulator
    (RELEASE-108 class). They have no valid v0.84.0 result.

Decisions left open for the release owner (2026-12-15):
  - AIIPSW-101: the tiny-tile LLK tests are used as its evidence. Filip Vranic is
    asked to confirm in AIIPSW-153.
  - AIIPSW-41: the INT8 LLK tests are used as its evidence; the OFT op tests use
    no INT8.
  - AIIPSW-142, AIIPSW-143 and AIIPSW-46 are counted with the try-run status. AIIPSW-147 and
    AIIPSW-148 add the suites to the release lists.
  - AIIPSW-35 and AIIPSW-128 are counted as owner-verified: the owners' runs and
    the slow dispatch runs pass; the release run with fast dispatch hangs.
  - AIIPSW-9 and AIIPSW-4 are marked verified although some of their tests have
    no v0.84.0 result (named in the rows); none of their tests failed.

This document is cumulative by design: it lists the tests for every AI-IP
milestone to date, not only the ones new in this release.
-->

# AI IP SW Milestones and Tests

Cumulative test inventory for the AI-IP software deliverables, covering the
Jul-15, Aug-15, Sep-15, Oct-15, Nov-13 and Dec-15 milestones. Results are from
the v0.84.0 release runs of 2026-12-09 and 2026-12-10 unless a row says
otherwise.

**Known issues: 6 open issues affect this release.** Four affect Trinity, one
affects Horizon and two affect Quasar (one issue affects both Horizon and Trinity).
Three requirements are affected. See [Known issues](#known-issues).

## How to read this document

**Programs.** Quasar is the base IP. Horizon and Trinity are program-specific
work on that IP.

**Platforms.** The release pipeline runs the Quasar test lists on three
emulators:

- **Quasar emulator.** The runtime, data-movement, debug-tool, profiler,
  ResNet50 and model-op entries run at `2x3_DISPATCH` (two compute columns, with
  fast dispatch on dedicated dispatch cores). The LLK entries run at `1x3` (one
  compute column).
- **Horizon emulator.** The same lists with the Horizon register map. The
  pipeline also opens four IP-partitioned Horizon builds (`gasket`, `whole`,
  `split`, `flat`). For each build it runs the UMD partition suite and three
  tt-metal tests on every device of the build.
- **Trinity emulator.** The same lists as the Quasar emulator, with the Trinity
  register map and the four-row math configuration.

**Feature status.**

| Status | Meaning |
| --- | --- |
| ✅ Verified in release pipeline | An automated release run passed every test of the feature that has a v0.84.0 result. Tests with no v0.84.0 result are named in the row. |
| ✅ Verified on the emulator (try run) | The feature's tests passed on the emulator in a run on the release commit. The release pipeline does not run them yet. |
| ⚠️ Verified, with an open failure | The feature passes its tests in a release run or an owner run, but at least one of its tests fails in the release pipeline. See Known issues. |
| 🟡 Owner-verified | The feature owner ran the tests on the emulator. |
| 🔴 Not passing yet | The feature's tests run in the release pipeline and do not pass yet. See Known issues. |

A blank status means that no test of the requirement ran in this release.

**Per-test results.** ✅ passed in the release run · ❌ failed · ⏭️ skipped on
purpose.

**LLK tests.** The LLK pytest suites under
`tt_metal/tt-llk/tests/python_tests/quasar/` are run by their owners on the
emulator. The `unit_tests_llk` gtest entries (SFPU unary, binary and ternary,
typecast and MX typecast, tilize and untilize, transpose, reduce, binary compute,
matmul, copy block, cumsum, dropout and the `LLKQuasarMeshDeviceSingleCardFixture`
suite) run in the release pipeline: 14 entries on Quasar and Trinity, 10 on
Horizon.

## Coverage summary

| Milestone | Release | Requirements | Verified by a release pipeline | Verified in a try run | Owner-verified | Not passing yet | With a known issue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jul-15 | v0.74.0 | 3 | 2 (AIIPSW-2, 9) | 0 | 1 (AIIPSW-3) | 0 | 0 |
| Aug-15 | v0.76.0 | 8 | 4 (AIIPSW-4, 6, 13; AIIPSW-15 in tt-umd-horizon CI) | 0 | 3 (AIIPSW-8, 14; FPU/tilize 32-bit) | 0 | 0 |
| Sep-15 | v0.78.0 | 8 | 3 (AIIPSW-16, 26, 55) | 0 | 2 (AIIPSW-52, 54) | 0 | 0 |
| Oct-15 | v0.80.0 | 4 | 2 (AIIPSW-33, 56) | 0 | 2 (AIIPSW-7, 57) | 0 | 1 (AIIPSW-33) |
| Nov-13 | v0.82.0 | 11 | 5 (AIIPSW-78, 80, 85, 86, 100) | 0 | 3 (AIIPSW-27, 35, 128) | 0 | 2 (AIIPSW-35, 128) |
| Dec-15 | v0.84.0 | 6 | 2 (AIIPSW-41, 101) | 3 (AIIPSW-46, 142, 143) | 0 | 0 | 0 |
| **Total** | | **40** | **18** | **3** | **11** | **0** | **3** |

"With a known issue" counts the requirements in the other columns that a known
issue affects (status ⚠️). The Aug-15 count includes one unticketed
requirement (FPU / tilize with 32-bit dest mode), as in the earlier documents.
Two Nov-13 requirements (AIIPSW-82 and AIIPSW-83, Fabric) are not needed for the
Horizon design and have no tests. One Dec-15 requirement (AIIPSW-144) has no
test result in this release.

Since v0.82.0, AIIPSW-26 (ResNet50 on Trinity) moved from "Not passing yet" to
verified, AIIPSW-86 (YOLO on Quasar) and AIIPSW-100 (OFT on Quasar) are now
verified in the release pipeline, and AIIPSW-9 and AIIPSW-16 have no open issue.

## The v0.84.0 release run

| | |
| --- | --- |
| Release commit | `c40b7c5b1500895aee617f38621179d2c3d513e4` (v0.84.0). Its tree is main `0c6feb7b42` of 2026-12-01 plus one CI configuration file. |
| Quasar Release | tt-umd-simulators pipeline 1354073, GitHub check 148863705878, and re-runs on the same commit. 91 gtest entries at `2x3_DISPATCH`, all 14 LLK entries, the profiler entries, the 22 OFT op entries, the YOLO and Qwen3-VL op suites and the ResNet50 end-to-end test passed. Emulator tag `release_Quasar_A0_1.0.0_v2026.W42.0`. |
| Horizon Release | pipeline 1354075, check 148792291704, and re-runs: all 79 runtime gtest entries, the LLK and SFPU entries, the profiler entries with a result and the ResNet50 end-to-end test passed. The UMD partition suite passed on the `gasket`, `whole` and `flat` builds. |
| Trinity Release | pipeline 1355361, check 148921465750, and re-runs. The run uses the full Quasar list: all 89 gtest entries at `2x3_DISPATCH`, the ResNet50 op and end-to-end tests and 13 of the 14 LLK entries passed. |
| RTL Sim CI test | No v0.84.0 result is recorded. |

### Known issues

| Issue | Impact | Program | Requirement | Ticket | Status |
| --- | --- | --- | --- | --- | --- |
| The YOLO op suite does not complete with fast dispatch on the Trinity emulator: its first conv2d case (`test_conv2d[l-model.7-40-mesh]`) stops. | With fast dispatch, YOLO conv2d does not run on Trinity. With slow dispatch all 139 YOLO op tests pass on Trinity, `test_conv2d.py` included. | Trinity | AIIPSW-35 | RELEASE-121 | Passes with slow dispatch |
| The Qwen3-VL op suite can hang with fast dispatch: the first op after a device open does not complete. | On Horizon and Trinity the Qwen3-VL op suite can stop on a hang with fast dispatch. With slow dispatch it passes on Horizon (72 passed, 7 skipped). It passes on Quasar with fast dispatch. | Horizon, Trinity | AIIPSW-128 | RELEASE-152 | Fix in review (after v0.84.0) |
| The LLK transpose-dest tests do not compile for the Trinity four-row math: a replay length (48) is out of range. | Three tests of the `LLKQuasarMeshDeviceSingleCardFixture` suite (`QuasarTransposeWHFloat32`, `QuasarTransposeWHDestFloat32`, `QuasarTransposeWHInt32`) cannot run on Trinity. The other 103 tests of the suite pass. | Trinity | AIIPSW-33 | RELEASE-153 | Under investigation |
| DM firmware: a NoC transaction ID left by an earlier kernel can make later plain NoC reads end before the data is in L1. | The fix (PR 64276) is in v0.84.0, and `QuasarTransposeWHInt32` passes on Quasar and Horizon. On Trinity the test cannot be built yet (RELEASE-153), so the fix is not confirmed there. | Trinity | AIIPSW-33 | RELEASE-111 | Fixed in v0.84.0; Trinity not confirmed |
| `test_quasar_adaptive_pool2d` gives wrong data for the 14x14 to 7x7 pools (PCC 0.69 for the average pool, 0.49 for the max pool). | Adaptive pooling from 14x14 to 7x7 is not reliable on Quasar. 75 of the 77 Quasar op-copy cases in the same run pass. | Quasar | | AIIPSW-146 | Open |
| Two `QuasarDFBPlacementHardwareTest` remapper start-up tests read `{0, 0}` where `{2048, 2}` is expected. | The DFB remapper start-up check fails when a node is excluded. The other new DFB and L1 cache tests of the same run pass. | Quasar | | AIIPSW-154 | Open |

## Milestones

| **Milestone** | **Requirement (ticket)** | **Program** | **Status** | **Tests and v0.84.0 results** | **Owner** |
| --- | --- | --- | --- | --- | --- |
| Jul-15 | **Runtime: Fast dispatch (FD) support** (AIIPSW-2) | Quasar | ✅ Verified in release pipeline | Three `unit_tests_legacy` entries. `*DmLoopback*`: Quasar ✅ `1x3`, ✅ `2x3_DISPATCH`; Horizon ✅; Trinity ✅ `1x3`, ✅ `2x3_DISPATCH`. `*MultiDmAddTwoInts*`: Quasar ✅ `2x3_DISPATCH`; Horizon ✅; Trinity ✅. `*QuasarComputeKernelMultipleThread*`: Quasar ✅ `2x3_DISPATCH`; Horizon ✅; Trinity ✅. The RTL sim has no v0.84.0 result. | Kevin Stevens |
| Jul-15 | **LLK: Compute API calling YOLO LLK APIs** (AIIPSW-3) | Quasar | 🟡 Owner-verified | Five LLK pytest suites, owner-run on the emulator: `test_eltwise_unary_sfpu_quasar.py`, `test_eltwise_binary_sfpu_quasar.py`, `test_topk_quasar.py`, `test_unpack_tilize_quasar.py`, `test_reduce_quasar.py` (kernels under `tt_metal/tt-llk/tests/sources/quasar/`). The TTNN YOLO op suite is under AIIPSW-86. | Filip Vranic |
| Jul-15 | **LLK: ResNet LLK APIs passing on the Horizon emulator** (AIIPSW-9) | Horizon | ✅ Verified in release pipeline | The ResNet50 rows on the Horizon emulator. ✅: `test_add`, `test_avg_pool2d`, `test_conv2d_layer3_downsample_split`, `test_conv2d_stem`, `test_fc_kspill`, `test_fold`, `test_fold_c8` (weight fold), `test_global_avgpool`, `test_linear`, `test_max_pool2d_1x3`, `test_max_pool2d_strided_reduce`, `test_reduce_sum_mean`, `test_tilize_width_quasar`, and `test_resnet50_e2e` (correct top-1 result, fixed in this release). `test_conv2d_layer_conv2_modelcfg`: 3 of 4 cases ✅, 1 case has no v0.84.0 result. No v0.84.0 result (all ✅ in v0.82.0): `test_padded_slice`, `test_reallocate`, `test_reshape`, `test_reshape_tiled`, `test_sharded_to_interleaved`, `test_slice_write`, `test_tilize`, `test_to_layout`, `test_to_memory_config`, `test_untilize_with_unpadding`. | Filip Vranic |
| Aug-15 | **TTNN / Kernel Ops: ResNet kernel ops** (AIIPSW-4) | Quasar | ✅ Verified in release pipeline | 11 op-test files at `2x3_DISPATCH` on the Quasar emulator, whole file each: `test_add`, `test_padded_slice`, `test_reallocate`, `test_reshape`, `test_sharded_to_interleaved`, `test_slice_write`, `test_tilize`, `test_to_layout`, `test_to_memory_config`, `test_untilize_with_unpadding` ✅; `test_reshape_tiled` 1 of 2 cases ✅, 1 case has no v0.84.0 result. Also ✅: `test_fold`, `test_fold_c8` (weight fold), `test_tilize_width_quasar`, `test_reduce_sum_mean`. All 11 files ✅ on Trinity (AIIPSW-26). | Borys Bradel |
| Aug-15 | **Runtime: Fast dispatch for the dispatch engine** (AIIPSW-6) | Quasar | ✅ Verified in release pipeline | 91 gtest entries at `2x3_DISPATCH` on the Quasar emulator ✅: 39 in `unit_tests_legacy` (single-thread and multi-kernel compute, globals and TLS, mesh buffers in L1 and DRAM, sub-devices, trace replay, events, non-blocking enqueue, multi-node Bmm, pack-relu, `QuasarFdsFixture*`, multi-CQ), 28 in `unit_tests_api` (CRTA, run arguments, scoped-lock cache, DFB implicit sync and overrides, L1 banks under ATT), 16 in `unit_tests_debug_tools` (watcher and DPRINT), 6 in `unit_tests_data_movement` (L1 and L2 cache ops, iDMA, cache write, address generator, im2col), `unit_tests_dispatch` `*QuasarDispatchSInstantiatedAndRunning*` and `unit_tests_device` `*QuasarIoWindowReadWrite*`. One more entry of the list has no v0.84.0 result. The 79 runtime gtest entries of the Horizon list all ✅, and the 89 of the Trinity list all ✅. The RTL sim has no v0.84.0 result. | Kevin Stevens |
| Aug-15 | **LLK: Quasar INT8 support** (AIIPSW-8) | Quasar | 🟡 Owner-verified | `test_eltwise_unary_sfpu_quasar.py`, `test_eltwise_binary_sfpu_quasar.py` (INT8 `add_int` / `mul_int`, PR 48208) and `test_reduce_quasar.py` (INT8 to INT32 reduce, PR 49390), owner-run. In the release run the INT8 gtests of `unit_tests_llk` also pass on Quasar (16 cases, see AIIPSW-41). | Filip Vranic |
| Aug-15 | **LLK: Quant / requant / dequant kernels** (AIIPSW-14) | Quasar | 🟡 Owner-verified | `test_eltwise_binary_sfpu_quasar.py`, quant / requant / dequant family (PR 48208), owner-run. In this release the kernels are also wired through the compute API (PR 65824). | Filip Vranic |
| Aug-15 | **LLK: FPU / tilize with 32-bit dest mode** (no ticket) | Quasar | 🟡 Owner-verified | Six LLK suites extended from 16-bit to 32-bit dest, owner-run: `test_unpack_tilize_quasar.py`, `test_pack_untilize_quasar.py`, `test_reduce_quasar.py`, `test_transpose_dest_quasar.py`, `test_matmul_quasar.py`, `test_pack_l1_acc_quasar.py`. | Filip Vranic |
| Aug-15 | **LLK: PDL LLK features** (AIIPSW-12) | Quasar |  | No LLK-level test recorded. The TTNN PDL op suite `models/experimental/ops/quasar/tests/panoptic_deeplab_ops/` passes on the Quasar emulator in a try run (AIIPSW-143). | Filip Vranic |
| Aug-15 | **Runtime: Profiler debug tool support** (AIIPSW-13) | Quasar | ✅ Verified in release pipeline | `tests/tt_metal/tools/profiler/test_device_profiler.py`: `::test_custom_cycle_count` and `::test_full_buffer` ✅ `2x3_DISPATCH` on Quasar, Horizon and Trinity; `::test_custom_cycle_count_slow_dispatch` ✅ `1x3` on Quasar and Trinity (no v0.84.0 result on Horizon). `unit_tests_data_movement --gtest_filter=*QuasarCacheWrite*` ✅ `2x3_DISPATCH` on Quasar, Horizon and Trinity. The 14 LLK performance suites `perf_*_quasar.py` are owner-run. | Kevin Stevens |
| Aug-15 | **UMD: Higher-level layer support (integration with the Metal layer)** (AIIPSW-15) | Horizon | ✅ Verified in release pipeline (tt-umd-horizon) | The "Release Horizon" workflow of the `tenstorrent/tt-umd-horizon` repository, run 35572470887 on 2026-09-21: 6 of 6 passed: `test_axi_device`, `test_axi_protocol`, `test_horizon_cluster`, `test_horizon_coordinate_translator`, `test_horizon_dma`, `test_horizon_tt_device`. tt-umd-horizon is released separately. | Nenad Bunčić |
| Sep-15 | **TTNN / Kernel Ops: ResNet conv2d, pool and linear** (AIIPSW-16) | Quasar | ✅ Verified in release pipeline | Seven op-test files at `2x3_DISPATCH` on the Quasar emulator: `test_linear`, `test_avg_pool2d`, `test_global_avgpool`, `test_conv2d_layer3_downsample_split`, `test_max_pool2d_1x3`, `test_max_pool2d_strided_reduce` ✅; `test_conv2d_layer_conv2_modelcfg` 3 of 4 cases ✅, 1 case has no v0.84.0 result. `test_linear` passes in every v0.84.0 run (the hardware fault of RELEASE-118 is fixed). Also ✅: `test_conv2d_stem`, `test_fc_kspill`. The same results on Horizon. `test_resnet50_e2e.py::test_resnet50_e2e[pretrained-device_params0]` ✅ `2x3_DISPATCH` on Quasar (Horizon result under AIIPSW-9). | Borys Bradel |
| Sep-15 | **Debug tools: TT-Exalens call stack and step-by-step debugging** (AIIPSW-52) | Quasar | 🟡 Owner-verified | `rocket_step_test.py` and `rocket_callstack_test/rocket_callstack_test.py` of `tenstorrent/tt-exalens`, owner-run on Quasar simulation. Validated against tt-exalens 0.3.31. | Aleksandar Đorđević |
| Sep-15 | **Debug tools: Dynamic visualizer / NPE support** (AIIPSW-54) | Quasar | 🟡 Owner-verified | SoC-descriptor dump: `test_device_profiler.py::test_noc_event_profiler` ✅ on the Quasar and Horizon emulators in the release run. Visualizer compatibility was checked by hand against ttnn-visualizer 0.101.0. | Sohaib Nadeem, Denis Kartashevsky |
| Sep-15 | **LLK: Qwen3-VL-2B LLK features** (AIIPSW-53) | Quasar |  | No LLK-level test recorded. The TTNN op suite `models/experimental/ops/quasar/tests/qwen3_vl_ops/` passes in the release run on Quasar (AIIPSW-85). | Filip Vranic |
| Sep-15 | **Runtime: Port basic runtime functionality from Quasar to Trinity** (AIIPSW-55) | Trinity | ✅ Verified in release pipeline | On the Trinity emulator: `*SingleDmL1Write*`, `*DmLoopback*` and `*MeshDeviceSingleCardFixture.Bmm` ✅ at `1x3` and `2x3_DISPATCH`. The RISC-V atomics and L1 buffer entry at `1x3`: 4 ✅, 1 ⏭️. | Erik Tomusk |
| Sep-15 | **TTNN / Kernel Ops: Port ResNet kernel ops from Quasar to Trinity** (AIIPSW-26) | Trinity | ✅ Verified in release pipeline | The ResNet50 rows on the Trinity emulator. All 11 layout and data-movement op files of AIIPSW-4 ✅, and `test_fold`, `test_fold_c8` (weight fold), `test_tilize_width_quasar`, `test_reduce_sum_mean` ✅. `test_linear`, `test_avg_pool2d`, `test_global_avgpool`, `test_conv2d_layer3_downsample_split`, `test_conv2d_stem`, `test_fc_kspill`, `test_max_pool2d_1x3`, `test_max_pool2d_strided_reduce` ✅; `test_conv2d_layer_conv2_modelcfg` 4 of 4 cases ✅ (one case in a run of that case alone). `test_resnet50_e2e` ✅ (correct top-1 result). The op-test hangs and the wrong end-to-end result of v0.82.0 (RELEASE-107, RELEASE-120) are fixed. | Borys Bradel |
| Sep-15 | **LLK: YOLO LLK API INT8 on Trinity** (AIIPSW-32) | Trinity |  | No YOLO-specific LLK test recorded. The INT8 LLK tests pass on the Trinity emulator (see AIIPSW-41). | Filip Vranic |
| Sep-15 | **Debug tools: TT-Exalens on Trinity** (AIIPSW-30) | Trinity |  | TT-Exalens needs no Trinity-specific features: its Tensix and Rocket core access, already supported for Quasar, covers Trinity. The AIIPSW-52 tests apply. | Aleksandar Đorđević |
| Oct-15 | **TTNN / Kernel Ops: Llama 3.2 1B kernel ops** (AIIPSW-7) | Quasar | 🟡 Owner-verified | 36 graph-op test files in `models/experimental/llama32_1b_quasar/tests/graph_ops/`, owner-run one file at a time with slow dispatch and forced JIT; each passes or is skipped on purpose (0.80.0 document). `tests/demos/llama32_1b/test_llama_e2e.py` passed on main commit `9d423e4bb6f` on 2026-10-02. The same tests passed on the Trinity emulator on main commit `3d23c7655d7` (AIIPSW-27). The graph-op entry has no v0.84.0 release-run result. | Borys Bradel |
| Oct-15 | **LLK: Port LLK from Quasar to Trinity (4-row math)** (AIIPSW-33) | Trinity | ⚠️ Verified, with an open failure | The 14 `unit_tests_llk` entries on the Trinity emulator: 13 ✅; `LLKQuasarMeshDeviceSingleCardFixture*` 103 of 106 tests ✅, 3 `QuasarTransposeWH*` tests do not build (known issue RELEASE-153; RELEASE-111 waits for it). The SFPU column-reduce hang of v0.82.0 (RELEASE-103) is fixed: `TensixComputeSfpuReduceColumn` ✅. Seven LLK pytest suites, owner-run for v0.80.0 with `QUASAR_ARCH_VARIANT=quasar_4row`: `test_eltwise_binary_sfpu_quasar.py`, `test_matmul_quasar.py`, `test_matmul_custom_no_mop_quasar.py`, `test_reduce_quasar.py`, `test_unary_broadcast_quasar.py`, `perf_reduce_quasar.py`, `test_quasar_stall_wrapper_codegen.py`. The four-row headers are in `tt_metal/tt-llk/tt_llk_quasar/arch/trinity/`, and tt-metal selects them from the Trinity IP variant. | Filip Vranic |
| Oct-15 | **Runtime: ATT / flat address, use cases UA and UB** (AIIPSW-56) | Horizon | ✅ Verified in release pipeline | `unit_tests_api --gtest_filter=QuasarMeshDeviceSingleCardFixture.L1BanksAreInRowMajorOrderWithAtt` ✅ `2x3_DISPATCH` on Quasar. UMD's `RtlSimIpPartitionTest.*` suite ✅ on the `gasket`, `whole` and `flat` Horizon builds. The tt-metal tests on every device of the partitioned builds (`*SingleDmL1Write*`, `*DmLoopback*`, `*MeshDeviceSingleCardFixture.Bmm`) have no v0.84.0 result; all ✅ in v0.82.0. `unit_tests_noc --gtest_filter='QuasarAtt*'` (47 tests) and `unit_tests_api --gtest_filter='SimulatorBuildDir.*'` are owner-run. | Nenad Bunčić |
| Oct-15 | **Runtime: Overlay registers** (AIIPSW-57) | Horizon, Trinity | 🟡 Owner-verified | Every Horizon and Trinity release entry runs with that program's register map. On Horizon, all runtime, LLK and profiler entries with a result passed. On Trinity, all runtime, data-movement and API entries passed. Cache-controller register tests and FDS tests are owner-run on both. | Arik Yaacob |
| Nov-13 | **TTNN / Kernel Ops: Qwen3-VL-2B kernel ops** (AIIPSW-85) | Quasar | ✅ Verified in release pipeline | `models/experimental/ops/quasar/tests/qwen3_vl_ops/` as one entry ✅ `2x3_DISPATCH` on the Quasar emulator: 72 passed, 7 skipped. The end-to-end demo needs more DRAM than the emulator models; see the v0.82.0 document. | Borys Bradel |
| Nov-13 | **TTNN / Kernel Ops: YOLO kernel ops** (AIIPSW-86) | Quasar | ✅ Verified in release pipeline | `models/experimental/ops/quasar/tests/yolo_ops/` as one entry ✅ `2x3_DISPATCH` on the Quasar emulator with fast dispatch: 139 passed, 5 skipped. | Borys Bradel |
| Nov-13 | **TTNN / Kernel Ops: Port Llama kernel ops from Quasar to Trinity** (AIIPSW-27) | Trinity | 🟡 Owner-verified | All `graph_ops` tests and the single-layer end-to-end test, owner-run on main `3d23c7655d7` on 2026-10-27. | Borys Bradel |
| Nov-13 | **TTNN / Kernel Ops: Port YOLO kernel ops from Quasar to Trinity** (AIIPSW-35) | Trinity | ⚠️ Verified, with an open failure | `models/experimental/ops/quasar/tests/yolo_ops/` on the Trinity emulator. With fast dispatch the first conv2d case does not complete (known issue RELEASE-121). With slow dispatch, on the release commit: 139 passed, 5 skipped, `test_conv2d.py` included. The owner's runs also pass with slow dispatch. | Borys Bradel |
| Nov-13 | **TTNN / Kernel Ops: Port Qwen3-VL-2B kernel ops from Quasar to Horizon** (AIIPSW-128) | Horizon | ⚠️ Verified, with an open failure | `models/experimental/ops/quasar/tests/qwen3_vl_ops/` on the Horizon emulator. With fast dispatch the suite can hang (known issue RELEASE-152). With slow dispatch, on the release commit: 72 passed, 7 skipped. The owner's loop runs pass with slow dispatch. | Borys Bradel |
| Nov-13 | **LLK: Quasar OFT LLK features** (AIIPSW-100) | Quasar | ✅ Verified in release pipeline | The 22 OFT op-test entries of `models/experimental/ops/quasar/tests/oft_ops/` (binary and broadcast, comparison, unary, exp decode, linear, permute, reshard, sharding, slice, split, tilize and untilize cases) ✅ `2x3_DISPATCH` on the Quasar emulator. | Filip Vranic |
| Nov-13 | **Runtime: ATT / flat address, use cases UD and UE** (AIIPSW-78) | Horizon | ✅ Verified in release pipeline | UMD's `RtlSimIpPartitionTest.*` suite ✅ on the `gasket`, `whole` and `flat` builds (no v0.84.0 result on `split`). `*SingleDmL1Write*`, `*DmLoopback*` and `*MeshDeviceSingleCardFixture.Bmm` on every device of each build: no v0.84.0 result; all ✅ in v0.82.0. | Nenad Bunčić |
| Nov-13 | **Runtime: D3 verification of multiple programs across partitions** (AIIPSW-80) | Horizon | ✅ Verified in release pipeline (v0.82.0) | The eight Horizon IP-partition jobs, all ✅ in v0.82.0: each partition opens as its own device and runs its own programs. In v0.84.0 the UMD partition suite passes on three builds (AIIPSW-78); the tt-metal tests on the partitions have no v0.84.0 result. | Erik Tomusk |
| Nov-13 | **Debug tools: tt-npe on Trinity** (AIIPSW-39) | Trinity |  | tt-npe models Quasar-family devices from a device-model YAML file (tt-npe PRs 137, 139, 141). `test_noc_event_profiler` has no v0.84.0 result on the Trinity emulator. |  |
| Nov-13 | **Fabric: Fabric port to DM cores** (AIIPSW-82) | Horizon |  | Not needed for Horizon. The NoC-to-AXI blocks and their ATTs translate addresses and route across modules, so no DM core is needed as an intermediary. | Sean Nijjar |
| Nov-13 | **Fabric: Fabric PCIe hop** (AIIPSW-83) | Horizon |  | Not needed for Horizon. The Horizon module-to-module datapath has no PCIe hop. | Sean Nijjar |
| Dec-15 | **LLK: Trinity OFT LLK API INT8** (AIIPSW-41) | Trinity | ✅ Verified in release pipeline | 16 INT8 gtests of `unit_tests_llk` ✅ `1x3` on the Trinity emulator: `QuasarMatmulInt8/LLKQuasarMatmulInt8Fixture.TensixTestSingleCoreSingleTileComputeMatmulInt8` (LoFi and HiFi4); 8 INT8 and UInt8 pack-untilize tests (`QuasarComputePackUntilize*Int8*`, with 16-bit and 32-bit dest, tiny tiles included); 6 MxInt8 typecast tests. The same 16 ✅ on Quasar, and 14 ✅ on Horizon (the matmul pair is not in the Horizon list). The OFT op tests (AIIPSW-100) use no INT8 data. | Filip Vranic |
| Dec-15 | **TTNN / Kernel Ops: Port PDL kernel ops from Quasar to Trinity** (AIIPSW-46) | Trinity | ✅ Verified on the emulator (try run) | `models/experimental/ops/quasar/tests/panoptic_deeplab_ops/ -m emulator` with `TTNN_GRAPH_OPS_BF8_AS_BF16=1` at `2x3_DISPATCH` on the Trinity emulator: 50 passed, the same 50 cases as on Quasar. | Borys Bradel |
| Dec-15 | **LLK: Quasar SSR related LLK features** (AIIPSW-101) | Quasar | ✅ Verified in release pipeline | The seven tiny-tile gtests of `unit_tests_llk` ✅ `1x3` on the Quasar emulator: `QuasarComputePackUntilizeTinyTile`, `...DstTinyTile`, `...TinyTileInt8`, `...DstTinyTileInt8`, `...TinyTileInt8Dest32`, `QuasarComputeUnpackTilizeTinyTile`, `...TinyTileCrossTileRows`. The same seven ✅ on Horizon and Trinity. | Filip Vranic |
| Dec-15 | **TTNN / Kernel Ops: Quasar GPT-OSS related Kernel Ops** (AIIPSW-142) | Quasar | ✅ Verified on the emulator (try run) | `models/experimental/ops/quasar/tests/gpt_oss_ops/ -m emulator` with `TTNN_GRAPH_OPS_BF8_AS_BF16=1` at `2x3_DISPATCH` on the Quasar emulator: 112 passed, 3 skipped by the tests. | Borys Bradel |
| Dec-15 | **TTNN / Kernel Ops: Quasar PDL related Kernel Ops** (AIIPSW-143) | Quasar | ✅ Verified on the emulator (try run) | `models/experimental/ops/quasar/tests/panoptic_deeplab_ops/ -m emulator` with `TTNN_GRAPH_OPS_BF8_AS_BF16=1` at `2x3_DISPATCH` on the Quasar emulator: 50 passed. | Borys Bradel |
| Dec-15 | **Fabric: Enable tt-fabric for Horizon** (AIIPSW-144) | Horizon |  | `tests/tt_metal/tt_metal/test_horizon_x2_fabric_unicast_write.cpp` needs a `horizon_x2` emulator with both chips: no v0.84.0 result. | Sean Nijjar |

### Platform tests not tied to one requirement

The `extra` and `kept` entries of the release lists support every feature and
map to no single requirement. All entries with a v0.84.0 result passed on the
Quasar emulator (8 entries), the Horizon emulator (1 entry) and the Trinity
emulator (6 entries): RISC-V atomics, interleaved and unaligned L1 buffers, DRAM
bounds on the emulator, the `QuasarMeshDeviceSingleCardFixture` LLK suite,
`*SingleDmL1Write*`, `*DmLoopback*`, `*MeshDeviceSingleCardFixture.Bmm` and
`test_custom_cycle_count_slow_dispatch` at `1x3`; and on Quasar at
`2x3_DISPATCH`, `DmStatefulLoopback`, `DmWorkerMulticast`, three watcher
sanitizer and ring-buffer tests and `L1BanksAreInRowMajorOrderWithAtt`.

## Dec-15 test detail

### AIIPSW-142 — GPT-OSS kernel ops

```
TTNN_GRAPH_OPS_BF8_AS_BF16=1 pytest models/experimental/ops/quasar/tests/gpt_oss_ops/ -m emulator
```

On the release commit, Quasar emulator at `2x3_DISPATCH`: 112 passed, 3 skipped.
The three skips are the tests' own skips (`nlp_concat_heads_decode` case 0 and
two paged SDPA decode cases); their small-grid variants pass. Quasar has no
block-float formats: without `TTNN_GRAPH_OPS_BF8_AS_BF16=1` the `bfloat8_b`
cases stop on an unsupported data format.

The 2-layer gpt-oss-20b demo (128-token prefill, 3 decode tokens) runs to the end
on the Quasar emulator (PR 67781). The emulator models less DRAM than the model
needs, so the demo checks only that no hang occurs.

### AIIPSW-143 — PDL kernel ops

```
TTNN_GRAPH_OPS_BF8_AS_BF16=1 pytest models/experimental/ops/quasar/tests/panoptic_deeplab_ops/ -m emulator
```

On the release commit at `2x3_DISPATCH`: 50 passed on the Quasar emulator and 50
passed on the Trinity emulator (AIIPSW-46). The model tests in `models/experimental/ops/quasar/panoptic_deeplab/tests/pcc/` are for
Blackhole and skip on Quasar.

### AIIPSW-41 and AIIPSW-101 — INT8 and tiny tiles in the LLK

```
unit_tests_llk --gtest_filter='LLKQuasarMeshDeviceSingleCardFixture*'
unit_tests_llk --gtest_filter='*QuasarMatmulInt8*'
```

Both run at `1x3` in the release pipeline. The fixture suite holds the INT8
pack-untilize, MxInt8 typecast and tiny-tile tests; on Trinity, 103 of its 106
tests pass (known issue RELEASE-153 for the other three).

### AIIPSW-144 — tt-fabric on Horizon

`test_horizon_x2_fabric_unicast_write.cpp` writes from one device of a
`horizon_x2` build to the other through the fabric API, with the
`horizon_x2` mesh graph descriptor. The fabric routing table maps each
destination core to a flat address, and the ATT on the core translates it.
The test needs a `horizon_x2` emulator with both chips; it has no result in
this release.

## Notes on this release

- **Six known issues.** On Trinity, YOLO conv2d needs slow dispatch, and the
  Qwen3-VL op suite can hang with fast dispatch on Horizon and Trinity; both pass
  with slow dispatch. Three Trinity LLK transpose tests do not build, so the
  RELEASE-111 fix cannot be confirmed on Trinity. On Quasar, one adaptive-pool
  shape and two DFB remapper tests fail. See Known issues.
- **Fixed since v0.82.0.** The Trinity ResNet50 op-test hangs (RELEASE-107), the
  wrong ResNet50 end-to-end result on Horizon and Trinity (RELEASE-120), the
  `test_linear` hardware fault (RELEASE-118) and the SFPU column-reduce hang
  (RELEASE-103) are fixed. The YOLO op suite now passes as one entry in the
  Quasar release pipeline.
- **ResNet50 runs on all three emulators.** The end-to-end test gives the correct
  top-1 result on Quasar, Horizon and Trinity, and every ResNet50 op test with a
  result passed.
- **All fast dispatch runtime tests with a result are green.** 91 gtest entries at
  `2x3_DISPATCH` passed on Quasar, all 79 runtime gtest entries on Horizon and all
  89 on Trinity.
- **New Dec-15 features.** INT8 (AIIPSW-41) and tiny tiles (AIIPSW-101) pass in
  the LLK gtests of the release pipeline. The GPT-OSS and PDL op suites
  (AIIPSW-142, AIIPSW-143) pass on the Quasar emulator, and the PDL op suite
  passes on the Trinity emulator (AIIPSW-46). Horizon fabric (AIIPSW-144) has no
  emulator result yet.
- **AIIPSW-15 is verified in the tt-umd-horizon repository.** Its "Release
  Horizon" workflow passed all six suites on 2026-09-21. tt-umd-horizon is a
  separate repository released on its own cadence.
