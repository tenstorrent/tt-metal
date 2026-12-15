# mimir_tests

`mimir_tests` covers Mimir bring-up: host access to DRAM and TL1, firmware and kernel load, and CCE copies to local and remote DRAM and TL1. Run them in the order of the run-order table below. It is built only when `TT_UMD_BUILD_GRENDEL_JTAG=ON`. The binary is `build/test/tt_metal/mimir_tests`. Each row of the run order is a separate invocation, and the order matters.

## Environment

Every case starts with `skip_unless_programmable_dram_package()` (`tests/tt_metal/tt_metal/dram/mimir_contract.hpp`) and runs when it passes: the selected package declares programmable DRAM cores and a transport is configured. `TT_METAL_EMU_SERVER` is not required.

Select the package, set to the descriptor for the run (see Descriptors), with one of:
- a chippy server (`TT_METAL_EMU_SERVER` or `TT_METAL_GRENDEL_JTAG_SERVER`) and `TT_METAL_EMU_SOC_DESC` or `TT_METAL_GRENDEL_JTAG_SOC_DESC` to match
- `TT_METAL_SOC_DESC`, with no server

Set:
- `TT_METAL_SLOW_DISPATCH_MODE=1`. A Mimir-only package has no Tensix cores for fast dispatch, so every case skips without it.

Cases that read Mimir-local addresses (`Cluster` TL1 and register reads, D2D state, the remote preflight, Mimir-local address records) also call `skip_unless_mimir_local_package()` and skip on a `full_package` descriptor.

Unset:
- `TT_METAL_WATCHER`
- `TT_METAL_CLEAR_DRAM`
- `TT_METAL_CLEAR_L1`
- `TT_METAL_KERNEL_READBACK_ENABLE`
- `TT_METAL_SKIP_LOADING_FW`
- `TT_METAL_FORCE_REINIT`
- `TT_METAL_SIMULATOR`

tt-metal no longer reads `TT_METAL_QUASAR_VARIANT`: the variant comes from the descriptor's `ip_variant`.

Rows 2c, 2d and 125 set the variables named in their rows. Every other row leaves them unset.

From row 2b onward, prefix each command with `TT_METAL_OPERATION_TIMEOUT_SECONDS=600 timeout 3600`. On `mimir_1x1` on 2026-12-07 every case finished within 26 min except `SizeAlignmentMatrix` (row 3b), which passed and took about 2 h 30 min per CCE (8,931 s and 9,299 s) and needs its own limit; that run used 3 h 30 min for it. `mimir_2x_package` is slower and needs longer limits (see Results on `mimir_2x_package`, 2026-11-04).

Example:

```
TT_METAL_OPERATION_TIMEOUT_SECONDS=600 timeout 3600 ./build/test/tt_metal/mimir_tests --gtest_filter='<filter>'
```

## Descriptors

Descriptors are in `tt_metal/third_party/umd/descriptors/soc_descs/`:
- `mimir_1x1.yaml`
- `mimir_2x_package.yaml`

Run the tests once per descriptor:
- `mimir_1x1` with `models/mimir` and `bringup_mimir_1x1.py`.
- `mimir_2x_package` with `models/mmk` and `bringup_two_mimir.py` or `bringup_mmk.py`.

## Run order

| # | Filter | Covers | Descriptors |
|---|---|---|---|
| 1 | `*MimirHost*` | Host DRAM and host TL1 access | all |
| 2a | `*MimirFwPreflight*` | Firmware load preflight | all |
| 2b | `MimirFwLoad.*:*MimirFwLaunch*` | Firmware load and init, image manifest, CCE isolation, no-op launch per CCE | all |
| 2c | `TT_METAL_SKIP_LOADING_FW=1` prefix, filter `*MimirFwLoadNegative*` | Firmware never reports done when loading is skipped. The test zeroes the firmware window in TL1 itself. Runs last (see the notes) | all |
| 2d | `TT_METAL_FORCE_REINIT=1` prefix, filter `*MimirFwReinit*` | Firmware reset, reload and relaunch on every device open, three cycles | all |
| 3 | `*MimirKernelLoad*:*MimirLocalTl1*` | Kernel load, same-chiplet TL1 | all |
| 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1:DmSuitePort/MimirDmIdma.Copy/LocalGddr*` | iDMA smoke before row 3b: one copy to own TL1, and a write and a read of local GDDR0 and of GDDR1, on CCE 0 hart 0 (the single-command modes) | all |
| 3b | `LocalDram/MimirLocalDram.*` | Local DRAM copies by iDMA (`cce_idma_copy` `kModeTridBatch`): every CCE, all 8 harts, every local view and anchor; DRAM to TL1, TL1 to DRAM and the loopback through TL1; the size and alignment matrix (write direction); repeated overlapping copies, one launch per copy. Own row (see the note) | all |
| 4 | `D2dDirect/MimirRemoteTl1.*` | Remote TL1 write/read, host-initiated remote read, size and alignment; direct pairs | 2x only |
| 5 | `*MimirRemoteTl1Bidir*` | Concurrent remote TL1 in both directions, direct pairs | 2x only |
| 6 | `D2dRouted/MimirRemoteTl1.*/M0Cce0ToM1Cce0` | Remote TL1 as in row 4, one-hop pair | 2x only |
| 7 | `D2dRouted/MimirRemoteTl1.*/M0Cce1ToM1Cce1` | Remote TL1 as in row 4, one-hop pair | 2x only |
| 8 | `D2dRouted/MimirRemoteTl1.*/M1Cce0ToM0Cce0` | Remote TL1 as in row 4, one-hop pair | 2x only |
| 9 | `D2dRouted/MimirRemoteTl1.*/M1Cce1ToM0Cce1` | Remote TL1 as in row 4, one-hop pair | 2x only |
| 10 | `D2dRouted/MimirRemoteTl1.*/M0Cce0ToM1Cce1` | Remote TL1 as in row 4, two-hop pair | 2x only |
| 11 | `D2dRouted/MimirRemoteTl1.*/M1Cce1ToM0Cce0` | Remote TL1 as in row 4, two-hop pair | 2x only |
| 12 | `*MimirRemoteDram*/SrcM0Cce1*` | Remote DRAM write, read, round trip and traffic matrix; one-hop source | 2x only |
| 13 | `*MimirRemoteDram*/SrcM1Cce0*` | Remote DRAM write, read, round trip and traffic matrix; one-hop source | 2x only |
| 14 | `*MimirRemoteDram*/SrcM0Cce0*` | Remote DRAM write, read, round trip and traffic matrix; two-hop source | 2x only |
| 15 | `*MimirRemoteDram*/SrcM1Cce1*` | Remote DRAM write, read, round trip and traffic matrix; two-hop source | 2x only |
| 16 | `*MimirRemoteMixed*` | Remote TL1 one-to-many and many-to-one; concurrent local DRAM, remote DRAM and remote TL1 | 2x only |

Notes on the rows:
- Row 1 starts with the identity check. If it fails, every test in row 1 fails with the mismatch before any device is opened.
- Row 2c runs last, after every other row in this file, although the table lists it before 2d and 3: it can leave CCE1 failing firmware init until the emulator restarts (see `SkipLoadNeverDone` in Root causes of the 2026-11-03 failures).
- Row 3b is hang-prone, like the cache, atomics and transaction-ID cases marked "own row": run each case as its own invocation (`--gtest_list_tests --gtest_filter='LocalDram/*'` lists them), and after any host deadline or any kernel timeout code (`vc_space_timeout`, `ack_timeout`, `data_timeout`) start a fresh session and run bring-up before the next case (MIM-601). Every launch can end in a timeout code, so a failure early in `SizeAlignmentMatrix` costs the rest of the session.
- Rows 4 to 16 each start with a preflight readback of SS_BAR, ATT and interleave. A mismatch fails the test before CreateDevice.
- The CCE DMRISC remap is compared with UMD's values once per process, right after the first CreateDevice. Chippy bring-up programs the remap and releases the uncore; nothing in Metal or UMD rewrites the remap at CreateDevice (startup and exit reset only the harts), so the comparison checks bring-up's values.
- Rows 4 to 16 are 2x only. Each `TEST_P` also skips at runtime from the descriptor's topology.
- Rows 6 to 15 run one route each, so a hang in one route does not lose the others.
- Row 16 runs last because it includes routed destinations.

## Contract tests

The `MimirEmu*` cases check the runtime through its public API only: they open a unit `MeshDevice`, launch Programs through the mesh command queue, and reach GDDR and TL1 through the `mimir_contract.hpp` helpers. They have no row in the run order, no preflight and no hardware-state checks, and run in one invocation:

```
TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/mimir_tests --gtest_filter='*MimirEmu*'
```

| File | Cases |
|---|---|
| `test_mimir_host_tl1.cpp` | `CceSramRoundTripThroughUnitMesh`; `CceSramRoundTripThroughMetalCluster` and `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster`, which open a `Cluster` directly and skip without a chippy server |
| `test_mimir_host_dram.cpp` | `AllocatedDramBufferHostLoopback`, `DramChannelsDoNotAliasThroughPublicDeviceApi` |
| `test_mimir_fw_load.cpp` | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` |
| `test_mimir_kernel_load.cpp` | `HartZeroRunsDramKernel`, `AllHartsRunDramKernel` |
| `test_mimir_local_dram.cpp` | `MimirEmuSameMimirDirect/Idma*` and `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr`: local GDDR by iDMA; `MimirEmu.AllCcesCopyLocalMimirBlock` |
| `test_mimir_remote_dram.cpp` | `MimirEmuCrossMimirNoc/CopiesGddr*` and `MimirEmuCrossMimirNoc/AllHartsWriteGddr`: remote GDDR by hart loads and stores; `CopiesEveryMimirBlock` |
| `test_mimir_tl1.cpp` | `WritesCrossMimirCceSram`, `PrefetchesLocalGddrToRemoteCceSram` |

`is_cross_mimir_case()` picks local or remote partitions from the instantiation prefix, so keep `CrossMimir` in the prefix of any remote-partition instantiation.

## Tensor Prefetcher

Rows 17 onward cover the Tensor Prefetcher on CCEs. They use the same environment and timeout prefix as rows 2b onward. Run them after a fresh session and bring-up (see Fresh-session rule), one test per invocation, in this order.

| # | Filter | Covers | Descriptors |
|---|---|---|---|
| 17 | `MimirPrefetcher.SupportPreconditionsHold` | Prefetcher preconditions hold (`distributed::cce_tensor_prefetcher_preconditions(mesh).ok`); one sender per DRAM view | all |
| 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | A sender CCE whose GO_MSG reads INIT fails the preconditions, naming that CCE | all |
| 19 | `MimirPrefetcher.SupportStartStopSucceeds` | Start and Stop with no requests | all |
| 19a | `MimirPrefetcher.SupportPublicStartRejectsCceSenders` | The public API leaves CCE senders to the internal entry point: `IsTensorPrefetcherSupported` reports false, and `StartTensorPrefetcher` throws naming `start_cce_tensor_prefetcher` | all |
| 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | Preconditions stay ok while a receiver Program runs on a sender CCE | all |
| 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | DRAM-receiver pipe set state block, config page and credit lines; same-Mimir receiver | all |
| 22 | `MimirPrefetcher.PipeLayoutRemoteReceiver` | The same with a receiver on the other Mimir, receiver order kept | 2x only |
| 23 | `MimirPrefetcher.PipeLayoutTwoSenders` | Two senders, one receiver each; a second such pipe set takes disjoint ranges | 2x only |
| 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | Rejects aliased, sender-as-receiver and duplicate receivers | all |
| 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | Test sender into a discarding receiver, without the manager; both ends' counters agree | all |
| 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | Test sender into a validating receiver on the same Mimir | all |
| 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | The validator reports a mismatch for a wrong seed | all |
| 28 | `MimirPrefetcher.PipeSmokeResize` | Three page sizes in one pipe set, with resize and wrap padding | all |
| 29 | `MimirPrefetcher.PipeSmokeValidatorD2d` | Validating receiver on the other Mimir | 2x only |
| 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | Receiver drains until the host stops it | all |
| 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | The receiver holds a full FIFO, so the sender gives CREDIT_TIMEOUT; then the host releases it | all |
| 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | The receiver holds every page, so the sender's final barrier gives DRAIN_TIMEOUT | all |
| 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | No sender: the receiver drains host-credited pages, then its wait gives CREDIT_TIMEOUT | all |
| 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | A second sender and validator pair resumes from the pointers the first left in TL1 | all |
| 35 | `MimirPrefetcher.LifecycleStartStop` | Prefetcher Start and Stop; the sender reports Stopped | all |
| 36 | `MimirPrefetcher.LifecycleStartStopTwice` | A second Start zeroes the control block the first session left; an unknown command left in ring slot 0 is never read | all |
| 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | Start fails on a sender CCE that runs a receiver Program, before it launches or zeroes anything | all |
| 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | Queue rejects a pipe set whose receiver is a sender CCE | all |
| 39 | `MimirPrefetcher.LifecycleWaitCq` | A WAIT_SIGNAL holds the sender until the command queue writes its slot | all |
| 40 | `MimirPrefetcher.LifecycleDrainAtStop` | Stop's DRAIN holds the sender until an unacked credit is acked, then STOP | all |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | One prefetch, CCE 0 to CCE 1, then Start, Queue and Stop again | all |
| 42 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal3To2` | One prefetch, CCE 3 to CCE 2, on the second Mimir | 2x only |
| 43 | `MimirPrefetcher.PrefetchOnePagePerSessionD2d0To2` | One prefetch, CCE 0 to CCE 2, one D2D hop | 2x only |
| 44 | `MimirPrefetcher.PrefetchOnePagePerSessionD2d3To1` | One prefetch, CCE 3 to CCE 1, one D2D hop | 2x only |
| 45 | `MimirPrefetcher.PrefetchFanOut0To123` | Fan-out from CCE 0 to CCEs 1, 2 and 3 | 2x only |
| 46 | `MimirPrefetcher.PrefetchFanOut3To012` | Fan-out from CCE 3 to CCEs 0, 1 and 2 | 2x only |
| 47 | `MimirPrefetcher.PrefetchTwoSenders01To2` | Two senders, CCEs 0 and 1, into two pipe sets on CCE 2 | 2x only |
| 48 | `MimirPrefetcher.PrefetchTwoSenders02To3` | Two senders, CCEs 0 and 2, into two pipe sets on CCE 3 | 2x only |
| 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | A block larger than a stage third, in sub-chunks through two stage slots | all |
| 50 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkD2d0To2` | The same across D2D | 2x only |
| 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | Blocks smaller than a stage third, two per stage slot | all |
| 52 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdD2d0To2` | The same across D2D | 2x only |
| 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | A round that ends in a partial stage chunk | all |
| 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | A block above the default stage third, in one-tile sub-chunks | all |
| 55 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdD2d0To2` | The same across D2D | 2x only |
| 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | One Queue call split into two request pages; local only, since the split is on the host | all |
| 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | Tensors A, B, A with different page sizes; resize and wrap | all |
| 58 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaD2d0To2` | The same across D2D | 2x only |
| 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | Resize padding and wraps in a FIFO the page size does not divide | all |
| 60 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeD2d0To2` | The same across D2D | 2x only |
| 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pipe set 1, then 2, then 1, resuming mid-FIFO | all |
| 62 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchD2d0To2` | The same across D2D | 2x only |
| 62a | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/ReceiverSwitch0To1Then2` | pipe set 1 to CCE 1, then pipe set 2 to CCE 2 across D2D, then pipe set 1 again | 2x only |
| 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | A WAIT_SIGNAL fence holds delivery until the slot is written | all |
| 64 | — | Removed on 2026-10-29: trace capture needs fast dispatch, and Mimir runs slow dispatch only | — |
| 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | Queue rejects a K-row-major tensor | all |
| 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | Queue rejects a streaming tensor | all |
| 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | Queue rejects a request past the tensor | all |
| 68 | `MimirPrefetcher.QueueRejectsRangePastView` | Queue rejects a request past the DRAM view | all |
| 69 | `MimirPrefetcher.PrefetchRecoversAfterMismatchD2d2To0` | Wrong-seed validator reports MISMATCH on every word of the tensor's page; the sender stops OK | 2x only |
| 70 | `MimirPrefetcher.PrefetchRecoversAfterCreditTimeoutD2d1To3` | A request larger than the FIFO gives CREDIT_TIMEOUT; the host drops the requests after it and Stop throws, naming the sender | 2x only |
| 71 | `MimirPrefetcher.PrefetchRecoversAfterDrainTimeoutD2d1To3` | A receiver holds a request, so Stop's DRAIN gives DRAIN_TIMEOUT and Stop throws | 2x only |

Notes on the rows:
- Rows that need a second Mimir skip at runtime on `mimir_1x1`.
- Every row that checks a receiver's FIFO state also checks the 256 B after the FIFO end against a pattern written before the run, so a write past the FIFO end fails the row.
- The `PrefetchRecoversAfter*` rows (69-71) run last. Rows 70-71 end with a sender timeout and a stalled receiver; row 69 with a validator mismatch.
- For a JUnit report, add `--gtest_output=xml:<file>` to each command.

## Upstream data-movement tests on Mimir: dispositions

Every source in the existing DM suite gets exactly one disposition, picked by the first value in the rule below that fits. The ports are `TEST_P` suites instantiated with the `DmSuitePort` prefix, and every port fixture starts with `MimirDm`, so their filters are written `*MimirDm<Name>*`. The 44 cases of the first port all passed on `mimir_2x_package` on 2026-10-21 (soc-c-26) and on `mimir_1x1` on 2026-10-21. On 2026-10-20 (soc-zebu-03), `MimirDmIdma.Copy/RemoteTl1` and `Copy/RemoteGddr` failed on `mimir_2x_package` with `ack_timeout`: the data never landed, on the write and the read legs, and the cause is not known. A later revision then changed every port suite and added seven cases (51 in all). On `mimir_2x_package` all 51 and the `MimirKernelLoad` cases passed on 2026-10-22 (soc-zebu-04, one fresh session). An earlier session on 2026-10-21 (soc-zebu-01) passed 23 cases, then `Copy/OwnTl1` failed (acked never came, the data never landed) and `DramUnary.ReaderWriterHandshake/Cce2` hit the host deadline; both passed on soc-zebu-04, so they are recorded as that session's failures, cause not known. On `mimir_1x1` the 46 follow-up cases that run there and the `MimirKernelLoad` cases passed on 2026-10-23 (soc-zebu-03, one fresh session); the other 5 need two Mimirs or CCEs 2 and 3.

| Value | Rule |
|---|---|
| `port` | The upstream test is ported to a Mimir analogue |
| `covered` | The upstream test cannot run, but a Mimir test written for another purpose (kernel load, local or remote DRAM or TL1, Tensor Prefetcher, cache, atomics or transaction IDs) exercises its intent on that descriptor |
| `blocked` | An analogue is possible but needs a named capability or runtime change |
| `no-analogue` | Mimir has no analogue at all: no multicast, no NoC atomics, no PCIe, Eth, compute, L1 banks or worker cores |
| `out-of-scope` | Not a device data-movement test: a helper, host-CPU or mock-device test, or a separate executable |

Source paths are relative to `tests/tt_metal/tt_metal/`. A `gap` in a covered-by column means no existing test covers that descriptor. A `—` means the row has no evidence column. Covered-by filters are glob patterns that allow for the instantiation prefix and parameter suffix. A 2x-only test is never listed under 1x1.

**`data_movement/sources.cmake` (39 tests plus `dm_common.cpp`)**

| Source | Disposition | Covered by: 2x | Covered by: 1x1 | Reason / prerequisite | Case overrides |
|---|---|---|---|---|---|
| `data_movement/dram_unary/test_unary_dram.cpp` | port | `*MimirDmDramUnary*`; interim, by iDMA: `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*`, `*MimirLocalDram.LoopbackChecksIntermediate*` | `*MimirDmDramUnary*`; interim, by iDMA: `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*`, `*MimirLocalDram.LoopbackChecksIntermediate*` | Two harts of one CCE, SPA data path, DRAM semaphore; the interim MimirLocalDram cases move the data by iDMA, not by hart loads and stores | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/one_to_all/test_one_to_all.cpp` | covered | `*MimirRemoteMixed.FanOutFanIn*`, `MimirPrefetcher.PrefetchFanOut0To123`, `MimirPrefetcher.PrefetchFanOut3To012` | gap | Unicast cases only; 1x1 gap: one_to_all unicast fan-out | Multicast* and *Semaphore* cases: no-analogue (no multicast, no NoC semaphore atomics); `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/one_to_all/test_multicast_schemes.cpp` | no-analogue | — | — | No multicast on Mimir | — |
| `data_movement/loopback/test_loopback.cpp` | covered | `*MimirLocalTl1.SameMimirCopy*` | `*MimirLocalTl1.SameMimirCopy*` | No CCE NoC; same-chiplet TL1 copy is the intent | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/reshard_hardcoded/test_reshard_hardcoded.cpp` | no-analogue | — | — | Hardcoded Tensix/CB kernel; no worker cores | — |
| `data_movement/deinterleave_hardcoded/test_deinterleave_hardcoded.cpp` | no-analogue | — | — | Hardcoded Tensix/CB kernel; no worker cores | — |
| `data_movement/conv_hardcoded/test_conv_hardcoded.cpp` | no-analogue | — | — | Hardcoded Tensix/CB kernel; no worker cores | — |
| `data_movement/one_to_one/test_one_to_one.cpp` | covered | `*MimirLocalTl1*`, `D2dDirect/MimirRemoteTl1.WriteRead/*`, `D2dRouted/MimirRemoteTl1.WriteRead/*`, `MimirPrefetcher.PrefetchOnePagePerSessionD2d0To2`, `MimirPrefetcher.PrefetchOnePagePerSessionD2d3To1`, `MimirPrefetcher.PrefetchOnePagePerSessionLocal3To2` | `*MimirLocalTl1*`, `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | No CCE NoC; TL1-to-TL1 copy and prefetch cover the intent | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/one_from_one/test_one_from_one.cpp` | covered | `*MimirLocalTl1*`, `D2dDirect/MimirRemoteTl1.HostInitRemoteRead/*`, `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/*` | `*MimirLocalTl1*`; gap: host-initiated remote read | 1x1 gap: host-initiated remote read | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/core_bidirectional/test_core_bidirectional.cpp` | covered | `*MimirRemoteTl1Bidir*.Concurrent*` | gap | PacketSizes only (7 of 9 TEST_F cases skip upstream); 1x1 gap: same-chiplet instances are separate launches, not concurrent | — |
| `data_movement/one_from_all/test_one_from_all.cpp` | covered | `*MimirRemoteMixed.FanOutFanIn*`, `MimirPrefetcher.PrefetchTwoSenders01To2`, `MimirPrefetcher.PrefetchTwoSenders02To3` | gap | 1x1 gap: fan-in/all-to-all on mimir_1x1 | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/all_to_all/test_all_to_all.cpp` | covered | `*MimirRemoteMixed.FanOutFanIn*`, `MimirPrefetcher.PrefetchTwoSenders01To2`, `MimirPrefetcher.PrefetchTwoSenders02To3` | gap | 1x1 gap: fan-in/all-to-all on mimir_1x1 | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/all_from_all/test_all_from_all.cpp` | covered | `*MimirRemoteMixed.FanOutFanIn*`, `MimirPrefetcher.PrefetchTwoSenders01To2`, `MimirPrefetcher.PrefetchTwoSenders02To3` | gap | 1x1 gap: fan-in/all-to-all on mimir_1x1 | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/interleaved/test_interleaved.cpp` | blocked | — | — | Interleaved bank addressing from a CCE (needs a runtime change: int64 device bank offsets or 64-bit per-view args) | Sync cases: blocked (CBs); L1 cases: no-analogue (no L1 banks) |
| `data_movement/one_packet/test_one_packet.cpp` | covered | `D2dDirect/MimirRemoteTl1.SizeAlignment/*` | gap | SizeAlignment runs with read_back=false; 1x1 gap: sub-word and odd-size TL1 transfers; iDMA max packet size is in iDMA probe case 4 | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/interleaved_to_sharded_hardcoded/test_interleaved_to_sharded_hardcoded.cpp` | no-analogue | — | — | Hardcoded Tensix/CB kernel; no worker cores | — |
| `data_movement/multi_interleaved/test_multi_interleaved.cpp` | blocked | — | — | Interleaved bank addressing from a CCE (needs a runtime change: int64 device bank offsets or 64-bit per-view args); CBs | — |
| `data_movement/dram_sharded/test_dram_sharded.cpp` | covered | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirRemoteDram.ReadToTl1*`, `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1`, `MimirPrefetcher.PrefetchOnePagePerSessionLocal3To2`, `MimirPrefetcher.PrefetchOnePagePerSessionD2d0To2`, `MimirPrefetcher.PrefetchOnePagePerSessionD2d3To1` | `*MimirLocalDram.CceReadsDramToTl1*`, `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | Intent: read DRAM shards into TL1 | *Trid* cases: covered by `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr*`; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/transaction_id/test_transaction_id.cpp` | covered | `IdmaTransactionId/MimirTridIdma.BarrierThenDependent*`, `IdmaTransactionId/MimirTridIdma.UniqueIds*` | `IdmaTransactionId/MimirTridIdma.BarrierThenDependent*`, `IdmaTransactionId/MimirTridIdma.UniqueIds*` | iDMA command-buffer trids: unique trids, per-trid ack wait, then the dependent transfer; final data gates; the dependent transfer's data gates too (the read-after-write destination, and the write-after-read read checked at ack) | `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `data_movement/direct_write/test_direct_write.cpp` | covered | `D2dDirect/MimirRemoteTl1.SizeAlignment/*` | gap | 4 B case of SizeAlignment; upstream tests inline dword writes, which the CCE does not have, so the 4 B CPU store is a stand-in; 1x1 gap: sub-word direct write | Mcast cases: no-analogue |
| `data_movement/pcie_read_bw/test_pcie_read_bw.cpp` | no-analogue | — | — | No PCIe | — |
| `data_movement/pcie_write_bw/test_pcie_write_bw.cpp` | no-analogue | — | — | No PCIe | — |
| `data_movement/device_pcie_loopback/test_device_pcie_loopback.cpp` | no-analogue | — | — | No PCIe | — |
| `data_movement/pcie_mid_cleanup/test_pcie_mid_cleanup.cpp` | no-analogue | — | — | No PCIe | — |
| `data_movement/atomics/test_atomic_semaphore_bandwidth.cpp` | covered | `CceAtomics/MimirAtomicLocal.Hotspot*` | `CceAtomics/MimirAtomicLocal.Hotspot*` | The value and count sweep as amoadd.w on a cached own-TL1 word with one, two and eight harts; the NoC-atomic form has no ITN equivalent | — |
| `data_movement/multicast_atomics/test_multicast_atomic_semaphore.cpp` | no-analogue | — | — | No multicast, no NoC atomics | — |
| `data_movement/noc_api_latency/test_noc_api_latency.cpp` | no-analogue | — | — | NoC API latency; no CCE NoC | — |
| `data_movement/noc_estimator_tests/test_noc_estimator.cpp` | no-analogue | — | — | NoC estimator; no CCE NoC | — |
| `data_movement/dram_neighbour/test_dram_neighbour.cpp` | covered | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirRemoteDram.ReadToTl1*` | `*MimirLocalDram.CceReadsDramToTl1*` | Intent: read the near DRAM bank | — |
| `data_movement/matmul/test_matmul_1d.cpp` | no-analogue | — | — | DM multicast and NoC semaphores; no CCE NoC | — |
| `data_movement/matmul/test_matmul_1d_v2.cpp` | no-analogue | — | — | DM multicast and NoC semaphores; no CCE NoC | — |
| `data_movement/matmul/test_matmul_2d.cpp` | no-analogue | — | — | DM multicast and NoC semaphores; no CCE NoC | — |
| `data_movement/quasar_cache/test_quasar_cache.cpp` | port | `*MimirDmCache*` | `*MimirDmCache*` | cce_cache_ops on TL1; cache probes done. `QuasarL1DCacheOps.InvalidateFull` is `L1InvalidateFull`; `L2InvalidateFreshRead` is the L2-only fresh read, checked by a cached hart read where upstream reads back on the host | — |
| `data_movement/quasar_cache_perf/test_quasar_cache_perf.cpp` | port | `*MimirDmCachePerf*` | `*MimirDmCachePerf*` | Functional only, nightly; no timing asserts; cache probes done | — |
| `data_movement/quasar_examples/quasar_idma/test_idma_example.cpp` | port | `*MimirDmIdma*`, `*MimirLocalDram*` | `*MimirDmIdma*`, `*MimirLocalDram*` | cce_idma_copy; iDMA probes done. `*MimirLocalDram*` is the local-GDDR matrix (every CCE, hart, view, size and alignment) on `kModeTridBatch`; `MimirDmIdma` uses the single-command modes | IDMA_1D_Strided: port as `Strided1D` (own TL1) and `Strided1DLocalGddr` (local GDDR source), with 64 B elements, and as `Strided1DSubLine` and `Strided1DSubLineLocalGddr` with upstream's 8 B elements and 16 B source stride; remote strided endpoints not ported |
| `data_movement/quasar_examples/quasar_addrgen/test_addrgen_example.cpp` | port | `*MimirDmAddrgen.Pattern/Strided*:*MimirDmAddrgen.Pattern/Face_*` | `*MimirDmAddrgen.Pattern/Strided*:*MimirDmAddrgen.Pattern/Face_*` | Pop addresses into TL1 and compare on host; `addrgen_reset` probe done; explicit-count pops (`pop_*_addrgen<ADDRGEN_0>(1)`) work around tt-metal #59983 (the count-less pop encodes rs1 = x1); the banking registers stay at reset, as upstream: a one-bank banking loop from a probe run that also changed the pops was removed after every addrgen, im2col and strided iDMA case passed without it on 2026-10-22 | Interleaved_Banking: no-analogue (encodes ATT endpoint IDs 20..23) |
| `data_movement/quasar_examples/quasar_addrgen/test_tensor_accessor_addrgen.cpp` | covered | `*MimirDmAddrgen.Pattern/Strided*:*MimirDmAddrgen.Pattern/Face_*`, `*MimirDmMeshBufferDram*` | `*MimirDmAddrgen.Pattern/Strided*:*MimirDmAddrgen.Pattern/Face_*`, `*MimirDmMeshBufferDram*` | Needs TensorAccessor buffers, dataflow buffers and Tensix workers; the HW addrgen walks are covered by `MimirDmAddrgen` and interleaved DRAM pages by `MimirDmMeshBufferDram` | — |
| `data_movement/quasar_examples/quasar_im2col/test_im2col_example.cpp` | port | `*MimirDmAddrgen.Pattern/Im2Col_*` | `*MimirDmAddrgen.Pattern/Im2Col_*` | Pop addresses into TL1 and compare on host; `addrgen_reset` probe done; the loop index resets to 0 at loop end, as the RTL notes describe (neosim overlay-addrgen-rtl-semantics.md; tensix-ip_docs overlay/rocc/address_generator.md); `addrgen_api.hpp:43-44` says modulo and is out of date | — |
| `data_movement/quasar_narrow_row/test_pack_untilize_narrow_row.cpp` | no-analogue | — | — | Compute; no Tensix | — |
| `data_movement/dm_common.cpp` | out-of-scope | — | — | Helper, not a test | — |

**Sources outside `data_movement/`**

| Source | Disposition | Covered by: 2x | Covered by: 1x1 | Reason / prerequisite | Case overrides |
|---|---|---|---|---|---|
| `api/test_direct.cpp` | covered | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | ReaderOnly and WriterOnly only | ReaderWriter: blocked (DFB); Datacopy cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/test_runtime_args.cpp` | port | `*MimirKernelLoad.ArgsReplaceStale*`, `*MimirDmRuntimeArgs*` | `*MimirKernelLoad.ArgsReplaceStale*`, `*MimirDmRuntimeArgs*` | TensixIllegalTooManyRuntimeArgs and TensixIllegallyModifyRTArgs ported as `MimirDmRuntimeArgs` cases; ArgsReplaceStale keeps the arg count, so it does not cover the second | Legacy RTA/CRTA: covered by `MimirKernelLoad.ArgsReplaceStale` (cce_args_echo); Quasar CRTA: blocked (KernelSpec is TENSIX-only); Compute and Eth cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_alias_dataflow_buffer.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue |
| `api/dataflow_buffer/test_borrowed_memory_dataflow_buffer.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue |
| `api/dataflow_buffer/test_dataflow_buffer_apis.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue |
| `api/dataflow_buffer/test_dataflow_buffer_base.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_dataflow_buffer_configs.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_dataflow_buffer_disjoint_slots.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue |
| `api/dataflow_buffer/test_dataflow_buffer_edge_cases.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_dataflow_buffer_intra.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_dataflow_buffer_multinode.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue; `_2_0` variants: blocked (KernelSpec is TENSIX-only) |
| `api/dataflow_buffer/test_dataflow_buffer_overrides.cpp` | blocked | — | — | `supports_dfbs=false` on DRAM cores; DFB spec is TENSIX-only | DM-Tensix and INTRA cases: no-analogue |
| `api/dataflow_buffer/dfb_init_timing_bench.cpp` | out-of-scope | — | — | Separate executable (`api/CMakeLists.txt:99`) | — |
| `api/test_scoped_lock_cache.cpp` | port | `*MimirDmScopedLockClm*` | `*MimirDmScopedLockClm*` | CLM cases (`:540-555`) on two harts of one CCE; cache probes done | DFB and handshake cases: blocked; Scratchpad and LTA cases: no-analogue (Tensix-DM abstractions) |
| `test_quasar_trace.cpp` | blocked | — | — | Trace needs fast dispatch | — |
| `test_quasar_mesh_workloads.cpp` | blocked | — | — | KernelSpec is TENSIX-only (`add_kernel` with `HalProgrammableCoreType::TENSIX` in `tt_metal/impl/metal2_host_api/program_spec/construction/kernel_lowering.cpp:619`); every workload pairs DM kernels with a compute kernel | Compute-output checks: no-analogue; TestInterleavedWorkloadsAcrossTwoCQs also needs a second CQ |
| `test_quasar_compute_kernels.cpp` | no-analogue | — | — | Compute; no Tensix | — |
| `llk/test_quasar_mailboxes.cpp` | no-analogue | — | — | Compute/Tensix mailboxes | — |
| `api/metal2_host_api/unit_tests/*` | out-of-scope | — | — | Metal 2.0 mock CPU tests; with the two rows below they are the ProgramSpec and ProgramRunArgs tests (no test_program_spec.cpp / test_program_run_args.cpp exists) | — |
| `api/metal2_host_api/integration_tests/{binding_loopbacks,kernel_args_loopbacks,scratchpad,mesh_workload_factories}.cpp` | blocked | — | — | Device tests built on KernelSpec, which is TENSIX-only (`add_kernel` with `HalProgrammableCoreType::TENSIX` in `tt_metal/impl/metal2_host_api/program_spec/construction/kernel_lowering.cpp:619`) | — |
| `api/metal2_host_api/integration_tests/scratchpad_fast_dispatch.cpp` | blocked | — | — | Fast dispatch, and KernelSpec is TENSIX-only | — |
| `api/metal2_host_api/integration_tests/{compute_semaphore,llk_operand_mul}.cpp` | no-analogue | — | — | Compute; no Tensix | — |
| `api/metal2_host_api/kernel_compilation_tests/*` | out-of-scope | — | — | Kernel compilation against a mock device; nothing runs on a device | — |
| `test_dram_loopback_single_core.cpp` | covered | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | Tensix loopback; Mimir DRAM-to-TL1-to-DRAM copies cover the intent | Eth cases: no-analogue |
| `api/test_dram.cpp` | covered | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | `*MimirLocalDram.CceReadsDramToTl1*`, `*MimirLocalDram.CceWritesTl1ToDram*` | Tensix loopback x2 and double-buffered | Eth cases: no-analogue |
| `test_single_dm_l1_write.cpp` | covered | `KernelLoad/MimirKernelLoad.*`, `MimirKernelLoad.SameBinaryAllCcesUnicast` | `KernelLoad/MimirKernelLoad.*`, `MimirKernelLoad.SameBinaryAllCcesUnicast` | SingleDmL1Write by the per-CCE `MimirKernelLoad` cases | GridProbeStep0 and FullGridDmL1Write_L1a: covered by `MimirKernelLoad.SameBinaryAllCcesUnicast` (every CCE); FullGridCompute_L1c and GridMulticastFanOut: no-analogue |
| `test_quasar_mesh_buffers.cpp` | port | `*MimirDmMeshBufferDram*` | `*MimirDmMeshBufferDram*` | MeshBufferWriteReadDRAM and MeshBufferMultipleWriteReadRoundsDRAM (`:67,88`); host DRAM MeshBuffer placement probe done (see Data-movement port probe results) | L1 and sharded L1: no-analogue; MeshBufferCrossCQWriteReadRoundsDRAM: blocked (multi-CQ) |
| `test_quasar_semaphores.cpp` | no-analogue | — | — | NoC semaphore increments and NoC reads; no NoC semaphore atomic on Mimir | — |
| `test_quasar_events.cpp` | blocked | — | — | KernelSpec is TENSIX-only (`add_kernel` with `HalProgrammableCoreType::TENSIX` in `tt_metal/impl/metal2_host_api/program_spec/construction/kernel_lowering.cpp:619`); single-CQ events work in slow dispatch | CrossCQEventHandoff* and RecordEventToHostFromBothCQs: also need a second CQ |
| `test_quasar_fds.cpp` | no-analogue | — | — | No Tensix FDS | — |
| `test_quasar_sub_devices.cpp` | no-analogue | — | — | No worker cores | — |
| `llk/test_quasar_bfd_datacopy.cpp` | no-analogue | — | — | Compute; no Tensix | — |
| `noc/test_quasar_att_address.cpp` | out-of-scope | — | — | Host CPU test | — |
| `noc/test_quasar_att_config.cpp` | out-of-scope | — | — | Host CPU test | — |
| `noc/test_quasar_att_image.cpp` | out-of-scope | — | — | Host CPU test | — |
| `api/test_prefetcher_pipe.cpp` | no-analogue | — | — | Metal 2.0 KernelSpec worker kernels; no worker cores | — |
| `api/test_prefetcher_pipe_dram_sender.cpp` | no-analogue | — | — | Receivers are worker cores; `build_dram_sender_mapping` throws on CCE DRAM cores (`dram_sender_topology.cpp:70-74`); the Mimir DRAM-receiver pipe set is covered by the `MimirPrefetcher` `PipeLayout*`, `PipeSmoke*`, `Prefetch*` and `PrefetchRecoversAfter*` tests | — |

### Data-movement port probe results

Commit hashes in this and the later dated sections may be from before a rebase and may not be on the branch.

Each probe was run on the `mimir_2x_package` emulator (soc-c-30 and soc-zebu-03). Columns: probe, result (yes/no/hang), date, commit and run log (paths are relative to the session scratchpad). The probes ran on 2x only; the ports that replaced them passed on `mimir_1x1` on 2026-10-21.

| Probe | Result | Date | Run log and commit | Rows that depend on it |
|---|---|---|---|---|
| Cache host-visibility: are cached TL1 stores visible to the host without a flush? | no (host saw 0 of 64 cached stores without a flush; after a flush it sees them) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_probes/mimir_2x_package_HostSeesCachedStores.log` | quasar_cache, quasar_cache_perf, test_scoped_lock_cache |
| `tt.cache.*` trap: do the instructions trap (a trap is a hang)? | no (no trap; all four forms returned) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_probes/mimir_2x_package_CacheInstrTrap.log` | quasar_cache, quasar_cache_perf, test_scoped_lock_cache |
| iDMA case 1: own TL1 to own TL1 (VC 5), package-global SPA operands | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_OwnTl1.log` | quasar_idma |
| iDMA case 2: NoC-mode command-buffer request (`idma_en=0`) | no (never showed free space, nothing issued, no hang), so a CCE has no usable NoC interface: its command buffers' NoC mode, which the NoC dataflow API uses, issues nothing. NoC-based upstream tests are covered by CCE-native tests or have no analogue | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_NocCmdbuf.log` | quasar_idma and every `covered` NoC movement row |
| iDMA case 3a: sibling TL1 (write VC 2, read VC 5) | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_SiblingTl1.log` | quasar_idma |
| iDMA case 3b: local GDDR0 (write VC 0, read VC 5) | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_LocalGddr.log` | quasar_idma |
| iDMA case 3c: remote TL1, kernel loading the remote destination | hang (no status in 400 s; session wedged) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_RemoteTl1.log` | quasar_idma |
| iDMA case 3c rerun: remote TL1, host-verified (write VC 3, read VC 5) | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_RemoteTl1_run2.log` | quasar_idma |
| iDMA case 3d: remote GDDR, host-verified | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_RemoteGddr.log` | quasar_idma |
| iDMA case 4: maximum packet size (8 KiB) | yes (landed, acked) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_idma/mimir_2x_package_MaxPacket.log` | quasar_idma, one_packet |
| `addrgen_reset` hang | no hang (returns); pops advanced once both the explicit count and the one-bank loop were in place (one run changed both) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_probes/mimir_2x_package_AddrgenReset.log, ..._AddrgenDiag.log, ..._AddrgenReset_fix.log` | quasar_addrgen, quasar_im2col |
| Host DRAM MeshBuffer placement | yes (banks 0-3 at the expected address in their own view; round trip matched) | 2026-10-20 | `3ef0a46e42a` + uncommitted DM-suite port changes; `scratchpad mm8_probes/mimir_2x_package_InterleavedPlacement.log` | test_quasar_mesh_buffers |

### Hand checks

The table is kept by hand, with no checker script. These four checks are redone whenever the table changes:
1. Every `data_movement/sources.cmake` source has exactly one row.
2. Every covered-by filter that is not `gap` or `—` matches at least one test in `mimir_tests --gtest_list_tests`. A 2x-only test also lists on 1x1, so the 1x1 column names only tests that run there.
3. Every `DmSuitePort/` test listed by `--gtest_list_tests --gtest_filter='DmSuitePort/*'` is matched by some covered-by filter and by some run row.
4. Every test listed by `--gtest_list_tests --gtest_filter='CceCache/*:CceAtomics/*:IdmaTransactionId/*:CceKernelCompile/*'` is matched by exactly one row from 81 to 130.

## Running the data-movement ports

These rows run the `DmSuitePort` suites by hand. They continue from row 71, with the same environment and timeout prefix as rows 2b onward. Each case runs as its own invocation (list them with `--gtest_list_tests --gtest_filter='DmSuitePort/*'`, with the descriptor selected by `TT_METAL_SOC_DESC`, or by `TT_METAL_EMU_SOC_DESC` with `TT_METAL_EMU_SERVER` also set: the `MimirDmMeshBufferDram` case names end in the descriptor name, and without a selected descriptor they end in `Unconfigured` and match nothing). Add `--gtest_output=xml:<dir>/<descriptor>_<row>.xml` to each command; read the reports against the covered-by columns above. On `mimir_1x1` (2026-10-21), 80 cases ran (the 44 `DmSuitePort/*` cases of the first port and the 36 Tensor Prefetcher rows marked "all"): 75 passed, 5 skipped, 0 failed. The skips are `MimirDmIdma.Copy/RemoteTl1` and `Copy/RemoteGddr` (need two Mimirs), `MimirDmDramUnary.ReaderWriterHandshake/Cce2` and `Cce3` (1x1 has 2 CCEs), and `TraceCaptureReplay` (always skips). On `mimir_1x1` (2026-10-23, soc-zebu-03, at `3a3d04f9bd2`), the later revision's 46 `DmSuitePort/*` cases that run there and the 9 `MimirKernelLoad` cases of row 3 that run there all passed (55 of 55). The 5 `DmSuitePort/*` cases that skip there (`MimirDmIdma.Copy/RemoteTl1`, `Copy/RemoteGddr` and `Copy/RemoteTl1KernelVerified`, and `MimirDmDramUnary.ReaderWriterHandshake/Cce2` and `Cce3`) were not run. Rerun the `MimirKernelLoad` cases (row 3) with these rows: the later revision changed its echo kernel.

CI: `mimir_tests` is built only with `TT_UMD_BUILD_GRENDEL_JTAG=ON`, which is off by default, and no CI runner has a Mimir emulator. So no CI job runs them; these rows are run by hand.

These four cases test a contract upstream assumes; if one fails on a correct emulator, record it as a finding, not a test bug: `MimirDmCache.Op/HartToHartCoherent` (a consumer's cached copy sees the producer's flushed stores without an invalidate), `MimirDmCachePerf.WritePath/CachedFastFlush` (no fence before the FLUSH64 writes), `MimirDmScopedLockClm.CacheOps/FlushOnRelease` (the release flush is in TL1 at the first read) and `MimirDmIdma.Copy/RemoteTl1KernelVerified` (the kernel loads a remote TL1 destination). All four passed on `mimir_2x_package` on 2026-10-22.

Also record failures of `MimirAtomicLocal.LockedAdd`'s `kOpLockAdd*` legs and acquire-round leg 0 as findings. Upstream assumes a cached load sees another hart's AMO write and an `amoswap` sees a plain-store release. Leg 0 requires visibility by the next barrier; upstream only needs eventual visibility.

New rule: after any row that ends on a host deadline, start a fresh emulator session and run bring-up before the next row (MIM-601).

| # | Filter | Covers | Descriptors |
|---|---|---|---|
| 72 | `DmSuitePort/MimirDmRuntimeArgs.*` | Too many runtime args and illegal modification are rejected, the stored args are unchanged after a rejection, and a kernel with args at the ceiling launches | all |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.*` | Host DRAM MeshBuffer: interleaved placement per bank, write/read with a per-run pattern, repeated rounds | all |
| 74 | `DmSuitePort/MimirDmIdma.*` | iDMA copies: own TL1, sibling TL1, local GDDR0 and GDDR1, max packet, strided gather of 64 B and of 8 B elements from own TL1 and from local GDDR; remote TL1 (host-verified and kernel-verified) and remote GDDR on 2x only; guards before and after each destination. RemoteTl1 and RemoteGddr failed with `ack_timeout` on 2026-10-20 (soc-zebu-03) and passed on 2026-10-21 (soc-c-26) and 2026-10-22 (soc-zebu-04); OwnTl1 failed the same way on 2026-10-21 (soc-zebu-01) and passed on 2026-10-22; the cause is not known. RemoteTl1KernelVerified hung with no status on its first run (an early probe, 2026-10-20, soc-zebu-03) and passed six times on 2026-10-22, all in one soc-zebu-04 session; it was disabled until then | all (Remote* 2x only) |
| 75 | `DmSuitePort/MimirDmCache.*` | Cache ops on TL1: flush, invalidate (line, whole L1 D$, L2 line), fresh read (L1 and L2, L2 only), coherent hart-to-hart visibility; every store case checks the hart's cached view of its stores. Run `Op/L1InvalidateFull` last: the whole-L1 D$ discard can drop the kernel's own stack | all |
| 76 | `DmSuitePort/MimirDmCachePerf.*` | Write paths, functional only; CachedFastFlush has no fence before the FLUSH64 writes, as upstream | all |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided*:DmSuitePort/MimirDmAddrgen.Pattern/Face_*` | Addrgen strided 1D, 2D and face patterns, popped into TL1 and compared on the host, with the banking registers at reset | all |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_*` | Im2col full image and dilation 1, compared on the host | all |
| 79 | `DmSuitePort/MimirDmDramUnary.*` | Reader and writer harts on one CCE, GDDR to TL1 to GDDR with a DRAM semaphore; the semaphores are at the runtime's addresses, initialised at launch and end at the chunk count; guards before and after the destination and the staging ring | all |
| 80 | `DmSuitePort/MimirDmScopedLockClm.*` | Scoped-lock CLM cases: invalidate on acquire, flush on release (in TL1 at the first read), locked range only; unlocked lines stay cached in both invalidate cases | all |

## CCE cache, atomics and transaction-ID tests

The `CceCache` suites cover the CCE caches, `CceAtomics` covers atomics and `IdmaTransactionId` covers transaction IDs; `CceKernelCompile` only compiles the kernels they add or extend.

### Cache, atomics and transaction-ID probe results

Each probe ran on the `mimir_2x_package` emulator (soc-zebu-04) on 2026-10-22, on all four CCEs, one case per invocation, against `61d03f6e674` plus the uncommitted cache, atomics and transaction-ID test changes. Kernels were built from a frozen copy of `test_kernels/cce`. Logs are in `/localdev/sagarwal/mm4x_runs_2026-10-22/mm4x/probe_logs_final/`.

| Probe | Result | Rows that depend on it |
|---|---|---|
| `CceCache/MimirCacheProbe.EightHartLaunch/*` | yes: all eight harts of every CCE ran a kernel and posted status | Every 8-hart case in these suites |
| `CceCache/MimirCacheProbe.SnoopConfig/*` | `NOC_SNOOP_TL_MASTER_CFG` = 0x6 (default) on every CCE. L2 CONFIGURATION = 0x06060804: 4 banks, 8 ways, 64 sets, 64 B lines (128 KiB). Chippy's reset value (8 banks, 32 sets) and the "4-way" comment in `overlay_addresses.h` do not match it | `MimirCacheCoherenceRace.DirtyLineRace` starting value; `MimirCacheStress` sizes |
| `CceCache/MimirCacheProbe.L2Geometry/*` | Masks identical on every CCE. `cflush.d.l1 x0` alone never reached TL1 (bit 0 never set), so it stops in L2. Replacement is not LRU: at strides of 16 KiB and more the dirty target was evicted after as few as 3 same-set reads and survived some counts above 8, the same way on every CCE. 8 KiB strides (two sets) evicted it at every count from 17. Conflict stride 16 KiB | `MimirCacheStress.ReuseThrash` strides; `DirtyEvictionPartialLine` and `DirtyLineRace` eviction sweeps (24 same-set reads). Probe removed on 2026-10-30; the sizes are kept as constants |
| `CceAtomics/MimirAtomicProbe.TwoHartAmo/*` | yes: 2 harts x 64 amoadd.w and 64 LR/SC adds; totals, return-value sums and the host view all correct. 0 SC failures, so the two harts may barely have overlapped | Every multi-hart AMO case |
| `IdmaTransactionId/MimirTridProbe.Width/*` | TR_ID written as 17 reads back 17 (the register keeps bit 4), but the command counts on trid 1: pending 1 on trid 1, 0 on trid 17. Consistent with MIM-539 (TRID[4] dropped); an out-of-range counter read would look the same | Probe removed on 2026-10-30: MIM-539 is Future Fix, so the 16-ID limit stays; range tests use trids 0-15 |
| `IdmaTransactionId/MimirTridProbe.Scope/*` | shared: while hart 0 had 11 commands pending on trid 5, hart 1 of the same CCE read 11 on its own command buffer. Pending counters are per CCE, not per hart. Whether CCEs share them is not tested | Probe removed on 2026-10-30: no test depends on the scope. `MimirTridIdma.MultiHart` gives each hart its own trids, which is safe either way |

A first pass of these probes compiled the live kernel sources while they were being edited (a relative kernel path resolves against the working directory first, `kernel.cpp` `resolve_path`). That pass was discarded. Its Scope runs failed because the observer kernel was mid-edit.

### Cache, atomics and transaction-ID run order

Rows 81 onward continue from row 80. They use the same environment and timeout prefix as rows 2b onward, plus a fresh session and bring-up before row 81. Run each case as its own invocation (`--gtest_list_tests` with the row's filter lists them) and add `--gtest_output=xml:<dir>/<descriptor>_<row>.xml`. Every suite here is a `TEST_P` over the CCE index (`/Cce0` to `/Cce3`), except where the row says otherwise; 2x-only cases skip at runtime on `mimir_1x1`. "Own row" marks a hang-prone case: run it alone, and after any host deadline or any kernel timeout code start a fresh session and run bring-up before the next row (MIM-601). The exception is a `DirtyLineRace` (row 106) failure, which leaves no iDMA in flight (see Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24): keep the session if `CceCache/MimirCacheProbe.SnoopConfig` on each CCE and `DmSuitePort/MimirDmIdma.Copy/OwnTl1` and `Copy/SiblingTl1` pass in it; otherwise restart. 3 of 3 such checks passed on 2026-12-07.

| # | Filter | Covers | Own row | Descriptors |
|---|---|---|---|---|
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.*` | Compile only: every kernel the cache, atomics and transaction-ID tests add or extend builds for all eight harts of CCE 0; nothing launches | — | all |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/*` | Probe: all eight harts of a CCE run a kernel | yes | all |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/*` | Snoop-master config read by the hart equals the host read and the default 0x6; L2 CONFIGURATION gives 64 B lines and 128 KiB in all | yes | all |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/*` | Probe: two-hart amoadd.w and locked-add totals, return sums and lock breaches | yes | all |
| 85 | — | Removed on 2026-10-30: record only; its results are kept as the L2 constants | — | — |
| 86 | — | Removed on 2026-10-30: record only, and MIM-539 (16 trids) is Future Fix, so there is no change to catch | — | — |
| 87 | — | Removed on 2026-10-29: DuplicateId asserts a pending high water above 1 | — | — |
| 88 | — | Removed on 2026-10-30: record only, and no test depends on the counter scope | — | — |
| 89 | — | Removed on 2026-10-29: record only, and only a per-trid maximum is observable | — | — |

Stop after row 89: the gated cases below take their constants from these results (see Cache, atomics and transaction-ID probe results). Then rerun rows 75, 76 and 80, whose kernels these suites extend (with `Op/L1InvalidateFull` last), before row 90.

`MimirLocalDram` (row 3b) launches `cce_idma_copy`, so any later edit to that kernel adds row 3b to the rerun list. On 2026-10-29 the kernel gained a poll region in `kModeTridBatch` (MIM-560), and every mode but `kModeTridBatch` and `kModeAccumulate` now rejects a nonzero poll region. Rerun every row that launches it: 3a, 3b, 74, 81 (compile), 99-101, 104, 106, 109, 112, 113, 114-125 and 126-130.

| # | Filter | Covers | Own row | Descriptors |
|---|---|---|---|---|
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/*:CceCache/MimirCacheOps.L1DcacheFlushFull/*` | cflush line and whole L1 D$, then the L2 flush; records whether cflush alone reached TL1 | — | all |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/*` | Partial-line cached writes evicted by same-set reads; untouched bytes intact | — | all |
| 92 | `CceCache/MimirCacheSharedL2.*` | Same line and offset, same line other offset, adjacent line: one writer and one reader (the no-flush read records; a shared-L2 read, after the writer's `cflush` and the reader's L1 invalidate only, gates; the read after the full flush and invalidate gates), and eight concurrent writers | — | all |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/*:CceCache/MimirCacheScopedLock.RingWrap/*` | Seven consumers of one producer; a four-slot ring over twelve rounds | — | all |
| 94 | — | Removed on 2026-10-23 together with the since-removed `invalidate_flush_dirty_l2_full()` helper: no case needs INVALIDATEFLUSHDIRTY, and `flush_l2_cache_full` (row 75) covers the L2 full flush | — | — |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/*` | Flush without fence (gates that the data reaches TL1), L1 then L2 flush and the full hierarchy (`cflush.d.l1 x0` then `flush_l2_cache_full` each pass; the data is discarded from L1 between the two flushes, so a no-op `cflush` fails; both gate), producer racing a consumer hart; the full-hierarchy leg runs last | yes | all |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/*` | Whole-L1 D$ discard after a full clean (`cflush.d.l1 x0`, then FLUSH64 of every cacheable TL1 line, in the same asm block), then a FULLINVALIDATE wipe with a bounded poll. A wipe that never reads 0 needs a fresh session, so run this row last | yes | all |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/*_Host_*:*_RemoteCce_*:*_SiblingSpa_SnoopOffInvalidate:*_SiblingSpa_InvalidateOnly` | External-writer probe: host, remote CCE and sibling SPA writers, snoop off with INVALIDATE64 and INVALIDATE64 only; both gate that the reader first held the old value and then reads the new one | yes | all (RemoteCce 2x only) |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/*_SiblingSpa_SnoopOn` | Sibling SPA writer with RegionAttrs bit 30 set on its remap entry 1 (set by ScopedSramRemapSnoop); asserts the cached re-read is fresh with no invalidate | yes | all |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/*_LocalIdma_*` | Same-CCE iDMA writer, snoop off with INVALIDATE64 and INVALIDATE64 only. The writer starts after the reader's warm read. No snoop-on leg: the hardware never snoops a CCE's iDMA writes into its own TL1 (GRENSV-3774, GRENSV-1577). Rows 100-101 leave it out for the same reason | yes, per case | all |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/*_LocalGddrIdma_*` | iDMA from local GDDR, two modes | yes, per case | all |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/*_RemoteGddrIdma_*` | iDMA from remote GDDR, two modes | yes, per case | 2x only |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/*` | Sibling-CCE SPA producer, consumer under the scoped lock | — | all |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/*` | Cached stores flushed and read by the sibling over SPA, and the reverse | — | all |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/*` | Sibling iDMA with the snoop packet tag into a warm cached reader; asserts no stale word (GRENSV-3774) | yes | all |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/*` | CrossCce with the CCE at the same location on the other Mimir; one route per case | yes, per case | 2x only |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/*` | One case per CCE and snoop-master config (`Cce{n}_Cfg{c}`, the default 0x6 first): neighbour or same words x evict, FLUSH64 or INVALIDATE64 against a sibling iDMA writer; every config gates that the external words survive, and 0x0, 0x2, 0x4 and 0x6 also gate the hart's neighbour write on the evict and FLUSH64 actions; each case restores the config | yes, per case | all |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/*` | Sequential, 16 KiB conflict-stride and seeded random patterns, 2 KiB to 192 KiB; cycles recorded | — | all |
| 108 | `CceCache/MimirCacheStress.PerfSweep/*` | The four `MimirDmCachePerf` write paths at 64, 128 and 192 KiB; cycles recorded, no timing asserts | — | all |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/*` | Sibling iDMA preload with and without the snoop tag, then the hot-set re-read; both legs gate (the snoop leg per GRENSV-3774). The 8 KiB snoop leg is a known failure, GREN-1691 (see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25). Records how many stale words the hart's cache still held from earlier launches before each leg drops them | yes | all |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/*:CceAtomics/MimirAtomicLocal.Hotspot/*:CceAtomics/MimirAtomicLocal.Distributed/*:CceAtomics/MimirAtomicLocal.LockedAdd/*:CceAtomics/MimirAtomicLocal.Wrap/*:CceAtomics/MimirAtomicLocal.Ordering/*:CceAtomics/MimirAtomicLocal.CleanDirtyLine/*:CceAtomics/MimirAtomicLocal.Storm/*:CceAtomics/MimirAtomicLocal.NeighbourWriteRace/*:CceAtomics/MimirAtomicLocal.Soak/*` | Hart AMOs: every amo*.w/.d, locked adds at both widths and single-winner acquire rounds with store and swap releases; one, two and eight senders (atomic_semaphore_bandwidth sweep); distributed words; wrap; ordering; clean and dirty lines; mixed-op storm; hart stores beside AMOs; seeded soak. Contention is recorded per leg | — | all |
| 111 | `CceAtomics/MimirAtomicItnControl.*` | Sibling CCE writes a word and a flag over SPA; this CCE waits with uncached loads, invalidates, then AMOs | — | all |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/*` | AMO after a sibling iDMA with the snoop tag, no invalidate; asserts the AMO sees the iDMA value (GRENSV-3774) | yes | all |
| 113 | `DmSuitePort/MimirDmIdma.*` | Row 74 again: the single-trid baseline before the transaction-ID rows | as row 74 | as row 74 |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/*:IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/*:IdmaTransactionId/MimirTridIdma.ReuseWrap/*:IdmaTransactionId/MimirTridIdma.DuplicateId/*:IdmaTransactionId/MimirTridIdma.BarrierThenDependent*` | Per-command trid over 0-15 to own and sibling TL1; reuse and wrap; duplicate IDs; barrier then dependent read or write (the read-after-write destination gates; the write-after-read read is checked at ack) | — | all |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/*` | GDDR0 and GDDR1 writes, reads from both on VC 5 | yes | all |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/*` | 16 trids back to back, mixed targets, the VC rewritten per command | yes | all |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/*` | One table batch over own TL1, sibling TL1, GDDR0/1 and (2x) remote, host-verified remote | yes | all |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/*` | Maximum outstanding per backend VC with 8 KiB commands, then combined (total pending across the table's trids) | yes | all |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/*` | Eight harts, each with its own trid, since the counters may be shared by the CCE | yes | all |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/*` | One CCE at depth 16 while other CCEs issue table traffic | yes | all |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/*` | Seeded random targets, sizes and trid order with repeated wrap | yes | all |
| 122 | `IdmaTransactionId/MimirTridRemote.RemoteTl1/*` | Remote TL1, both directions, host-verified; one route per case | yes, per case | 2x only |
| 123 | `IdmaTransactionId/MimirTridRemote.RemoteGddr/*` | Remote GDDR, both directions, host-verified; one route per case | yes, per case | 2x only |
| 124 | `IdmaTransactionId/MimirTridConcurrent.WithPrefetcher/*` | Trid stream on CCE 1 while CCE 0 prefetches to CCE 2; the prefetch is queued once the stream has started, and the stream must advance between the first and last page sent | yes | 2x only |
| 125 | `TT_METAL_FORCE_REINIT=1` prefix, filter `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/*` | All 16 pending counts read 0 after a hart reinit, then every trid completes a command | yes | all |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/*` | iDMA L1 accumulate per (format, op) against the host model; the modelled INT32, INT8 and UINT8 add points gate; stops at the first point that does not ack | yes | all |
| 127 | — | Removed on 2026-10-30: record only, and it describes a software rule (flush before an own-TL1 iDMA), not hardware | — | — |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/*:CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/*:CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/*:CceAtomics/MimirAtomicIdmaAccum.BackToBack/*:CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/*` | iDMA accumulate: INT32 accumulate, op 0x9, VC 5, one and eight harts, shared and disjoint, bursts on both command buffers, AMO then accumulate then AMO | — | all |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/*` | 64 posted accumulates over trids 0-15 | yes | all |
| 130 | — | Removed on 2026-10-30: record only, and MIM-560 is Future Fix, so asserting no corruption would test for a fix that is not coming; the suite avoids TL1 stores during iDMA instead | — | — |

Notes on the rows:
- Rows 82 to 89 are the probes; their results are in Cache, atomics and transaction-ID probe results.
- `MimirTridIdma` cases with a table (NominalDepth, MixedTargets, Saturate's combined leg, Fairness, Soak) rewrite the command buffer's VC per command while earlier trids are pending. Nothing showed that safe before these rows.
- Fairness runs one hart on several CCEs; the removed Scope probe tested only harts of one CCE, so whether CCEs share pending counters is not known.
- `MimirDmCache.Op/L1InvalidateLine` passes only while nothing touches the stack between the stores and the per-line discard. A kernel change that grew `kernel_main`'s frame broke it once (2 of 4 dirty lines were evicted to L2 before the discard); the extended `cache_ops` modes now run in a separate `noinline` function.
- Rows 98 and 106 write CCE uncore registers from the host through the SMC (RegionAttrs bit 30 on remap entry 1; the snoop-master config). Each guard restores the value it found.

### Cache, atomics and transaction-ID results

On `mimir_2x_package` (rv-zebu-08, one session after bring-up, 2026-10-22), every case in these suites ran once on CCE 0, or on its first route for the per-route rows, against `61d03f6e674` plus the uncommitted cache, atomics and transaction-ID test changes. Kernels were built from a copy of `test_kernels/cce` that was refreshed only between cases. Each case ran against the tree as it stood when it ran: fixes that landed during the run are noted in their rows, and the final tree has not run end to end. The other CCEs and routes, row 96 and `mimir_1x1` have not run (ran later: see the 2026-10-26 `mimir_2x_package` and 2026-10-23 `mimir_1x1` notes below). Logs, XML and the run scripts are in `/localdev/sagarwal/mm4x_runs_2026-10-22/` (`mm4x/runs/`, `mm4x/xml/`, `mm4x/pass2.list`).

| Rows | Result |
|---|---|
| 81 | pass (5 kernels) |
| 75, 76, 80 (rerun) | pass, all 19 cases. `Op/L1InvalidateLine` first failed with a kernel whose larger `kernel_main` frame evicted 2 of 4 dirty lines before the discard; it passed after the extended `cache_ops` modes moved to a `noinline` function |
| 90-93, 97-105, 107, 108, 110-117, 119-130 | pass. Rows 104 and 112 ran in their record-only versions; the current versions assert the snoop (see rows 99-101) |
| 94 | fail, finding: INVALIDATEFLUSHDIRTY is a no-op on this emulator. After `cflush x0` and a write of 1 (as chippy's `mimir_cce_mem_sweep_cached` does), the cached stores never reached TL1; a cached read still returned them and a FLUSH64 then wrote them. Writing 0xFF (AllHarts) behaves the same, and the register reads 0 at once. The `invalidate_flush_dirty_l2_full()` helper therefore did not clean. The helper and these cases were removed on 2026-10-23; the finding is for the hardware owners |
| 95 | fail on the full-hierarchy leg only, in the version where that leg used the since-removed `invalidate_flush_dirty_l2_full()` helper (complete at the consumer's first read in 1 of 8 passes, as for fence without flush). Flush without fence 8/8, fence without flush 1/8, L1 then L2 8/8. The leg now uses `flush_l2_cache_full` and has not run (ran later: see the 2026-10-26 note below) |
| 96 | not run: it was held while its clean used that helper. It now cleans with FLUSH64 and has not run (ran later: see the `mimir_1x1` 2026-10-23 note below) |
| 98, 99-101 | Ran in the version whose snoop-on legs only recorded. External writers: no writer is snooped by default; INVALIDATE64 alone gives a fresh read (it also clears the hart's L1 D$ line). A sibling SPA writer with RegionAttrs bit 30 (set by ScopedSramRemapSnoop) is snooped. The iDMA snoop packet tag is not honoured on these paths: the reader stayed stale for local, local-GDDR and remote-GDDR iDMA writers. It is honoured for a sibling CCE's TL1-to-TL1 iDMA (backend VC 2): rows 104 and 112 read fresh in both versions. The 2026-10-26 run asserted the snoop on these legs. The `SnoopOn` legs of rows 99-101 have since been removed; rows 104 and 112 still assert it. In the CCE RTL an iDMA write into the issuing CCE's own TL1 takes a direct TL1 port that bypasses the snoop master (soc/cce `tt_cce_mimir_wrap.sv:965-969`), so the snoop-on legs of rows 99-101, whose writer is the reader's own CCE, fail by design rather than because of the emulator. PreloadChurn's snoop leg (a sibling CCE's GDDR-sourced copy on VC 5) passes through the target's snoop master in the RTL, so its failure is not explained. (Root cause since found: see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25) |
| 106 | On CCE 0: `Cfg6` (default 0x6, in the version where it did not yet gate), `Cfg0` and `Cfg2` pass. `Cfg1` (0x1, first in the earlier all-config form) and `Cfg3` (0x3), the two configs with `disable_inline_writes`=1 that ran: a sibling iDMA write into a line the hart held dirty was acked but never became visible in TL1 within the budget, and the case stopped for a fresh session. iDMA health checks and SnoopConfig (0x6 restored) passed after the first stop. `Cfg4`, `Cfg5` and `Cfg7` have not run (ran later: see the 2026-10-26 and 2026-10-23 notes below). (Root cause since found: see Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24) |
| 109 | pass after a fix (the snoop leg first read lines the invalidate leg had left cached; the host's re-seed of TL1 is not snooped). That version recorded the snoop leg; the current version gates it and is expected to fail (see rows 99-101). (Root cause since found: see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25) |
| 110 | pass after a fix: 8-hart CAS increments on one word needed up to 3059 (.w) and 3571 (.d) tries for one increment, past the first 1024-try cap; LR/SC adds (0 SC failures even with 8 harts, which interleaved 4088 times) and AMOs never starved |
| 118 | per-backend legs pass with 8 KiB commands (pending high water VC0 13, VC1 13, VC2 10, VC3 14, VC5 2). The combined table leg reached only 1 pending per trid, which cannot show combined saturation; it now asserts the total pending across its trids instead. That version has not run (ran later: see the `mimir_1x1` 2026-10-23 note below) |
| 124 | pass, in the version that queued the prefetch before the stream: overlap seen in the window (sender credit units 0 to 256, stream rounds 0 to 1) |
| 125 | pass with `TT_METAL_FORCE_REINIT=1` |
| 130 | inconclusive: 0 corrupted words, but in that version (sibling iDMA as the ITN source) the ITN writes did not overlap the AMO rounds; the accumulate did. The host-released SPA stream has not run |

On `mimir_2x_package` (2026-10-26, at `3a3d04f9bd2`), a run of the current tree on all four CCEs and every route started: row 81, the rerun of rows 75, 76 and 80 (`Op/L1InvalidateFull` last), then rows 90-130 in order with row 96 last. The probe rows 82-89 were left out: they ran on all four CCEs on 2026-10-22 and only record. It ran in six emulator sessions, each after bring-up: soc-c-24 (40 cases), soc-zebu-01 (24 cases), soc-c-23 (89 cases), soc-zebu-01 again (80 cases, 2026-10-26 to 2026-10-27), rv-zebu-08 (48 cases, 2026-10-27) and soc-c-31 (13 cases, 2026-10-27). Each ended when the session ended. The fourth ended when the emulator stopped serving during `MimirAtomicLocal.Soak/Cce1`, which is not counted and ran again in the fifth. The sixth ended with `MimirTridIdma.Saturate/Cce2` killed mid-run, which is not counted. Sessions 1-5 ran at `3a3d04f9bd2` (before the branch was rebased onto main) with UMD `d7547af48`; the sixth ran at `86924f535c9`, after the rebase and the port of `mimir_tests` to a unit MeshDevice, with UMD `f0d497f33`. 294 of the 361 cases have run: 272 pass and 22 fail. Only row 106's failures needed a fresh session; each was followed by bring-up, and `SnoopConfig` and an iDMA case passed before the next case.

| Rows | Result on `mimir_2x_package`, 2026-10-26 |
|---|---|
| 81; 75, 76, 80 (rerun) | pass (5; all 19) |
| 90-93, 97, 102, 103, 105 | pass on all four CCEs (and every route for row 105) |
| 95 | pass on all four CCEs; the first 2x run of the version whose full-hierarchy leg uses `flush_l2_cache_full` |
| 98, 104 | pass on all four CCEs; the first 2x runs of the versions that assert the snoop (RegionAttrs bit 30 for row 98, the iDMA snoop tag on a sibling CCE's TL1-to-TL1 copy for row 104) |
| 99, 100, 101 | the `SnoopOn` leg fails on all four CCEs, as expected: after an iDMA with the snoop tag (own TL1, local GDDR, remote GDDR) the cached reader stayed stale on all 64 words. The other legs pass. The `SnoopOn` legs have since been removed |
| 106 | 26 of 32 pass, the first 2x runs of the version where the default config gates. `Cfg0`, `Cfg2`, `Cfg4` and `Cfg6` pass on all four CCEs. The configs with bit 0 set fail intermittently: CCE 0 fails `Cfg1` and `Cfg5`, CCE 1 fails `Cfg3`, CCE 2 fails `Cfg1` and `Cfg5`, CCE 3 fails `Cfg1`; the other bit-0 cases pass. As on `mimir_1x1`, each failure is on a neighbour-line leg (`Neighbour_Flush64` for CCE 0 and CCE 3, `Neighbour_Evict` for CCE 1 and CCE 2): a sibling iDMA write was acked but never became visible in TL1, and the case stopped for a fresh session. (Root cause since found: see Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24) |
| 107, 108 | pass on all four CCEs (`ReuseThrash` about 16 min a case, `PerfSweep` about 10 min) |
| 109 | fail on the snoop leg on all four CCEs, as expected: a sibling CCE's iDMA from GDDR (VC 5) with the snoop tag left the hot set stale (1664 or 1696 stale words at the first read, 0 of 4 rounds complete). The invalidate leg passes, 4 of 4 rounds. (Root cause since found: see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25) |
| 110, 111, 112 | pass on all four CCEs |
| 113 (`MimirDmIdma.Copy`) | pass on all 12 routes |
| 114 | pass on all four CCEs |
| 115, 116, 117 | pass on all four CCEs |
| 118 | `Saturate` passes on CCE 0 and CCE 1 (about 15 min a case); CCE 2 and CCE 3 have not run |

The rest, from row 118's `MimirTridIdma.Saturate/Cce2` on (67 cases: rows 118-130, then row 96), has not run. (Ran later, apart from the rows removed on 2026-10-30: see Results on `mimir_2x_package`, 2026-11-04.) The run directory is `/localdev/sagarwal/mm4x_runs_2026-10-26/mimir_2x_package/` (`cases.tsv` is the case order, `results.tsv` the results, `run.sh` resumes the run and skips recorded cases).

On `mimir_1x1` (soc-c-23, 2026-10-23), every case in these suites that runs on 1x1 ran once on CCE 0 and CCE 1 against the current tree (the `invalidate_flush_dirty_l2_full()` helper removed): 167 cases, including the 5 compile rows and row 125. The cases that skip on 1x1 (CCE 2 and 3, rows marked 2x only, the remote-CCE legs) were not run. After each case that stopped for a fresh session, bring-up was rerun and `SnoopConfig` and an iDMA case passed before the next case. 154 pass and 13 fail; after the `kModeTridTable` change (row 118) Saturate passes, so 156 pass and 11 fail, all in rows 99, 100, 106 and 109.

| Rows | Result on `mimir_1x1` |
|---|---|
| Every row 81-130 not listed below, apart from the rows marked 2x only | pass. Row 95's full-hierarchy leg is complete at the flag in 8 of 8 passes. Row 96: the discard leaves TL1 old (0 of 64 new words) and the wipe turns 64 stale cached words fresh. Rows 104 and 112 read fresh: a sibling CCE's TL1-to-TL1 iDMA (VC 2) with the snoop tag is snooped. Row 130 saw the ITN writes and the accumulate overlap the AMO rounds, with 0 corrupted words (recorded as inconclusive, not evidence against MIM-560) |
| 99, 100 | fail on the `SnoopOn` legs on both CCEs, as expected: after an iDMA with the snoop tag from the reader's own CCE (own TL1, local GDDR), the cached reader stayed stale on all 64 words. The snoop-off-with-invalidate and invalidate-only legs pass. The `SnoopOn` legs have since been removed |
| 106 | `Cfg0`, `Cfg2`, `Cfg4` and `Cfg6` pass on both CCEs. The configs with bit 0 set fail intermittently: CCE 0 fails `Cfg1`, `Cfg3` and `Cfg7` and passes `Cfg5`; CCE 1 fails `Cfg1` and `Cfg5` and passes `Cfg3` and `Cfg7`. Each failure is on a neighbour-line leg (`Neighbour_Flush64`, or `Neighbour_Evict` for CCE 0 `Cfg7`): a sibling iDMA write was acked but never became visible in TL1, and the case stopped for a fresh session. (Root cause since found: see Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24) |
| 109 | fail on the snoop leg on both CCEs, as expected: a sibling CCE's iDMA from GDDR (VC 5) with the snoop tag left the hot set stale (1664 stale words at the first read, 0 of 4 rounds complete). The invalidate leg passes, 4 of 4 rounds. (Root cause since found: see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25) |
| 118 | pass on both CCEs after a kernel change. In the first run the combined leg failed: the total pending across the table's trids never exceeded 1, while every trid's count cleared 366 cycles after the last issue and the data took about 4.9M cycles to land, so each count cleared on accept before the table loop issued the next entry. `kModeTridTable` now resolves every entry before the first issue and records the largest gap between issues. With it the total reached 2 with a largest gap of 263 cycles, so commands to different backends were pending together. The per-backend legs reached VC0 13, VC1 13, VC2 10, VC5 2 in both runs. MixedTargets, NominalDepth, Fairness and Soak, the other table cases, passed again on both CCEs with the change |

## Fresh-session rule

Before a full run, start a fresh emulator session and run chippy bring-up.

Run the host suite (row 1) right after bring-up. The host suites skip when any CCE hart is out of reset. A process that opened a device resets the CCE harts on clean exit and leaves the uncore released, as bring-up does, so row 1 also runs after such a process. After a killed process the harts may still be running, and row 1 skips.

If a run is killed mid-stall, the session is probably wedged. Use the same rule: a fresh session plus bring-up.

## Rules

- Never set `TT_METAL_CLEAR_DRAM`. It writes every view in full, 1 GiB per Mimir, which is far too slow on the emulator.
- Tests that run kernels reach host DRAM through `mimir_contract::write_gddr_view` / `read_gddr_view` on the unit mesh (`ScopedDevice::mesh()`), which use the slow-dispatch DRAM channel API. They reach CCE TL1 through the `IDevice*` forms of `write_cce_tl1` / `read_cce_tl1`, which use the contract suite's `write_cce_sram` / `read_cce_sram`. A DRAM write below the allocator's DRAM base is refused.
- The host suites (`MimirHost*`), the firmware-load and reset-state checks, and the register reads (`mimir_hw_state`, `mimir_snoop_ctl`, debug dumps) stay on `Cluster`. They test the backend boundary itself, and no contract helper covers register reads.

## Manual D2D AXI monitor step

The emulator's D2D AXI monitor is a manual debug step. It is a DPI bind (`models/mimir/emu_hdl/axi_mon_d2d_bind.sv`, `top.utf:22`). To use it, relaunch the SiVal server without `--disable-dpi`, which the server command in the repo-root `mimir_setup.md` passes. With DPI on, the SMC AXI monitor also logs every host beat.

## Results on `mimir_1x1`, 2026-11-03

One line per test case, from the gtest XML reports. Time is the case's own time; each invocation also spends about 15 s opening the device. Run against `6ea8f29c6e4` with UMD `f0d497f3` (`kstevens/grendel-emu-additions`), in a Debug build with one fix: `tt_metal/llrt/core_descriptor.cpp` no longer asserts on an empty dispatch core list when the package has no Tensix grid (since committed as 43959f34b9e). Without that fix every device open fails in a Debug build. Emulator `models/mimir`, each session after `bringup_mimir_1x1.py`: soc-c-29 (rows 1 and 2a), soc-c-31 (the rest of rows 2b to 3b and the contract tests), soc-c-29 again (rows 17 to 80), soc-c-26 (rows 81 to 106, up to `Cce0_Cfg3`), soc-zebu-03 (`Cce0_Cfg4` to `Cce0_Cfg7`), soc-c-28 (the `Cce1` cases of row 106), and soc-c-29 again (rows 107 to 129).

Changes from the run order:
- Row 2c ran last in its session, after row 3b and the contract tests, because it leaves CCE1 failing firmware init until the emulator restarts. In the README order, rows 2d and 3 fail on CCE1 after it.
- `SizeAlignmentMatrix` (row 3b) ran with `timeout 14400`: each CCE takes about 2 h 20 min, past the `timeout 3600` prefix.
- The rows marked 2x only did not run.
- Row 106 restarted the emulator twice. A `DirtyLineRace` case that runs out of budget prints the MIM-601 message, which asks for a fresh session because the unfinished iDMA can corrupt later cases. The cases after such a failure were rerun in a new session, and the table shows the rerun. Results did not always repeat: `Cce1_Cfg1` failed after the first such failure and passed in a fresh session, and `Cce1_Cfg3` did the opposite. (Superseded: see the `DirtyLineRace` rule in Cache, atomics and transaction-ID run order.)
- Rows 75, 76 and 80 were not rerun before row 90: the binary did not change between them.

| Row | Test | Result | Time |
|---|---|---|---|
| 1 | `MimirHostDram.ReconnectPersists` | pass | 2.9 s |
| 1 | `MimirHostDram.HostSideRejections` | fail: A 6-byte write clears the 2 unwritten bytes of its last word: read `0x00001615`, expected `0xFFFF1615`. Chippy zero-fills a partial trailing word (chippy `transport_interface.h:73-78`) | 0.1 s |
| 1 | `MimirHostTl1.Tl1MapLayout` | pass | 0.1 s |
| 1 | `MimirHostTl1.BoundaryAndIsolation` | pass | 0.5 s |
| 1 | `MimirHostTl1.HostSideRejections` | pass | 0.0 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View0` | pass | 15 min 36 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View1` | pass | 15 min 42 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | fail: Alias walk at view offset `0x2000000` read `0x00000000`, expected the guard `0x6aa18000`; View1 passes | 0.5 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View1` | pass | 0.4 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce0` | pass | 7 min 28 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce1` | pass | 6 min 11 s |
| 2a | `MimirFwPreflight.FirmwareLoadPreflight` | fail: The 1-byte `fw_shared_globals_ready` write clears the other 3 bytes of its TL1 word on both CCEs (`0x00000019`, expected `0x5a5a5a19`); same chippy partial-word write | 19 s |
| 2b | `MimirFwLoad.LoadAndReachInitDone` | pass | 20 s |
| 2b | `MimirFwLoad.ImageManifest` | pass | 4.3 s |
| 2b | `MimirFwLoad.AllCcesIndependent` | pass | 44 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | 5.0 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce1` | pass | 5.0 s |
| 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | fail: With both firmware windows zeroed, the device open succeeds: both CCEs report done (GO signal `0x00`, expected `RUN_MSG_INIT`). In an earlier session only CCE0 reported done, and CCE1 then failed firmware init in every later process until the emulator restarted | 17 s |
| 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | 16 s |
| 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | 9.4 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | 5.1 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce1` | pass | 5.4 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | 12 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce1` | pass | 12 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | 9.2 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce1` | pass | 8.9 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | 12 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce1` | pass | 12 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce0To1` | pass | 13 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce1To0` | pass | 13 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 9.3 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 12 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 13 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce0` | pass | 2 min 39 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce1` | pass | 2 min 38 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce0` | pass | 2 min 36 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce1` | pass | 2 min 38 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | 5 min 31 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce1` | pass | 5 min 28 s |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` | pass | 2 h 17 min |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` | pass | 2 h 21 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce0` | pass | 20 min 7 s |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce1` | pass | 20 min 25 s |
| contract | `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster` | pass | 0.0 s |
| contract | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` | pass | 4.1 s |
| contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | 16 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition0` | pass | 4.1 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition1` | pass | 4.1 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition0` | pass | 3.9 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition1` | pass | 4.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce0` | pass | 4.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce1` | pass | 4.1 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce0` | pass | 0.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce1` | pass | 0.0 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce0` | pass | 4.7 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce1` | pass | 5.0 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | 7.2 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce1` | pass | 8.6 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | 5.6 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | pass | 5.3 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | pass | 4.9 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | pass | 4.9 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | 10 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | pass | 10.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | pass | 10.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | pass | 10.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | 12 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | pass | 11 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | pass | 11 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | pass | 12 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition0` | pass | 6.7 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition1` | pass | 6.9 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition0` | pass | 7.1 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition1` | pass | 6.9 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 4.3 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 4.0 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 4.2 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 4.5 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce0` | pass | 5.4 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce1` | pass | 4.6 s |
| 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | 4.5 s |
| 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | 4.5 s |
| 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | 6.7 s |
| 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | 6.0 s |
| 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | 4.8 s |
| 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | 4.5 s |
| 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | 7.0 s |
| 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | 7.2 s |
| 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | 6.8 s |
| 28 | `MimirPrefetcher.PipeSmokeResize` | pass | 6.6 s |
| 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | 6.6 s |
| 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | 9.0 s |
| 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | 8.8 s |
| 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | 8.2 s |
| 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | 7.9 s |
| 35 | `MimirPrefetcher.LifecycleStartStop` | pass | 5.7 s |
| 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | 7.6 s |
| 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | 6.1 s |
| 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | 7.6 s |
| 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | 11 s |
| 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | 11 s |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | 12 s |
| 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | 14 s |
| 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | 13 s |
| 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | 13 s |
| 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | 11 s |
| 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | 12 s |
| 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | 14 s |
| 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | 18 s |
| 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | 13 s |
| 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | 14 s |
| 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | 9.0 s |
| 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | 8.7 s |
| 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | 10.0 s |
| 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | 9.3 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | 6.2 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | 6.2 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.InterleavedPlacement/mimir_1x1` | pass | 13 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.WriteRead/mimir_1x1` | pass | 6.7 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.MultipleWriteReadRounds/mimir_1x1` | pass | 29 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 8.4 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 16 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 15 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 13 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 13 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 8.7 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 8.4 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 7.6 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 7.7 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | 9.4 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | 8.3 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | 8.5 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | 8.3 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | 8.5 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | 9.8 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | 9.5 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | 8.5 s |
| 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | pass | 8.2 s |
| 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | fail: Hart 1 warm read before hart 0 stores returned the old value in 0 of 64 words, expected 64 (`test_mimir_dm_cache.cpp:238`, CCE0, TL1 `0x8b4c0`) | 13 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | fail: The cached re-read before the L2 invalidate saw 0 of 64 stale words, expected 64 (`test_mimir_dm_cache.cpp:282`, CCE0, TL1 `0x8b4c0`) | 8.3 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | 8.7 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | 48 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | 48 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | pass | 45 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | pass | 46 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | 5.8 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | 5.3 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | 5.2 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | 5.4 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | 5.4 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | 5.2 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | 5.5 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | 5.5 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | 5.6 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | 8.2 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | 6.8 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | 11 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce1` | pass | 10 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | pass | 7.3 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | 6.8 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | 6.8 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_cache_ops` | pass | 6.3 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_idma_copy` | pass | 5.0 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | pass | 6.2 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_producer` | pass | 5.3 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_consumer` | pass | 5.4 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | 37 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce1` | pass | 36 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | 8.7 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce1` | pass | 8.3 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | pass | 11 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | pass | 10 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | 8.9 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce1` | pass | 9.0 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | 9.6 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce1` | pass | 9.0 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | 12 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce1` | pass | 12 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | 13 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | 36 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_WriterReader` | pass | 14 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_EightWriters` | pass | 35 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | 12 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | 35 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_WriterReader` | pass | 13 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_EightWriters` | pass | 34 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | 12 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | 35 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_WriterReader` | pass | 13 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_EightWriters` | pass | 35 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce0` | pass | 12 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` | pass | 12 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce0` | pass | 8.0 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce1` | pass | 6.7 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | 37 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce1` | pass | 40 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | 16 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce1` | pass | 15 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | 9.0 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | 8.8 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | 14 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | 12 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.1 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.1 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_SnoopOffInvalidate` | pass | 8.5 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_InvalidateOnly` | pass | 8.2 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOffInvalidate` | pass | 12 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_InvalidateOnly` | pass | 12 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.1 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.1 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | 12 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOn` | pass | 12 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | 15 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | 15 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_SnoopOffInvalidate` | pass | 15 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_InvalidateOnly` | pass | 16 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | 17 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | 15 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_SnoopOffInvalidate` | pass | 15 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_InvalidateOnly` | pass | 15 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` | fail: Consumer warm reads before the lock returned 3 of 8 old sentinels, the rest other data such as `0xd2000000` (`test_mimir_dm_scoped_lock.cpp:465`); after acquire, 2 of the 4 cached words outside the locked range still held that data (`:471`) | 6.8 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` | fail: Consumer warm reads before the lock returned 5 of 8 old sentinels (`test_mimir_dm_scoped_lock.cpp:465`); after acquire, 2 of the 4 cached words outside the locked range still held other data (`:471`) | 6.5 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | 20 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce1` | pass | 21 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | 11 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce1` | pass | 11 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | 52 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | 52 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | pass | 52 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | 51 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | fail: cfg3 Neighbour_Flush64: the hart budget ran out before it read the external words; the writer iDMA was acked but its data never landed in TL1 (`test_mimir_dm_cache.cpp:1988`, the MIM-601 fresh-session message) | 29 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | 47 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | pass | 47 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | fail: cfg7 Neighbour_Evict: the writer iDMA was acked but its data never landed in TL1 before the hart budget ran out (`test_mimir_dm_cache.cpp:1988`). Failed the same way at the start of a fresh session | 23 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg6` | pass | 51 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg0` | pass | 50 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | pass | 51 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg2` | pass | 51 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` | fail: cfg3 Neighbour_Evict: external write lost, 0 of 8 external words kept, all 8 hart words new (`test_mimir_dm_cache.cpp:1998`); Neighbour_Flush64 in the same case kept 8 of 8. It passed in the soc-c-26 session after the first MIM-601 failure | 52 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg4` | pass | 50 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg5` | pass | 52 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | fail: cfg7 Neighbour_Evict: the writer iDMA was acked but its data never landed in TL1 before the hart budget ran out (`test_mimir_dm_cache.cpp:1988`). Failed the same way in two sessions | 23 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce0` | pass | 3 min 15 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce1` | pass | 3 min 14 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce0` | pass | 2 min 1 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce1` | pass | 2 min 2 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: Snoop leg (CCE1 iDMA from GDDR view 0 into hot set TL1 `0x8b4c0`): 1024 stale words consumed at the first read, expected 0, and 0 of 4 rounds matched (`test_mimir_dm_cache.cpp:2211`, `:2212`) | 1 min 10 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: Snoop leg: 1024 stale words consumed at the first read, expected 0, and 0 of 4 rounds matched (`test_mimir_dm_cache.cpp:2211`, `:2212`) | 1 min 12 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | pass | 9.0 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | pass | 9.3 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | pass | 53 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | pass | 52 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | pass | 1 min 10 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | pass | 1 min 14 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` | pass | 1 min 49 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` | pass | 1 min 53 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | pass | 1 min 43 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | pass | 1 min 46 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | pass | 16 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | pass | 15 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | pass | 23 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | pass | 24 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | pass | 58 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | pass | 54 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | pass | 26 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | pass | 26 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0` | pass | 27 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1` | pass | 24 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | pass | 10 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | pass | 10 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | pass | 13 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | pass | 13 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 8.3 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 15 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 12 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 13 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 12 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 8.2 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 8.1 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 7.5 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 7.4 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.1 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce0` | pass | 15 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce1` | pass | 15 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce0` | pass | 30 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce1` | pass | 26 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce0` | pass | 41 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce1` | pass | 41 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` | fail: Pending high water stayed at 1 for both trid 9 (to GDDR) and trid 15 (to CCE1 TL1), expected more than 1 (`test_mimir_trid.cpp:907`, `:916`); all 16 commands landed. CCE1 passed | 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce1` | pass | 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce0` | pass | 23 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce1` | pass | 23 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce0` | pass | 23 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce1` | pass | 24 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce0` | pass | 48 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce1` | pass | 47 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce0` | pass | 26 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce1` | pass | 26 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce0` | pass | 12 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce1` | pass | 12 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce0` | pass | 2 min 32 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce1` | pass | 2 min 25 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce0` | pass | 1 min 28 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce1` | pass | 1 min 27 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce0` | pass | 51 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce1` | pass | 50 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce0` | pass | 1 min 53 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce1` | pass | 1 min 42 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce0` | pass | 1 min 20 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce1` | pass | 1 min 20 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce0` | pass | 2 min 5 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce1` | pass | 2 min 4 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce0` | pass | 8.1 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce1` | pass | 7.9 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce0` | pass | 31 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce1` | pass | 31 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce0` | pass | 34 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce1` | pass | 32 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce0` | pass | 26 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce1` | pass | 27 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | pass | 14 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | pass | 14 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce0` | pass | 11 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce1` | pass | 12 s |

### Root causes of the 2026-11-03 failures

From the logs, the source and git history; nothing below was rerun, except the host DRAM write entry, which was reproduced on the emulator on 2026-11-23, and the `CachedRangeFlush` entry, reproduced on 2026-11-24. Cache and snoop behaviour is as observed on the emulator. Paths are in tt-metal unless they name chippy, grendelemulation or the ZeBu Python package (`/proj_soc/zebu/Modules/collateral/venv/26ww33/lib/python3.12/site-packages/zebu`, readable from soc-l-12).

**Stale lines in the shared L2 from an earlier device open** (`NonSnoopingProducer` Cce0 and Cce1, `HartToHartCoherent`, `L2InvalidateFreshRead`, `SkipLoadNeverDone`), a runtime gap. Since 75c4735a262 (2026-10-21), device open resets only the CCE harts (`ALL_NEO_DMS`, `dram_core_reset_riscs()` in `risc_firmware_initializer.cpp`); before it, open asserted `RiscType::ALL`, which also reset the uncore. The commit moved uncore and remap ownership to bring-up and does not mention caches. By the RTL (soc/cce `ce574b3`; tensix/soc/chipyard `d82dfe27`, generated `TTCCEConfigOneClk`), a hart reset clears that hart's L1 I$ (`ICache.sv:210-218`) and its L1 D$, dropping dirty lines (`DCache.sv:1330-1332`). Only the uncore reset or the L2's full-invalidate register clears the shared L2 (`Directory.sv:144-154`, `:218-231`). TL1 below 4 MiB, firmware included, is cacheable (`PMAChecker.sv:132`), and host writes to TL1 are not snooped, so L2 lines from one device open survive into the next and a hart refills from them instead of from what the host wrote. Every case opens and closes the device, whether it runs as its own process or grouped with others in one process (the 2026-11-19 and 11-23 runs grouped cases), so this is how one case's data reaches a later case's warm read.
- `NonSnoopingProducer` (row 102), symptom of the L2 gap, not a test bug. Every foreign word in the consumer's warm read is data an earlier case left at TL1 `0x8b4c0`: `0xD2000000 | cce<<16` plus the word index is row 96's wipe value, `0x6a049000` and `0x6a04a000` are row 96's guard (`make_guard(0x49 + cce)`), and `0xaa000a10` is a row 93 `RingWrap` slot. Row 96 ran before row 102 in this session, although row 96 says to run it last. Rows 93 and 96 ran as earlier processes, so their values crossed a device close and open in the L2. The consumer's warm read is at `cce_scoped_lock_consumer.cpp:125`.
- `HartToHartCoherent` and `L2InvalidateFreshRead` (row 75), likely a symptom of the L2 gap. The read values are not logged, so a shared-L2 defect is not excluded. In `HartToHartCoherent` the warm read (`cce_cache_ops.cpp:1184`) fails before the feature check (`test_mimir_dm_cache.cpp:239`). `L2InvalidateFreshRead` fails on its cached re-read after the hart's uncached stores (`kStatusStaleBefore`, `test_mimir_dm_cache.cpp:282`: expected 64 old words, 0 on 2026-11-19). A line an earlier case left in the L2 would give both: the warm read caches that data, and the re-read returns it, neither old nor new. On 2026-11-13 `HartToHartCoherent`'s coherence check itself passed (stale before 0, 64 matches). In both 2x runs the warm read found 16 of 64 words not old, exactly one 64 B line. The case before `L2InvalidateFreshRead`, `L1InvalidateFull`, ends with a whole-L1 discard and an uncached check, not a cached read, so its stale line would have come from an earlier case. Not explained: on 2026-11-13 `L2InvalidateFreshRead` passed 37 s after `HartToHartCoherent` failed, with no restart. Under the rule for the four contract cases in Running the data-movement ports this is not a coherence finding, but the failure is still correct: the test must fail when the state it depends on is wrong.
- `SkipLoadNeverDone` (row 2c), stale cached firmware, medium-high confidence. Go signal 0 is `RUN_MSG_DONE` (`dev_msgs.h:111`), which only firmware writes (`tt-2xx/drisc.cc:146`). The zeroed window `[0x8080, 0xE080)` does not overlap the mailbox `[0x80, 0x8080)`, and the runtime writes `RUN_MSG_INIT` after the zeroing. Firmware text sits in the cacheable window and nothing invalidates it before the harts are released, so the harts ran firmware that was no longer in TL1. This also fits the earlier session, where CCE1 cached some zeroed lines and then failed firmware init in every later process until the emulator restarted. No earlier pass of row 2c is recorded. This is a runtime defect, not a test bug: Metal's firmware load does not guarantee the harts run what it wrote, because they refill from L2 lines holding the previous process's firmware. The 2026-11-04 pass on `mimir_2x_package` ran in its own session right after bring-up; bring-up never releases the harts, so the L2 was cold. Its 1 min 51 s against 17 s on `mimir_1x1` also fits a timeout against an early "done". The test cannot yet rule out a zeroing that never reached TL1 or a lost `RUN_MSG_INIT` write; it reads back neither.
- `CachedRangeFlush` (row 76, failed on 2026-11-19 and 11-23), symptom of the L2 gap, reproduced on the emulator on 2026-11-24. `L2InvalidateFreshRead` ends with a cached read of its 64 words (`cce_cache_ops.cpp:1204`), so four lines holding `0xCA0B0000` to `0xCA0B003F` (`0xCA000000 | 11 << 16`, case 11) stay cached at TL1 `0x8b4c0`. Row 76's host prefill of the data and guard goes to TL1 and leaves those lines as they were. The cached 8 B store then hits the stale line and changes 8 bytes of it, and `flush_l2_cache_range` writes the whole 64 B line back, so 14 guard words take the stale words `0x02` to `0x0F`. The 200 B write does the same on its fourth line (`0x32` to `0x3F`). The 64 B, 2048 B and 32 KiB writes cover whole lines and pass. `Uncached1B` and `Uncached8B` do not use the cache, and `CachedFastFlush` passes because `CachedRangeFlush` has flushed every line by then. That is specific to this order: on 2026-12-07 `CachedFastFlush` failed on its 8 B size when it ran four cases after `InvalidateFreshRead`, with guard words `0xCA080002` to `0xCA08000F` (`0xCA000000 | 8 << 16`, case 8, `InvalidateFreshRead`) at the same TL1 `0x8b4c0`; same mechanism. It passed on 2026-11-03 because `L1InvalidateFull` ran last in row 75, between `L2InvalidateFreshRead` and row 76 (by the results table and the row 75 rule; no log of that run was found), and on 2026-11-13 because the emulator restarted before row 76. On 2026-11-19 `L1InvalidateFull` ran alone after row 80. The 2026-11-24 run, one process per case in one `mimir_1x1` session after bring-up (soc-c-24, same binary and kernel copy as 2026-11-19): `CachedRangeFlush` alone passed; after `L2InvalidateFreshRead` it failed with the same guard words; after `L2InvalidateFreshRead` then `L1InvalidateFull` it passed; after `L2InvalidateFreshRead` again it failed again. `L2InvalidateFreshRead` passed all three times. Logs are in `/localdev/sagarwal/mimir_reruns_2026-11-19/cached_range_flush_ab/`. Not checked: which of `L1InvalidateFull`'s operations drops the stale lines (the L2 RTL for FLUSH64 on a clean line was not read), and whether the stale copy was in the L2 or the hart's L1 D$. The failure is correct for the same reason as rows 75 and 102, and the runtime fix proposed below would cover it.
- Rows 75 and 102 passed on 2026-10-22, 10-23 and 10-26 in the same case order, so the caches were clean between device opens then. The test changes since 10-23 do not touch these paths. The likely change is 75c4735a262 (3ecb73d1637 before the rebase, committed 2026-10-23 16:02 UTC; the 11-03 tree `6ea8f29c6e4` contains that hash). Whether the 10-26 tree had it cannot be checked: `3a3d04f9bd2` no longer exists after the rebase. If it did, the 10-26 pass counts against this commit as the cause.
- To confirm: in row 2c, read the zeroed window back after the open (all zeros with a successful open confirms stale firmware), and run 2c right after bring-up and again after 2b. Fix in the runtime, not the tests. The preferred direction is range invalidates, not an uncore reset or a full L2 invalidate; neither of those should be adopted without the hardware team. Proposed, not implemented and not verified: every host write to cacheable TL1 (below 4 MiB, firmware load included) also invalidates the L2 lines it covers. Open questions: whether the host can reach the L2 per-line invalidate (kernels do it from a hart; INVALIDATEFLUSHDIRTY, row 94, is a no-op on the emulator), what a line invalidate does to a dirty line, and that dirty lines a kernel leaves and the host never rewrites are not covered. On `mimir_1x1` row 96's FULLINVALIDATE wipe works. Do not add a record-and-drop before the warm reads: the carried-over count is only recorded, never asserted, so the drop would hide the gap. Until a runtime fix lands, `NonSnoopingProducer`, `HartToHartCoherent`, `L2InvalidateFreshRead`, `SkipLoadNeverDone`, `CachedRangeFlush` and `CachedFastFlush` fail correctly, depending on what ran before them: on 2026-12-07 `HartToHartCoherent`, `CachedRangeFlush` and `NonSnoopingProducer/Cce1` passed. Add a test that catches the gap directly: one process leaves dirty lines at known offsets, the next writes a seed from the host and forces an eviction, and the host checks the seed survived. In row 2c, add a read-back of the zeroed window and check that `fw_shared_globals_ready` and `subordinate_sync` stay clear.

**Sub-word host writes** (`MimirHostDram.HostSideRejections`, `MimirFwPreflight.FirmwareLoadPreflight`), fixed in UMD `d334b610c`, which tt-metal 49b40e86ef7 pins. Both tests passed on `mimir_1x1` on 2026-12-07. Before the fix the tests expected something the transport did not do. A host write whose size is not a multiple of 4 went `EmuTTDevice` → `GrendelTTDevice::write_to_device` → `ChippyMemoryMap` (UMD `tt-umd/src/tt_device/chippy_memory.cpp`) → chippy `TransportInterface::_write<uint32_t>` (`transport_interface.h:73-78`), which builds the last word on a zero base, so the unwritten bytes read back 0. `GrendelJtagProtocol` is not on this path; its comment describes the same chippy behaviour. Neither test regressed: 31e30768df9 (2026-10-30) changed `HostSideRejections` from expecting the zero fill to expecting the bytes kept, and 578bd26d1ce added the neighbour-byte check to the preflight. The runtime's own 1-byte writes store 0, so firmware init is not affected. The fix: `ChippyMemoryMap::MemoryRegion::write` widens a write to whole words and, on memory regions (GDDR, CCE SRAM, Keraunos SRAM) but not register regions, reads the last word back first; a write that does not start on a 4-byte boundary throws `std::invalid_argument`.

**Too little overlap** (`MimirTridIdma.DuplicateId`: Cce0 on `mimir_1x1`, Cce0-2 on `mimir_2x_package`), a test bug in the stimulus, not the assert. `DuplicateId/Cce0` and `Cce1` passed on `mimir_1x1` on 2026-12-07. 2bd034f353b (2026-10-30) asserts `EXPECT_GT(..., 1u)` on the pending high water (`test_mimir_trid.cpp:902`, `:911-912`). With 512 B commands, issuing a command can take longer than the previous one takes to ack, so the commands may never overlap and the high water reads 1 on correct hardware. The assert is still right: it is the only check that the counter counts past 1. A counter stuck at 0 or 1 also reads 1, and every other check passes without overlap. Relaxing the assert, or one shared destination slot, would let a broken counter pass; with a shared slot an early ack passes once the first command lands. Fix: commands large enough to always overlap (Saturate reached 10-13 pending with 8 KiB), a separate destination per command, and only the source shared. GDDR fits 15 separate 8 KiB slots and the sibling TL1 slot fits one, so the sibling leg needs smaller or fewer commands. Also record the largest gap between issues in batch mode's free `probe_second`; a high water of 1 with a gap well under the ack latency then points at the hardware. Do not move the case to `kModeTridTable`: the at-ack data check is batch-only. The ~190k data cycles in the log are one `data_landed` pass over 2048 words, not landing latency. Row 118's "cleared on accept" explanation may rest on the same reading; not checked.

**Snoop-config intermittents** (`DirtyLineRace` Cce0 and Cce1 `Cfg3` and `Cfg7`, `PreloadChurn` Cce0 and Cce1), known. Every `DirtyLineRace` failure has bit 0 (`disable_inline_writes`, `tensix_neo_reg.h:8155-8162`) set, as on 10-23 and 10-26. `Cce0_Cfg3`, `Cce0_Cfg7` and `Cce1_Cfg7` are the known "acked, never visible" mode. `Cce1_Cfg3` is new: the hart's uncached poll saw the external words, but the host found 0 of 8 after the hart's final `flush_l2_cache_line` (`run_dirty_race` in `cce_cache_ops.cpp`); the hart writing back its stale copy of the line is the likely cause, inferred from the kernel. Root cause found on 2026-11-24, see Root cause of the `DirtyLineRace` snoop-config failures: the stale write-back is confirmed, and the "acked, never visible" mode has the same cause. `PreloadChurn`'s snoop leg is a known failure, the RTL bug GREN-1691: see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25. The `kIdmaSnoopNote` text both tests' failure messages carried blamed an iDMA into the CCE's own TL1, though in both tests the writer is the sibling CCE; feab5e60649 replaced it with `kSnoopMasterBit0InvalidateNote` and `kSnoopMasterBeatLimitNote`.

**Host DRAM write taken as a CCE reset-vector write** (`HostDram/MimirHostDramView.BoundaryAndAlias/View0`; View0 and View2 on `mimir_2x_package`), a UMD and Metal addressing collision, not a test bug and not an emulator or RTL fault. Root-caused on 2026-11-23.
- Before UMD `22ddd3186` and tt-metal `7a4112f23cb`, UMD's `GrendelTTDevice::write_to_device` called `TTDevice::apply_cce_reset_vector_write` before it resolved the address. Any write to a DRAM core that starts in `[0x02000000, 0x02000040)` (`CCE_RESET_VECTOR_BASE`, 8 harts of 8 B) was written to that CCE's reset-vector registers and never reached GDDR. A write at exactly `0x02000000` went to all 8 harts. Metal's CCE HAL named this address as the firmware launch address; UMD commit `78dcd2e0a` (2026-09-17) added the interception.
- `Cluster::write_dram_vec` passes view offset plus the view's `address_offset` as that address. On a view with `address_offset: 0` (view 0 on `mimir_1x1`, views 0 and 2 on `mimir_2x_package`) view offset `0x2000000` is the reset-vector base, so the walk's write was diverted. Views 1 and 3 add 4 GiB and miss the window. `read_from_device` had no such check, so the read did reach GDDR and returned what was there: 0 on a fresh session.
- Confirmed on the emulator (`mimir_1x1`, fresh session after bring-up, DPI on). Through chippy alone, a write and read of chiplet-local `0x802000000` works in 32 and 64 bits, and the whole alias walk passes with `0x2000000` intact after every later write. With `0xdead0001` planted at that word, the test failed with `actual 0xdead0001`, the word still held the sentinel afterwards, and all 8 CCE0 reset-vector registers (`0x02000000` + 8 B per hart) had changed from 0 to the guard `0x6aa18000`. CCE1's stayed 0. View2 on `mimir_2x_package` follows from the descriptor and the code; it was not rerun.
- The earlier note here ruled the host side out because the write and the read "take the same path". They do not: the write is diverted before the resolver. The SMC, SMN and ITN address decode, the interleave realign, the address shim and `ddr_model` were read against mimir_soc `dft_0p4p35` and treat views 0 and 1 the same at this offset.
- Side effect before the fix: the test overwrote the reset vectors of CCE0 (and of Mimir 1's CCE0 on 2x) with the guard. Whether a later row released harts without Metal rewriting the vectors was not checked.
- Not checked before the fix: whether the DRAM allocator could place a host-written buffer on that 64 B window (a write that started there was lost whole), and whether any other test wrote there.
- Fix (UMD `22ddd3186`, tt-metal `7a4112f23cb`): UMD no longer treats any write address as a reset-vector write. The vector is set by an explicit call: `TTDevice::set_cce_reset_vector` sets the vector of all 8 harts of a CCE, reached from Metal through `Cluster::set_cce_reset_vector`; the DRAM launch in `risc_firmware_initializer.cpp` calls it, and the CCE HAL no longer sets `fw_launch_addr`. Host writes at that offset reach GDDR. Confirmed on `mimir_1x1` on 2026-12-07 (`BoundaryAndAlias/View0` passes); View2 on `mimir_2x_package` was not rerun.

## Results on `mimir_2x_package`, 2026-11-04

Finished: all 481 invocations ran. One line per test case, from the gtest XML reports. Time is the case's own time. The case time includes opening the device; each invocation adds about 0.8 s on top. A case with no report (killed by the time limit, or the emulator stopped) shows the filter it ran and the invocation's wall time. Run against `6ea8f29c6e4` with UMD `f0d497f3` (`kstevens/grendel-emu-additions`), in the same Debug build as the `mimir_1x1` run, with the same `core_descriptor.cpp` fix (since committed as 43959f34b9e). Emulator `models/mmk`, each session after `bringup_two_mimir.py`: soc-c-30 (rows 1 to 3a); soc-c-27 (row 3b); soc-c-31 (row 3b); soc-c-27 (row 3b); soc-zebu-01 (rows 3b to 15); soc-c-28 (row 16); soc-c-27 (the contract tests); rv-zebu-08 (rows 17 to 48); soc-zebu-01 (rows 49 to 60); soc-zebu-01 (rows 61 to 62a); soc-zebu-03 (rows 63 to 71); soc-c-24 (row 72); soc-c-24 (row 73); soc-c-29 (row 74); soc-c-24 (row 75); soc-c-28 (row 76); soc-c-24 (rows 77 to 78); soc-zebu-03 (row 79); soc-zebu-03 (row 80); soc-c-27 (row 81); rv-zebu-07 (rows 82 to 83); rv-zebu-08 (row 84); soc-zebu-04 (rows 90 to 91); rv-zebu-07 (row 92); soc-zebu-03 (row 93); soc-c-23 (rows 95 to 96); soc-c-25 (rows 97 to 101); soc-zebu-03 (row 102); soc-c-25 (rows 103 to 105); soc-c-29 (row 106); soc-c-29 (row 106); rv-zebu-08 (row 106); soc-c-24 (row 106); rv-zebu-08 (row 106); soc-c-25 (row 106); soc-c-30 (row 106); soc-c-30 (no case finished yet); soc-c-27 (rows 107 to 109); soc-zebu-02 (row 110); rv-zebu-07 (row 111); soc-zebu-04 (row 112); soc-zebu-04 (row 113); soc-c-30 (rows 114 to 121); soc-c-31 (rows 122 to 123); soc-c-31 (row 124); soc-c-26 (row 125); soc-zebu-02 (row 126); soc-zebu-01 (rows 128 to 129); rv-zebu-08 (row 2c).

Changes from the run order:
- Row 2c runs last, as on `mimir_1x1`: it leaves CCE1 failing firmware init until the emulator restarts.
- Each invocation runs with `timeout 7200` instead of `timeout 3600`, because rows cover more views and CCEs on this package and the emulator is slower. Row 1 ran without the `timeout` prefix after a driver change, under an 8 h limit from the driver. Rows 14 to 16 run with `timeout 9900`, because row 12 took 6625 s; row 13 had already started and had its limit lifted to 9900 s while it ran.
- From row 3b, and from row 72 on, each case runs as its own invocation.
- `SizeAlignmentMatrix` (row 3b) runs with `timeout 43200` instead of `timeout 3600`: on `mimir_1x1` each CCE took about 2 h 20 min, and host access on `models/mmk` is several times slower.
- A fresh emulator session, with bring-up, starts before row 3b and before each `SizeAlignmentMatrix` case after the first, so no session reaches the emulator job's 24 h limit inside a `SizeAlignmentMatrix` case. Fresh sessions also start before rows 17 and 81, as the run order asks, and from row 16 on before each switch to a different test suite, so each suite starts from a clean emulator.
- After a case fails with a kernel timeout code, a host deadline, the MIM-601 message or "Got empty response from server", the emulator restarts, bring-up reruns and the run resumes at the next case. The emulator job has a 24 h limit, so the case running when it ends fails with "Got empty response from server". A case lost that way runs once more in the next session.

| Row | Test | Result | Time |
|---|---|---|---|
| 1 | `MimirHostDram.ReconnectPersists` | pass | 12 s |
| 1 | `MimirHostDram.HostSideRejections` | fail: As on `mimir_1x1`: a 6-byte write clears the 2 unwritten bytes of its last word, read `0x00001615`, expected `0xFFFF1615`. Chippy zero-fills a partial trailing word (chippy `transport_interface.h:73-78`) | 0.2 s |
| 1 | `MimirHostTl1.Tl1MapLayout` | pass | 0.6 s |
| 1 | `MimirHostTl1.BoundaryAndIsolation` | pass | 3.0 s |
| 1 | `MimirHostTl1.HostSideRejections` | pass | 0.2 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View0` | pass | 48 min 26 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View1` | pass | 50 min 3 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View2` | pass | 49 min 45 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View3` | pass | 49 min 43 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | fail: As View0 on `mimir_1x1`: the alias walk at view offset `0x2000000` read `0x00000000`, expected the guard `0x6aa18000`. View 2 fails the same way; views 1 and 3 pass, so on both packages it is the first view of each Mimir | 2.1 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View1` | pass | 2.0 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View2` | fail: Same as View0: the alias walk at view offset `0x2000000` read `0x00000000`, expected the guard `0x6aa18000`. View 2 is the first view of Mimir 1 | 2.0 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View3` | pass | 2.0 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce0` | pass | 17 min 56 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce1` | pass | 18 min 3 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce2` | pass | 18 min 28 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce3` | pass | 18 min 9 s |
| 2a | `MimirFwPreflight.FirmwareLoadPreflight` | fail: As on `mimir_1x1`, now on all four CCEs: the 1-byte `fw_shared_globals_ready` write clears the other 3 bytes of its TL1 word (CCE0 `0x000000cd`, expected `0x5a5a5acd`); the same chippy partial-word write | 1 min 36 s |
| 2b | `MimirFwLoad.LoadAndReachInitDone` | pass | 1 min 57 s |
| 2b | `MimirFwLoad.ImageManifest` | pass | 25 s |
| 2b | `MimirFwLoad.AllCcesIndependent` | pass | 11 min 53 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | 28 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce1` | pass | 27 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce2` | pass | 28 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce3` | pass | 28 s |
| 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | 1 min 36 s |
| 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | 54 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | 28 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce1` | pass | 28 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce2` | pass | 28 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce3` | pass | 28 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | 1 min 6 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce1` | pass | 1 min 3 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce2` | pass | 1 min 4 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce3` | pass | 1 min 4 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | 39 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce1` | pass | 39 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce2` | pass | 39 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce3` | pass | 39 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | 1 min 22 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce1` | pass | 1 min 8 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce2` | pass | 1 min 1 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce3` | pass | 1 min 0 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce0To1` | pass | 53 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce1To0` | pass | 52 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce2To3` | pass | 52 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce3To2` | pass | 52 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 38 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 50 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 50 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce0` | pass | 8 min 19 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce1` | pass | 8 min 15 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce2` | pass | 8 min 21 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce3` | pass | 8 min 24 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce0` | pass | 8 min 9 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce1` | pass | 8 min 14 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce2` | pass | 8 min 16 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce3` | pass | 8 min 16 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | 19 min 4 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce1` | pass | 20 min 43 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce2` | pass | 16 min 43 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce3` | pass | 16 min 58 s |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` | pass | 7 h 7 min |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` | pass | 7 h 3 min |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce2` | pass | 7 h 4 min |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce3` | pass | 7 h 3 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce0` | pass | 1 h 1 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce1` | pass | 1 h 1 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce2` | pass | 1 h 0 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce3` | pass | 1 h 1 min |
| 4 | `D2dDirect/MimirRemoteTl1.WriteRead/M0Cce1ToM1Cce0` | pass | 1 min 41 s |
| 4 | `D2dDirect/MimirRemoteTl1.WriteRead/M1Cce0ToM0Cce1` | pass | 1 min 40 s |
| 4 | `D2dDirect/MimirRemoteTl1.HostInitRemoteRead/M0Cce1ToM1Cce0` | pass | 1 min 11 s |
| 4 | `D2dDirect/MimirRemoteTl1.HostInitRemoteRead/M1Cce0ToM0Cce1` | pass | 1 min 11 s |
| 4 | `D2dDirect/MimirRemoteTl1.SizeAlignment/M0Cce1ToM1Cce0` | pass | 2 min 36 s |
| 4 | `D2dDirect/MimirRemoteTl1.SizeAlignment/M1Cce0ToM0Cce1` | pass | 2 min 34 s |
| 5 | `MimirRemoteTl1Bidir.Concurrent` | pass | 2 min 53 s |
| 6 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce0ToM1Cce0` | pass | 1 min 42 s |
| 6 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce0ToM1Cce0` | pass | 1 min 11 s |
| 6 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce0ToM1Cce0` | pass | 2 min 35 s |
| 7 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce1ToM1Cce1` | pass | 1 min 42 s |
| 7 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce1ToM1Cce1` | pass | 1 min 13 s |
| 7 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce1ToM1Cce1` | pass | 2 min 34 s |
| 8 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce0ToM0Cce0` | pass | 1 min 42 s |
| 8 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce0ToM0Cce0` | pass | 1 min 11 s |
| 8 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce0ToM0Cce0` | pass | 2 min 34 s |
| 9 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce1ToM0Cce1` | pass | 1 min 42 s |
| 9 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce1ToM0Cce1` | pass | 1 min 10 s |
| 9 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce1ToM0Cce1` | pass | 2 min 35 s |
| 10 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce0ToM1Cce1` | pass | 1 min 41 s |
| 10 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce0ToM1Cce1` | pass | 1 min 11 s |
| 10 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce0ToM1Cce1` | pass | 4 min 19 s |
| 11 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce1ToM0Cce0` | pass | 1 min 42 s |
| 11 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce1ToM0Cce0` | pass | 1 min 10 s |
| 11 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce1ToM0Cce0` | pass | 3 min 24 s |
| 12 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce1View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce1View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce1View2` | pass | 7 min 36 s |
| 12 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce1View3` | pass | 7 min 36 s |
| 12 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce1View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce1View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce1View2` | pass | 7 min 49 s |
| 12 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce1View3` | pass | 7 min 47 s |
| 12 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce1View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce1View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 12 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce1View2` | pass | 11 min 6 s |
| 12 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce1View3` | pass | 11 min 8 s |
| 12 | `RemoteDram/MimirRemoteDramTrafficMatrix.TrafficMatrix/SrcM0Cce1` | pass | 57 min 21 s |
| 13 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce0View0` | pass | 7 min 43 s |
| 13 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce0View1` | pass | 7 min 50 s |
| 13 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce0View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce0View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce0View0` | pass | 8 min 4 s |
| 13 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce0View1` | pass | 7 min 51 s |
| 13 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce0View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce0View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce0View0` | pass | 12 min 4 s |
| 13 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce0View1` | pass | 11 min 31 s |
| 13 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce0View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce0View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 13 | `RemoteDram/MimirRemoteDramTrafficMatrix.TrafficMatrix/SrcM1Cce0` | pass | 1 h 3 min |
| 14 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce0View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce0View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce0View2` | pass | 8 min 21 s |
| 14 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM0Cce0View3` | pass | 9 min 1 s |
| 14 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce0View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce0View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce0View2` | pass | 8 min 55 s |
| 14 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM0Cce0View3` | pass | 8 min 32 s |
| 14 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce0View0` | skip: DRAM view 0 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce0View1` | skip: DRAM view 1 is on the source Mimir, not a remote view. | 0.0 s |
| 14 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce0View2` | pass | 12 min 37 s |
| 14 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM0Cce0View3` | pass | 12 min 5 s |
| 14 | `RemoteDram/MimirRemoteDramTrafficMatrix.TrafficMatrix/SrcM0Cce0` | pass | 1 h 3 min |
| 15 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce1View0` | pass | 8 min 42 s |
| 15 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce1View1` | pass | 8 min 4 s |
| 15 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce1View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDram.WriteFromTl1/SrcM1Cce1View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce1View0` | pass | 9 min 9 s |
| 15 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce1View1` | pass | 8 min 43 s |
| 15 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce1View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDram.ReadToTl1/SrcM1Cce1View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce1View0` | pass | 11 min 29 s |
| 15 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce1View1` | pass | 11 min 25 s |
| 15 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce1View2` | skip: DRAM view 2 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDram.Tl1RoundTrip/SrcM1Cce1View3` | skip: DRAM view 3 is on the source Mimir, not a remote view. | 0.0 s |
| 15 | `RemoteDram/MimirRemoteDramTrafficMatrix.TrafficMatrix/SrcM1Cce1` | pass | 1 h 1 min |
| 16 | `MimirRemoteMixed.FanOutFanIn` | pass | 2 min 19 s |
| 16 | `MimirRemoteMixed.Concurrent` | pass | 6 min 7 s |
| contract | `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster` | pass | 0.1 s |
| contract | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` | pass | 32 s |
| contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | 1 min 58 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition0` | pass | 29 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition1` | pass | 29 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition2` | pass | 28 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition3` | pass | 29 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition0` | pass | 28 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition1` | pass | 28 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition2` | pass | 27 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition3` | pass | 28 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce0` | pass | 27 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce1` | pass | 27 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce2` | pass | 27 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce3` | pass | 27 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce0` | pass | 0.1 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce1` | pass | 0.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce2` | pass | 0.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce3` | pass | 0.0 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce0` | pass | 29 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce1` | pass | 29 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce2` | pass | 30 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce3` | pass | 29 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | 34 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce1` | pass | 34 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce2` | pass | 32 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce3` | pass | 35 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition2` | skip: Configured descriptor does not expose CCE 0 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition3` | skip: Configured descriptor does not expose CCE 0 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | pass | 28 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition2` | skip: Configured descriptor does not expose CCE 1 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition3` | skip: Configured descriptor does not expose CCE 1 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition0` | skip: Configured descriptor does not expose CCE 2 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition1` | skip: Configured descriptor does not expose CCE 2 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition2` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition3` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition0` | skip: Configured descriptor does not expose CCE 3 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition1` | skip: Configured descriptor does not expose CCE 3 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition2` | pass | 30 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition3` | pass | 29 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition2` | skip: Configured descriptor does not expose CCE 0 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition3` | skip: Configured descriptor does not expose CCE 0 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition2` | skip: Configured descriptor does not expose CCE 1 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition3` | skip: Configured descriptor does not expose CCE 1 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition0` | skip: Configured descriptor does not expose CCE 2 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition1` | skip: Configured descriptor does not expose CCE 2 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition2` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition3` | pass | 46 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition0` | skip: Configured descriptor does not expose CCE 3 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition1` | skip: Configured descriptor does not expose CCE 3 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition2` | pass | 47 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition3` | pass | 46 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | 51 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | pass | 51 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition2` | skip: Configured descriptor does not expose CCE 0 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition3` | skip: Configured descriptor does not expose CCE 0 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | pass | 52 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | pass | 56 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition2` | skip: Configured descriptor does not expose CCE 1 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition3` | skip: Configured descriptor does not expose CCE 1 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition0` | skip: Configured descriptor does not expose CCE 2 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition1` | skip: Configured descriptor does not expose CCE 2 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition2` | pass | 53 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition3` | pass | 54 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition0` | skip: Configured descriptor does not expose CCE 3 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition1` | skip: Configured descriptor does not expose CCE 3 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition2` | pass | 57 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition3` | pass | 55 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition0` | pass | 36 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition1` | pass | 34 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition2` | skip: Configured descriptor does not expose CCE 0 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition3` | skip: Configured descriptor does not expose CCE 0 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition0` | pass | 40 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition1` | pass | 37 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition2` | skip: Configured descriptor does not expose CCE 1 partition 2 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition3` | skip: Configured descriptor does not expose CCE 1 partition 3 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce2Partition0` | skip: Configured descriptor does not expose CCE 2 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce2Partition1` | skip: Configured descriptor does not expose CCE 2 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce2Partition2` | pass | 38 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce2Partition3` | pass | 36 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce3Partition0` | skip: Configured descriptor does not expose CCE 3 partition 0 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce3Partition1` | skip: Configured descriptor does not expose CCE 3 partition 1 as a local partition. | 0.0 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce3Partition2` | pass | 35 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce3Partition3` | pass | 35 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce0` | pass | 28 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce1` | pass | 28 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce2` | pass | 27 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce3` | pass | 28 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce0` | pass | 30 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce1` | pass | 29 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce2` | pass | 29 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce3` | pass | 29 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition2` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition3` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition2` | pass | 28 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition3` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition0` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition1` | pass | 31 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition2` | skip: Configured descriptor does not expose CCE 2 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce2Partition3` | skip: Configured descriptor does not expose CCE 2 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition0` | pass | 28 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition1` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition2` | skip: Configured descriptor does not expose CCE 3 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce3Partition3` | skip: Configured descriptor does not expose CCE 3 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition2` | pass | 28 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition3` | pass | 30 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition2` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition3` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition0` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition1` | pass | 28 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition2` | skip: Configured descriptor does not expose CCE 2 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce2Partition3` | skip: Configured descriptor does not expose CCE 2 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition0` | pass | 28 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition1` | pass | 27 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition2` | skip: Configured descriptor does not expose CCE 3 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce3Partition3` | skip: Configured descriptor does not expose CCE 3 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition2` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition3` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition2` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition3` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition0` | pass | 34 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition1` | pass | 34 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition2` | skip: Configured descriptor does not expose CCE 2 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce2Partition3` | skip: Configured descriptor does not expose CCE 2 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition0` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition1` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition2` | skip: Configured descriptor does not expose CCE 3 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce3Partition3` | skip: Configured descriptor does not expose CCE 3 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition2` | pass | 31 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition3` | pass | 34 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition2` | pass | 31 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition3` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce2Partition0` | pass | 32 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce2Partition1` | pass | 32 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce2Partition2` | skip: Configured descriptor does not expose CCE 2 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce2Partition3` | skip: Configured descriptor does not expose CCE 2 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce3Partition0` | pass | 33 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce3Partition1` | pass | 32 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce3Partition2` | skip: Configured descriptor does not expose CCE 3 partition 2 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce3Partition3` | skip: Configured descriptor does not expose CCE 3 partition 3 as a remote partition. | 0.0 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce0` | pass | 29 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce1` | pass | 29 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce2` | pass | 29 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce3` | pass | 29 s |
| 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | 24 s |
| 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | 24 s |
| 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | 30 s |
| 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | 29 s |
| 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | 26 s |
| 22 | `MimirPrefetcher.PipeLayoutRemoteReceiver` | pass | 26 s |
| 23 | `MimirPrefetcher.PipeLayoutTwoSenders` | pass | 28 s |
| 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | 25 s |
| 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | 31 s |
| 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | 34 s |
| 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | 34 s |
| 28 | `MimirPrefetcher.PipeSmokeResize` | pass | 32 s |
| 29 | `MimirPrefetcher.PipeSmokeValidatorD2d` | pass | 34 s |
| 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | 31 s |
| 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | 49 s |
| 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | 49 s |
| 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | 45 s |
| 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | 35 s |
| 35 | `MimirPrefetcher.LifecycleStartStop` | pass | 28 s |
| 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | 34 s |
| 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | 28 s |
| 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | 34 s |
| 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | 33 s |
| 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | 36 s |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | 49 s |
| 42 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal3To2` | pass | 48 s |
| 43 | `MimirPrefetcher.PrefetchOnePagePerSessionD2d0To2` | pass | 49 s |
| 44 | `MimirPrefetcher.PrefetchOnePagePerSessionD2d3To1` | pass | 52 s |
| 45 | `MimirPrefetcher.PrefetchFanOut0To123` | pass | 1 min 17 s |
| 46 | `MimirPrefetcher.PrefetchFanOut3To012` | pass | 1 min 19 s |
| 47 | `MimirPrefetcher.PrefetchTwoSenders01To2` | pass | 60 s |
| 48 | `MimirPrefetcher.PrefetchTwoSenders02To3` | pass | 1 min 1 s |
| 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | 1 min 21 s |
| 50 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkD2d0To2` | pass | 1 min 23 s |
| 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | 1 min 18 s |
| 52 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdD2d0To2` | pass | 1 min 17 s |
| 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | 1 min 12 s |
| 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | 56 s |
| 55 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdD2d0To2` | pass | 1 min 0 s |
| 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | 1 min 3 s |
| 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | 1 min 25 s |
| 58 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaD2d0To2` | pass | 1 min 19 s |
| 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | 1 min 38 s |
| 60 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeD2d0To2` | pass | 1 min 33 s |
| 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | 1 min 1 s |
| 62 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchD2d0To2` | pass | 1 min 2 s |
| 62a | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/ReceiverSwitch0To1Then2` | pass | 1 min 3 s |
| 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | 45 s |
| 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | 39 s |
| 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | 38 s |
| 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | 38 s |
| 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | 39 s |
| 69 | `MimirPrefetcher.PrefetchRecoversAfterMismatchD2d2To0` | pass | 54 s |
| 70 | `MimirPrefetcher.PrefetchRecoversAfterCreditTimeoutD2d1To3` | pass | 1 min 29 s |
| 71 | `MimirPrefetcher.PrefetchRecoversAfterDrainTimeoutD2d1To3` | pass | 1 min 12 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | 32 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | 29 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.InterleavedPlacement/mimir_2x_package` | pass | 1 min 15 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.WriteRead/mimir_2x_package` | pass | 35 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.MultipleWriteReadRounds/mimir_2x_package` | pass | 1 min 46 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 39 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 1 min 0 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 52 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 54 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 51 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | pass | 51 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | pass | 53 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 39 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 38 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 37 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 36 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | pass | 55 s |
| 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | 40 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | 45 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | fail: As on `mimir_1x1`: hart 1's warm read before hart 0's stores returned the old value in 16 of 64 words, expected 64 (`test_mimir_dm_cache.cpp:238`) | 51 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | fail: As on `mimir_1x1`: the cached re-read before the L2 invalidate saw 0 of 64 stale words, expected 64 (`test_mimir_dm_cache.cpp:282`) | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | 38 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | 3 min 3 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | 2 min 38 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | pass | 2 min 34 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | pass | 2 min 40 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | 30 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | 31 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | 30 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | 30 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | 31 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | 30 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | 30 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | 31 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | 31 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | 32 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | 35 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | 46 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce1` | pass | 45 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce2` | pass | 45 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce3` | pass | 43 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | pass | 32 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | 32 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | 32 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_cache_ops` | pass | 27 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_idma_copy` | pass | 28 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | pass | 30 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_producer` | pass | 26 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_consumer` | pass | 25 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | 1 min 51 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce1` | pass | 1 min 53 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce2` | pass | 1 min 54 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce3` | pass | 1 min 53 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | 36 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce1` | pass | 36 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce2` | pass | 37 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce3` | pass | 36 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | pass | 41 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | pass | 41 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce2` | pass | 41 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce3` | pass | 41 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | 36 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce1` | pass | 36 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce2` | pass | 37 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce3` | pass | 36 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | 35 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce1` | pass | 36 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce2` | pass | 37 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce3` | pass | 37 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | 55 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce1` | pass | 55 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce2` | pass | 54 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce3` | pass | 57 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | 49 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | 1 min 55 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_WriterReader` | pass | 49 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_EightWriters` | pass | 1 min 54 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce2_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce2_EightWriters` | pass | 1 min 50 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce3_WriterReader` | pass | 50 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce3_EightWriters` | pass | 1 min 55 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | 1 min 51 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_WriterReader` | pass | 49 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_EightWriters` | pass | 1 min 57 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce2_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce2_EightWriters` | pass | 1 min 53 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce3_WriterReader` | pass | 47 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce3_EightWriters` | pass | 1 min 56 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | 1 min 55 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_EightWriters` | pass | 1 min 52 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce2_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce2_EightWriters` | pass | 1 min 57 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce3_WriterReader` | pass | 48 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce3_EightWriters` | pass | 1 min 53 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce0` | pass | 48 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` | pass | 48 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce2` | pass | 49 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce3` | pass | 49 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce0` | pass | 31 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce1` | pass | 32 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce2` | pass | 32 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce3` | pass | 32 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | 2 min 49 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce1` | pass | 2 min 48 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce2` | pass | 2 min 50 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce3` | pass | 2 min 46 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | 1 min 8 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce1` | pass | 1 min 9 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce2` | pass | 1 min 8 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce3` | pass | 1 min 11 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | 38 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | 38 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | 51 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | 50 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_SnoopOffInvalidate` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_InvalidateOnly` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOffInvalidate` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_InvalidateOnly` | pass | 47 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_SnoopOffInvalidate` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_InvalidateOnly` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_Host_SnoopOffInvalidate` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_Host_InvalidateOnly` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_SiblingSpa_SnoopOffInvalidate` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_SiblingSpa_InvalidateOnly` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_RemoteCce_SnoopOffInvalidate` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_RemoteCce_InvalidateOnly` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_Host_SnoopOffInvalidate` | pass | 38 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_Host_InvalidateOnly` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_SiblingSpa_SnoopOffInvalidate` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_SiblingSpa_InvalidateOnly` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_RemoteCce_SnoopOffInvalidate` | pass | 48 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_RemoteCce_InvalidateOnly` | pass | 49 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | 48 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOn` | pass | 48 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_SiblingSpa_SnoopOn` | pass | 49 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_SiblingSpa_SnoopOn` | pass | 48 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | 1 min 6 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_SnoopOffInvalidate` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_InvalidateOnly` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_LocalIdma_SnoopOffInvalidate` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_LocalIdma_InvalidateOnly` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_LocalIdma_SnoopOffInvalidate` | pass | 1 min 3 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_LocalIdma_InvalidateOnly` | pass | 1 min 6 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | 1 min 0 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_LocalGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_LocalGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_LocalGddrIdma_SnoopOffInvalidate` | pass | 59 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_LocalGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteGddrIdma_SnoopOffInvalidate` | pass | 1 min 2 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteGddrIdma_InvalidateOnly` | pass | 1 min 0 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_RemoteGddrIdma_SnoopOffInvalidate` | pass | 1 min 0 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce2_RemoteGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_RemoteGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce3_RemoteGddrIdma_InvalidateOnly` | pass | 1 min 0 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` | pass | 32 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` | pass | 32 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce2` | pass | 32 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce3` | pass | 32 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | 1 min 46 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce1` | pass | 1 min 22 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce2` | pass | 1 min 21 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce3` | pass | 1 min 23 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | 1 min 6 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce1` | pass | 56 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce2` | pass | 1 min 3 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce3` | pass | 1 min 0 s |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/Cce0` | pass | 1 min 25 s |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/Cce1` | pass | 1 min 21 s |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/Cce2` | pass | 1 min 21 s |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/Cce3` | pass | 1 min 19 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | 2 min 40 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | 2 min 42 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | pass | 2 min 41 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Evict` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 5 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | 2 min 42 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg6` | pass | 2 min 43 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg0` | pass | 2 min 43 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | pass | 2 min 46 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg2` | pass | 2 min 46 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` | pass | 3 min 0 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg4` | pass | 3 min 5 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg5` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Evict` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 13 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Flush64` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 24 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg6` | pass | 2 min 54 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg0` | pass | 2 min 54 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg1` | pass | 2 min 55 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg2` | pass | 32 min 15 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg3` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Flush64` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 5 min 42 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg4` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg5` | pass | 2 min 44 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce2_Cfg7` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg6` | pass | 2 min 47 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg0` | pass | 2 min 46 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg1` | pass | 2 min 47 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg2` | pass | 2 min 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg3` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Evict` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 6 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg4` | pass | 3 min 7 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg5` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Flush64` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 43 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce3_Cfg7` | fail: As on `mimir_1x1`, a config with bit 0 set: on the `Neighbour_Evict` leg the writer iDMA was acked but its 8 words never became visible in TL1 before the hart budget ran out (MIM-601), so the emulator restarted (`test_mimir_dm_cache.cpp:1988`) | 2 min 15 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce0` | pass | 19 min 14 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce1` | pass | 18 min 35 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce2` | pass | 18 min 28 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce3` | pass | 18 min 22 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce0` | pass | 11 min 6 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce1` | pass | 11 min 24 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce2` | pass | 11 min 19 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce3` | pass | 11 min 4 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: As on `mimir_1x1`: snoop leg (CCE1 iDMA from GDDR view 0 into hot set TL1 `0x8b4c0`), 1008 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 3 min 58 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: As on `mimir_1x1`: snoop leg (CCE0 iDMA from GDDR view 1 into hot set TL1 `0x8b4c0`), 1024 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 3 min 53 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce2` | fail: As on `mimir_1x1`: snoop leg (CCE3 iDMA from GDDR view 2 into hot set TL1 `0x8b4c0`), 1008 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 3 min 49 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce3` | fail: As on `mimir_1x1`: snoop leg (CCE2 iDMA from GDDR view 3 into hot set TL1 `0x8b4c0`), 1024 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 3 min 52 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | pass | 39 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | pass | 39 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce2` | pass | 39 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce3` | pass | 40 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | pass | 2 min 56 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | pass | 2 min 58 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce2` | pass | 3 min 0 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce3` | pass | 2 min 58 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | pass | 3 min 44 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | pass | 3 min 45 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce2` | pass | 3 min 43 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce3` | pass | 3 min 48 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` | pass | 6 min 2 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` | pass | 6 min 8 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce2` | pass | 6 min 7 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce3` | pass | 6 min 7 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | pass | 5 min 29 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | pass | 5 min 30 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce2` | pass | 5 min 26 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce3` | pass | 5 min 33 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | pass | 59 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | pass | 60 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce2` | pass | 59 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce3` | pass | 60 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | pass | 1 min 22 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | pass | 1 min 23 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce2` | pass | 1 min 23 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce3` | pass | 1 min 23 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | pass | 2 min 55 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | pass | 2 min 58 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce2` | pass | 3 min 2 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce3` | pass | 2 min 56 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | pass | 1 min 30 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | pass | 1 min 33 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce2` | pass | 1 min 31 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce3` | pass | 1 min 31 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0` | pass | 1 min 27 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1` | pass | 56 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce2` | pass | 1 min 29 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce3` | pass | 60 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | pass | 41 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | pass | 42 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce2` | pass | 41 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce3` | pass | 41 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | pass | 50 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | pass | 49 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce2` | pass | 50 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce3` | pass | 51 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 38 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 58 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 50 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 49 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 48 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | pass | 50 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | pass | 49 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 36 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 36 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 35 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 34 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | pass | 52 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce0` | pass | 57 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce1` | pass | 57 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce2` | pass | 56 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce3` | pass | 57 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce0` | pass | 1 min 32 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce1` | pass | 1 min 32 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce2` | pass | 1 min 32 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce3` | pass | 1 min 32 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce0` | pass | 2 min 25 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce1` | pass | 2 min 26 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce2` | pass | 2 min 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce3` | pass | 2 min 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` | fail: As `Cce0` on `mimir_1x1`: pending high water for trid 9 stayed at 1, expected more than 1; all 16 commands landed (`test_mimir_trid.cpp:907`). `Cce3` passed | 1 min 40 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce1` | fail: As `Cce0` on `mimir_1x1`: pending high water for trid 9 stayed at 1, expected more than 1; all 16 commands landed (`test_mimir_trid.cpp:907`). `Cce3` passed | 1 min 41 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce2` | fail: As `Cce0` on `mimir_1x1`: pending high water for trid 9 stayed at 1, expected more than 1; all 16 commands landed (`test_mimir_trid.cpp:907`). `Cce3` passed | 1 min 39 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce3` | pass | 1 min 39 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce0` | pass | 1 min 20 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce1` | pass | 1 min 21 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce2` | pass | 1 min 24 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce3` | pass | 1 min 21 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce0` | pass | 1 min 26 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce1` | pass | 1 min 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce2` | pass | 1 min 27 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce3` | pass | 1 min 31 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce0` | pass | 2 min 43 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce1` | pass | 2 min 44 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce2` | pass | 2 min 42 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce3` | pass | 2 min 48 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce0` | pass | 1 min 31 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce1` | pass | 1 min 31 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce2` | pass | 1 min 31 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce3` | pass | 1 min 30 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce0` | pass | 51 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce1` | pass | 52 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce2` | pass | 51 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce3` | pass | 51 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce0` | pass | 12 min 53 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce1` | pass | 12 min 58 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce2` | pass | 13 min 0 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce3` | pass | 12 min 54 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce0` | pass | 4 min 37 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce1` | pass | 4 min 50 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce2` | pass | 4 min 39 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce3` | pass | 4 min 45 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce0` | pass | 4 min 5 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce1` | pass | 4 min 6 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce2` | pass | 4 min 1 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce3` | pass | 4 min 2 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce0` | pass | 5 min 26 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce1` | pass | 5 min 24 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce2` | pass | 5 min 26 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce3` | pass | 5 min 29 s |
| 122 | `IdmaTransactionId/MimirTridRemote.RemoteTl1/Cce0ToCce2` | pass | 1 min 29 s |
| 122 | `IdmaTransactionId/MimirTridRemote.RemoteTl1/Cce1ToCce3` | pass | 1 min 30 s |
| 122 | `IdmaTransactionId/MimirTridRemote.RemoteTl1/Cce2ToCce0` | pass | 1 min 28 s |
| 122 | `IdmaTransactionId/MimirTridRemote.RemoteTl1/Cce3ToCce1` | pass | 1 min 30 s |
| 123 | `IdmaTransactionId/MimirTridRemote.RemoteGddr/Cce0ToCce2` | pass | 1 min 30 s |
| 123 | `IdmaTransactionId/MimirTridRemote.RemoteGddr/Cce1ToCce3` | pass | 1 min 30 s |
| 123 | `IdmaTransactionId/MimirTridRemote.RemoteGddr/Cce2ToCce0` | pass | 1 min 30 s |
| 123 | `IdmaTransactionId/MimirTridRemote.RemoteGddr/Cce3ToCce1` | pass | 1 min 31 s |
| 124 | `IdmaTransactionId/MimirTridConcurrent.WithPrefetcher/Sender0Receiver2Stream1` | pass | 2 min 47 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce0` | pass | 4 min 28 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce1` | pass | 4 min 39 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce2` | pass | 4 min 27 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce3` | pass | 4 min 32 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce0` | pass | 8 min 33 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce1` | pass | 8 min 31 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce2` | pass | 8 min 37 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce3` | pass | 8 min 30 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce0` | pass | 36 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce1` | pass | 35 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce2` | pass | 36 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce3` | pass | 36 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce0` | pass | 1 min 43 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce1` | pass | 1 min 42 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce2` | pass | 1 min 40 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce3` | pass | 1 min 43 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce0` | pass | 1 min 46 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce1` | pass | 1 min 47 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce2` | pass | 1 min 47 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce3` | pass | 1 min 47 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce0` | pass | 1 min 30 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce1` | pass | 1 min 31 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce2` | pass | 1 min 29 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce3` | pass | 1 min 31 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | pass | 54 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | pass | 51 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce2` | pass | 50 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce3` | pass | 50 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce0` | pass | 45 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce1` | pass | 46 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce2` | pass | 44 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce3` | pass | 44 s |
| 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | pass | 1 min 51 s |

## Results on `mimir_2x_package`, 2026-11-13

Ended early: the run started and ended on 2026-11-13. It was ended on the owner's request after `CceCache/MimirCacheCoherenceRace`, at 21:25 UTC, and the emulator was stopped; it did not finish its plan. It is a rerun of the tests that launch the kernels changed by the CCE kernel cleanups, not a full run. One line per test case. Run against `de3ae9179c8` plus the uncommitted CCE kernel cleanups, in the same Debug build (`build_Debug`). Emulator `models/mmk`, each session after `bringup_two_mimir.py`: soc-c-31, soc-c-24, soc-c-31, soc-zebu-03, soc-c-24, soc-c-23, rv-zebu-07, soc-c-28, rv-zebu-07, rv-zebu-08, soc-zebu-01, soc-c-24, soc-zebu-04. One case per invocation, with `TT_METAL_OPERATION_TIMEOUT_SECONDS=600` and `timeout 7200`. Results, logs and scripts are kept in `/localdev/sagarwal/mimir_reruns_2026-11-13/mimir_2x_package/`.

Scope differences from 2026-11-04:
- Only CCE 0 (and suites with no per-CCE variants) ran. The CCE 2 chain was queued and did not run; CCE 1 and CCE 3 were never queued.
- `LocalDram/MimirLocalDram` (including `SizeAlignmentMatrix`), `RemoteDram/MimirRemoteDram` and `RemoteDram/MimirRemoteDramTrafficMatrix` were not queued.
- Rows not listed in the table were not rerun.
- Queued and not run: first chain, 101 cases: `CceCache/MimirCacheStress` (3), `CceKernelCompile/MimirCceTestKernelCompile` (5), `CceCache/MimirCacheScopedLock` (3), `CceAtomics/MimirAtomicProbe` (1), `CceAtomics/MimirAtomicLocal` (11), `CceAtomics/MimirAtomicItnControl` (1), `CceAtomics/MimirAccumProbe` (1), `CceAtomics/MimirAtomicIdmaAccum` (6), `IdmaTransactionId/MimirTridIdma` (13), `IdmaTransactionId/MimirTridReset` (1), `IdmaTransactionId/MimirTridConcurrent` (1), `MimirPrefetcher` (40), `TensorPrefetcher/MimirPrefetcherSinglePipe` (12), `TensorPrefetcher/MimirPrefetcherPipeSwitch` (3); second chain (CCE 2), 96 cases: `KernelLoad/MimirKernelLoad` (4), `DmSuitePort/MimirDmDramUnary` (1), `FirmwareLoad/MimirFwLaunch` (1), `MimirEmu/AllHartsRunDramKernel` (1), `LocalTl1/MimirLocalTl1` (2), `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs` (2), `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs` (2), `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment` (2), `CceCache/MimirCacheProbe` (2), `CceCache/MimirCacheOps` (5), `CceCache/MimirCacheSharedL2` (6), `CceCache/MimirCacheWriterProbe` (13), `CceCache/MimirCacheCoherence` (3), `CceCache/MimirCacheCoherenceRace` (8), `CceCache/MimirCacheStress` (3), `CceCache/MimirCacheScopedLock` (3), `CceAtomics/MimirAtomicProbe` (1), `CceAtomics/MimirAtomicLocal` (11), `CceAtomics/MimirAtomicItnControl` (1), `CceAtomics/MimirAccumProbe` (1), `CceAtomics/MimirAtomicIdmaAccum` (6), `IdmaTransactionId/MimirTridIdma` (13), `IdmaTransactionId/MimirTridRemote` (4), `IdmaTransactionId/MimirTridReset` (1).
- The emulator restarted with bring-up at every other suite switch until 19:58 UTC and at every third suite switch from then on, always before the prefetcher rows and before row 81, and after any timeout or lost emulator.

Final: 122 cases ran, 120 pass, 2 fail. Results that differ from 2026-11-04: `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` (pass, 2026-11-04: fail); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` (fail, 2026-11-04: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` (pass, 2026-11-04: fail).

| Row | Test | Result | Time |
|---|---|---|---|
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | 29 s |
| 2b | `MimirFwLoad.AllCcesIndependent` | pass | 11 min 51 s |
| 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | 1 min 37 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | 40 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | 1 min 7 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | 1 min 0 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | 29 s |
| 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | 53 s |
| 4 | `D2dDirect/MimirRemoteTl1.HostInitRemoteRead/M0Cce1ToM1Cce0` | pass | 1 min 12 s |
| 4 | `D2dDirect/MimirRemoteTl1.HostInitRemoteRead/M1Cce0ToM0Cce1` | pass | 1 min 11 s |
| 4 | `D2dDirect/MimirRemoteTl1.SizeAlignment/M0Cce1ToM1Cce0` | pass | 2 min 34 s |
| 4 | `D2dDirect/MimirRemoteTl1.SizeAlignment/M1Cce0ToM0Cce1` | pass | 2 min 35 s |
| 4 | `D2dDirect/MimirRemoteTl1.WriteRead/M0Cce1ToM1Cce0` | pass | 1 min 41 s |
| 4 | `D2dDirect/MimirRemoteTl1.WriteRead/M1Cce0ToM0Cce1` | pass | 1 min 42 s |
| 5 | `MimirRemoteTl1Bidir.Concurrent` | pass | 2 min 53 s |
| 6 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce0ToM1Cce0` | pass | 1 min 11 s |
| 6 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce0ToM1Cce0` | pass | 2 min 30 s |
| 6 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce0ToM1Cce0` | pass | 1 min 41 s |
| 7 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce1ToM1Cce1` | pass | 1 min 13 s |
| 7 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce1ToM1Cce1` | pass | 2 min 31 s |
| 7 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce1ToM1Cce1` | pass | 1 min 41 s |
| 8 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce0ToM0Cce0` | pass | 1 min 12 s |
| 8 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce0ToM0Cce0` | pass | 2 min 32 s |
| 8 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce0ToM0Cce0` | pass | 1 min 41 s |
| 9 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce1ToM0Cce1` | pass | 1 min 10 s |
| 9 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce1ToM0Cce1` | pass | 2 min 37 s |
| 9 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce1ToM0Cce1` | pass | 1 min 40 s |
| 10 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M0Cce0ToM1Cce1` | pass | 1 min 10 s |
| 10 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M0Cce0ToM1Cce1` | pass | 2 min 35 s |
| 10 | `D2dRouted/MimirRemoteTl1.WriteRead/M0Cce0ToM1Cce1` | pass | 1 min 42 s |
| 11 | `D2dRouted/MimirRemoteTl1.HostInitRemoteRead/M1Cce1ToM0Cce0` | pass | 1 min 11 s |
| 11 | `D2dRouted/MimirRemoteTl1.SizeAlignment/M1Cce1ToM0Cce0` | pass | 2 min 29 s |
| 11 | `D2dRouted/MimirRemoteTl1.WriteRead/M1Cce1ToM0Cce0` | pass | 1 min 40 s |
| 16 | `MimirRemoteMixed.Concurrent` | pass | 5 min 34 s |
| 16 | `MimirRemoteMixed.FanOutFanIn` | pass | 2 min 0 s |
| contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | 1 min 39 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | 31 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | 55 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | 27 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | 50 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | 30 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | 27 s |
| 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | fail, as on 2026-11-04: consumer warm read before the stores: `consumer[abi::kStatusWarmOld]` was 16, expected 64 (`kCacheWords`) (`test_mimir_dm_cache.cpp:238`) | 49 s |
| 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | 40 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | 38 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | 46 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | 36 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | pass (2026-11-04: fail) | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | 37 s |
| 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | 40 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | pass | 2 min 32 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | pass | 2 min 32 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | 2 min 50 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | 2 min 31 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | 28 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | 29 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | 28 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | 27 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | 28 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | 29 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | 28 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | 28 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | 28 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | 33 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | 30 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | 46 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | 32 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | pass | 33 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | 32 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | 2 min 0 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | 39 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | 41 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | 39 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | 57 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | 1 min 56 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | 52 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | 2 min 2 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | 52 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | 2 min 0 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | 52 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | 2 min 48 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | 1 min 9 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | 37 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | 39 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | 49 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | 49 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | 49 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | 1 min 5 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | 1 min 5 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | 1 min 2 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteGddrIdma_InvalidateOnly` | pass | 1 min 1 s |
| 101 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteGddrIdma_SnoopOffInvalidate` | pass | 1 min 4 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | 1 min 11 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | 47 s |
| 105 | `CceCache/MimirCacheCoherence.CrossD2d/Cce0` | pass | 1 min 12 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | 2 min 39 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | fail: Failed DirtyLineRace on CCE0 cfg1_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed fal...; the same symptom as the intermittent bit-0 config failures in the 2026-10-26 run (Cache, atomics and transaction-ID results, row 106); not rerun (2026-11-04: pass) | 2 min 27 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | 2 min 38 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | pass (2026-11-04: fail) | 2 min 35 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | 2 min 35 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | pass | 2 min 33 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | 2 min 41 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | pass | 2 min 38 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 51 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 52 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 1 min 0 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 40 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | pass | 52 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | pass | 56 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | pass | 53 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 51 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 38 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 37 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 37 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 35 s |

## Results on `mimir_1x1`, 2026-11-19

Final: 347 of 347 case runs: 298 pass, 30 skip, 16 fail, 3 timeout.

Run against `e033336c941` with UMD `27877648` (detached), in the Debug build (`build_Debug`). Emulator `models/mimir`, each session after `bringup_mimir_1x1.py`: rv-zebu-07, rv-zebu-08, soc-zebu-01, rv-zebu-08, soc-c-24, soc-c-28, soc-zebu-02, soc-c-28, soc-zebu-03, soc-c-31, soc-c-27. `TT_METAL_OPERATION_TIMEOUT_SECONDS=600`. Results, logs, the plan and the runner are in `/localdev/sagarwal/mimir_reruns_2026-11-19/mimir_1x1/` (`results.tsv`, `logs/`, `plan.json`, `run.py`).

Changes from the run order:
- Rows run together in one gtest process wherever gtest's own run order matches the run order: 77 processes for 347 case runs. Rows 1, 2c, 2d and 125 and the rows marked own row ran alone; rows 3b, 99, 100 and 106 ran one case per process.
- A failure that prints a kernel timeout code, a host deadline or MIM-601 ends its process at once; the emulator restarts with bring-up and the cases left in that process run in the new session. A case past 4 times its 2026-11-03 time plus 5 min (at least 15 min) is killed as a timeout, followed by the same restart. Restarts so far: 10, 7 of them after a failure.
- Fresh sessions before row 17 and before row 81. Row 2c ran last in the first session, as on 2026-11-03. `MimirDmCache.Op/L1InvalidateFull` ran alone at the end of the second session.
- Rows 2a and 2b first ran in one process, so `MimirFwLoad.LoadAndReachInitDone` was not the first device open of its process and that open did not reload firmware. That result is not valid; the case ran again alone right after.
- Rows 75, 76 and 80 were not rerun before row 90: the binary did not change.
- The rows marked 2x only did not run. The 2x-only cases inside rows that run on all descriptors ran and skip.
- Kernels were built from a frozen copy of `test_kernels/cce`, `dataflow` and `misc`.

Results that differ from 2026-11-03: `MimirFwLoad.LoadAndReachInitDone` (fail, 2026-11-03: pass); `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` (timeout, 2026-11-03: pass); `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` (timeout, 2026-11-03: pass); `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` (timeout, 2026-11-03: pass); `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` (fail, 2026-11-03: pass); `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` (fail, 2026-11-03: pass); `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` (pass, 2026-11-03: fail); `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` (pass, 2026-11-03: fail); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` (fail, 2026-11-03: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` (fail, 2026-11-03: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` (pass, 2026-11-03: fail); `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` (pass, 2026-11-03: fail).

| Row | Test | Result | Time |
|---|---|---|---|
| 1 | `MimirHostDram.ReconnectPersists` | pass | 4.6 s |
| 1 | `MimirHostDram.HostSideRejections` | fail: as on 2026-11-03: a 6-byte write clears the 2 unwritten bytes of its last word (read `0x00001615`, expected `0xFFFF1615`); chippy zero-fills a partial trailing word, see Root causes of the 2026-11-03 failures | 0.1 s |
| 1 | `MimirHostTl1.Tl1MapLayout` | pass | 0.2 s |
| 1 | `MimirHostTl1.BoundaryAndIsolation` | pass | 0.8 s |
| 1 | `MimirHostTl1.HostSideRejections` | pass | 0.1 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View0` | pass | 25 min 46 s |
| 1 | `HostDram/MimirHostDramView.PatternReadback/View1` | pass | 26 min 45 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | fail: as on 2026-11-03: alias walk at view offset `0x2000000` read `0x00000000`, expected the guard `0x6aa18000`; View1 passes. UMD takes the write as a CCE reset-vector write (see Root causes of the 2026-11-03 failures) | 0.7 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View1` | pass | 0.7 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce0` | pass | 10 min 20 s |
| 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce1` | pass | 10 min 45 s |
| 2a | `MimirFwPreflight.FirmwareLoadPreflight` | fail: as on 2026-11-03: the 1-byte `fw_shared_globals_ready` write clears the other 3 bytes of its TL1 word on both CCEs (CCE0 read `0x000000b8`, expected `0x5a5a5ab8`); same chippy partial-word write | 28 s |
| 2b | `MimirFwLoad.LoadAndReachInitDone` | fail: not valid, a runner merge error: row 2a opened a device first in the same process, so this open did not reload firmware and the reset vectors still held the test's poison (`0xdead000N`) and `fw_shared_globals_ready` read `0xB8`. Rerun alone in the next row | 26 s |
| 2b | `MimirFwLoad.ImageManifest` | pass | 6.8 s |
| 2b | `MimirFwLoad.AllCcesIndependent` | pass | 1 min 12 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | 8.7 s |
| 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce1` | pass | 8.0 s |
| 2b | `MimirFwLoad.LoadAndReachInitDone` | pass | 31 s |
| 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | 27 s |
| 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | 16 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | 8.2 s |
| 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce1` | pass | 9.0 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | 22 s |
| 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce1` | pass | 21 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | 14 s |
| 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce1` | pass | 15 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | 20 s |
| 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce1` | pass | 19 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce0To1` | pass | 22 s |
| 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce1To0` | pass | 22 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 15 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 22 s |
| 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 21 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce0` | pass | 4 min 13 s |
| 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce1` | pass | 4 min 15 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce0` | pass | 4 min 12 s |
| 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce1` | pass | 4 min 32 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | timeout: killed at its 27 min limit (2026-11-03: 5 min 31 s; the four row 3b cases before it ran 1.6 to 1.7 times their 2026-11-03 times). The log has nothing after the seed line and no host deadline fired, so whether it hung or was still running is not known. The emulator was restarted and the case ran again first in the new session (next row) and passed in 8 min 49 s, 1.6 times its 2026-11-03 time, so this attempt was a one-off stall | 27 min 6 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | 8 min 49 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce1` | pass | 8 min 55 s |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` | timeout: killed at the 9 h 13 min allowance (2 h 17 min on 2026-11-03). Progress lines came every few minutes until 04:24 UTC, then at 05:01 and 06:34, then none for 4 h 38 min. The host was still exchanging traffic with the emulator when it was killed. Cause not known. | 9 h 13 min |
| 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` | timeout: killed at the 9 h 29 min allowance (2 h 21 min on 2026-11-03). It got 5 combinations further than Cce0 (to size 512 in view 1). The emulator replies slowed from about 2 ms to about 15 ms each on the larger sizes, and no progress line came in the last 2 h 35 min. Cause not known. | 9 h 29 min |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce0` | pass | 34 min 32 s |
| 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce1` | pass | 33 min 10 s |
| contract | `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster` | pass | 0.0 s |
| contract | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` | pass | 6.7 s |
| contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | 29 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition0` | pass | 7.2 s |
| contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition1` | pass | 6.8 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition0` | pass | 6.9 s |
| contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition1` | pass | 6.7 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce0` | pass | 6.9 s |
| contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce1` | pass | 6.6 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce0` | pass | 0.0 s |
| contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce1` | pass | 0.0 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce0` | pass | 7.6 s |
| contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce1` | pass | 7.8 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | 10 s |
| contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce1` | pass | 12 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | 7.8 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | pass | 7.8 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | pass | 8.0 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | pass | 7.9 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | 24 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | pass | 18 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | pass | 18 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | pass | 20 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | 19 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | pass | 18 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | pass | 18 s |
| contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | pass | 19 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition0` | pass | 12 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition1` | pass | 11 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition0` | pass | 11 s |
| contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition1` | pass | 11 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 6.9 s |
| contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 6.5 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 6.8 s |
| contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 7.3 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce0` | pass | 8.5 s |
| contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce1` | pass | 8.0 s |
| 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | fail: same as 2026-11-03: with both firmware windows zeroed, the device open succeeds and both CCEs report done (GO signal `0x00`, expected `RUN_MSG_INIT`). Stale cached firmware in the shared L2, a runtime gap (see the root causes above). | 31 s |
| 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | 7.1 s |
| 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | 7.2 s |
| 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | 10 s |
| 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | 10 s |
| 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | 7.8 s |
| 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | 6.9 s |
| 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | 11 s |
| 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | 11 s |
| 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | 10 s |
| 28 | `MimirPrefetcher.PipeSmokeResize` | pass | 10 s |
| 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | 11 s |
| 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | 15 s |
| 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | 15 s |
| 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | 13 s |
| 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | 13 s |
| 35 | `MimirPrefetcher.LifecycleStartStop` | pass | 9.1 s |
| 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | 13 s |
| 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | 9.2 s |
| 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | 12 s |
| 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | 14 s |
| 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | 14 s |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | fail: new (passed on 2026-11-03). The receiver on CCE 1 reported a data mismatch (code 4) on the second request: one word wrong, request 0 page 0 word 256 (byte 1024), read as `0x00000000` twice, expected `0x71de8c2c`. The rest of the page matched. It ran once. Located on 2026-11-24: the sender lost one store into its stage slot (see Lost stage-slot store in `PrefetchOnePagePerSessionLocal0To1`, 2026-11-24). | 20 s |
| 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | 21 s |
| 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | 21 s |
| 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | 19 s |
| 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | 17 s |
| 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | 20 s |
| 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | 22 s |
| 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | 28 s |
| 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | 21 s |
| 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | 19 s |
| 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | 13 s |
| 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | 14 s |
| 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | 14 s |
| 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | 13 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | 9.1 s |
| 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | 8.0 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.InterleavedPlacement/mimir_1x1` | pass | 20 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.WriteRead/mimir_1x1` | pass | 11 s |
| 73 | `DmSuitePort/MimirDmMeshBufferDram.MultipleWriteReadRounds/mimir_1x1` | pass | 47 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 14 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 25 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 19 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 21 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 19 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 13 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 13 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 12 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 13 s |
| 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | 15 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | 13 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | 14 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | 13 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | 13 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | 14 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | 16 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | 13 s |
| 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | pass | 14 s |
| 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | fail: same as 2026-11-03: hart 1 warm read before hart 0 stores returned the old value in 0 of 64 words, expected 64 (`test_mimir_dm_cache.cpp:238`). Stale lines in the shared L2 from an earlier process, a runtime gap (see the root causes above). | 20 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | fail: same as 2026-11-03: the cached re-read before the L2 invalidate saw 0 of 64 stale words, expected 64 (`test_mimir_dm_cache.cpp:282`). Stale lines in the shared L2 from an earlier process, a runtime gap (see the root causes above). | 13 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | 1 min 16 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | 1 min 18 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | fail: new (passed on 2026-11-03). For the 8 B and 200 B writes, the guard after the data was overwritten up to the end of its 64 B line: 14 of 16 guard words hold the data pattern continued (`0xca0b0002` to `0xca0b000f` after 8 B, `0xca0b0032` to `0xca0b003f` after 200 B), and the last 2 guard words, in the next line, are intact. The 64 B, 2048 B and 32 KiB writes, which end on a line boundary, passed. The values are not this case's pattern (`0x9E11xxxx`, `0x9E13xxxx`): `0xCA0Bxxxx` is the data of `MimirDmCache.Op/L2InvalidateFreshRead`, which ran just before row 76 and left its four lines cached. Stale lines in the shared L2, a runtime gap, exposed by `L1InvalidateFull` running after row 80 instead of before row 76 (see the root causes above). | 1 min 15 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | pass | 1 min 12 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | 8.3 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | 8.1 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | 8.3 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | 8.2 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | 8.3 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | 8.6 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | 8.3 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | 8.4 s |
| 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | 8.6 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | 9.6 s |
| 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | 11 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | 20 s |
| 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce1` | pass | 17 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | pass | 11 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | 11 s |
| 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | 11 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | 14 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_cache_ops` | pass | 8.3 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_idma_copy` | pass | 6.5 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | pass | 7.7 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_producer` | pass | 7.5 s |
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_consumer` | pass | 6.9 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | 51 s |
| 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce1` | pass | 51 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | 12 s |
| 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce1` | pass | 12 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | pass | 16 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | pass | 16 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | 14 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce1` | pass | 14 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | 14 s |
| 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce1` | pass | 13 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | 20 s |
| 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce1` | pass | 20 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | 20 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | 55 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_WriterReader` | pass | 20 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_EightWriters` | pass | 58 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | 20 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | 53 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_WriterReader` | pass | 18 s |
| 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_EightWriters` | pass | 52 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | 19 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | 57 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_WriterReader` | pass | 20 s |
| 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_EightWriters` | pass | 52 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce0` | pass | 18 s |
| 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` | pass | 20 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce0` | pass | 11 s |
| 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce1` | pass | 13 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | 57 s |
| 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce1` | pass | 59 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | 13 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | 12 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | 17 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | 18 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.0 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.0 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_SnoopOffInvalidate` | pass | 13 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_InvalidateOnly` | pass | 15 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOffInvalidate` | pass | 18 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_InvalidateOnly` | pass | 18 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.0 s |
| 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.0 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | 18 s |
| 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOn` | pass | 18 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | 23 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | 22 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_SnoopOffInvalidate` | pass | 23 s |
| 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_InvalidateOnly` | pass | 24 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | 23 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | 23 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_SnoopOffInvalidate` | pass | 22 s |
| 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_InvalidateOnly` | pass | 26 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` | pass | 10 s |
| 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` | pass | 10 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | 30 s |
| 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce1` | pass | 30 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | 18 s |
| 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce1` | pass | 18 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | 1 min 15 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | 1 min 14 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | fail: passed on 2026-11-03, failed on 2026-11-13 the same way: `Neighbour_Evict` leg, the writer's iDMA command was acked but its 8 words never landed in TL1 (external words kept 0/8) and the hart's budget ran out (`test_mimir_dm_cache.cpp:2010`); the known intermittent failure of the snoop configs with bit 0 (`disable_inline_writes`) set, see Root causes of the 2026-11-03 failures. The emulator restarted after it. | 37 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | 1 min 16 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | fail: same as 2026-11-03: acked but never visible in TL1 on the `Neighbour_Evict` leg, budget ran out; the known intermittent failure of the snoop configs with bit 0 (`disable_inline_writes`) set, see Root causes of the 2026-11-03 failures. The emulator restarted after it. | 36 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | 1 min 16 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | pass | 1 min 12 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | fail: same as 2026-11-03: acked but never visible in TL1 on the `Neighbour_Flush64` leg, budget ran out; the known intermittent failure of the snoop configs with bit 0 (`disable_inline_writes`) set, see Root causes of the 2026-11-03 failures. The emulator restarted after it. | 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg6` | pass | 1 min 18 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg0` | pass | 1 min 20 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | fail: passed on 2026-11-03, failed in the 2026-10-26 run: `Neighbour_Flush64` leg, acked but never visible in TL1 (external words kept 0/8), budget ran out; the known intermittent failure of the snoop configs with bit 0 (`disable_inline_writes`) set, see Root causes of the 2026-11-03 failures. The emulator restarted after it. | 47 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg2` | pass | 1 min 17 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` | pass | 1 min 18 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg4` | pass | 1 min 17 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg5` | pass | 1 min 17 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | fail: same as 2026-11-03: `Neighbour_Evict` leg, the kernel finished but external words kept 0/8 (the sibling write was lost); the known intermittent failure of the snoop configs with bit 0 (`disable_inline_writes`) set, see Root causes of the 2026-11-03 failures. | 1 min 17 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce0` | pass | 5 min 12 s |
| 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce1` | pass | 5 min 38 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce0` | pass | 5 min 56 s |
| 108 | `CceCache/MimirCacheStress.PerfSweep/Cce1` | pass | 10 min 2 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: same as 2026-11-03: snoop leg (CCE1 iDMA from GDDR view 0 into hot set TL1 `0x8b4c0`), 1008 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 2 min 30 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: same as 2026-11-03: snoop leg (CCE0 iDMA from GDDR view 1 into hot set TL1 `0x8b4c0`), 1024 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 (`test_mimir_dm_cache.cpp:2211`) | 1 min 46 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | pass | 14 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | pass | 13 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | pass | 1 min 21 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | pass | 1 min 19 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | pass | 1 min 48 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | pass | 1 min 55 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` | pass | 2 min 54 s |
| 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` | pass | 2 min 52 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | pass | 2 min 50 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | pass | 2 min 56 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | pass | 30 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | pass | 27 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | pass | 39 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | pass | 36 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | pass | 1 min 24 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | pass | 1 min 23 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | pass | 40 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | pass | 40 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0` | pass | 17 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1` | pass | 22 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | pass | 16 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | pass | 16 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | pass | 19 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | pass | 19 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 14 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 24 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 19 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 18 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 20 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 12 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 13 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 12 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 12 s |
| 113 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.0 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce0` | pass | 22 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce1` | pass | 23 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce0` | pass | 40 s |
| 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce1` | pass | 39 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce0` | pass | 1 min 4 s |
| 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce1` | pass | 1 min 8 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` | pass | 40 s |
| 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce1` | pass | 40 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce0` | pass | 35 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce1` | pass | 34 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce0` | pass | 35 s |
| 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce1` | pass | 35 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce0` | pass | 1 min 20 s |
| 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce1` | pass | 1 min 11 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce0` | pass | 38 s |
| 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce1` | pass | 40 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce0` | pass | 18 s |
| 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce1` | pass | 17 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce0` | pass | 3 min 36 s |
| 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce1` | pass | 3 min 40 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce0` | pass | 2 min 14 s |
| 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce1` | pass | 2 min 16 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce0` | pass | 1 min 39 s |
| 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce1` | pass | 1 min 25 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce0` | pass | 2 min 39 s |
| 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce1` | pass | 2 min 35 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce0` | pass | 1 min 57 s |
| 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce1` | pass | 1 min 58 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce0` | pass | 3 min 5 s |
| 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce1` | pass | 3 min 7 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce0` | pass | 12 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce1` | pass | 12 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce0` | pass | 46 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce1` | pass | 45 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce0` | pass | 49 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce1` | pass | 1 min 0 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce0` | pass | 40 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce1` | pass | 40 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | pass | 20 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | pass | 20 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce0` | pass | 17 s |
| 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce1` | pass | 16 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | 22 s |
| 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce1` | pass | 22 s |

## Rerun of the 2026-11-19 failures on `mimir_1x1`, 2026-11-23

Final: 16 of 16 cases: 9 fail, 7 pass.

The cases that failed or timed out in the 2026-11-19 run above, run again with the same binary, the same frozen kernel copy and the same runner. Each case kept its process grouping and order from that run, without the cases that passed there, so the stale-L2 cases (rows 2c and 75) ran after fewer earlier processes. The fresh sessions before rows 41 and 106 were kept; a failure that asks for a fresh session restarts the emulator with bring-up, as before. Restarts after a failure: 2. Emulator sessions: soc-c-23, soc-c-28, soc-c-27, soc-zebu-01. Not rerun: the two `SizeAlignmentMatrix` timeouts (row 3b, over 9 h each; both passed on 2026-12-07) and row 2b `MimirFwLoad.LoadAndReachInitDone` (not a valid failure). Results and logs are in `/localdev/sagarwal/mimir_reruns_2026-11-19/mimir_1x1_failures/`.

| Row | Test | Result | 2026-11-19 | 2026-11-03 | Time |
|---|---|---|---|---|---|
| 1 | `MimirHostDram.HostSideRejections` | fail: same as 2026-11-19 and 2026-11-03: the 6-byte write cleared the 2 unwritten bytes of its last word (read `0x00001615`, expected `0xFFFF1615`); chippy zero-fills a partial trailing word | fail | fail | 0.6 s |
| 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | fail: same as 2026-11-19 and 2026-11-03: the alias walk at view offset `0x2000000` read `0x00000000`, expected the guard `0x6aa18000`. UMD takes the write as a CCE reset-vector write (see Root causes of the 2026-11-03 failures) | fail | fail | 0.8 s |
| 2a | `MimirFwPreflight.FirmwareLoadPreflight` | fail: same as 2026-11-19 and 2026-11-03: the 1-byte `fw_shared_globals_ready` write cleared the other 3 bytes of its TL1 word; same chippy partial-word write | fail | fail | 26 s |
| 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | timeout | pass | 8 min 44 s |
| 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | fail: same as 2026-11-19 and 2026-11-03: with both firmware windows zeroed, both CCEs still reported done (GO signal `0x00`, expected `RUN_MSG_INIT`); stale cached firmware in the shared L2 | fail | fail | 42 s |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | fail | pass | 20 s |
| 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | pass | fail | fail | 20 s |
| 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | fail: same as 2026-11-19 and 2026-11-03: the cached re-read before the L2 invalidate saw 0 of 64 stale words, expected 64; stale lines in the shared L2 from an earlier process | fail | fail | 14 s |
| 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | fail: same as 2026-11-19 (passed on 2026-11-03): the guard after an 8 B write was overwritten to the end of its 64 B line with `0xca0b0002` to `0xca0b000f`, the data `L2InvalidateFreshRead` left cached just before. Stale lines in the shared L2, a runtime gap; reproduced on 2026-11-24 (see Root causes of the 2026-11-03 failures) | fail | pass | 1 min 16 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | pass | fail | pass | 1 min 16 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | pass | fail | fail | 1 min 16 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | fail: same as 2026-11-19 and 2026-11-03: `Neighbour_Flush64` leg, the sibling iDMA write was acked but never landed in TL1 and the hart's budget ran out; the known intermittent failure of the snoop configs with bit 0 set. The emulator restarted after it | fail | fail | 45 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | pass | fail | pass | 1 min 10 s |
| 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | pass | fail | fail | 1 min 12 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: same as 2026-11-19 and 2026-11-03: snoop leg, 1024 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 | fail | fail | 1 min 39 s |
| 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: same as 2026-11-19 and 2026-11-03: snoop leg, 1024 stale words consumed at the first read, expected 0. The iDMA snoop tag applies only to a sibling CCE's iDMA writes into this CCE's TL1 | fail | fail | 1 min 38 s |

## Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24

Covers row 106, `CceCache/MimirCacheCoherenceRace.DirtyLineRace`, under every `NOC_SNOOP_TL_MASTER_CFG` value with bit 0 (`disable_inline_writes`) set: `Cfg1`, `Cfg3`, `Cfg5` and `Cfg7` on every CCE. It replaces the "acked, never visible" reading in the results above: the sibling's write is not stuck or in flight. It lands in TL1 and the hart's own stale copy of the line is then written back over it. Whether that happens depends on where in the hart's loop the write lands, which differs from run to run.

From the CCE RTL at the revision the emulator builds (soc/cce `efb9194f`, pinned by mimir_soc `dft_0p4p35` `Bender.lock`; `rtl/cce_axi_snoop_master.sv`):

1. A snooped NoC write is forwarded to the SRAM first. The cache is told only when the SRAM write response returns.
2. With bit 0 clear, the cache is told by writing the data again through the L2 front port, so the cache holds the external words and a later write-back by the hart carries them. `Cfg0`, `Cfg2`, `Cfg4` and `Cfg6` have never failed.
3. With bit 0 set, the cache is told only to invalidate: a write of the line address to the cache controller's `INVALIDATE64` (0x04010280, bit 1 clear) or `INVALIDATEFLUSHDIRTY` (0x04010340, bit 1 set) register.
4. On Mimir that request does not reach the cache controller. The last block of the snoop master keeps only the low 22 address bits (`DMRISC_SPM_ADDR_WIDTH`), so the request becomes a write to TL1 offset 0x10280 or 0x10340. The same line is in soc/cce HEAD as of 2026-11-24.
5. The hart keeps its stale dirty copy. On the `Neighbour` legs the kernel re-stores its words every pass (`kRaceRedirty`), so its next whole-line write-back (FLUSH64, an eviction, or the final `flush_l2_cache_line` in `run_dirty_race`) puts the old values back over the external words.

Both failure signatures follow. "Acked, never visible in TL1, budget ran out, 0 of 8 kept": the write-back came before the hart's next uncached poll. "Kernel done, 0 of 8 kept": the poll saw the words, then the final flush overwrote them. The `Same` legs do not re-store and INVALIDATE64 drops the dirty line without writing it back, so those legs have no stale line to write back; every recorded failure is on `Neighbour_Evict` or `Neighbour_Flush64`.

Emulator runs on 2026-11-24, `mimir_1x1`, CCE 0, one session (soc-c-28), with a temporary probe that is not in the tree. The probe read TL1 0x10280 and 0x10340 from the host around each leg, had the kernel FLUSH64 those two lines on exit, and could add about 2000 loop iterations of delay before or after the kernel's action:

| Run | Result |
|---|---|
| `Cfg6`, unchanged timing | TL1 0x10280 and 0x10340 stay 0 |
| `Cfg1`, unchanged timing | TL1 0x10280 becomes 0x8bcc0, the TL1 address of the test line |
| `Cfg3`, unchanged timing, failed on `Neighbour_Evict` | TL1 0x10340 becomes 0x8bcc0 during the failing leg; writer acked; 0 of 8 external words kept |
| `Cfg5` and `Cfg7`, unchanged timing | neither word changes |
| `Cfg7`, delay before the action (dirty line held longer), 4 runs | 4 of 4 fail on `Neighbour_Evict`: writer acked, 0 of 8 kept |
| `Cfg7`, same delay after the action instead, 4 runs | 4 of 4 pass, `Neighbour_Evict` and `Neighbour_Flush64` both 8 of 8 kept |

The delay runs alternated, so each pass followed a failure with no emulator restart. The `Cfg3` run shows the write reached TL1: the invalidate request is issued only after the SRAM write response, and its stray copy appeared.

Not established:

- `Cfg5` and `Cfg7` showed no stray word, though the RTL cuts the address the same way. Bit 2 (`clean_putdata_en`) goes to the Rocket side (`cce_dmrisc_reg_msi_partition.sv`), which was not read; it may keep the stray write out of TL1. For these two configs the missing invalidate is from the RTL, not observed.
- The delay runs covered one case (`Cce0_Cfg7`) on `mimir_1x1`, and the runs with the longer hold never reached the `Neighbour_Flush64` leg. The explanation of that leg assumes FLUSH64 removes the line from the cache, which fits the logs but was not read from RTL. `mimir_2x_package` was not run.
- What varies the timing between runs was not measured. The pass count at which the write lands differs every run (637 to 765 on `Neighbour_Evict`, 2170 to 2527 on `Neighbour_Flush64` in the saved 1x1 logs), and the host launches the writer after it sees the kernel's flag.
- The L2 side of the bit-0-clear path was not read; that those configs are safe rests on the snoop-master RTL and the pass counts.
- Correcting the address may not be enough. The SRAM is written before the cache is told, which leaves a window either way, and with bit 1 set the intended operation may itself write the stale line back.
- Whether bit 0 set is a supported mode on Mimir is a question for the CCE designers and has not been raised with them. Chippy never sets it: `cce_xcce_snoop_dma_cache_invalidate` programs 0x2.

Side effects and rules:

- Under `Cfg1` and `Cfg3` every snooped write also leaves an 8-byte stray write at TL1 0x10280 or 0x10340, which stays across processes. By `dev_mem_map.h` both offsets are in the kernel data slot of hart 1 (0x10080 to 0x11080); the linker script was not checked.
- The MIM-601 fresh-session message after a `DirtyLineRace` budget failure is probably not needed for this failure, since no iDMA is left in flight: four cases passed directly after such failures in the same session. The run order keeps the session after such a failure only when the health checks pass (see Cache, atomics and transaction-ID run order).
- The "acked but never visible" wording in the result rows above describes the symptom, not this cause. The `kIdmaSnoopNote` text these failure messages carried was corrected in feab5e60649: a bit-0 failure now ends with `kSnoopMasterBit0InvalidateNote`.

### Where the fix belongs

The fix belongs in the CCE RTL (soc/cce). No software layer causes the failure and none can work around it:

- tt-metal runtime: never sets bit 0. The register resets to 0x6 and only `DirtyLineRace` writes other values.
- UMD: carries the register write and the TL1 reads; it has no part in the snoop path.
- chippy: bring-up leaves the config at 0x6. The address is cut after the snoop remap table, so no bring-up register setting can steer the invalidate back to the cache controller.
- grendelemulation: builds the RTL as pinned. It is the place to try an RTL fix (`models/mimir/mimir_patch/cce/cce.patch` already patches soc/cce), but a patch kept only there would hide the bug on the emulator.

Two separate problems in `cce_axi_snoop_master.sv` need a ruling from the CCE designers:

1. The address cut. The final block keeps 22 address bits on every request, including the invalidate. It would have to keep the full address for an invalidate. Whether the L2 front port can reach the cache controller at 0x0401xxxx with the full address was not checked.
2. The ordering. TL1 is written before the cache is told, so a hart write-back in that gap still overwrites the external words even with a working invalidate. With bit 1 set, the intended flush-dirty operation may itself write the stale line back.

Because of the second problem, the designers may answer that bit 0 set is not meant to be safe against a hart that holds the line dirty. That would change what the test should expect for `Cfg1`, `Cfg3`, `Cfg5` and `Cfg7`.

Proposed steps; only part of step 4 is done:

1. File a ticket against soc/cce with the RTL lines and the emulator runs above, and ask whether bit 0 set is a supported mode on Mimir. GRENSV-2011 (snoop scope) is open and is the nearest existing ticket. No Mimir ticket was filed as of 2026-12-09. The same eviction-overwrites-external-write behaviour on Saturn is AIHWE-7823 and AIHWE-7826, status Errata (only their titles and statuses were read).
2. Add a chippy validation test for bit 0 set against a hart that holds the line dirty. Chippy has none.
3. Make the test's outcome on the bit-0 legs deterministic. Open choice: hold the dirty line across the write so the legs fail every run (4 of 4 on `Neighbour_Evict` in the runs above; not tried on `Neighbour_Flush64`), or skip those configs with the ticket number until the RTL changes.
4. Correct the failure text in `test_mimir_dm_cache.cpp`: the "iDMA may still be in flight" and fresh-session wording and `kIdmaSnoopNote` name the wrong cause. Done for the snoop note in feab5e60649 (`kIdmaSnoopNote` replaced by `kSiblingOnlySnoopNote`, `kSnoopMasterBit0InvalidateNote` and `kSnoopMasterBeatLimitNote`); the "may still be in flight" and fresh-session wording is still to do.
5. When an RTL fix exists, try it through the grendelemulation patch directory before the pin moves.

## Lost stage-slot store in `PrefetchOnePagePerSessionLocal0To1`, 2026-11-24

Covers row 41, `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1`, which failed once on 2026-11-19 and passed on 2026-11-03, 2026-11-23 and 2026-12-07. The failing step is located; the mechanism is not.

The test fails when the sender kernel on CCE 0 loses one 32-bit store into its own stage slot. The sender copies each page in two loops (`deliver_chunk` in `tt_metal/impl/buffers/kernels/tensor_prefetcher_cce.cpp`): GDDR into a stage slot in its own TL1 through the uncached alias (`cce_gddr_read`), then the stage slot into the receiver's FIFO. In the failing runs one word of stage slot 0 kept what it held before the session, and the second loop forwarded it. The receiver and the test report the bad word correctly. The loop is in the runtime kernel, so every prefetch route shares it.

Emulator runs on 2026-11-24, `mimir_1x1`, sessions soc-zebu-04 and soc-zebu-03, the case alone in its process, with a temporary probe that is not in the tree. The probe read the tensor's GDDR page, stage slot 0 on CCE 0 (TL1 0x190600) and the FIFO on CCE 1 (TL1 0x8c580) from the host after each prefetcher session, could fill the stage slot and FIFO with a poison pattern before a session, could insert host operations after the Queue call and before Stop, and could run 8 sessions per process instead of 2. Four failures in about 916 sessions, about 1 in 230 sessions or 4e-6 per word:

| Log | Host traffic | Session, word | GDDR page | Stage slot word |
|---|---|---|---|---|
| `b_059_m1` | unchanged | 1, 244 | correct | the previous tensor's word 244 |
| `c_001_m2` | unchanged, stage slot and FIFO poisoned first | 1, 244 | correct | poison |
| `h_018_m9` | 30 host reads of CCE 1 TL1 inserted before Stop, all of them ahead of the request's first write to the sender (see "What sets the timing"), no host read of the stage slot or FIFO | 5, 268 | not read | the previous tensor's word 268, decoded from the receiver status |
| `i_003_m10` | 150 host reads of CCE 1 TL1 with 10 ms pauses inserted before Stop, poisoned first | 2, 944 | correct | poison |

What the runs rule out:

- A wrong GDDR load. The two poisoned failures left the poison in the stage word, which no load can produce.
- The host's tensor write. GDDR read back correct in the three failures where it was read. By source that write is 1024 single-word writes, each acknowledged before the next (UMD `tt-umd/src/tt_device/chippy_memory.cpp`, chippy `transport_interface.h`, grendelemulation `server.py`).
- The FIFO store and the credit order. In the same three failures the FIFO matched the stage slot word for word.

The 2026-11-19 failure (request 0, word 256, read as 0 twice) fits by inference only: the same stage base, and a fresh emulator session whose stage slot nothing had written, so the stale word was 0. That run had no probe.

Not established:

- Why the store is lost, and whether the cause is CCE RTL or the emulator. A read of the firmware and the RTL on 2026-11-30 (below) found no path that loses the store, but it did not reach the emulator's model of the TL1 memory macro. Not separated: the store dropped in a part that was not read, or the store never issued.
- What sets the timing. With unchanged host traffic the three failures fell at words 244 to 256 of 1024, across seeds, sessions and emulator hosts. Only `i_003_m10` (word 944) shows the position moving with inserted host operations, which points to timing and not an address; its emulator trace was not checked. `h_018_m9` (word 268) does not show it: `queue_tensor` hands the request to a worker thread, and the emulator command trace of the failing session has all 30 inserted reads ahead of the first write into the sender's control region, so the reads did not overlap the copy. By source the host's Stop sequence overlaps the copy: 66 single-word writes into the sender's request ring and `bytes_sent`, then GO_MSG polls with no sleep. The failures may coincide with a point in that sequence, but an elapsed-time event fits as well. In the emulator traces of three of the four failures the lost store falls within about 1 µs of emulated time of the end of that write burst, and `h_018_m9` misses it by about 44 words; this was worked out once from the traces and not re-derived.
- Whether host accesses to the sender's TL1 matter. Host reads and writes of an unused stage slot, write-then-read pairs, GO_MSG polls and zero writes during the copy gave no loss in about 108 sessions. At the base rate that predicts about 0.5 failures, and those runs also moved Stop past the copy, so they show nothing either way.
- Whether the `cce_gddr_read` loop alone can lose a word or the prefetcher's host traffic is needed. The other passing cases that use the loop move too few words to tell.
- `mimir_2x_package` and the D2D routes were not run.

This is not the read-after-write race in grendelemulation `docs/dx/cce-readback-of-own-write-races-write-commit.md`: there a re-read returns the right value within microseconds and nothing is lost, and here the host read the stale word seconds later.

### Firmware and RTL read, 2026-11-30

Done by reading only, with no emulator runs. RTL at the commits the emulator model pins: mimir_soc a27f2e41, soc/cce efb9194f, z_tt_cce_chipyard be3e2ad7, pulp axi 95f88d69, hw-t6-l1 54cb528b. Whether the emulator build used the same hw-t6-l1 commit was not checked.

Which store is lost. The stage slot base 0x190600 is a multiple of 16 and every lost index (244, 244, 256, 268, 944, and 256 on 2026-11-19) is a multiple of 4, so the lost store is always bytes 0 to 3 of a 16-byte TL1 memory word: the first of the four stores the loop makes into that word. The other 12 bytes were correct. Address bits [5:4] of the lost words are 1, 0, 3 and 0, but they do not give the bank: chippy bring-up enables the TL1 group address hash (`cce_program_group_hash()` in `validation/python/tenstorrent/sival_arch/utility/cce.py`; the 2026-12-09 bring-up logs print "TL1 group-hash configured"), so whether one bank is involved is not known.

Ruled out by reading:

- The store faulting and being skipped. The CCE firmware installs no trap handler (`drisc.cc` and `drisck.cc` do not call `setup_isr_csrs()`), and a denied bus response on Rocket's uncached store path raises the bus-error unit and does not trap. The reset value of `mtvec` is not in this repository.
- Loop unrolling. The compiled loop is one `lw` and one `sw` per iteration (the cached sender ELF built from the 2026-11-19 snapshot, not the probe binary).
- The shared L2, the snoop master and GREN-1691. The uncached alias bypasses L2.
- MIM-631. A 32-bit store cannot reach its trigger, and it drops no write.
- Wrong read data in the memory's read-modify-write. It would corrupt the other 12 bytes.
- The path from the hart to the TL1 wrapper (Rocket DCache, the two TileLink width widgets, `TLToAXI4_2`, `axi_to_mem_interleaved`, `mimir_tl1_wrap.sv`). Nothing on it treats bytes 0 to 3 differently from the rest, the AXI address and data beats are queued together or not at all, and a store is not acknowledged without a write request with a non-zero strobe. Host writes and hart writes use separate ports up to the L1 memory. The crossbars, buffers and FIFO fixers on the path were taken as pass-throughs by name and not read.

Read, with no loss path found (one read, medium confidence, not cross-checked):

- The L1 memory (`tt_mimir_l1_wrap2.sv`, which instantiates `tt_disp_eng_l1_wrap.sv` with `MIMIR_L1_CFG`). A write of under 16 bytes is a read followed by a write-back about 4 cycles later. A busy bit blocks other grants to that sub-bank for those cycles; there is no address compare and no forwarding. The write is acknowledged before the write-back, so a dropped write-back would return no error, as seen. Mimir's `BANK_AT_MAP` differs from the dispatch-engine config (`tt_mimir_l1_cfg.svh:86`); the effect found is that the hart's partial write can be stalled by a host write granted in the same lane and cycle, not issued twice or dropped. This read assumed address hashing was off; bring-up turns it on (see above), and the hash block was not read.

Not read:

- The emulator's TL1 memory macro wrapper (`tt_mem_wrap_2x2048x128_sp_nomask_...` under `/proj_soc/zebu`). The emulator build defines `TT_EMULATION` and `USE_VERILOG_MEM_ARRAY`, and the RTL's one-hot check on the bank port select is compiled out of it.
- The internals of the pass-through blocks named above, and `axi_to_mem_split` on the host write path.

Proposed steps, none done yet:

1. Have the sender kernel read the stage slot back after the first loop and record the index and cycle count of each stale word, so every loss is caught and timed.
2. Compare about 1000 sessions each with Stop issued as now and with Stop held until the sender reports the copy done.
3. After a failure, read the CCE bus-error unit. If it is empty, a write hidden by a zeroed strobe is ruled out.
4. Move the stage slot base by 4 bytes and see whether the lost store stays on the first store into a 16-byte word.
5. Rerun with the emulator's `pc_mon` and `ddr_mon` monitors on, and with triggers on a non-one-hot bank port select and on two atomic requests in one lane of the L1 memory.
6. Read the emulator's TL1 memory macro wrapper, or raise the loss with the CCE designers with the logs.

Logs, the probe diff (`temp_probe.diff`) and the loop scripts are in `/localdev/sagarwal/mimir_prefetch_flake_2026-11-24/`.

## Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25

Covers row 109, `CceCache/MimirCacheStress.PreloadChurn`, snoop leg, on every CCE. It replaces the earlier readings in this file: the snoop tag is honoured on a sibling CCE's GDDR-sourced copy on VC 5, and the failure does not depend on the source or the VC. The receiving CCE's snoop master drops part of the cache update when the preload is large. The stale counts in the result rows above are sums over the 4 rounds (out of 8192 word reads), not out of 2048.

The cause is the known RTL bug GREN-1691 in `cce_axi_snoop_master.sv`, present at the revision the emulator model pins (soc/cce `efb9194f`, pinned by mimir_soc `dft_0p4p35` `Bender.lock`, which grendelemulation `Checkout.yml` selects):

1. A snooped NoC write arrives as 128 B beats. Each beat is forwarded to TL1 and recorded in a 16-entry table (`pending_wr_ptr_table`) until TL1's write response returns. On the response the beat's data is written again through the L2 front port, as two 64 B requests, and the entry is freed.
2. The table's occupancy counter is 4 bits wide and is compared with `< 16` to hold off new writes, which is always true. The snoop master therefore never back-pressures the NoC when the table is full.
3. A beat that arrives with all 16 entries in use is still forwarded to TL1, but no entry is recorded for it. When its response returns nothing matches, so no L2 write is issued.
4. TL1 holds the new data and L2 keeps the old line. The hart's cached read is stale until the line leaves the cache.

The L2 writes are slower than the TL1 writes, so responses back up and the table fills during a long run of back-to-back beats. An 8 KiB preload is about 65 beats.

GREN-1691 says a full table lets new writes overwrite valid entries; in `efb9194f` the beat is not stored at all. The outcome is the same. Newer soc/cce carries the fix behind a define, commented "GREN-1691 ECO fix". The ticket has a note dated 2026-05-20 that the issue is unlikely to be hit on Mimir and needs no fix there.

Emulator runs on 2026-11-25, `mimir_1x1`, CCE 0, one session (soc-c-24), with a temporary probe that is not in the tree. The probe recorded a per-line stale map for both cached reads of each round, and took the preload size, source and destination offset from the environment. Each run is 4 rounds. The patch and logs are in `/localdev/sagarwal/mimir_churn_probe_2026-11-25/`.

| Run | Result |
|---|---|
| Unchanged, 8 KiB from local GDDR (VC 5) | fail: 16 of 128 lines stale each round, inside lines 97 to 114 (TL1 `0x8cd00` to `0x8d180`), the same on both cached reads. TL1 read through the uncached alias is complete |
| Same, hot set dropped from L1 D$ before the cached read | same failure: the stale copy is in L2 |
| Same, hot set dropped from L1 D$ before the preload | same failure |
| Same, about 5000 loop iterations of delay before the cached read | same failure |
| Same, the hart polls one word instead of the whole hot set | same failure |
| 4096 B from local GDDR | pass, 0 stale |
| 6144 B from local GDDR | pass, 0 stale |
| 8 KiB from the sibling's TL1 (VC 2) | fail: 32 lines stale each round, from line 45 |
| 4096 B from the sibling's TL1 | fail: 16 lines stale each round |
| 2048 B from the sibling's TL1 | pass, 0 stale |
| 8 KiB from local GDDR, destination moved up 64 B | fail: 26 lines stale each round, different lines |

What the runs show:

- The loss depends on the size of the preload and on how fast the beats arrive, not on GDDR or the VC. The TL1-sourced copy arrives faster and loses lines sooner and in greater number.
- In the 8 KiB GDDR run the loss starts at byte 6208 of the preload, just past the 6144 B size that passes.
- Whole 128 B beats are lost, which is what an unrecorded beat produces. The stale lines mostly still hold the pre-fill from before round 0, so the same beats are lost every round.
- The count with the destination moved 64 B (416 words a round) matches the 1664 recorded on 2026-10-23 (`mimir_1x1`) and 2026-10-26 (`mimir_2x_package`).
- No run hung, and the loss stayed the same over about 40 rounds in one session, so table entries are not leaking.

Pass rate: every recorded run of the gating version (since 2026-10-30) fails, on `mimir_1x1` and `mimir_2x_package`, and all 7 probe runs at 8 KiB from GDDR failed. The only recorded pass (row 109 in the first results note) is from the version that recorded the snoop leg without asserting it. The stale count varies slightly between runs (1008 or 1024).

Not established:

- The revision was read from the pin. The image the emulator loads was not checked against it.
- The table was not observed. The mechanism rests on the RTL, the ticket and the size and rate results.
- Two rounds lost only the lower 64 B of one beat (240 stale words instead of 256). An unrecorded beat loses both halves, so GREN-1691 does not explain these. They account for the 1008 against 1024 variation.
- Where the loss starts and stops (beat 49, with the last 7 beats kept) fits the table filling and draining but was not derived.
- CCE-217, the per-ID sequence wrap past 32 outstanding writes in the same module, is not ruled out by the RTL. The steady loss count argues against it.
- The probes ran on CCE 0 of `mimir_1x1` only. The other CCEs and `mimir_2x_package` show the same failure in the result rows above and were not probed.
- That the 2026-10-23 and 2026-10-26 hot set sat at a 128 B aligned address is inferred from the matching count, not checked.

The "not honoured on VC 5" wording in the result notes above describes the earlier reading, not this cause. The `kIdmaSnoopNote` text this failure message carried was corrected in feab5e60649.

### Where the fix belongs

The fix belongs in the CCE RTL (soc/cce), and it already exists there. No software layer causes the failure:

- soc/cce: the GREN-1691 fix detects a full table directly, so the snoop master holds off the NoC and every snooped beat gets its L2 write. It is behind a define.
- mimir_soc: has to turn that define on, or move its `cce` pin to a revision where the fix is unconditional. Which define it is, and whether the Mimir flow sets it, was not checked.
- grendelemulation: needs only a new `mimir_soc` rev in `Checkout.yml` and a rebuilt emulator. A patch kept only there would hide the bug on the emulator.
- chippy: no bring-up setting avoids it. Of the three `NOC_SNOOP_TL_MASTER_CFG` bits, bit 0 is the mode that loses writes (see Root cause of the `DirtyLineRace` snoop-config failures), and bit 1 only acts with bit 0. Bit 2 (`clean_putdata_en`) goes to the Rocket side (`cce_dmrisc_reg_msi_partition.sv`), which was not read, so what it does is not established. An earlier reading here said it sends one L2 request per beat, leaving the upper half of every beat stale. That conflicts with the default `0x6`, which has bit 2 set: there every beat that gets its L2 update is complete, and `DirtyLineRace` `Cfg6` never fails.
- UMD: host transport; it has no part in a write from one CCE to another.
- tt-metal runtime: never sets the snoop tag; a grep of `tt_metal/` finds no snoop tag set true. The CCE tensor prefetcher copies with hart load and store loops, not iDMA, because a CCE has no NoC (`tt_metal/impl/buffers/kernels/tensor_prefetcher_cce.cpp:160-161`), so it issues no snooped writes.

Until fixed RTL is on the emulator, the rule for software is: a snooped write into a CCE's TL1 is reliable only while at most 16 beats of 128 B are in flight to that CCE. A 2 KiB write is 16 beats only at a 128 B-aligned address; at the hot set `0x8b4c0`, 64 B off that alignment, it spans 17. For anything larger the consumer runs INVALIDATE64 over the range once the data has landed, as this test's invalidate leg does; that leg passes at 8 KiB. The 4096 B and 6144 B GDDR passes depend on the arrival rate and are not a safe limit.

Proposed steps; only step 4 is done:

1. Comment on GREN-1691 that one 8 KiB snooped iDMA packet reproduces it on Mimir, with the size sweep above, and ask the CCE designers to revisit the "no fix needed on Mimir" note. If the Mimir RTL cannot change, the rule above becomes permanent.
2. Keep the 8 KiB snoop leg of row 109 as a known failure tied to GREN-1691, so it passes once fixed RTL arrives.
3. Add a 2 KiB snoop leg at a 128 B-aligned address that must pass, so the snoop tag stays covered meanwhile.
4. Correct `kIdmaSnoopNote` and the earlier notes in this file that blame VC 5. Done: feab5e60649 replaced the note (this failure now ends with `kSnoopMasterBeatLimitNote`), and the earlier notes point to this section.
5. If a snooped preload is ever added to the runtime, put the size limit or the invalidate in that helper.

## Results on `mimir_1x1` in random order, 2026-12-07

Final: 331 of 331 cases: 292 pass, 27 skip, 12 fail.

Run against `7a4112f23cb` (`a5864de1032` before the rebases) with UMD `22ddd318` (`70a8abe7` before the rebase) plus the partial-word write change in `chippy_memory.cpp`, uncommitted then and committed afterwards as UMD `d334b610c`, in the Debug build (`build_Debug`). Emulator `models/mimir`, each session after `bringup_mimir_1x1.py`: soc-c-26, soc-c-23. `TT_METAL_OPERATION_TIMEOUT_SECONDS=600`. Results, logs, the order and the runner are in `/localdev/sagarwal/mimir_random_2026-12-07/` (`results.tsv`, `logs/`, `order.tsv`, `run.py`).

Changes from the run order:
- The 331 cases that run on `mimir_1x1` ran in a shuffled order (seed 20261207), one case per process. The table below is in the order they ran. A case that several rows name (rows 3a, 74 and 113) ran once.
- `MimirFwLoadNegative.SkipLoadNeverDone` (row 2c) was kept last: it leaves CCE1 failing firmware init until the emulator restarts.
- No planned fresh sessions: the run started in a session that had already run two host and firmware cases after bring-up, and none started before rows 17 or 81.
- A failure that prints a kernel timeout code, a host deadline or MIM-601, a lost emulator connection, and a case past its time limit are each followed by an emulator restart with bring-up. The limit is 4 times the case's 2026-11-19 time plus 5 min (at least 15 min), and 3 h 30 min for `SizeAlignmentMatrix`. Restarts so far: 2.
- After a `DirtyLineRace` failure the session is kept when `SnoopConfig` on both CCEs and the `OwnTl1` and `SiblingTl1` iDMA copies pass in it. Checks so far: 3, 3 passed.
- One emulator restart: the soc-c-26 session was interrupted from outside 3 h 27 min after launch, while `SizeAlignmentMatrix/Cce0` was running as case 74. That case was moved to the end, next to `SizeAlignmentMatrix/Cce1`, and the run resumed on soc-c-23 from case 75.
- The rows marked 2x only did not run. The 2x-only cases inside rows that run on all descriptors ran and skip.
- Kernels were built from a frozen copy of `test_kernels/cce`, `dataflow` and `misc`.

Results that differ from 2026-11-19: `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` (fail, 2026-11-19: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` (pass, 2026-11-19: fail); `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` (pass, 2026-11-19: fail); `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` (fail, 2026-11-19: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` (pass, 2026-11-19: fail); `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` (fail, 2026-11-19: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` (pass, 2026-11-19: fail); `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` (fail, 2026-11-19: pass); `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` (fail, 2026-11-19: pass); `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` (fail, 2026-11-19: pass); `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` (pass, 2026-11-19: fail); `HostDram/MimirHostDramView.BoundaryAndAlias/View0` (pass, 2026-11-19: fail); `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` (pass, 2026-11-19: fail); `MimirHostDram.HostSideRejections` (pass, 2026-11-19: fail); `MimirFwPreflight.FirmwareLoadPreflight` (pass, 2026-11-19: fail); `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` (pass, 2026-11-19: timeout); `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` (pass, 2026-11-19: timeout).

**Failures on 2026-12-07.** Each of the 12 failures, with the entry that explains it:
- `DirtyLineRace` `Cce0_Cfg1`, `Cce0_Cfg3` and `Cce0_Cfg5` (row 106): the bit-0 snoop-config cause, see Root cause of the `DirtyLineRace` snoop-config failures, 2026-11-24.
- `PreloadChurn` `Cce0` and `Cce1` (row 109), snoop leg: GREN-1691, see Root cause of the `PreloadChurn` snoop-leg failure, 2026-11-25.
- `NonSnoopingProducer/Cce0` (row 102), `L2InvalidateFreshRead` (row 75), `SkipLoadNeverDone` (row 2c) and `CachedFastFlush` (row 76): stale lines in the shared L2 from an earlier process, see Root causes of the 2026-11-03 failures. Only `CachedFastFlush` is traced by its values, to `InvalidateFreshRead` four cases earlier (see the `CachedRangeFlush` entry there).
- `MultiConsumer/Cce1` (row 93), `MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` (row 80) and `MimirDmCache.Op/InvalidateFreshRead` (row 75): look like stale L2 from their unexpected warm or stale-before values; the source case was not traced.

| Order | Row | Test | Result | Time |
|---|---|---|---|---|
| 1 | 1 | `MimirHostTl1.BoundaryAndIsolation` | pass | 1.7 s |
| 2 | 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce1` | pass | 42 s |
| 3 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | fail: Failed DirtyLineRace on CCE0 cfg5_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 274 data 0, pending high water 1, pr | 40 s |
| 4 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition1` | pass | 8.1 s |
| 5 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| 6 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce1` | pass | 8.5 s |
| 7 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_InvalidateOnly` | pass | 9.4 s |
| 8 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | pass | 14 s |
| 9 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| 10 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | 1 min 4 s |
| 11 | 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce0` | pass | 3 min 7 s |
| 12 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_WriterReader` | pass | 17 s |
| 13 | 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | 17 s |
| 14 | 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | pass | 1 min 35 s |
| 15 | 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | 23 s |
| 16 | 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | pass | 16 s |
| 17 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce0` | pass | 44 s |
| 18 | 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 1024 0u Which is: 0 | 1 min 32 s |
| 19 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg6` | pass | 1 min 8 s |
| 20 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition0` | pass | 9.3 s |
| 21 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | 44 s |
| 22 | 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0` | pass | 14 s |
| 23 | 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | 9.0 s |
| 24 | 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce1` | pass | 27 s |
| 25 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | 53 s |
| 26 | 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | 12 s |
| 27 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| 28 | 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | 6.5 s |
| 29 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | pass | 54 s |
| 30 | contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | 8.6 s |
| 31 | 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | 7.9 s |
| 32 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_idma_copy` | pass | 5.2 s |
| 33 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | 18 s |
| 34 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | 11 s |
| 35 | 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce1` | pass | 2 min 12 s |
| 36 | 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce0` | pass | 2 min 40 s |
| 37 | 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | pass | 55 s |
| 38 | 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | pass | 57 s |
| 39 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | 5.9 s |
| 40 | 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | 5.8 s |
| 41 | 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce0` | pass | 1 min 40 s |
| 42 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_cache_ops` | pass | 4.4 s |
| 43 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.2 s |
| 44 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition1` | pass | 7.4 s |
| 45 | 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | 12 s |
| 46 | 1 | `MimirHostDram.ReconnectPersists` | pass | 2.7 s |
| 47 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce1` | pass | 23 s |
| 48 | 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce1` | pass | 5 min 47 s |
| 49 | 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce1` | pass | 1 min 27 s |
| 50 | 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | pass | 11 s |
| 51 | 108 | `CceCache/MimirCacheStress.PerfSweep/Cce0` | pass | 2 min 5 s |
| 52 | 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | 5.0 s |
| 53 | contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce1` | pass | 5.2 s |
| 54 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | 8.2 s |
| 55 | 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce0` | pass | 26 s |
| 56 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_InvalidateOnly` | pass | 16 s |
| 57 | 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce1` | pass | 1 min 0 s |
| 58 | 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce1` | pass | 6.4 s |
| 59 | 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | 5.3 s |
| 60 | 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | pass | 1 min 46 s |
| 61 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | 12 s |
| 62 | 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | pass | 1 min 59 s |
| 63 | 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | 13 s |
| 64 | 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | pass | 1 min 13 s |
| 65 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| 66 | 2b | `MimirFwLoad.ImageManifest` | pass | 4.5 s |
| 67 | contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition1` | pass | 4.4 s |
| 68 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | 13 s |
| 69 | contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce1` | pass | 4.4 s |
| 70 | 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` | fail: Expected equality of these values: warm Which is: { 30408704, 30408720, 30408736, 30408752, 30408768, 30408784, 30408800, 30408816 } sentinel_values(abi::kOldBase) Which is: { 47872, 47873, 47874, 47875, 47876, 47877, 47878, 47879 } | 7.9 s |
| 71 | 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | pass | 37 s |
| 72 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | 15 s |
| 73 | 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | pass | 11 s |
| 75 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | fail: Failed DirtyLineRace on CCE0 cfg3_Neighbour_Evict: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 300 data 0, pending high water 1, prob | 26 s |
| 76 | contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 5.7 s |
| 77 | 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce0` | pass | 22 min 55 s |
| 78 | 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce1` | pass | 12 s |
| 79 | 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 1024 0u Which is: 0 | 1 min 21 s |
| 80 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_SnoopOffInvalidate` | pass | 16 s |
| 81 | 108 | `CceCache/MimirCacheStress.PerfSweep/Cce1` | pass | 2 min 2 s |
| 82 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce1` | pass | 27 s |
| 83 | 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | 8.7 s |
| 84 | 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | 11 s |
| 85 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | 7.8 s |
| 86 | 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | 6.3 s |
| 87 | 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | 6.8 s |
| 88 | contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | 4.4 s |
| 89 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | pass | 58 s |
| 90 | 1 | `MimirHostTl1.Tl1MapLayout` | pass | 0.4 s |
| 91 | 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce1` | pass | 5.9 s |
| 92 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| 93 | 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | 11 s |
| 94 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | 9.3 s |
| 95 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | 9.1 s |
| 96 | 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce0` | pass | 27 s |
| 97 | 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce1` | pass | 3 min 28 s |
| 98 | 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce1` | pass | 13 s |
| 99 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | pass | 14 s |
| 100 | 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | pass | 24 s |
| 101 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | 5.1 s |
| 102 | 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | 6.7 s |
| 103 | contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce1` | pass | 5.2 s |
| 104 | 1 | `MimirHostTl1.HostSideRejections` | pass | 0.3 s |
| 105 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.2 s |
| 106 | 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce0` | pass | 6 min 15 s |
| 107 | 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | 7.4 s |
| 108 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | 35 s |
| 109 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce1` | pass | 24 s |
| 110 | 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` | fail: Expected equality of these values: warm Which is: { 47872, 427460, 4066281553, 1562739593, 47876, 47877, 47878, 47879 } sentinel_values(abi::kOldBase) Which is: { 47872, 47873, 47874, 47875, 47876, 47877, 47878, 47879 } | 14 s |
| 111 | 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | 16 s |
| 112 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce0` | pass | 24 s |
| 113 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| 114 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce1` | pass | 31 s |
| 115 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce0` | pass | 15 s |
| 116 | 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | 8.5 s |
| 117 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_consumer` | pass | 13 s |
| 118 | 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce1` | pass | 2 min 27 s |
| 119 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| 120 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | pass | 13 s |
| 121 | 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | 8.8 s |
| 122 | contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition1` | pass | 6.1 s |
| 123 | contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition0` | pass | 5.5 s |
| 124 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_SnoopOffInvalidate` | pass | 19 s |
| 125 | 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | 11 s |
| 126 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | 0.0 s |
| 127 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | 5.5 s |
| 128 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | pass | 59 s |
| 129 | 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | 6.0 s |
| 130 | 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | 8.8 s |
| 131 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce1` | pass | 35 s |
| 132 | 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | 14 s |
| 133 | 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` | pass | 2 min 2 s |
| 134 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | fail: Expected equality of these values: warm Which is: { 47872, 47873, 47874, 47875, 1778397184, 942669904, 47878, 47879 } old_values Which is: { 47872, 47873, 47874, 47875, 47876, 47877, 47878, 47879 } | 7.5 s |
| 135 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce0` | pass | 31 s |
| 136 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | 8.6 s |
| 137 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | 38 s |
| 138 | 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | 4.6 s |
| 139 | 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce0` | pass | 52 s |
| 140 | 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | 8.6 s |
| 141 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| 142 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` | pass | 52 s |
| 143 | 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | 19 s |
| 144 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | 57 s |
| 145 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | 58 s |
| 146 | 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce1` | pass | 12 s |
| 147 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | pass | 4.6 s |
| 148 | 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | 4.6 s |
| 149 | 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | 12 s |
| 150 | 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | pass | 10 s |
| 151 | 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | 7.2 s |
| 152 | 73 | `DmSuitePort/MimirDmMeshBufferDram.InterleavedPlacement/mimir_1x1` | pass | 14 s |
| 153 | 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | 6.4 s |
| 154 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | pass | 13 s |
| 155 | 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce1` | pass | 25 min 36 s |
| 156 | 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce1` | pass | 6.8 s |
| 157 | contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce0` | pass | 5.2 s |
| 158 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | pass | 12 s |
| 159 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | 7.2 s |
| 160 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg5` | pass | 51 s |
| 161 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | 12 s |
| 162 | 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | 8.8 s |
| 163 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | 5.1 s |
| 164 | 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | pass | 56 s |
| 165 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | pass | 14 s |
| 166 | 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce0` | pass | 18 s |
| 167 | 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | pass | 29 s |
| 168 | 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | 15 s |
| 169 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | 0.0 s |
| 170 | contract | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` | pass | 4.6 s |
| 171 | 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | 11 s |
| 172 | 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 16 kCacheWords Which is: 64 | 8.4 s |
| 173 | 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce0` | pass | 1 min 18 s |
| 174 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | 1 min 0 s |
| 175 | 28 | `MimirPrefetcher.PipeSmokeResize` | pass | 6.4 s |
| 176 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | fail: Expected equality of these values: read_cce_tl1(device, kCce, data_offset + num_bytes, kGuardBytes) Which is: { 3389521922, 3389521923, 3389521924, 3389521925, 3389521926, 3389521927, 3389521928, 3389521929, 3389521930, 3389521931, 3389521932, 3389521933, 3389521934, 3389521935, 1778487310, 1778487311 } make_guard(tag) Which is: { 1778487296, 1778487297, 1778487298, 1778487299, 1778487300, 1778487 | 46 s |
| 177 | 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` | pass | 27 s |
| 178 | 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce1` | pass | 12 s |
| 179 | 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | 12 s |
| 180 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_producer` | pass | 5.0 s |
| 181 | 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | 14 s |
| 182 | 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce1To0` | pass | 13 s |
| 183 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | fail: Failed DirtyLineRace on CCE0 cfg1_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 274 data 0, pending high water 1, pr | 29 s |
| 184 | 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | 8.2 s |
| 185 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_EightWriters` | pass | 35 s |
| 186 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce0` | pass | 23 s |
| 187 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | 50 s |
| 188 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | pass | 13 s |
| 189 | 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | 12 s |
| 190 | 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce1` | pass | 41 s |
| 191 | contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce0` | pass | 4.8 s |
| 192 | 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce0` | pass | 6.9 s |
| 193 | 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | 12 s |
| 194 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | 7.5 s |
| 195 | 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce1` | pass | 1 min 39 s |
| 196 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_EightWriters` | pass | 35 s |
| 197 | 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce1` | pass | 9.1 s |
| 198 | 35 | `MimirPrefetcher.LifecycleStartStop` | pass | 5.7 s |
| 199 | 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce1` | pass | 8.2 s |
| 200 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOffInvalidate` | pass | 12 s |
| 201 | 73 | `DmSuitePort/MimirDmMeshBufferDram.MultipleWriteReadRounds/mimir_1x1` | pass | 28 s |
| 202 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | pass | 5.3 s |
| 203 | 2b | `MimirFwLoad.LoadAndReachInitDone` | pass | 19 s |
| 204 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | 15 s |
| 205 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce0` | pass | 7.9 s |
| 206 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | 5.0 s |
| 207 | 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | pass | 12 s |
| 208 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| 209 | 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce0To1` | pass | 13 s |
| 210 | 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce1` | pass | 13 s |
| 211 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | 5.3 s |
| 212 | 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` | pass | 6.9 s |
| 213 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | 15 s |
| 214 | 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOn` | pass | 12 s |
| 215 | 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce1` | pass | 47 s |
| 216 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition0` | pass | 7.5 s |
| 217 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | 15 s |
| 218 | 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce0` | pass | 3 min 16 s |
| 219 | 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce0` | pass | 50 s |
| 220 | 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1` | pass | 32 s |
| 221 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | 13 s |
| 222 | 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce0` | pass | 2 min 21 s |
| 223 | 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | 8.5 s |
| 224 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce1` | pass | 8.7 s |
| 225 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | pass | 5.5 s |
| 226 | 74 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | 13 s |
| 227 | contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce1` | pass | 7.1 s |
| 228 | 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | 8.5 s |
| 229 | contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce0` | pass | 0.0 s |
| 230 | 1 | `HostDram/MimirHostDramView.PatternReadback/View1` | pass | 18 min 15 s |
| 231 | 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | 18 s |
| 232 | 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | pass | 33 s |
| 233 | contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 5.9 s |
| 234 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | 8.5 s |
| 235 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_WriterReader` | pass | 17 s |
| 236 | 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | 13 s |
| 237 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | 12 s |
| 238 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_EightWriters` | pass | 44 s |
| 239 | 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | 15 s |
| 240 | 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` | pass | 2 min 18 s |
| 241 | 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | 16 s |
| 242 | 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | pass | 19 s |
| 243 | contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | 20 s |
| 244 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | 19 s |
| 245 | 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | pass | 16 s |
| 246 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.3 s |
| 247 | 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce0` | pass | 13 s |
| 248 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg2` | pass | 58 s |
| 249 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | pass | 5.6 s |
| 250 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg0` | pass | 50 s |
| 251 | 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | pass | 1.0 s |
| 252 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_WriterReader` | pass | 13 s |
| 253 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | pass | 1 min 13 s |
| 254 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| 255 | 2b | `MimirFwLoad.AllCcesIndependent` | pass | 51 s |
| 256 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | 6.0 s |
| 257 | 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | pass | 13 s |
| 258 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.3 s |
| 259 | 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce1` | pass | 14 s |
| 260 | 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce0` | pass | 14 s |
| 261 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | 11 s |
| 262 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_InvalidateOnly` | pass | 15 s |
| 263 | 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | 12 s |
| 264 | 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | 46 s |
| 265 | 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce1` | pass | 1 min 20 s |
| 266 | 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | pass | 56 s |
| 267 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce1` | pass | 8.7 s |
| 268 | 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | 12 s |
| 269 | 74 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | 15 s |
| 270 | none | `MimirPrefetcher.SupportPublicStartRejectsCceSenders` | pass | 4.4 s |
| 271 | 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View1` | pass | 1.0 s |
| 272 | 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | 5 min 47 s |
| 273 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_SnoopOffInvalidate` | pass | 9.8 s |
| 274 | 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce1` | pass | 46 s |
| 275 | 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | 13 s |
| 276 | 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | 45 s |
| 277 | 1 | `MimirHostDram.HostSideRejections` | pass | 0.5 s |
| 278 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | pass | 14 s |
| 279 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | 7.8 s |
| 280 | 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | pass | 11 s |
| 281 | 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce0` | pass | 1 min 33 s |
| 282 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | 6.6 s |
| 283 | 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | 5.8 s |
| 284 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_InvalidateOnly` | pass | 16 s |
| 285 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce0` | pass | 26 s |
| 286 | contract | `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster` | pass | 0.0 s |
| 287 | 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | pass | 11 s |
| 288 | 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | 12 s |
| 289 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | 13 s |
| 290 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| 291 | 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | 6.7 s |
| 292 | 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce1` | pass | 6 min 21 s |
| 293 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | 11 s |
| 294 | contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce1` | pass | 0.0 s |
| 295 | contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition0` | pass | 5.3 s |
| 296 | 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | 6.3 s |
| 297 | 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | 17 s |
| 298 | 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | 8.4 s |
| 299 | 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | 9.3 s |
| 300 | 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce1` | pass | 13 s |
| 301 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.3 s |
| 302 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | 0.2 s |
| 303 | 73 | `DmSuitePort/MimirDmMeshBufferDram.WriteRead/mimir_1x1` | pass | 6.8 s |
| 304 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | 5.4 s |
| 305 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | 0.2 s |
| 306 | 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | 15 s |
| 307 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| 308 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | 0.0 s |
| 309 | 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | 16 s |
| 310 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg4` | pass | 58 s |
| 311 | 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce1` | pass | 26 s |
| 312 | contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | 5.8 s |
| 313 | 2a | `MimirFwPreflight.FirmwareLoadPreflight` | pass | 21 s |
| 314 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | 0.0 s |
| 315 | 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce1` | pass | 32 s |
| 316 | 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | pass | 19 s |
| 317 | 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce1` | pass | 3 min 0 s |
| 318 | 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce1` | pass | 15 s |
| 319 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce1` | pass | 16 s |
| 320 | 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce0` | pass | 45 s |
| 321 | 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | 8.7 s |
| 322 | 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | 17 s |
| 323 | 1 | `HostDram/MimirHostDramView.PatternReadback/View0` | pass | 18 min 11 s |
| 324 | 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 0 kCacheWords Which is: 64 | 17 s |
| 325 | 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce1` | pass | 47 s |
| 326 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | 10 s |
| 327 | 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce1` | pass | 3 min 3 s |
| 328 | 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce0` | pass | 2 min 55 s |
| 329 | contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce0` | pass | 6.3 s |
| 74 | 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` | pass | 2 h 28 min |
| 330 | 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` | pass | 2 h 34 min |
| 331 | 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | fail: Failed Device open succeeded without loading CCE firmware ../tests/tt_metal/tt_metal/dram/test_mimir_fw_load.cpp:393: Failure Expected equality of these values: read_go_signal(cluster, kFwLoadChip, cce_index) | 23 s |

## Results on `mimir_1x1` in random order after the rebase onto `kstevens/enable_mimir`, 2026-12-14

Final: 331 of 331 cases: 264 pass, 40 fail, 27 skip.

**2026-12-15 — CCE atomics.** The Zalrsc guard in `cce_amo_ops.cpp` caused 29 compile failures (the kernel compile case and 14 tests on both CCEs). Since sfpi 8.5.0 the target has Zaamo but not Zalrsc. This says nothing about CCE hardware support. LR/SC and CAS last ran on 2026-12-07 and passed. Locked adds and acquire rounds do not cover CAS success, failure or no-write-on-mismatch; LR/SC failure counts, retry bounds or wrap; CAS retries and starvation; or CAS mixed with other AMOs in Storm and Soak. With the locked adds the 29 cases pass: see the rerun of 2026-12-15 below.

Run against `eb40d26c8ca` (`c6cf36b085e` before the rebase): the 2026-12-07 branch rebased onto `kstevens/enable_mimir` (`34573b80d7b`, `6de35409762` before that branch's rebase onto main) plus the include-path fixup, with UMD `d334b610c` (`sagarwal/dram-core-index` rebased onto `kstevens/grendel-emu-additions`), in the Debug build (`build_Debug`). Emulator `models/mimir`, each session after `bringup_mimir_1x1.py`: soc-c-24, soc-c-28. `TT_METAL_OPERATION_TIMEOUT_SECONDS=600`. Results, logs, the order and the runner are in `/localdev/sagarwal/mimir_random_2026-12-14/` (`results.tsv`, `logs/`, `plan.json`, `run.py`).

Changes from the run order:
- The 331 cases ran in the order the 2026-12-07 run used: seed 20261207, one case per process, with `SizeAlignmentMatrix/Cce0` moved to just before `SizeAlignmentMatrix/Cce1` as it ran on 2026-12-07. The Order column is the 2026-12-07 case number.
- A fresh session with bring-up started the run, and a planned one came before case 75 (`DirtyLineRace/Cce0_Cfg3`), where the 2026-12-07 run changed session.
- `MimirFwLoadNegative.SkipLoadNeverDone` (row 2c) was kept last: it leaves CCE1 failing firmware init until the emulator restarts.
- A failure that prints a kernel timeout code, a host deadline or MIM-601, a lost emulator connection, and a case past its time limit are each followed by an emulator restart with bring-up. The limits are the 2026-12-07 ones. Restarts other than the two planned ones so far: 0.
- After a `DirtyLineRace` failure the session is kept when `SnoopConfig` on both CCEs and the `OwnTl1` and `SiblingTl1` iDMA copies pass in it. Checks so far: 4, 4 passed.
- The rows marked 2x only did not run. The 2x-only cases inside rows that run on all descriptors ran and skip.
- Kernels were built from a frozen copy of `test_kernels/cce`, `dataflow` and `misc`.

Results that differ from 2026-12-07: `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` (pass, 2026-12-07: fail); `CceAtomics/MimirAtomicLocal.Distributed/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Soak/Cce0` (fail, 2026-12-07: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Wrap/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Wrap/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Distributed/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` (fail, 2026-12-07: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` (pass, 2026-12-07: fail); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` (fail, 2026-12-07: pass); `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` (pass, 2026-12-07: fail); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` (fail, 2026-12-07: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` (fail, 2026-12-07: pass); `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Storm/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` (fail, 2026-12-07: pass); `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` (pass, 2026-12-07: fail); `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Soak/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Ordering/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Storm/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` (fail, 2026-12-07: pass); `CceAtomics/MimirAtomicLocal.Ordering/Cce0` (fail, 2026-12-07: pass); `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` (pass, 2026-12-07: fail).

| Order | Row | Test | Result | 2026-12-07 | Time |
|---|---|---|---|---|---|
| 1 | 1 | `MimirHostTl1.BoundaryAndIsolation` | pass | pass | 0.9 s |
| 2 | 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce1` | pass | pass | 46 s |
| 3 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg5` | pass | fail | 1 min 21 s |
| 4 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition1` | pass | pass | 15 s |
| 5 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | skip | 0.0 s |
| 6 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce1` | pass | pass | 13 s |
| 7 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_InvalidateOnly` | pass | pass | 11 s |
| 8 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | pass | pass | 40 s |
| 9 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | skip | 0.0 s |
| 10 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg2` | pass | pass | 1 min 52 s |
| 11 | 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce0` | pass | pass | 3 min 53 s |
| 12 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_WriterReader` | pass | pass | 28 s |
| 13 | 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | pass | 22 s |
| 14 | 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 7.1 s |
| 15 | 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce0` | pass | pass | 23 s |
| 16 | 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.5 s |
| 17 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce0` | pass | pass | 42 s |
| 18 | 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce1` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 1664 0u Which is: 0 | fail | 1 min 23 s |
| 19 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg6` | pass | pass | 1 min 0 s |
| 20 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition0` | pass | pass | 7.8 s |
| 21 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_EightWriters` | pass | pass | 41 s |
| 22 | 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 9.3 s |
| 23 | 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | pass | 8.8 s |
| 24 | 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce1` | pass | pass | 1 min 17 s |
| 25 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg4` | pass | pass | 1 min 2 s |
| 26 | 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | pass | 11 s |
| 27 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | skip | 0.0 s |
| 28 | 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | pass | 6.8 s |
| 29 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg7` | fail: Failed DirtyLineRace on CCE0 cfg7_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 233 data 0, pending high water 1, pr | pass | 33 s |
| 30 | contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce0` | pass | pass | 7.8 s |
| 31 | 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | pass | 8.9 s |
| 32 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_idma_copy` | pass | pass | 5.2 s |
| 33 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_WriterReader` | pass | pass | 14 s |
| 34 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushFull` | pass | pass | 9.9 s |
| 35 | 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce1` | pass | pass | 2 min 15 s |
| 36 | 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce0` | pass | pass | 2 min 48 s |
| 37 | 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 10 s |
| 38 | 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 8.6 s |
| 39 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_DstOnly` | pass | pass | 6.6 s |
| 40 | 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_FullImage` | pass | pass | 7.1 s |
| 41 | 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce0` | pass | pass | 2 min 5 s |
| 42 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_cache_ops` | pass | pass | 6.5 s |
| 43 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | skip | 0.0 s |
| 44 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce1Partition1` | pass | pass | 10 s |
| 45 | 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | pass | 16 s |
| 46 | 1 | `MimirHostDram.ReconnectPersists` | pass | pass | 3.4 s |
| 47 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce1` | pass | pass | 41 s |
| 48 | 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce1` | pass | pass | 8 min 26 s |
| 49 | 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce1` | pass | pass | 2 min 35 s |
| 50 | 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 20 s |
| 51 | 108 | `CceCache/MimirCacheStress.PerfSweep/Cce0` | pass | pass | 2 min 43 s |
| 52 | 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | pass | 6.0 s |
| 53 | contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce1` | pass | pass | 9.7 s |
| 54 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce0` | pass | pass | 8.7 s |
| 55 | 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce0` | pass | pass | 30 s |
| 56 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_InvalidateOnly` | pass | pass | 22 s |
| 57 | 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce1` | pass | pass | 1 min 5 s |
| 58 | 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce1` | pass | pass | 7.2 s |
| 59 | 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce0` | pass | pass | 6.4 s |
| 60 | 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 30 s |
| 61 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOffInvalidate` | pass | pass | 14 s |
| 62 | 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.5 s |
| 63 | 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr` | pass | pass | 16 s |
| 64 | 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 7.4 s |
| 65 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | skip | 0.0 s |
| 66 | 2b | `MimirFwLoad.ImageManifest` | pass | pass | 12 s |
| 67 | contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition1` | pass | pass | 16 s |
| 68 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_WriterReader` | pass | pass | 15 s |
| 69 | contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce1` | pass | pass | 5.3 s |
| 70 | 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce0` | fail: Expected equality of these values: warm Which is: { 30408704, 30408720, 30408736, 30408752, 30408768, 30408784, 30408800, 30408816 } sentinel_values(abi::kOldBase) Which is: { 47872, 47873, 47874, 47875, 47876, 47877, 47878, 47879 } | fail | 9.3 s |
| 71 | 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.4 s |
| 72 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce0_WriterReader` | pass | pass | 16 s |
| 73 | 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.5 s |
| 75 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg3` | pass | fail | 1 min 3 s |
| 76 | contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | skip | 5.3 s |
| 77 | 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce0` | pass | pass | 23 min 24 s |
| 78 | 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce1` | pass | pass | 16 s |
| 79 | 109 | `CceCache/MimirCacheStress.PreloadChurn/Cce0` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 1696 0u Which is: 0 | fail | 1 min 24 s |
| 80 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalIdma_SnoopOffInvalidate` | pass | pass | 18 s |
| 81 | 108 | `CceCache/MimirCacheStress.PerfSweep/Cce1` | pass | pass | 2 min 10 s |
| 82 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce1` | pass | pass | 29 s |
| 83 | 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce0` | pass | pass | 8.7 s |
| 84 | 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | pass | 11 s |
| 85 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLineLocalGddr` | pass | pass | 11 s |
| 86 | 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegalTooManyRuntimeArgs/Cce0` | pass | pass | 6.8 s |
| 87 | 78 | `DmSuitePort/MimirDmAddrgen.Pattern/Im2Col_Dilation1` | pass | pass | 7.0 s |
| 88 | contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce1` | skip: Configured descriptor does not expose a remote Mimir CCE. | skip | 4.7 s |
| 89 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg7` | fail: Failed DirtyLineRace on CCE1 cfg7_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 235 data 0, pending high water 1, pr | pass | 35 s |
| 90 | 1 | `MimirHostTl1.Tl1MapLayout` | pass | pass | 0.2 s |
| 91 | 2b | `FirmwareLoad/MimirFwLaunch.NoOpLaunchCompletes/Cce1` | pass | pass | 5.0 s |
| 92 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | skip | 0.0 s |
| 93 | 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | pass | 15 s |
| 94 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_SnoopOffInvalidate` | pass | pass | 8.5 s |
| 95 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushRange` | pass | pass | 8.9 s |
| 96 | 128 | `CceAtomics/MimirAtomicIdmaAccum.BackToBack/Cce0` | pass | pass | 27 s |
| 97 | 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce1` | pass | pass | 3 min 12 s |
| 98 | 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce1` | pass | pass | 13 s |
| 99 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.4 s |
| 100 | 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.2 s |
| 101 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_Both` | pass | pass | 5.3 s |
| 102 | 3 | `KernelLoad/MimirKernelLoad.MinimalKernelExecutes/Cce0` | pass | pass | 6.6 s |
| 103 | contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce1` | pass | pass | 5.9 s |
| 104 | 1 | `MimirHostTl1.HostSideRejections` | pass | pass | 0.2 s |
| 105 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteGddr` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | skip | 0.0 s |
| 106 | 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce0` | pass | pass | 6 min 38 s |
| 107 | 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | pass | 8.5 s |
| 108 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce0_EightWriters` | pass | pass | 37 s |
| 109 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce1` | pass | pass | 28 s |
| 110 | 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce1` | pass | fail | 15 s |
| 111 | 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce0` | pass | pass | 16 s |
| 112 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentWriteAfterRead/Cce0` | pass | pass | 24 s |
| 113 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | skip | 0.0 s |
| 114 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce1` | pass | pass | 32 s |
| 115 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce0` | pass | pass | 20 s |
| 116 | 75 | `DmSuitePort/MimirDmCache.Op/L1FlushFull` | pass | pass | 8.6 s |
| 117 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_consumer` | pass | pass | 5.2 s |
| 118 | 118 | `IdmaTransactionId/MimirTridIdma.Saturate/Cce1` | pass | pass | 2 min 26 s |
| 119 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | skip | 0.0 s |
| 120 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition1` | pass | pass | 11 s |
| 121 | 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | pass | 6.4 s |
| 122 | contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition1` | pass | pass | 4.4 s |
| 123 | contract | `MimirEmu/AllocatedDramBufferHostLoopback.RoundTrip/Partition0` | pass | pass | 4.5 s |
| 124 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_SnoopOffInvalidate` | pass | pass | 16 s |
| 125 | 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | pass | 9.1 s |
| 126 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition0` | skip: Configured descriptor does not expose CCE 1 partition 0 as a remote partition. | skip | 0.0 s |
| 127 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_DstOnly` | pass | pass | 5.3 s |
| 128 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg1` | fail: Failed DirtyLineRace on CCE1 cfg1_Neighbour_Evict: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 266 data 0, pending high water 1, prob | pass | 26 s |
| 129 | 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | pass | 6.0 s |
| 130 | 3a | `DmSuitePort/MimirDmIdma.Copy/OwnTl1` | pass | pass | 9.1 s |
| 131 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsDisjoint/Cce1` | pass | pass | 37 s |
| 132 | 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | pass | 19 s |
| 133 | 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 8.4 s |
| 134 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire` | fail: Expected equality of these values: warm Which is: { 47872, 47873, 47874, 47875, 1778409472, 30408784, 47878, 942669936 } old_values Which is: { 47872, 47873, 47874, 47875, 47876, 47877, 47878, 47879 } | fail | 9.8 s |
| 135 | 128 | `CceAtomics/MimirAtomicIdmaAccum.AllHartsShared/Cce0` | pass | pass | 49 s |
| 136 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DLocalGddr` | pass | pass | 13 s |
| 137 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce0_EightWriters` | pass | pass | 44 s |
| 138 | 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | pass | 4.6 s |
| 139 | 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce0` | pass | pass | 58 s |
| 140 | 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | pass | 11 s |
| 141 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | skip | 0.0 s |
| 142 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg3` | fail: Failed DirtyLineRace on CCE1 cfg3_Neighbour_Evict: the hart's budget ran out before it read the external words, so the iDMA may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1 (kernel code acked flags [vc_space true acked true landed false], 1 commands issued, last poll ack done, cycles vc_space 40 ack 268 data 0, pending high water 1, prob | pass | 30 s |
| 143 | 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | pass | 8.6 s |
| 144 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached1B` | pass | pass | 47 s |
| 145 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg6` | pass | pass | 57 s |
| 146 | 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce1` | pass | pass | 12 s |
| 147 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | fail: Expected: program.impl().compile(device, true) doesn't throw an exception. Actual: it throws std::runtime_error with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: | pass | 4.9 s |
| 148 | 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | pass | 4.2 s |
| 149 | 104 | `CceCache/MimirCacheCoherence.CrossCceSnoopOn/Cce0` | pass | pass | 11 s |
| 150 | 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.8 s |
| 151 | 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | pass | 6.6 s |
| 152 | 73 | `DmSuitePort/MimirDmMeshBufferDram.InterleavedPlacement/mimir_1x1` | pass | pass | 12 s |
| 153 | 72 | `DmSuitePort/MimirDmRuntimeArgs.IllegallyModifyRuntimeArgs/Cce0` | pass | pass | 5.1 s |
| 154 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition1` | pass | pass | 13 s |
| 155 | 3b | `LocalDram/MimirLocalDram.RepeatedAndOverlappingPerHart/Cce1` | pass | pass | 25 min 9 s |
| 156 | 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce1` | pass | pass | 22 s |
| 157 | contract | `MimirEmu/HartZeroRunsDramKernel.WritesMagic/Cce0` | pass | pass | 10 s |
| 158 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition1` | pass | pass | 22 s |
| 159 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/FlushOnRelease` | pass | pass | 6.8 s |
| 160 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg5` | pass | pass | 53 s |
| 161 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_InvalidateOnly` | pass | pass | 13 s |
| 162 | 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | pass | 8.9 s |
| 163 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_Both` | pass | pass | 5.3 s |
| 164 | 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.9 s |
| 165 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce1Partition0` | pass | pass | 10 s |
| 166 | 93 | `CceCache/MimirCacheScopedLock.MultiConsumer/Cce0` | pass | pass | 13 s |
| 167 | 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.0 s |
| 168 | 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | pass | 15 s |
| 169 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | skip: Configured descriptor does not expose CCE 0 partition 1 as a remote partition. | skip | 0.0 s |
| 170 | contract | `MimirEmu.RuntimeFirmwareInitializesThroughPublicDeviceApi` | pass | pass | 4.8 s |
| 171 | 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | pass | 12 s |
| 172 | 75 | `DmSuitePort/MimirDmCache.Op/InvalidateFreshRead` | fail: Expected equality of these values: status[abi::kStatusStaleBefore] Which is: 32 kCacheWords Which is: 64 | fail | 9.5 s |
| 173 | 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce0` | pass | pass | 1 min 32 s |
| 174 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/Uncached8B` | pass | pass | 47 s |
| 175 | 28 | `MimirPrefetcher.PipeSmokeResize` | pass | pass | 6.4 s |
| 176 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedFastFlush` | fail: Expected equality of these values: read_cce_tl1(device, kCce, data_offset + num_bytes, kGuardBytes) Which is: { 3389521922, 3389521923, 3389521924, 3389521925, 3389521926, 3389521927, 3389521928, 3389521929, 3389521930, 3389521931, 3389521932, 3389521933, 3389521934, 3389521935, 1778487310, 1778487311 } make_guard(tag) Which is: { 1778487296, 1778487297, 1778487298, 1778487299, 1778487300, 1778487 | fail | 46 s |
| 177 | 114 | `IdmaTransactionId/MimirTridIdma.DuplicateId/Cce0` | pass | pass | 28 s |
| 178 | 3 | `KernelLoad/MimirKernelLoad.EachHartAlone/Cce1` | pass | pass | 12 s |
| 179 | 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_SiblingSpa_SnoopOn` | pass | pass | 23 s |
| 180 | 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_scoped_lock_producer` | pass | pass | 5.2 s |
| 181 | 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce0` | pass | pass | 16 s |
| 182 | 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce1To0` | pass | pass | 13 s |
| 183 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg1` | pass | fail | 50 s |
| 184 | 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | pass | 8.0 s |
| 185 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_EightWriters` | pass | pass | 34 s |
| 186 | 114 | `IdmaTransactionId/MimirTridIdma.BarrierThenDependentReadAfterWrite/Cce0` | pass | pass | 22 s |
| 187 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce0_Cfg0` | pass | pass | 52 s |
| 188 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.2 s |
| 189 | 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | pass | 14 s |
| 190 | 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce1` | pass | pass | 49 s |
| 191 | contract | `MimirEmu/CopiesEveryMimirBlock.RoundTrip/Cce0` | pass | pass | 5.8 s |
| 192 | 93 | `CceCache/MimirCacheScopedLock.RingWrap/Cce0` | pass | pass | 7.8 s |
| 193 | 3a | `DmSuitePort/MimirDmIdma.Copy/LocalGddr1` | pass | pass | 15 s |
| 194 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1DSubLine` | pass | pass | 9.7 s |
| 195 | 121 | `IdmaTransactionId/MimirTridIdma.Soak/Cce1` | pass | pass | 2 min 12 s |
| 196 | 92 | `CceCache/MimirCacheSharedL2.SameLineSameOffset/Cce1_EightWriters` | pass | pass | 42 s |
| 197 | 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce1` | pass | pass | 11 s |
| 198 | 35 | `MimirPrefetcher.LifecycleStartStop` | pass | pass | 6.6 s |
| 199 | 83 | `CceCache/MimirCacheProbe.SnoopConfig/Cce1` | pass | pass | 9.5 s |
| 200 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOffInvalidate` | pass | pass | 15 s |
| 201 | 73 | `DmSuitePort/MimirDmMeshBufferDram.MultipleWriteReadRounds/mimir_1x1` | pass | pass | 33 s |
| 202 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition0` | pass | pass | 6.3 s |
| 203 | 2b | `MimirFwLoad.LoadAndReachInitDone` | pass | pass | 24 s |
| 204 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_SnoopOffInvalidate` | pass | pass | 18 s |
| 205 | 128 | `CceAtomics/MimirAtomicIdmaAccum.SingleHart/Cce0` | pass | pass | 10 s |
| 206 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided1D_SrcOnly` | pass | pass | 6.8 s |
| 207 | 75 | `DmSuitePort/MimirDmCache.Op/HartToHartCoherent` | pass | pass | 15 s |
| 208 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | skip | 0.0 s |
| 209 | 3 | `LocalTl1/MimirLocalTl1.SameMimirCopy/Cce0To1` | pass | pass | 15 s |
| 210 | 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce1` | pass | pass | 16 s |
| 211 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_DstOnly` | pass | pass | 6.3 s |
| 212 | 102 | `CceCache/MimirCacheScopedLock.NonSnoopingProducer/Cce1` | pass | pass | 8.4 s |
| 213 | 99 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalIdma_InvalidateOnly` | pass | pass | 19 s |
| 214 | 98 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_SnoopOn` | pass | pass | 14 s |
| 215 | 115 | `IdmaTransactionId/MimirTridIdma.UniqueIdsLocalGddr/Cce1` | pass | pass | 1 min 0 s |
| 216 | contract | `MimirEmuSameMimirDirect/AllHartsIdmaWriteGddr.WritesMagic/Cce0Partition0` | pass | pass | 8.5 s |
| 217 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_SnoopOffInvalidate` | pass | pass | 18 s |
| 218 | 107 | `CceCache/MimirCacheStress.ReuseThrash/Cce0` | pass | pass | 3 min 43 s |
| 219 | 120 | `IdmaTransactionId/MimirTridIdma.Fairness/Cce0` | pass | pass | 51 s |
| 220 | 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc2 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.0 s |
| 221 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | pass | pass | 14 s |
| 222 | 126 | `CceAtomics/MimirAccumProbe.FmtOpMatrix/Cce0` | pass | pass | 2 min 14 s |
| 223 | 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateLine` | pass | pass | 9.8 s |
| 224 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushFull/Cce1` | pass | pass | 10 s |
| 225 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | pass | pass | 6.5 s |
| 226 | 74 | `DmSuitePort/MimirDmIdma.Copy/SiblingTl1` | pass | pass | 15 s |
| 227 | contract | `MimirEmu/AllHartsRunDramKernel.WritesMagic/Cce1` | pass | pass | 8.1 s |
| 228 | 75 | `DmSuitePort/MimirDmCache.Op/NoFlushNotVisible` | pass | pass | 11 s |
| 229 | contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce0` | pass | pass | 0.0 s |
| 230 | 1 | `HostDram/MimirHostDramView.PatternReadback/View1` | pass | pass | 22 min 40 s |
| 231 | 75 | `DmSuitePort/MimirDmCache.Op/L1InvalidateFull` | pass | pass | 8.2 s |
| 232 | 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.4 s |
| 233 | contract | `MimirEmu/WritesCrossMimirCceSram.WritesMagic/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | skip | 4.2 s |
| 234 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Strided2D_SrcOnly` | pass | pass | 4.9 s |
| 235 | 92 | `CceCache/MimirCacheSharedL2.AdjacentLine/Cce1_WriterReader` | pass | pass | 13 s |
| 236 | 3 | `MimirKernelLoad.SameBinaryAllCcesUnicast` | pass | pass | 9.1 s |
| 237 | 74 | `DmSuitePort/MimirDmIdma.Copy/Strided1D` | pass | pass | 8.0 s |
| 238 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_EightWriters` | pass | pass | 36 s |
| 239 | 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | pass | 15 s |
| 240 | 110 | `CceAtomics/MimirAtomicLocal.LrScCas/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.1 s |
| 241 | 91 | `CceCache/MimirCacheOps.DirtyEvictionPartialLine/Cce0` | pass | pass | 14 s |
| 242 | 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc1 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.9 s |
| 243 | contract | `MimirEmu.AllCcesCopyLocalMimirBlock` | pass | pass | 18 s |
| 244 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_LocalGddrIdma_InvalidateOnly` | pass | pass | 15 s |
| 245 | 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 4.5 s |
| 246 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1KernelVerified` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | skip | 0.0 s |
| 247 | 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce0` | pass | pass | 11 s |
| 248 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg2` | pass | pass | 51 s |
| 249 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition1` | pass | pass | 5.5 s |
| 250 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg0` | pass | pass | 1 min 2 s |
| 251 | 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View0` | pass | pass | 0.8 s |
| 252 | 92 | `CceCache/MimirCacheSharedL2.SameLineDiffOffset/Cce1_WriterReader` | pass | pass | 12 s |
| 253 | 76 | `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` | pass | pass | 48 s |
| 254 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | skip | 0.0 s |
| 255 | 2b | `MimirFwLoad.AllCcesIndependent` | pass | pass | 48 s |
| 256 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_Both` | pass | pass | 6.4 s |
| 257 | 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc0 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.4 s |
| 258 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | skip | 0.0 s |
| 259 | 129 | `CceAtomics/MimirAtomicIdmaAccum.MaxOutstanding/Cce1` | pass | pass | 12 s |
| 260 | 117 | `IdmaTransactionId/MimirTridIdma.MixedTargets/Cce0` | pass | pass | 12 s |
| 261 | 75 | `DmSuitePort/MimirDmCache.Op/L2FlushLine` | pass | pass | 9.0 s |
| 262 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_SiblingSpa_InvalidateOnly` | pass | pass | 14 s |
| 263 | 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | pass | 9.1 s |
| 264 | 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce0` | pass | pass | 38 s |
| 265 | 125 | `IdmaTransactionId/MimirTridReset.NoStaleIdAfterReinit/Cce1` | pass | pass | 1 min 22 s |
| 266 | 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc7 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 5.9 s |
| 267 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce1` | pass | pass | 8.3 s |
| 268 | 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | pass | 11 s |
| 269 | 74 | `DmSuitePort/MimirDmIdma.Copy/MaxPacket` | pass | pass | 15 s |
| 270 | none | `MimirPrefetcher.SupportPublicStartRejectsCceSenders` | pass | pass | 4.2 s |
| 271 | 1 | `HostDram/MimirHostDramView.BoundaryAndAlias/View1` | pass | pass | 0.7 s |
| 272 | 3b | `LocalDram/MimirLocalDram.LoopbackChecksIntermediate/Cce0` | pass | pass | 6 min 34 s |
| 273 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_Host_SnoopOffInvalidate` | pass | pass | 9.9 s |
| 274 | 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce1` | pass | pass | 38 s |
| 275 | 79 | `DmSuitePort/MimirDmDramUnary.ReaderWriterHandshake/Cce0` | pass | pass | 10 s |
| 276 | 95 | `CceCache/MimirCacheOps.FlushFenceOrdering/Cce0` | pass | pass | 39 s |
| 277 | 1 | `MimirHostDram.HostSideRejections` | pass | pass | 0.2 s |
| 278 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrLargerThanAlignment.RoundTrip/Cce1Partition0` | pass | pass | 12 s |
| 279 | 80 | `DmSuitePort/MimirDmScopedLockClm.CacheOps/LockedRangeOnly` | pass | pass | 7.0 s |
| 280 | 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc1 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 4.8 s |
| 281 | 119 | `IdmaTransactionId/MimirTridIdma.MultiHart/Cce0` | pass | pass | 1 min 28 s |
| 282 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | pass | pass | 5.3 s |
| 283 | 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | pass | 5.7 s |
| 284 | 100 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_LocalGddrIdma_InvalidateOnly` | pass | pass | 15 s |
| 285 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsSiblingTl1/Cce0` | pass | pass | 26 s |
| 286 | contract | `MimirEmu.CceSramChannelsDoNotAliasThroughMetalCluster` | pass | pass | 0.0 s |
| 287 | 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc1 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 4.8 s |
| 288 | 3 | `KernelLoad/MimirKernelLoad.ArgsReplaceStale/Cce0` | pass | pass | 9.0 s |
| 289 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_Host_InvalidateOnly` | pass | pass | 8.6 s |
| 290 | contract | `MimirEmuCrossMimirNoc/CopiesGddrLargerThanAlignment.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | skip | 0.0 s |
| 291 | 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | pass | 4.1 s |
| 292 | 1 | `HostTl1/MimirHostTl1Cce.PerCceVisibility/Cce1` | pass | pass | 6 min 20 s |
| 293 | contract | `MimirEmuSameMimirDirect/IdmaCopiesGddrWithRuntimeArgs.RoundTrip/Cce0Partition0` | pass | pass | 10 s |
| 294 | contract | `MimirEmu/CceSramRoundTripThroughMetalCluster.RoundTrip/Cce1` | pass | pass | 0.0 s |
| 295 | contract | `MimirEmu/DramChannelsDoNotAliasThroughPublicDeviceApi.RoundTrip/Partition0` | pass | pass | 4.1 s |
| 296 | 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | pass | 5.1 s |
| 297 | 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | pass | 16 s |
| 298 | 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateLine` | pass | pass | 8.0 s |
| 299 | 75 | `DmSuitePort/MimirDmCache.Op/L1FlushLine` | pass | pass | 8.8 s |
| 300 | 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce1` | pass | pass | 12 s |
| 301 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce1_RemoteCce_InvalidateOnly` | skip: Descriptor exposes 1 Mimir; the case needs two. | skip | 0.0 s |
| 302 | 74 | `DmSuitePort/MimirDmIdma.Copy/RemoteTl1` | skip: Remote iDMA cases need a 2x descriptor (two Mimirs). | skip | 0.0 s |
| 303 | 73 | `DmSuitePort/MimirDmMeshBufferDram.WriteRead/mimir_1x1` | pass | pass | 7.0 s |
| 304 | 77 | `DmSuitePort/MimirDmAddrgen.Pattern/Face_SrcOnly` | pass | pass | 5.3 s |
| 305 | 97 | `CceCache/MimirCacheWriterProbe.ExternalWriters/Cce0_RemoteCce_SnoopOffInvalidate` | skip: Descriptor exposes 1 Mimir; the case needs two. | skip | 0.0 s |
| 306 | 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | pass | 14 s |
| 307 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | skip | 0.0 s |
| 308 | contract | `MimirEmuCrossMimirNoc/CopiesGddrWithCompileTimeArgs.RoundTrip/Cce1Partition1` | skip: Configured descriptor does not expose CCE 1 partition 1 as a remote partition. | skip | 0.0 s |
| 309 | 3 | `KernelLoad/MimirKernelLoad.FirmwareKeepsRunningAcrossReopen/Cce0` | pass | pass | 12 s |
| 310 | 106 | `CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce1_Cfg4` | pass | pass | 53 s |
| 311 | 103 | `CceCache/MimirCacheCoherence.CrossCce/Cce1` | pass | pass | 23 s |
| 312 | contract | `MimirEmu/PrefetchesLocalGddrToRemoteCceSram.RoundTrip/Cce0` | skip: Configured descriptor does not expose a remote Mimir CCE. | skip | 4.4 s |
| 313 | 2a | `MimirFwPreflight.FirmwareLoadPreflight` | pass | pass | 17 s |
| 314 | contract | `MimirEmuCrossMimirNoc/AllHartsWriteGddr.WritesMagic/Cce0Partition0` | skip: Configured descriptor does not expose CCE 0 partition 0 as a remote partition. | skip | 0.0 s |
| 315 | 116 | `IdmaTransactionId/MimirTridIdma.NominalDepth/Cce1` | pass | pass | 28 s |
| 316 | 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | fail: C++ exception with description "TT_THROW @ ../tt_metal/impl/program/program.cpp:457: tt::exception info: Failed to generate binaries for cce_amo_ops TT_THROW @ ../tt_metal/jit_build/build.cpp:148: tt::exception info: drisc1 build failed. Log: In file included from ../kernel_includes.hpp:6, | pass | 6.2 s |
| 317 | 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce1` | pass | pass | 2 min 54 s |
| 318 | 96 | `CceCache/MimirCacheOps.FullInvalidate/Cce1` | pass | pass | 15 s |
| 319 | 114 | `IdmaTransactionId/MimirTridIdma.UniqueIdsOwnTl1/Cce1` | pass | pass | 16 s |
| 320 | 114 | `IdmaTransactionId/MimirTridIdma.ReuseWrap/Cce0` | pass | pass | 48 s |
| 321 | 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | pass | 9.8 s |
| 322 | 2d | `MimirFwReinit.ReloadsOnEveryOpen` | pass | pass | 19 s |
| 323 | 1 | `HostDram/MimirHostDramView.PatternReadback/View0` | pass | pass | 16 min 57 s |
| 324 | 75 | `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` | pass | fail | 10 s |
| 325 | 82 | `CceCache/MimirCacheProbe.EightHartLaunch/Cce1` | pass | pass | 40 s |
| 326 | 90 | `CceCache/MimirCacheOps.L1DcacheFlushLine/Cce0` | pass | pass | 9.2 s |
| 327 | 3b | `LocalDram/MimirLocalDram.CceWritesTl1ToDram/Cce1` | pass | pass | 2 min 47 s |
| 328 | 3b | `LocalDram/MimirLocalDram.CceReadsDramToTl1/Cce0` | pass | pass | 2 min 56 s |
| 329 | contract | `MimirEmu/CceSramRoundTripThroughUnitMesh.RoundTrip/Cce0` | pass | pass | 4.9 s |
| 74 | 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce0` | pass | pass | 2 h 32 min |
| 330 | 3b | `LocalDram/MimirLocalDram.SizeAlignmentMatrix/Cce1` | pass | pass | 2 h 49 min |
| 331 | 2c | `MimirFwLoadNegative.SkipLoadNeverDone` | fail: Failed Device open succeeded without loading CCE firmware ../tests/tt_metal/tt_metal/dram/test_mimir_fw_load.cpp:393: Failure Expected equality of these values: read_go_signal(cluster, kFwLoadChip, cce_index) | fail | 23 s |

## Rerun of the CCE atomics on `mimir_1x1` after the locked-add change, 2026-12-15

Final: 31 of 31 runs: 31 pass.

The 29 cases that failed at the Zalrsc guard on 2026-12-14, run again after the kernel stopped issuing LR/SC. `LrScCas` is now `LockedAdd`, and the LR/SC and CAS increments are locked adds; the 2026-12-15 note in the section above lists the coverage that went with them. `Soak` ran twice on each CCE, which makes 31 runs. Run against `06266a9c3f2` (`3bede1ca271` before the rebase) plus the locked-add change to `cce_amo_ops.cpp`, `cce_amo_ops_abi.h` and `test_mimir_atomics.cpp`, uncommitted then and committed afterwards as `dbe589ff3c4`, with UMD `d334b610c`, in the Debug build (`build_Debug`). Emulator `models/mimir` after `bringup_mimir_1x1.py`: one session on soc-zebu-03, no restarts. `TT_METAL_OPERATION_TIMEOUT_SECONDS=600`. One case per process with `--gtest_output=xml`, in the order of the table. Kernels were built from a frozen copy of `test_kernels/cce`, `dataflow` and `misc`. The compile case ran first with `TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1`, so its log holds the real compile and link commands. Every run passed on its first attempt and none skipped. Not rerun: the other 11 cases that failed on 2026-12-14, and the rows marked 2x only. Results, logs, XML and the runner are in `/localdev/sagarwal/mimir_atomics_2026-12-15/` (`results.tsv`, `logs/`, `xml/`, `plan.json`, `run.py`).

`Soak` takes its layout and hart count from the gtest seed. `--gtest_random_seed=1` gave 7 harts on disjoint words and `--gtest_random_seed=257` gave 3 harts on shared words. On 2026-12-07 each CCE ran once at the process seed, and both runs drew disjoint words.

`LockedAdd` on both CCEs, from the XML properties:
- Acquire rounds (8 harts, 64 rounds, one exchange per hart per round): every round had exactly one winner, with the plain-store release and with the `amoswap.w.rl` release.
- 8-hart lock adds (8 x 512 adds of 1 to one word): 0 lock breaches in all 8 legs. Between 4074 and 4088 of the 4096 returns were interleaved, so the harts overlapped. Acquire spins per leg on Cce0 and Cce1: `lock_w` 28646 and 28584, `lock_d` 22334 and 19055, `lock_amo_w` 18474 and 18460, `lock_amo_d` 17186 and 17195.
- Longest wait for one add: in each of the four 8-hart `lock_amo_*` legs two or three harts waited 2464 to 3067 spins for a single add, and the other harts at most 38. The `lock_w` and `lock_d` legs peaked at 21 to 45 spins. `Wrap` shows the same split in its 8-hart `lock_amo_*` legs (64 adds per hart): two or three harts at 251 to 384 spins, the others at most 36. The cause is not investigated.
- The slowest hart took 1011913 cycles of the 16777216-cycle budget (`kLongBudgetCycles`).
- 1-hart legs: 0 spins and 0 breaches.

The all-AMO lock add in the other tests counted 0 lock breaches. Acquire spins: `TwoHartAmo` 3 on each CCE; `Wrap` 8-hart lock legs 2235 to 2347; `Storm` shared layout 69 and 68; `Soak` shared layout 3 and 1.

Can-fail check, not counted above and not committed: `LockedAdd/Cce0` ran once more from a kernel copy in which every lock exchange counts as a grant (the swap still executes; its return is masked to 0). It failed in 2 min 57 s with 11 gtest failures:
- Both acquire-round legs: "round 0 had 8 winners, expected 1". Every hart won all 64 rounds.
- `lock_w_harts8` counted 264 lock breaches, `lock_d_harts8` 8 and `lock_amo_d_harts8` 11. Each also failed its return sum and its totals.
- `lock_amo_w_harts8` passed with 0 breaches and a correct total, although all 8 harts ran the body without the lock (0 spins, 4088 interleaved returns).
- The 1-hart legs passed, as they must.

So the acquire round is the deterministic detector of a broken grant, and the 8-hart lock adds detect it only when another hart's write lands between a hart's read and its write. `TwoHartAmo`, `Wrap`, `Storm` and `Soak` use the all-AMO lock add, the variant with the leg that passed here, so their passes add little evidence that the lock holds. Not run: the same check on Cce1, and a kernel with the release removed.

| Row | Test | Result | 2026-12-14 | 2026-12-07 | Time |
|---|---|---|---|---|---|
| 81 | `CceKernelCompile/MimirCceTestKernelCompile.Kernel/cce_amo_ops` | pass | fail | pass | 9.3 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce0` | pass | fail | pass | 9.9 s |
| 84 | `CceAtomics/MimirAtomicProbe.TwoHartAmo/Cce1` | pass | fail | pass | 9.7 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce0` | pass | fail | pass | 8.2 s |
| 110 | `CceAtomics/MimirAtomicLocal.OpMatrix/Cce1` | pass | fail | pass | 8.5 s |
| 110 | `CceAtomics/MimirAtomicLocal.LockedAdd/Cce0` | pass | fail (as `LrScCas`) | pass (as `LrScCas`) | 2 min 40 s |
| 110 | `CceAtomics/MimirAtomicLocal.LockedAdd/Cce1` | pass | fail (as `LrScCas`) | pass (as `LrScCas`) | 2 min 46 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce0` | pass | fail | pass | 1 min 43 s |
| 110 | `CceAtomics/MimirAtomicLocal.Wrap/Cce1` | pass | fail | pass | 1 min 48 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce0` | pass | fail | pass | 51 s |
| 110 | `CceAtomics/MimirAtomicLocal.Hotspot/Cce1` | pass | fail | pass | 48 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce0` | pass | fail | pass | 1 min 9 s |
| 110 | `CceAtomics/MimirAtomicLocal.Distributed/Cce1` | pass | fail | pass | 1 min 7 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce0` | pass | fail | pass | 15 s |
| 110 | `CceAtomics/MimirAtomicLocal.Ordering/Cce1` | pass | fail | pass | 15 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce0` | pass | fail | pass | 24 s |
| 110 | `CceAtomics/MimirAtomicLocal.CleanDirtyLine/Cce1` | pass | fail | pass | 24 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce0` | pass | fail | pass | 14 s |
| 112 | `CceAtomics/MimirAtomicLocal.CleanDirtyLineSnoopedWrite/Cce1` | pass | fail | pass | 12 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce0` | pass | fail | pass | 55 s |
| 110 | `CceAtomics/MimirAtomicLocal.Storm/Cce1` | pass | fail | pass | 57 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce0` | pass | fail | pass | 25 s |
| 110 | `CceAtomics/MimirAtomicLocal.NeighbourWriteRace/Cce1` | pass | fail | pass | 26 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce0` | pass | fail | pass | 9.6 s |
| 111 | `CceAtomics/MimirAtomicItnControl.SiblingWriteThenAmo/Cce1` | pass | fail | pass | 10 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce0` | pass | fail | pass | 13 s |
| 128 | `CceAtomics/MimirAtomicIdmaAccum.SequentialAmoAccumulateAmo/Cce1` | pass | fail | pass | 14 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0`, `--gtest_random_seed=1` | pass: 7 harts on disjoint words | fail | pass | 29 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1`, `--gtest_random_seed=1` | pass: 7 harts on disjoint words | fail | pass | 29 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce0`, `--gtest_random_seed=257` | pass: 3 harts on shared words | fail | pass | 14 s |
| 110 | `CceAtomics/MimirAtomicLocal.Soak/Cce1`, `--gtest_random_seed=257` | pass: 3 harts on shared words | fail | pass | 17 s |

## Tensor Prefetcher on `mimir_1x1` after the rebase onto the rewritten `kstevens/enable_mimir`, 2026-12-15

Final: 36 of 36 pass.

`kstevens/enable_mimir` was itself rebased onto a newer main, and this branch was rebased onto its new tip `34573b80d7b`. Four commits conflicted in `tensor_prefetcher_manager.cpp` with two main changes: #69344 moved the MPFE port lookup into `metal_SocDescriptor::get_gddr_mpfe_port`, and #69274 added a check that rejects DRAM-padded MX tiles off the dispatch engine. These rows cover the CCE side of the resolution: the CCE sender backend, the kernel-region carve and the layout checks after `layout.streaming`. The Blackhole sender (`tensor_prefetcher_blackhole_sender.cpp`), which now calls `get_gddr_mpfe_port`, does not run on Mimir and was not tested.

The 36 rows marked "all" in the Tensor Prefetcher table, 17 to 68, in table order. Run against `4754cd9843c` with UMD `d334b610c`, in the Debug build (`build_Debug`). Emulator `models/mimir` after `bringup_mimir_1x1.py`: one session on soc-zebu-04, no restarts. `TT_METAL_OPERATION_TIMEOUT_SECONDS=600`. One case per process with `--gtest_output=xml`, from a snapshot cwd. Every case passed on its first attempt and none skipped. Not run: the 20 rows marked 2x only (22, 23, 29, 42, 43, 44, 45, 46, 47, 48, 50, 52, 55, 58, 60, 62, 62a, 69, 70, 71). Results, logs, XML and the runner are in `/localdev/sagarwal/mimir_prefetch_2026-12-15/` (`results.tsv`, `logs/`, `xml/`, `plan.json`, `run.py`).

| Row | Test | Result | 2026-12-14 | Time |
|---|---|---|---|---|
| 17 | `MimirPrefetcher.SupportPreconditionsHold` | pass | pass | 6.8 s |
| 18 | `MimirPrefetcher.SupportPreconditionsFailOnUninitializedSender` | pass | pass | 3.8 s |
| 19 | `MimirPrefetcher.SupportStartStopSucceeds` | pass | pass | 5.8 s |
| 19a | `MimirPrefetcher.SupportPublicStartRejectsCceSenders` | pass | pass | 4.0 s |
| 20 | `MimirPrefetcher.SupportPreconditionsHoldWhileReceiverRuns` | pass | pass | 5.2 s |
| 21 | `MimirPrefetcher.PipeLayoutLocalReceiver` | pass | pass | 4.5 s |
| 24 | `MimirPrefetcher.PipeLayoutRejectsConflictingReceivers` | pass | pass | 3.7 s |
| 25 | `MimirPrefetcher.PipeSmokeDiscardDrain` | pass | pass | 6.5 s |
| 26 | `MimirPrefetcher.PipeSmokeValidatorLocal` | pass | pass | 6.7 s |
| 27 | `MimirPrefetcher.PipeSmokeValidatorWrongSeed` | pass | pass | 5.8 s |
| 28 | `MimirPrefetcher.PipeSmokeResize` | pass | pass | 5.6 s |
| 30 | `MimirPrefetcher.PipeSmokeDrainUntilStopped` | pass | pass | 5.7 s |
| 31 | `MimirPrefetcher.PipeSmokeStallUntilReleased` | pass | pass | 8.3 s |
| 32 | `MimirPrefetcher.PipeSmokeDrainTimeout` | pass | pass | 8.6 s |
| 33 | `MimirPrefetcher.PipeSmokeReceiverWaitTimeout` | pass | pass | 7.6 s |
| 34 | `MimirPrefetcher.PipeSmokeRelaunchResumes` | pass | pass | 6.9 s |
| 35 | `MimirPrefetcher.LifecycleStartStop` | pass | pass | 5.0 s |
| 36 | `MimirPrefetcher.LifecycleStartStopTwice` | pass | pass | 7.2 s |
| 37 | `MimirPrefetcher.LifecycleBusySenderFailsStart` | pass | pass | 5.4 s |
| 38 | `MimirPrefetcher.LifecycleQueueRejectsReceiverOnSender` | pass | pass | 6.9 s |
| 39 | `MimirPrefetcher.LifecycleWaitCq` | pass | pass | 10 s |
| 40 | `MimirPrefetcher.LifecycleDrainAtStop` | pass | pass | 10 s |
| 41 | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | pass | pass | 11 s |
| 49 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/SubChunkLocal0To1` | pass | pass | 12 s |
| 51 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/BelowStageThirdLocal0To1` | pass | pass | 13 s |
| 53 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PartialStageChunkLocal0To1` | pass | pass | 11 s |
| 54 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AboveStageThirdLocal0To1` | pass | pass | 8.8 s |
| 56 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/PageSplitLocal0To1` | pass | pass | 10 s |
| 57 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/AbaLocal0To1` | pass | pass | 12 s |
| 59 | `TensorPrefetcher/MimirPrefetcherSinglePipe.Delivers/WrapAndResizeLocal0To1` | pass | pass | 17 s |
| 61 | `TensorPrefetcher/MimirPrefetcherPipeSwitch.Delivers/PipeSwitchLocal0To1` | pass | pass | 12 s |
| 63 | `MimirPrefetcher.PrefetchFenceHoldsDeliveryLocal0To1` | pass | pass | 13 s |
| 65 | `MimirPrefetcher.QueueRejectsKRowMajorTensor` | pass | pass | 7.9 s |
| 66 | `MimirPrefetcher.QueueRejectsStreamingTensor` | pass | pass | 7.9 s |
| 67 | `MimirPrefetcher.QueueRejectsRangePastTensor` | pass | pass | 7.7 s |
| 68 | `MimirPrefetcher.QueueRejectsRangePastView` | pass | pass | 8.2 s |
