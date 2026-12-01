# Auto review: gather Metal 2.0 port

- **Target:** all commits on branch `fplavec/ops_2_0_gather` compared with `origin/main`. The branch changes 19 files, all in `ttnn/cpp/ttnn/operations/data_movement/gather/`.
- **BASE:** `ea907cc732f7184585ea9b2b1f6b47cb59733509` (merge base with `origin/main`)
- **BASELINE:** `3eae173ec88f8c26515771bebd8cc94887f7173f` (branch tip). All fixes are uncommitted edits on top of it.
- **Date:** 2026-10-30
- **Your directions during the run:**
  - Judge each finding against the scope of the branch, the Metal 2.0 port. A valid finding outside that scope is marked out of scope.
  - For "L1" versus "SRAM": every comment block that the branch edits says SRAM for Tensix SRAM. Each occurrence was checked first, to make sure it does not mean a genuine L1 cache.
  - After the review: add no new test cases. The port recipe asks the porter to record coverage gaps in the port report, not to fill them. The test changes from R1-F3, R2-F1 and R3-F1 were then taken out again.

Reviewers 2 and 3 reviewed the branch together with the fixes made before they started.

## Summary

| Reviewer | Reviews | Limit | Ended with |
|---|---|---|---|
| 1 | 3 | 5 | NO FURTHER COMMENTS |
| 2 | 3 | 4 | NO FURTHER COMMENTS |
| 3 | 2 | 3 | NO FURTHER COMMENTS |

The reviewers raised 28 issues, counting each repeated issue once. 17 are fixed, 9 are out of scope, 2 no longer apply because the test code they were about was taken out, none were rejected, and none are unresolved. No reviewer found a bug in the port: all three checked that every named argument, DFB size and format, and page size equals the value before the port.

## All issues raised

### Reviewer 1

- **R1-F1, stale comments.** Comments named code that the port removed or replaced: `create_descriptor()`, `make_tile_cb`, `CBFormatDescriptor::tile`, "rebind its Buffer*s" and "CB descriptors".
  - **Fixed.** The comments now name the current code: [gather_codegen_device_operation.cpp:45-47](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp#L45-L47) and [:170-173](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp#L170-L173), [gather_codegen_supported.cpp:20-22](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_supported.cpp#L20-L22) and [:54-56](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_supported.cpp#L54-L56), [test_gather.py:345-346](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L345-L346), [test_gather_codegen_routing.py:108-109](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L108-L109) and [:292-294](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L292-L294).
  - Also fixed a mention of `cb_pop_front`, which the writers no longer call: [test_gather_codegen_routing.py:233-234](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L233-L234).
- **R1-F2, stale comments.** Comments said that `Program::validate_circular_buffer_region` checks gather's buffers. That function walks only CB regions; DFB regions are checked by `ProgramImpl::validate_dataflow_buffer_region`.
  - **Fixed:** [gather_codegen_device_operation.cpp:38-43](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp#L38-L43), [gather_codegen_program_factory.cpp:42-74](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L42-L74), [test_gather.py:362-366](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L362-L366), [test_gather_codegen_routing.py:199-207](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L199-L207).
- **R1-F3, missing test.** Group K claims to test `RmSingleRowMultiCore` on sharded tensors, but its index width of 1024 selects `RmSingleRowSingleCore` ([test_universal_input_tm_gather.py:1018-1067](tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py#L1018-L1067)). So the path whose page size the port changed has no test.
  - **Out of scope.** Fixing it changes which factory existing test cases run, and the port recipe records coverage gaps instead of filling them.
  - During the review, the index and output widths were raised to 2048. On the device, the three cases then compiled only the multi-core row-major kernels and passed. That change was taken out after the review.
  - Group K's comment that named the per-shard page-size override, which the port removed, is fixed as a comment-only change ([:1034-1034](tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py#L1034-L1034)), the same way as R2-F2.
- **R1-F4, stale name.** `gather_output_cb_tiles` returns a DFB depth.
  - **Fixed:** renamed to `gather_output_dfb_tiles` ([gather_codegen_program_factory.hpp:34-41](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.hpp#L34-L41)), with every use.
- **R1-F5, comment repeats code.** The "Kernel ABI" sentences listed the named arguments that the next lines set.
  - **Fixed:** deleted. The ORDINAL and CONTIGUOUS explanations are kept ([gather_codegen_program_factory.cpp:409-410](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L409-L410), [:583-584](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L583-L584)).
- **R1-F6, unused include.** `<tt-metalium/program_descriptors.hpp>` was left behind.
  - **Fixed:** removed ([gather_codegen_device_operation.hpp:7-14](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.hpp#L7-L14)). The full build passes.
- **R1-F7, "L1" for SRAM.** Lines that the port rewrote still said "L1" for Tensix SRAM.
  - **Fixed:** [gather_reader.cpp:5-7](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_reader.cpp#L5-L7), [gather_reader_single_row_single_core.cpp:18-21](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L18-L21) and [:81-82](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L81-L82), [gather_writer_single_row_single_core.cpp:19-22](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_writer_single_row_single_core.cpp#L19-L22).
- **R1-F8, first part, wrong file name.** A test comment said `kGatherWriteBatchTiles` is in `gather_common.hpp`. It was already wrong before the port.
  - **Fixed:** it now names `gather_codegen_program_factory.hpp` ([test_gather.py:378-380](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L378-L380)). The line was already in the diff.
- **R1-F8, second part, inaccurate comment.** A routing comment says native's buffers are "fixed at Wt_input input pages" ([gather_codegen_program_factory.cpp:228-231](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L228-L231)). That is true only for `SingleRowSingleCore`.
  - **Out of scope.** The claim was already there before the port, and the port changes no buffer size.
  - A correct rewrite is a question about the routing design. `SingleRowSingleCore` needs only 3 pages when Wt_input is 1, fewer than the 4-page streaming minimum, so even the reviewer's suggested wording was not right in every case.
- **R1-N1, error text (optional note).** The `TT_FATAL` text says "a shallowest CB plan" ([gather_codegen_device_operation.cpp:81-84](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp#L81-L84)).
  - **Out of scope.** It is error text that users see, and the port does not change the plan it describes.
  - Reviewers 2 (R2-F4) and 3 (R3-F3) raised it again. Reviewer 3 pointed out that the other codegen op I cited for the same wording, untilize, still uses CBs, so that example does not show the term fits gather.
- **R1-N2, mixed terms (optional note).** One edited sentence mixed SRAM and L1.
  - **Fixed:** [gather_codegen_program_factory.cpp:62-66](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L62-L66).
- **R1-N3, mixed terms (optional note).** The writer lines of the short Reader/Writer lists still said L1.
  - **Fixed:** [gather_reader_single_row_single_core.cpp:23-25](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L23-L25), [gather_writer_single_row_single_core.cpp:24-26](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_writer_single_row_single_core.cpp#L24-L26).

### Reviewer 2

- **R2-F1, missing test.** Three native factories (`SingleRowMultiCore`, `RmSingleRowSingleCore`, `RmSingleRowMultiCore`) never ran a program-cache hit with new tensor addresses, although the port changed how a cached program gets them.
  - **Out of scope.** Covering this needs new test cases, which the port recipe does not ask for: it records coverage gaps in the port report instead.
  - During the review, this was first fixed with a new `_run_gather` option, `rerun_on_new_tensors`, that ran gather a second time on new tensors of the same specs and compared with torch. That option and its uses were taken out after the review.
  - For the record, the option passed on the device for Groups A, C and K, and a graph capture showed that the gather device op itself hit the program cache on the second call. It could not fully prove the address update, though: on paths where gather hands the device op intermediate copies, the second call's copies can get the same addresses as the first call's.
- **R2-F2, stale comments.** Two Group C comments named the per-shard page-size override that the port removed.
  - **Fixed:** [test_universal_input_tm_gather.py:436-446](tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py#L436-L446).
- **R2-F3, missing comment.** Nothing explained why DFBs that only data movement kernels bind still set `data_format_metadata`.
  - **Fixed:** comments at [gather_codegen_program_factory.cpp:160-165](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp#L160-L165), [gather_program_factory.cpp:118-123](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L118-L123) and [:360-365](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L360-L365).
  - The reason was checked in the runtime: a DFB with no format is skipped when the tile sizes are generated ([dataflow_buffer.cpp:3236-3252](tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp#L3236-L3252)).
- **R2-F4, partial renames.** The CB-to-DFB and L1-to-SRAM renames were applied to only some comments. Four parts:
  - **(a) Fixed.** Test comments called gather's own buffers CBs: [test_gather_codegen_routing.py:145-170](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L145-L170) and [:266-267](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L266-L267), [test_gather.py:329-329](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L329-L329), [:414-414](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L414-L414) and [:460-462](tests/ttnn/unit_tests/operations/data_movement/test_gather.py#L460-L462). Mentions of the allocator's region and base stay.
  - **(b) Kernel comments mixed L1 and SRAM.** Called out of scope at first, because most of those lines were text that the port had no other reason to change. Reviewer 3 raised it again for the blocks the branch edits (R3-F7), and it was fixed there.
  - **(c) `TT_FATAL` text:** raised again, see R1-N1.
  - **(d) Out of scope:** the "Circular Buffer Management" section of [Gather.md:316-329](ttnn/cpp/ttnn/operations/data_movement/gather/docs/Gather.md#L316-L329) still shows `tt::CBIndex` constants. It already showed `CircularBufferConfig`, an API the factories had stopped using before the port, so it needs a rewrite for the current factories, not a word swap.
- **R2-F5, unclear comment.** The self-loop comment used "it" for both the reader and the index DFB, in 7 copies.
  - **Fixed** in all 7 copies, for example [gather_program_factory.cpp:156-157](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L156-L157).
- **R2 note, not a finding: mislabeled test case.** `RM_interleaved_multi_core` uses an index width of 1024, so it runs `RmSingleRowSingleCore` ([test_universal_input_tm_gather.py:407-415](tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py#L407-L415)).
  - **Out of scope.** The branch does not touch those lines, and wider tests already run `RmSingleRowMultiCore` on interleaved tensors.
  - Reviewer 3 raised it again under R3-F2.
- **R2-F6, unclear docstring.** The docstring of the `rerun_on_new_tensors` option said "That call" for the second call.
  - **No longer applies.** It was fixed, and then the option was taken out (see R2-F1).
- **R2-F7, misleading message.** In the routing test, the cache-miss message named only the codegen leg, although the added row was there for the native leg.
  - **No longer applies.** It was fixed, and then reverted: when the row moved out of the generated block (R3-F4), the message went back to its BASE text ([test_gather_codegen_routing.py:113-114](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L113-L114)), so this no longer applies.
  - The optional torch comparison for the native leg was not added; reviewer 2 accepted that.

### Reviewer 3

- **R3-F1, weak test.** The TILE cache-hit coverage added for R2-F1 was weak in three ways: the routing row reused the same index tensor on its second call, the native result was compared only with the codegen result, and no sharded TILE case ran a second time.
  - **Out of scope**, for the same reason as R2-F1.
  - During the review, this was fixed with a new Group A row, `DRAM_interleaved_wide_row`, and the `rerun_on_new_tensors` option for all of Group A. Both were taken out after the review.
- **R3-F2, missing check.** No test checks which factory a case runs, so a change to the selection thresholds could silently drop coverage.
  - **Out of scope.** The check guards against future changes to factory selection, which the port does not change, and it would be a new pattern for the test file. [test_gather_invalid_indices.py:35-49](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_invalid_indices.py#L35-L49) shows the pattern. Reviewer 3 accepted this.
- **R3-F3, stale comments.** Two comments still described a program descriptor.
  - **Fixed:** [gather_codegen_device_operation.cpp:152-153](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp#L152-L153), [gather_codegen_supported.cpp:139-144](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_supported.cpp#L139-L144).
  - The `TT_FATAL` part was raised again, see R1-N1.
- **R3-F4, convention.** The cache-hit row added for R2-F1 sat in the generated block of the routing test, where hand-added cases do not belong.
  - **Fixed:** removed. The generated block ([test_gather_codegen_routing.py:92-97](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L92-L97)) now differs from BASE only in the R1-F1 comment fix.
- **R3-F5, comment depends on distant code.** The R2-F3 comment relied on a `get_dataformat` call whose result the kernel never uses.
  - **Fixed:** the comment now gives only the `get_tile_size` reason ([gather_program_factory.cpp:118-123](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L118-L123), [:360-365](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L360-L365)).
- **R3-F6, repeated code.** All seven factories repeat the same spec-building code, for example [gather_program_factory.cpp:47-287](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L47-L287).
  - **Out of scope.** Sharing that code is a refactor. The factories before the port had the same structure, and a one-to-one port is easier to check against the old code. Reviewer 3 accepted this.
- **R3-F7, mixed terms.** Comment blocks that the branch edits mixed "L1" and "SRAM".
  - **Fixed, after your decision.** 33 lines in 10 files now say SRAM. Each was checked: all mean Tensix SRAM, and none means a genuine L1 cache.
  - Names such as `BufferType::L1` and `gather_usable_l1` keep "L1". Blocks that the branch does not edit keep "L1".
  - Examples: [gather_codegen_program_factory.hpp:43-66](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.hpp#L43-L66), [gather_reader_streaming.cpp:5-22](ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_reader_streaming.cpp#L5-L22), [gather_reader_single_row_single_core.cpp:40-111](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L40-L111), [test_gather_codegen_routing.py:145-173](tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py#L145-L173).

## Unresolved issues

No unresolved issues. All three reviewers ended with NO FURTHER COMMENTS and accepted every out-of-scope verdict.

Out-of-scope items that the op owners may want to take up separately: R1-F3 (Group K runs the single-core factory), R2-F1 and R3-F1 (program-cache hits with new addresses for the native factories), R1-F8 second part (comment about native's input pages), R1-N1 (`TT_FATAL` wording), R2-F4 (d) (Gather.md section), the R2 note (`RM_interleaved_multi_core` label), R3-F2 (checks of the selected factory), R3-F6 (shared spec-building code).

## Tests and experiments

**Conditions.**
- Every device run had Watcher on (`TT_METAL_WATCHER=10`).
- Every run except the round-2b check below also had the Metal 2.0 legality checks forced on, cache-hit checks included, through temporary code in `tt_metal/impl/metal2_host_api/`.
- That temporary code was removed after each round. The final build without it passes, and `git diff` shows none of it.
- The repo's pre-commit hooks pass on all changed files.

**Full gather set.** It contains:
- `tests/ttnn/unit_tests/operations/data_movement/{test_gather.py, test_tosa_gather.py}`
- `tests/ttnn/nightly/unit_tests/operations/data_movement/{test_gather.py, test_gather_codegen_routing.py, test_gather_invalid_indices.py, test_universal_input_tm_gather.py}`
- `tests/ttnn/docs_examples/test_data_movement_examples.py::test_gather`
- the gtest `CodegenGatesUnallocatedFixture.*`

Every run had one expected failure (xfail): `test_gather_codegen_trace_capture_under_pressure[warm_then_pressure]`, issue #46533. It is the same as before the review.

**Results, in order.**

| After fixes for | Tests run | Result |
|---|---|---|
| Reviewer 1, round 1 | Group K alone | 3 passed; only the `RmSingleRowMultiCore` kernels were compiled |
| Reviewer 1, round 1 | Full gather set | 288 passed, 1 xfailed, gtest passed, Watcher reported nothing |
| Reviewer 1, round 2 | None (comment-only changes) | Pre-commit only |
| Reviewer 2, round 1 | The three changed tests | 41 passed |
| Reviewer 2, round 1 | Full gather set | 289 passed, 1 xfailed, gtest passed, Watcher reported nothing |
| Reviewer 2, round 2 | The two affected tests | 5 passed (normal build, checks not forced) |
| Reviewer 3, round 1 | `test_gather_tile` | 20 passed |
| Reviewer 3, round 1 | Full gather set | 290 passed, 1 xfailed, gtest passed, Watcher reported nothing |
| Removal of the test additions | `test_universal_input_tm_gather.py` | 124 passed (normal build, checks not forced) |
| Removal of the Group K change | Group K | 3 passed (normal build, checks not forced) |

The runs after reviewer 1 round 1, reviewer 2 round 1 and reviewer 3 round 1 include test changes that were taken out later.

**Graph-capture check of the new Group A row.** A throwaway script outside the repo showed:
- f32 selects `GatherDeviceOperation::SingleRowMultiCore`, and bf16 selects `GatherCodegenProgramFactoryTiled`.
- In both, the second call on new tensors reports a program-cache hit, and every result matches torch.

**Build problem, not caused by the changes.** During reviewer 3's round, linking `_ttnncpp.so` and then `_ttnn.so` failed.
- **Cause:** 14 object files in `build_Release` had damaged contents, although their timestamps were still those of the original build. They were 1 Quasar `binary_ng` object, 12 ttnn op objects that `lld` named, and 1 LTO bitcode object. All 14 had linked without problems earlier in the same session.
- **Fix:** I deleted them, and the build compiled them again. A scan of all 4146 objects afterwards found no more damage.
- **Discarded run:** one test run in that round used the previous build, because the build had failed. Its results are not used in this report.
- My guess is a storage or file-system problem on this machine. It may be worth watching.

## Changed files

All fixes are uncommitted edits in the working tree; nothing is staged. `git diff --stat 3eae173ec88`:

```
tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py                          | 28 ++++++++++++++--------------
tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py                       |  6 +++---
tests/ttnn/unit_tests/operations/data_movement/test_gather.py                                                  | 32 ++++++++++++++++----------------
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.cpp                      | 32 ++++++++++++++++----------------
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_device_operation.hpp                      |  1 -
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.cpp                       | 54 +++++++++++++++++++++++++++++-------------------------
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_program_factory.hpp                       | 14 +++++++-------
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/gather_codegen_supported.cpp                             | 24 ++++++++++++------------
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_reader.cpp                                |  4 ++--
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_reader_streaming.cpp                      |  8 ++++----
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_writer.cpp                                |  2 +-
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_writer_streaming.cpp                      |  2 +-
ttnn/cpp/ttnn/operations/data_movement/gather/codegen/kernels/gather_writer_tiled.cpp                          |  2 +-
ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp                                | 28 ++++++++++++++++++++--------
ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp | 17 +++++++++--------
ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_writer_single_row_single_core.cpp |  8 ++++----
16 files changed, 139 insertions(+), 123 deletions(-)
```

No new files were created.
