# Auto review: Quasar uplift of `ttnn.gather`

- **Target:** all commits on branch `fplavec/gather_quasar`, as given by `git diff 74933f25e2f 8bc9dbef064`.
- **BASE** (the commit before the changes): `74933f25e2fc7f90836ab0518a0e97ed6453c32c`.
- **BASELINE** (the commit that was reviewed): `8bc9dbef0643a5df1b3245a6abff5308ad6b9d32`. The fixes in this report were made on top of BASELINE.
- **Date:** 2026-12-04.

Three reviewers looked at the changes one after the other. Each reviewer started with no knowledge of the work and of the earlier reviewers. Each finding was checked against the code before a decision was made.

## 1. Summary per reviewer

| Reviewer | Reviews done | Limit | How the loop ended | Findings |
|---|---|---|---|---|
| 1 | 3 | 5 | `NO FURTHER COMMENTS` | 13 |
| 2 | 2 | 4 | `NO FURTHER COMMENTS` | 9 (5 of them repeated a finding of reviewer 1) |
| 3 | 3 | 3 | `NO FURTHER COMMENTS` | 7 (6 of them repeated an earlier finding) |

The reviewers raised 29 findings, which are 18 different issues. Result for the 18 issues: 10 fixed in full, 2 fixed in part (the other part was rejected or was out of scope), 4 rejected, 1 rejected in part and out of scope in part, 1 out of scope. Four issues were rejected, in full or in part, by a decision of the owner of the changes after the reviewer loops ended (see section 3).

## 2. All issues raised

An issue that two reviewers raised is listed once, under the first reviewer who raised it.

### Reviewer 1

**R1-F1. The CPU reads of the index scratchpad may see old data on Quasar.** The reviewer guessed that `scoped_lock`, which invalidates the L2 cache only ([scoped_lock_cache_ops.h:14-21](tt_metal/hw/inc/internal/scoped_lock_cache_ops.h#L14-L21)), leaves a stale line in the L1 data cache when the NoC refills the scratchpad in a loop ([gather_reader_single_row_single_core.cpp:156-174](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L156-L174)). Reviewer 3 raised the same issue as R3-F2.
**Rejected** as a defect of the changes. [scratchpad.h:121-127](tt_metal/hw/inc/api/scratchpad.h#L121-L127) names element access inside a `scoped_lock()` scope as the intended use. The two code comments that the reviewers cited as evidence (indexed_fill, commit `a8658000db4`, and a comment in the common kernel header, commit `a454d849c14`) were written before `scoped_lock` got cache operations (commit `9bf4643474c`, 2026-09-18 21:25 UTC), so the two comments do not report a failure of the lock. The owner of the changes decided on 2026-12-03 to depend on `scoped_lock`. The claim was not tested, because ttsim does not model the caches and no Quasar RTL emulator run was made. During the review, the reader comment was shortened so that it did not state a guarantee. After the reviewer loops ended, the owner of the changes asked for a description in plain words. The comment now says that the NoC writes the new index tile to SRAM, that the cache of the core can still hold the previous index tile, and that `scoped_lock` invalidates the cached index tile ([gather_reader_single_row_single_core.cpp:171-174](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L171-L174)). Reviewer 1 and reviewer 3 accepted the rejection, with the open point left as an item for the owner.

**R1-F2. No test covered the new Quasar behavior, and no CI job runs gather on Quasar.** Reviewers 2 (R2-F1) and 3 (R3-F1) raised the CI part again.
**Rejected** for the tests, by a decision of the owner of the changes on 2026-12-04, after the three reviewer loops ended: the two Quasar checks are meant to be temporary, so the changes add no test for the two checks. During the review, a test `test_gather_quasar_limits` with four cases was added and passed on Quasar ttsim. The test was removed after the decision of the owner. The existing test `test_gather_docstring_supported_inputs` reaches the Quasar data format code of gather with UINT16 and UINT32 input tensors, and passed on Quasar ttsim. **Out of scope** for the CI part: a `sim_quasar` entry in `tests/pipeline_reorg/` changes pipeline configuration and CI time, which is a decision for the pipeline owners. Consequence: no CI job guards the Quasar code of gather.

**R1-F3. The two Quasar checks in gather copy limits of other ops, cite no issue number, and the dim check is stricter than transpose needs.** The checks are at [gather.cpp:95-127](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L95-L127) and [gather.cpp:167-174](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L167-L174). Reviewers 2 (R2-F2) and 3 (R3-F3) raised the issue number again.
**Fixed** for the comments: one comment block gives the reason and says that the two checks are needed only while transpose and `fill_implicit_tile_padding` have the limit. **Out of scope** for the issue number: no issue existed, and opening an issue is an action for the owner. **Rejected** for the strict dim check: transpose skips the data move only when both padded extents are 1, and in that branch transpose can still clone the tensor ([transpose.cpp:377-383](ttnn/cpp/ttnn/operations/data_movement/transpose/transpose.cpp#L377-L383)). An exact check would copy these internal conditions of transpose into gather. The case is a gather along a dimension of extent 1. The error message states the same rule as the check. The reviewers accepted this reason.

**R1-F4. The text of the two error messages misled the caller.** The first text offered ROW_MAJOR layout as a way out, read as if the dim limit applied to some dtypes only, and called itself the "full rule".
**Fixed**: the two messages share the text in `kQuasarLimits` ([gather.cpp:105-110](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L105-L110)), which states the two limits and no other advice.

**R1-F5. The docstring of `ttnn.gather` did not state the Quasar limits.**
**Rejected**, by a decision of the owner of the changes on 2026-12-04, after the three reviewer loops ended: the Quasar limits are meant to be temporary, so the docstring does not state the limits. During the review, a note on the limits was added to the docstring. The note was removed after the decision of the owner. The error messages of the two checks state the limits ([gather.cpp:105-110](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L105-L110)).

**R1-F6. The error message named the wrong tensor for the output tensor.** `pre_gather_transform_tensor` derived the name from its `padding_index_tensor` flag, and the output tensor is passed with this flag set.
**Fixed**: the function takes a `tensor_name` parameter ([gather.cpp:153-161](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L153-L161)), and the three call sites pass "index", "input" and "output" ([gather.cpp:433-457](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L433-L457)).

**R1-F7. The variable `input_index_tensor_dfb_data_format` kept "dfb" in its name after the index DFB became a scratchpad.**
**Fixed**: renamed to `input_index_tensor_data_format` in the two tile factories ([gather_program_factory.cpp:66-72](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L66-L72)).

**R1-F8. Two names said "unsigned" although the code tests for UINT16 and UINT32 only.**
**Fixed**: the names are `is_uint16_32_on_quasar` and `kQuasarLimits` ([gather.cpp:99-110](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L99-L110)). In the review, the first name was `is_uint16_or_uint32_tensor_on_quasar`. After the reviewer loops ended, the owner of the changes asked for a shorter name, and for the same reason `validate_tile_padding_fill_on_quasar` became `validate_quasar_tile_fill`. The explicit dtype list was kept, because a general "format not supported" test would also stop dtypes that transpose handles with a typecast.

**R1-F9. The changes added two helpers that repeat existing code.** The first helper was a type alias in `gather_common.hpp` that maps an element size to an integer type. The second helper is `get_gather_dfb_data_format` ([gather_program_factory.cpp:43-58](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L43-L58)), which repeats `get_slice_dfb_data_format` ([slice_device_operation.cpp:95-107](ttnn/cpp/ttnn/operations/data_movement/slice/device/slice_device_operation.cpp#L95-L107)). Reviewers 2 (R2-F3) and 3 (R3-F7) raised the issue again.
**Fixed** for the type alias, after reviewer 2 named an existing type: the four readers use `ByteSizeAddressType` ([common.hpp:403-416](ttnn/cpp/ttnn/operations/data_movement/common/kernels/common.hpp#L403-L416)) and the alias was removed. **Out of scope** for the data format helper: one shared helper needs a change of the slice op.

**R1-F10. The tile readers took the size of an index tile from the input tensor DFB with no comment.** Reviewer 2 raised the same code again as R2-F4 (two sources for one size).
**Fixed**: the two tile readers pass `input_index_scratch.size_in_bytes()` as the size of the NoC read ([gather_reader_single_row_single_core.cpp:156-163](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L156-L163), [gather_reader_single_row_multi_core.cpp:108-114](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_multi_core.cpp#L108-L114)). The host is the one source of the size.

**R1-F11. Several new comments were long or repeated the code.** Reviewer 2 raised more of these comments as R2-F8.
**Fixed**: each reader has a one-line comment at the scratchpad ([gather_reader_rm_single_row_single_core.cpp:42-44](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_rm_single_row_single_core.cpp#L42-L44)) and a short comment at the lock ([gather_reader_rm_single_row_single_core.cpp:65-67](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_rm_single_row_single_core.cpp#L65-L67); R1-F1 gives the final wording of the lock comment). The comment above each reader `KernelSpec` is one sentence ([gather_program_factory.cpp:172-173](ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp#L172-L173)). Three factory comments that repeated a field value were removed.

**R1-F12. `docs/Gather.md` does not describe the code after the changes.** Reviewers 2 (R2-F9) and 3 (R3-F6) raised the document again.
**Out of scope**: the document described legacy circular buffers before the changes, so an update is a separate document change. A one-line edit of the code block at [Gather.md:233-238](ttnn/cpp/ttnn/operations/data_movement/gather/docs/Gather.md#L233-L238) was made for R2-F9 and then removed for R3-F6, because the one-line edit made the document contradict itself. The document has its BASE content.

**R1-F13. Two new comments had unclear references ("the limit", "these ops").**
**Fixed**: the comment in gather.cpp names the two ops and the two checks ([gather.cpp:95-98](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L95-L98)). The second comment was the comment of `test_gather_quasar_limits`, which was removed with the test (see R1-F2).

### Reviewer 2

R2-F2, R2-F3 (data format helper), R2-F4, R2-F8 and R2-F9 repeated issues that are listed under reviewer 1.

**R2-F1. Test cases were missing for the ROW_MAJOR dim check and for the "output" name.**
**Rejected**. For ROW_MAJOR: a case was added to `test_gather_quasar_limits` during the review and passed on Quasar ttsim, and the case was removed with the test after the decision of the owner (see R1-F2). For the "output" name: gather transforms the index tensor before the output tensor ([gather.cpp:433-457](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L433-L457)), and a valid output tensor has the same shape as the index tensor, so the check of the index tensor stops the call first. The reviewer accepted the reason for the "output" name.

**R2-F5. The docstring did not state a third Quasar limit: gather cannot move a sharded ROW_MAJOR index tensor to interleaved memory.** Reviewer 3 raised the wording of the new sentence twice (R3-F4).
**Rejected**, by the same decision of the owner as R1-F5: the limit is meant to be temporary, so the docstring does not state the limit. During the review, sentences on the limit were added to the docstring note, and the sentences were removed with the note. The limit is real, and it is wider than the reviewer stated. For some shard specifications of a ROW_MAJOR input or index tensor, gather first moves the input and index tensors to interleaved memory or converts the input and index tensors to TILE layout ([gather.cpp:379-394](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L379-L394), [gather.cpp:495-504](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L495-L504)). On Quasar, the move and the conversion fail for a UINT16 or UINT32 tensor. A run on Quasar ttsim confirmed the limit: three cases with a WIDTH sharded ROW_MAJOR input tensor and an interleaved UINT16 index tensor stopped in the DFB data format check of another op ([dfb.cpp:157-165](tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp#L157-L165)), and two cases with both tensors interleaved gave the same result as `torch.gather`. No `TT_FATAL` for this limit was added to gather: the conditions for the move and the conversion are internal, and a check that copies these conditions would go stale when the conditions change. Consequence: a caller who meets this limit sees the DFB message of another op.

**R2-F6. A comment said "the checks below" for code that is far from the comment.**
**Fixed**: the comment names `validate_quasar_tile_fill` and the dim check in `pre_gather_transform_tensor` ([gather.cpp:95-98](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L95-L98)), and the dim check has a one-line comment ([gather.cpp:167-174](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L167-L174)).

**R2-F7. The reader comment said that the lock is a "no-op on Wormhole and Blackhole", which describes distant code.**
**Fixed**: the comment describes Quasar only, and has no statement about Wormhole and Blackhole ([gather_reader_single_row_multi_core.cpp:120-123](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_multi_core.cpp#L120-L123)).

### Reviewer 3

R3-F1, R3-F2, R3-F3, R3-F4, R3-F6 and R3-F7 repeated issues that are listed under reviewers 1 and 2.

**R3-F5. The first helper in `gather_common.hpp` had a parameter named for the index tensor, although the helper is used for the input tensor only.**
**Fixed**: the parameter of `get_value_from_tile` is `data_format_size` ([gather_common.hpp:17-19](ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_common.hpp#L17-L19)).

## 3. Unresolved issues

No issue was open when a reviewer loop ended. Each reviewer ended with `NO FURTHER COMMENTS`, and accepted the reasons that it saw for the rejected parts and for the parts that were out of scope.

The verdicts of four issues changed after the reviewer loops ended, by a decision of the owner of the changes on 2026-12-04: R1-F2 (tests), R1-F5 (docstring), the ROW_MAJOR part of R2-F1 (tests) and R2-F5 (docstring) changed from fixed to rejected. No reviewer saw these four changes.

- Position of the reviewers: behavior that the changes add needs a test, and a limit that a caller can meet needs a statement in the docstring.
- Position of the owner: the Quasar limits are meant to be temporary, so the changes add no test and no docstring text for the limits.

The reviewers and the parent agent agreed to leave these items for the owner of the changes:

1. Confirm with the runtime owners that `scoped_lock` covers the L1 data cache of a Quasar DM core, or run a gather case with two or more index tiles on the Quasar RTL emulator (R1-F1).
2. Open an issue for UINT16 and UINT32 support on Quasar in the ops that gather calls (transpose, `fill_pad`, the move to interleaved memory and the conversion to TILE layout), and cite the issue in the comment at [gather.cpp:95-98](ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp#L95-L98). The two checks can be removed when the issue is closed (R1-F3, R2-F5).
3. Add gather to a Quasar simulator CI job (R1-F2).
4. Replace `get_gather_dfb_data_format` and `get_slice_dfb_data_format` with one shared helper (R1-F9).
5. Update `docs/Gather.md` (R1-F12).

## 4. Tests and experiments

All runs used a release build with fake kernels. Each build after a fix passed.

| Run | Code state | Result |
|---|---|---|
| Wormhole n300, six gather test files (unit and nightly) | after the fixes for reviewer 2 | 343 passed, 4 skipped, 1 expected failure (marked for issue #46533), 0 failed |
| Wormhole n300, `test_gather.py` and `test_tosa_gather.py` | after the last fix for reviewer 3 | 175 passed, 4 skipped, 1 expected failure (marked for issue #46533), 0 failed |
| Wormhole n300, `test_gather.py` and `test_tosa_gather.py` | after the removal of `test_gather_quasar_limits` and of the docstring note | 175 passed, 0 skipped, 1 expected failure (marked for issue #46533), 0 failed |
| Wormhole n300, `test_gather.py` and `test_tosa_gather.py` | after the rename of the two Quasar helper functions in gather.cpp | 175 passed, 0 skipped, 1 expected failure (marked for issue #46533), 0 failed |
| Wormhole n300, `test_gather.py` and `test_tosa_gather.py` | after the last change of the lock comment in the four readers | 175 passed, 0 skipped, 1 expected failure (marked for issue #46533), 0 failed |
| Wormhole n300, three ROW_MAJOR cases with index widths 2048, 2048 and 4000 (ROW_MAJOR multi-core factory) | after the last change of the lock comment in the four readers | equal to `torch.gather` |
| Quasar ttsim, 51 tests selected from `test_gather.py` | after the fixes for reviewer 2 | 36 passed, 15 stopped in the two gather checks (existing tests with inputs outside the Quasar limits) |
| Quasar ttsim, `test_gather_long_tensor` 63 tiles wide (tile multi-core factory) | after the fixes for reviewer 2 | passed |
| Quasar ttsim, three ROW_MAJOR cases with index widths 2048, 2048 and 4000 (ROW_MAJOR multi-core factory) | after the fixes for reviewer 2 | equal to `torch.gather` |
| Quasar ttsim, 29 tests selected from `test_gather.py` (limits, docstring, datatype and multi-core tests) | after the first fixes for reviewer 3 | 29 passed, 0 failed |
| Quasar ttsim, five one-off ROW_MAJOR cases for R2-F5 | after the first fixes for reviewer 3 | three cases with a WIDTH sharded input tensor stopped with "DFB ... has data format 'UInt16' which is not supported on architecture quasar"; two cases with interleaved tensors were equal to `torch.gather` |

The four skipped tests in the first two Wormhole runs were the four cases of `test_gather_quasar_limits`.

Not run:

- No Quasar test was run after the last fix for reviewer 3, after the removal of `test_gather_quasar_limits` and of the docstring note, after the rename of the two Quasar helper functions, and after the change of the lock comment in the four readers. The last fix for reviewer 3 changed docstring text only, the removal changed the test file and the docstring only, the rename changed two function names only, and the last change in the readers changed comment text only.
- Blackhole.
- The Quasar RTL emulator. ttsim does not model the caches, so ttsim gives no evidence for R1-F1.
- A UINT16 or UINT32 input tensor in ROW_MAJOR layout on Quasar.

## 5. Changed files

The fixes changed these files relative to BASELINE. No file was created. `test_gather.py` and `gather_nanobind.cpp` have their BASELINE content.

| File | Lines added | Lines removed |
|---|---|---|
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/gather_program_factory.cpp` | 8 | 15 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_common.hpp` | 3 | 14 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_rm_single_row_multi_core.cpp` | 5 | 7 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_rm_single_row_single_core.cpp` | 5 | 6 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_multi_core.cpp` | 8 | 9 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/device/kernels/dataflow/gather_reader_single_row_single_core.cpp` | 8 | 9 |
| `ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp` | 31 | 25 |
