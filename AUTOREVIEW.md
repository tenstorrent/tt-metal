# Auto review: `fplavec/fill_pad_quasar`

- **Target:** all commits on the branch `fplavec/fill_pad_quasar` (the net diff against the merge-base with
  `origin/main`). The net diff was the Quasar uplift of `ttnn.fill_implicit_tile_padding` (`fill_pad`) in four
  source files.
- **BASE:** `74933f25e2fc7f90836ab0518a0e97ed6453c32c` (the commit before the changes).
- **BASELINE:** `9b67c15ca9458c90532b141d130330b1ba58f886`. The fixes of this review were made on top of this commit.
- **Date:** 2026-12-04.

## 1. Summary per reviewer

| Reviewer | Reviews done | Limit | End |
|---|---|---|---|
| 1 | 2 | 5 | `NO FURTHER COMMENTS` |
| 2 | 2 | 4 | `NO FURTHER COMMENTS` |
| 3 | 2 | 3 | `NO FURTHER COMMENTS` |

Each reviewer accepted every rejection and every out-of-scope verdict that it saw in its second review.

**Decisions by the author after the reviews.** After the three reviewers had finished, the author of the branch
decided six things, and the fixes and the verdicts below were changed to match. No reviewer judged these
decisions.

1. The INT32 limit on Quasar is expected to be temporary, so no test is added for it. The test changes of the
   review were removed.
2. For the same reason the limit is not documented. The docstring sentence of the review was removed.
3. The comment of the INT32 check gives one reason only. The second reason of the review (the unpack mode that the
   program factories select) is not a reason: the factories can be changed when INT32 support is added.
4. The message of the INT32 check names the op as the user knows it, `ttnn.fill_implicit_tile_padding`, and not
   by the internal name "FillPad".
5. The helper comment in the compute kernel keeps the sentence that `tile_regs_borrow` and `tile_regs_return`
   compile to nothing on Wormhole and Blackhole, and on Quasar when the kernel unpacks to SrcA. The review had
   replaced it with a shorter sentence that no longer told the reader this. The comment also explains what the
   Dest loan is.
6. The comments in `kernel_main` of the sharded reader and of the sharded writer stay. The review had removed
   them. They are comments that existed before, and one of their sentences had been lost.

The header lines of the sharded reader and of the sharded writer were then restored for the same reason as in
decision 6. The author did not decide this item; the restore applies the rule of decision 6 to the other
comments that the same finding (R1-F5) had shortened.

Totals over the 17 findings, after these decisions: 3 fixed in full; 3 fixed in part, with the rest out of scope
or rejected; 1 answered with a test run, with the rest out of scope; 4 out of scope; 6 rejected. No finding was
left unresolved by a reviewer.

## 2. All issues raised

### Reviewer 1

- **R1-F1. The INT32 rejection on Quasar had no test, and the docstring listed INT32 with no note about Quasar.**
  Code: [fill_pad_device_operation.cpp:31-37](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp#L31-L37),
  [docstring table](ttnn/cpp/ttnn/operations/data_movement/fill_pad/fill_pad_nanobind.cpp#L37-L44).
  **Rejected** by decision of the author (decisions 1 and 2): the limit is expected to be temporary, so it gets no
  test and no docstring note. During the review a Quasar test and a docstring sentence were added; both were
  removed again. **Out of scope** for the request to skip the INT32 cases of the other tests on Quasar: those
  tests did not pass on Quasar before the changes, for causes that the changes do not touch (dtypes with no Quasar
  device format, and a fixed 8x7 shard grid). Reviewers 2 (R2-F1) and 3 (R3-F4) raised this part again.
- **R1-F2. No test on a suitable target covered the Quasar copy path of the sharded reader and writer.**
  Code: [fill_pad_sharded_reader.cpp:34-63](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L34-L63),
  [fill_pad_sharded_writer.cpp:45-74](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L45-L74).
  **Out of scope.** The confirmation needs the Quasar RTL emulator, which was not available. On the Quasar
  functional simulator the copy path gave bit-exact results for height, width and block sharding. The emulator run
  stays open for the author before merge. Reviewer 3 raised it again (R3-F1).
- **R1-F3. The helper comment said that unpack to Dest is "used for the 32-bit dtypes", but the factories select it
  for FLOAT32 only; the last sentence repeated details of `reg_api.h`.**
  **Fixed** for the dtype: the comment names none. **Rejected** for the last sentence, by decision of the author
  (decision 5): the sentence tells the reader that Wormhole and Blackhole get no code from the two calls. It was
  shortened during the review and then restored
  ([fill_pad_compute.cpp:14-18](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/compute/fill_pad_compute.cpp#L14-L18)).
  Reviewer 2 asked for the dtype to be left out (R2-F3), which gave the final wording.
- **R1-F4. The comment of the INT32 check gave one of two reasons, said "instead of wrong output", and cited no
  tracking issue.**
  **Fixed** for "instead of wrong output", which was removed
  ([fill_pad_device_operation.cpp:31-32](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp#L31-L32)).
  **Rejected** for the second reason, by decision of the author (decision 3). The sentence was added during the
  review and removed again. No tracking issue exists for Int32 support in the Quasar `where` LLK, so none is
  cited. Filing one is left to the author.
- **R1-F5. Comments about the NOC calls stayed in `kernel_main` after the calls moved into helpers, two header
  lines still described the NOC loopback as the only mechanism, and the files mixed "SRAM" and "L1".**
  **Rejected.** For the `kernel_main` comments the rejection is a decision of the author (decision 6). During the
  review they were removed, most of their content was moved into the helper comments, and one sentence was
  dropped. They were restored as they were at `9b67c15ca94`
  ([reader](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L82-L88),
  [writer](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L122-L126)),
  and the helper comments have their short Wormhole / Blackhole line again
  ([reader helper](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L34-L42),
  [writer helper](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L45-L53)).
  The header lines were shortened during the review, and facts were lost. They were restored as they were at
  `9b67c15ca94`, for the same reason as the `kernel_main` comments
  ([reader header](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L5-L14),
  [writer header](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L10-L14)).
  Each header says in its text what Quasar does and points to the helper. The words "L1" and "SRAM" both remain:
  "L1" in the comments that existed at BASE, "SRAM" in the helper comments.
- **R1-F6. The helper name `copy_tile_to_dst` did not say what it adds to `copy_tile`, and `moreh_common.hpp` has a
  helper of the same name with a different contract.**
  **Fixed.** The helper is `copy_tile_with_dest_loan`
  ([fill_pad_compute.cpp:19-23](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/compute/fill_pad_compute.cpp#L19-L23)).
- **R1-F7. The branch history holds nine commits that only add, edit or remove two documents, and the one code
  commit has the message "Quasar uplift result" with no body.**
  **Out of scope.** The history and the commit messages are for the author to manage: a new branch from `main`,
  or a squash-merge with a full message. No file was changed for this item.

### Reviewer 2

- **R2-F1. The Quasar sentence that the review had added to the docstring was not applied by the tests: the two
  docstring tests
  ([test_fill_pad.py:614](tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py#L614-L614),
  [test_fill_pad.py:700](tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py#L700-L700)) ran all
  seven dtypes on Quasar, only INT32 had a test, and no Quasar CI job ran the file.**
  **Rejected** by decision of the author (decisions 1 and 2). The sentence and the test changes were removed, so
  the finding has no object any more. During the review the docstring tests were made to follow the sentence.
  **Out of scope:** a Quasar rule for the tests that do not come from the docstring (see R1-F1), and an entry in
  the Quasar simulator section of `ttnn_sanity_tests.yaml`, which is a CI decision for the author.
- **R2-F2. Two comments said that a NOC transfer from a core to itself can fail on Quasar in general, while the
  repository limits the fault to the emulator; the SRAM-interleaved kernels may have the same exposure.**
  **Fixed** for the comments: they say "on the Quasar emulator" and point to `local_l1_copy.hpp`
  ([reader](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L39-L41),
  [writer](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L50-L52)).
  **Out of scope** for the SRAM-interleaved kernels
  ([fill_pad_reader.cpp:87](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_reader.cpp#L87-L87)):
  the changes do not touch them, the exposure is a guess that needs the emulator, and the same transfer occurs in
  every op that reads an SRAM-interleaved tensor through a `TensorAccessor`. Reviewer 3 raised it again (R3-F5).
- **R2-F3. The comment of the INT32 check described two other places (the unpack mode of the factories and the
  unpacker rule), and the compute comment named FLOAT32, which repeats a choice of the factory.**
  **Fixed.** The check comment gives one reason and describes no other place
  ([fill_pad_device_operation.cpp:31-32](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp#L31-L32)).
  During the review this part was rejected and the reviewer withdrew it; the author then removed the sentence
  (decision 3). The compute comment says "(the program factory selects it per dtype)"
  ([fill_pad_compute.cpp:14-18](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/compute/fill_pad_compute.cpp#L14-L18)).
  No tracking issue is cited, as for R1-F4.
- **R2-F4. Two rewritten header lines kept an em dash and the note "(byte offsets into the shard are unchanged)",
  which compares with older code.**
  **Rejected.** Both lines were rewritten during the review and then restored (see R1-F5)
  ([reader](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L13-L14),
  [writer](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L28-L29)).
  Their text is the text at BASE, so the em dash and the note belong to comments that existed before the changes.
- **Optional note in the second review:** the expected-failure mark of the test changes could require a
  `RuntimeError`. It was applied and passed. The test changes were removed later (decision 1).

### Reviewer 3

- **R3-F1. Two of the three kernel fixes have no test that fails without them: the `dummy_unpack` fix shows only
  with LLK asserts, and the copy fix only on the emulator. The reviewer also guessed that the copy loop is slower
  than the NOC transfer.**
  Code: [fill_pad_compute.cpp:165-181](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/compute/fill_pad_compute.cpp#L165-L181).
  **Evidence added** for `dummy_unpack`: with `TT_METAL_LLK_ASSERTS=1` on the Quasar simulator, the 33x33 BFLOAT16
  case passed with the fixed kernel and stopped on an LLK assert with the kernel of BASE (see section 4). LLK
  asserts are a setting of the whole process, so this cannot be a case of the test file.
  **Out of scope** for the emulator run (see R1-F2) and for the speed of the copy loop, which a functional
  simulator cannot measure.
- **R3-F2. The docstring sentence that the review had added stated FLOAT32 support on Quasar with no caveat, while
  a simulator run showed that FLOAT32 border tiles lose denormal values and NaN payloads.**
  **Rejected.** The loss was seen on a functional simulator only, and it is not known if the hardware does the
  same. The helper of the docstring tests already leaves out subnormal values for every architecture
  ([full_range_input](tests/ttnn/unit_tests/operations/data_movement/data_movement_test_utils.py#L30-L37)) and
  treats every NaN as equal
  ([assert_exact](tests/ttnn/unit_tests/operations/data_movement/data_movement_test_utils.py#L95-L99)). The
  sentence was removed later (decision 2). The observation is an item for the LLK team.
- **R3-F3. The expected-failure mark of the test changes accepted any `RuntimeError` from anywhere in the test
  body and did not use `expect_error`.**
  **Rejected** by decision of the author (decision 1). During the review the mark was replaced by `expect_error`
  around the op call. The test changes were removed, so the finding has no object any more.
- **R3-F4. Most of the test file still fails on Quasar.**
  **Out of scope**, as for R1-F1. The expected result of the whole file on the Quasar simulator is in section 4,
  for the PR description.
- **R3-F5. The SRAM-interleaved path keeps the same-core NOC transfer.**
  **Out of scope**, as for R2-F2. Suggested follow-up: add one SRAM-interleaved case to the emulator run.
- **R3-F6. The `TT_FATAL` text "(the Quasar where LLK supports floating-point data only)" was hard to read.**
  **Fixed.** The message and the comment now say "the Quasar LLK for where_tile". The message also names the op
  as `ttnn.fill_implicit_tile_padding` (decision 4)
  ([fill_pad_device_operation.cpp:31-37](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp#L31-L37)).

### Out-of-scope items in one place

1. Run one SRAM-sharded case, and one SRAM-interleaved case, on the Quasar RTL emulator (R1-F2, R2-F2, R3-F1,
   R3-F5).
2. File a tracking issue for Int32 support in the Quasar `where` LLK and cite it at the INT32 check (R1-F4,
   R2-F3).
3. Make the rest of `test_fill_pad.py` aware of Quasar: a dtype rule for the tests, and a shard grid taken from
   the device (R1-F1, R2-F1, R3-F4).
4. Decide on a Quasar CI entry for this test file (R2-F1, R3-F1).
5. Tidy the branch history, or squash-merge with a full message (R1-F7).
6. Ask the LLK team about FLOAT32 denormal values and NaN payloads on Quasar (R3-F2).

## 3. Unresolved issues

No unresolved issues: every reviewer ended with `NO FURTHER COMMENTS`.

The six decisions of the author in section 1 were made after the reviewers had finished. They turned the
verdicts of R1-F1, R2-F1 and R3-F3 into rejections, changed R1-F3, R1-F4, R1-F5, R2-F3 and R3-F6, and removed the
object of R3-F2. The restore of the header lines turned the verdicts of R1-F5 and R2-F4 into rejections. No
reviewer judged these decisions or the restore of the header lines.

## 4. Tests and experiments

Targets: the Quasar functional simulator ttsim-private (commit `00111c22`, device grid 8x4), and a Wormhole n300
card. Test file: `tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py`.

| When | Quasar simulator, whole file | Wormhole, whole file | Wormhole kernel binaries against BASE |
|---|---|---|---|
| After the fixes for reviewer 1 | 105 passed, 227 failed | 330 passed, 2 skipped | 715 of 715 identical |
| After the fixes for reviewer 2 | 105 passed, 25 xfailed, 202 failed | 330 passed, 2 skipped | 715 of 715 identical |
| After the fixes for reviewer 3 | 128 passed, 202 failed | 330 passed | 715 of 715 identical |
| After decisions 1 and 2 of the author (test changes and docstring sentence removed) | 103 passed, 227 failed | 330 passed | 715 of 715 identical |

- **Expected result on Quasar, final state.** The 227 failures were 119 tests with a dtype that has no Quasar
  device format, 73 tests that stop on the fixed 8x7 shard grid of the tests
  ([test_fill_pad.py:348-353](tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py#L348-L353)), and 35
  INT32 tests that stop with the `TT_FATAL` of the op. None of these tests passed on Quasar before the review.
  The 103 passing tests are the BFLOAT16 and FLOAT32 cases that fit the 8x4 grid.
- **Kernel binaries.** The test file was run on Wormhole with the kernel sources of BASE and with the fixed
  sources, each with an empty kernel cache. The loadable content of all 715 kernel binaries was identical, so
  the kernel changes do not change the Wormhole code.
- **LLK asserts experiment (R3-F1).** With `TT_METAL_LLK_ASSERTS=1` on the Quasar simulator, the case
  `-k "test_fill_pad_float and BFLOAT16 and 1.5 and 33"` gave 1 passed with the fixed compute kernel. With the
  compute kernel of BASE put in place for the run, the simulator stopped with
  `UnsupportedFunctionality: rv32_ecall_ebreak: inst=0x100073`. The fixed kernel was put back after the run and
  compared with a saved copy.
- **Expected-failure mark with `raises=RuntimeError` (reviewer 2, optional note).** The docstring tests gave 12
  passed and 25 xfailed on the Quasar simulator, and 35 passed and 2 skipped on Wormhole.
- **Builds and format.** The host code was rebuilt after each host change; every build passed.
  `clang-format --dry-run` was clean for the changed C++ files.
- **Decisions 3 to 6.** The edits for these decisions were made after the runs in the table. For decisions 3
  and 4 (a comment, and the text of the `TT_FATAL`) the host code was rebuilt after each edit, and both builds
  passed. After the edit for decision 4, the 22 INT32 cases of `test_fill_pad_int` were run: on the Quasar
  simulator all 22 stopped with `TT_FATAL: ttnn.fill_implicit_tile_padding does not support INT32 on Quasar (the
  Quasar LLK for where_tile supports floating-point data only).`, and on Wormhole all 22 passed. The edits for
  decisions 5 and 6, and the restore of the header lines, changed comments in the kernels, which need no host
  build; no test was run after them. The whole file was not run again after these edits.
- **Not run.** Blackhole (no card on the machine) and the Quasar RTL emulator. The reviewers ran no build and no
  test; they read code only.

## 5. Changed files

The fixes changed these files on top of `9b67c15ca94`. No file was created.

| File | Lines added | Lines removed |
|---|---|---|
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/fill_pad_device_operation.cpp` | 4 | 4 |
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/compute/fill_pad_compute.cpp` | 11 | 10 |
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp` | 3 | 2 |
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp` | 3 | 2 |

What the fixes are, by file:

- `fill_pad_device_operation.cpp`: comment and message of the INT32 check.
- `fill_pad_compute.cpp`: helper renamed to `copy_tile_with_dest_loan`, comment rewritten.
- `fill_pad_sharded_reader.cpp`, `fill_pad_sharded_writer.cpp`: the Quasar line of the helper comment only.

The test file and the docstring have no change on top of `9b67c15ca94`.
