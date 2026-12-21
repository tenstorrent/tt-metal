# Auto review 0000

Target: commit `bab83a96557` on branch `fplavec/69021-matmul-dram-sharded-one-core-mcast` (fix for tenstorrent/tt-metal#69021). Base commit: `75dbe6c132f`. Review date: 2026-12-20.

The fixes from this review were made as edits on top of commit `bab83a96557`. See them with `git diff bab83a96557`.

Files named in this report:

- Main kernel: [reader_bmm_tile_layout_in0_sender_dram_sharded.cpp](ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_dram_sharded.cpp)
- Experimental Quasar kernel: [reader_bmm_tile_layout_in0_sender_dram_sharded.cpp](ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_dram_sharded.cpp)
- Test file: [test_matmul_dram_sharded_multishard.py](tests/ttnn/unit_tests/operations/matmul/test_matmul_dram_sharded_multishard.py)

## Summary per reviewer

| Reviewer | Reviews done | End state |
|---|---|---|
| 1 | 2 | `NO FURTHER COMMENTS` |
| 2 | 2 | `NO FURTHER COMMENTS` |
| 3 | 2 | `NO FURTHER COMMENTS` |

Totals over the distinct issues: 4 fixed (one of them in part), 2 rejected, 2 out of scope, 0 unresolved.

## All issues raised

### Reviewer 1

**R1-F1. The unicast write from a core to itself may fail on Quasar.** The kernel now uses a NoC write to its own core on Quasar in place of the RISC copy, and comments elsewhere in the repository (for example [local_l1_copy.hpp:7-19](ttnn/cpp/ttnn/operations/kernel_helper_functions/local_l1_copy.hpp#L7-L19)) say that such a write fails on the Quasar emulator. Reviewers 2 and 3 raised the same issue.
**Rejected.** On Quasar under ttsim, the two bfloat16 one-core cases pass with the Quasar workaround removed. With the workaround disabled and no fix, the same case stops with `UndefinedBehavior: rocc_cmdbuf_issue_trans: multicast to the sender alone`. The Quasar RTL emulator was not run, so the result for the emulator rests on the statement in issue #69021 that the workaround is no longer needed.

**R1-F2. The copy used a hand-built `UnicastEndpoint`.** The migration guide ([device_api_migration_guide.md:527-548](docs/source/tt-metalium/tt_metal/apis/kernel_apis/data_movement/device_api_migration_guide.md#L527-L548)) says that a copy between two buffers of one core must pass local handles as both endpoints.
**Fixed.** The destination is now a `CoreLocalMem<uint32_t>` handle with empty arguments, in both kernel copies ([main kernel:36-45](ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_dram_sharded.cpp#L36-L45)).

**R1-F3. No test runs the one-core branch of the experimental Quasar kernel.** The new test case calls `ttnn.linear`, which builds only the main kernel. Reviewer 3 raised the same issue.
**Out of scope** for a permanent test. A temporary test ran the one-core case through `ttnn.experimental.quasar.linear` on Quasar under ttsim. The temporary test passed, and the kernel cache showed that the experimental Quasar kernel was compiled in that run. The temporary test was removed after the run.

**R1-F4. The test cannot detect a change of the factory's core placement.** The one-core group exists only while the storage core that the test picks is the core that the program factory assigns to DRAM bank 0. If the factory changes, the test still passes but no longer runs the one-core branch. Reviewers 2 and 3 raised the same issue.
**Fixed in part.** A comment at the place where the test picks the core states the dependency ([test file:26-31](tests/ttnn/unit_tests/operations/matmul/test_matmul_dram_sharded_multishard.py#L26-L31)). The test still cannot detect a mismatch, because Python has no access to the size of the multicast group. Reviewers 2 and 3 suggested a comment in the factory that points at the test, or a new Python binding. Both suggestions are out of scope: such a comment describes distant code, and a binding is new API.

**R1-F5. The module docstring of the test file did not list the new case.**
**Fixed.** The docstring now lists the one-core placement ([test file:5-12](tests/ttnn/unit_tests/operations/matmul/test_matmul_dram_sharded_multishard.py#L5-L12)).

### Reviewer 2

**R2-F1.** Same as R1-F1.

**R2-F2.** Same as R1-F4.

**R2-F3. No test runs the one-core branch with several blocks per shard, or with more than one row of tiles.** Reviewer 3 raised the same issue.
**Out of scope** for a permanent test row. The suggested row `(128, 32, 1, 2, 1)` fails the parameter check in [test file:112](tests/ttnn/unit_tests/operations/matmul/test_matmul_dram_sharded_multishard.py#L112-L112), because every row of `test_dram_sharded_multishard_block` is one block per shard by design. A temporary test on the Wormhole n150 card ran one storage core with 2, 4 and 4 blocks per shard, and all 3 cases passed. The temporary test was removed after the run. The case with more than one row of tiles is not reached by any branch of `multicast_block`, at the base commit or now, because the test helper sets `per_core_M` to 1.

**R2-F4. The header comment of `multicast_block` did not mention the unicast copy.**
**Fixed.** The header comment in both kernel copies now ends with a sentence on the group of one core ([main kernel:21-23](ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_dram_sharded.cpp#L21-L23)).

### Reviewer 3

**R3-F1.** Same as R1-F1.

**R3-F2.** Same as R1-F3.

**R3-F3.** Same as R1-F4.

**R3-F4.** Same as R2-F3.

**R3-F5. The name `multicast_block` no longer matches a function that can send a unicast.** The reviewer marked the rename as optional.
**Rejected.** At the base commit, `multicast_block` already made a copy without a multicast for the one-core group on Quasar. The header comment now states the one-core behavior, and a rename changes several call sites in each kernel copy with no change in behavior.

## Change after the review

On 2026-12-21, after the three reviewers had finished, the helper `_dram_bank0_worker` was removed from the test file. The reviewers read a version in which that helper returned core (0, 0) on Quasar, with a comment that said the Quasar runtime has no assignment of DRAM banks to worker cores. That comment was wrong: the runtime has had such an assignment for Quasar since 2026-10-02 (#58474, [core_assignment.cpp:291-308](tt_metal/common/core_assignment.cpp#L291-L308)). The test now calls `device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)[0]` on every architecture ([test file:26-31](tests/ttnn/unit_tests/operations/matmul/test_matmul_dram_sharded_multishard.py#L26-L31)). No reviewer saw this change.

On Quasar, the factory does not call the runtime. The factory has its own placement ([matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp:134-151](ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp#L134-L151)), which gives DRAM bank 0 the same core (0, 0) as the runtime. The limit in R1-F4 therefore still holds.

## Unresolved issues

No unresolved issues.

Three limits were accepted by the reviewers and stay in the code:

- The Quasar RTL emulator was not run (R1-F1).
- The test cannot detect a future change of the factory's core placement (R1-F4).
- No permanent test covers the experimental Quasar kernel (R1-F3), the one-core branch with several blocks per shard, or blocks with more than one row of tiles (R2-F3).

## Test runs

The same two runs were done after the review fixes and again after the removal of `_dram_bank0_worker`, with the same results:

- Wormhole n150 card: the whole test file, 43 passed and 10 skipped.
- Quasar under ttsim: the two bfloat16 one-core cases, 2 passed.
