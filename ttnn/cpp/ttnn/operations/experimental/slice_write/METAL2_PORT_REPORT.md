# Port Report — `experimental/slice_write`

Port of `ttnn/cpp/ttnn/operations/experimental/slice_write` from the legacy `ProgramDescriptor` API to Metal 2.0.
It is stacked on #68033 (the RMSharded output checks) and must merge after it.

## Outcome

**PORTED** — all three factories, verified on Blackhole (2x p150b). Wormhole was not available locally and is unverified.

| factory | concept | result |
|---|---|---|
| `SliceWriteRMInterleavedProgramFactory` | `CustomProgramSpecFactoryConcept` (override translated) | ported |
| `SliceWriteRMShardedInputProgramFactory` | `ProgramSpecFactoryConcept` | ported |
| `SliceWriteTiledShardedInputProgramFactory` | `ProgramSpecFactoryConcept` | ported |

### Verification

All runs were on Blackhole (p150b). "Before" is the pre-port head, which already carries #68033's two checks; "after" is this port. Every run used `validate_program_args = true` and Watcher (`TT_METAL_WATCHER=10`), except the RMSharded matrix run marked "Watcher off", which used neither.

| test set | before | after |
|---|---|---|
| `data_movement/test_slice_write.py` + `test_slice_write_overlap.py` | 27 passed | 27 passed |
| `data_movement/test_slice.py -k slice_write` | 7 passed | 7 passed |
| nightly `data_movement/test_slice_for_conv.py -k slice_write` | 91 passed | 91 passed |
| `conv/test_conv2d.py -k test_conv_dram` | 17 passed | 17 passed |
| pool `-k dram` (`test_adaptive_pool2d.py`, `test_avgpool2d.py`, `test_maxpool2d.py`) | 74 passed, 12 skipped | 74 passed, 12 skipped |
| `data_movement/test_zero_divisor_guards.py -k slice_write` | 1 passed | 1 passed |

**Bit-exact checks** (scratch harnesses, not committed). Each case saves the full padded output and an adjacent guard tensor, and the after files were compared byte for byte with the before files. Each harness's log text (shapes, rows correct, guard intact) was also identical.

| harness | cases | result |
|---|---|---|
| hpad probe (RMSharded, height padding) | 4 | 4/4 identical, bugs included. The two C = 2 height-padded cases still get 64/128 and 80/128 rows right; the C = 1 and unpadded cases stay exact. |
| RMInterleaved + TiledSharded matrix | 18 + 9 | 27/27 identical. The 3-call cache-hit sequence adds 1, 0 and 0 program-cache entries, as before. One TiledSharded case (`tsh_bf16_bs_unpad`, an input wider than the output) has no torch reference, because the harness's reference cannot express the column drop. For that case only before/after identity is checked. |
| RMSharded matrix | 21 | 18/18 identical up to `bf16_bs_w66_l1`. There, Watcher aborts on the same NoC write (same core, size and L1 addresses) before and after. |
| RMSharded matrix, `bf16_bs_w66_l1` skipped | 20 | 20/20 identical. |
| RMSharded matrix, Watcher off | 21 | 21/21 identical, `bf16_bs_w66_l1` included (64/128 rows, as legacy). |
| zero-volume probe (composite) | 2 | output untouched, as before. |

## Provenance

- **Recipe docs (this port):** `git log -1 --format='%h %cs %s' -- docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/` prints nothing in the port worktree, because the recipe docs there are untracked copies. 27 of the 28 files match `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` blob for blob. The 28th, `analyses/ttnn_op_porting_readiness.csv`, is a local export of the readiness sheet, which this port did not refresh.
- **Audit docs (inherited):** `9df4aa1e011d 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes` (from `METAL2_PORT_BRIEF.md`).

## TTNN ProgramFactory

- **Concepts realized:** as the audit decided. `program_factory_t` (`slice_write_device_operation.hpp:26-29`) keeps all three alternatives, with one Custom factory and two plain spec factories.
- **RMInterleaved override.** `override_runtime_arguments` returns the same `ProgramRunArgs` that `create_program_artifacts` builds.
  - Both call one function, `make_slice_write_rm_run_args` (`slice_write_rm_interleaved_program_factory.cpp:194-261`), so the two cannot drift.
  - That function re-derives every reader and writer RTA, plus the writer's `per_dim_args` array, on every core of the full grid. It also returns both tensor arguments, which is the legacy refresh set.
  - The two null-buffer guards of the legacy override come across verbatim (`:441-444`).
- **Custom `compute_program_hash`:** left intact (`slice_write_device_operation.cpp:102-113`). The device-op files are byte-identical to #68033's head.
- **Pybind entry points removed:** none. `slice_write_nanobind.cpp` binds only the composite.
- **Open items:** none for the concept fit. One device-op comment goes stale; see Open items for downstream.

## Handoff points

none — nothing needed a change outside the op directory, and no shared kernel outside it was edited.

## Successes

- **[Caution: Porting a shared kernel](../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/shared/port_patterns.md#caution-porting-a-shared-kernel) — the census by path.** A filename grep makes `slice_write_writer_interleaved.cpp` look shared with the Quasar copy of the op. Checking the bound *path* showed that the Quasar sharded factories bind their own copy under `experimental/quasar/slice_write/`. That made the sharded writer a rung-3 in-place conversion. The same check showed that the Quasar RM-interleaved factory binds the mainline reader and strided writer (`quasar/slice_write/device/slice_write_rm_interleaved_program_factory.cpp:282-283`, `:289-290`), which forced rung-2 forks for those two.
- **[Pattern: Conditional / optional resource bindings](../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/shared/port_patterns.md#pattern-conditional--optional-resource-bindings).** The legacy strided writer read a `cb_id_out` CTA unconditionally and used it only under `LAST_DIM_STRIDED`. Following the pattern, the fork:
  - drops that CTA;
  - constructs `dfb_out` only under the existing define (`slice_write_writer_interleaved_strided_metal2.cpp:81-84`).
  The host binds `out` only when `stride[-1] != 1` (`slice_write_rm_interleaved_program_factory.cpp:384-407`).
- **[Pattern: Sync-free and single-ended CBs → self-loop DFB](../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/shared/port_patterns.md#pattern-sync-free-and-single-ended-cbs--self-loop-dfb).** The writer alone fills, reads back and drains `c_1`, so the DFB is bound PRODUCER and CONSUMER under one accessor name. The kernel body is unchanged.
- **[Kernel-side whitelist](../../../../../docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/ai/port/metal2_port.md#kernel-side-whitelist), rule 8 (relocate role comments).** The legacy CB-index lines carried the buffers' roles (`// cb for reading in input`, `// cb for reading in output pages for last dim striding`). Those roles now sit at the DFB specs (`slice_write_rm_interleaved_program_factory.cpp:333`, `:388-390`).
- **The TT_FATAL census** caught the two guards the RMInterleaved rewrite dropped. One (the kernel-index check) is subject-deleted. The other is the override's arity check, which the recipe says must come across. It is now a check in the shared run-args function; see Friction.

## Friction

**Gaps**

- **Array views and a legacy pointer block that is over-read.** The legacy strided writer walks its per-dim block through raw pointers from `get_arg_addr(9)`.
  - It reads `rev_stride[1]` after every stick, so on a rank-1 output (`num_dims == 1`) it reads one word past the block. The value is dead there, because a rank-1 tensor has a single stick.
  - The recipe's array idiom (`auto block = get_arg(args::block); block[i]`) puts that read through `ArgArrayView::operator[]` (`tt_metal/hw/inc/experimental/kernel_args.h:128-133`). Its `ASSERT(index < N)` is compiled in whenever Watcher is on, so the faithful idiom would turn a working rank-1 slice_write into a Watcher abort. That follows from the code; the bounds-checked variant was not run on device. The composite passes rank-1 inputs through unchanged, and the bench matrix covers rank 1 (`rmi_bf16_rank1`).
  - Fix taken: both writers keep the legacy pointer walk over the array's storage. In `slice_write_writer_interleaved_strided_metal2.cpp:37-44` and `slice_write_writer_interleaved.cpp:43-47`, `get_arg_addr(N)` becomes `get_arg(args::per_dim_args).begin()`, so every index expression is unchanged.
  - The recipe only covers `get_arg_val(base + i)` blocks. It should say what to do with a `get_arg_addr` pointer block, and warn that the view's bounds check can turn a latent legacy over-read into a Watcher failure. Here that is a behaviour change on a debug path, which the port must not make.
- **Override guards whose subject is the `Program&`.** The recipe says an `override_runtime_arguments` guard is never subject-deleted.
  - The legacy override's arity check compared the cached program's positional RTA vector with the recomputed one (`TT_FATAL(args.size() == expected.size(), …)`). The Metal 2.0 override has no `Program&` to read.
  - The framework's own check, `ValidateSuppliedArrayArgValues` (`tt_metal/impl/metal2_host_api/program_run_args.cpp:106-134`), runs on the hit path only when `validate_program_args` is on. That setting is off by default (`ttnn/api/ttnn/config.hpp:31`, `ttnn/api/ttnn/mesh_device_operation_adapter.hpp:54-57`).
  - So the guard was translated, not dropped: the shared run-args function checks each recomputed writer vector against the array length the spec declares (`slice_write_rm_interleaved_program_factory.cpp:227-232`). That runs on every miss and every hit, as the legacy check did.
  - The recipe could name this case: a guard on the cached `Program`'s argument arity, and what its Metal 2.0 translation is.
- **TT_FATAL census `BASE` on a stacked PR.** The recipe takes `BASE=$(git merge-base origin/main HEAD)`. For a port stacked on an unmerged PR, that base predates #68033, so #68033's two device-op guards would show up as `>` lines "outside the factory", which reads as a scope violation. The census here used the pre-port head (`d95491b34f7f`).

**Confusion**

- **"One legacy block becomes one array" when the host builds the block from several vectors.** `get_slice_write_runtime_args_rm` appends four separate vectors (unpadded counts, padded counts, start ids, strides). The kernel reads them as four sub-pointers off one base. The port keeps one array per writer (`per_dim_args`, 4·`num_dims` and 3·`num_dims` words), which is the literal reading of "don't split one legacy block". Four arrays would have kept the kernel's names, and the index arithmetic would also have been unchanged. The rule could say which reading it means when the two coincide.
- **The `cb` grep and the TT_FATAL census pull in opposite directions.**
  - Renaming `input_cb_data_format` / `output_cb_data_format` to clear the `cb` grep changes the text of the data-format guard in both sharded factories. The census then reports a `<`/`>` pair for a guard whose check is unchanged.
  - The recipe also says the `cb` grep should return zero over the op directory. That cannot hold here: the two forked originals stay on the legacy API for the Quasar copy, and they account for all 24 hits.
  - Both outcomes are expected; the checklist could say so.

## Open items for downstream

- **Shared kernel touches.**
  - `ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp`
    - Rung: **reused the existing fork** `reader_unary_sharded_metal2.cpp`; no new file. Bound by both sharded factories.
    - Remaining legacy consumers of the original: `data_movement/sharded_partial/sharded_to_interleaved_partial`, and the gtest `tests/ttnn/unit_tests/gtests/test_generic_op.cpp`.
  - `ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/slice_write_reader_interleaved.cpp`
    - Rung: **created the fork** `slice_write_reader_interleaved_metal2.cpp`. The pointer comment landed in the original.
    - Remaining legacy consumer: `experimental/quasar/slice_write` (RM-interleaved factory).
  - `ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/slice_write_writer_interleaved_strided.cpp`
    - Rung: **created the fork** `slice_write_writer_interleaved_strided_metal2.cpp`. The pointer comment landed in the original.
    - Remaining legacy consumer: `experimental/quasar/slice_write` (RM-interleaved factory).
  - `ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/slice_write_writer_interleaved.cpp`
    - Rung: **in-place modification**. Its bundled set is the RMSharded and TiledSharded factories, which both converted here.
    - No remaining consumers: the Quasar sharded factories bind their own copy.
- **Stale device-op comment after the port.** #68033's second check (`slice_write_device_operation.cpp:91-92`) says the factory "uses the output's logical row bytes as the TensorAccessor page size". After the port the writer passes no page size; the binding supplies the output's aligned page size.
  - The check is still needed for this PR, which must not change behaviour. It may now be relaxable: the earlier probe saw a width-padded output write 64/64 rows with the third argument dropped.
  - Relaxing it needs its own change, with on-device evidence across the configurations the audit listed.
- **RMSharded legacy bugs, preserved as instructed.**
  - Height-padded output with C > 1: the hpad probe's 64/128 and 80/128 rows, identical before and after.
  - Unaligned block-shard rows: `bf16_bs_w66_l1` trips Watcher's "invalid address alignment in NOC transaction" on the writer, before and after the port.
- **Latent over-read in the strided writer** (both the original and the fork): rank-1 outputs read `rev_stride[1]` one word past the per-dim block. The read is dead, but it blocks moving both writers to bounds-checked `per_dim_args[i]` indexing. Fix the read first; for example, skip the stride step on the last stick, or send a padded stride block.
- **Dead plumbing left in place.**
  - `emplace_slice_write_runtime_args` and `kSliceWriteAddressArgIdx` (`device/slice_write_device_operation_types.hpp:31-51`) have no callers, and their comment describes the legacy RTA 0. That header holds the device op's types and was left untouched.
  - `make_slice_cb_descriptor` (`experimental/padded_slice/device/slice_cb_descriptor.hpp`) now has no callers anywhere.
  - The positional helpers still emit slot 0 (the old address slot) and the reader's never-read slot 7. The factories skip both when mapping slots to names, which kept the helpers' arithmetic byte-for-byte. Folding the helpers into named construction is a follow-up cleanup.
  - Unused locals stay in `SliceWriteRMShardedInputProgramFactory::create_program_artifacts`: `num_input_sticks_per_dim`, `num_output_sticks_per_dim`, `id_per_dim` and `accumulated_total_per_dim`, filled by a legacy copy of the helper's loop. (`num_dims` is used now: it sizes `per_dim_args`.)
- **Zero-volume inputs.** `num_read_per_barrier` is 0 only for a zero-volume input, which Metal 2.0 would reject as a DFB with `num_entries = 0`. The composite returns before the device op for an empty slice (`slice_write.cpp`, "Empty tensor slice"), and a bench probe confirmed that legacy behaves the same. Only a direct `ttnn::prim::slice_write` call could reach the factory with one.
- **Wormhole** is unverified locally. Nothing in the port is architecture-specific: both DM configs use the arch-agnostic helpers.
