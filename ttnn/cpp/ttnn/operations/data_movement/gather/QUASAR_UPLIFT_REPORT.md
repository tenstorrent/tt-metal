# Quasar uplift report: `ttnn.gather`

Recipe: `docs/source/ttnn/ttnn/ai/quasar_porting.md`. Work dates: 2026-12-03 and 2026-12-04.
Branch `fplavec/gather_quasar`, on commit `d36b41f0988`. Nothing is committed.

## Status: GREEN, with limits on Quasar

`ttnn.gather` now runs on Quasar for the cases listed in [What works on Quasar](#what-works-on-quasar).
The other cases stop with a `TT_FATAL` that states the rule. The limits come from ops that gather
calls, not from gather.

Tested: Wormhole n300 (device) and Quasar on the ttsim functional simulator. Not tested: Blackhole
and the Quasar RTL emulator.

## What Quasar rejected in gather's own programs

`ttnn.gather` has seven program factories: four native factories in
[device/gather_program_factory.cpp](device/gather_program_factory.cpp#L62-L63) and three in
[codegen/gather_codegen_program_factory.cpp](codegen/gather_codegen_program_factory.cpp#L264-L265).
All kernels are data movement kernels. On Quasar only the four native factories are used (see
[The three codegen factories are not changed](#the-three-codegen-factories-are-not-changed)).

The native factories had three constructs that Quasar rejects when the host builds the program:

1. **The index DataflowBuffer (DFB) declared the data format `UInt16` or `UInt32`.** Quasar accepts
   neither as a DFB data format
   ([tt_backend_api_types.cpp](../../../../../../tt_metal/common/tt_backend_api_types.cpp#L97-L123),
   check in [dfb.cpp](../../../../../../tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp#L157-L165)).
   The index tensor of gather is always UINT16 or UINT32, so this stopped every call. This is the
   failure that the tests showed on the code before the change.
2. **The reader kernel was bound to the index DFB as producer and as consumer.** Quasar rejects
   this for a data movement kernel
   ([dfb.cpp](../../../../../../tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp#L664-L678)).
   The check for item 1 runs first, so the tests did not reach this one.
3. **The input and output DFBs declared `UInt16` or `UInt32` for a UINT16 or UINT32 input tensor.**

## The changes

| File | Change |
|---|---|
| [device/gather_program_factory.cpp](device/gather_program_factory.cpp#L154-L158) | In all four factories the index data is held in a `ScratchpadSpec` of the size of the removed index DFB, with one `ScratchpadBinding` on the reader. A scratchpad has no producer, no consumer and no data format, so this removes items 1 and 2. In the two tile factories the reader gets the compile-time argument `input_index_tensor_data_format_size`. |
| [device/gather_program_factory.cpp](device/gather_program_factory.cpp#L43-L58) | New helper `get_gather_dfb_data_format`. On Quasar the input and output DFBs declare `RawUInt16` and `RawUInt32` for unsigned tensors. This removes item 3. It is the approach of `get_slice_dfb_data_format` in the slice op. On Wormhole and Blackhole the helper returns the same format as before. |
| [device/kernels/dataflow/gather_common.hpp](device/kernels/dataflow/gather_common.hpp#L12-L20) | New alias `type_from_data_format_size_t`: the element type for an element size, with the same four cases as the `switch` in `get_value_from_tile`. |
| [gather_reader_single_row_single_core.cpp](device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L145-L186), [gather_reader_single_row_multi_core.cpp](device/kernels/dataflow/gather_reader_single_row_multi_core.cpp#L83-L131), [gather_reader_rm_single_row_single_core.cpp](device/kernels/dataflow/gather_reader_rm_single_row_single_core.cpp#L41-L73), [gather_reader_rm_single_row_multi_core.cpp](device/kernels/dataflow/gather_reader_rm_single_row_multi_core.cpp#L45-L76) | Index DFB replaced by `Scratchpad`. The four FIFO calls on the index DFB are removed. Index values are read from the scratchpad inside a `scoped_lock`. |
| [gather.cpp](gather.cpp#L95-L129) | Two checks for Quasar only, described in [Limits on Quasar](#limits-on-quasar). |

The op directory and the namespace are unchanged. No file outside the op directory is changed. The
four writer kernels are unchanged.

Details that a reviewer should check:

- **Size and alignment of the scratchpad.** The index DFB had one entry. The scratchpad has the
  size of that entry. The runtime aligns a scratchpad to the DRAM allocator alignment
  ([program.cpp](../../../../../../tt_metal/impl/program/program.cpp#L2449-L2453)), which is 32 bytes
  on Wormhole and 64 bytes on Blackhole and Quasar. The SRAM alignment is 16 bytes on the three
  architectures. The row-major multi-core factory needs this alignment for its NoC reads.
- **Index element size in the tile readers.** The tile readers computed it from
  `get_tile_size(dfb::input_index_tensor)`. A scratchpad has no `get_tile_size`, so the tile
  factories pass `input_index_tensor_data_format_size`, the name and the value that the row-major
  factories already passed. See [Differences from the recipes](#differences-from-the-recipes).
- **Cache on Quasar.** The readers read the index values through the cache, inside a `scoped_lock`
  that is taken after the NoC read barrier and released at the end of the loop iteration. On a
  Quasar data movement core the lock invalidates the L2 cache range when it is taken and flushes
  the range when it is released. On Wormhole and Blackhole it does no cache operation
  ([scoped_lock_cache_ops.h](../../../../../../tt_metal/hw/inc/internal/scoped_lock_cache_ops.h#L14-L30)).
  The scatter reader uses the same sequence
  ([reader_scatter.cpp](../scatter/device/kernels/dataflow/reader_scatter.cpp#L178-L196)).
- **Raw formats.** The gather kernels copy elements as bytes and use the DFB data format only to get
  the tile size. `RawUInt16` and `RawUInt32` have the same tile size as `UInt16` and `UInt32`.

## What works on Quasar

On ttsim, gather gives the same result as `torch.gather` when all of these are true:

- The gather dimension is the last dimension.
- The tensors are in ROW_MAJOR layout, or are in TILE layout with last two dimensions that are
  multiples of 32.
- The index tensor is not sharded in a way that gather must first move to interleaved memory.

Within these conditions the tests passed for input dtypes BFLOAT16, FLOAT32, INT32, UINT16 and
UINT32 (the last two in TILE layout only), index dtypes UINT16 and UINT32, DRAM and SRAM
interleaved memory, and all four native factories.

## Limits on Quasar

Before it starts its own program, `ttnn::gather` runs other ops on the tensors. These ops declare
DFBs with the data format of the tensor, so Quasar rejects them for a UINT16 or UINT32 tensor. The
index tensor is always such a tensor.

| Case | Op that Quasar rejects | What gather does now |
|---|---|---|
| The gather dimension is not the last dimension | transpose or permute, to move the dimension to the end | `TT_FATAL` with the rule ([gather.cpp](gather.cpp#L167-L174)) |
| TILE layout and the last two dimensions are not multiples of 32 | `fill_implicit_tile_padding` (the `fill_pad` op, which has a compute kernel) | `TT_FATAL` with the rule ([gather.cpp](gather.cpp#L113-L129)) |
| Sharded ROW_MAJOR index tensor that gather moves to interleaved memory | the `copy` op (DFB `unit`) | No gather check. The call stops in the `copy` op with the format message. |

The two checks apply to the index tensor, and to the input tensor when its dtype is UINT16 or
UINT32. Both messages give the full rule
([gather.cpp](gather.cpp#L104-L111)), so that a caller who breaks one part also learns the other
part. The caller has to prepare the tensor on the host, because a transpose on the device has the
same limit.

These limits end when the transpose, `fill_pad` and `copy` ops accept UINT16 and UINT32 tensors on
Quasar. Then the two checks in `gather.cpp` can be removed.

## The three codegen factories are not changed

The three factories in `codegen/` bind their reader to the index DFB in the same way
([lines 327-336](codegen/gather_codegen_program_factory.cpp#L327-L336),
[lines 503-512](codegen/gather_codegen_program_factory.cpp#L503-L512),
[lines 678-687](codegen/gather_codegen_program_factory.cpp#L678-L687)).
`ttnn::gather` selects them only when `codegen_supported_on_arch` returns true
([gather.cpp](gather.cpp#L614-L617)), and that function returns true only for Wormhole and
Blackhole ([common.cpp](../common/common.cpp#L1364-L1371)). `ttnn::tosa::gather` calls
`ttnn::gather`. So a change to them would change Wormhole and Blackhole code with no effect on
Quasar. They need the same changes before that function is extended to Quasar.

## Test results

All runs used the build `./build_metal.sh -e --enable-fake-kernels-target`. Logs are in
`/localdev/fplavec/git_2026_12_03_gather_quasar/uplift_logs/`.

**Wormhole n300, device.** The set is the six gather test files:
`tests/ttnn/unit_tests/operations/data_movement/test_gather.py` and `test_tosa_gather.py`, and in
`tests/ttnn/nightly/unit_tests/operations/data_movement/` the files `test_gather.py`,
`test_gather_codegen_routing.py`, `test_gather_invalid_indices.py` and
`test_universal_input_tm_gather.py`.

| Code | Result | Log |
|---|---|---|
| Scratchpad change only | 343 passed, 1 xfailed, 0 failed | log lost when the session ended |
| All changes, before the final message text | 343 passed, 1 xfailed, 0 failed | `wh_full_2.log` |
| Final code | 343 passed, 1 xfailed, 0 failed | `wh_full_3.log` |

The xfailed test is `test_gather_codegen_trace_capture_under_pressure`, which the test file marks
for issue #46533. It is in the codegen path. The set was not run on the code before the changes.

**Quasar, ttsim** (`ttsim-private` commit `00111c22`, slow dispatch, 2x1 worker grid as in CI, unless
stated). The two runs of 61 and 71 tests used the code before the last change of the message text in
`gather.cpp`. That change did not change a condition.

| Run | Result | Log |
|---|---|---|
| Code before the changes: 6 tests (tile, row-major, the four index dtype and layout cases) | 6 failed: `DFB 'input_index_tensor' has data format 'UInt16'` or `'UInt32'` | `qsr_baseline.log` |
| Final code: the same 6 tests and the 14 input dtype tests | 20 passed | `qsr_final_sanity.log` |
| 61 unit tests of `test_gather.py` (general, preallocated output, rank 1, multicore, dtype, cache run, sub core grids, rejects, rank mismatch) | 35 passed. 23 stopped in the two new checks. 3 failed for the reasons below. | `qsr_batch_a2.log` |
| 71 unit tests (rank above 4 in three routes, row-major output, dtype tables) | 23 passed. 48 stopped in the two new checks. | `qsr_batch_b2.log` |
| Tile multi-core factory: `test_gather_long_tensor` with tensors 63 tiles wide | passed | `qsr_multicore_tile.log` |
| Row-major multi-core factory: 3 cases with index widths 2048, 2048 and 4000 elements, script `rm_multicore_check.py` | 3 equal to `torch.gather` | `qsr_rm_multicore.log` |

The 3 other failures:

- `test_gather_sub_core_grids` (2 cases): the test asks for core ranges up to row 6. The simulator
  grid is 2x1 with the CI setting and 8x4 by default (`qsr_default_grid.log`), so the host rejects
  the placement. This is a limit of the test on this grid.
- `test_gather_rank1_nd_sharded_input`: it needs more cores than the 2x1 grid. With the default
  grid it stops in the `copy` op, the third row of the table in [Limits on Quasar](#limits-on-quasar).

Not run on Quasar:

- The large cases of `test_gather_long_tensor`, `test_gather_multirow` and `test_gather_cache_run`.
  One case with tensors 2048 tiles wide ran 5 hours on ttsim without an end and was stopped. The
  63-tile case of the same factory took about 5 minutes, so the size explains the time.
- The tests of the codegen path, and the nightly test files.
- ROW_MAJOR layout with a UINT16 or UINT32 input tensor.

## Recipe sections 7 and 8

**Applied.**

- Sections 6 and 10: data movement self-loop DFB converted to `Scratchpad`.
- Section 7, "Quasar has Int32, no uint16/uint32": raw formats on gather's own DFBs, and the two
  checks for the helper ops.

**Checked by reading the code, no change needed.**

- `finish()` balance (section 7). For each native factory, on each core the writer pushes to the
  input DFB the number of entries that the reader pops, and the reader pushes to the output DFB the
  number of entries that the writer pops. This holds on the early `break` of the tile multi-core
  kernels, on the `pop_front` and `continue` path of the tile multi-core reader, and on the early
  `return` of the row-major multi-core kernels for a core with no work. The Quasar runs ended
  without a hang.
- No `disable_dfb_implicit_sync_for_all` and no `disable_implicit_sync_for`. The factories use the
  helpers in
  [datamovement_kernel_config.hpp](../../core/data_movement_kernel/datamovement_kernel_config.hpp#L24-L40)
  with the default argument. The kernels use explicit `reserve_back`, `push_back`, `wait_front` and
  `pop_front`.
- No semaphore, no multicast, no `evil_set_*`, no `get_local_cb_interface`, no `fifo_page_size`, no
  manual `invalidate_l2_cache_range` or `flush_l2_cache_range`, and no DFB with `borrowed_from`.
- The section 7 items for compute kernels do not apply, because the op has no compute kernel.
- `opt_level` is not changed.

**Not shown by ttsim.** ttsim is a functional simulator. My guess is that it cannot show cache
problems: a comment in [common.hpp](../common/kernels/common.hpp#L176-L183) says that craq-sim has
flat memory and that such problems appear on RTL or silicon. Two items therefore wait for a run on
the RTL emulator:

1. The readers depend on `scoped_lock` to see NoC-written scratchpad data. On 2026-12-03 the owner
   of this uplift judged this use sufficient, because many ops depend on `scoped_lock`, so a defect
   in the lock would break those ops too. One kernel does it differently: the indexed_fill reader
   reads through an address that does not use the cache
   ([indexed_fill_reader.cpp](../indexed_fill/device/kernels/dataflow/indexed_fill_reader.cpp#L54-L65)).
   That code was merged on 2026-09-18, the same day that `scoped_lock` got its cache operations for
   scratchpads. If gather output on the emulator shows values gathered with the indices of an
   earlier tile, report it to the runtime team as a `scoped_lock` problem.
2. The readers read the input DFB and write the output DFB with the CPU, through `get_read_ptr()`
   and `get_write_ptr()`, without `scoped_read_lock` or `scoped_write_lock`
   ([single-core tile reader](device/kernels/dataflow/gather_reader_single_row_single_core.cpp#L169-L170)).
   This code is not changed. Recipe section 8.3 names the scoped locks as the mechanism to use if
   stale data is seen.

## Deferred and follow-up items

- **Unsigned tensors in the helper ops.** Transpose, `fill_pad` and `copy` reject UINT16 and UINT32
  tensors on Quasar. `fill_pad` passes the data through a compute kernel, so the raw-format remap
  is not a safe fix there: the typecast op reports wrong values for that remap on a compute path
  ([typecast_device_op.cpp](../../copy/typecast/device/typecast_device_op.cpp#L99-L109)).
- **Codegen factories.** They need the scratchpad change and the raw formats before
  `codegen_supported_on_arch` is extended to Quasar.
- **One helper for the raw formats.** `get_gather_dfb_data_format` repeats the logic of
  `get_slice_dfb_data_format`. A shared helper would be outside this op directory.
- **Tests for Quasar.** The existing tests have no Quasar expectations, so on Quasar many of them
  stop in the two checks. Tests for the two messages were not added.
- **Row-major writers pass raw DFB addresses to the NoC helpers**
  ([single-core row-major writer](device/kernels/dataflow/gather_writer_rm_single_row_single_core.cpp#L43-L62)).
  This works on Quasar, because `Noc` maps the addresses back to the cached view
  ([noc.h](../../../../../../tt_metal/hw/inc/api/dataflow/noc.h#L141-L150)).
- **`docs/Gather.md` describes legacy circular buffers** ([Gather.md](docs/Gather.md#L317-L329)).
  It was out of date before this change and is not updated here.

## Parity claim for Wormhole and Blackhole

The scratchpad change is not guarded by `ARCH_QUASAR`. On Wormhole and Blackhole after the change:

- Each reader issues the same NoC read of the index data, with the same source page, offset and
  size, followed by the same read barrier, and reads the same index elements with the same element
  type.
- The four FIFO calls on the index DFB are gone. One kernel made all four calls, so they
  synchronized nothing.
- `scoped_lock` does no cache operation.
- The index data is at a different SRAM address on the core.

The raw formats and the two checks are guarded for Quasar. The writer kernels, the input DFB, the
output DFB, the runtime arguments and the hardware configurations are textually unchanged.

On Wormhole the six test files pass with the same counts for the scratchpad change alone and for
the final code. Blackhole was not run.

## Differences from the recipes

- The canonical pass `dm_self_loop_dfbs.md` says to stop when a kernel reads format metadata of the
  DFB, and says not to add a compile-time argument. The tile readers read
  `get_tile_size(dfb::input_index_tensor)`. A compile-time argument is used here. The condition for
  its correctness is the one that the removed constant had: the program cache key must include the
  dtype of the index tensor. The row-major factories of the same op already passed the same
  argument.
- Recipe section 9 of `quasar_porting.md` gives builds and tests to the user. On 2026-12-03 the user
  asked for the builds and test runs in this report.
- The two checks in `gather.cpp` were added at the request of the user on 2026-12-04, after the
  Quasar runs showed the failures in the helper ops.

## Commands used

Run from the repository root.

```bash
./build_metal.sh -e --enable-fake-kernels-target
./create_venv.sh
```

Wormhole:

```bash
source python_env/bin/activate && TT_METAL_FORCE_JIT_COMPILE=1 pytest \
  tests/ttnn/unit_tests/operations/data_movement/test_gather.py \
  tests/ttnn/unit_tests/operations/data_movement/test_tosa_gather.py \
  tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather.py \
  tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py \
  tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_invalid_indices.py \
  tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py
```

Quasar on ttsim. `--timeout` of pytest does not stop a test that is inside the simulator, so the
`timeout` command sets the limit:

```bash
export TT_METAL_SIMULATOR=/localdev/$USER/ttsim-private/src/_out/qsr/libttsim.so
export TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2"
source python_env/bin/activate && timeout --signal=INT --kill-after=20s 9m pytest -v --timeout=300 \
  "tests/ttnn/unit_tests/operations/data_movement/test_gather.py::test_gather_general[input_shape=[32, 64, 128]-index_shape=[32, 64, 128]-dim=-1]"
```
