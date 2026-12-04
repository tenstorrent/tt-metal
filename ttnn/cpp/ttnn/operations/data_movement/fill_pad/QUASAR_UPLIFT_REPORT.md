# Quasar uplift report: `ttnn.fill_implicit_tile_padding` (`fill_pad`)

Recipe: `docs/source/ttnn/ttnn/ai/quasar_porting.md`. Report date: 2026-12-04. Branch:
`fplavec/fill_pad_quasar`.

## Status: GREEN for BFLOAT16 and FLOAT32, RED for INT32

- **BFLOAT16 and FLOAT32: GREEN, with three kernel changes applied.** After the changes, both dtypes
  give bit-exact results on the Quasar simulator for interleaved tensors and for height, width and
  block SRAM-sharded tensors, with and without LLK asserts.
- **INT32: RED, not supported. The op rejects it with a `TT_FATAL`.** The Quasar `where` LLK is
  written and tested for floating-point operands only, and the op needs it to choose between the data
  value and the fill value of each element. Change 4 makes the op stop with a clear message. The
  missing LLK support is an item for the LLK team. See
  [INT32 on Quasar](#int32-on-quasar-open-item-for-the-llk-team).
- **UINT32, UINT16, BFLOAT8_B and BFLOAT4_B: not available on Quasar.** Quasar has no device format
  for these dtypes, and the runtime stops with a clear `TT_FATAL` before any kernel runs. The op is
  not changed for them.
- **Wormhole: unchanged.** All 330 tests of the op pass on a Wormhole n300 card, and every kernel
  binary that the test file builds for Wormhole is identical before and after the changes.
- **Not run:** Blackhole (the machine has no Blackhole card) and the Quasar RTL emulator. The
  commands are in [Commands to run](#commands-to-run).

The diff is three kernel files and one check in the device operation.

## The op in brief

The op fills the padding of the last tile row and the last tile column of a tiled tensor with a
value. It has two Metal 2.0 factories (`create_program_artifacts`) in
[fill_pad_program_factory.cpp](device/fill_pad_program_factory.cpp#L55-L56):
`FillPadProgramFactory` for interleaved and DRAM-sharded tensors, and
`FillPadL1ShardedProgramFactory` for SRAM-sharded tensors
([second factory](device/fill_pad_program_factory.cpp#L356-L357)).

Each factory places three kernels on a core:

- A reader that copies border tiles into the DFB `data_in`.
- A compute kernel that copies the data tile and one or two mask tiles into Dest, fills one Dest tile
  with the fill value, chooses for each element between the data value and the fill value with
  `where_tile`, and packs the result into the DFB `data_out`.
- A writer that builds the mask tiles once (DFBs `right_mask` and `bot_mask`) and writes the tiles of
  `data_out` back to the tensor.

All four DFBs connect two different kernels. No DFB is a self-loop, and no DFB borrows tensor memory.

## What failed on Quasar before the changes

Two Quasar simulators were used (see [Test results](#test-results) for what they are). The Quasar
simulator device has an 8x4 compute grid.

| Case | Result with the original code |
|---|---|
| BFLOAT16 | Passed on both simulators. |
| BFLOAT16, 33x33 tensor, LLK asserts on | An LLK assert stopped the unpack thread on two cores. ttsim-private: `UnsupportedFunctionality: rv32_ecall_ebreak: inst=0x100073`. craq-sim: `EBREAK: halted tile=T8` and `tile=T0`, then the test did not end. |
| FLOAT32 | ttsim-private stopped with `UnsupportedFunctionality: sfpu_dest_mode: fmt=255`. On craq-sim all 33 FLOAT32 cases of `test_fill_pad_float` gave wrong data. |
| INT32 | craq-sim: `UndefinedBehavior: qsr_check_unpack_conversion: UNPACKER_0 ILLEGAL_FORMAT_CONVERSION: Int32(8) -> Int32(8) to SrcA`. ttsim-private: `UnimplementedFunctionality: check_unpack_formats: in_fmt=8 out_fmt=8 to_dest_like=0`. |
| UINT32, UINT16 | `TT_FATAL: DFB 'data_in' has data format 'UInt32' which is not supported on architecture quasar` (the same text with `UInt16`). |
| BFLOAT8_B, BFLOAT4_B | `TT_FATAL: DFB 'in' has data format 'Bfp8_b' which is not supported on architecture quasar`. The DFB `in` belongs to `ttnn.typecast`, which the op calls first for block-float inputs. |

## The changes

### 1. Compute kernel: each copy into Dest runs inside a Dest loan

File: [fill_pad_compute.cpp](device/kernels/compute/fill_pad_compute.cpp#L14-L22).

For FLOAT32 the factory asks for unpack straight to Dest
([factory](device/fill_pad_program_factory.cpp#L235-L246)). On Quasar an unpack straight to Dest does
not synchronize with the MATH thread by itself. The compute API says that the kernel must put such a
copy between `tile_regs_borrow` and `tile_regs_return`
([reg_api.h](../../../../../../tt_metal/hw/inc/api/compute/reg_api.h#L115-L147),
[copy_tile](../../../../../../tt_metal/hw/inc/api/compute/tile_move_copy.h#L117-L118)). Without the
loan the unpacker can write into the wrong Dest section, and the SFPU then reads a section that has
no data. This is the FLOAT32 failure in the table above.

The kernel has a small helper, `copy_tile_to_dst`, that puts `copy_tile` inside a loan, and the five
`copy_tile` calls go through the helper. `eltwise_sfpu.cpp` uses the same three calls
([eltwise_sfpu.cpp](../../eltwise/unary/device/kernels/compute/eltwise_sfpu.cpp#L39-L41)).

The helper has no `#ifdef`. `tile_regs_borrow` and `tile_regs_return` have an empty body on Wormhole
and Blackhole, and on Quasar they do nothing when the kernel unpacks to SrcA (BFLOAT16).

Evidence on ttsim-private: the original kernel stops with `sfpu_dest_mode: fmt=255` on the first
FLOAT32 case. With the change, all FLOAT32 cases pass.

### 2. Compute kernel: a no-op unpack before each mask is popped

File: [fill_pad_compute.cpp](device/kernels/compute/fill_pad_compute.cpp#L164-L180).

The kernel waits for each mask tile once at the start
([wait](device/kernels/compute/fill_pad_compute.cpp#L137-L144)) and pops each mask once at the end.
A core whose tiles all belong to one phase never unpacks the other mask. For example, a core with
right-column tiles only never reads the bottom mask. For that mask the kernel does `wait_front` and
then `pop_front` with no unpack of that DFB between the two calls. Quasar does not allow this pair
(TEN-4746, recipe section 7,
[llk_tdma_guard.h](../../../../../../tt_metal/tt-llk/tt_llk_quasar/common/inc/llk_tdma_guard.h#L7-L17)).

This occurs in normal use:

- Interleaved factory: a tensor with right and bottom padding, when the work split gives a core tiles
  of one phase only. A 33x33 tensor has three border tiles, and they go to three cores.
- SRAM-sharded factory: every working core gets both masks
  ([factory](device/fill_pad_program_factory.cpp#L562-L569)), so every core that touches one edge only
  has the pair.

The change adds `dummy_unpack(<mask>)` before each mask `pop_front`, inside `#ifdef ARCH_QUASAR`.
`reduce_nc_sfpu.cpp` has the same guarded call
([reduce_nc_sfpu.cpp](../../experimental/reduction/fast_reduce_nc/device/kernels/reduce_nc_sfpu.cpp#L35-L38)).

Evidence: with LLK asserts on, the original kernel stops on the 33x33 BFLOAT16 case on both
simulators. With the change the same case passes on both simulators. Without LLK asserts both
simulators pass with or without the change, because a functional simulator does not model the
hardware race.

### 3. SRAM-sharded reader and writer: direct copy on Quasar in place of a NoC loopback

Files: [fill_pad_sharded_reader.cpp](device/kernels/dataflow/fill_pad_sharded_reader.cpp#L34-L62) and
[fill_pad_sharded_writer.cpp](device/kernels/dataflow/fill_pad_sharded_writer.cpp#L45-L73).

The two kernels moved each tile between the shard of the core and a DFB with a NoC transfer whose
source and destination are the same core. Recipe section 6 says that such a transfer can stall or
lose the data on the Quasar emulator, and says to use a direct copy
([recipe](../../../../../../docs/source/ttnn/ttnn/ai/quasar_porting.md#L110)). The helper
[local_l1_copy.hpp](../../kernel_helper_functions/local_l1_copy.hpp#L7-L19) says the same, and several ops
on `main` already copy with the RISC core on Quasar (for example
[layernorm](../../normalization/layernorm/device/kernels/dataflow/writer_unary_sharded_ln_rm_gb.cpp#L126-L128)
and
[paged_cache](../../experimental/paged_cache/device/kernels/dataflow/writer_update_cache_interleaved_start_id.cpp#L141-L154)).

Each kernel has one helper (`read_shard_tile`, `write_shard_tile`). On Wormhole and Blackhole the
helper holds the original two NoC calls. On Quasar the helper copies the tile word by word, and it
uses the scoped locks of `LocalTensorAccessor` and `DataflowBuffer`, which do the data cache
operations and the ordering before the `push_back` or `pop_front` that follows.

**This change was not seen to be needed on a simulator.** The NoC loopback passes on both
simulators, so the stall on the emulator could not be reproduced. The change follows the recipe and
the practice on `main`. What was tested is that the Quasar copy path gives correct results on
ttsim-private for height, width and block sharding. An emulator run must confirm the change.

`local_l1_copy` is not used, because it takes two raw addresses that the caller already holds in the
uncached view. A `LocalTensorAccessor` gives the shard through the cached view, and the scoped lock
is the API that makes that view safe to read and write.

### 4. Device operation: INT32 on Quasar stops with a `TT_FATAL`

File: [fill_pad_device_operation.cpp](device/fill_pad_device_operation.cpp#L31-L37).

`validate_on_program_cache_miss` rejects an INT32 input when the device is Quasar, with the message
`FillPad does not support INT32 on Quasar (the Quasar where LLK supports floating-point data only).`
The reason is in [INT32 on Quasar](#int32-on-quasar-open-item-for-the-llk-team): the op has no
correct INT32 path on Quasar. `ttnn.typecast` and tilize reject their unsupported Quasar cases in the
same way.

Before this check, an INT32 input stopped the simulator process (see the table above), and the
result on hardware was not known. With the check, the caller gets a Python `RuntimeError`, no kernel
runs, and the simulator keeps running.

Evidence on ttsim-private: the 51 INT32 tests of the test file now run in one process. 35 end with
this `TT_FATAL`, and 16 end earlier on the fixed shard grid of the tests. The scratch script got the
`TT_FATAL` for all 45 INT32 cases (interleaved, height, width and block sharding), so both factories
are covered.

The condition of the check is false unless the device is Quasar. On Wormhole the INT32 tests pass as
before.

## INT32 on Quasar: open item for the LLK team

The op rejects INT32 on Quasar (change 4). This section gives the reason. Without the check, INT32
fails in two steps.

**Step 1: the unpack.** With the default unpack mode, the unpacker gets an Int32 tile to convert
into SrcA. Both simulators reject this (see the table above). The tilize factory has the same rule:
"Quasar unpacks Int32 only into DEST"
([tilize factory](../tilize/device/tilize_multi_core_default_program_factory.cpp#L153-L161)). The fix
for this step is known and was tried on 2026-12-04: in both factories, also set `UnpackToDest` for
the consumed DFBs when the dtype is INT32 and the device is Quasar.

```cpp
const bool unpack_to_dest = is_fp32 || (is_int32 && device->arch() == tt::ARCH::QUASAR);
...
if (unpack_to_dest) {  // was: if (is_fp32)
    compute_hw.unpack_modes.insert({DATA_IN, UnpackMode::UnpackToDest});
    ...
```

With this change the unpack was accepted on both simulators.

**Step 2: the choice between data value and fill value.** The Quasar `where` LLK accepts
floating-point operands only: it has a
`static_assert` with the text "WHERE requires floating-point operands"
([ckernel_sfpu_where.h](../../../../../../tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/ckernel_sfpu_where.h#L18-L28)),
the API wrapper does not use the `data_format` argument
([wrapper](../../../../../../tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/llk_math_eltwise_ternary_sfpu_where.h#L42-L59)),
and the LLK test covers `Float16_b` and `Float32` only
([test](../../../../../../tt_metal/tt-llk/tests/python_tests/quasar/test_sfpu_ternary_quasar.py#L63-L70)).
With the step 1 change in place:

- ttsim-private stopped in the SFPU with `UnsupportedFunctionality: sfpu_dest_mode: fmt=8`. This
  simulator does not model an SFPU load or store that takes the format from an Int32 Dest.
- craq-sim ran, but craq-sim has a separate defect with several copies into Dest (see
  [Deferred and follow-up items](#deferred-and-follow-up-items)). With a temporary delay after each
  copy to avoid that defect, 2 of 12 interleaved cases passed and 10 failed. Few elements were wrong
  (1 to 15 per case). The script printed the first wrong element of each case: 1 came out as 0,
  7102279 and 988028 came out as 0, and -2142599871 (`0x804A8541`) came out as -2147483648
  (`0x80000000`). Each of these values is a denormal number when its 32 bits are read as a float, and
  each result is the float zero with the same sign. My guess is that craq-sim reads the Int32 Dest as
  floating point in this LLK and flushes denormal numbers. The script did not print the other wrong
  elements, so this guess was not tested further.

Because step 2 has no fix inside the op, the step 1 change was removed again and is not in the diff.
A change that makes INT32 look supported while small integers may come out as 0 is worse than a
clear stop. Change 4 makes that stop a `TT_FATAL` in the op.

A check with the same idea for FLOAT32 supports this decision. Sending INT32 through the FLOAT32 path
as raw 32-bit data (DFB format `RawUInt32`, recipe section 7) is not safe on Quasar: a FLOAT32 tensor
that held arbitrary 32-bit patterns came back from ttsim-private with NaN patterns changed to
`0x7FC00000` and denormal patterns changed to 0 (41 of 45 probe cases had such elements). On the
Wormhole card the same 12 interleaved cases came back bit-exact.

What the LLK team has to supply, one of:

- A Quasar `where` that is correct for Int32 in Dest, with LLK test coverage.
- A statement that the present LLK is correct for Int32 on hardware, with simulator support to
  confirm it.

Then INT32 needs two edits in this op: the step 1 change above, and the removal of the check of
change 4. The Dest loan of change 1 is already in place.

Until then the op rejects INT32 on Quasar with a `TT_FATAL` (change 4), as `ttnn.typecast` does for
its unsupported Quasar dtypes
([typecast](../../copy/typecast/device/typecast_device_op.cpp#L99-L108)). The op owner asked for this
check on 2026-12-04.

### What other ops do for INT32 on Quasar

Six INT32 ops were run on ttsim-private on 2026-12-04 with one scratch script (64x64 tensors, full
int32 range where the op allows it). The same script passed all six ops bit-exact on the Wormhole
card, so the script and its reference are correct.

| Op | INT32 on Quasar (ttsim-private) | Quasar handling in the host code |
|---|---|---|
| Tilize (`ttnn.to_layout`, row-major to tile) | Pass, bit-exact over the full range | Yes. See below. |
| `ttnn.where` | Simulator stops: `sfpu_dest_mode: fmt=255` | None. The kernel copies into Dest with no Dest loan ([kernel](../../eltwise/ternary/device/kernels/compute/ternary_sfpu_no_bcast_ttt.cpp#L41-L51)). |
| `ttnn.cumsum` (`dim=0`) | Runs, wrong data: 3992 of 4096 elements differ | Yes: unpack to Dest ([factory](../../reduction/accumulation/device/accumulation_program_factory.cpp#L313-L320)), and INT32 is on the allowed list ([device op](../../reduction/accumulation/device/accumulation_device_operation.cpp#L89-L108)). The cause of the wrong data was not looked at. |
| `ttnn.typecast` to FLOAT32 | Simulator stops: `check_unpack_formats: in_fmt=8 out_fmt=8 to_dest_like=0` | No rule for an INT32 input ([unpack modes](../../copy/typecast/device/typecast_program_factory.cpp#L40-L49)). This is the same stop as step 1 above. |
| `ttnn.abs` | The same stop as `ttnn.typecast` | No rule for an INT32 input ([unpack modes](../../eltwise/unary/device/unary_program_factory.cpp#L786-L794)). |
| `ttnn.add` | `TT_FATAL: DataMovementKernel is not supported on Quasar` | Not on the Metal 2.0 program path yet. |

So one op family handles INT32 on Quasar and works: tilize and tilize_with_val_padding. Their pattern
has three parts:

- In the factory, for an INT32 input on Quasar, set the 32-bit Dest and `UnpackToDest`
  ([tilize factory](../tilize/device/tilize_multi_core_default_program_factory.cpp#L153-L161)). Eight
  factory files of the two ops have this block. It is the step 1 change of this report.
- In the device operation, reject with a `TT_FATAL` what Quasar cannot do with Int32 in Dest
  ([tilize device op](../tilize/device/tilize_device_operation.cpp#L214-L228)).
- In the kernel, do no SFPU work on the Int32 data. Tilize only unpacks and packs. This is the part
  that `fill_pad` cannot copy, because `fill_pad` must choose between two values for each element.

Two more precedents: `ttnn.typecast` rejects the dtypes it cannot produce on Quasar (link above), and
the pool op changes the dtype of its index tensor to INT32 on Quasar
([pool_utils.cpp](../../pool/pool_utils.cpp#L111-L115)).

No op that calls `where_tile` has Quasar handling. The callers are the ternary, binary_ng, unary and
argmax ops and this op; on `origin/main` (fetched 2026-12-04) none of the other callers has
`ARCH_QUASAR` or `tile_regs_borrow`.

The Quasar SFPU kernels that name an Int32 operand layout include fill, mask, the bitwise and, or,
xor and not, add, the comparisons, clamp, abs and negative. `where` is not one of them. A choice for
each element built from these kernels (for example with a mask of all ones and the bitwise kernels)
was not tried. It would be a new Quasar-only INT32 path in the compute kernel and in the mask
generation, so it is a design decision and not part of this uplift.

## Recipe sections 6, 7 and 8: what applied

**Applied.**

- Section 6, same-core NoC transfer: change 3.
- Section 7, bare `wait_front` and `pop_front` pair in a compute kernel (TEN-4746): change 2.
- Section 7 and the compute API notes, unpack to Dest needs a Dest loan on Quasar: change 1. The
  recipe does not list this item; see
  [Differences from the recipe](#differences-from-the-recipe).
- Section 7, a dtype that Quasar cannot handle is rejected with a `TT_FATAL`: change 4. The recipe
  describes this for uint32 outputs. Here it is used for INT32.

**Checked, no change needed.**

- `finish()` balance (section 7). Per kernel and across kernels, pushes equal pops on every path:
  - `data_in` and `data_out`: the reader pushes, the compute kernel pops and pushes, and the writer
    pops the same per-phase counts. Both factories compute the counts once per core and give them to
    all three kernels.
  - Masks: the writer pushes each bound mask once, and the compute kernel pops each bound mask once.
  - Idle cores of the SRAM-sharded factory: the writer returns before it pushes a mask exactly when
    the compute kernel returns before it waits for a mask (both test for zero work), and the reader
    pushes nothing.
  - The simulator runs confirm this for the cases that ran: no run stayed at kernel end.
- A `*_init` before every execute on a new DFB (section 7). The kernel already calls `copy_init`
  before each `copy_tile`, and `fill_tile_init` and `where_tile_init` for each tile. The packer has
  one output DFB, so there is no `pack_reconfig_data_format`.
- `compute_kernel_hw_startup` is called once, at the start of the kernel.
- `reserve_back`, `pack_tile`, `push_back` on `data_out`, and `wait_front`, `copy_tile`, `pop_front`
  on `data_in`: a real pack or unpack is between each pair.
- No `disable_dfb_implicit_sync_for_all` and no `disable_implicit_sync_for`. The factories use
  `ttnn::create_reader_datamovement_config()` and `ttnn::create_writer_datamovement_config()` with the
  default argument
  ([datamovement_kernel_config.hpp](../../core/data_movement_kernel/datamovement_kernel_config.hpp#L24-L40)).
- No semaphore, no multicast, no `evil_set_*`, no `get_local_cb_interface`, no `fifo_page_size`, no
  DFB with `borrowed_from`, no manual cache flush. A search of the op directory finds none. The data
  movement kernels read the tile size with `get_entry_size()`.
- `-inf` (section 7). The tests fill with `inf` and `-inf`. The kernel moves these values and does no
  arithmetic on them. The cases pass on ttsim-private for BFLOAT16 and FLOAT32.
- `opt_level` is not changed (O3 on the compute kernel, default on the data movement kernels).
- Build errors of section 8.1: none occurred. All five kernels compile for Quasar.

**Considered, not changed.**

- Mask tiles are written through `get_write_ptr()` and then pushed, with no scoped lock
  ([fill_pad_dataflow_common.hpp](device/kernels/dataflow/fill_pad_dataflow_common.hpp#L59-L64)).
  Section 8.3 of the recipe is about kernels that had manual cache flush calls; this kernel had
  none. The same write pattern is used by shared helpers on `main`
  ([generate_bcast_scalar_metal2.hpp](../../../kernel/dataflow/generate_bcast_scalar_metal2.hpp#L13-L23)).
  It passes on the simulators, which do not model the data cache. See the follow-up items.

## Test results

All runs were done on 2026-12-04 in this workspace, after a full rebuild
(`./build_metal.sh -e --enable-fake-kernels-target`).

**Simulators.**

- ttsim-private: `/localdev/fplavec/ttsim-private/src/_out/qsr/libttsim.so`, commit `00111c22`, built
  2026-12-03. This is the main Quasar simulator for the results below.
- craq-sim: `/localdev/fplavec/temp/qsr-sim/libttsim.so`, file date 2026-10-14. An older Quasar
  simulator, used for a second opinion.

**Quasar, ttsim-private, final code.**
`tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py` has 330 tests. The whole file ran
in one process: 103 passed and 227 failed.

| Group | Tests | Result |
|---|---|---|
| BFLOAT16 and FLOAT32 that can run on the 8x4 grid | 103 | All pass. This includes all 66 cases of `test_fill_pad_float` (fill values 1.5, `inf`, `-inf`), `test_fill_pad_sub_core_grids`, the block-sharded cases and the rank-4 sharded cases. |
| Tests that build a fixed shard grid | 57 | `TT_FATAL: Invalid shard grid: shard core (0, 4) has no L1 bank on this device`. The tests ask for an 8x7 grid ([test](../../../../../../tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py#L348-L353)); the simulator device has 8x4. This is a limit of the tests. |
| UINT32, UINT16, BFLOAT8_B, BFLOAT4_B | 119 | `TT_FATAL`, format not supported on Quasar (38, 27, 38 and 16 tests). |
| INT32 | 51 | 35 stop with the `TT_FATAL` of change 4. 16 stop earlier on the fixed shard grid of the tests. |

The height-sharded and width-sharded paths cannot run from the test file on the 8x4 grid. To cover
them, a scratch script (not part of the repository) ran the op with a shard grid taken from the
device, on 12 tensor sizes for interleaved memory and 11 sizes for each of height, width and block
sharding, and compared every element with a torch reference:

| dtype | Cases | Without LLK asserts | With LLK asserts |
|---|---|---|---|
| BFLOAT16 | 45 | 45 pass | 45 pass |
| FLOAT32 | 45 | 45 pass | 45 pass |
| INT32 | 45 | 45 stop with the `TT_FATAL` of change 4 | Not run |

**Quasar, craq-sim, final code.** BFLOAT16 passes, also the 33x33 case with LLK asserts. FLOAT32
still gives wrong data on craq-sim. This was traced to craq-sim and is described in the follow-up
items.

**Wormhole n300, final code.** 330 of 330 tests pass: 329 in the run of the whole file and 1 in a
rerun. In the run of the whole file, the device setup of the first test waited more than 300 s for
the card, which another process held (`Waiting for lock 'CHIP_IN_USE_1_PCIe'`), and pytest ended that
test with a timeout. The same 330 tests pass with the original kernels.

**Not run.** Blackhole, and the Quasar RTL emulator.

## Deferred and follow-up items

- **INT32 on Quasar.** See [above](#int32-on-quasar-open-item-for-the-llk-team). For the LLK team.
  When the Quasar `where` supports Int32, remove the check of change 4 and add the step 1 change.
- **Docstring.** The docstring lists INT32, UINT32, UINT16 and the block-float dtypes with no note
  about Quasar ([docstring](fill_pad_nanobind.cpp#L37-L44)). Two tests of the test file read the dtype
  list from the docstring, so the docstring is not changed here.
- **UINT32 and UINT16 on Quasar.** Quasar has no such device format
  ([is_supported_quasar](../../../../../../tt_metal/common/tt_backend_api_types.cpp#L97-L122)). The op
  moves bits and does no arithmetic, but the test above shows that the FLOAT32 path is not a safe way
  to move raw 32-bit data on Quasar, so no remap was added. Other ops call this op for tiled outputs
  ([fill_pad.cpp](fill_pad.cpp#L48-L50)), so on Quasar those ops stop with the same `TT_FATAL` for
  these dtypes.
- **FLOAT32 denormal and NaN values on Quasar.** On ttsim-private, FLOAT32 border tiles do not keep
  denormal values (they become 0) or NaN payloads (they become `0x7FC00000`). Wormhole keeps all bit
  patterns. Normal, zero and infinite values are bit-exact on both. It was not checked which stage
  (unpack, SFPU or pack) changes the values, or if the hardware does the same. For the LLK team.
- **Emulator run for change 3.** The same-core NoC stall cannot be seen on a functional simulator.
  Run one SRAM-sharded case on the emulator with the change. The fixed 8x7 shard grid of the tests
  does not fit the small emulator grid either, so the test needs a grid taken from the device.
- **Tests use a fixed shard grid.** `test_fill_pad_sharded`, `_make_l1_sharded_memory_config` and
  `test_fill_pad_complex_sharding` ask for cores that the Quasar targets do not have. Taking the grid
  from `device.compute_with_storage_grid_size()` (limited to 8x7, so that Wormhole and Blackhole keep
  the same cases) would let 57 more tests run on Quasar. Not done here, to keep the change to the op.
- **Mask tiles and the data cache.** The writer fills a mask tile through the uncached pointer and
  then calls `push_back`. `local_l1_copy.hpp` says that such stores need a `fence` before the push
  ([local_l1_copy.hpp](../../kernel_helper_functions/local_l1_copy.hpp#L31-L34)). Shared helpers on
  `main` do the same without a fence, so this is a question for the runtime team and not a change for
  one op.
- **craq-sim and several copies into Dest.** On craq-sim, with change 1 in place, each copy into Dest
  read the DFB that the last `copy_init` named, so the data tile was replaced by the mask tile. A
  test with the two copies in the opposite order showed this. With a temporary delay after each copy
  (removed after the test) all 12 interleaved FLOAT32 cases passed. So craq-sim lets the buffer
  descriptor write of the next `copy_init` take effect before the pending unpack runs. The LLK says
  that the hardware makes this write wait
  ([ckernel_buf_desc.h](../../../../../../tt_metal/tt-llk/tt_llk_quasar/common/inc/ckernel_buf_desc.h#L34-L36)),
  and ttsim-private gives correct results. No change to the op.
- **Blackhole.** Not run. See the parity claim.

## Parity claim for Wormhole and Blackhole

The only host change is the check of change 4. Its condition is false unless the device is Quasar,
so on Wormhole and Blackhole the result of the validation, the program specs, the runtime arguments
and the program cache key are unchanged.

For the kernels:

- Change 1 has no `#ifdef`. `tile_regs_borrow` and `tile_regs_return` have a body only inside
  `#ifdef ARCH_QUASAR` ([reg_api.h](../../../../../../tt_metal/hw/inc/api/compute/reg_api.h#L126-L147)),
  and the helper is `ALWI`, so the instructions are the same as before.
- Change 2 is inside `#ifdef ARCH_QUASAR`.
- Change 3 moves the two original NoC calls into a `FORCE_INLINE` helper, in the `#else` branch of
  `#ifdef ARCH_QUASAR`.

Measured on Wormhole: the test file was run once with the original kernels and once with the changed
kernels, each with an empty kernel cache. The two runs built 715 kernel binaries each (402 compute,
45 reader, 93 writer, 106 sharded reader, 111 sharded writer). The loadable content of all 715 pairs
is identical. Both runs passed 330 of 330 tests. The comparison was repeated after change 4 was
added, with the same result: 715 identical pairs.

Blackhole was not run. The three points above hold for Blackhole by the same reading of the code. A
Blackhole run of the command below must confirm it.

## Differences from the recipe

- Recipe section 9 gives all builds and tests to the user. In this workspace a build directory, a
  virtual environment, two Quasar simulators and a Wormhole card were available, so the builds and
  the tests were run here, and the results are in this report.
- The build directory of the workspace had been copied from another workspace and pointed at that
  source tree. Its CMake state was removed and the tree was rebuilt in full.
- Section 2 says to apply a fix only when the symptom occurs. Change 3 was applied without a
  reproduced symptom, for the reasons given in change 3.
- The Dest loan for unpack to Dest (change 1) is not in the recipe. It is a candidate for section 7:
  "an unpack straight to Dest must run between `tile_regs_borrow` and `tile_regs_return` on Quasar;
  symptom on ttsim-private `sfpu_dest_mode: fmt=255`, wrong data elsewhere".
- A second candidate for the recipe: the Quasar `where` LLK is float-only, so an op that uses
  `where_tile` on integer tiles has no Quasar path today.
- For a RED item the recipe says to stop and report. The `TT_FATAL` of change 4 goes one step
  further. The op owner asked for it.
- The branch `fplavec/fill_pad_quasar` holds the recipe commits and no commit for this op. On
  2026-12-04 the changes were in the working tree only.

## Commands to run

Run all commands from the repository root, after `./build_metal.sh -e --enable-fake-kernels-target`.

**Blackhole, then Wormhole (parity).** The same command on each board:

```bash
source python_env/bin/activate && TT_METAL_FORCE_JIT_COMPILE=1 pytest \
  tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py 2>&1 | tee /tmp/fill_pad_parity.log
```

Expected: 330 passed.

**Quasar on ttsim-private.**

```bash
export TT_METAL_SIMULATOR=/localdev/$USER/ttsim-private/src/_out/qsr/libttsim.so
export TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_FORCE_JIT_COMPILE=1
source python_env/bin/activate && pytest -v --timeout=300 \
  tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py \
  -k "test_fill_pad_float or ((test_fill_pad_sharded or sub_core_grids or rank_gt3) and (BFLOAT16 or FLOAT32))" \
  2>&1 | tee /tmp/fill_pad_qsr.log
```

Expected: the 66 float cases, the 6 sub-core-grid cases, the 16 block-sharded cases, the 2 rank-4
cases and the interior-core BFLOAT16 case pass. The 32 height-sharded and width-sharded cases stop
on the fixed shard grid of the test.

To see the assert of change 2, add `export TT_METAL_LLK_ASSERTS=1` and run this one case with the
original and with the changed compute kernel:

```bash
pytest -v --timeout=120 tests/ttnn/unit_tests/operations/data_movement/test_fill_pad.py \
  -k "test_fill_pad_float and BFLOAT16 and 1.5 and 33"
```

The whole file can also run in one process. Expected on ttsim-private: 103 passed and 227 failed.
The failed tests are the 35 INT32 tests with the `TT_FATAL` of change 4, the 119 tests with a dtype
that has no Quasar device format, and the 73 tests that stop on the fixed shard grid.

**Quasar RTL emulator.** Run single test nodes with `--timeout=3600` and `TT_METAL_SIMULATOR` set to
the `emu-quasar-2x3` directory. Useful first cases: one FLOAT32 case and one BFLOAT16 33x33 case of
`test_fill_pad_float` (changes 1 and 2), then one SRAM-sharded case with a shard grid that fits the
emulator grid (change 3). If a run stays at kernel end with waypoint `AAW`, a DFB is not balanced
(recipe section 7); none was seen on the simulators.
