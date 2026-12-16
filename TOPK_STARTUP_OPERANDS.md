# Why the topk compute kernel passes the input values buffer for both source registers

This note explains one call in the topk compute kernel, at
[topk.cpp:201](ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk.cpp#L201):

```cpp
compute_kernel_hw_startup(input_val_dfb_index, output_val_dfb_index);
```

An earlier version of the call (the "old call" below) was:

```cpp
compute_kernel_hw_startup(input_val_dfb_index, input_ind_dfb_index, output_val_dfb_index);
```

In these names, `dfb` means dataflow buffer, `val` means values and `ind` means indices.

The code supports three chip architectures: Wormhole, Blackhole and Quasar. On Quasar, `ttnn.topk` used to
accept only BFLOAT16 input with 16-bit indices, and the old call worked. When the op was extended on Quasar
to FLOAT32 input and to 32-bit indices, the old call made one of the new cases stop with an error. Sections
1 to 7 give the facts needed to see why. Section 8 puts them together.

## 1. What the kernel works with

`ttnn.topk` returns the k largest (or smallest) values of each row of a tensor, and the position (index) of
each of those values in the row. The compute kernel therefore handles two kinds of data:

- **Values**: the numbers that are sorted. Their data format is BFLOAT16 (16 bits per value) or FLOAT32
  (32 bits per value).
- **Indices**: one integer for each value, which says where the value came from. Their data format is 16
  bits or 32 bits wide. On Quasar the two formats are Int16 and Int32. On Wormhole and Blackhole they are
  UInt16 and UInt32.

FLOAT32 values always come with 32-bit indices
([topk_utils.cpp:345-348](ttnn/cpp/ttnn/operations/reduction/topk/device/topk_utils.cpp#L345-L348)). So on
Quasar there are three cases: BFLOAT16 with Int16, BFLOAT16 with Int32, and FLOAT32 with Int32.

Data moves through the kernel in tiles of 32 x 32 elements. Tiles wait in buffers in the SRAM of the core.
Each buffer has one data format. The kernel has value buffers and index buffers. Two of them matter here: the
**input values buffer** and the **input indices buffer**, which hold the tiles that enter the kernel.

## 2. The hardware parts involved

A compute kernel cannot do math on a tile while the tile is in a buffer. The tile must first go into a
register of the compute hardware. Three registers matter here:

- **SrcA** and **SrcB**, the two source registers. Math instructions read their inputs from these.
- **Dest**, the destination register. Math instructions write their results to it. The topk sort also runs
  on tiles that are in Dest.

A hardware block named an **unpacker** moves a tile from a buffer into a register. This move is called an
unpack. Two unpackers matter here
([llk_unpack_A_api.h:20-25](tt_metal/hw/ckernels/quasar/metal/llk_api/llk_unpack_A_api.h#L20-L25)):

- **Unpacker 0** writes to SrcA. It can also write straight to Dest.
- **Unpacker 1** writes to SrcB.

An unpack has two ends: the buffer that it reads and the register that it writes. The list above fixes only
the register. Either unpacker can read any buffer, and the instruction that starts the unpack says which one.

Each unpacker has a setting named its **output data format**. During an unpack, the unpacker reads data in
the data format of the buffer and converts it to its output data format. Only some pairs of buffer format
and output format are valid. The Quasar code has a table of the valid pairs
([cunpack_common.h:91-113](tt_metal/tt-llk/tt_llk_quasar/common/inc/cunpack_common.h#L91-L113) and
[cunpack_common.h:131-134](tt_metal/tt-llk/tt_llk_quasar/common/inc/cunpack_common.h#L131-L134)), and ttsim,
a software simulator of the chips, has the same rule for the pairs below:

| Buffer format | Valid output formats |
|---|---|
| BFLOAT16 | BFLOAT16 for any target register. Two other float formats that topk does not use (`Float16`, and `Tf32` for a source register only). |
| Int32 | Int32, and only when the target register is Dest |

So an unpack that reads a BFLOAT16 buffer with an Int32 output format is not valid. `compute_kernel_hw_startup`
does not check the pair when it sets an output data format (section 3). ttsim checks the pair each time an
unpack runs. What Quasar silicon does
with a pair that is not valid was not tested.

## 3. What `compute_kernel_hw_startup` does, and what topk asks of the unpackers

A compute kernel calls `compute_kernel_hw_startup` once, before any other work. The call has two forms:

- The three-buffer form takes a buffer for SrcA, a buffer for SrcB, and the output buffer
  ([compute_kernel_hw_startup.h:60-99](tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h#L60-L99)).
- The two-buffer form takes one input buffer and the output buffer. It uses the input buffer for both SrcA
  and SrcB
  ([compute_kernel_hw_startup.h:113-117](tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h#L113-L117)).

On Quasar, the call sets the output data format of unpacker 0 to the data format of the SrcA buffer, and
the output data format of unpacker 1 to the data format of the SrcB buffer
([llk_unpack_common_api.h:62-73](tt_metal/hw/ckernels/quasar/metal/llk_api/llk_unpack_common_api.h#L62-L73),
[llk_unpack_common.h:31-52](tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_unpack_common.h#L31-L52)).

Every unpack in the topk kernel source code uses unpacker 0: the tile goes to SrcA and from there to Dest,
or it goes straight to Dest. The kernel source code never names SrcB. After startup, the kernel changes the
output data format of unpacker 0 each time it switches between a value buffer and an index buffer. It does
this with `reconfig_data_format_srca`, which changes unpacker 0 only
([llk_unpack_common_api.h:93-105](tt_metal/hw/ckernels/quasar/metal/llk_api/llk_unpack_common_api.h#L93-L105)).
The kernel never changes unpacker 1. So for the whole run, unpacker 1 keeps the output data format that
`compute_kernel_hw_startup` gave it.

The old call passed the input indices buffer for SrcB.

## 4. When Dest holds 32-bit elements, and which way each tile goes

The elements of Dest are 16 bits or 32 bits wide. The host code that builds the program chooses the width
for the whole kernel. For topk, Dest is 32 bits wide when the values are FLOAT32 or the indices are 32 bits
wide
([topk_single_core_program_factory.cpp:419-426](ttnn/cpp/ttnn/operations/reduction/topk/device/topk_single_core_program_factory.cpp#L419-L426)).
On Quasar that means: Dest is 16 bits wide for BFLOAT16 with Int16, and 32 bits wide for the other two cases.

On Quasar, an unpack straight to Dest does not change the width of the data, so only a buffer whose elements
are as wide as the Dest elements can go straight to Dest
([llk_operands.h:21-30](tt_metal/hw/ckernels/quasar/metal/llk_io/llk_operands.h#L21-L30)). A buffer with
narrower elements goes to SrcA, and the copy from SrcA to Dest stores each element at the Dest width. With a
32-bit Dest this gives:

| Buffer | Way into Dest |
|---|---|
| Int32 index buffer | straight to Dest |
| FLOAT32 value buffer | straight to Dest |
| BFLOAT16 value buffer | to SrcA first, then a copy from SrcA to Dest |

An Int16 index buffer does not appear with a 32-bit Dest, because Dest is 32 bits wide only in the two cases
that have Int32 indices (section 1).

The last row of the table occurs only in the case BFLOAT16 with Int32. It is the only case in which the
kernel unpacks to SrcA while Dest is 32 bits wide.

## 5. With a 32-bit Dest, the copy from SrcA to Dest is an add that also reads SrcB

On Quasar, the code that copies a tile from SrcA to Dest uses one of two instructions
([llk_math_eltwise_unary_datacopy.h:37-50](tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_datacopy.h#L37-L50)):

- With a 16-bit Dest: `MOVA2D`, a move that reads SrcA only.
- With a 32-bit Dest: `ELWADD`, an element-wise add. It writes SrcA plus SrcB to Dest. The code does not say
  why it uses an add in place of a move here.

For the add to act as a copy, SrcB must hold zeros. This copy code is part of the low-level kernel library
(LLK), the layer of code between the kernel and the hardware instructions. With a 32-bit Dest, the LLK fills
SrcB with zeros after each tile that it unpacks to SrcA
([llk_unpack_common.h:196-209](tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_unpack_common.h#L196-L209)). The
kernel source code does not ask for this. The LLK does it inside each unpack to SrcA.

## 6. Before the LLK fills SrcB with zeros, it unpacks one row through unpacker 1

A source register remembers the data format of the last data written to it. The instruction that fills SrcB
with zeros changes the data but not the remembered format. Some formats pack two values into one element
(the LLK comment names `MxFp4_2x`, which a matrix multiply can leave in SrcB). If SrcB still remembers such a
format, the add reads the zeroed SrcB as values that are not zero, and the copy is wrong
([llk_unpack_common.h:211-227](tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_unpack_common.h#L211-L227)).

A write through unpacker 1 changes the remembered format of SrcB to the output data format of unpacker 1. So
before the LLK fills SrcB with zeros, it does one small unpack through unpacker 1
([llk_unpack_common.h:228-241](tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_unpack_common.h#L228-L241)):

- It reads one row of a tile.
- It reads the row from the same buffer that the unpack to SrcA reads. For topk with a 32-bit Dest, that is
  a BFLOAT16 value buffer (section 4).
- It writes the row to SrcB in the output data format of unpacker 1. SrcB then remembers that format.

The row is then overwritten with zeros, so the data that was read does not matter. But the hardware still
performs the unpack, and the rule of section 2 applies to it: the buffer format and the output data format
must be a valid pair.

## 7. Summary of the facts so far

For the case BFLOAT16 with Int32 on Quasar:

- Dest is 32 bits wide (section 4).
- BFLOAT16 value tiles are unpacked to SrcA (section 4).
- Each of those unpacks comes with a second, one-row unpack: unpacker 1 reads one row of the same BFLOAT16
  buffer and writes it to SrcB (sections 5
  and 6).
- The output data format of unpacker 1 is the data format of the buffer that `compute_kernel_hw_startup` got
  for SrcB (section 3).

## 8. Why the input indices buffer fails as the SrcB buffer

With the old call, the kernel passed the input values buffer for SrcA and the input indices buffer for SrcB.
In this case the input values buffer has the BFLOAT16 format and the input indices buffer has the Int32
format. So after `compute_kernel_hw_startup` (section 3):

- The output data format of unpacker 0 is BFLOAT16.
- The output data format of unpacker 1 is Int32.

The first unpack that the kernel asks for moves a tile of the input values buffer to SrcA. Three things then
happen in this order:

1. **The unpack that the kernel asked for.** Unpacker 0 reads the tile from the input values buffer and
   writes it to SrcA. The buffer format is BFLOAT16 and the output data format of unpacker 0 is BFLOAT16.
   That is a valid pair (section 2), and this step works.
2. **The one-row unpack that the LLK adds, because Dest is 32 bits wide (section 6).** Unpacker 1 reads one
   row of the same input values buffer and writes it to SrcB. The buffer format is BFLOAT16 and the output
   data format of unpacker 1 is Int32. That is not a valid pair (section 2).
3. **The fill of SrcB with zeros (section 5).** The run does not get this far.

On ttsim, set up for Quasar, the run stopped at step 2 with:

```
ERROR: UnimplementedFunctionality: check_unpack_formats: in_fmt=5 out_fmt=8 to_dest_like=0
```

Here `in_fmt=5` is the BFLOAT16 buffer format, `out_fmt=8` is the Int32 output data format, and
`to_dest_like=0` means that the target is a source register and not Dest. A print added to the simulator
showed that the failing unpack was on unpacker 1 with SrcB as its target.

With the current call, the kernel passes the input values buffer for both SrcA and SrcB. After
`compute_kernel_hw_startup`, the output data format of unpacker 1 is then BFLOAT16, the same as that of
unpacker 0. Step 1 is unchanged. In step 2, unpacker 1 reads a row of the BFLOAT16 input values buffer with a
BFLOAT16 output data format, which is a valid pair. SrcB then remembers the BFLOAT16 format. In step 3 SrcB
is filled with zeros, and in BFLOAT16 zero bits mean zero. So the add of section 5 writes SrcA plus zero to
Dest, which is a copy of SrcA.

## 9. The other cases

The current call is used for every case. In the other two Quasar cases the SrcB buffer has no effect:

- **BFLOAT16 with Int16.** Dest is 16 bits wide. The copy from SrcA to Dest is `MOVA2D`, which does not
  read SrcB, and the LLK does not use unpacker 1 (section 5).
- **FLOAT32 with Int32.** Dest is 32 bits wide, but both kinds of buffer go straight to Dest (section 4).
  Nothing is unpacked to SrcA, so the LLK does not use unpacker 1.

So the input values buffer works as the SrcB buffer in all three cases, and the input indices buffer fails
in one of them.

The one-row unpack of section 6 exists only in the Quasar LLK. A search of the LLK code for its function,
`retag_insn_for_cleared_srcb`, finds it only under `tt_metal/tt-llk/tt_llk_quasar`. So the one-row unpack,
and with it the failure of section 8, does not occur on Wormhole or Blackhole.

## 10. Test results

All runs had the run-time checks of the LLK (LLK asserts) turned on.

| Run | Call | Result |
|---|---|---|
| Quasar on ttsim, BFLOAT16 with Int32 | old | stops with the error in section 8 |
| Quasar on ttsim, BFLOAT16 with Int16, and FLOAT32 with Int32 | old | pass |
| Quasar on ttsim, all three cases | current | pass |
| Wormhole card, BFLOAT16 with UInt16, BFLOAT16 with UInt32, and FLOAT32 with UInt32, plus `tests/ttnn/unit_tests/operations/reduce/test_topk.py` | old | no failures |
| Wormhole card, the same tests | current | no failures, and the same number of passed tests as with the old call |
| Blackhole on ttsim, the same tests | current | no failures |

Not tested: Blackhole with the old call, a Blackhole card, Quasar silicon, and the Quasar emulator (a
hardware emulation of the chip design, separate from ttsim).
