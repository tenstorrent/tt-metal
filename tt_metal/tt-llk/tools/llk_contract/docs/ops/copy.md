# copy

Copies a tile from L1 to DEST: unpacker A to srcA (or to DEST for 32-bit inputs), math datacopy A2D. copy_tile in the compute API.

Operands: `in0` on srcA
Parameters: `op.transpose_of_faces` in [False], `op.within_face_transpose` in [False]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `datacopy` | the same datacopy program as tilize's math (A2D, no broadcast) |
| `math.Addr_mod[s0]` | `datacopy` |  |
| `math.Addr_mod[s2]` | `datacopy` |  |
| `math.Addr_mod[s3]` | `datacopy` |  |
| `math.SrcA_keep_valid` | `0` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Face_x_dim[in0]` | `0` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Tile_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `datacopy` |  |
| `math.Addr_mod[s0]` | `datacopy` |  |
| `math.Addr_mod[s2]` | `datacopy` |  |
| `math.Addr_mod[s3]` | `datacopy` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked) if not (kernel.unpack_to_dest and is_32bit_input(in0.format.l1, in0.format.unpacked))` | Neither the LLK init nor the execute sets it; the compute API copy_init sets it itself (tile_move_copy.h:69, outside the LLK). Not needed when the tile goes straight to DEST: with unpack_to_dest (the kernel's UnpackToDestFp32 mode) and 32-bit input and output the datacopy issues no MOVA2D (llk_math_eltwise_unary_datacopy.h:78); on silicon (13 December) the FP32 pairs with that path showed no difference |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

**Issues** MOVA2D (`copy_srca_to_dst`) when `not kernel.fp32_dest_acc and in0.format.unpacked != UInt8 and not (kernel.unpack_to_dest and is_32bit_input(in0.format.l1, in0.format.unpacked))`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Zero_flag` | `1 if hw(srcA.format.unpacked) != 14` | with the flag at 0 a datum whose exponent bits are 0 becomes +0: denormals and -0.0 are lost, and an INT16 datum with a zero low byte becomes 0 (INT8 keeps its value) |
| `math.Int8_math` | `0 if not st('math.Fp32_dest')` | a move writes 32-bit Dst datums only with Fp32_dest; Int8_math alone makes the Dst valid bits go to the wrong rows (undefined) |
| `math.Src_format_override` | `0` | the move then takes the format the unpacker attached to the bank |

**Issues** ELWADD, ELWSUB or ELWMUL (`eltwise_faces`) when `((kernel.fp32_dest_acc and in0.format.unpacked != UInt16) or in0.format.unpacked == UInt8) and not (kernel.unpack_to_dest and is_32bit_input(in0.format.l1, in0.format.unpacked))`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | with the flag at 1 the instruction keeps SrcB datums whose exponent bits are 0, an asymmetric mode that cannot represent 0.0 and should not be used |
| `math.Fp16a_force` | `0` | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | the flag alone selects integer arithmetic: without it integer 8 operands are read as FP16, with it any operands are read as integers |
| `math.Fidelity_base` | `0` | ELWADD and ELWSUB with a nonzero fidelity phase are unsupported; for ELWMUL the phases are counted from the RWC, which assumes a base of 0 |

Legal only when: `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

