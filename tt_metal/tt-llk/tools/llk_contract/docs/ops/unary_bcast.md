# unary_bcast

Broadcasts a row, column or scalar of in0 into a whole tile in DEST. The broadcast operand goes through srcB (math datacopy B2D with broadcast); 32-bit inputs go to DEST and are broadcast there with MOVD2B/MOVB2D. op.bcast is the broadcast type.

Operands: `in0` on srcB
Parameters: `op.bcast` in ['row', 'col', 'scalar'], `op.transpose_of_faces` in [False], `op.within_face_transpose` in [False]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s0]` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s2]` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s3]` | `datacopy_bcast(op)` |  |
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
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s0]` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s2]` | `datacopy_bcast(op)` |  |
| `math.Addr_mod[s3]` | `datacopy_bcast(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` | a Blackhole bug makes MOVB2D ignore DEST_32B_LOW writes with Fp32 on; the 32-bit path turns it off and back to 1. That keeps the kernel's value only because 32-bit inputs need FP32 DEST, which nothing checks |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[srcA]` | `canonical_z_stride(srcA.format.unpacked)` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` | a Blackhole bug makes MOVB2D ignore DEST_32B_LOW writes with Fp32 on; the 32-bit path turns it off and back to 1. That keeps the kernel's value only because 32-bit inputs need FP32 DEST, which nothing checks |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `1 if is_32bit(in0.format.unpacked) or (kernel.fp32_dest_acc and in0.format.unpacked == UInt16)` | the 32-bit and the UInt16-with-FP32-DEST paths set the flag to 1 directly and mark the LLK's copy unknown (_invalidate_src_zero_flag_state_), so the next op that wants the default writes it again |
| `math.Zero_flag_sw` | `unknown if is_32bit(in0.format.unpacked) or (kernel.fp32_dest_acc and in0.format.unpacked == UInt16)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`, `math.SrcA_format`

### uninit

**Requires** nothing.

