# binary_reuse_dest

out = DEST op in0 or in0 op DEST (op.reuse: dest_to_srca or dest_to_srcb): math moves the DEST tile into one source register, unpacker A brings in0 into the other.

Operands: `in0` on srcA
Parameters: `op.reuse` in ['dest_to_srca', 'dest_to_srcb'], `op.transpose_of_faces` in [False], `op.within_face_transpose` in [False]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s0]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s1]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s2]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s3]` | `eltwise_binary(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(srcA.format.unpacked, srcB.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(srcA.format.unpacked, srcB.format.unpacked)` |  |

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
| `math.MOP` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s0]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s1]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s2]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s3]` | `eltwise_binary(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(srcA.format.unpacked, srcB.format.unpacked)` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[srcB]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

