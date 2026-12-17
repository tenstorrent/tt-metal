# transpose_32b

Transposes a tile of 32-bit datums (Float32, Int32, UInt32 in DEST): unpacker A writes the tile to DEST with the faces transposed, math transposes within each face in DEST.

Operands: `in0` on srcA
Parameters: `op.transpose_of_faces` in [True], `op.within_face_transpose` in [False]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `transpose_dest(op)` | the datacopy init runs first and transpose_dest's init overwrites its program; the execute runs both, the datacopy part through the unpack-to-DEST path, which issues no MOP |
| `math.Replay` | `transpose_dest(op)` |  |
| `math.Addr_mod[s0]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s1]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s2]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s3]` | `transpose_dest(op)` |  |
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
| `math.MOP` | `transpose_dest(op)` |  |
| `math.Replay` | `transpose_dest(op)` |  |
| `math.Addr_mod[s0]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s1]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s2]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s3]` | `transpose_dest(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` | the 32-bit path ends with Fp32 at 1; that keeps the kernel's value only because 32-bit tiles need FP32 DEST, which nothing checks |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` | the 32-bit path ends with Fp32 at 1; that keeps the kernel's value only because 32-bit tiles need FP32 DEST, which nothing checks |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `1` | the transpose moves datums through srcA and srcB, which with the default flag would flush any datum whose low byte is 0; the execute sets 1 and leaves it, so the next op that needs the default must set it again |
| `math.Zero_flag_sw` | `1` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`, `math.SrcA_format`

