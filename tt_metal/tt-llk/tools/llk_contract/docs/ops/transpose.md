# transpose

Transposes a tile of 8- or 16-bit datums: unpacker A transposes the faces and within each face (Haloize), math copies srcA to DEST. 32-bit tiles take transpose_32b.

Operands: `in0` on srcA
Parameters: `op.transpose_of_faces` in [True], `op.within_face_transpose` in [True]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.within_face_transpose` |  |
| `unpack.MOP` | `unpack_A(in0, op)` |  |
| `unpack.Replay` | `unpack_A(in0, op) if op.transpose_of_faces` |  |
| `unpack.X_end` | `unpack_A_x_end(in0, op)` |  |
| `math.MOP` | `datacopy` |  |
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
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked)` | As for copy: datacopy moves the tile through srcA, and no LLK entry point of transpose sets the flag |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

