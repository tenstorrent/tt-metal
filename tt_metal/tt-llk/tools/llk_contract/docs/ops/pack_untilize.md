# pack_untilize

Copies tiles to DEST (unpacker A, datacopy) and packs them to L1 as rows: op.block_ct_dim tiles per block, op.full_ct_dim tiles per output row. Turns on DEST remap on Blackhole.

Operands: `in0` on srcA, `out`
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
| `math.MOP` | `datacopy` |  |
| `math.Addr_mod[s0]` | `datacopy` |  |
| `math.Addr_mod[s2]` | `datacopy` |  |
| `math.Addr_mod[s3]` | `datacopy` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Dest_remap` | `1` | pack_untilize_init turns DEST remap on (Blackhole needs swizzle_32b for it); pack_untilize_uninit does not turn it off |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1)` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Exp_threshold_en` | `1 if kernel.fp32_dest_acc and out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc or out.format.dest in (Int32, UInt32, Float32) else 0` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.MOP` | `pack_untilize(out, op)` |  |
| `pack.Replay` | `pack_untilize(out, op)` |  |
| `pack.Addr_mod[s0]` | `untilize` |  |
| `pack.Addr_mod[s1]` | `untilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `2 * out.tile.face_r_dim * 16 * datum_size(out.format.dest)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `pack_untilize_x_end(op)` |  |
| `pack.Untilize_row_offset` | `untilize_row_offset(out, op)` |  |

**May change** to any value: `pack.Dest_offset`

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
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked) if not (kernel.unpack_to_dest and is_32bit_input(in0.format.l1, in0.format.unpacked))` |  |
| `math.Dest_remap` | `1` |  |
| `pack.MOP` | `pack_untilize(out, op)` |  |
| `pack.Replay` | `pack_untilize(out, op)` |  |
| `pack.Addr_mod[s0]` | `untilize` |  |
| `pack.Addr_mod[s1]` | `untilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `2 * out.tile.face_r_dim * 16 * datum_size(out.format.dest)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `pack_untilize_x_end(op)` |  |
| `pack.Untilize_row_offset` | `untilize_row_offset(out, op)` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Edge_masks` | `pass_through` |  |
| `pack.Reads_per_face` | `1` |  |
| `pack.L1_acc` | `0` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`, `pack.L1_address`

### uninit

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1)` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Exp_threshold_en` | `1 if kernel.fp32_dest_acc and out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc or out.format.dest in (Int32, UInt32, Float32) else 0` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.MOP` | `pack(out, default)` |  |
| `pack.Addr_mod[s0]` | `default` |  |
| `pack.Addr_mod[s1]` | `default` |  |
| `pack.Addr_mod[s2]` | `default` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

**May change** to any value: `pack.Dest_offset`

