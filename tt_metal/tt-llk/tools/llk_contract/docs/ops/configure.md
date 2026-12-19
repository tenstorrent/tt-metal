# configure

Sets each unit up for the kernel's operands. compute_kernel_hw_startup<SrcOrder> puts in0 on srcA and in1 on srcB (Regular), or the reverse (Reverse, for matmul); written here for Regular.

Operands: `in0` on srcA, `in1` on srcB, `out`

### hw_configure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` |  |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Input_format[in1]` | `in1.format.l1` |  |
| `unpack.Face_x_dim[in0]` | `0` |  |
| `unpack.Face_x_dim[in1]` | `in1.tile.face_r_dim * 16` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Num_faces[in1]` | `in1.tile.num_faces` |  |
| `unpack.Tile_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `unpack.Zstride[in1]` | `canonical_z_stride(in1.format.unpacked)` |  |
| `unpack.Ystride[in0]` | `canonical_y_stride(in0.format.unpacked)` |  |
| `unpack.Fp8_exponent[in0]` | `is_fp8_e4m3(in0.format.l1)` |  |
| `unpack.Fp8_exponent[in1]` | `is_fp8_e4m3(in1.format.l1)` |  |
| `unpack.Uncompressed[in0]` | `1` |  |
| `unpack.Uncompressed[in1]` | `1` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Dest_counter` | `1` |  |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.Config_context` | `0` |  |
| `unpack.Config_context_sw` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.Int8_math` | `is_int8_or_int32(in0.format.unpacked) or is_int8_or_int32(in1.format.unpacked)` |  |
| `math.Src_unsigned[in0]` | `in0.format.l1 == UInt8` |  |
| `math.Src_unsigned[in1]` | `in1.format.l1 == UInt8` |  |
| `math.Stochastic_rounding` | `(kernel.fpu_srnd, kernel.pack_srnd, kernel.pack_srnd)` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `math.Src_format_override` | `0` |  |
| `math.Zeroacc_mode` | `0` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1)` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Exp_threshold_en` | `1 if kernel.fp32_dest_acc and out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_format_override` | `0` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc or out.format.dest in (Int32, UInt32, Float32) else 0` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.Packs_per_face` | `0` |  |
| `pack.Reads_per_face` | `1` |  |
| `pack.Edge_masks` | `pass_through` | configure writes word 24 whole, with only PCK_EDGE_OFFSET_SEC0_mask = 0xFFFF, so PCK_EDGE_TILE_ROW_SET_SELECT_select = 0 and every row uses TILE_ROW_SET_MAPPING_0, also written 0, and so mask SEC0 (cpack_common.h:674-680); TILE_ROW_SET_MAPPING_1 and PCK_EDGE_OFFSET_SEC1 are not read. Confirmed on silicon (13 December): the registers read after configure match |
| `pack.L1_acc` | `0` |  |
| `pack.Relu` | `kernel.relu` |  |
| `math.Addr_mod[s6]` | `dest_advance(2)` | invariant the SFPU ops assume (dest += 2, like dst_reg++); any op that reprograms it restores it before returning (llk_math_common.h:29-41) |
| `math.Addr_mod[s7]` | `dest_advance(0)` | invariant the SFPU ops assume (zero advance, like a NOP); any op that reprograms it restores it before returning |
| `pack.Addr_mod[s6]` | `dest_advance(2)` | the same invariant on the pack thread, from which SFPU ops also run (llk_pack.h:468-490) |
| `pack.Addr_mod[s7]` | `dest_advance(0)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`

