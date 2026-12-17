# fast_tilize

Blackhole fast tilize (llk_lib/experimental/): tilizes a row of op.ct_dim tiles in chunks of 2 to 4 tiles. The unpacker reads 128 datums per UNPACR into 8 SrcA rows with gaps (not tileize mode), math copies them to DEST with MOVA2D 8 rows at a time, and the packer reads DEST in strided mode. What ttnn's tilize helper uses for Float16_b and Float32 inputs. For op.ct_dim 1 the compute API falls back to tilize. op.remap is false for fast_tilize_init_skip_remap. The per-chunk unit width (X end, pack MOP) is reprogrammed inside fast_tilize_block, so the execute sets it itself. Thread handoff (math_wait_for_dest_available, dest_section_done) is not part of this contract.

Operands: `in0` on srcA, `out`
Parameters: `op.remap` in [True, False]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Out_data_format[in0]` | `Float16_b if in0.format.unpacked in (Float32, Tf32)` | MOVA2D cannot write 32-bit DEST rows in this flow, so Float32 and Tf32 inputs are unpacked as Float16_b (llk_unpack_fast_tilize.h:59-71): fast tilize of a Float32 tensor is not exact |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Tile_x_dim[in0]` | `32` |  |
| `unpack.Num_faces[in0]` | `16` | the tile descriptor's ZDim is set to FACE_R_DIM (16) and YDim to ct_dim for the row walk (:76-78) |
| `unpack.Zstride[in0]` | `512 if in0.format.unpacked == Int32 else 256` |  |
| `unpack.X_end` | `fast_tilize_x_end(op.ct_dim)` |  |
| `unpack.MOP` | `fast_tilize` |  |
| `math.Dest_remap` | `1 if op.remap` | turned on to mirror pack untilize's Blackhole workaround and never turned off: 'leaving the bits set is benign' (llk_math_fast_tilize.h:31-35); see findings 15 and 37 |
| `math.Fp32_dest` | `0 if kernel.fp32_dest_acc` | cleared so that MOVA2D treats DEST as 16-bit; restored by the uninit. SFPU_Fp32 is not cleared, so the invariant Fp32_dest == SFPU_Fp32 does not hold between this init and the uninit (as finding 17) |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Addr_mod[s2]` | `fast_tilize` |  |
| `math.MOP` | `fast_tilize` |  |
| `pack.In_data_format` | `Float16_b if kernel.fp32_dest_acc` | with FP32 DEST the init reconfigures the packer to a Float16_b source and clears the 32-bit read (llk_pack_fast_tilize.h:192-206); the uninit restores the caller's format |
| `pack.Dest_read_32b` | `0 if kernel.fp32_dest_acc` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if kernel.fp32_dest_acc and (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1) if kernel.fp32_dest_acc` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc) if kernel.fp32_dest_acc` |  |
| `pack.Exp_threshold_en` | `(1 if out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0) if kernel.fp32_dest_acc` |  |
| `pack.Out_strides` | `0 if kernel.fp32_dest_acc` |  |
| `pack.Ystride` | `1024 * datum_size(Float16_b if kernel.fp32_dest_acc else out.format.dest)` |  |
| `pack.Zstride` | `16 * datum_size(Float16_b if kernel.fp32_dest_acc else out.format.dest)` |  |
| `pack.X_end` | `15` |  |
| `pack.Addr_mod[s0]` | `fast_tilize` |  |
| `pack.Addr_mod[s1]` | `fast_tilize` |  |
| `pack.Addr_mod[s2]` | `fast_tilize` |  |
| `pack.Addr_mod[s3]` | `fast_tilize` |  |
| `pack.Replay` | `fast_tilize` |  |
| `pack.MOP` | `fast_tilize` |  |

**May change** to any value: `pack.Dest_offset`, `pack.L1_address`

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Out_data_format[in0]` | `Float16_b if in0.format.unpacked in (Float32, Tf32) else in0.format.unpacked` |  |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Tile_x_dim[in0]` | `32` |  |
| `unpack.Num_faces[in0]` | `16` |  |
| `unpack.Zstride[in0]` | `512 if in0.format.unpacked == Int32 else 256` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.MOP` | `fast_tilize` |  |
| `math.Fp32_dest` | `0` | 0 from configure, or cleared by the init with FP32 DEST |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Src_format_override` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked)` | MOVA2D keeps zero-exponent datums only with the flag at 1, as in tilize; neither the init nor the execute sets it (finding 9) |
| `math.Addr_mod[s2]` | `fast_tilize` |  |
| `math.MOP` | `fast_tilize` |  |
| `pack.In_data_format` | `Float16_b if kernel.fp32_dest_acc else (Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest)` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Dest_read_32b` | `0 if kernel.fp32_dest_acc else (1 if out.format.dest in (Int32, UInt32, Float32) else 0)` |  |
| `pack.Ystride` | `1024 * datum_size(Float16_b if kernel.fp32_dest_acc else out.format.dest)` |  |
| `pack.Zstride` | `16 * datum_size(Float16_b if kernel.fp32_dest_acc else out.format.dest)` |  |
| `pack.X_end` | `15` |  |
| `pack.Addr_mod[s0]` | `fast_tilize` |  |
| `pack.Addr_mod[s1]` | `fast_tilize` |  |
| `pack.Addr_mod[s2]` | `fast_tilize` |  |
| `pack.Addr_mod[s3]` | `fast_tilize` |  |
| `pack.Replay` | `fast_tilize` |  |
| `pack.Reads_per_face` | `1` |  |
| `pack.Edge_masks` | `pass_through` |  |
| `pack.L1_acc` | `0` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `unpack.X_end`, `math.Dest_offset`, `pack.MOP`, `pack.L1_address`

**Issues** MOVA2D (`copy_srca_to_dst`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Zero_flag` | `1 if hw(srcA.format.unpacked) != 14` | with the flag at 0 a datum whose exponent bits are 0 becomes +0: denormals and -0.0 are lost, and an INT16 datum with a zero low byte becomes 0 (INT8 keeps its value) |
| `math.Int8_math` | `0 if not st('math.Fp32_dest')` | a move writes 32-bit Dst datums only with Fp32_dest; Int8_math alone makes the Dst valid bits go to the wrong rows (undefined) |
| `math.Src_format_override` | `0` | the move then takes the format the unpacker attached to the bank |

### uninit

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Tile_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` | the uninit writes back the words the init saved; these are configure's values when nothing between configure and the init changed them |
| `math.Fp32_dest` | `1 if kernel.fp32_dest_acc` |  |
| `pack.In_data_format` | `(Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest) if kernel.fp32_dest_acc` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if kernel.fp32_dest_acc and (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1) if kernel.fp32_dest_acc` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc) if kernel.fp32_dest_acc` |  |
| `pack.Exp_threshold_en` | `(1 if out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0) if kernel.fp32_dest_acc` |  |
| `pack.MOP` | `pack(out, default)` |  |
| `pack.Addr_mod[s0]` | `default` |  |
| `pack.Addr_mod[s1]` | `default` |  |
| `pack.Addr_mod[s2]` | `default` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

