# tilize

Rearranges a row-major input into tiles. The unpacker rearranges (tileize mode), math copies srcA to DEST (datacopy A2D), the packer writes tiles. On Blackhole the packer runs in Tilize mode to undo a row swizzle, except for 8-bit inputs (Int8, UInt8, Fp8_e4m3, Lf8), which do not need it. Thread handoff (math_wait_for_dest_available, dest_section_done, packer_wait_for_math_done) is called by tilize_block but is not part of this contract.

Operands: `in0` on srcA, `out`

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `1` |  |
| `unpack.Row_stride` | `scale_datum_size(in0.format.l1, op.ct_dim * (16 if op.narrow_tile else 32)) // 16` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` | the init must be given the format the input is configured with; otherwise the Z stride is wrong after uninit |
| `unpack.Face_x_dim[in0]` | `0 if is_8bit(in0.format.l1) else tile_datums(in0.tile)` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces if is_8bit(in0.format.l1) else 1` |  |
| `unpack.Tile_x_dim[in0]` | `16 if is_8bit(in0.format.l1) else tile_datums(in0.tile)` |  |
| `unpack.Tilize_increment` | `bot_face_offset(in0, op.ct_dim) if is_8bit(in0.format.l1) and in0.tile.num_faces == 4` | the 8-bit execute adds it to the base address between top and bottom faces with CFGSHIFTMASK, and never writes it (llk_unpack_tilize.h:268-276) |
| `unpack.MOP` | `tilize(in0, op.ct_dim, op.narrow_tile) if not is_8bit(in0.format.l1)` |  |
| `unpack.X_end` | `tilize_x_end(in0)` |  |
| `math.MOP` | `datacopy` |  |
| `math.Addr_mod[s0]` | `datacopy` |  |
| `math.Addr_mod[s2]` | `datacopy` |  |
| `math.Addr_mod[s3]` | `datacopy` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `pack.MOP` | `pack(out, default) if is_8bit(in0.format.l1) else pack(out, tilize)` | Blackhole packs tilized data in Tilize mode to undo a row swizzle; 8-bit inputs are not affected, so they keep Default (llk_pack.h:551-553) |
| `pack.Replay` | `tilize_unswizzle(out) if not is_8bit(in0.format.l1) and out.tile.face_r_dim > 1` |  |
| `pack.Addr_mod[s0]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Addr_mod[s1]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Addr_mod[s2]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default) if is_8bit(in0.format.l1) else packer_z_stride(out.format.dest, tilize)` | in Tilize mode the Z stride jumps two faces for a full-width tile (cpack_common.h:331) |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `1` | the unpacker rearranges row-major input into faces only in tileize mode |
| `unpack.Row_stride` | `scale_datum_size(in0.format.l1, op.ct_dim * (16 if op.narrow_tile else 32)) // 16` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `unpack.Face_x_dim[in0]` | `0 if is_8bit(in0.format.l1) else tile_datums(in0.tile)` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces if is_8bit(in0.format.l1)` | only the 8-bit path reads it: it walks the faces with the Z counter (UNPACR AddrMode 0b00010001, llk_unpack_tilize.h:217-296), and ZDim and XDim enter the address only through Z and Y (UNPACR_Regular.md, FirstDatum). The other formats unpack the whole tile at once, Z reset per tile, extent from the x end the init sets; on silicon (13 Dec 2026) a tile-shape reconfig between init and execute left BF16 tilize bit-exact (finding 36) |
| `unpack.Tile_x_dim[in0]` | `16 if is_8bit(in0.format.l1)` | as Num_faces: read only on the 8-bit path |
| `unpack.Tilize_increment` | `bot_face_offset(in0, op.ct_dim) if is_8bit(in0.format.l1) and in0.tile.num_faces == 4` |  |
| `unpack.SrcA_addr_override` | `1` | the 8-bit path lets the output address drive the srcA row; the code calls this its contract and the resting state (llk_unpack_tilize.h:219-226) |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` | unpack-to-DEST changes it and writes the literal 64 back (cunpack_common.h:985,1009) |
| `unpack.MOP` | `tilize(in0, op.ct_dim, op.narrow_tile) if not is_8bit(in0.format.l1)` |  |
| `unpack.X_end` | `tilize_x_end(in0)` |  |
| `math.MOP` | `datacopy` |  |
| `math.Addr_mod[s0]` | `datacopy` |  |
| `math.Addr_mod[s2]` | `datacopy` |  |
| `math.Addr_mod[s3]` | `datacopy` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked) if not (kernel.unpack_to_dest and is_32bit_input(in0.format.l1, in0.format.unpacked))` | datacopy relies on the flag (MOVA2D keeps zero-exponent datums only at 1; on silicon DEST keeps -0.0 at 1), but neither its init nor its execute sets it (copy_init in the compute API does); it holds configure's default unless an earlier op changed it. The packed output loses them anyway while the packer rounds (finding 9) |
| `pack.MOP` | `pack(out, default) if is_8bit(in0.format.l1) else pack(out, tilize)` |  |
| `pack.Replay` | `tilize_unswizzle(out) if not is_8bit(in0.format.l1) and out.tile.face_r_dim > 1` |  |
| `pack.Addr_mod[s0]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Addr_mod[s1]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Addr_mod[s2]` | `default if is_8bit(in0.format.l1) else tilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default) if is_8bit(in0.format.l1) else packer_z_stride(out.format.dest, tilize)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Reads_per_face` | `1` |  |
| `pack.Edge_masks` | `pass_through` |  |
| `pack.L1_acc` | `0` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.SrcA_addr_override` | `1` | the 8-bit path lets the output address drive the srcA row; the code calls this its contract and the resting state (llk_unpack_tilize.h:219-226) |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` | unpack-to-DEST changes it and writes the literal 64 back (cunpack_common.h:985,1009) |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`, `pack.L1_address`

**Issues** UNPACR (`unpack_rows_tileize`) when `in0.format.l1 not in (Int32, UInt32) and in0.format.unpacked != Float32`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[srcA]` | `srcA.format.l1` |  |
| `unpack.Out_data_format[srcA]` | `srcA.format.unpacked` |  |
| `unpack.Uncompressed[srcA]` | `1` | tileize with compressed input is undefined |
| `unpack.Fp8_exponent[srcA]` | `is_fp8_e4m3(srcA.format.l1)` |  |
| `unpack.Tileize_mode` | `1` |  |
| `unpack.Row_stride` | `(scale_datum_size(in0.format.l1, op.ct_dim * (16 if op.narrow_tile else 32))) // 16` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Config_context` | `0` |  |
| `unpack.Dest_address` | `64` | the tile lands on SrcA row 0 |

Legal only when: `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked)`; `srcA.format.l1 not in (Bfp4, Bfp4_b, Bfp2, Bfp2_b)`; `row_pitch % 16 == 0 and row_pitch // 16 < 4096`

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

**Issues** PACR (`pack_tiles`) when `in0.format.l1 not in (Int32, UInt32) and in0.format.unpacked != Float32`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding is unsupported; in the packer's BFP conversion it is biased and can turn a datum into zero |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Dest_read_32b` | `1 if st('math.Fp32_dest') else 0` | the packer reads Dst at the width the Matrix Unit wrote it: 32-bit with Fp32_dest |
| `pack.Ystride` | `16 * addr_unit(st('pack.In_data_format'))` | a Dst row is 16 datums, and the packer divides its Dst address by the datum size of In_data_format |
| `pack.Exp_threshold_en` | `0` | exponent thresholding is unsupported |
| `pack.L1_acc` | `0 if not l1_acc_sums(out.format.l1)` | with L1_acc set the packer adds into L1, a sum only for the output formats l1_acc_sums names; for any other format the result is not a sum |
| `pack.Relu` | `(kernel.relu)` |  |
| `pack.Dest_format_override` | `0` |  |

Legal only when: `dst_format_ok(out.format.dest)`

### uninit

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Face_x_dim[in0]` | `0` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Tile_x_dim[in0]` | `in0.tile.face_r_dim * 16` |  |
| `pack.MOP` | `pack(out, default)` | tilize_init armed the packer in Tilize mode; the uninit re-inits it in Default mode for the next op |
| `pack.Addr_mod[s0]` | `default` |  |
| `pack.Addr_mod[s1]` | `default` |  |
| `pack.Addr_mod[s2]` | `default` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

