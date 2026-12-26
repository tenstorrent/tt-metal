# matmul

out += in0 x in1 over tiles. Needs compute_kernel_hw_startup<SrcOrder::Reverse>.

Operands: `in0` on srcB, `in1` on srcA, `out`
Parameters: `op.transpose` in [False, True], `op.fidelity` in ['LoFi', 'HiFi2', 'HiFi3', 'HiFi4'], `op.throttle` in [0, 1, 2, 3, 4, 5], `op.row_mop` in [False, True]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `op.transpose` | transpose is done by the unpacker; the init sets it from the operation's parameter and nothing puts it back |
| `unpack.MOP` | `matmul(op)` |  |
| `unpack.Replay` | `matmul(op)` |  |
| `unpack.X_end` | `matmul(op)` |  |
| `math.Zero_flag` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `math.MOP` | `matmul(op)` |  |
| `math.Replay` | `matmul(op)` |  |
| `math.Addr_mod[s0]` | `matmul(op)` |  |
| `math.Addr_mod[s1]` | `matmul(op)` |  |
| `math.Addr_mod[s2]` | `matmul(op)` |  |
| `math.Addr_mod[s3]` | `matmul(op)` |  |
| `math.Addr_mod[s4]` | `matmul(op)` |  |
| `math.Addr_mod[s5]` | `matmul(op)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Haloize_mode` | `op.transpose` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` |  |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Input_format[in1]` | `in1.format.l1` |  |
| `unpack.Face_x_dim[in0]` | `in0.tile.face_r_dim * 16` | in0 is on srcB, whose descriptor carries the face width; srcA's x dim is 0 and Tile_x_dim is used instead |
| `unpack.Face_x_dim[in1]` | `0` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Num_faces[in1]` | `in1.tile.num_faces` |  |
| `unpack.Tile_x_dim[in1]` | `in1.tile.face_r_dim * 16` |  |
| `unpack.Ystride[in1]` | `canonical_y_stride(in1.format.unpacked)` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.MOP` | `matmul(op)` |  |
| `unpack.Replay` | `matmul(op)` |  |
| `unpack.X_end` | `matmul(op)` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Int8_math` | `is_int8_or_int32(in1.format.unpacked) or is_int8_or_int32(in0.format.unpacked)` |  |
| `math.Zero_flag` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` | the execute asserts the flag equals the default for the cached formats and never sets it (llk_math_matmul.h:946-953) |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_keep_valid` | `0` | the FPU must clear srcA valid after use; no configure sets this, so it comes from kernel start or an init |
| `math.MOP` | `matmul(op)` |  |
| `math.Replay` | `matmul(op)` |  |
| `math.Addr_mod[s0]` | `matmul(op)` |  |
| `math.Addr_mod[s1]` | `matmul(op)` |  |
| `math.Addr_mod[s2]` | `matmul(op)` |  |
| `math.Addr_mod[s3]` | `matmul(op)` |  |
| `math.Addr_mod[s4]` | `matmul(op)` |  |
| `math.Addr_mod[s5]` | `matmul(op)` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Addr_mod[s6]` | `dest_advance(2)` | with the row MOP or the throttled MOP the execute programs slot 6 at entry and restores the dest += 2 invariant before returning (llk_math_matmul.h:937, 1005, 1056) |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

**Issues** UNPACR (`unpack_tiles_srcA`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[srcA]` | `srcA.format.l1` |  |
| `unpack.Out_data_format[srcA]` | `srcA.format.unpacked` |  |
| `unpack.Uncompressed[srcA]` | `1` |  |
| `unpack.Fp8_exponent[srcA]` | `is_fp8_e4m3(srcA.format.l1)` |  |
| `unpack.Tileize_mode` | `0` | tiles are contiguous in L1 |
| `unpack.Row_stride` | `0` | outside tileize mode the field is a column shift, which is unsupported |
| `unpack.Haloize_mode` | `(op.transpose)` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.SrcA_addr_override` | `1` | unpacking to SrcA without it is unsupported |
| `unpack.Config_context` | `0` | contexts past 1 are unsupported; the rules here are written for context 0 |
| `unpack.Dest_counter` | `1` | the Z counter moves the output only when the channel 1 address is added to Dest_address |
| `unpack.Dest_address` | `64` | SrcA row = address / 16 - 4: the first face lands on row 0 |
| `unpack.Zstride[srcA]` | `src_face_bytes(srcA.format.unpacked) if srcA.tile.num_faces > 1` | face f lands 16f rows down |
| `unpack.Tile_x_dim[srcA]` | `srcA.tile.face_r_dim * 16` | unpacker 0 takes XDim from here: one face per Z step |
| `unpack.Num_faces[srcA]` | `srcA.tile.num_faces if is_bfp(srcA.format.l1)` | XDim x YDim x ZDim sizes the exponent section the unpacker skips |

Legal only when: `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked)`

**Issues** UNPACR (`unpack_tiles_srcB`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[srcB]` | `srcB.format.l1` |  |
| `unpack.Out_data_format[srcB]` | `srcB.format.unpacked` |  |
| `unpack.Uncompressed[srcB]` | `1` |  |
| `unpack.Fp8_exponent[srcB]` | `is_fp8_e4m3(srcB.format.l1)` |  |
| `unpack.Zstride[srcB]` | `src_face_bytes(srcB.format.unpacked) if srcB.tile.num_faces > 1` | face f lands 16f rows down |
| `unpack.Face_x_dim[srcB]` | `srcB.tile.face_r_dim * 16` | one face per Z step |
| `unpack.Num_faces[srcB]` | `srcB.tile.num_faces if is_bfp(srcB.format.l1)` | XDim x YDim x ZDim sizes the exponent section the unpacker skips |

Legal only when: `unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

**Issues** MVMUL (`matmul_faces`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | keeping source datums with zero exponent bits is unsupported for MVMUL |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` |  |
| `math.Src_format_override` | `0` |  |

Legal only when: `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

### uninit

**Requires** nothing.

