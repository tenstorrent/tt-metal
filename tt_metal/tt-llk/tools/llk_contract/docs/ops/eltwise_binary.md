# eltwise_binary

out = in0 op in1 (op.type: add, sub, mul), tile by tile: unpackers A and B, math ELWADD/ELWSUB/ELWMUL.

Operands: `in0` on srcA, `in1` on srcB

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `0` |  |
| `unpack.MOP` | `unpack_AB(op)` |  |
| `unpack.Replay` | `unpack_AB(op)` |  |
| `unpack.X_end` | `unpack_AB_x_end(in0, in1)` |  |
| `math.MOP` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s0]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s1]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s2]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s3]` | `eltwise_binary(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` | ELWADD/ELWSUB/ELWMUL read the flag; the init re-establishes the default so a copy init that left 1 does not leak into the op |
| `math.Zero_flag_sw` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Haloize_mode` | `0` |  |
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
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.MOP` | `unpack_AB(op)` |  |
| `unpack.Replay` | `unpack_AB(op)` |  |
| `unpack.X_end` | `unpack_AB_x_end(in0, in1)` |  |
| `math.MOP` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s0]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s1]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s2]` | `eltwise_binary(op)` |  |
| `math.Addr_mod[s3]` | `eltwise_binary(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Int8_math` | `is_int8_or_int32(in0.format.unpacked) or is_int8_or_int32(in1.format.unpacked)` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

**Issues** ELWADD, ELWSUB or ELWMUL (`eltwise_faces`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | with the flag at 1 the instruction keeps SrcB datums whose exponent bits are 0, an asymmetric mode that cannot represent 0.0 and should not be used |
| `math.Fp16a_force` | `0` | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | the flag alone selects integer arithmetic: without it integer 8 operands are read as FP16, with it any operands are read as integers |
| `math.Fidelity_base` | `0` | ELWADD and ELWSUB with a nonzero fidelity phase are unsupported; for ELWMUL the phases are counted from the RWC, which assumes a base of 0 |

Legal only when: `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

