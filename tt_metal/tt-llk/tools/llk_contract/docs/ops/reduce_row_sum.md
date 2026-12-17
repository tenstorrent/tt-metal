# reduce_row_sum

Sums or averages in0 along rows with the scaler tile in1 (MVMUL). The operands are swapped: the scaler goes to srcA and the data to srcB, so the kernel must have configured the unpackers that way (the compute API asks for reconfig_data_format(icb_scaler, icb) before reduce_init, reduce.h:68-69).

Operands: `in0` on srcB, `in1` on srcA, `out`
Parameters: `op.pool` in ['sum', 'avg'], `op.dim` in ['row'], `op.high_fidelity` in [False, True]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `1` |  |
| `unpack.MOP` | `unpack_reduce(op)` |  |
| `unpack.Replay` | `unpack_reduce(op)` |  |
| `unpack.X_end` | `unpack_reduce(op)` |  |
| `math.MOP` | `reduce(op)` |  |
| `math.Replay` | `reduce(op)` |  |
| `math.Addr_mod[s0]` | `reduce(op)` |  |
| `math.Addr_mod[s1]` | `reduce(op) if in0.tile.num_faces > 1` |  |
| `math.Addr_mod[s2]` | `reduce(op) if in0.tile.num_faces == 4` |  |
| `math.Addr_mod[s3]` | `reduce(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `pack.Edge_masks` | `reduce_mask(op.dim, out)` |  |
| `pack.Reads_per_face` | `out.tile.face_r_dim` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Haloize_mode` | `1` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` | the scaler is on srcA; configure or a reconfig must have given srcA the scaler's format |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Input_format[in1]` | `in1.format.l1` |  |
| `unpack.Num_faces[in0]` | `in0.tile.num_faces` |  |
| `unpack.Num_faces[in1]` | `in1.tile.num_faces` |  |
| `unpack.SrcA_addr_override` | `1` |  |
| `unpack.Unpack_to_dest` | `0` |  |
| `unpack.Dest_address` | `64` |  |
| `unpack.MOP` | `unpack_reduce(op)` |  |
| `unpack.Replay` | `unpack_reduce(op)` |  |
| `unpack.X_end` | `unpack_reduce(op)` |  |
| `math.MOP` | `reduce(op)` |  |
| `math.Replay` | `reduce(op)` |  |
| `math.Addr_mod[s0]` | `reduce(op)` |  |
| `math.Addr_mod[s1]` | `reduce(op) if in0.tile.num_faces > 1` |  |
| `math.Addr_mod[s2]` | `reduce(op) if in0.tile.num_faces == 4` |  |
| `math.Addr_mod[s3]` | `reduce(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Int8_math` | `is_int8_or_int32(in1.format.unpacked) or is_int8_or_int32(in0.format.unpacked)` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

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

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Zero_flag` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in1.format.unpacked, in0.format.unpacked)` |  |
| `pack.Edge_masks` | `pass_through` |  |
| `pack.Reads_per_face` | `1` |  |

