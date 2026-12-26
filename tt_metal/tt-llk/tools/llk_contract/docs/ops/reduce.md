# reduce

Reduces in0 with the scaler tile in1 into one tile in DEST: max along rows, columns or both, and sum or average along columns or both (op.pool, op.dim). Sum and average along rows swap operands and are reduce_row_sum. The packer masks the output to the reduced row or column.

Operands: `in0` on srcA, `in1` on srcB, `out`
Parameters: `op.pool` in ['sum', 'avg', 'max'], `op.dim` in ['row', 'col', 'scalar'], `op.high_fidelity` in [False, True]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Haloize_mode` | `1 if op.dim == row else 0` |  |
| `unpack.MOP` | `unpack_reduce(op)` |  |
| `unpack.Replay` | `unpack_reduce(op)` |  |
| `unpack.X_end` | `unpack_reduce(op)` |  |
| `math.MOP` | `reduce(op) if op.dim != col or (op.pool != max and op.high_fidelity)` |  |
| `math.Replay` | `reduce(op) if op.dim != col or (op.pool != max and op.high_fidelity)` |  |
| `math.Addr_mod[s0]` | `reduce(op)` |  |
| `math.Addr_mod[s1]` | `reduce(op)` |  |
| `math.Addr_mod[s2]` | `reduce(op)` |  |
| `math.Addr_mod[s3]` | `reduce(op) if op.dim != scalar` |  |
| `math.Addr_mod[s4]` | `reduce(op) if op.pool == max and op.dim == row` |  |
| `math.Addr_mod[s5]` | `reduce(op) if op.pool == max and op.dim == row` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Zero_flag` | `1 if op.pool == max and op.dim == row else default_zero_flag(in0.format.unpacked, in1.format.unpacked)` | max along rows transposes through MOVD2B and ELWADD, which would flush datums with a zero low byte, so it keeps the flag at 1; every other reduce takes the default so a copy init before it does not leak in |
| `math.Zero_flag_sw` | `1 if op.pool == max and op.dim == row else default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `pack.Edge_masks` | `reduce_mask(op.dim, out)` | the packer writes only the reduced row or column; pack_tile after the init packs with this mask |
| `pack.Reads_per_face` | `out.tile.face_r_dim` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Tileize_mode` | `0` |  |
| `unpack.Row_stride` | `0` |  |
| `unpack.Haloize_mode` | `1 if op.dim == row else 0` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` |  |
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
| `math.MOP` | `reduce(op) if op.dim != col or (op.pool != max and op.high_fidelity)` |  |
| `math.Replay` | `reduce(op) if op.dim != col or (op.pool != max and op.high_fidelity)` |  |
| `math.Addr_mod[s0]` | `reduce(op)` |  |
| `math.Addr_mod[s1]` | `reduce(op)` |  |
| `math.Addr_mod[s2]` | `reduce(op)` |  |
| `math.Addr_mod[s3]` | `reduce(op) if op.dim != scalar` |  |
| `math.Addr_mod[s4]` | `reduce(op) if op.pool == max and op.dim == row` |  |
| `math.Addr_mod[s5]` | `reduce(op) if op.pool == max and op.dim == row` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.Int8_math` | `is_int8_or_int32(in0.format.unpacked) or is_int8_or_int32(in1.format.unpacked)` |  |
| `math.Src_format_override` | `0` |  |
| `math.SrcA_format_explicit` | `0` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked) if not (op.pool == max and op.dim == row)` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Zero_flag` | `1 if op.pool == max and op.dim == row` |  |
| `math.Zero_flag_sw` | `1 if op.pool == max and op.dim == row` |  |

**May change** to any value: `unpack.Base_address[in0]`, `unpack.Base_address[in1]`, `unpack.Config_context`, `unpack.Config_context_sw`, `math.Dest_offset`

**Issues** GMPOOL (`max_pool_faces`) when `op.pool == max`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Fp16a_force` | `0` | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | integer max needs the flag; without it integer 8 datums are ranked as FP16 |
| `math.Fp32_dest` | `0 if fpu_family(srcA.format.unpacked) == int8` | an integer max needs Fp32_enabled clear; with it set, integer 8 datums are ranked as if they were BF16 and the low bits of the result are cleared |

Legal only when: `fpu_family(srcA.format.unpacked) != int16 and (fpu_family(srcA.format.unpacked) == int8 or fpu_family(srcB.format.unpacked) == fpu_family(srcA.format.unpacked))`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

**Issues** GAPOOL (`sum_pool_faces`) when `op.pool != max`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | as MVMUL, whose functional model GAPOOL shares: keeping source datums with zero exponent bits is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` |  |
| `math.Src_format_override` | `0` |  |

Legal only when: `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

**Issues** ELWADD, ELWSUB or ELWMUL (`eltwise_faces`) when `op.pool == max and op.dim == row`. The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | with the flag at 1 the instruction keeps SrcB datums whose exponent bits are 0, an asymmetric mode that cannot represent 0.0 and should not be used |
| `math.Fp16a_force` | `0` | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | the flag alone selects integer arithmetic: without it integer 8 operands are read as FP16, with it any operands are read as integers |
| `math.Fidelity_base` | `0` | ELWADD and ELWSUB with a nonzero fidelity phase are unsupported; for ELWMUL the phases are counted from the RWC, which assumes a base of 0 |

Legal only when: `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`; `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

### uninit

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `pack.Edge_masks` | `pass_through` | The clear leaves TILE_FACE_SET_MAPPING_0 and the face-set select as the config left them and turns the face-set select off; pass-through assumes those are not read while it is off |
| `pack.Reads_per_face` | `1` | the packer reconfig asserts it is 1 (cpack_common.h:539-543) |

