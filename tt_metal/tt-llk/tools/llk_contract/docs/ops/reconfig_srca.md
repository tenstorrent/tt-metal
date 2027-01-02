# reconfig_srca

Switches unpacker A and the math thread to another input format without a full configure. Used by tilize_init_short_with_dt before the tilize init. Written for p_dim_stride_target::IGNORE (tile shape unchanged).

Operands: `in0` on srcA

### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Fp8_exponent[in0]` | `is_fp8_e4m3(in0.format.l1)` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `unpack.Ystride[in0]` | `canonical_y_stride(in0.format.unpacked)` | re-committed on every format change, since partial-face matmul reads it without setting it (llk_unpack_common.h:245-252) |
| `math.Src_unsigned[in0]` | `in0.format.l1 == UInt8` |  |
| `math.Int8_math` | `is_int8_or_int32(in0.format.unpacked)` | Set from srcA only, while configure uses srcA or srcB (llk_math_common.h:45 vs :206) |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in0.format.unpacked, srcB.format.unpacked)` |  |

