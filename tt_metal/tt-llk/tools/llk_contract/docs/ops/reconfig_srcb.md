# reconfig_srcb

Switches unpacker B and the math thread to another input format without a full configure (reconfig_data_format_srcb). Written for p_dim_stride_target::IGNORE (tile shape unchanged).

Operands: `in1` on srcB

### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[in1]` | `in1.format.l1` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` |  |
| `unpack.Fp8_exponent[in1]` | `is_fp8_e4m3(in1.format.l1)` |  |
| `unpack.Zstride[in1]` | `canonical_z_stride(in1.format.unpacked)` |  |
| `math.Src_unsigned[in1]` | `in1.format.l1 == UInt8` |  |
| `math.Int8_math` | `is_int8_or_int32(in1.format.unpacked)` | Set from srcB only, while configure uses srcA or srcB (llk_math_common.h:45 vs :222) |
| `math.Zero_flag` | `default_zero_flag(srcA.format.unpacked, in1.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(srcA.format.unpacked, in1.format.unpacked)` |  |

