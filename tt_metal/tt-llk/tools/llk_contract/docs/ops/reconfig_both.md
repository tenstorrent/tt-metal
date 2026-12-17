# reconfig_both

Switches both unpackers and the math thread to other input formats (reconfig_data_format). Written for p_dim_stride_target::IGNORE.

Operands: `in0` on srcA, `in1` on srcB

### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `unpack.Input_format[in0]` | `in0.format.l1` |  |
| `unpack.Input_format[in1]` | `in1.format.l1` |  |
| `unpack.Out_data_format[in0]` | `in0.format.unpacked` |  |
| `unpack.Out_data_format[in1]` | `in1.format.unpacked` |  |
| `unpack.Fp8_exponent[in0]` | `is_fp8_e4m3(in0.format.l1)` |  |
| `unpack.Fp8_exponent[in1]` | `is_fp8_e4m3(in1.format.l1)` |  |
| `unpack.Zstride[in0]` | `canonical_z_stride(in0.format.unpacked)` |  |
| `unpack.Zstride[in1]` | `canonical_z_stride(in1.format.unpacked)` |  |
| `unpack.Ystride[in0]` | `canonical_y_stride(in0.format.unpacked)` |  |
| `math.Src_unsigned[in0]` | `in0.format.l1 == UInt8` |  |
| `math.Src_unsigned[in1]` | `in1.format.l1 == UInt8` |  |
| `math.Int8_math` | `is_int8_or_int32(in0.format.unpacked) or is_int8_or_int32(in1.format.unpacked)` |  |
| `math.Zero_flag` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |
| `math.Zero_flag_sw` | `default_zero_flag(in0.format.unpacked, in1.format.unpacked)` |  |

