# reconfig_pack

Switches the packer to another output format without a full configure (pack_reconfig_data_format).

Operands: `out`

### reconfigure

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `pack.Reads_per_face` | `1` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` | set only for BFP outputs (and zeroed for Lf8 and Int8); for other outputs the reconfig keeps the old value, while configure sets the face count for every format (cpack_common.h:560-577) |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1)` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Exp_threshold_en` | `1 if kernel.fp32_dest_acc and out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc or out.format.dest in (Int32, UInt32, Float32) else 0` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` | the reconfig sets Default-mode strides, so after a tilize or untilize init the packer program and its strides disagree until the next init |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

