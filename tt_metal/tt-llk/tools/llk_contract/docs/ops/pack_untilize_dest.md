# pack_untilize_dest

Packs tiles already in DEST to L1 as rows (pack_untilize_dest). Same packer program as pack_untilize.

Operands: `out`

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Dest_remap` | `1` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `(0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)) if (is_bfp(out.format.l1) or out.format.l1 in (Lf8, Int8))` |  |
| `pack.Fp8_exponent` | `is_fp8_e4m3(out.format.l1)` |  |
| `pack.Exp_threshold` | `exp_threshold(out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Exp_threshold_en` | `1 if kernel.fp32_dest_acc and out.format.l1 in (Bfp8, Bfp4, Bfp2) else 0` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read_32b` | `1 if kernel.fp32_dest_acc or out.format.dest in (Int32, UInt32, Float32) else 0` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.MOP` | `pack_untilize(out, op)` |  |
| `pack.Replay` | `pack_untilize(out, op)` |  |
| `pack.Addr_mod[s0]` | `untilize` |  |
| `pack.Addr_mod[s1]` | `untilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `2 * out.tile.face_r_dim * 16 * datum_size(out.format.dest)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `pack_untilize_x_end(op)` |  |
| `pack.Untilize_row_offset` | `untilize_row_offset(out, op)` |  |

**May change** to any value: `pack.Dest_offset`

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `math.Dest_remap` | `1` |  |
| `pack.MOP` | `pack_untilize(out, op)` |  |
| `pack.Replay` | `pack_untilize(out, op)` |  |
| `pack.Addr_mod[s0]` | `untilize` |  |
| `pack.Addr_mod[s1]` | `untilize` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `2 * out.tile.face_r_dim * 16 * datum_size(out.format.dest)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `pack_untilize_x_end(op)` |  |
| `pack.Untilize_row_offset` | `untilize_row_offset(out, op)` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `pack.Edge_masks` | `pass_through` |  |
| `pack.Reads_per_face` | `1` |  |
| `pack.L1_acc` | `0` |  |

**May change** to any value: `pack.L1_address`

