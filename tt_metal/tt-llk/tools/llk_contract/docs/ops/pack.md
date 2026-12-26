# pack

Packs tiles from DEST to L1 (pack_tile). The init programs the packer for Default mode.

Operands: `out`

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `pack.MOP` | `pack(out, default)` |  |
| `pack.Addr_mod[s0]` | `default` |  |
| `pack.Addr_mod[s1]` | `default` |  |
| `pack.Addr_mod[s2]` | `default` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `pack.MOP` | `pack(out, default)` |  |
| `pack.Addr_mod[s0]` | `default` |  |
| `pack.Addr_mod[s1]` | `default` |  |
| `pack.Addr_mod[s2]` | `default` |  |
| `pack.Ystride` | `16 * datum_size(out.format.dest)` |  |
| `pack.Zstride` | `packer_z_stride(out.format.dest, default)` |  |
| `pack.Out_strides` | `0` |  |
| `pack.X_end` | `15` |  |
| `pack.In_data_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Out_data_format` | `out.format.l1` |  |
| `pack.Exp_section_size` | `0 if out.format.l1 in (Lf8, Int8) else (1 if out.tile.partial_face else out.tile.num_faces)` |  |
| `pack.Dest_format` | `Float16 if out.format.l1 == Fp8_e4m3 else out.format.dest` |  |
| `pack.Dest_read` | `dest_read(out.format.dest, out.format.l1, kernel.fp32_dest_acc)` |  |
| `math.Dest_remap` | `0` | the Default program reads DEST without the remap; pack_untilize turns it on and nothing turns it off (finding) |

**May change** to any value: `pack.L1_address`

**Issues** PACR (`pack_tiles`). The hardware needs, when it executes:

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

