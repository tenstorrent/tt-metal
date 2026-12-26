# transpose_dest

Transposes a tile in place in DEST (transpose_dest in the compute API). op.is_32bit selects the format-switching path for 32-bit DEST.

Parameters: `op.transpose_of_faces` in [False, True], `op.is_32bit` in [False, True]

### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.MOP` | `transpose_dest(op)` |  |
| `math.Replay` | `transpose_dest(op)` |  |
| `math.Addr_mod[s0]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s1]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s2]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s3]` | `transpose_dest(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `math.MOP` | `transpose_dest(op)` |  |
| `math.Replay` | `transpose_dest(op)` |  |
| `math.Addr_mod[s0]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s1]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s2]` | `transpose_dest(op)` |  |
| `math.Addr_mod[s3]` | `transpose_dest(op)` |  |
| `math.SrcA_keep_valid` | `0` |  |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.Src_format_override` | `0` |  |

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Fp32_dest` | `kernel.fp32_dest_acc` |  |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.SrcA_format_explicit` | `0 if op.is_32bit` |  |
| `math.Zero_flag` | `1` | as in transpose_32b: the execute sets the flag to 1 and leaves it |
| `math.Zero_flag_sw` | `1` |  |

**May change** to any value: `math.Dest_offset`, `math.SrcA_format`

