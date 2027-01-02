# sfpu_ternary

An SFPU operation on three tiles in DEST (where_tile, lerp_tile, addcmul_tile, addcdiv_tile, mac_tile, ...).


### init

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.SFPU_lane_config` | `default` |  |

### execute

**Requires** when called

| Field | Value | Why |
| --- | --- | --- |
| `math.SFPU_lane_config` | `default` |  |
| `math.SFPU_Fp32` | `kernel.fp32_dest_acc` |  |
| `math.Addr_mod[s6]` | `dest_advance(2)` |  |
| `math.Addr_mod[s7]` | `dest_advance(0)` |  |

**May change** to any value: `math.Dest_offset`

**Issues** SFPLOAD or SFPSTORE (`sfpu_dst_access`). The hardware needs, when it executes:

| Field | Value | Why |
| --- | --- | --- |
| `math.SFPU_Fp32` | `1 if st('math.Fp32_dest') else 0` | in the default mode the Vector Unit reads and writes 32-bit Dst datums only with SFPU_Fp32 set; it must match the width the Matrix Unit and the packer use |
| `math.SFPU_dest_format` | `0` | when enabled, its format replaces SrcB's configured format in choosing BF16 or FP16 |

