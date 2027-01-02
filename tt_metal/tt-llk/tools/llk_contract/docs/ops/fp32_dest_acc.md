# fp32_dest_acc

Switches DEST between 16-bit and 32-bit accumulation within a kernel (op.enable). All three threads call it; the math thread writes the registers after the other two have stopped.


### reconfigure

**Requires** nothing.

**Ensures** on return (every other field is unchanged)

| Field | Value | Why |
| --- | --- | --- |
| `math.Fp32_dest` | `op.enable` |  |
| `math.SFPU_Fp32` | `op.enable` |  |
| `pack.Dest_read_32b` | `op.enable` | set to op.enable alone, while configure also sets it for a 32-bit DEST format without FP32 accumulation (cpack_common.h:479-483); after disable with an Int32 or Float32 DEST format the packer reads 16-bit |

