# Experiment (2): set UnpackToDestFp32 for a bfloat16 input at descriptor construction, confirm it is applied, and check
# whether bf16 subnormals survive into DEST (bf16 -> bool / float32).
import torch, ttnn
import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from ttnn.operations.aten_typecast import aten_typecast

orig_cfg = ttnn.ComputeConfigDescriptor


class Cfg:
    def __new__(cls, *a, **kw):
        c = orig_cfg(*a, **kw)
        modes = [ttnn.UnpackToDestMode.Default] * pd.NUM_CIRCULAR_BUFFERS
        modes[pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = modes
        return c


pd.ttnn.ComputeConfigDescriptor = Cfg
device = ttnn.open_device(device_id=0)
try:
    pats = [
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x0040,
        0x0000,
        0x8000,
        0x3F80,
        0x7FC0,
        0xFFC0,
        0x7F81,
        0x7F80,
        0xFF80,
        0x3F81,
        0xC2F7,
        0x4B00,
    ]
    x = torch.tensor(pats * (2048 // len(pats)), dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(32, 64)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    d = pd.create_program_descriptor(tx, tx, 0)
    print(
        "RESULT mode applied:",
        [k.config.unpack_to_dest_mode[0] for k in d.kernels if "compute" in str(k.kernel_source)],
    )
    for dst in ("bool", "float32", "bfloat16"):
        out = ttnn.to_torch(aten_typecast(tx, src="bfloat16", dst=dst)).flatten()
        print("RESULT", dst, "got", out[:16].tolist())
finally:
    ttnn.close_device(device)
