# Experiment: Float16_b input unpacked straight to DEST (UnpackToDestFp32) — does it keep bf16 subnormals / NaN / -0.0?
import torch, ttnn
import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd
from ttnn.operations.aten_typecast import aten_typecast

orig = pd.create_program_descriptor


def patched(x, out, recipe):
    desc = orig(x, out, recipe)
    for k in desc.kernels:
        if "compute" in str(k.kernel_source) and x.dtype == ttnn.bfloat16:
            modes = [ttnn.UnpackToDestMode.Default] * pd.NUM_CIRCULAR_BUFFERS
            modes[pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
            k.config.unpack_to_dest_mode = modes
    return desc


import ttnn.operations.aten_typecast.aten_typecast as op

op.create_program_descriptor = patched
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
    for dst in ("bool", "float32", "bfloat16", "int32", "int8"):
        out = ttnn.to_torch(aten_typecast(tx, src="bfloat16", dst=dst)).flatten()
        hold = {
            "bool": torch.bfloat16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "int32": torch.int32,
            "int8": torch.int32,
        }[dst]
        ref = x.to(getattr(torch, dst)).to(hold).flatten()
        same = (
            (out == ref) | (torch.isnan(out.float()) & torch.isnan(ref.float()))
            if hold != torch.int32
            else (out == ref)
        )
        if dst in ("int32", "int8"):
            fin = torch.isfinite(x.float()).flatten()
            same = same | ~fin
        print("RESULT", dst, "all_same", bool(same.all()), "got", out[:16].tolist(), "torch", ref[:16].tolist())
finally:
    ttnn.close_device(device)
