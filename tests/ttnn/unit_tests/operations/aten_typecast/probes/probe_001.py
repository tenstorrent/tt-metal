import torch, ttnn
from ttnn.operations.aten_typecast import aten_typecast

device = ttnn.open_device(device_id=0)
try:
    pats = [0x0001, 0x8001, 0x007F, 0x807F, 0x0040, 0x0000, 0x8000, 0x3F80]
    x = torch.tensor(pats * (2048 // len(pats)), dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(32, 64)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for dst in ("bool", "float32"):
        out = ttnn.to_torch(aten_typecast(tx, src="bfloat16", dst=dst)).flatten()[:8]
        ref = x.to(getattr(torch, dst)).to(torch.bfloat16 if dst == "bool" else torch.float32).flatten()[:8]
        print("RESULT", dst, "got", out.tolist(), "torch", ref.tolist())
finally:
    ttnn.close_device(device)
