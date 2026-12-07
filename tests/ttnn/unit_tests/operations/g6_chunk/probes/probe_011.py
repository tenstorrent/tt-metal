import torch, ttnn
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(4, 300), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
try:
    out = ttnn.chunk(x, 300, -1)
    print("RES stock P>256", len(out))
except Exception as e:
    print("RES stock err", type(e).__name__, str(e)[:120])
try:
    out = g6_chunk(x, 300, -1)
    print("RES g6", len(out))
except Exception as e:
    print("RES g6 err", type(e).__name__, str(e)[:120])
ttnn.close_device(dev)
