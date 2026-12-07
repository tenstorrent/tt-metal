import torch, ttnn
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding as G

dev = ttnn.open_device(device_id=0)
t = ttnn.from_torch(torch.randn(1, 1, 33, 64), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
try:
    G(t, use_multicore=True)
except Exception as e:
    print("EXC", str(e)[:3000])
ttnn.close_device(dev)
