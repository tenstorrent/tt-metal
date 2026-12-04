import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for shape, pad, v in [
    ([30, 60], [(0, 32), (0, 32)], 5),
    ([2, 60], [(0, 0), (0, 64)], 5),
    ([32, 32], [(0, 32), (0, 0)], 5),
    ([32, 32], [(0, 0), (0, 32)], 5),
]:
    tx = torch.randn(shape).bfloat16()
    a = ttnn.from_torch(tx, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(tx, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    q = ttnn.to_torch(a).float()
    yn = ttnn.to_torch(ttnn.pad(a, pad, v)).float()
    yg = ttnn.to_torch(g6_pad(b, pad, v)).float()
    d = (yn - yg).abs()
    idx = (d > 0.03 + 0.05 * yn.abs()).nonzero()
    print("R", shape, pad, "bad", idx.shape[0], "first", idx[:5].tolist())
    if idx.shape[0]:
        i, j = idx[0].tolist()
        print("R native", yn[i, max(0, j - 3) : j + 3].tolist())
        print("R g6    ", yg[i, max(0, j - 3) : j + 3].tolist())
        if i < shape[0] and j < shape[1]:
            print("R input q", q[i, max(0, j - 3) : j + 3].tolist())
ttnn.close_device(dev)
