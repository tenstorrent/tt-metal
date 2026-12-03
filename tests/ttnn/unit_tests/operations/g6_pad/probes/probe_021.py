import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
nat = ttnn._ttnn.operations.data_movement.pad_force_native
x = torch.rand([1, 1, 45, 70])
xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
pairs = [(0, 0), (0, 0), (0, 30), (0, 30)]
n = ttnn.to_torch(nat(xt, pairs, 1.5, use_multicore=False))
g = ttnn.to_torch(g6_pad(xt, pairs, 1.5, use_multicore=False))
d = (n.view(torch.int32) != g.view(torch.int32)).nonzero()
print("B ndiff", d.shape[0], "rows", d[:, 2].unique().tolist(), "cols", d[:, 3].unique().tolist())
print(
    "B gvals",
    [hex(int(a) & 0xFFFFFFFF) for a in g[d[:, 0], d[:, 1], d[:, 2], d[:, 3]].view(torch.int32).unique()],
    "nvals",
    [hex(int(a) & 0xFFFFFFFF) for a in n[d[:, 0], d[:, 1], d[:, 2], d[:, 3]].view(torch.int32).unique()],
)
ttnn.close_device(dev)
