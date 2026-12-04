import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
nat = ttnn._ttnn.operations.data_movement.pad_force_native
# A: RM single core front pad
torch.manual_seed(0)
x = torch.rand((1, 1, 1, 1985)).bfloat16().float()
xt = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.bfloat16)
pad = ((0, 0), (0, 0), (0, 0), (49290, 0))
n = ttnn.to_torch(ttnn.pad(xt, padding=pad, value=0, use_multicore=False)).float()
g = ttnn.to_torch(g6_pad(xt, padding=pad, value=0, use_multicore=False)).float()
t = torch.nn.functional.pad(x, (49290, 0), value=0)
print("A shapes", n.shape, g.shape)
print("A nat==torch", torch.equal(n, t), "g==torch", torch.equal(g, t))
data_after = torch.cat([x, torch.zeros(1, 1, 1, 49290)], -1)
print("A nat==data_then_pad", torch.equal(n, data_after))
d = (n != t).nonzero()
print("A ndiff", d.shape[0], d[:3].tolist(), d[-3:].tolist() if d.shape[0] else None)
print(
    "A nat first",
    n[0, 0, 0, :4].tolist(),
    "nat 1985:",
    n[0, 0, 0, 1983:1988].tolist(),
    "nat end",
    n[0, 0, 0, -3:].tolist(),
)
# B: fp32 single core / sub core grids
x = torch.rand([1, 1, 45, 70], dtype=torch.float32)
xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
padding = [[0, 0], [0, 0], [0, 30], [0, 30]]
t = torch.nn.functional.pad(x, (0, 30, 0, 30), value=1.5)
for name, ctl in (("single", {"use_multicore": False}),):
    n = ttnn.to_torch(nat(xt, padding, 1.5, **ctl))
    g = ttnn.to_torch(g6_pad(xt, padding, 1.5, **ctl))
    diff = n != t
    print("B", name, "nat!=torch count", int(diff.sum()), "g==torch", torch.equal(g, t))
    print(
        "B in-data diff",
        int(diff[..., :45, :70].sum()),
        "pad uniq",
        torch.unique(n[diff]).tolist()[:5],
        hex(n[diff][0:1].view(torch.int32).item() & 0xFFFFFFFF) if diff.any() else None,
    )
# C: padded past tile grid
x = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
xt = ttnn.tilize_with_val_padding(rm, [1, 1, 64, 64], 7.0)
padding = [[0, 0], [0, 0], [0, 0], [0, 32]]
no = nat(xt, padding, 0.0)
print("C nat shape", list(no.shape), list(no.padded_shape), no.memory_config())
n = ttnn.to_torch(no)
t = torch.nn.functional.pad(x, (0, 32), value=0.0)
diff = n != t
print(
    "C ndiff",
    int(diff.sum()),
    "where cols",
    diff.nonzero()[:, 3].unique().tolist()[:5],
    "...",
    diff.nonzero()[:, 2].unique().tolist()[:3],
    "vals",
    torch.unique(n[diff]).tolist(),
)
nfull = ttnn.to_torch(no, logical_shape=False) if False else None
import numpy as np

try:
    print("C nat padded view", ttnn.to_torch(ttnn.Tensor.cpu(no)).shape)
except Exception as e:
    print("C err", e)
go = g6_pad(xt, padding, 0.0)
print("C g shape", list(go.shape), list(go.padded_shape))
ttnn.close_device(dev)
