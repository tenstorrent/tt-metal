import torch, ttnn
from ttnn.operations.g6_triu import g6_triu

dev = ttnn.open_device(device_id=0)
x = torch.randn(1, 1, 96, 64) * 3
flat = x.view(-1)
for k, v in enumerate([float("nan"), float("-inf"), float("inf"), -0.0, 1e-40]):
    flat[k::8] = v
t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
xin = ttnn.to_torch(t)
o = ttnn.to_torch(g6_triu(t, diagonal=-3))
ref = torch.triu(xin, -3)
bits = torch.int16
diff = ref.view(bits) != o.view(bits)
vals = {}
for ii in diff.nonzero().tolist():
    ii = tuple(ii)
    key = (hex(int(xin.view(bits)[ii]) & 0xFFFF), hex(int(o.view(bits)[ii]) & 0xFFFF))
    vals[key] = vals.get(key, 0) + 1
print("R ndiff", int(diff.sum()), vals)
