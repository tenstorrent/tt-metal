import torch, ttnn
from ttnn.operations.g6_concat import g6_concat, g6_concat_plan

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
ts = [torch.rand(1, 1, 40, 64), torch.rand(1, 1, 40, 96)]
ins = [ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev) for t in ts]
print("P:", g6_concat_plan(ins, 3)["regime"])
a = ttnn.to_torch(ttnn.concat(ins, 3))
b = ttnn.to_torch(g6_concat(ins, 3))
ref = torch.cat([ttnn.to_torch(i) for i in ins], 3)
print(
    "P: native==ref",
    torch.equal(a, ref),
    "ours==ref",
    torch.equal(b, ref),
    (a.float() - ref.float()).abs().max(),
    (b.float() - ref.float()).abs().max(),
)
d = (a.float() - b.float()).abs()
print("P: diff positions", d.nonzero()[:10].tolist())
