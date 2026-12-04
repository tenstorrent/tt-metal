import torch, ttnn
from ttnn.operations.g6_concat import g6_concat

dev = ttnn.open_device(device_id=0)
for seed in range(4):
    torch.manual_seed(seed)
    ts = [torch.rand((1, 1, 40, 64)).to(torch.bfloat16), torch.rand((1, 1, 40, 96)).to(torch.bfloat16)]
    ins = [ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev) for t in ts]
    a = ttnn.to_torch(ttnn.concat(ins, 3))
    b = ttnn.to_torch(g6_concat(ins, 3))
    ref = torch.cat([ttnn.to_torch(i) for i in ins], 3)
    d = (a.float() - b.float()).abs()
    print(
        "P:",
        seed,
        torch.equal(a, ref),
        torch.equal(b, ref),
        d.nonzero()[:6].tolist(),
        a[d > 0][:4].tolist(),
        b[d > 0][:4].tolist(),
        ref[d > 0][:4].tolist(),
    )
