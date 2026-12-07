import torch, ttnn
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)
t = torch.randn(100, 64)
x = ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
ref = ttnn.to_torch(x)
out = g6_chunk(x, 3, -2)
for o, r in zip(out, torch.chunk(ref, 3, -2)):
    print(
        "RES bfp8",
        o.dtype,
        list(o.shape),
        torch.equal(ttnn.to_torch(o).float(), r.float()),
        float((ttnn.to_torch(o).float() - r.float()).abs().max()),
    )
t = torch.randn(7, 45)
x = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
out = g6_chunk(x, 4, -1)
for o, r in zip(out, torch.chunk(t, 4, -1)):
    print("RES rm", list(o.shape), torch.equal(ttnn.to_torch(o), r))
t = torch.randn(3, 70, 99).bfloat16()
x = ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev)
out = g6_chunk(x, 4, -1)
for o, r in zip(out, torch.chunk(t, 4, -1)):
    print("RES tile W", list(o.shape), torch.equal(ttnn.to_torch(o), r))
out = g6_chunk(x, 3, -2)
for o, r in zip(out, torch.chunk(t, 3, -2)):
    print("RES tile H", list(o.shape), torch.equal(ttnn.to_torch(o), r))
ttnn.close_device(dev)
