import time, torch, ttnn
from ttnn.operations.g6_squeeze import g6_squeeze
from ttnn.operations.g6_squeeze import g6_squeeze_program_descriptor as pd

d = ttnn.open_device(device_id=0)
cases = [
    ((1, 1, 2048, 3072), ttnn.TILE_LAYOUT, 0),
    ((1, 1, 66, 128, 32), ttnn.ROW_MAJOR_LAYOUT, 0),
    ((1, 1, 32, 2560), ttnn.TILE_LAYOUT, -4),
    ((1, 32, 2560), ttnn.TILE_LAYOUT, 0),
    ((1, 1, 131072), ttnn.ROW_MAJOR_LAYOUT, 1),
]
# collision / fresh-address test: interleave shapes, fresh inputs each iteration, keep outputs alive
keep = []
for it in range(3):
    for shape, layout, dim in cases:
        tx = torch.randn(shape, dtype=torch.bfloat16)
        x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=layout, device=d, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        held = ttnn.to_torch(x)
        o = g6_squeeze(x, dim)
        keep.append(o)
        got = ttnn.to_torch(o)
        assert torch.equal(got.view(torch.int16), torch.squeeze(held, dim).contiguous().view(torch.int16)), (it, shape)
print("OK collision/fresh-address, cache entries", len(pd._DESCRIPTOR_CACHE))
for shape, layout, dim in cases[:2]:
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=d,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    g6_squeeze(x, dim)
    ttnn.synchronize_device(d)
    t = time.perf_counter()
    for _ in range(50):
        o = g6_squeeze(x, dim)
    ttnn.synchronize_device(d)
    print(f"T: {shape} call {(time.perf_counter()-t)/50*1e6:.0f}us")
ttnn.close_device(d)
