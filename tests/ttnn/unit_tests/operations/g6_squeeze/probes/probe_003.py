import time, torch, ttnn
from ttnn.operations.g6_squeeze import g6_squeeze
from ttnn.operations.g6_squeeze.g6_squeeze_program_descriptor import create_program_descriptor

d = ttnn.open_device(device_id=0)
for shape, layout in [((1, 1, 2048, 3072), ttnn.TILE_LAYOUT), ((1, 1, 66, 128, 32), ttnn.ROW_MAJOR_LAYOUT)]:
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=d,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = g6_squeeze(x, 0)
    ttnn.synchronize_device(d)
    t = time.perf_counter()
    for _ in range(50):
        o = g6_squeeze(x, 0)
    ttnn.synchronize_device(d)
    t1 = (time.perf_counter() - t) / 50
    t = time.perf_counter()
    for _ in range(50):
        create_program_descriptor(x, out)
    t2 = (time.perf_counter() - t) / 50
    print(f"T: {shape} call {t1*1e6:.0f}us  desc_build {t2*1e6:.0f}us")
ttnn.close_device(d)
