import torch, ttnn, time
from ttnn.operations.g6_untilize import g6_untilize

dev = ttnn.open_device(device_id=0)
for shape in [(1, 1, 64, 64), (2, 2, 128, 128)]:
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    t = ttnn.from_torch(x, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=dev)
    got = ttnn.to_torch(g6_untilize(t))
    print("OK" if torch.equal(got, x) else "BAD", "uint8", shape)
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 2))})
nd = ttnn.MemoryConfig(
    ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([4, 4, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR)
)
x = torch.randn(4, 4, 256, 512, dtype=torch.bfloat16)
t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=nd)
try:
    got = ttnn.to_torch(g6_untilize(t, memory_config=ttnn.L1_MEMORY_CONFIG, use_multicore=True))
    print("OK" if torch.equal(got, x) else "BAD", "nd clash case")
except Exception as e:
    print("ERR", str(e)[:300])
x = torch.randint(-(2**31), 2**31 - 1, (1, 1, 32, 128), dtype=torch.int32)
t = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev)
for i in range(3):
    g6_untilize(t)
ttnn.synchronize_device(dev)
t0 = time.perf_counter()
for i in range(200):
    o = g6_untilize(t)
ttnn.synchronize_device(dev)
t1 = time.perf_counter()
for i in range(200):
    o = ttnn.untilize(t)
ttnn.synchronize_device(dev)
t2 = time.perf_counter()
from ttnn.operations.g6_untilize.g6_untilize_program_descriptor import l1_cb_budget

t3 = time.perf_counter()
for i in range(200):
    l1_cb_budget(dev)
t4 = time.perf_counter()
print(
    "T host per call g6 %.1f us, stock %.1f us, mem view %.1f us"
    % ((t1 - t0) / 200 * 1e6, (t2 - t1) / 200 * 1e6, (t4 - t3) / 200 * 1e6)
)
ttnn.close_device(dev)
