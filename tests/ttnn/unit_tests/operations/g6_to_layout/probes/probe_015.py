import ttnn, torch

dev = ttnn.open_device(device_id=0)
print("attrs", [a for a in dir(dev) if "bank" in a.lower() or "alloc" in a.lower()])
try:
    print("L1 banks", dev.num_banks(ttnn.BufferType.L1))
except Exception as e:
    print("num_banks err", e)
g = dev.compute_with_storage_grid_size()
print("grid", g.x, g.y)
# bank of each page: allocate an L1 interleaved tensor of N pages and look at page addresses via buffer
t = ttnn.from_torch(
    torch.zeros(1, 1, 256, 128, dtype=torch.bfloat16),
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
print("buffer addr", t.buffer_address())
for name in ["worker_core_from_logical_core"]:
    print(name, hasattr(dev, name))
for x in range(g.x):
    print(x, dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)))
ttnn.close_device(dev)
