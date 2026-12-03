import torch, ttnn

dev = ttnn.open_device(device_id=0)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("R attrs", [a for a in dir(mv) if not a.startswith("_")])
for a in [a for a in dir(mv) if not a.startswith("_")]:
    try:
        print("R", a, getattr(mv, a))
    except Exception as e:
        print("R", a, "ERR", e)
print("R unres", ttnn.get_max_worker_l1_unreserved_size() if False else "")
try:
    print("R maxunres", ttnn.get_max_worker_l1_unreserved_size(dev))
except Exception as e:
    print("R maxunres ERR", e)
x = ttnn.from_torch(
    torch.zeros(110 * 64, 1024, dtype=torch.bfloat16),
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
for a in [a for a in dir(mv) if not a.startswith("_")]:
    try:
        print("R after", a, getattr(mv, a))
    except Exception as e:
        print("R", a, "ERR", e)
print("R addr", x.buffer_address())
ttnn.close_device(dev)
