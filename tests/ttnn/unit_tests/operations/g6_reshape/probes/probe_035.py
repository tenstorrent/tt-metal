import torch, ttnn

dev = ttnn.open_device(device_id=0)
print(
    "R",
    [
        a
        for a in dir(dev)
        if "l1" in a.lower() or "alloc" in a.lower() or "lowest" in a.lower() or "memory" in a.lower()
    ],
)
try:
    print("R lowest", dev.lowest_occupied_compute_l1_address())
except Exception as e:
    print("R lowest ERR", e)
x = ttnn.from_torch(
    torch.zeros(110 * 64, 1024, dtype=torch.bfloat16),
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
try:
    print("R lowest after", dev.lowest_occupied_compute_l1_address(), x.buffer_address())
except Exception as e:
    print("R lowest ERR", e)
print(
    "R",
    [
        a
        for a in dir(ttnn)
        if "l1" in a.lower()
        and ("base" in a.lower() or "size" in a.lower() or "unreserved" in a.lower() or "memory" in a.lower())
    ],
)
try:
    print("R mv", ttnn.get_memory_view(dev, ttnn.BufferType.L1))
except Exception as e:
    print("R mv ERR", str(e)[:300])
ttnn.close_device(dev)
