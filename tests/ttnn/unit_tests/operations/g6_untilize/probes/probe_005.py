import torch, ttnn

dev = ttnn.open_device(device_id=0)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("MV", [a for a in dir(mv) if not a.startswith("_")])
print("MV", {a: getattr(mv, a) for a in dir(mv) if not a.startswith("_") and not callable(getattr(mv, a))})
print("BASE", ttnn.get_allocator_base_address(dev, ttnn.BufferType.L1))
t = ttnn.from_torch(
    torch.randn(4, 4, 256, 512, dtype=torch.bfloat16),
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("MV", {a: getattr(mv, a) for a in dir(mv) if not a.startswith("_") and not callable(getattr(mv, a))})
try:
    r = ttnn.experimental_get_l1_occupied_ranges(dev, ttnn.MeshCoordinate(0, 0))
    print("OCC", type(r), list(r.items())[:2] if hasattr(r, "items") else r)
except Exception as e:
    print("ERR", e)
ttnn.close_device(dev)
