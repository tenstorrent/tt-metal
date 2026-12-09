import torch, ttnn

dev = ttnn.open_device(device_id=0)
for shp in [(1, 1, 32, 32), (1, 1, 1, 5120)]:
    h = ttnn.from_torch(torch.ones(shp, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    try:
        y = ttnn.empty_like(h)
        print(shp, "stock ok", y.storage_type(), y.device(), tuple(y.shape), y.memory_config(), y.tensor_topology())
    except Exception as e:
        print(shp, "stock err", type(e).__name__, str(e)[:300])
print("default dev", ttnn.GetDefaultDevice() if hasattr(ttnn, "GetDefaultDevice") else "n/a")
ttnn.close_device(dev)
