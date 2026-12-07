import torch, ttnn

print(ttnn.move.__doc__)
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
try:
    ttnn.move(x)
    print("host ok")
except Exception as e:
    print("HOST ERR", type(e).__name__, str(e)[:200])
x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print([a for a in dir(x) if "buffer" in a.lower() or "addr" in a.lower()])
a = x.buffer_address()
y = ttnn.move(x, memory_config=ttnn.L1_MEMORY_CONFIG)
print("mc arg:", y.memory_config(), y.buffer_address(), a)
try:
    z = ttnn.move(y, ttnn.DRAM_MEMORY_CONFIG)
    print("positional mc ok", z.memory_config())
except Exception as e:
    print("POS ERR", type(e).__name__, str(e)[:300])
print("L1 banks", dev.num_banks(ttnn.BufferType.L1) if hasattr(dev, "num_banks") else None)
print([a for a in dir(dev) if "bank" in a.lower() or "core" in a.lower()])
ttnn.close_device(dev)
