import torch, ttnn
from ttnn.operations.gen_to_memory_config import gen_to_memory_config

dev = ttnn.open_device(device_id=0)
f8 = ttnn.fp8_e4m3
D = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.uint16, ttnn.uint8]
t = ttnn.from_torch(torch.randn(32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for d in D:
    for s_, dd in [(ttnn.bfloat16, f8)] if d == ttnn.bfloat16 else []:
        pass
for d in D:
    for direction in ("to", "from"):
        try:
            if direction == "to":
                src = ttnn.from_torch(
                    torch.randint(0, 100, (32, 64)).to(torch.int32)
                    if d in (ttnn.uint32, ttnn.int32, ttnn.uint16)
                    else (torch.randint(0, 100, (32, 64)).to(torch.uint8) if d == ttnn.uint8 else torch.randn(32, 64)),
                    dtype=d,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                )
                o = ttnn.to_memory_config(src, ttnn.L1_MEMORY_CONFIG, dtype=f8)
            else:
                src = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG, dtype=f8) if False else None
                src = ttnn.typecast(t, f8)
                o = ttnn.to_memory_config(src, ttnn.L1_MEMORY_CONFIG, dtype=d)
            print(f"P {direction} {d}: stock OK {o.dtype}")
        except Exception as e:
            print(f"P {direction} {d}: stock ERR {str(e).splitlines()[0][:140]}")
        try:
            o2 = gen_to_memory_config(src, ttnn.L1_MEMORY_CONFIG, dtype=(f8 if direction == "to" else d))
            print(f"P {direction} {d}: ours OK")
        except Exception as e:
            print(f"P {direction} {d}: ours ERR {type(e).__name__} {str(e)[:100]}")
ttnn.close_device(dev)
