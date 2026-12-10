import torch, ttnn

dev = ttnn.open_device(device_id=0)
D = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.uint16, ttnn.uint8]
TD = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
    ttnn.uint32: torch.int32,
    ttnn.int32: torch.int32,
    ttnn.uint16: torch.int16,
    ttnn.uint8: torch.uint8,
}
for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
    for s in D:
        if lay == ttnn.ROW_MAJOR_LAYOUT and s in (ttnn.bfloat8_b, ttnn.bfloat4_b):
            continue
        if s == ttnn.int32:
            x = torch.randint(-1000, 1000, (32, 64), dtype=torch.int32)
        elif s in (ttnn.uint32,):
            x = torch.randint(0, 300000, (32, 64), dtype=torch.int32)
        elif s == ttnn.uint16:
            x = torch.randint(0, 30000, (32, 64), dtype=torch.int16)
        elif s == ttnn.uint8:
            x = torch.randint(0, 255, (32, 64), dtype=torch.uint8)
        else:
            x = torch.randn(32, 64) * 100
        t = ttnn.from_torch(x.to(TD[s]), dtype=s, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for d in D:
            if d == s:
                continue
            try:
                o = ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG, dtype=d)
                try:
                    ot = ttnn.to_torch(o)
                    ref = x.double()
                    diff = (ot.double() - ref).abs().max().item()
                    ex = (
                        torch.equal(
                            ot.double(), x.to(TD[d] if d not in (ttnn.uint32, ttnn.uint16) else torch.int64).double()
                        )
                        if True
                        else None
                    )
                except Exception as e:
                    diff = f"to_torch err {type(e).__name__}"
                    ex = None
                print(f"PAIR {lay} {s} -> {d}: OK out={o.dtype} {o.layout} maxdiff={diff}")
            except Exception as e:
                print(f"PAIR {lay} {s} -> {d}: ERR {type(e).__name__}: {str(e).splitlines()[0][:150]}")
ttnn.close_device(dev)
