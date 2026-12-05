import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for H, W in [(64, 64), (32, 512)]:
    allbits = torch.arange(0, 65536, dtype=torch.int32)
    bits = allbits[torch.randint(0, 65536, (H * W,))]
    bits[:16] = torch.tensor(
        [
            0x0000,
            0x8000,
            0x0001,
            0x8001,
            0x007F,
            0x807F,
            0x0040,
            0x7F80,
            0xFF80,
            0x7FC0,
            0x7F81,
            0xFFC1,
            0x7FFF,
            0x7F7F,
            0xFF7F,
            0x3F80,
        ]
    )
    bits = bits.reshape(1, 1, H, W)
    tu = ttnn.from_torch(
        bits, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    y = ttnn.tilize(tu)
    yb = ttnn.to_torch(y).to(torch.int32) & 0xFFFF
    print(H, W, "uint16 tilize mismatches", int((yb != bits).sum()), y.dtype, y.layout)
    xb = bits.to(torch.int16).view(torch.bfloat16)
    tb = ttnn.from_torch(
        xb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    yb2 = ttnn.to_torch(ttnn.tilize(tb)).view(torch.int16).to(torch.int32) & 0xFFFF
    d = yb2 != bits
    print("bf16 tilize mismatches", int(d.sum()), "neg-zero kept:", int(yb2.flatten()[1]) == 0x8000)
ttnn.close_device(dev)
