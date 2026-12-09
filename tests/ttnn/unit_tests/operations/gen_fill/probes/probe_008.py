import torch, ttnn

print(ttnn.fill.__doc__[:1500] if ttnn.fill.__doc__ else None)
device = ttnn.open_device(device_id=0)
try:

    def run(tdt, ndt, shape, v, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
        x = ttnn.from_torch(torch.zeros(shape, dtype=tdt), dtype=ndt, layout=layout, device=device, memory_config=mc)
        y = ttnn.fill(x, v)
        t = ttnn.to_torch(y)
        flat = t.flatten()[0]
        bits = t.view(torch.int16 if t.element_size() == 2 else torch.int32).flatten()[0].item() & (
            0xFFFF if t.element_size() == 2 else 0xFFFFFFFF
        )
        print(
            ndt,
            shape,
            v,
            "->",
            flat.item() if t.dtype != torch.uint32 else int(t.to(torch.int64).flatten()[0]),
            hex(bits),
            y.dtype,
            y.layout,
            tuple(y.shape),
            tuple(y.padded_shape),
            y.memory_config().buffer_type,
            y.buffer_address() == x.buffer_address(),
        )

    for v in [15.5, -29.5, 2147483647, -2147483648, 2147483647.0]:
        run(torch.int32, ttnn.int32, (1, 2), v)
    for v in [25.5, 4294967293, 4294967295, -10, -100, -2147483648, 2147483647]:
        run(torch.int32, ttnn.uint32, (1, 2), v)
    for v in [2, 43.5, 65535]:
        run(torch.int32, ttnn.uint16, (1, 2), v)
    for v in [0.1, -0.0, 3.4028235e38, -3.4028235e38, 2147483647.0, 1e39, float("nan")]:
        run(torch.float32, ttnn.bfloat16, (64, 64), v)
    for v in [0.1, -0.0, 3.4028234663852886e38, 1e39, 16777217, float("nan")]:
        run(torch.float32, ttnn.float32, (64, 64), v)
    run(torch.float32, ttnn.float32, (3, 5, 7), 1.5, layout=ttnn.ROW_MAJOR_LAYOUT)
    run(torch.float32, ttnn.float32, (3, 5, 7), 1.5, mc=ttnn.L1_MEMORY_CONFIG)
    x = ttnn.from_torch(torch.zeros((64, 64)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    o = ttnn.from_torch(torch.zeros((64, 64)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    r = ttnn.fill(x, 2.0, output_tensor=o)
    print("out form", r.buffer_address() == o.buffer_address())
    r = ttnn.fill(x, 2.0, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("mc form", r.memory_config())
finally:
    ttnn.close_device(device)
