import torch, ttnn

device = ttnn.open_device(device_id=0)
for dt in [ttnn.bfloat16, ttnn.int32]:
    for layout in [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]:
        t = torch.randint(-100, 100, (1, 1, 32, 64)).to(torch.bfloat16 if dt == ttnn.bfloat16 else torch.int32)
        x = ttnn.from_torch(t, dtype=dt, layout=layout, device=device)
        try:
            y = ttnn.permute(x, (0, 1, 2))
            print(
                "ANSWER",
                dt,
                layout,
                y.shape,
                y.padded_shape,
                y.dtype,
                y.layout,
                y.memory_config(),
                torch.equal(ttnn.to_torch(y).reshape(t.shape), t),
            )
        except Exception as e:
            print("RAISE", dt, layout, type(e).__name__, str(e)[:300])
ttnn.close_device(device)
