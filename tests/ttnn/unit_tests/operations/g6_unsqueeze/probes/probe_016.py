import torch, ttnn

dev = ttnn.open_device(device_id=0)
for shape, dim, layout in [
    ((57, 83), 1, ttnn.TILE_LAYOUT),
    ((123, 259), -2, ttnn.TILE_LAYOUT),
    ((8732,), 1, ttnn.ROW_MAJOR_LAYOUT),
    ((8732,), -1, ttnn.ROW_MAJOR_LAYOUT),
    ((7,), 1, ttnn.ROW_MAJOR_LAYOUT),
    ((3, 5), 2, ttnn.ROW_MAJOR_LAYOUT),
]:
    x = torch.rand(shape, dtype=torch.bfloat16)
    t = ttnn.from_torch(x, layout=layout, device=dev)
    o = ttnn.unsqueeze(t, dim)
    print(
        "CASE",
        shape,
        dim,
        layout,
        "in page",
        t.buffer_page_size(),
        "->",
        tuple(o.shape),
        tuple(o.padded_shape),
        o.dtype,
        o.layout,
        o.memory_config(),
        "page",
        o.buffer_page_size(),
        "same",
        o.buffer_address() == t.buffer_address(),
    )
ttnn.close_device(dev)
