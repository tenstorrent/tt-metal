import torch, ttnn

dev = ttnn.open_device(device_id=0)
cases = [
    [(4, 1), (4, 2)],
    [(1, 32), (32, -1)],
    [(1, 32), (64, 32)],
    [(8, 1), (8, 8)],
    [(8, 1), (-1, 32)],
    [(3, 1), (2, 3, 1)],
    [(3, 1), (2, -1, 4)],
    [(1, 4), (3, 2, -1)],
    [(2, 1), (4, 3, 2, 5)],
    [(1, 1), (2, 3, 4, 5)],
    [(1,), (2, 3, 4)],
    [(4,), (2, 3, -1)],
    [(1, 3, 1), (2, -1, -1, 4)],
    [(1, 1, 1), (5, 4, 3, 2)],
    [(2, 1, 4), (3, 2, -1, 3, -1)],
    [(3, 1), (0, 3, 1)],
    [(3, 1), (2, 3, 0)],
    [(3, 1), (1, 3, 1)],
    [(3, 1), (1, 1, 3, 1)],
    [(32, 1), (32, 32)],
]
for lay in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
    for dt in (torch.float32, torch.int32):
        for i, o in cases:
            t = torch.ones(i, dtype=dt)
            x = ttnn.from_torch(t, layout=lay, device=dev)
            try:
                y = ttnn.expand(x, o)
                same = (
                    y.buffer_address() == x.buffer_address()
                    if y.storage_type() == ttnn.StorageType.DEVICE and x.physical_volume() > 0
                    else None
                )
                print(
                    lay,
                    dt,
                    i,
                    o,
                    "->",
                    list(y.shape),
                    list(y.padded_shape),
                    y.dtype,
                    y.layout,
                    y.memory_config().buffer_type,
                    "same_buf",
                    same,
                    "inpad",
                    list(x.padded_shape),
                    y.storage_type(),
                )
            except Exception as e:
                print(lay, dt, i, o, "ERR", str(e).splitlines()[0][:150])
ttnn.close_device(dev)
