import torch, ttnn

dev = ttnn.open_device(device_id=0)


def t(shape, layout, dtype=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch.randn(shape).bfloat16(), dtype=dtype, layout=layout, device=dev, memory_config=mc)


def show(tag, x, *a, **k):
    try:
        y = ttnn.reshape(x, *a, **k)
        print(
            "P",
            tag,
            list(y.shape),
            list(y.padded_shape),
            "view" if y.buffer_address() == x.buffer_address() else "copy",
        )
    except Exception as e:
        print("P", tag, "RAISE", type(e).__name__, str(e).splitlines()[0][-150:])


T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
show("tile shrink aligned", t([1, 128, 1024], T), [1, 64, 1024])
show("tile shrink 32x256->1x256", t([32, 256], T), [1, 256])
show("tile shrink 64x256->32x256", t([64, 256], T), [32, 256])
show("tile shrink 64x256->16x256", t([64, 256], T), [16, 256])
show("tile shrink 64x256->2x16x256", t([64, 256], T), [2, 16, 256])
show("tile shrink lastdim", t([64, 256], T), [64, 128])
show("tile grow", t([32, 256], T), [64, 256])
show("rm shrink", t([64, 256], R), [32, 256])
show("rm shrink odd", t([64, 256], R), [3, 256])
show("rm shrink lastdim", t([64, 256], R), [64, 128])
show("rm 3arg relabel", t([64, 256], R), [32, 256], [64, 256])
show("tile 3arg padded bigger", t([1, 64, 128], T), [1, 128, 64], [1, 160, 64])
show("tile 3arg odd", t([1, 64, 128], T), [1, 128, 64], [1, 128, 64])
show("tile 3arg relabel smaller padded", t([16, 32, 1536], T), [16, 1, 1536], [16, 32, 1536])
show("tile 3arg relabel diff padded", t([16, 32, 1536], T), [16, 1, 1536], [1, 512, 1536])
show("tile 3arg pad mismatch", t([16, 32, 1536], T), [16, 1, 1536], [16, 64, 1536])
show("tile -1 zero", t([0, 32], T), [-1, 32])
show("tile 1d", t([32, 32], T), [1024])
show("rank0?", t([1, 1], T), [])
x = t([1, 1, 32, 64], T)
show("tile memcfg L1", x, [1, 1, 64, 32], memory_config=ttnn.L1_MEMORY_CONFIG)
show("tile view memcfg L1", x, [1, 32, 64], memory_config=ttnn.L1_MEMORY_CONFIG)
x = t([1, 1, 32, 64], R)
show("rm view memcfg L1", x, [1, 32, 64], memory_config=ttnn.L1_MEMORY_CONFIG)
show("rm memcfg L1", x, [1, 64, 32], memory_config=ttnn.L1_MEMORY_CONFIG)
ttnn.close_device(dev)
