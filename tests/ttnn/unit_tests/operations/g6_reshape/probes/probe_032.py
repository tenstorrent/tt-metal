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
            y.memory_config().buffer_type,
        )
    except Exception as e:
        print("P", tag, "RAISE", type(e).__name__, str(e).splitlines()[0][-150:])


T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
S = lambda l: ttnn.Shape(l)
show("tile shrink aligned", t([1, 128, 1024], T), S([1, 64, 1024]))
show("tile shrink 32x256->1x256", t([32, 256], T), S([1, 256]))
show("tile shrink 64x256->32x256", t([64, 256], T), S([32, 256]))
show("tile shrink 64x256->16x256", t([64, 256], T), S([16, 256]))
show("tile shrink 64x256->2x16x256", t([64, 256], T), S([2, 16, 256]))
show("tile shrink lastdim", t([64, 256], T), S([64, 128]))
show("tile shrink lastdim2", t([64, 256], T), S([32, 256 * 2 - 256]))
show("tile shrink 64x256->2x8x256", t([64, 256], T), S([2, 8, 256]))
show("tile grow", t([32, 256], T), S([64, 256]))
show("rm shrink", t([64, 256], R), S([32, 256]))
show("rm shrink odd", t([64, 256], R), S([3, 256]))
show("rm shrink lastdim", t([64, 256], R), S([64, 128]))
show("rm grow", t([64, 256], R), S([128, 256]))
show("tile shrink unpadded input", t([50, 256], T), S([32, 256]))
show("tile shrink to padded", t([64, 256], T), S([1, 32, 256]))
show("tuple shrink", t([64, 256], T), (32, 256))
x = t([64, 256], T)
show("shrink memcfg", x, S([32, 256]), memory_config=ttnn.DRAM_MEMORY_CONFIG)
show("shrink memcfg l1", x, S([32, 256]), memory_config=ttnn.L1_MEMORY_CONFIG)
show("shrink with -1", x, S([32, 256]))
ttnn.close_device(dev)
