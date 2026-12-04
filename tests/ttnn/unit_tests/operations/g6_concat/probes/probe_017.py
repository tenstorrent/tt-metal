import torch, ttnn

dev = ttnn.open_device(device_id=0)


def mk(shape, mc=None):
    return ttnn.from_torch(
        torch.rand(shape), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
    )


def run(tag, ins, dim, **kw):
    try:
        o = ttnn.concat(ins, dim, **kw)
        print("P:", tag, o.dtype, o.layout, o.shape, o.padded_shape)
    except Exception as e:
        print("P:", tag, "EXC", str(e)[:200])


run("h unal h", [mk([1, 1, 40, 64]), mk([1, 1, 50, 64])], 2)
run("h unal first aligned", [mk([1, 1, 64, 64]), mk([1, 1, 50, 64])], 2)
run("h unal outer", [mk([1, 1, 40, 64]), mk([1, 1, 40, 64])], 1)
run("h unal w", [mk([1, 1, 40, 64]), mk([1, 1, 40, 64])], 3)
run("w16 w", [mk([1, 1, 32, 48]), mk([1, 1, 32, 48])], 3)
run("w16 last", [mk([1, 1, 32, 64]), mk([1, 1, 32, 48])], 3)
run("w7", [mk([1, 1, 32, 7]), mk([1, 1, 32, 7])], 3)
run("w7 h", [mk([1, 1, 32, 7]), mk([1, 1, 32, 7])], 2)
run("r2 h unal", [mk([20, 64]), mk([20, 64])], 0)
run("r2 w unal", [mk([32, 20]), mk([32, 20])], 1)
run("r1", [mk([96]), mk([96])], 0)
run("l1", [mk([1, 1, 40, 64], ttnn.L1_MEMORY_CONFIG), mk([1, 1, 50, 64], ttnn.L1_MEMORY_CONFIG)], 2)
