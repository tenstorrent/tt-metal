import torch, ttnn

dev = ttnn.open_device(device_id=0)


def run(name, shape, layout, dtype, args, kwargs={}, mem=ttnn.DRAM_MEMORY_CONFIG):
    try:
        t = (
            torch.rand(shape).bfloat16().float()
            if dtype not in (ttnn.int32, ttnn.uint16, ttnn.uint32)
            else torch.randint(0, 100, shape, dtype=torch.int32)
        )
        x = ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mem)
        y = ttnn.pad(x, *args, **kwargs)
        view = y.buffer_address() == x.buffer_address()
        print(
            f"OK {name}: in {list(x.shape)}/{list(x.padded_shape)} -> {list(y.shape)}/{list(y.padded_shape)} view={view} {y.dtype} {y.layout} mem={y.memory_config().memory_layout} {y.memory_config().buffer_type}"
        )
    except Exception as e:
        print(f"ERR {name}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")


T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
run("tile_front_h16", (32, 64), T, ttnn.bfloat16, (), dict(padding=((16, 16), (0, 32)), value=0))
run("tile_front_w32", (32, 64), T, ttnn.bfloat16, (), dict(padding=((32, 32),), value=0))
run("tile_front_lead", (2, 32, 64), T, ttnn.bfloat16, ([(1, 0), (0, 0), (0, 0)], 0.0))
run("tile_front_lead_v", (2, 32, 64), T, ttnn.bfloat16, ([(1, 1), (0, 0), (0, 0)], 3.0))
run("tile_len3_rank2", (32, 64), T, ttnn.bfloat16, (), dict(padding=((0, 32), (0, 32), (0, 32)), value=0))
run("tile_18x13_to32 v0", (1, 1, 18, 13), T, ttnn.bfloat16, ([1, 1, 32, 32], [0, 0, 0, 0]), dict(value=0))
run("tile_18x13_to32 v7", (1, 1, 18, 13), T, ttnn.bfloat16, ([1, 1, 32, 32], [0, 0, 0, 0]), dict(value=7))
run("tile_18x13_h_inside v7", (1, 1, 18, 13), T, ttnn.bfloat16, ([(0, 4), (0, 0)], 7.0))
run("tile_18x13_h_inside v0", (1, 1, 18, 13), T, ttnn.bfloat16, ([(0, 4), (0, 0)], 0.0))
run("tile_zero", (1, 1, 18, 13), T, ttnn.bfloat16, ([(0, 0), (0, 0)], 3.0))
run("rm_zero", (1, 1, 18, 13), R, ttnn.bfloat16, ([(0, 0), (0, 0)], 3.0))
run("rank1 tile", (24,), T, ttnn.bfloat16, ([(0, 24)], 2.0))
run("rank1 rm", (24,), R, ttnn.bfloat16, ([(0, 24)], 2.0))
run("rank5 rm", (5, 4, 3, 2, 1), R, ttnn.bfloat16, ([(1, 1), (0, 2), (1, 0), (0, 1), (2, 3)], 2.0))
run("rank5 tile", (5, 4, 3, 2, 1), T, ttnn.bfloat16, ([(0, 1), (0, 2), (0, 0), (0, 1), (0, 3)], 2.0))
run("rm_low_w", (2, 3, 10, 20), R, ttnn.bfloat16, ([(0, 1), (3, 25), (4, 6)], 1))
run("rm_low_w_u16", (2, 3, 10, 20), R, ttnn.uint16, ([(0, 1), (3, 25), (4, 6)], 1))
run("bf8 tile", (1, 1, 18, 13), T, ttnn.bfloat8_b, ([1, 1, 64, 64], [0, 0, 0, 0]), dict(value=7))
run("bf8 rm", (1, 1, 18, 13), R, ttnn.bfloat8_b, ([1, 1, 64, 64], [0, 0, 0, 0]), dict(value=7))
run(
    "tile l1 out", (1, 1, 18, 13), T, ttnn.bfloat16, ([(0, 40), (0, 0)], 7.0), dict(memory_config=ttnn.L1_MEMORY_CONFIG)
)
run("u32 v neg", (1, 1, 18, 13), R, ttnn.uint32, ([(0, 40), (0, 0)], -1))
run("i32 v big", (1, 1, 18, 13), R, ttnn.int32, ([(0, 40), (0, 0)], 2**33))
run("i32 v float", (1, 1, 18, 13), R, ttnn.int32, ([(0, 40), (0, 0)], 1.5))
run("u32 tile 2^32", (1, 196), T, ttnn.uint32, ([(0, 60)], 2**32))
run("rank4 5pairs", (1, 1, 8, 64), T, ttnn.bfloat16, ([(0, 0), (0, 0), (0, 0), (0, 8), (0, 0)], 0.0))
ttnn.close_device(dev)
