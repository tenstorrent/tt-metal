import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    mc = t.memory_config()
    addr = t.buffer_address() if t.is_allocated() else None
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} {t.dtype} {t.layout} addr={addr} mc={mc}"


def run(name, x, *a, **k):
    try:
        out = ttnn.chunk(x, *a, **k)
        print("OK", name, "n=", len(out), "in:", desc(x))
        for o in out:
            print("   ", desc(o))
        return out
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, tdt=torch.float32):
    n = 1
    for s in shape:
        n *= s
    t = torch.arange(n, dtype=tdt).reshape(shape)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


x = mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
run("d-3 c3", x, 3, -3)
run("d-3 c1", x, 1, -3)
run("d-4 c2", x, 2, -4)
run("d-5 c2 r4", mk((2, 2, 4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, -5)
run("d-2 r1", mk((6,), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, -2)
run("d-3 tile", mk((64, 64)), 3, -3)
run("out kw", x, 2, 0, output_tensor=x)
run("input_tensor kw", input_tensor=x, chunks=2, dim=0)
run("tile zero vol", mk((0, 64)), 2, 0)
run("tile zero vol2", mk((64, 0)), 2, 0)
run("tile zero vol3", mk((2, 0, 64)), 2, 0)
run("rm zero dim chunk", mk((3, 0, 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 1)
run("fp32 tile nonal W", mk((64, 100), ttnn.float32), 3, -1)
run("fp32 tile nonal H", mk((100, 64), ttnn.float32), 3, -2)
run("bfp8 nonal H", mk((100, 64), ttnn.bfloat8_b), 3, -2)
run("bfp4 nonal W", mk((64, 100), ttnn.bfloat4_b), 3, -1)
run("bf16 tile nonal H r3", mk((2, 40, 64)), 2, 1)
run("int32 tile nonal", mk((64, 100), ttnn.int32, tdt=torch.int32), 3, -1)
run("uint8 tile", mk((64, 128), ttnn.uint8, tdt=torch.int32), 2, -1)
run("uint8 tile nonal", mk((64, 100), ttnn.uint8, tdt=torch.int32), 3, -1)
run("uint16 rm", mk((64, 100), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, tdt=torch.int32), 3, -1)
run("bf16 rm 5d", mk((2, 3, 4, 4, 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 5, 3)
run("bf16 tile 5d d1", mk((2, 3, 4, 4, 2), ttnn.bfloat16), 2, 1)
run("rm cut batch", mk((2, 8, 6), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 3, 1)
# sharded
hs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
run("height sharded tile d-1", mk((128, 64), mc=hs), 2, -1)
run("height sharded tile d-2", mk((128, 64), mc=hs), 2, -2)
ws = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
run("width sharded tile d-1", mk((64, 128), mc=ws), 2, -1)
bs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK, use_height_and_width_as_shard_shape=True
)
run("block sharded tile d-1", mk((128, 128), mc=bs), 2, -1)
run("block sharded tile d-2", mk((128, 128), mc=bs), 2, -2)
hsr = ttnn.create_sharded_memory_config(
    (4, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
run("height sharded rm", mk((8, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=hsr), 2, -1)
run("height sharded rm d0", mk((8, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=hsr), 2, 0)
ttnn.close_device(dev)
