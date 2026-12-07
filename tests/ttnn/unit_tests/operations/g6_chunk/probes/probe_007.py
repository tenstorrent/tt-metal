import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    mc = t.memory_config()
    addr = t.buffer_address() if t.is_allocated() else None
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} {t.dtype} {t.layout} addr={addr} mc={mc}"


def run(name, *a, **k):
    try:
        out = ttnn.chunk(*a, **k)
        x = a[0] if a else k["input_tensor"]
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


run("bfp8 H144 c3", mk((144, 64), ttnn.bfloat8_b), 3, -2)
run("bfp8 W nonal rank3 batchcut", mk((3, 40, 64), ttnn.bfloat8_b), 2, 0)
run("uint16 tile nonal", mk((64, 100), ttnn.uint16, tdt=torch.int32), 3, -1)
run("uint32 tile nonal", mk((64, 100), ttnn.uint32, tdt=torch.int32), 3, -1)
run("bf16 L1 tile nonal", mk((64, 100), mc=ttnn.L1_MEMORY_CONFIG), 3, -1)
run("bf16 rm L1", mk((64, 100), layout=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.L1_MEMORY_CONFIG), 3, -1)
hs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
run("height sharded tile d-1", mk((128, 64), mc=hs), 2, -1)
run("height sharded tile d-2", mk((128, 64), mc=hs), 2, -2)
ws = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
run("width sharded tile d-1", mk((64, 128), mc=ws), 2, -1)
run("width sharded tile d-2", mk((64, 128), mc=ws), 2, -2)
bs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(y=2, x=2), ttnn.ShardStrategy.BLOCK, use_height_and_width_as_shard_shape=True
)
run("block sharded tile d-1", mk((128, 128), mc=bs), 2, -1)
run("block sharded tile d-2", mk((128, 128), mc=bs), 2, -2)
run("block sharded tile nonal", mk((128, 128), mc=bs), 3, -1)
hsr = ttnn.create_sharded_memory_config(
    (4, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
run("height sharded rm d-1", mk((8, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=hsr), 2, -1)
run("height sharded rm d0", mk((8, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=hsr), 2, 0)
ttnn.close_device(dev)
