import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    try:
        mc = t.memory_config() if t.storage_type() == ttnn.StorageType.DEVICE else None
    except Exception as e:
        mc = repr(e)
    return f"shape={list(t.shape)} padded={list(t.padded_shape)} dtype={t.dtype} layout={t.layout} storage={t.storage_type()} mc={mc}"


# host tensors
for lay in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
    x = ttnn.from_torch(torch.rand(32, 64, dtype=torch.bfloat16), layout=lay)
    y = ttnn.reshape(x, (64, 32))
    print("host", lay, desc(y))
    x = ttnn.from_torch(torch.rand(1, 2, 32, 6, dtype=torch.bfloat16), layout=lay)
    y = ttnn.reshape(x, (1, 2, 8, 24))
    print("host", lay, desc(y))
# zero element
for lay in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
    for mc in (None, ttnn.L1_MEMORY_CONFIG):
        for i, o in (([0], [0, 1]), ([0], [1, 0]), ([0, 5], [0, 0, 5]), ([5, 0], [0, 5, 0])):
            x = ttnn.from_torch(torch.rand(i, dtype=torch.bfloat16), layout=lay, device=dev, memory_config=mc)
            y = ttnn.reshape(x, o)
            print("zero", desc(x), "->", desc(y), y.buffer_address() == x.buffer_address() if True else None)
    for i, o in (([0], [0, 1]), ([5, 0], [0, 5, 0])):
        x = ttnn.from_torch(torch.rand(i, dtype=torch.bfloat16), layout=lay)
        y = ttnn.reshape(x, o)
        print("zerohost", desc(y))
# rm height sharded
mc = ttnn.create_sharded_memory_config(
    shape=[1, 1, 256, 32],
    core_grid=ttnn.CoreGrid(y=8, x=1),
    strategy=ttnn.ShardStrategy.HEIGHT,
    use_height_and_width_as_shard_shape=False,
)
x = ttnn.from_torch(
    torch.rand(1, 1, 256, 32, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
)
y = ttnn.reshape(x, (1, 1, 32, 256))
print("rmhs", desc(x), "->", desc(y))
y = ttnn.reshape(x, (1, 1, 128, 64))
print("rmhs", desc(y))
y = ttnn.reshape(x, (1, 1, 512, 16))
print("rmhs", desc(y))
mc = ttnn.create_sharded_memory_config(
    shape=[1, 1, 256, 256],
    core_grid=ttnn.CoreGrid(y=1, x=8),
    strategy=ttnn.ShardStrategy.WIDTH,
    use_height_and_width_as_shard_shape=False,
)
x = ttnn.from_torch(
    torch.rand(1, 1, 256, 256, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
)
y = ttnn.reshape(x, (1, 1, 64, 1024))
print("rmws", desc(x), "->", desc(y))
mc = ttnn.create_sharded_memory_config(
    shape=[64, 128],
    core_grid=ttnn.CoreGrid(y=2, x=2),
    strategy=ttnn.ShardStrategy.BLOCK,
    use_height_and_width_as_shard_shape=True,
)
x = ttnn.from_torch(
    torch.rand(128, 256, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
)
y = ttnn.reshape(x, (256, 128))
print("rmbs", desc(x), "->", desc(y))
# volume shrink
x = ttnn.from_torch(torch.rand(1, 128, 1024, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
for s in ([1, 64, 1024], [1, 1, 64, 1024], [64, 1024], [1, 96, 1024], [1, 50, 1024]):
    try:
        y = ttnn.reshape(x, ttnn.Shape(s))
        print("shrink", s, desc(y), y.buffer_address() == x.buffer_address())
    except Exception as e:
        print("shrink", s, "ERR", str(e).splitlines()[0][:200])
    try:
        y = ttnn.reshape(x, s)
        print("shrinklist", s, desc(y), y.buffer_address() == x.buffer_address())
    except Exception as e:
        print("shrinklist", s, "ERR", str(e).splitlines()[0][:200])
x = ttnn.from_torch(torch.rand(1, 128, 1024, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
for s in ([1, 64, 1024], [1, 50, 1024], [1, 64, 512], [1, 256, 1024]):
    try:
        y = ttnn.reshape(x, ttnn.Shape(s))
        print("rmshrink", s, desc(y), y.buffer_address() == x.buffer_address())
    except Exception as e:
        print("rmshrink", s, "ERR", str(e).splitlines()[0][:200])
x = ttnn.from_torch(torch.rand(32, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
try:
    y = ttnn.reshape(x, ttnn.Shape([1, 256]))
    print("rep", desc(y))
except Exception as e:
    print("rep ERR", str(e)[:400])
x = ttnn.from_torch(torch.rand(1, 1, 32, 32, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
try:
    ttnn.reshape(x, [-1, 65536, 65536, 65536, 65536])
except Exception as e:
    print("ovf", type(e).__name__, str(e)[:400])
for s in ([3, -1], [-1, -1], [0, -1], [5, 7], [-2, 512]):
    try:
        y = ttnn.reshape(x, s)
        print("bad", s, desc(y))
    except Exception as e:
        print("bad", s, type(e).__name__, str(e).split("\n")[0][:300])
ttnn.close_device(dev)
