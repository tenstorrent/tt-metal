import torch, ttnn, gc
from ttnn.operations.gen_fill import gen_fill

dev = ttnn.open_device(device_id=0)


def mv():
    out = []
    for bt in (ttnn.BufferType.L1, ttnn.BufferType.DRAM):
        v = ttnn.get_memory_view(dev, bt)
        out.append({k: getattr(v, k) for k in dir(v) if not k.startswith("_") and not callable(getattr(v, k))})
    return out


def probe_addrs():
    ts = [
        ttnn.from_torch(
            torch.full((1, 1, 96, 128), 1.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=mc,
            tile=ttnn.Tile(t),
        )
        for mc in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)
        for t in ((32, 32), (16, 32))
    ]
    a = [t.buffer_address() for t in ts]
    del ts
    return a


# warm one stock op path (to_torch etc.)
m0 = mv()
a0 = probe_addrs()
m0b = mv()
print("MV0", m0)
for mc in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
    for tile in ((32, 32), (16, 32), (32, 16), (8, 32)):
        for dt in (ttnn.bfloat16, ttnn.float32):
            x = ttnn.from_torch(
                torch.full((1, 1, 64, 256), -1.0),
                dtype=dt,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=mc,
                tile=ttnn.Tile(tile),
            )
            gen_fill(x, 7.0, output_tensor=x)
            y = gen_fill(x, 0.0)
            ttnn.to_torch(y)
            del x, y
hs = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [16, 256],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
x = ttnn.from_torch(
    torch.full((1, 1, 64, 256), -1.0),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=hs,
    tile=ttnn.Tile((16, 32)),
)
gen_fill(x, 7.0, output_tensor=x)
del x
ttnn.synchronize_device(dev)
gc.collect()
m1 = mv()
a1 = probe_addrs()
print("MV1", m1)
print("ADDR", a0, a1)
print("EQ", m0 == m1, a0 == a1)
ttnn.close_device(dev)
