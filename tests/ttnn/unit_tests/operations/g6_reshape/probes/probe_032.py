import torch, ttnn, re

dev = ttnn.open_device(device_id=0)


def mcs(mc):
    s = str(mc)
    lay = re.search(r"memory_layout=TensorMemoryLayout::(\w+)", s).group(1)
    g = re.search(r"grid=\[(.*?)\], shape=\[(.*?)\]", s)
    nd = re.search(r"created_with_nd_shard_spec=(\d)", s).group(1)
    return f"{lay} grid={g.group(1) if g else None} shard=[{g.group(2) if g else None}] nd={nd}"


cases = [
    (
        "HEIGHT",
        (1, 1, 256, 32),
        (8, 1),
        [
            (1, 1, 32, 256),
            (1, 1, 128, 64),
            (256, 32),
            (1, 8192),
            (8192,),
            (2, 4, 32, 32),
            (1, 1, 64, 128),
            (1, 1, 512, 16),
        ],
    ),
    ("WIDTH", (1, 1, 256, 256), (1, 8), [(1, 1, 64, 1024), (1, 1, 512, 128), (65536,), (2, 128, 256)]),
    ("BLOCK", (128, 256), (2, 2), [(256, 128), (64, 512), (1, 128, 256), (32768,)]),
    ("HEIGHT", (100, 48), (1, 5), [(48, 100), (200, 24), (4800,)]),
    ("HEIGHT", (1, 1, 250, 32), (8, 1), [(1, 1, 32, 250), (500, 16)]),
]
for strat, ishape, (gy, gx), outs in cases:
    mc = ttnn.create_sharded_memory_config(
        shape=list(ishape),
        core_grid=ttnn.CoreGrid(y=gy, x=gx),
        strategy=getattr(ttnn.ShardStrategy, strat),
        use_height_and_width_as_shard_shape=False,
    )
    x = ttnn.from_torch(
        torch.rand(ishape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
    )
    print("R", strat, ishape, "in:", mcs(x.memory_config()))
    for o in outs:
        try:
            y = ttnn.reshape(x, o)
            print("R    ->", o, mcs(y.memory_config()), "view" if y.buffer_address() == x.buffer_address() else "copy")
        except Exception as e:
            print("R    ->", o, "ERR", str(e).splitlines()[0][:150])
# zero-volume allocate
try:
    t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([0, 1]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    print("R alloc0 ok", t.shape, t.padded_shape)
    t = ttnn.allocate_tensor_on_device(ttnn.Shape([0, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    print("R alloc0 tile ok", t.shape, t.padded_shape, ttnn.to_torch(t).shape)
except Exception as e:
    print("R alloc0 ERR", str(e)[:200])
ttnn.close_device(dev)
