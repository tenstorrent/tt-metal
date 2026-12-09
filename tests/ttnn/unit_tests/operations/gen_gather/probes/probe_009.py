import torch, ttnn

dev = ttnn.open_device(device_id=0)
for xs, isz in [((64,), (64,)), ((64,), (40,)), ((5,), (3,))]:
    for L in (ttnn.TILE_LAYOUT,):
        xt = ttnn.from_torch(torch.randn(xs), dtype=ttnn.bfloat16, layout=L, device=dev)
        it = ttnn.from_torch(torch.zeros(isz, dtype=torch.int32), dtype=ttnn.uint32, layout=L, device=dev)
        print("R", "pads", list(xt.padded_shape), list(it.padded_shape))
        try:
            r = ttnn.gather(xt, 0, it)
            print("R", xs, isz, "OK", list(r.shape), list(r.padded_shape))
        except Exception as e:
            print("R", xs, isz, "ERR", str(e).split("\n")[0][:150])
hs = ttnn.create_sharded_memory_config(
    (32, 64),
    core_grid=ttnn.CoreGrid(y=1, x=4),
    strategy=ttnn.ShardStrategy.HEIGHT,
    use_height_and_width_as_shard_shape=True,
)
for nm, mcx, mci, mco in [
    ("hs both", hs, hs, None),
    ("hs x only", hs, None, None),
    ("hs idx only", None, hs, None),
    ("out mc hs", None, None, hs),
]:
    xt = ttnn.from_torch(
        torch.randn(128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mcx
    )
    it = ttnn.from_torch(
        torch.randint(0, 64, (128, 64), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mci,
    )
    try:
        r = ttnn.gather(xt, 1, it, memory_config=mco)
        print("S", nm, "OK", r.memory_config().memory_layout, r.memory_config().buffer_type)
    except Exception as e:
        print("S", nm, "ERR", str(e).split("\n")[0][:200])
ttnn.close_device(dev)
