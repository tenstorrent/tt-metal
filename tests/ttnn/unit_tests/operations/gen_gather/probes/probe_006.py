import torch, ttnn

dev = ttnn.open_device(device_id=0)


def Z(xs, isz, layout):
    xt = ttnn.from_torch(torch.randn(xs), dtype=ttnn.bfloat16, layout=layout, device=dev)
    it = ttnn.from_torch(torch.zeros(isz, dtype=torch.int32), dtype=ttnn.uint32, layout=layout, device=dev)
    try:
        r = ttnn.gather(xt, -1, it)
        print("Z", xs, isz, layout, "OK", list(r.shape), list(r.padded_shape), r.memory_config().buffer_type)
    except Exception as e:
        print("Z", xs, isz, layout, "ERR", type(e).__name__, str(e).split("\n")[0][:150])


for L in (ttnn.ROW_MAJOR_LAYOUT,):
    for xs, isz in [
        ((4, 64), (4, 0)),
        ((4, 64), (0, 64)),
        ((0, 64), (0, 32)),
        ((4, 0), (4, 0)),
        ((2, 0, 3), (2, 0, 3)),
        ((2, 3, 5), (2, 0, 5)),
        ((3, 64), (3, 0)),
    ]:
        Z(xs, isz, L)
Z((0, 64), (0, 32), ttnn.TILE_LAYOUT)
Z((5, 0, 64), (0, 0, 32), ttnn.TILE_LAYOUT)
Z((0, 3, 64), (0, 3, 32), ttnn.TILE_LAYOUT)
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
