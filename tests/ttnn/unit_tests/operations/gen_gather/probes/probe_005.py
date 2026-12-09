import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
i = ttnn.from_torch(
    torch.randint(0, 64, (32, 32), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev
)
o = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def tryit(name, f):
    try:
        r = f()
        print("K", name, "OK", type(r).__name__, (r is o) if r is not None else None)
    except Exception as e:
        print("K", name, "ERR", type(e).__name__, str(e).split("\n")[0][:200])


tryit("input kw", lambda: ttnn.gather(input=x, dim=1, index=i))
tryit("input_tensor kw", lambda: ttnn.gather(input_tensor=x, dim=1, index=i))
tryit("output_tensor", lambda: ttnn.gather(x, 1, i, output_tensor=o))
tryit("optional_tensor", lambda: ttnn.gather(x, 1, i, optional_tensor=o))
tryit("out", lambda: ttnn.gather(x, 1, i, out=o))
tryit("queue_id", lambda: ttnn.gather(x, 1, i, queue_id=0))
tryit("sparse pos", lambda: ttnn.gather(x, 1, i, False))
tryit("no index", lambda: ttnn.gather(x, 1))
tryit("sparse False kw", lambda: ttnn.gather(x, 1, i, sparse_grad=False))
tryit("mc None", lambda: ttnn.gather(x, 1, i, memory_config=None))
tryit("dim float", lambda: ttnn.gather(x, 1.0, i))
tryit("dim bool", lambda: ttnn.gather(x, True, i))
tryit("dim np", lambda: ttnn.gather(x, __import__("numpy").int64(1), i))
tryit("index None", lambda: ttnn.gather(x, 1, None))
tryit("x torch", lambda: ttnn.gather(torch.randn(3, 3), 1, i))


# zero volumes
def Z(xs, isz, layout):
    xt = ttnn.from_torch(torch.randn(xs), dtype=ttnn.bfloat16, layout=layout, device=dev)
    it = ttnn.from_torch(torch.zeros(isz, dtype=torch.int32), dtype=ttnn.uint32, layout=layout, device=dev)
    try:
        r = ttnn.gather(xt, -1, it)
        print("Z", xs, isz, layout, "OK", list(r.shape), list(r.padded_shape))
    except Exception as e:
        print("Z", xs, isz, layout, "ERR", type(e).__name__, str(e).split("\n")[0][:150])


for L in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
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
# rank1 tile
for xs, isz in [((64,), (64,)), ((64,), (40,)), ((5,), (3,))]:
    for L in (ttnn.TILE_LAYOUT,):
        xt = ttnn.from_torch(torch.randn(xs), dtype=ttnn.bfloat16, layout=L, device=dev)
        it = ttnn.from_torch(torch.zeros(isz, dtype=torch.int32), dtype=ttnn.uint32, layout=L, device=dev)
        try:
            r = ttnn.gather(xt, 0, it)
            print("R", xs, isz, "OK", list(r.shape), list(r.padded_shape))
        except Exception as e:
            print("R", xs, isz, "ERR", str(e).split("\n")[0][:150])
# sharded that fit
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
        print("S", nm, "OK", r.memory_config())
    except Exception as e:
        print("S", nm, "ERR", str(e).split("\n")[0][:200])
ttnn.close_device(dev)
