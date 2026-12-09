import torch, ttnn

dev = ttnn.open_device(device_id=0)


def T(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=None, idx=False, hi=4):
    if idx:
        t = torch.randint(0, hi, shape, dtype=torch.int32)
    else:
        t = (
            torch.randn(shape)
            if dtype in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)
            else torch.randint(0, 100, shape, dtype=torch.int32)
        )
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


def tryit(name, f):
    try:
        o = f()
        if isinstance(o, ttnn.Tensor):
            print(
                name,
                "OK shape",
                list(o.shape),
                "pad",
                list(o.padded_shape),
                o.dtype,
                o.layout,
                o.memory_config().buffer_type,
                o.memory_config().memory_layout,
                "ondev",
                ttnn.is_tensor_storage_on_device(o),
            )
        else:
            print(name, "OK", type(o))
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).split("\n")[0][:300])


x1 = T((64,), layout=ttnn.TILE_LAYOUT)
print("rank1 tile pad", list(x1.padded_shape))
tryit("rank1 tile", lambda: ttnn.gather(x1, 0, T((40,), ttnn.uint32, idx=True)))
tryit(
    "rank1 rm",
    lambda: ttnn.gather(
        T((64,), layout=ttnn.ROW_MAJOR_LAYOUT), 0, T((40,), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, idx=True)
    ),
)
tryit("sparse", lambda: ttnn.gather(T((32, 32)), 1, T((32, 32), ttnn.uint32, idx=True), sparse_grad=True))
tryit("L1 in", lambda: ttnn.gather(T((32, 64), mc=ttnn.L1_MEMORY_CONFIG), 1, T((32, 32), ttnn.uint32, idx=True)))
tryit("L1 idx", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True, mc=ttnn.L1_MEMORY_CONFIG)))
tryit("zero idx", lambda: ttnn.gather(T((4, 64)), 1, T((4, 0), ttnn.uint32, idx=True)))
tryit(
    "zero idx rm",
    lambda: ttnn.gather(
        T((4, 64), layout=ttnn.ROW_MAJOR_LAYOUT), 1, T((0, 64), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, idx=True)
    ),
)
tryit("zero in", lambda: ttnn.gather(T((0, 64)), 1, T((0, 32), ttnn.uint32, idx=True)))
for dt in (ttnn.uint16, ttnn.uint32, ttnn.int32):
    tryit(f"int {dt} tile", lambda: ttnn.gather(T((32, 64), dt), 1, T((32, 32), ttnn.uint32, idx=True)))
    tryit(
        f"int {dt} rm",
        lambda: ttnn.gather(
            T((32, 64), dt, ttnn.ROW_MAJOR_LAYOUT), 1, T((32, 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, idx=True)
        ),
    )
tryit("bfp8", lambda: ttnn.gather(T((32, 64), ttnn.bfloat8_b), 1, T((32, 32), ttnn.uint32, idx=True)))
tryit("idx int32", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.int32, idx=True)))
tryit("idx bf16", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.bfloat16)))
tryit("layout mismatch", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, idx=True)))
tryit("dim oob", lambda: ttnn.gather(T((32, 64)), 2, T((32, 32), ttnn.uint32, idx=True)))
tryit("dim -3", lambda: ttnn.gather(T((32, 64)), -3, T((32, 32), ttnn.uint32, idx=True)))
tryit("idx bigger", lambda: ttnn.gather(T((32, 64)), 1, T((64, 32), ttnn.uint32, idx=True)))
tryit("idx bigger on dim", lambda: ttnn.gather(T((32, 64)), 1, T((32, 128), ttnn.uint32, idx=True)))
tryit("out wrong shape", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True), out=T((32, 64))))
o = T((32, 32))
tryit("out ok", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True), out=o))
tryit(
    "out L1 vs mc",
    lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True), out=T((32, 32), mc=ttnn.L1_MEMORY_CONFIG)),
)
tryit(
    "mc L1",
    lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True), memory_config=ttnn.L1_MEMORY_CONFIG),
)
hs = ttnn.create_sharded_memory_config((64, 64), core_grid=ttnn.CoreGrid(y=1, x=2), strategy=ttnn.ShardStrategy.HEIGHT)
tryit("height sharded in", lambda: ttnn.gather(T((128, 64), mc=hs), 1, T((128, 64), ttnn.uint32, idx=True, mc=hs)))
tryit(
    "height sharded in, interleaved idx",
    lambda: ttnn.gather(T((128, 64), mc=hs), 1, T((128, 32), ttnn.uint32, idx=True)),
)
tryit("mc sharded out", lambda: ttnn.gather(T((128, 64)), 1, T((128, 64), ttnn.uint32, idx=True), memory_config=hs))
# host
xh = ttnn.from_torch(torch.randn(32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
ih = ttnn.from_torch(torch.randint(0, 64, (32, 32), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT)
tryit("host both", lambda: ttnn.gather(xh, 1, ih))
tryit("host idx", lambda: ttnn.gather(T((32, 64)), 1, ih))
tryit("nonaligned", lambda: ttnn.gather(T((3, 5, 7)), 1, T((2, 4, 6), ttnn.uint32, idx=True)))
tryit("rank0", lambda: ttnn.gather(T(()), 0, T((), ttnn.uint32, idx=True, hi=1)))
tryit(
    "rank0 rm",
    lambda: ttnn.gather(
        T((), layout=ttnn.ROW_MAJOR_LAYOUT), 0, T((), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, idx=True, hi=1)
    ),
)
tryit("dim as kw", lambda: ttnn.gather(input=T((32, 64)), dim=1, index=T((32, 32), ttnn.uint32, idx=True)))
tryit("pos idx", lambda: ttnn.gather(T((32, 64)), 1, T((32, 32), ttnn.uint32, idx=True)))
ttnn.close_device(dev)
