import torch, ttnn, traceback

device = ttnn.open_device(device_id=0)


def show(tag, fn):
    try:
        y = fn()
        if isinstance(y, ttnn.Tensor):
            print(
                tag,
                "OK",
                y.storage_type(),
                y.shape,
                y.padded_shape,
                y.dtype,
                y.layout,
                y.memory_config() if y.storage_type() == ttnn.StorageType.DEVICE else None,
                y.tensor_topology(),
                y.spec.tile if hasattr(y.spec, "tile") else "",
            )
        else:
            print(tag, "OK nontensor", type(y))
    except Exception as e:
        print(tag, "ERR", type(e).__name__, str(e).split("\n")[0][:300])


x = ttnn.from_torch(torch.ones(2, 1, 4, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
h = ttnn.from_torch(torch.ones(2, 1, 4, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
print("H topo", h.tensor_topology())
show("host+dev", lambda: ttnn.empty_like(h, device=device))
for r in [1, 2, 3, 5, 6, 8]:
    s = [3] * r
    xr = ttnn.from_torch(torch.ones(*s, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    show(f"rank{r}", lambda: ttnn.empty_like(xr))
show(
    "rank0",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.tensor(1.0, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ),
)
show(
    "zero vol RM",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(0, 4, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ),
)
show(
    "zero vol TILE",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(2, 0, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ),
)
for dt in [ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.bfloat4_b]:
    show(f"dt {dt}", lambda: ttnn.empty_like(x, dtype=dt))
    show(f"dt {dt} RM", lambda: ttnn.empty_like(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT))
ms = ttnn.create_sharded_memory_config(
    (32, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
xs = ttnn.from_torch(
    torch.ones(1, 1, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=ms
)
show("sharded", lambda: ttnn.empty_like(xs))
show("sharded->RM", lambda: ttnn.empty_like(xs, layout=ttnn.ROW_MAJOR_LAYOUT))
show("sharded->f32", lambda: ttnn.empty_like(xs, dtype=ttnn.float32))
show("sharded->DRAM", lambda: ttnn.empty_like(xs, memory_config=ttnn.DRAM_MEMORY_CONFIG))
show("int->sharded", lambda: ttnn.empty_like(x, memory_config=ms))
show(
    "int1x1x32x128->sharded",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(1, 1, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device),
        memory_config=ms,
    ),
)
show("bad mem", lambda: ttnn.empty_like(x, memory_config=5))
show("bad dtype", lambda: ttnn.empty_like(x, dtype=5))
show("bad layout", lambda: ttnn.empty_like(x, layout=5))
show("bad device", lambda: ttnn.empty_like(x, device=5))
show("dtype None", lambda: ttnn.empty_like(x, dtype=None, layout=None, device=None, memory_config=None))
xrm = ttnn.from_torch(torch.ones(3, 5, dtype=torch.bfloat16), device=device)
show("rm in", lambda: ttnn.empty_like(xrm))
show("rm->tile", lambda: ttnn.empty_like(xrm, layout=ttnn.TILE_LAYOUT))
show("rm->bfp8", lambda: ttnn.empty_like(xrm, dtype=ttnn.bfloat8_b))
xt16 = ttnn.from_torch(
    torch.ones(1, 1, 16, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((16, 32))
)
print("XT16", xt16.spec)
show("tile16", lambda: ttnn.empty_like(xt16))
yt = ttnn.empty_like(xt16)
print("YT16", yt.spec, yt.spec == xt16.spec)
show("tile16->f32", lambda: ttnn.empty_like(xt16, dtype=ttnn.float32))
yt = ttnn.empty_like(xt16, dtype=ttnn.float32)
print("YT16f", yt.spec)
print("TensorSpec ctor:", ttnn.TensorSpec.__init__.__doc__)
ttnn.close_device(device)
