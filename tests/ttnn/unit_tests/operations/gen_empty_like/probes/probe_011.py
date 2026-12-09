import torch, ttnn, traceback

device = ttnn.open_device(device_id=0)
print("DEVTYPE", type(device))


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
            )
        else:
            print(tag, "OK nontensor", type(y))
    except Exception as e:
        print(tag, "ERR", type(e).__name__, str(e).split("\n")[0][:200])


x = ttnn.from_torch(torch.ones(2, 1, 4, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
print("X", x.shape, x.padded_shape, x.tensor_topology())
show("plain", lambda: ttnn.empty_like(x))
show("layoutTILE", lambda: ttnn.empty_like(x, layout=ttnn.TILE_LAYOUT))
show("layoutRM", lambda: ttnn.empty_like(x, layout=ttnn.ROW_MAJOR_LAYOUT))
show("dtype f32", lambda: ttnn.empty_like(x, dtype=ttnn.float32))
show("dtype bfp8", lambda: ttnn.empty_like(x, dtype=ttnn.bfloat8_b))
show("dtype bfp8 RM", lambda: ttnn.empty_like(x, dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT))
show("mem L1", lambda: ttnn.empty_like(x, memory_config=ttnn.L1_MEMORY_CONFIG))
show("device", lambda: ttnn.empty_like(x, device=device))
show("positional dtype", lambda: ttnn.empty_like(x, ttnn.float32))
show("kw tensor", lambda: ttnn.empty_like(tensor=x))
show("kw input_tensor", lambda: ttnn.empty_like(input_tensor=x))
show("out", lambda: ttnn.empty_like(x, out=x))
show("noargs", lambda: ttnn.empty_like())
show("None", lambda: ttnn.empty_like(None))
show("torch", lambda: ttnn.empty_like(torch.ones(2, 2)))
h = ttnn.from_torch(torch.ones(2, 1, 4, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
show("host", lambda: ttnn.empty_like(h))
show("host+dev", lambda: ttnn.empty_like(h, device=device))
show("host RM", lambda: ttnn.empty_like(ttnn.from_torch(torch.ones(3, 5))))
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
    "zero vol",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(0, 4, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ),
)
for dt in [ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.bfloat4_b]:
    show(f"dt {dt}", lambda: ttnn.empty_like(x, dtype=dt))
# sharded input, layout change
ms = ttnn.create_sharded_memory_config(
    (32, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
xs = ttnn.from_torch(
    torch.ones(1, 1, 32, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=ms
)
show("sharded", lambda: ttnn.empty_like(xs))
show("sharded->RM", lambda: ttnn.empty_like(xs, layout=ttnn.ROW_MAJOR_LAYOUT))
show("sharded->DRAM", lambda: ttnn.empty_like(xs, memory_config=ttnn.DRAM_MEMORY_CONFIG))
show("int->sharded", lambda: ttnn.empty_like(x, memory_config=ms))
show("bad mem", lambda: ttnn.empty_like(x, memory_config=5))
show("bad dtype", lambda: ttnn.empty_like(x, dtype=5))
ttnn.close_device(device)
