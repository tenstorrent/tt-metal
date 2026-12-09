import torch, ttnn

dev = ttnn.open_device(device_id=0)


def run(name, fn):
    try:
        print("P:", name, fn())
    except Exception as e:
        print(
            "P:",
            name,
            "ERR",
            str(e).splitlines()[0][:150],
            [l for l in str(e).splitlines() if "info" in l or "requires" in l][:1],
        )


t = torch.randn(1, 1, 128, 128).bfloat16()
h = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def f1():
    r = ttnn.typecast(h, dtype=ttnn.float32)
    return (r.storage_type(), r.dtype, r.layout, r.shape, r.padded_shape, torch.equal(ttnn.to_torch(r), t.float()))


run("HOST", f1)
hr = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def f2():
    r = ttnn.typecast(hr, dtype=ttnn.int32)
    return (r.storage_type(), r.dtype, r.layout, torch.equal(ttnn.to_torch(r), t.float().to(torch.int32)))


run("HOSTRM", f2)
d = ttnn.from_torch(
    torch.randint(-5, 5, (1, 1, 64, 64), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=dev
)
run(
    "SAME",
    lambda: (lambda r: (r.buffer_address() == d.buffer_address(), str(r.memory_config().buffer_type)))(
        ttnn.typecast(d, ttnn.int32)
    ),
)
run(
    "SAME-L1",
    lambda: (lambda r: (r.buffer_address() == d.buffer_address(), str(r.memory_config().buffer_type)))(
        ttnn.typecast(d, ttnn.int32, memory_config=ttnn.L1_MEMORY_CONFIG)
    ),
)
mc = ttnn.create_sharded_memory_config((1, 1, 128, 128), ttnn.CoreGrid(x=4, y=1), ttnn.ShardStrategy.HEIGHT)
s = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
run("SHARD", lambda: str(ttnn.typecast(s, ttnn.float32).memory_config()))
run("SHARD-same", lambda: (lambda r: r.buffer_address() == s.buffer_address())(ttnn.typecast(s, ttnn.bfloat16)))
i = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
run("INT->SHARD", lambda: str(ttnn.typecast(i, ttnn.float32, memory_config=mc).memory_config().memory_layout))
o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 128, 128]), ttnn.float32, ttnn.TILE_LAYOUT, dev)
run(
    "OUT", lambda: (lambda r: r.buffer_address() == o.buffer_address())(ttnn.typecast(i, ttnn.float32, output_tensor=o))
)
run("3ARG", lambda: ttnn.typecast(i, ttnn.bfloat16, ttnn.float32).dtype)
run("3ARG-mismatch", lambda: ttnn.typecast(i, ttnn.float32, ttnn.int32).dtype)
x = ttnn.from_torch(torch.randn(1, 1, 40, 40).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
run("PAD", lambda: (lambda r: (r.shape, r.padded_shape))(ttnn.typecast(x, ttnn.bfloat8_b)))
xr = ttnn.from_torch(
    torch.randn(1, 1, 40, 40).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
)
run("RM->bf8b", lambda: (lambda r: (r.layout, r.dtype, r.shape, r.padded_shape))(ttnn.typecast(xr, ttnn.bfloat8_b)))
f = ttnn.from_torch(torch.randn(1, 1, 32, 32).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
run("SAMEBF", lambda: ttnn.typecast(f, ttnn.bfloat16).buffer_address() == f.buffer_address())
run(
    "SAMEBF-L1",
    lambda: ttnn.typecast(f, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG).buffer_address() == f.buffer_address(),
)
run("FP8", lambda: ttnn.typecast(f, ttnn.fp8_e4m3).dtype)
run("bfp4 RM", lambda: ttnn.typecast(xr, ttnn.bfloat4_b).layout)
run(
    "RM->L1",
    lambda: str(ttnn.typecast(xr, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG).memory_config().buffer_type),
)
print("P:", ttnn.split_work_to_cores.__doc__[:600] if ttnn.split_work_to_cores.__doc__ else None)
ttnn.close_device(dev)
