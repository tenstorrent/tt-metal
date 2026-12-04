import torch, ttnn

dev = ttnn.open_device(device_id=0)


def show(t, tag):
    b = t.buffer() if hasattr(t, "buffer") else None
    print(
        tag,
        tuple(t.shape),
        tuple(t.padded_shape),
        t.layout,
        t.dtype,
        "page",
        t.buffer_page_size() if hasattr(t, "buffer_page_size") else None,
        [a for a in dir(t) if "page" in a.lower() or "spec" in a.lower()],
    )


for shp in [(), (5,), (1444,), (3, 50, 1, 3, 768)]:
    for lay in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
        x = ttnn.from_torch(torch.randn(shp).bfloat16(), layout=lay, device=dev)
        show(x, "int")
mc = ttnn.create_sharded_memory_config(
    (32, 256), ttnn.CoreGrid(x=4, y=1), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=False
)
x = ttnn.from_torch(torch.randn(32, 256).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)
show(x, "wsh")
print(x.memory_config())
s = x.tensor_spec()
print([a for a in dir(s) if not a.startswith("_")])
print(
    [a for a in dir(ttnn) if "fp8" in a.lower() or "float8" in a.lower() or "int8" in a.lower() or "uint8" in a.lower()]
)
print(ttnn.tile_size(ttnn.float32), ttnn.tile_size(ttnn.uint8), ttnn.tile_size(ttnn.bfloat4_b))
ttnn.close_device(dev)
