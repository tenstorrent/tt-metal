import torch, ttnn

dev = ttnn.open_device(device_id=0)
spec = ttnn.TensorSpec(
    ttnn.Shape([2, 1, 32, 40]), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.Tile((16, 32))
)
for name, fn in (
    ("spec_dev", lambda: ttnn.allocate_tensor_on_device(spec, dev)),
    ("core", lambda: ttnn._ttnn.operations.core.allocate_tensor_on_device(spec, dev)),
):
    try:
        t = fn()
        print(
            "R",
            name,
            list(t.shape),
            list(t.padded_shape),
            t.tile.tile_shape,
            t.buffer_num_pages(),
            t.buffer_page_size(),
        )
    except Exception as e:
        print("R", name, "ERR", str(e)[:300])
x = ttnn.from_torch(
    torch.rand(2, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev, tile=ttnn.Tile((16, 32))
)
print("R x", list(x.padded_shape), x.buffer_num_pages(), x.buffer_page_size(), x.tile.tile_shape)
y = ttnn.reshape(x, (2, 1, 32, 40), padded_shape=(2, 1, 32, 64))
print("R native", list(y.shape), list(y.padded_shape), y.tile.tile_shape)
ttnn.close_device(dev)
