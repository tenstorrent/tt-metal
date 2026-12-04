import torch, ttnn

dev = ttnn.open_device(device_id=0)


def show(tag, fn):
    try:
        y = fn()
        print(
            "P",
            tag,
            list(y.shape),
            list(y.padded_shape),
            y.memory_config().memory_layout,
            "same_buf",
            y.buffer_address() == x.buffer_address()
            if y.storage_type() == ttnn.StorageType.DEVICE and x.storage_type() == ttnn.StorageType.DEVICE
            else None,
        )
    except Exception as e:
        print("P", tag, "RAISE", type(e).__name__, str(e).splitlines()[0][:200])


x = ttnn.from_torch(torch.randn(1, 128, 1024).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("view shrink", lambda: ttnn.view(x, ttnn.Shape([1, 64, 1024])))
show("expview shrink", lambda: ttnn.experimental.view(x, [1, 64, 1024]))
x = ttnn.from_torch(torch.randn(16, 32, 1536).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("view relabel h", lambda: ttnn.view(x, ttnn.Shape([16, 1, 1536])))
show("expview relabel h", lambda: ttnn.experimental.view(x, [16, 1, 1536]))
x = ttnn.from_torch(torch.randn(96, 32).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
show("view relabel w", lambda: ttnn.view(x, ttnn.Shape([90, 16])))
show("expview relabel w", lambda: ttnn.experimental.view(x, [90, 16]))
x = ttnn.from_torch(torch.randn(1, 32, 4608).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("view rank6", lambda: ttnn.view(x, ttnn.Shape([1, 32, 16, 3, 96])))
x = ttnn.from_torch(torch.randn(0, 5).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("view zero", lambda: ttnn.view(x, ttnn.Shape([0, 0, 5])))
show("expview zero", lambda: ttnn.experimental.view(x, [0, 0, 5]))
x = ttnn.from_torch(torch.randn(0, 5).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
show("view zero rm", lambda: ttnn.view(x, ttnn.Shape([5, 0, 1])))
x = ttnn.from_torch(torch.randn(32, 64).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
show("host view", lambda: ttnn.view(x, ttnn.Shape([64, 32])))
show("host fromtorch", lambda: ttnn.from_torch(ttnn.to_torch(x).reshape(64, 32), dtype=x.dtype, layout=x.layout))
x = ttnn.from_torch(torch.randn(16, 1, 32).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
show("view tile h1", lambda: ttnn.view(x, ttnn.Shape([16, 1, 32])))
show(
    "alloc zero",
    lambda: ttnn.allocate_tensor_on_device(
        ttnn.Shape([0, 0, 5]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    ),
)
ttnn.close_device(dev)
