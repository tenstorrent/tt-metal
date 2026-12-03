import torch, ttnn

dev = ttnn.open_device(device_id=0)


def tr(f, *a):
    try:
        return f(*a)
    except Exception as e:
        return "ERR " + str(e).splitlines()[0][:200]


x = ttnn.from_torch(torch.ones(1, 1, 1, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
y = tr(ttnn.expand, x, [1, 256, 256])
print("P rankdec", y if isinstance(y, str) else y.shape)
y = tr(ttnn.expand, x, [1, 1, 0, 256])
print("P zero", y if isinstance(y, str) else (y.shape, y.padded_shape))
xl = ttnn.from_torch(
    torch.ones(1, 1, 1, 256, dtype=torch.bfloat16),
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
y = ttnn.expand(xl, [1, 1, 256, 256])
print("P l1", y.memory_config())
y = ttnn.expand(xl, [1, 1, 256, 256], memory_config=ttnn.DRAM_MEMORY_CONFIG)
print("P l1->dram kw", y.memory_config())
for shp in ([3, 0, 1], [2, 3, 0], [0, 32, 32]):
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        z = tr(ttnn.allocate_tensor_on_device, ttnn.Shape(shp), ttnn.float32, lay, dev, ttnn.DRAM_MEMORY_CONFIG)
        print("P alloc", shp, lay, z if isinstance(z, str) else (z.shape, z.padded_shape))
x3 = ttnn.from_torch(torch.ones(3, 1), layout=ttnn.TILE_LAYOUT, device=dev)
v = tr(ttnn.view, x3, ttnn.Shape([1, 1, 3, 1]))
print("P view", v if isinstance(v, str) else (v.shape, v.padded_shape, v.buffer_address() == x3.buffer_address()))
y = ttnn.expand(x3, [1, 1, 3, 1])
print("P native", y.shape, y.padded_shape, y.tensor_topology() if hasattr(y, "tensor_topology") else "")
x3 = ttnn.from_torch(torch.ones(3, 1), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
v = tr(ttnn.view, x3, ttnn.Shape([1, 1, 3, 1]))
print("P viewrm", v if isinstance(v, str) else (v.shape, v.padded_shape, v.buffer_address() == x3.buffer_address()))
for dt in (ttnn.uint16, ttnn.uint32, ttnn.bfloat8_b, ttnn.uint8):
    try:
        xx = ttnn.from_torch(
            torch.ones(1, 32, dtype=torch.int32 if dt != ttnn.bfloat8_b else torch.float32),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
        )
        y = tr(ttnn.expand, xx, [64, 32])
        print("P dt", dt, y if isinstance(y, str) else y.dtype)
    except Exception as e:
        print("P dtfail", dt, str(e)[:100])
import inspect

print("P sig", ttnn.expand.__doc__[:600] if ttnn.expand.__doc__ else None)
ttnn.close_device(dev)
