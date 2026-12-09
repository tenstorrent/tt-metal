import torch, ttnn

device = ttnn.open_device(device_id=0)


def crs(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


for shape, nd, g in [
    ([1, 1, 128, 64], [1, 1, 32, 64], crs(3, 0)),
    ([4, 32, 64], [2, 32, 64], crs(1, 0)),
    ([6, 32, 64], [3, 32, 32], crs(3, 0)),
]:
    mc = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(nd, g, orientation=ttnn.ShardOrientation.ROW_MAJOR))
    for layout in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        x = ttnn.from_torch(torch.randn(shape).bfloat16(), layout=layout, device=device)
        o = ttnn.allocate_tensor_on_device(x.shape, x.dtype, layout, device, mc)
        print("alloc", shape, layout, o.memory_config().memory_layout, o.memory_config().shard_spec, o.padded_shape)
        try:
            y = ttnn.interleaved_to_sharded(x, mc)
            print("  eq native:", y.memory_config() == o.memory_config(), y.padded_shape == o.padded_shape)
        except Exception as e:
            print("  native err")
# RM with output dtype
x = ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(crs(1, 0), (32, 64), ttnn.ShardOrientation.ROW_MAJOR),
)
for dt in [ttnn.float32, ttnn.bfloat8_b]:
    try:
        y = ttnn.interleaved_to_sharded(x, mc, dt)
        print("RM conv", dt, y.dtype, y.layout)
    except Exception as e:
        print("RM conv err", dt, str(e).splitlines()[0][:300])
# RM WS DRAM: compare allocate
x = ttnn.from_torch(torch.randn(1, 1, 64, 416).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.DRAM,
    ttnn.ShardSpec(crs(3, 0), (64, 128), ttnn.ShardOrientation.ROW_MAJOR),
)
o = ttnn.allocate_tensor_on_device(x.shape, x.dtype, x.layout, device, mc)
y = ttnn.interleaved_to_sharded(x, mc)
print(
    "RMWS alloc",
    o.padded_shape,
    y.padded_shape,
    o.memory_config() == y.memory_config(),
    len(ttnn.TensorAccessorArgs(o).get_compile_time_args()),
)
# zero width
try:
    z = ttnn.from_torch(torch.zeros(1, 1, 32, 0).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    print("zero", z.shape, z.padded_shape, z.memory_config().buffer_type)
except Exception as e:
    print("zero err", e)
ttnn.close_device(device)
