import torch, ttnn

dev = ttnn.open_device(device_id=0)
cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
m = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(cr, [32, 640], ttnn.ShardOrientation.ROW_MAJOR),
)
x = ttnn.from_torch(torch.randn(1, 16, 5120), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m)
nat = ttnn.reshape(x, [16, 1, 5120]).memory_config()
nd = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([512, 640]), cr))
t = ttnn.allocate_tensor_on_device(ttnn.Shape([16, 1, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, nd)
print("ALLOC2D", t.memory_config(), t.memory_config() == nat)
for shp in ([1, 512, 640], [16, 32, 640]):
    try:
        nd3 = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape(shp), cr))
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([16, 1, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, nd3)
        print("ALLOC", shp, t.memory_config(), t.memory_config() == nat)
    except Exception as e:
        print("ERR", shp, str(e)[:200])
j = '{"buffer_type":1,"created_with_nd_shard_spec":true,"memory_layout":3,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":7,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[512,640]}}'
try:
    fj = ttnn.MemoryConfig.from_json(j)
    print("FJ", fj, fj == nat)
    t = ttnn.allocate_tensor_on_device(ttnn.Shape([16, 1, 5120]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, fj)
    print("FJALLOC", t.memory_config() == nat)
except Exception as e:
    print("FJERR", str(e)[:300])
print("NAT", nat)
ttnn.close_device(dev)
