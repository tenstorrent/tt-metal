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
print("NAT", nat, flush=True)
for j in [
    '{"buffer_type":1,"created_with_nd_shard_spec":true,"memory_layout":3,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":7,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[512,640]}}',
    '{"buffer_type":1,"created_with_nd_shard_spec":true,"memory_layout":3,"per_core_allocation":false,"shard_spec":{"grid":[{"end":{"x":7,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shape":[512,640]},"nd_shard_spec":{"grid":[{"end":{"x":7,"y":0},"start":{"x":0,"y":0}}],"orientation":0,"shard_distribution_strategy":0,"shard_shape":[512,640]}}',
]:
    try:
        fj = ttnn.MemoryConfig.from_json(j)
        print("FJ", fj, fj == nat, flush=True)
    except BaseException as e:
        print("FJERR", str(e)[:300], flush=True)
ttnn.close_device(dev)
