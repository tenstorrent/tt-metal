import torch, ttnn
from ttnn.operations.g6_untilize import g6_untilize
from ttnn.operations.g6_untilize.g6_untilize_program_descriptor import l1_cb_budget, _plan

dev = ttnn.open_device(device_id=0)
x = torch.randn(4128, 512, dtype=torch.bfloat16)
t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
hs = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        [1032, 512],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("MV before", mv.block_table, "budget", l1_cb_budget(dev))
o = ttnn.allocate_tensor_on_device(t.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, hs)
print("B out addr", o.buffer_address(), "in addr", t.buffer_address())
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("MV after", mv.block_table, "budget", l1_cb_budget(dev))
p = _plan(t)
print("B plan", p["block_tile_cols"], p["buffer_depth"], p["num_cores"])
o.deallocate()
try:
    got = ttnn.to_torch(g6_untilize(t, memory_config=hs))
    print("OK" if torch.equal(got, x) else "BAD")
except Exception as e:
    print("ERR", str(e)[:400])
ttnn.close_device(dev)
