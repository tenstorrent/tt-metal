import torch, ttnn
dev = ttnn.open_device(device_id=0)
def info(name, t):
    try: ps = t.buffer_aligned_page_size()
    except Exception as e: ps = repr(e)[:60]
    print(name, tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, "page", ps, "addr", t.buffer_address(), str(t.memory_config())[:230])
def mc(layout, grid, shape, orient=ttnn.ShardOrientation.ROW_MAJOR, buf=ttnn.BufferType.L1):
    g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*grid[0]), ttnn.CoreCoord(*grid[1]))])
    return ttnn.MemoryConfig(layout, buf, ttnn.ShardSpec(g, shape, orient))
x = torch.randn(1,1,64,100).bfloat16()
t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
info("rm_int", t)
for name, m in [("ws", mc(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ((0,0),(1,0)), (64,64))),
                ("hs", mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ((0,0),(1,0)), (32,100))),
                ("bs", mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ((0,0),(1,1)), (32,64))),
                ("bs_col", mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ((0,0),(1,1)), (32,64), ttnn.ShardOrientation.COL_MAJOR)),
                ("hs_odd", mc(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ((0,0),(2,0)), (24,100))),
                ]:
    try:
        o = ttnn.to_memory_config(t, m); info(name, o)
        assert torch.equal(ttnn.to_torch(o), x)
        b = ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG); info(name+"->dram", b)
    except Exception as e: print(name, "ERR", str(e)[:200])
# nd sharded
try:
    nd = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1,1,32,64]), ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0,0), ttnn.CoreCoord(3,0))])))
    o = ttnn.to_memory_config(t, nd); info("nd_rm", o)
    tt = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev)
    o = ttnn.to_memory_config(tt, nd); info("nd_tile", o)
except Exception as e: print("nd ERR", str(e)[:300])
# dtype conversion
tt = ttnn.from_torch(torch.randn(1,32,64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=dev)
info("in", tt)
o = ttnn.to_memory_config(tt, tt.memory_config(), dtype=ttnn.float32); info("bf16->f32 same mc", o)
o = ttnn.to_memory_config(tt, tt.memory_config(), dtype=ttnn.bfloat16); info("same", o)
o = ttnn.to_memory_config(tt, ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat8_b); info("bf16->bf8 l1", o)
# output tensor
out = ttnn.allocate_tensor_on_device(tt.shape, tt.dtype, tt.layout, dev, ttnn.L1_MEMORY_CONFIG)
info("prealloc", out)
o = ttnn.to_memory_config(tt, ttnn.L1_MEMORY_CONFIG, output_tensor=out); info("w/ out", o)
pass
# rm non-aligned uint8
u = ttnn.from_torch(torch.randint(0,200,(1,1,5,7),dtype=torch.uint8), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
info("u8", u)
o = ttnn.to_memory_config(u, ttnn.L1_MEMORY_CONFIG); info("u8 l1", o)
ttnn.close_device(dev)
