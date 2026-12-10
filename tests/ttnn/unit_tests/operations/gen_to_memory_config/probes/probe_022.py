import torch, ttnn
from ttnn.operations.gen_to_memory_config import gen_to_memory_config
dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
x = torch.randn(1, 32, 64, dtype=torch.float32)
t = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
mc = ttnn.L1_MEMORY_CONFIG
o = ttnn.to_torch(gen_to_memory_config(t, mc, dtype=ttnn.bfloat16)).float()
n = ttnn.to_torch(ttnn.to_memory_config(t, mc, dtype=ttnn.bfloat16)).float()
rne = x.to(torch.bfloat16).float()
trunc = (x.view(torch.int32) & ~0xFFFF).view(torch.float32)
print("ours==rne", torch.equal(o, rne), "ours==trunc", torch.equal(o, trunc))
print("nat==rne", torch.equal(n, rne), "nat==trunc", torch.equal(n, trunc), "mismatch count", (o != n).sum().item())
try:
    f = ttnn.from_torch(torch.randn(2,1,128,656), dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    print("fp8 made", f.buffer_page_size(), f.padded_shape)
    nd = ttnn.MemoryConfig(ttnn.BufferType.DRAM, ttnn.NdShardSpec(ttnn.Shape([1,1,128,656]), ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0,0), ttnn.CoreCoord(1,0))])))
    a = ttnn.to_memory_config(f, nd); print("native ok", a.buffer_page_size())
    try:
        print(ttnn.to_torch(a).shape)
    except Exception as e: print("native to_torch fails", str(e)[:200])
    b = gen_to_memory_config(f, nd); print("ours ok")
    ra = ttnn.to_torch(ttnn.to_memory_config(a, ttnn.DRAM_MEMORY_CONFIG))
except Exception as e:
    import traceback; traceback.print_exc()
ttnn.close_device(dev)
