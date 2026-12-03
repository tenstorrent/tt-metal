import torch, ttnn
from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved as g6

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
t = torch.randn([1, 1, 64, 64])
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        (32, 64),
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
x = ttnn.from_torch(t, device=dev, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, memory_config=mc)
ref = ttnn.to_torch(ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16)).view(torch.int16)
out = ttnn.to_torch(g6(x, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16)).view(torch.int16)
rne = t.bfloat16().view(torch.int16)
trunc = (t.view(torch.int32) >> 16).to(torch.int16)
print("ref==rne", (ref == rne).float().mean().item(), "ref==trunc", (ref == trunc).float().mean().item())
print("out==rne", (out == rne).float().mean().item(), "out==trunc", (out == trunc).float().mean().item())
d = (ref != out).nonzero()[:5]
for idx in d.tolist():
    i = tuple(idx)
    print(hex(t.view(torch.int32)[i].item() & 0xFFFFFFFF), hex(ref[i].item() & 0xFFFF), hex(out[i].item() & 0xFFFF))
ttnn.close_device(dev)
