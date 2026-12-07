import torch, ttnn
from ttnn.operations.g6_split import g6_split

dev = ttnn.open_device(device_id=0)
x = torch.arange(2 * 2 * 5 * 3 * 8).reshape(2, 2, 5, 3, 8).bfloat16()
xt = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
outs = g6_split(xt, 2, 2)
ref = torch.split(x, 2, 2)
for o, r in zip(outs, ref):
    got = ttnn.to_torch(o)
    print("R", list(o.shape), torch.equal(got, r), o.buffer_page_size(), o.buffer_aligned_page_size())
    print("R got", got.flatten()[:48].tolist())
    print("R ref", r.flatten()[:48].tolist())
x = torch.arange(32 * 64).reshape(32, 64).bfloat16()
xt = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
outs = g6_split(xt, 8, 0)
print("R dram rm 32x64", [torch.equal(ttnn.to_torch(o), r) for o, r in zip(outs, torch.split(x, 8, 0))])
ttnn.close_device(dev)
