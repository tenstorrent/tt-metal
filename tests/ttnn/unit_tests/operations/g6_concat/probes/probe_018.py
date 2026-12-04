import torch, ttnn
from ttnn.operations.g6_concat import g6_concat

dev = ttnn.open_device(device_id=0)
cg = ttnn.CoreGrid(x=8, y=1)
for G in (1, 2, 4):
    ins = []
    for s in ((1, 1, 256, 64), (1, 1, 256, 128)):
        mc = ttnn.create_sharded_memory_config(s, cg, ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR)
        ins.append(
            ttnn.from_torch(torch.rand(s), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        )
    omc = ttnn.create_sharded_memory_config((1, 1, 256, 192), cg, ttnn.ShardStrategy.HEIGHT)
    a = ttnn.concat(ins, 3, memory_config=omc, groups=G)
    b = g6_concat(ins, 3, memory_config=omc, groups=G)
    print(
        "P:",
        G,
        a.dtype,
        b.dtype,
        a.memory_config() == b.memory_config(),
        torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)),
    )
