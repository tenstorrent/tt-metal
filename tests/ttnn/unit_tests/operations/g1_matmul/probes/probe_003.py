import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul

dev = ttnn.open_device(device_id=0)


def run(name, M, K, N, a_mc, out_mc, a_lead=(1, 1)):
    torch.manual_seed(0)
    A = torch.randn(*a_lead, M, K).bfloat16()
    B = (torch.randn(K, N) / K**0.5).bfloat16()
    ta = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=a_mc)
    tb = ttnn.from_torch(B, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    o = g1_matmul(ta, tb, memory_config=out_mc)
    ref = A.float() @ B.float()
    got = ttnn.to_torch(o).float()
    pcc = torch.corrcoef(torch.stack([ref.flatten(), got.flatten()]))[0, 1].item()
    rr = ((got - ref).pow(2).mean().sqrt() / ref.std()).item()
    print(f"RES {name}: pcc={pcc:.6f} relrms={rr:.4f} out={o.memory_config().memory_layout}")


hs = ttnn.create_sharded_memory_config(
    (2048, 256), core_grid=ttnn.CoreGrid(y=8, x=8), strategy=ttnn.ShardStrategy.HEIGHT
)
run("HS->DRAM", 2048, 256, 512, hs, None)
bs = ttnn.create_sharded_memory_config(
    (2048, 256), core_grid=ttnn.CoreGrid(y=8, x=8), strategy=ttnn.ShardStrategy.BLOCK
)
run("BS->L1", 2048, 256, 512, bs, ttnn.L1_MEMORY_CONFIG)
bsc = ttnn.create_sharded_memory_config(
    (512, 512),
    core_grid=ttnn.CoreGrid(y=8, x=8),
    strategy=ttnn.ShardStrategy.BLOCK,
    orientation=ttnn.ShardOrientation.COL_MAJOR,
)
run(
    "BS_COLMAJOR->BS", 512, 512, 1024, bsc, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
)
run("BS_COLMAJOR->L1", 512, 512, 1024, bsc, ttnn.L1_MEMORY_CONFIG)
run(
    "I->BS",
    512,
    256,
    1024,
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1),
)
run("I->HS", 512, 256, 1024, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
ws = ttnn.create_sharded_memory_config((64, 1024), core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.WIDTH)
run("WS->DRAM", 64, 1024, 512, ws, None)
ttnn.close_device(dev)
