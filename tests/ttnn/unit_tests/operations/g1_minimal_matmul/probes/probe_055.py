import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
for m, k, n in [(512, 5120, 8704)]:
    at = torch.randn(1, m, k)
    bt = torch.randn(k, n) / k**0.5
    a = ttnn.from_torch(at, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(bt, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, m, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, extra = pd.plan([a], b, out, True, dev, math_fidelity=ttnn.MathFidelity.LoFi)
    print((m, k, n))
    print(" grid", grid)
    print(" blk", blk)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    o = ttnn.to_torch(
        g1_minimal_matmul(a, b, compute_kernel_config=cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    ).double()
    ref = ttnn.to_torch(a).double() @ ttnn.to_torch(b).double()
    pcc = torch.corrcoef(torch.stack([o.flatten(), ref.flatten()]))[0, 1].item()
    print(" pcc", pcc, "relrms", ((o - ref).pow(2).mean().sqrt() / ref.std()).item())
ttnn.close_device(dev)
