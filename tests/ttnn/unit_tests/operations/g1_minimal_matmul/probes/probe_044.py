import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for m, k, n, wdt, fid in [
    (4096, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
    (1024, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
    (2048, 1536, 5120, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
    (2048, 3072, 128, ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    (384, 4096, 1024, ttnn.bfloat16, ttnn.MathFidelity.HiFi4),
]:
    a = torch.randn(1, m, k)
    b = torch.randn(k, n) / k**0.5
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(b, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)
    for it in range(2):
        o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg)).float()
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    pcc = torch.corrcoef(torch.stack([o.flatten(), ref.flatten()]))[0, 1].item()
    rr = ((o - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print("R4", m, k, n, "pcc", pcc, "rrms", rr, "maxerr", (o - ref).abs().max().item())
ttnn.close_device(dev)
