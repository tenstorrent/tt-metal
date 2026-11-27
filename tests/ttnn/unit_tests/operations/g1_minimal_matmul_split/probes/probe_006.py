import torch, ttnn, math
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split

dev = ttnn.open_device(device_id=0)


def met(g, e):
    g, e = g.float().flatten(), e.float().flatten()
    pcc = torch.corrcoef(torch.stack([g, e]))[0, 1].item()
    return pcc, ((g - e).pow(2).mean().sqrt() / e.std()).item()


cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
for a_s, b_s, ch, ad, bd in [
    ((1, 384, 1536), (1536, 3072), 3, ttnn.float32, ttnn.float32),
    ((1, 384, 1536), (1536, 3072), 3, ttnn.bfloat16, ttnn.float32),
    ((15, 15), (15, 288), 3, ttnn.float32, ttnn.float32),
    ((3, 64, 100), (100, 640), 5, ttnn.bfloat16, ttnn.bfloat16),
    ((1, 256, 1500), (1500, 3072), 3, ttnn.bfloat16, ttnn.float32),
    ((1, 1, 1024), (1024, 1088), 17, ttnn.float32, ttnn.float32),
]:
    torch.manual_seed(0)
    A = torch.randn(a_s)
    B = torch.randn(b_s) / math.sqrt(b_s[0])
    ta = ttnn.from_torch(A, dtype=ad, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(B, dtype=bd, layout=ttnn.TILE_LAYOUT, device=dev)
    c = lambda x, d: x.float() if d == ttnn.float32 else x.to(torch.bfloat16).float()
    y = c(A, ad) @ c(B, bd)
    outs = g1_minimal_matmul_split(ta, tb, chunks=ch, compute_kernel_config=cfg)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1)
    p, r = met(got, y)
    print(f"RES A{a_s} {ad} B{b_s} {bd}: PCC={p:.6f} relRMS={r:.5f}")
ttnn.close_device(dev)
