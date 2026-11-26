import torch, ttnn

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)


def stats(a, e):
    e = e.double().flatten()
    a = a.double().flatten()
    m = e.abs() > 0.1 * e.abs().mean()
    r = a[m] / e[m]
    return f"med={r.median().item():.4f} rel_rms={((a-e).pow(2).mean().sqrt()/e.std()).item():.5f}"


for K in (576, 1152):
    a = torch.randn(1024, K)
    b = torch.randn(K, 128)
    ref = a.double() @ b.double()
    for fid in (ttnn.MathFidelity.HiFi4,):
        cfg = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        ta = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        tb = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=cfg)).float()
        print("MM K", K, fid, stats(out, ref))
ttnn.close_device(device)
