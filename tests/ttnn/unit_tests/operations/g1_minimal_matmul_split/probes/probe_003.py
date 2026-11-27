import torch, ttnn

dev = ttnn.open_device(device_id=0)
for K in (256, 1536):
    torch.manual_seed(0)
    a = torch.randn(1, 256, K)
    b = torch.randn(K, 3072) / K**0.5
    ref = a.to(torch.bfloat16).float() @ b.to(torch.bfloat16).float()
    at = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    bt = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False, packer_l1_acc=True
    )
    got = ttnn.to_torch(ttnn.matmul(at, bt, compute_kernel_config=cfg)).float()
    m = ref.abs() > 0.1 * ref.std()
    r = (got[m] / ref[m]).double()
    e = ((got - ref) * ref.sign())[m]
    print(
        "R stock ttnn.matmul K",
        K,
        "med %.5f p5 %.4f p95 %.4f"
        % tuple(torch.quantile(r[: 1 << 20], torch.tensor([0.5, 0.05, 0.95]).double()).tolist()),
        "signed %.5f rms %.5f" % (e.mean().item(), ((got - ref).pow(2).mean().sqrt() / ref.std()).item()),
    )
ttnn.close_device(dev)
