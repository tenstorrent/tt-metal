# R13 fp32 mean-1000 diagnosis: per-group output mean / std (no affine), and the TF32-truncated-input baseline.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

dev = ttnn.open_device(device_id=0)
F32, TILE, DRAM = ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
try:
    for mean in [100.0, 1000.0]:
        torch.manual_seed(0)
        x = torch.randn(1, 1, 512, 768) + mean
        xt = ttnn.from_torch(x, dtype=F32, layout=TILE, device=dev, memory_config=DRAM)
        y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(xt, 32, eps=1e-5)).float()
        yg = y.reshape(512, 32, 24)
        xg = x.reshape(512, 32, 24)
        m = yg.mean(dim=(0, 2))
        s = yg.std(dim=(0, 2))
        print(
            f"M mean {mean:g}: out group means min {m.min():.4f} max {m.max():.4f}; stds min {s.min():.4f} max {s.max():.4f}"
        )
        # TF32-truncated input reference: what x_tf32 would give
        xi = x.view(torch.int32) & ~0x1FFF
        xtf = xi.view(torch.float32)
        e_tf = (
            torch.nn.functional.group_norm(xtf.double().squeeze(1).permute(0, 2, 1), 32, eps=1e-5)
            .permute(0, 2, 1)
            .unsqueeze(1)
        )
        e = (
            torch.nn.functional.group_norm(x.double().squeeze(1).permute(0, 2, 1), 32, eps=1e-5)
            .permute(0, 2, 1)
            .unsqueeze(1)
        )
        r = lambda a: ((a.double() - e).pow(2).mean().sqrt() / e.std()).item()
        print(f"T mean {mean:g}: ours rel {r(y):.5f}; tf32-input exact GN rel {r(e_tf):.5f}")
        for gi in range(0, 32, 4):
            d = yg[:, gi, :].double() - e.reshape(512, 32, 24)[:, gi, :]
            print(
                f"G {gi}: out mean {m[gi]:.4f} std {s[gi]:.4f} err rms {d.pow(2).mean().sqrt():.4f} x group mean {xg[:, gi, :].mean():.4f}"
            )
finally:
    ttnn.close_device(dev)
