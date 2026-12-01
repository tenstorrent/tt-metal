# Large-mean statistics check (Refinement 20): no affine, so the output is (x - mean) * rstd per group. A decorrelated
# per-channel fit y = s * (x - x0) + c gives the effective rstd (s) and mean (x0 - c / s), compared with fp64.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

device = ttnn.open_device(device_id=0)
BF16, TILE, DRAM = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG


def tf32(t):
    b = t.float().contiguous().view(torch.int32)
    b = (b + 0x1000 + ((b >> 13) & 1) - 1) & ~0x1FFF
    return b.view(torch.float32).double()


try:
    for mean in (10.0, 100.0):
        torch.manual_seed(0)
        G, Cg = 32, 24
        x = (torch.randn(1, 1, 512, 768) + mean).to(torch.bfloat16)
        xd = x.double().reshape(512, 768)
        xg = xd.reshape(512, G, Cg)
        mu = xg.mean(dim=(0, 2))
        rstd = 1 / torch.sqrt(xg.var(dim=(0, 2), unbiased=False) + 1e-5)
        tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
        y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt_x, G, eps=1e-5)).double().reshape(512, 768)
        x0 = mean
        A = torch.stack([xd - x0, torch.ones_like(xd)], 2).permute(1, 0, 2)
        sol = torch.linalg.lstsq(A, y.T.unsqueeze(2)).solution.squeeze(2)
        s, c = sol[:, 0].reshape(G, Cg), sol[:, 1].reshape(G, Cg)
        rstd_eff = s.mean(1)
        mean_eff = (x0 - c / s).mean(1)
        print(
            f"mean={mean}: rstd_eff rel err max={((rstd_eff - rstd) / rstd).abs().max().item():.3e}  "
            f"mean_eff err (in std units) max={((mean_eff - mu) * rstd).abs().max().item():.3e} rms={((mean_eff - mu) * rstd).pow(2).mean().sqrt().item():.3e}"
        )
        print(
            f"  within-group spread of channel s: {(s.std(1) / s.mean(1)).max().item():.3e}; of channel mean_eff (std units): {((x0 - c / s).std(1) * rstd).max().item():.3e}"
        )
        mr = mu * rstd
        print(
            f"  expected from TF32 b'=mean*rstd alone: mean err (std units) rms={((tf32(mr) - mr)).pow(2).mean().sqrt().item():.3e} max={((tf32(mr) - mr)).abs().max().item():.3e}"
        )
finally:
    ttnn.close_device(device)
