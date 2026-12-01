# Mechanism check (Refinement 20): large-mean rstd error vs the pilot shift k. Row 0 (the pilot rows) pinned to the
# population mean makes k ~ the group mean, so T2 = sum x (x - k) carries no k * S1' cancellation.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

device = ttnn.open_device(device_id=0)
BF16, TILE, DRAM = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
try:
    for mean in (100.0,):
        for case in ("random_k", "k_at_mean", "k_3std_off"):
            torch.manual_seed(0)
            G, Cg = 32, 24
            x = torch.randn(1, 1, 512, 768) + mean
            if case == "k_at_mean":
                x[..., 0, :] = mean
            elif case == "k_3std_off":
                x[..., 0, :] = mean + 3.0
            x = x.to(torch.bfloat16)
            xd = x.double().reshape(512, 768)
            xg = xd.reshape(512, G, Cg)
            mu = xg.mean(dim=(0, 2))
            rstd = 1 / torch.sqrt(xg.var(dim=(0, 2), unbiased=False) + 1e-5)
            tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
            y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt_x, G, eps=1e-5)).double().reshape(512, 768)
            ref = ((xg - mu[None, :, None]) * rstd[None, :, None]).reshape(512, 768)
            A = torch.stack([xd - mean, torch.ones_like(xd)], 2).permute(1, 0, 2)
            sol = torch.linalg.lstsq(A, y.T.unsqueeze(2)).solution.squeeze(2)
            s = sol[:, 0].reshape(G, Cg)
            rstd_eff = s.mean(1)
            relrms = ((y - ref).pow(2).mean().sqrt() / ref.std()).item()
            print(
                f"case {case}: rel RMS={relrms:.5f} rstd_eff rel err max={((rstd_eff - rstd) / rstd).abs().max().item():.3e} rms={((rstd_eff - rstd) / rstd).pow(2).mean().sqrt().item():.3e}"
            )
finally:
    ttnn.close_device(device)
