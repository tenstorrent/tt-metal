# Large-mean precision decomposition (Refinement 20): fit each channel's output as x*a - b' over its 512 rows and
# compare the fitted a / b' with the exact fp64 statistics, separating statistics error from pass-2 arithmetic.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

device = ttnn.open_device(device_id=0)
BF16, TILE, RM, DRAM = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG


def tf32(t):
    b = t.float().contiguous().view(torch.int32)
    b = (b + 0x1000 + ((b >> 13) & 1) - 1) & ~0x1FFF  # RNE to 10 mantissa bits
    return b.view(torch.float32).double()


def trunc_tf32(t):
    b = t.float().contiguous().view(torch.int32) & ~0x1FFF
    return b.view(torch.float32).double()


try:
    for mean in (10.0, 100.0):
        torch.manual_seed(0)
        shape, G = (1, 1, 512, 768), 32
        x = (torch.randn(shape) + mean).to(torch.bfloat16)
        torch.manual_seed(1)
        gamma, beta = torch.randn(768).to(torch.bfloat16), torch.randn(768).to(torch.bfloat16)
        xd = x.double().reshape(512, 768)
        xg = xd.reshape(512, G, 768 // G)
        mu = xg.mean(dim=(0, 2))
        var = xg.var(dim=(0, 2), unbiased=False)
        rstd = 1 / torch.sqrt(var + 1e-5)
        mu_c = mu.repeat_interleave(768 // G)
        rstd_c = rstd.repeat_interleave(768 // G)
        a_true = rstd_c * gamma.double()
        b_true = mu_c * rstd_c * gamma.double() - beta.double()
        ref = xd * a_true - b_true
        tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
        tg = ttnn.from_torch(gamma.reshape(1, 1, 1, 768), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
        tb = ttnn.from_torch(beta.reshape(1, 1, 1, 768), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
        y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt_x, G, gamma=tg, beta=tb, eps=1e-5)).double().reshape(512, 768)
        rel = lambda o: ((o - ref).pow(2).mean().sqrt() / ref.std()).item()
        # per-channel fit
        A = torch.stack([xd, torch.ones_like(xd)], 2)  # 512 x 768 x 2
        sol = torch.linalg.lstsq(A.permute(1, 0, 2), y.T.unsqueeze(2)).solution.squeeze(2)  # 768 x 2
        a_fit, b_fit = sol[:, 0], -sol[:, 1]
        resid = y - (xd * a_fit - b_fit)
        print(f"mean={mean}: rel RMS device={rel(y):.5f}")
        print(
            f"  a_fit rel err rms={((a_fit - a_true) / a_true).pow(2).mean().sqrt().item():.3e}  b_fit abs err rms={(b_fit - b_true).pow(2).mean().sqrt().item():.3e}  fit resid rms={resid.pow(2).mean().sqrt().item():.3e}"
        )
        # emulations
        bf = lambda t: t.to(torch.bfloat16).double()
        for name, fa, fb in [
            ("exact a,b' + bf16 out", lambda t: t, lambda t: t),
            ("RNE tf32 a,b'", tf32, tf32),
            ("trunc tf32 a,b'", trunc_tf32, trunc_tf32),
        ]:
            o = bf(xd * fa(a_true) - fb(b_true))
            print(f"  emul {name}: rel RMS={rel(o):.5f}")
        o = bf(xd * a_fit - b_fit)
        print(f"  device a_fit,b_fit + exact arithmetic + bf16 out: rel RMS={rel(o):.5f}")
finally:
    ttnn.close_device(device)
