# R13 fp32 diagnosis: per-group variance-estimate ratio vs the shift offset s = mean - k (k = bf16 of x[row 0, first channel]).
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

dev = ttnn.open_device(device_id=0)
F32, TILE, DRAM = ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
try:
    for mean in [100.0, 1000.0]:
        torch.manual_seed(0)
        x = torch.randn(1, 1, 512, 768) + mean
        xt = ttnn.from_torch(x, dtype=F32, layout=TILE, device=dev, memory_config=DRAM)
        y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(xt, 32, eps=1e-5)).double()
        xg = x.double().reshape(512, 32, 24)
        yg = y.reshape(512, 32, 24)
        xtf = (x.view(torch.int32) & ~0x1FFF).view(torch.float32).double().reshape(512, 32, 24)
        line = []
        for gi in range(32):
            # fitted scale: y ~ a*(x_tf32 - m)
            xc = xtf[:, gi, :] - xtf[:, gi, :].mean()
            a = (yg[:, gi, :] * xc).sum() / (xc * xc).sum()
            var_est = 1.0 / (a * a)
            k = torch.tensor([x[0, 0, 0, gi * 24].item()]).to(torch.bfloat16).double().item()
            kt = (
                (torch.tensor([x[0, 0, 0, gi * 24].item()]).view(torch.int32) & ~0xFFFF)
                .view(torch.float32)
                .double()
                .item()
            )
            s = xg[:, gi, :].mean().item() - k
            line.append(
                f"g{gi}:s={s:+.2f}(trunc {xg[:, gi, :].mean().item() - kt:+.2f}) v={var_est / xtf[:, gi, :].var().item():.3f}"
            )
        print(f"M mean {mean:g}")
        for i in range(0, 32, 4):
            print("G " + "  ".join(line[i : i + 4]))
finally:
    ttnn.close_device(dev)
