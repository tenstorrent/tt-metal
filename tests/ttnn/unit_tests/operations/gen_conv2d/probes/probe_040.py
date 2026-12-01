import torch, ttnn
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd
from ttnn.operations.gen_conv2d import gen_conv2d

device = ttnn.open_device(device_id=0, l1_small_size=16384)


def run(N, H, W, Ci, Co, k, d, p, dt, lay, out_lay, bias=True, tag=""):
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci).bfloat16()
    w = torch.randn(Co, Ci, k, k)
    b = torch.randn(1, 1, 1, Co)
    ref = torch.nn.functional.conv2d(
        x.float().permute(0, 3, 1, 2), w, b.reshape(-1) if bias else None, padding=p, dilation=d
    ).permute(0, 2, 3, 1)
    xt = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, Ci), dt, layout=lay, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    cc = ttnn.Conv2dConfig(output_layout=out_lay)
    comp = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    o = gen_conv2d(
        input_tensor=xt,
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(b, ttnn.bfloat16) if bias else None,
        device=device,
        in_channels=Ci,
        out_channels=Co,
        batch_size=N,
        input_height=H,
        input_width=W,
        kernel_size=(k, k),
        padding=(p, p),
        dilation=(d, d),
        conv_config=cc,
        compute_config=comp,
        dtype=ttnn.bfloat16,
    )
    Ho, Wo = ref.shape[1], ref.shape[2]
    g = ttnn.to_torch(o).float().reshape(N, Ho, Wo, -1)[..., :Co]
    pcc = torch.corrcoef(torch.stack([g.flatten(), ref.flatten()]))[0, 1].item()
    print(
        "R",
        tag,
        (N, H, W, Ci, Co, k, d, p),
        "pcc",
        round(pcc, 5),
        "nan",
        torch.isnan(g).sum().item(),
        g.flatten()[:3].tolist(),
        ref.flatten()[:3].tolist(),
    )


pd.WEIGHT_MCAST = 0
run(1, 32, 64, 2048, 256, 3, 6, 6, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.TILE_LAYOUT, tag="nomcast")
pd.WEIGHT_MCAST = 1
run(1, 8, 16, 2048, 64, 3, 2, 2, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.TILE_LAYOUT, tag="small2048")
run(1, 8, 16, 1024, 64, 3, 2, 2, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.TILE_LAYOUT, tag="small1024")
run(1, 8, 16, 2048, 64, 3, 2, 2, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, tag="small2048rm")
ttnn.close_device(device)
