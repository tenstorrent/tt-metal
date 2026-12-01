import torch, ttnn, traceback
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd
from ttnn.operations.gen_conv2d import gen_conv2d

device = ttnn.open_device(device_id=0, l1_small_size=16384)


def run(N, H, W, Ci, Co, k, d, p, dt, lay, out_lay, bias=True, tag="", out_dt=ttnn.bfloat16):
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
        dtype=out_dt,
    )
    Ho, Wo = ref.shape[1], ref.shape[2]
    g = ttnn.to_torch(o).float().reshape(N, Ho, Wo, -1)[..., :Co]
    pcc = torch.corrcoef(torch.stack([g.flatten(), ref.flatten()]))[0, 1].item()
    bad = ((g - ref).abs() > 0.05 * ref.abs().max()).reshape(-1, Co).any(1).reshape(N, Ho, Wo)
    print(
        "R",
        tag,
        (N, H, W, Ci, Co, k, d, p),
        "pcc",
        round(pcc, 5),
        "badpx",
        bad.sum().item(),
        "of",
        bad.numel(),
        flush=True,
    )


real = pd._narrow_widths
for widths in ([1], [5]):
    pd._narrow_widths = lambda g, t, w=widths: [x for x in real(g, t) if x <= w[0]][:1] or real(g, t)[-1:]
    for args in [
        dict(N=1, H=16, W=32, dt=ttnn.bfloat16, out_dt=ttnn.bfloat16),
        dict(N=2, H=16, W=20, dt=ttnn.bfloat8_b, out_dt=ttnn.bfloat8_b),
        dict(N=1, H=16, W=32, dt=ttnn.bfloat16, out_dt=ttnn.float32),
    ]:
        try:
            run(
                args["N"],
                args["H"],
                args["W"],
                64,
                64,
                3,
                2,
                2,
                args["dt"],
                ttnn.TILE_LAYOUT,
                ttnn.TILE_LAYOUT,
                tag=f"bw{widths} {args}",
                out_dt=args["out_dt"],
            )
        except Exception as e:
            print("EXC", widths, args, str(e).splitlines()[0][:200], flush=True)
ttnn.close_device(device)
