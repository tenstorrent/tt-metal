import torch, ttnn

device = ttnn.open_device(device_id=0, l1_small_size=16384)
torch.manual_seed(0)


def run(dt, wdt, cfg):
    x = torch.randn(1, 8, 8, 64)
    w = torch.randn(64, 64, 3, 3)
    xt = ttnn.from_torch(x, dtype=dt, device=device)
    wt = ttnn.from_torch(w, dtype=wdt)
    o = ttnn.conv2d(
        input_tensor=xt,
        weight_tensor=wt,
        in_channels=64,
        out_channels=64,
        device=device,
        kernel_size=(3, 3),
        padding=(1, 1),
        batch_size=1,
        input_height=8,
        input_width=8,
        compute_config=cfg,
    )
    return ttnn.to_torch(o).float()


for dt, wdt in [
    (ttnn.float32, ttnn.float32),
    (ttnn.float32, ttnn.bfloat16),
    (ttnn.bfloat16, ttnn.float32),
    (ttnn.bfloat16, ttnn.bfloat16),
]:
    auto = run(dt, wdt, None)
    res = {}
    for f in (ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4):
        for fp32 in (False, True):
            for ap in (False, True):
                c = ttnn.init_device_compute_kernel_config(
                    device.arch(), math_fidelity=f, math_approx_mode=ap, fp32_dest_acc_en=fp32, packer_l1_acc=False
                )
                if torch.equal(auto, run(dt, wdt, c)):
                    res.setdefault("eq", []).append((str(f), fp32, ap))
    print("res", dt, wdt, res)
ttnn.close_device(device)
