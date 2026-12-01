import torch, ttnn
from ttnn.operations.gen_conv2d import gen_conv2d

device = ttnn.open_device(device_id=0, l1_small_size=16384)
torch.manual_seed(0)
x = torch.randn(1, 16, 16, 32).bfloat16()
w = torch.randn(64, 32, 3, 3)
ref = torch.nn.functional.conv2d(x.float().permute(0, 3, 1, 2), w, padding=1).permute(0, 2, 3, 1)
for f in (ttnn.conv2d, gen_conv2d):
    for fp32 in (True, False):
        cc = ttnn.Conv2dConfig(activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SQRT), output_layout=ttnn.TILE_LAYOUT)
        comp = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32
        )
        xt = ttnn.from_torch(x, ttnn.bfloat16, device=device)
        o = f(
            input_tensor=xt,
            weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
            device=device,
            in_channels=32,
            out_channels=64,
            batch_size=1,
            input_height=16,
            input_width=16,
            kernel_size=(3, 3),
            padding=(1, 1),
            conv_config=cc,
            compute_config=comp,
        )
        g = ttnn.to_torch(o).float().reshape(1, 16, 16, 64)
        pos = ref > 0
        print(
            "R",
            f.__name__,
            fp32,
            "nan_on_pos",
            torch.isnan(g[pos]).sum().item(),
            "nan_on_neg",
            torch.isnan(g[~pos]).sum().item(),
            "neg vals",
            g[~pos][:5].tolist(),
            "pos ex",
            g[pos][:4].tolist(),
            torch.sqrt(ref[pos][:4]).tolist(),
        )
ttnn.close_device(device)
