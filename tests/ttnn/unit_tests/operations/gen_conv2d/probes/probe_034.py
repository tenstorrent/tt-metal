import torch, ttnn
from ttnn.operations.gen_conv2d import gen_conv2d as G
from ttnn.operations.gen_conv2d.gen_conv2d import _dispatch, prepare_conv2d_weights, prepare_conv2d_bias

device = ttnn.open_device(device_id=0, l1_small_size=16384)
c = ttnn.init_device_compute_kernel_config(device.arch())
print("cfg default", c.math_fidelity, c.math_approx_mode, c.fp32_dest_acc_en, c.packer_l1_acc)
torch.manual_seed(0)
for shape, cin, cout, k in [
    ((1, 8, 8, 64), 64, 64, 3),
    ((1, 40, 40, 120), 120, 120, 1),
    ((1, 20, 20, 672), 672, 112, 1),
]:
    x = torch.randn(shape)
    w = torch.randn(cout, cin, k, k)
    b = torch.randn(cout)
    ref = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w, b, padding=k // 2).permute(0, 2, 3, 1)
    xt = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kw = dict(
        input_shape=shape,
        kernel_size=k,
        padding=k // 2,
        input_dtype=ttnn.float32,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        weight_dtype=ttnn.float32,
        device=device,
    )
    wt = prepare_conv2d_weights(w, **kw)
    bt = prepare_conv2d_bias(b, **kw)
    for fp32 in (True, False):
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi4
        cfg.fp32_dest_acc_en = fp32
        cfg.math_approx_mode = True
        out = ttnn.to_torch(
            _dispatch(
                xt,
                wt,
                k,
                out_channels=cout,
                bias=bt,
                stride=1,
                padding=k // 2,
                dilation=1,
                groups=1,
                padding_mode="zeros",
                activation=None,
                output_dtype=ttnn.float32,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=None,
                compute_kernel_config=cfg,
            )
        ).float()
        d = out - ref
        pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
        print("pcc", shape, k, "fp32dest", fp32, pcc, (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item())
ttnn.close_device(device)
