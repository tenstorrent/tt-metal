import sys, torch, ttnn
from ttnn.operations.gen_conv2d import gen_conv2d

m = sys.modules["ttnn.operations.gen_conv2d.gen_conv2d"]
device = ttnn.open_device(device_id=0, l1_small_size=16384)
try:
    Co, Ci, k = 64, 32, 3
    w = torch.randn(Co, Ci, k, k)
    cc = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16)
    comp = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    common = dict(
        input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        in_channels=Ci,
        out_channels=Co,
        batch_size=1,
        input_height=16,
        input_width=16,
        kernel_size=(k, k),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        input_dtype=ttnn.bfloat16,
        output_dtype=None,
        conv_config=cc,
        compute_config=comp,
    )
    pw = ttnn.prepare_conv_weights(
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16), weights_format="OIHW", has_bias=False, **common
    )
    call = dict(
        in_channels=Ci,
        out_channels=Co,
        conv_config=cc,
        has_bias=False,
        prepare_kwargs={k2: v for k2, v in common.items() if k2 != "conv_config"},
        key="x",
    )
    call["prepare_kwargs"]["conv_config"] = cc
    shape, pos, src = m._native_layout("weight", call, (Co, Ci, k, k))
    print("S", shape, len(pos), int(src.min()), int(src.max()), len(set(src.tolist())))
    vals = ttnn.to_torch(pw).float().reshape(-1)
    rec = torch.zeros(Co * Ci * k * k)
    rec[src] = vals[pos]
    rec = rec.reshape(Co, Ci, k, k)
    wb = w.to(torch.bfloat16).float()
    print("D maxdiff", float((rec - wb).abs().max()))
    bad = (rec - wb).abs() > 1e-3
    print("D bad count", int(bad.sum()), bad.nonzero()[:10].tolist())
finally:
    ttnn.close_device(device)
