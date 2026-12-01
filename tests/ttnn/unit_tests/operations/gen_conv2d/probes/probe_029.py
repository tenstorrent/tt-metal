import torch, ttnn

device = ttnn.open_device(device_id=0, l1_small_size=16384)
try:
    Co, Ci, k = 64, 32, 3
    total = Co * Ci * k * k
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
    res = {}
    for wd in [ttnn.float32, ttnn.bfloat16]:
        cc.weights_dtype = wd
        digs = []
        for d in range(3 if wd == ttnn.bfloat16 else 1):
            code = (torch.arange(total) // (256**d)) % 256 + 1 if wd == ttnn.bfloat16 else torch.arange(total) + 1
            pw = ttnn.prepare_conv_weights(
                weight_tensor=ttnn.from_torch(code.float().reshape(Co, Ci, k, k), ttnn.float32),
                weights_format="OIHW",
                has_bias=True,
                **common,
            )
            digs.append(ttnn.to_torch(pw).float())
            print("S", wd, list(pw.shape), list(pw.padded_shape), pw.dtype)
        if wd == ttnn.bfloat16:
            v = sum(((dd.long() - 1).clamp(min=0)) * 256**i for i, dd in enumerate(digs)) + (digs[0] != 0).long()
        else:
            v = digs[0].long()
        res[wd] = v
    a, b = res[ttnn.float32], res[ttnn.bfloat16]
    print("L same shape", a.shape == b.shape)
    if a.shape == b.shape:
        print("L equal", torch.equal(a, b), int((a != b).sum()))
    # decode first rows
    for name, v in res.items():
        v2 = v.reshape(-1, v.shape[-1])
        rows = []
        for r in range(0, v2.shape[0], 8):
            x = int(v2[r, 0]) - 1
            rows.append(None if x < 0 else (x // (Ci * k * k), (x // (k * k)) % Ci, (x // k) % k, x % k))
        print("D", name, rows[:40])
finally:
    ttnn.close_device(device)
