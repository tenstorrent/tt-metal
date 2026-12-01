import torch, ttnn, weakref

device = ttnn.open_device(device_id=0, l1_small_size=16384)
try:
    tin = ttnn.from_torch(torch.randn(1, 1, 64, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    tw = ttnn.from_torch(torch.randn(32, 32, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    base = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
    )
    for ov in [
        {"in_channels": 0},
        {"out_channels": 0},
        {"batch_size": 0},
        {"kernel_size": (0, 3)},
        {"stride": (1, 0)},
        {"groups": 0},
        {"dilation": (0, 1)},
        {"input_height": 0},
    ]:
        kw = dict(base)
        kw.update(ov)
        try:
            ttnn.conv2d(input_tensor=tin, weight_tensor=tw, **kw)
            print(ov, "NO ERROR")
        except Exception as e:
            msg = str(e).split("\n")
            print(ov, type(e).__name__, [m for m in msg if "must" in m or "TT_" in m][:3])
    for cc in [ttnn.Conv2dConfig(act_block_w_div=0), ttnn.Conv2dConfig(act_block_h_override=16)]:
        try:
            ttnn.conv2d(input_tensor=tin, weight_tensor=tw, conv_config=cc, **base)
            print("cc NO ERROR")
        except Exception as e:
            msg = str(e).split("\n")
            print("cc", type(e).__name__, [m for m in msg if "must" in m or "TT_" in m][:3])
    # weakref
    try:
        r = weakref.ref(tin)
        print("weakref ok", r() is tin)
    except Exception as e:
        print("weakref FAIL", e)
    print("on dev", ttnn.is_tensor_storage_on_device(tin), ttnn.is_tensor_storage_on_device(tw))
    print("tw", tw.layout, tw.dtype, tw.storage_type())
    # native default output form, 4-D host input
    x = torch.randn(2, 8, 8, 32)
    ti = ttnn.from_torch(x, ttnn.bfloat16)
    tb = ttnn.from_torch(torch.randn(1, 1, 1, 32), ttnn.bfloat16)
    out = ttnn.conv2d(
        input_tensor=ti,
        weight_tensor=tw,
        bias_tensor=tb,
        return_output_dim=True,
        return_weights_and_bias=True,
        **dict(base, batch_size=2),
    )
    o, hw, (w2, b2) = out
    print("out", list(o.shape), list(o.padded_shape), o.dtype, o.layout, o.memory_config(), hw)
    print(
        "w2",
        list(w2.shape),
        list(w2.padded_shape),
        w2.dtype,
        w2.layout,
        w2.memory_config().memory_layout,
        w2.memory_config().buffer_type,
    )
    print("b2", list(b2.shape), list(b2.padded_shape), b2.dtype, b2.layout)
    bp = b2.cpu().to_torch_with_padded_shape() if hasattr(b2.cpu(), "to_torch_with_padded_shape") else None
    print(
        "b2 padded rows nonzero:",
        None if bp is None else [(int(r), int((bp[0, 0, r] != 0).sum())) for r in range(bp.shape[2])][:4],
    )
    out2 = ttnn.conv2d(input_tensor=ti, weight_tensor=w2, bias_tensor=b2, **dict(base, batch_size=2))
    print("out2 type", type(out2))
    # dram input with C padded
    x = torch.randn(1, 8, 8, 48)
    ti = ttnn.from_torch(x, ttnn.bfloat16, device=device)
    try:
        o = ttnn.conv2d(input_tensor=ti, weight_tensor=tw, **base)
        print("C48 for in_channels 32 ok", list(o.shape))
    except Exception as e:
        print("C48 err", str(e).split("\n")[0][:300])
    x = torch.randn(1, 8, 8, 16)
    ti = ttnn.from_torch(x, ttnn.bfloat16, device=device)
    try:
        o = ttnn.conv2d(input_tensor=ti, weight_tensor=tw, **base)
        print("C16 for in_channels 32 ok", list(o.shape))
    except Exception as e:
        print("C16 err", str(e).split("\n")[0][:300])
    # dram input, rm output layout
    x = torch.randn(1, 8, 8, 32)
    ti = ttnn.from_torch(x, ttnn.bfloat16, device=device)
    o = ttnn.conv2d(
        input_tensor=ti, weight_tensor=tw, conv_config=ttnn.Conv2dConfig(output_layout=ttnn.ROW_MAJOR_LAYOUT), **base
    )
    print("rm out", list(o.shape), o.layout, o.memory_config())
    cfg = ttnn.init_device_compute_kernel_config(device.arch())
    print("cfg", type(cfg), cfg.math_fidelity, cfg.fp32_dest_acc_en, cfg.math_approx_mode, cfg.packer_l1_acc)
    a = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
    print(
        "act",
        a.op_type,
        a.op_type == ttnn.UnaryOpType.RELU,
        ttnn.Conv2dConfig().activation,
        ttnn.Conv2dConfig().output_layout,
        ttnn.Conv2dConfig().padding_mode,
        ttnn.Conv2dConfig().weights_dtype,
        ttnn.Conv2dConfig().shard_layout,
    )
finally:
    ttnn.close_device(device)
