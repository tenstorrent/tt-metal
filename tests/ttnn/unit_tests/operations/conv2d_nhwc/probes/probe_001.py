import torch, ttnn
from ttnn.operations.conv2d_nhwc import conv2d_nhwc, prepare_conv2d_weights
from eval.golden_tests.conv2d_nhwc.helpers import pytorch_conv2d_nhwc

device = ttnn.open_device(device_id=0)
for shape, co in [((1, 514, 1024, 64), 128), ((1, 258, 512, 256), 256)]:
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    w = torch.randn(co, shape[-1], 3, 3).to(torch.bfloat16)
    ref = pytorch_conv2d_nhwc(x, w, padding=(0, 0, 1, 1)).float()
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tw = prepare_conv2d_weights(
        w,
        input_shape=shape,
        kernel_size=3,
        padding=(0, 0, 1, 1),
        input_dtype=ttnn.bfloat16,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=tx.memory_config(),
        weight_dtype=ttnn.bfloat16,
        device=device,
    )
    for it in range(3):
        y = ttnn.to_torch(conv2d_nhwc(tx, tw, 3, out_channels=co, padding=(0, 0, 1, 1))).float()
        bad = ~torch.isfinite(y) | ((y - ref).abs() > 1.0 + 0.05 * ref.abs())
        print("RUN", shape, it, "bad", int(bad.sum()), "inf", int((~torch.isfinite(y)).sum()))
        if bad.any():
            idx = bad.nonzero()[:12].tolist()
            print("INF idx", idx, [float(y[tuple(i)]) for i in idx[:6]], [float(ref[tuple(i)]) for i in idx[:6]])
            hs = bad.nonzero()[:, 1]
            ws = bad.nonzero()[:, 2]
            cs = bad.nonzero()[:, 3]
            print(
                "INF h range",
                int(hs.min()),
                int(hs.max()),
                "w",
                int(ws.min()),
                int(ws.max()),
                "c uniq",
                cs.unique()[:20].tolist(),
            )
ttnn.close_device(device)
