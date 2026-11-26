import torch, ttnn
from ttnn.operations.conv2d_nhwc import conv2d_nhwc, prepare_conv2d_weights, prepare_conv2d_bias
from eval.golden_tests.conv2d_nhwc.helpers import create_ttnn_input_tensor, pytorch_conv2d_nhwc

ML = ttnn.TensorMemoryLayout
dev = ttnn.open_device(device_id=0)
cases = [
    (
        "conv028_block",
        ML.BLOCK_SHARDED,
        (1, 128, 128, 384),
        384,
        (3, 3),
        (1, 1, 1, 1),
        (1, 1),
        1,
        True,
        ttnn.bfloat16,
        ttnn.float32,
    ),
    (
        "conv042_width_bf16w",
        ML.WIDTH_SHARDED,
        (1, 120, 120, 48),
        56,
        (3, 3),
        (0, 0, 0, 0),
        (4, 4),
        1,
        False,
        ttnn.bfloat16,
        ttnn.bfloat16,
    ),
    (
        "halo_3x3_block_fp32",
        ML.BLOCK_SHARDED,
        (1, 16, 32, 64),
        64,
        (3, 3),
        (1, 1, 1, 1),
        (1, 1),
        1,
        True,
        ttnn.float32,
        ttnn.float32,
    ),
    (
        "depthwise_width_bf16",
        ML.WIDTH_SHARDED,
        (1, 10, 10, 64),
        64,
        (3, 3),
        (1, 1, 1, 1),
        (1, 1),
        64,
        False,
        ttnn.bfloat16,
        ttnn.bfloat16,
    ),
]
tdt = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
for name, ml, shp, co, k, pad, dil, g, wb, dt, odt in cases:
    torch.manual_seed(0)
    x = torch.randn(shp).to(tdt[dt])
    w = torch.randn(co, shp[3] // g, *k).to(tdt[dt])
    b = torch.randn(co).to(tdt[dt]) if wb else None
    ref = pytorch_conv2d_nhwc(x, w, bias=b, padding=pad, dilation=dil, groups=g, out_dtype=torch.float32)
    xi = create_ttnn_input_tensor(x, dev, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, memory_layout=ml)
    prep = dict(
        input_shape=shp,
        kernel_size=k,
        padding=pad,
        dilation=dil,
        groups=g,
        input_dtype=dt,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=xi.memory_config(),
        weight_dtype=dt,
        device=dev,
    )
    wt = prepare_conv2d_weights(w, **prep)
    bt = prepare_conv2d_bias(b, **prep) if wb else None
    y = ttnn.to_torch(
        conv2d_nhwc(xi, wt, k, out_channels=co, bias=bt, padding=pad, dilation=dil, groups=g, output_dtype=odt)
    ).float()
    pcc = torch.corrcoef(torch.stack([y.flatten(), ref.flatten()]))[0, 1].item()
    rms = ((y - ref).pow(2).mean().sqrt() / ref.std()).item()
    print(f"ACC {name}: PCC={pcc:.6f} relRMS={rms:.5f}")
ttnn.close_device(dev)
