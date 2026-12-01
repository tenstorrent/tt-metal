import torch, ttnn
import ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor as pd
from ttnn.operations.gen_conv2d import gen_conv2d_impl, prepare_conv2d_weights

device = ttnn.open_device(device_id=0, l1_small_size=16384)
hit = []
real = pd._rowstream_plan
pd._rowstream_plan = lambda *a, **k: (lambda r: (hit.append(r is not None), r)[1])(real(*a, **k))
for shape, co, lay in [
    ((1, 64, 128, 128), 128, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 128, 128, 64), 64, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 128, 256, 256), 256, ttnn.ROW_MAJOR_LAYOUT),
    ((2, 64, 64, 128), 128, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 128, 256, 256), 256, ttnn.TILE_LAYOUT),
]:
    hit.clear()
    x = ttnn.from_torch(
        torch.randn(shape), ttnn.bfloat16, layout=lay, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kw = dict(
        input_shape=shape,
        kernel_size=3,
        padding=1,
        input_dtype=ttnn.bfloat16,
        input_layout=lay,
        input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        weight_dtype=ttnn.bfloat16,
        device=device,
    )
    w = prepare_conv2d_weights(torch.randn(co, shape[-1], 3, 3), **kw)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = True
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    o = gen_conv2d_impl(
        x, w, 3, out_channels=co, padding=1, output_layout=ttnn.ROW_MAJOR_LAYOUT, compute_kernel_config=cfg
    )
    print("REG", shape, lay, hit)
ttnn.close_device(device)
