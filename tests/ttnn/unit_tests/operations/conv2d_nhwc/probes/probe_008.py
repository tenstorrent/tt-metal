import torch, ttnn
from ttnn.operations.conv2d_nhwc import conv2d_nhwc, prepare_conv2d_weights
from eval.golden_tests.conv2d_nhwc.helpers import pytorch_conv2d_nhwc

device = ttnn.open_device(device_id=0)


def stats(a, e):
    e = e.double().flatten()
    a = a.double().flatten()
    m = e.abs() > 0.1 * e.abs().mean()
    r = a[m] / e[m]
    return f"med={r.median().item():.4f} rel_rms={((a-e).pow(2).mean().sqrt()/e.std()).item():.5f}"


torch.manual_seed(0)
K = 1152
a = torch.randn(4096, K).bfloat16()
b = torch.randn(K, 256).bfloat16()
ref = a.double() @ b.double()
for fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4):
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fid, fp32_dest_acc_en=False, packer_l1_acc=False
    )
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    print("MM bf16dest", fid, stats(ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=cfg)).float(), ref))
x = torch.randn(1, 130, 256, 128).bfloat16()
w = torch.randn(256, 128, 3, 3).bfloat16()
ref = pytorch_conv2d_nhwc(x, w, padding=(0, 0, 1, 1), out_dtype=torch.float32)
tx = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
tw = prepare_conv2d_weights(
    w,
    input_shape=(1, 130, 256, 128),
    kernel_size=3,
    padding=(0, 0, 1, 1),
    input_dtype=ttnn.bfloat16,
    input_layout=ttnn.ROW_MAJOR_LAYOUT,
    input_memory_config=tx.memory_config(),
    weight_dtype=ttnn.bfloat16,
    device=device,
)
for fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4):
    c = ttnn.ComputeConfigDescriptor()
    c.math_fidelity = fid
    c.fp32_dest_acc_en = False
    c.math_approx_mode = False
    print(
        "CONV bf16dest",
        fid,
        stats(
            ttnn.to_torch(
                conv2d_nhwc(tx, tw, 3, out_channels=256, padding=(0, 0, 1, 1), compute_kernel_config=c)
            ).float(),
            ref,
        ),
    )
ttnn.close_device(device)
