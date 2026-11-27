import math, torch, ttnn
from eval.metrics import compute_metrics_torch
from eval.golden_tests.g1_matmul.helpers import quantize
from ttnn.operations.g1_matmul import g1_matmul

dev = ttnn.open_device(device_id=0)
torch.manual_seed(42)
for name, c, omc in (
    ("h_pass", 32, ttnn.DRAM_MEMORY_CONFIG),
    ("h_pass_l1_out", 32, ttnn.L1_MEMORY_CONFIG),
    ("h_pass_19ch", 19, ttnn.DRAM_MEMORY_CONFIG),
):
    A = torch.randn(1, c, 512, 128)
    B = torch.randn(1, c, 128, 1024) / math.sqrt(128)
    ta = ttnn.from_torch(A, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(
        B,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG if c == 32 else ttnn.DRAM_MEMORY_CONFIG,
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=True
    )
    out = ttnn.to_torch(g1_matmul(ta, tb, memory_config=omc, compute_kernel_config=cfg)).float()
    ref = quantize(A, ttnn.bfloat8_b) @ quantize(B, ttnn.bfloat8_b)
    m = compute_metrics_torch(out, ref, readback_dtype=ttnn.bfloat8_b)
    print(f"PREC {name}: pcc={m.pcc:.6f} rel_rms={m.rms:.4f}")
ttnn.close_device(dev)
