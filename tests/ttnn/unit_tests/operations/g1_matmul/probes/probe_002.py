import math, torch, ttnn
from eval.golden_tests.g1_matmul.helpers import (
    activation_memory_config,
    output_memory_config,
    create_ttnn_input_tensor,
    quantize,
)
from ttnn.operations.g1_matmul import g1_matmul

device = ttnn.open_device(device_id=0)
for (a_s, b_s), dt, wdt, acc in [
    (((1, 1, 64, 1024), (1024, 512)), ttnn.bfloat16, ttnn.bfloat16, True),
    (((1, 1, 2048, 256), (256, 512)), ttnn.bfloat16, ttnn.bfloat16, True),
    (((3, 16, 128, 64), (3, 16, 64, 64)), ttnn.bfloat16, ttnn.bfloat16, True),
    (((1, 384, 1536), (1536, 1024)), ttnn.bfloat8_b, ttnn.bfloat8_b, False),
]:
    torch.manual_seed(42)
    A = torch.randn(a_s)
    B = torch.randn(b_s) / math.sqrt(a_s[-1])
    amc = activation_memory_config("width_sharded", list(a_s), dt, device, {})
    ta = create_ttnn_input_tensor(A, device, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=amc)
    tb = create_ttnn_input_tensor(B, device, dtype=wdt, layout=ttnn.TILE_LAYOUT)
    exp = torch.matmul(quantize(A, dt), quantize(B, wdt))
    out = g1_matmul(
        ta,
        tb,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=acc),
    )
    got = ttnn.to_torch(out).float()
    pcc = torch.corrcoef(torch.stack([got.flatten(), exp.flatten()]))[0, 1].item()
    rms = ((got - exp).pow(2).mean().sqrt() / exp.pow(2).mean().sqrt()).item()
    print(f"R4W {a_s}x{b_s} {dt} pcc={pcc:.6f} relrms={rms:.4f}")
ttnn.close_device(device)
