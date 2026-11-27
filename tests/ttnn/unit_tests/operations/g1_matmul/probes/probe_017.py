import math, torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor, quantize

dev = ttnn.open_device(device_id=0)
for name, dt, fid, am, om in [
    ("w_pass", ttnn.bfloat8_b, ttnn.MathFidelity.LoFi, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    ("w_pass_bf16", ttnn.bfloat16, ttnn.MathFidelity.HiFi2, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
]:
    torch.manual_seed(42)
    A = torch.randn(1, 32, 128, 256)
    B = torch.randn(1, 1, 256, 1024) / math.sqrt(256)
    ta = create_ttnn_input_tensor(A, dev, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=am)
    tb = create_ttnn_input_tensor(B, dev, dtype=dt, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=False, math_approx_mode=True)
    got = ttnn.to_torch(g1_matmul(ta, tb, memory_config=om, compute_kernel_config=cfg)).float()
    exp = torch.matmul(quantize(A, dt).float(), quantize(B, dt).float())
    pcc = torch.corrcoef(torch.stack([got.flatten(), exp.flatten()]))[0, 1].item()
    rms = (got - exp).pow(2).mean().sqrt().item() / exp.std().item()
    print(f"RES {name}: pcc={pcc:.6f} rel_rms={rms:.4f}")
ttnn.close_device(dev)
