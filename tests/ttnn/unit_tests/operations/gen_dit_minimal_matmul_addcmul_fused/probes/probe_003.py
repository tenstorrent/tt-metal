import torch, ttnn, math
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as op
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.helpers import buffer_config

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
A = torch.randn(1, 256, 512)
W = torch.randn(512, 384) / math.sqrt(512)
R = torch.randn(1, 256, 384)
cases = [
    ("residual_l1_height", "l1_height", None, False),
    ("residual_l1_width", "l1_width", None, False),
    ("residual_l1_block", "l1_block", None, False),
    ("gate_l1_height", None, "l1_height", False),
    ("gate_l1_width", None, "l1_width", False),
    ("gate_full_l1_height", None, "l1_height", True),
    ("gate_full_l1_width", None, "l1_width", True),
    ("gate_full_l1_block", None, "l1_block", True),
    ("all_l1_block", "l1_block", "l1_block", True),
]
cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
for name, rp, gp, full in cases:
    G = torch.randn(1, 256, 384) if full else torch.randn(1, 1, 384)
    bf = ttnn.bfloat16
    tA = ttnn.from_torch(A, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev)
    tB = ttnn.from_torch(W, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev)
    tR = ttnn.from_torch(
        R, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=buffer_config(rp, list(R.shape), dev)
    )
    tG = ttnn.from_torch(
        G, dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=buffer_config(gp, list(G.shape), dev)
    )
    out = ttnn.to_torch(op(tA, tB, -0.75, tR, tG, compute_kernel_config=cfg)).float()
    q = lambda t: t.to(torch.bfloat16).float()
    ref = q(R) + (-0.75) * (q(A) @ q(W)) * q(G)
    pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
    rms = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(f"CASE {name} pcc={pcc:.6f} rel_rms={rms:.4e}")
ttnn.close_device(dev)
