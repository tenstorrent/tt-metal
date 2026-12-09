import torch, ttnn
from ttnn.operations.gen_clone import gen_clone

dev = ttnn.open_device(device_id=0)
F = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
torch.manual_seed(0)
x = ttnn.from_torch(torch.randn(2, 64, 96) * 300, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
res = {}
for step, (op, cfg) in enumerate([("s", None), ("g", None), ("s", F), ("g", F), ("s", None), ("g", None), ("g", None)]):
    f = ttnn.clone if op == "s" else gen_clone
    out = ttnn.to_torch(f(x, dtype=ttnn.int32, compute_kernel_config=cfg))
    print("R", step, op, "F" if cfg else "N", out.flatten()[:3].tolist())
ttnn.close_device(dev)
