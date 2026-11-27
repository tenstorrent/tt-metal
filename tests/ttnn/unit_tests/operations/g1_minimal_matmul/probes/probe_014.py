import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
M = K = N = 512
a = torch.randn(M, K)
b = torch.randn(K, N)


def run(adt, od, acc=False, fp32=False):
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = acc
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    e = (refq - o).pow(2).reshape(16, 32, 16, 32).mean(dim=(1, 3)).sqrt() / refq.std()
    return e


e = run(ttnn.bfloat8_b, ttnn.bfloat16)
torch.set_printoptions(precision=3, linewidth=200)
print("R per-tile rel err (16x16 tiles)")
for r in range(16):
    print("R", " ".join(f"{v:.3f}" for v in e[r].tolist()))
ttnn.close_device(device)
