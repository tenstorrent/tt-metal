import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
M = K = N = 512
a = torch.randn(M, K)
b = torch.randn(K, N)
orig_cs = PD.choose_subblock


def run(adt, tag, od=None):
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    ref = a @ b
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = False
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    print(
        "R",
        tag,
        adt,
        od,
        "rel",
        round(((ref - o).pow(2).mean().sqrt() / ref.std()).item(), 5),
        "vsq",
        round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5),
    )


for adt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    run(adt, "base")
    PD.DEST16_BLOCK_K_MAX = 16
    run(adt, "bk16")
    PD.DEST16_BLOCK_K_MAX = 8
    PD.DEST16_BLOCK_K_MAX = 4
    run(adt, "bk4")
    PD.DEST16_BLOCK_K_MAX = 8
    PD.choose_subblock = lambda bm, bn, dl, geom=None: orig_cs(bm, bn, min(dl, 4), geom)
    run(adt, "dl4")
    PD.choose_subblock = orig_cs
    PD.NONE_RAW_WALK = False
    run(adt, "noraw")
    PD.NONE_RAW_WALK = True
ttnn.close_device(device)
