import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
from ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor import plan

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
M = K = N = 512
a = torch.randn(M, K)
b = torch.randn(K, N)
ref = a @ b


def rr(o):
    return ((ref - o).pow(2).mean().sqrt() / ref.std()).item()


for adt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    print(
        "R",
        adt,
        "operand quant err",
        rr(refq),
        "refq->bfp8",
        rr(ttnn.to_torch(ttnn.from_torch(refq, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()),
    )
    for fid in [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4]:
        for acc in [True, False]:
            for od in [None, ttnn.bfloat16, ttnn.float32]:
                cfg = ttnn.ComputeConfigDescriptor()
                cfg.math_fidelity = fid
                cfg.fp32_dest_acc_en = acc
                o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
                print(
                    "R",
                    adt,
                    fid,
                    "acc32" if acc else "acc16",
                    od,
                    "rel",
                    round(rr(o), 5),
                    "vs refq",
                    round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5),
                )
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.fp32_dest_acc_en = False
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([M, N]), adt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    g, grid, blk, _ = plan(ta, tb, out, False, device)
    print("R plan", grid, blk)
ttnn.close_device(device)
