import torch, ttnn, dataclasses
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
orig_geom = PD._geometry


def run(M, K, N, dt, fid, pd, od=ttnn.float32):
    torch.manual_seed(0)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ref = a @ b
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    refq = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = False
    PD._geometry = (
        (lambda *a, **k: dataclasses.replace(orig_geom(*a, **k), p_dtype=pd, p_tile_bytes=ttnn.tile_size(pd)))
        if pd
        else orig_geom
    )
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD._geometry = orig_geom
    return round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5), round(
        ((ref - o).pow(2).mean().sqrt() / ref.std()).item(), 5
    )


F = ttnn.MathFidelity
for dt in [ttnn.bfloat8_b, ttnn.bfloat16]:
    for M, K, N in [(512, 256, 512), (512, 512, 512), (512, 1024, 512), (2048, 4096, 2048)]:
        for pd in [None, ttnn.float32]:
            print(
                "R",
                dt,
                M,
                K,
                N,
                pd,
                {f.name: run(M, K, N, dt, f, pd) for f in [F.HiFi2, F.HiFi4]},
                "bfp8out",
                run(M, K, N, dt, F.HiFi2, pd, od=dt),
            )
ttnn.close_device(device)
