import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn, torch
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

m = du.mesh()
for shp, seed in (
    (((1, 1, 640, 1792), (1792, 5632)), 42),
    (((1, 1, 640, 640), (640, 5632)), 42),
    (((1, 1, 640, 1792), (1792, 5632)), 7),
):
    tot, got, ref, part = du.exact(m, *shp, seed=seed)
    _, _, ta, tw = du.inputs(m, *shp, ttnn.bfloat8_b, seed)
    out16 = du.per_device(
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4)
    )
    for i, (g, r) in enumerate(zip(out16, ref)):
        rr = r.to(torch.bfloat16)
        n = int((g.to(torch.bfloat16).view(torch.int16) != rr.view(torch.int16)).sum())
        # compare to truncation too
        tr = (r.view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
        nt = int((g.to(torch.bfloat16).view(torch.int16) != tr.view(torch.int16)).sum())
        print(f"bf16 device {i}: {n} differ vs RNE, {nt} vs truncation")
du.close()
