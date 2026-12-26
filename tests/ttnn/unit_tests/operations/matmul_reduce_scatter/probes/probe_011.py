import sys

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn, torch
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

m = du.mesh()
shp = ((1, 1, 640, 1792), (1792, 5632))
_, _, ta, tw = du.inputs(m, *shp, ttnn.bfloat8_b, 42)
part, ref = du.stock(m, ta, tw)
tc = du.per_device(ttnn.typecast(ref, ttnn.bfloat16))
ref32 = du.per_device(ref)
out16 = du.per_device(
    matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4)
)
for i, (g, t, r) in enumerate(zip(out16, tc, ref32)):
    n = int((g.to(torch.bfloat16).view(torch.int16) != t.to(torch.bfloat16).view(torch.int16)).sum())
    n2 = int((t.to(torch.bfloat16).view(torch.int16) != r.to(torch.bfloat16).view(torch.int16)).sum())
    print(f"bf16 device {i}: op vs ttnn.typecast(stock): {n} differ; typecast vs torch RNE: {n2}")
du.close()
