import sys, time

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn, torch
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

opm = sys.modules["ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter"]
m = du.mesh()
_, _, ta, tw = du.inputs(m, (1, 1, 640, 1792), (1792, 5632), ttnn.bfloat8_b, 1)
_, _, ta2, tw2 = du.inputs(m, (1, 1, 640, 1792), (1792, 5632), ttnn.bfloat8_b, 2)
f = lambda a, w: matmul_reduce_scatter(
    a, w, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4, output_dtype=ttnn.float32
)
f(ta, tw)
ttnn.synchronize_device(m)
ts = []
outs = []
for i in range(20):
    a, w = (ta, tw) if i % 2 == 0 else (ta2, tw2)
    t0 = time.perf_counter()
    o = f(a, w)
    ts.append(time.perf_counter() - t0)
    outs.append(o)
    ttnn.synchronize_device(m)
print(f"host alternating weights: median {sorted(ts)[10]*1e3:.3f} ms")
# correctness of patched descriptors: compare with fresh computation
_, ref = du.stock(m, ta2, tw2)
g = du.per_device(outs[-1])
r = du.per_device(ref)
print("host exact after patching:", all(torch.equal(x, y) for x, y in zip(g, r)))
du.close()
