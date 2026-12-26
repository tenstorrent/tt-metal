import sys, time

sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter, matmul_reduce_scatter as mod

opm = sys.modules["ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter"]
m = du.mesh()
_, _, ta, tw = du.inputs(m, (1, 1, 640, 1792), (1792, 5632), ttnn.bfloat8_b, 1)
f = lambda: matmul_reduce_scatter(
    ta, tw, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4, output_dtype=ttnn.float32
)
f()
ttnn.synchronize_device(m)
for trial in ("hit", "miss"):
    ts = []
    for i in range(10):
        if trial == "miss":
            opm._DESC_CACHE.clear()
        t0 = time.perf_counter()
        o = f()
        ts.append(time.perf_counter() - t0)
        ttnn.synchronize_device(m)
    print(f"host {trial}: median {sorted(ts)[5]*1e3:.2f} ms")
du.close()
