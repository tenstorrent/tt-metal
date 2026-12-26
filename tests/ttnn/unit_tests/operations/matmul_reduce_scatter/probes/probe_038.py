import os, sys

os.environ["TT_METAL_DEVICE_PROFILER"] = "1"
os.environ["MRS_ZONES"] = "1"
sys.path.insert(0, "tests/ttnn/unit_tests/operations/matmul_reduce_scatter")
import debug_util as du, ttnn
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as pd
import runpy

if os.environ.get("MRS_VARIANT"):
    runpy.run_path(os.environ["MRS_VARIANT"], init_globals={"pd": pd})
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

K = int(os.environ.get("ZK", "640"))
m = du.mesh()
_, _, ta, tw = du.inputs(m, (1, 1, 640, K), (K, 5632), ttnn.bfloat8_b, 1)
for i in range(int(os.environ.get("ZN", "3"))):
    matmul_reduce_scatter(
        ta, tw, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4, output_dtype=ttnn.float32
    )
ttnn.synchronize_device(m)
ttnn.ReadDeviceProfiler(m)
du.close()
