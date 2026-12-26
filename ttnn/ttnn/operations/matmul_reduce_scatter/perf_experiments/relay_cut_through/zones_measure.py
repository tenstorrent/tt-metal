"""Full stage zones of one matmul_reduce_scatter call under MRS_VARIANT, K=1792 (run via tt-probe)."""
import os, sys, runpy, subprocess

os.environ["TT_METAL_DEVICE_PROFILER"] = "1"
os.environ["MRS_ZONES"] = "1"
import ttnn

T = "tests/ttnn/unit_tests/operations/matmul_reduce_scatter"
sys.path.insert(0, T)
import debug_util as du
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as pd

if os.environ.get("MRS_VARIANT"):
    runpy.run_path(os.environ["MRS_VARIANT"], init_globals={"pd": pd})
K = int(os.environ.get("MRS_K", "1792"))
m = du.mesh()
_, _, ta, tw = du.inputs(m, (1, 1, 640, K), (K, 5632), ttnn.bfloat8_b, 1)
matmul_reduce_scatter(
    ta, tw, cluster_axis=1, scatter_dim=-1, num_links=2, compute_kernel_config=du.HIFI4, output_dtype=ttnn.float32
)
ttnn.synchronize_device(m)
ttnn.ReadDeviceProfiler(m)
del ta, tw
du.close()
print(subprocess.run([sys.executable, f"{T}/tools/zones.py"], capture_output=True, text=True).stdout)
