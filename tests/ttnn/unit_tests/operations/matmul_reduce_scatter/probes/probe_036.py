import os, runpy

P = "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/full_packets/stream_bench.py"
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache
from eval import ccl_perf

for k, v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(k, v)
import ttnn

cache = FabricMeshCache()
m = cache.get(ttnn.FabricConfig.FABRIC_2D, (1, 4), trace_region_size=ccl_perf.TRACE_REGION_SIZE)
for nh, tp, sch in [("4", "4096", "tiles"), ("4", "8192", "tiles"), ("8", "12288", "tiles"), ("8", "12288", "full")]:
    os.environ["FP_NH"] = nh
    os.environ["FP_TILE_PKT"] = tp
    print(f"CCL_PERF config NH={nh} tile_pkt={tp} scheme={sch}")
    runpy.run_path(P)["run_scheme"](m, sch)
cache.close()
