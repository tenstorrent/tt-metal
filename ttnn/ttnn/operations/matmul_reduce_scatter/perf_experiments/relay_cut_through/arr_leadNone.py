import sys

sys.path.insert(
    0,
    "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/relay_cut_through",
)
import arrival_order

arrival_order.install(pd, tie="near")
pd.MM_LEAD = None
