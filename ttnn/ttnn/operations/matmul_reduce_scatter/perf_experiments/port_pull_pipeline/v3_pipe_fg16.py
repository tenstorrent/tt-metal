import pathlib

pd.KERNEL_DIR = pathlib.Path(
    "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/port_pull_pipeline/kernels_v2"
)
pd.D_STAGE = 4
pd.FLUSH_GROUP = 16
