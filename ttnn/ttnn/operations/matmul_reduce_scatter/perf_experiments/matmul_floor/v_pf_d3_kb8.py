import runpy as _r, pathlib

_r.run_path(
    "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/matmul_floor/_plan_print.py"
)["install"](pd)
pd.D_STREAM = 3
pd.KB_MAX = 8
pd.KERNEL_DIR = pathlib.Path(
    "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/matmul_floor/kernels_pf"
)
