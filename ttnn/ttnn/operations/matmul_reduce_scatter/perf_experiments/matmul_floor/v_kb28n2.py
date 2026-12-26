# kb = largest divisor of Kt <= min(28, Kt // 2): at least 2 K-blocks so the W stream still pipelines
import runpy as _r

_r.run_path(
    "/mnt/weka-agentic/common/user/dgolubovic/repos/tt-agentic-bringup-sc/.bringup/opgen/wt/mrs_exact/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/matmul_floor/_plan_print.py"
)["install"](pd)
_mp = pd.make_plan


def _plan(mesh, a_shape, w_shape, **kw):
    pd.KB_MAX = max(1, min(28, (a_shape[-1] // 32) // 2))
    return _mp(mesh, a_shape, w_shape, **kw)


pd.make_plan = _plan
