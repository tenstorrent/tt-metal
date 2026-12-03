# nan_scan_trisc: pytest plugin. The op runs THIS folder's program descriptor (nst_program_descriptor.py: the op's
# host plus cb_nan_marks_t and its compile args) against the kernel folder NST_KERNELS (default: kernels/ here),
# with the defines of NST_DEFINES ("NAME=VALUE,NAME"); NST_HOST=op leaves the op's own host and kernels.
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p nst_plugin
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_nst_host(name="nst"):
    """nst: nst_program_descriptor.py + NST_KERNELS (default kernels/); nst4: nst4_program_descriptor.py +
    NST4_KERNELS (default kernels_m4/, the recommended mode: reader-side merge, the op's writer)."""
    module = f"{name}_program_descriptor"
    if module in sys.modules:
        return sys.modules[module]
    spec = importlib.util.spec_from_file_location(module, HERE / f"{module}.py")
    pd = importlib.util.module_from_spec(spec)
    sys.modules[module] = pd
    spec.loader.exec_module(pd)
    if name == "nst4":
        pd.KERNEL_DIR = Path(os.environ.get("NST4_KERNELS", HERE / "kernels_m4"))
    else:
        pd.KERNEL_DIR = Path(os.environ.get("NST_KERNELS", HERE / "kernels"))
    return pd


def use_host(name):
    """Point the op at the op's own host ("op") or at this folder's ("nst"); the caches are cleared."""
    import ttnn.operations.g6_to_layout  # noqa: F401

    op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
    if name == "op":
        pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    else:
        pd = load_nst_host(name)
    for attr in ("G6ToLayoutProgram", "ShardPlacement", "compute_plan"):
        setattr(op, attr, getattr(pd, attr))
    op._PLAN_CACHE.clear()
    op._PROGRAM_CACHE.clear()
    return pd


def pytest_configure(config):
    host = os.environ.get("NST_HOST", "nst")
    pd = use_host(host)
    print(f"\nNST_PLUGIN host={host} kernel_dir={pd.KERNEL_DIR} defines={pd._kernel_defines()}", flush=True)
