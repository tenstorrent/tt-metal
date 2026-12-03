# Perf 4 coordinator: pytest plugin that runs the op's own program descriptor (current tree) against the kernel
# folder named by G6_P4_KERNELS (default: abl/kernels next to this file) and appends the comma-separated defines of
# G6_ABL_DEFINES (e.g. ABL_NO_MARKS,ABL_NO_WRITES) to every kernel, so the bench and the golden suite check an
# ablation or kernel variant without touching the op.
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p p4_plugin
import os
import sys
from pathlib import Path


def pytest_configure(config):
    import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor  # noqa: F401

    pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    pd.KERNEL_DIR = Path(os.environ.get("G6_P4_KERNELS", Path(__file__).resolve().parent / "abl" / "kernels"))
    extra = [(name, "1") for name in filter(None, os.environ.get("G6_ABL_DEFINES", "").split(","))]
    base = pd._kernel_defines
    pd._kernel_defines = lambda: base() + extra
    print(f"\nP4_PLUGIN kernel_dir={pd.KERNEL_DIR} defines={extra}", flush=True)
