# Perf 3 coordinator: pytest plugin that runs the op's own program descriptor (current tree) with the kernel
# folder named by G6_P3_KERNELS (default: combo/kernels next to this file), so any g6_to_layout test checks a
# kernel variant without touching the op.
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p combo_plugin
import os
import sys
from pathlib import Path


def pytest_configure(config):
    import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor  # noqa: F401

    pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    pd.KERNEL_DIR = Path(os.environ.get("G6_P3_KERNELS", Path(__file__).resolve().parent / "combo" / "kernels"))
    print(f"\nCOMBO_PLUGIN kernel_dir={pd.KERNEL_DIR}", flush=True)
