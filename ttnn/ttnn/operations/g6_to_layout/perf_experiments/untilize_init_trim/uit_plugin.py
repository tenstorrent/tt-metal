# untilize_init_trim: pytest plugin that runs the op's own program descriptor (current tree) with this
# experiment's kernel copies and the UIT_VARIANT define, so any g6_to_layout test (exactness tests, golden
# suite) checks a variant without touching the op. Only the untilize compute reads UIT_VARIANT; the other
# kernels in ./kernels are byte copies of the op's.
#
#   UIT_VARIANT=1 PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p uit_plugin
import os
import sys
from pathlib import Path


def pytest_configure(config):
    import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor  # noqa: F401

    pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    variant = os.environ.get("UIT_VARIANT", "1")
    # UIT_KERNEL_SUBDIR=graduate/kernels: the recommended path alone (no UIT_VARIANT switch in it).
    pd.KERNEL_DIR = Path(__file__).resolve().parent / os.environ.get("UIT_KERNEL_SUBDIR", "kernels")
    base_defines = pd._kernel_defines
    pd._kernel_defines = lambda: base_defines() + [("UIT_VARIANT", variant)]
    print(f"\nUIT_PLUGIN variant={variant} kernel_dir={pd.KERNEL_DIR}", flush=True)
