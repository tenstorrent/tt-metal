# nan_scan_fast: pytest plugin. Like p4_coordinator/p4_plugin.py (kernel folder G6_P4_KERNELS, extra defines
# G6_ABL_DEFINES), but the op runs THIS folder's program descriptor: nsf_program_descriptor.py (the
# experiments' host mirrors: 32-B header, CB_TILE_WINDOW writer arg), candidate_program_descriptor.py with
# NSF_HOST=cand (the recommended candidate's mirrors only), or the op's own with NSF_HOST=op.
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p nsf_plugin
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pytest_configure(config):
    import ttnn.operations.g6_to_layout  # noqa: F401

    # The package's attribute g6_to_layout is the op function: take the module itself.
    op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

    if os.environ.get("NSF_HOST", "nsf") == "op":
        pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    else:
        host_file = (
            "candidate_program_descriptor.py" if os.environ.get("NSF_HOST") == "cand" else "nsf_program_descriptor.py"
        )
        spec = importlib.util.spec_from_file_location("nsf_program_descriptor", HERE / host_file)
        pd = importlib.util.module_from_spec(spec)
        sys.modules["nsf_program_descriptor"] = pd
        spec.loader.exec_module(pd)
        for name in ("G6ToLayoutProgram", "ShardPlacement", "compute_plan"):
            assert hasattr(op, name), name
            setattr(op, name, getattr(pd, name))
        op._PLAN_CACHE.clear()
        op._PROGRAM_CACHE.clear()
    pd.KERNEL_DIR = Path(os.environ.get("G6_P4_KERNELS", HERE / "kernels"))
    extra = [(name, "1") for name in filter(None, os.environ.get("G6_ABL_DEFINES", "").split(","))]
    base = pd._kernel_defines
    pd._kernel_defines = lambda: base() + extra
    print(f"\nNSF_PLUGIN host={pd.__name__} kernel_dir={pd.KERNEL_DIR} defines={extra}", flush=True)
