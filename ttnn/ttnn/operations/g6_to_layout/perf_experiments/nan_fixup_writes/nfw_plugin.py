# nan_fixup_writes: pytest plugin (after nan_scan_fast/nsf_plugin.py). The op runs the host descriptor
# chosen by NFW_HOST against the kernel folder G6_P4_KERNELS, with the comma-separated extra defines of
# G6_ABL_DEFINES:
#   NFW_HOST=nfw (default)  this dir's nfw_program_descriptor.py (nan_scan_fast's candidate host + the
#                           16-B CB_NAN_FILL and its writer compile-time arg)
#   NFW_HOST=nfw5           nfw5_program_descriptor.py: the reader-issued fix-up variant (kernels_v5_reader_issued/;
#                           the reader gets the output accessor, the output address and the fill CB)
#   NFW_HOST=nsf            nan_scan_fast/candidate_program_descriptor.py (nan_scan_fast's candidate)
#   NFW_HOST=op             the op's own program descriptor (current tree)
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p nfw_plugin
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOSTS = {
    "nfw": HERE / "nfw_program_descriptor.py",
    "nfw5": HERE / "nfw5_program_descriptor.py",
    "nsf": HERE.parent / "nan_scan_fast" / "candidate_program_descriptor.py",
}


def pytest_configure(config):
    import ttnn.operations.g6_to_layout  # noqa: F401

    # The package's attribute g6_to_layout is the op function: take the module itself.
    op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
    host = os.environ.get("NFW_HOST", "nfw")
    if host == "op":
        pd = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
    else:
        spec = importlib.util.spec_from_file_location(f"{host}_program_descriptor", HOSTS[host])
        pd = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = pd
        spec.loader.exec_module(pd)
        for name in ("G6ToLayoutProgram", "ShardPlacement", "compute_plan"):
            assert hasattr(op, name), name
            setattr(op, name, getattr(pd, name))
        op._PLAN_CACHE.clear()
        op._PROGRAM_CACHE.clear()
    pd.KERNEL_DIR = Path(os.environ.get("G6_P4_KERNELS", HERE / "kernels"))
    # NAME or NAME=VALUE (VALUE 1 by default).
    extra = [
        tuple(item.split("=", 1)) if "=" in item else (item, "1")
        for item in filter(None, os.environ.get("G6_ABL_DEFINES", "").split(","))
    ]
    base = pd._kernel_defines
    pd._kernel_defines = lambda: base() + extra
    print(f"\nNFW_PLUGIN host={host} kernel_dir={pd.KERNEL_DIR} defines={extra}", flush=True)
