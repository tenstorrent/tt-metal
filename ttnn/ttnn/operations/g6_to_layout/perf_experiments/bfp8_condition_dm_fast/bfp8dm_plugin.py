# bfp8_condition_dm_fast: pytest plugin that runs g6_to_layout with this dir's descriptor copy (pd_bfp8dm.py)
# and kernels (kernels/), defines from BFP8DM_DEFINES / BFP8DM_VALUES. With BFP8DM_OFF=1 the op runs as it is.
#   PYTHONPATH=$PWD:<this dir> scripts/run_safe_pytest.sh <test> -p bfp8dm_plugin
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pytest_configure(config):
    if os.environ.get("BFP8DM_OFF") == "1":
        print("\nBFP8DM_PLUGIN off (op as it is)", flush=True)
        return
    import ttnn.operations.g6_to_layout  # noqa: F401

    op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

    spec = importlib.util.spec_from_file_location("pd_bfp8dm", HERE / "pd_bfp8dm.py")
    pd = importlib.util.module_from_spec(spec)
    sys.modules["pd_bfp8dm"] = pd
    spec.loader.exec_module(pd)
    op.G6ToLayoutProgram = pd.G6ToLayoutProgram
    op.ShardPlacement = pd.ShardPlacement
    op.compute_plan = pd.compute_plan
    op._PLAN_CACHE.clear()
    op._PROGRAM_CACHE.clear()
    print(f"\nBFP8DM_PLUGIN kernel_dir={pd.KERNEL_DIR} defines={pd._kernel_defines()}", flush=True)
