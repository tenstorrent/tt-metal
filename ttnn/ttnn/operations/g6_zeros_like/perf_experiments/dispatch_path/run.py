# Runner for the dispatch_path probes (tt-probe.sh holds the device lock). Usage:
#   DP_WHAT=breakdown scripts/tt-probe.sh g6_zeros_like_dispatch_path < ttnn/ttnn/operations/g6_zeros_like/perf_experiments/dispatch_path/run.py
import os, sys, importlib.util

if os.environ.get("DP_WHAT") == "device_time":
    os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
    os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
    os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
from pathlib import Path
import ttnn

HERE = Path("ttnn/ttnn/operations/g6_zeros_like/perf_experiments/dispatch_path").resolve()
what = os.environ.get("DP_WHAT", "breakdown")
spec = importlib.util.spec_from_file_location(
    f"dp_{what}", HERE / f"{what if what != 'breakdown' else 'dispatch_breakdown'}.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dev = ttnn.open_device(device_id=0)
try:
    mod.run(dev)
finally:
    ttnn.close_device(dev)
