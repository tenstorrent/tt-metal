"""pytest plugin (-p fp_plugin): point the gen_reshape op at a snapshot kernel dir (FP_E2E_DIR) for an end-to-end A/B
without touching the real op. The dir holds gen_reshape_mover.cpp + gen_reshape_permute.hpp."""
import os
from pathlib import Path


def pytest_configure(config):
    d = os.environ.get("FP_E2E_DIR")
    if not d:
        return
    import sys
    import ttnn.operations.gen_reshape  # noqa: F401  (the package re-exports a function of the same name)

    g = sys.modules["ttnn.operations.gen_reshape.gen_reshape"]

    g.KERNEL = next(Path(d).glob("fp_*_mover.cpp"))  # unique name: the JIT cache keys on the file name
    rm = list(Path(d).glob("fp_*_rm.cpp"))
    if rm:
        g.RM_KERNEL = rm[0]
    print(f"FP_PLUGIN rm={g.RM_KERNEL}  module={g.__file__} kernel={g.KERNEL}", flush=True)
