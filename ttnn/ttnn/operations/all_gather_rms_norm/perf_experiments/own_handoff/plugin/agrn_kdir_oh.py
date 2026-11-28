"""pytest plugin (-p agrn_kdir): point all_gather_rms_norm at a kernel dir copy (env AGRN_KDIR) without editing the
live op. Experiment-only (perf_experiments/own_handoff)."""
import os
from pathlib import Path


def pytest_configure(config):
    kdir = os.environ.get("AGRN_KDIR")
    if not kdir:
        return
    import ttnn.operations.all_gather_rms_norm.all_gather_rms_norm_program_descriptor as pd

    pd.KERNEL_DIR = Path(kdir)
    print(f"[agrn_kdir] KERNEL_DIR -> {kdir}")
