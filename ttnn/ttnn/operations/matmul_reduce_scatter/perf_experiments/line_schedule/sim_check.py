"""Host-only: print the line schedules (no device)."""
import importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pd", Path(__file__).parent / "mrs_copy/matmul_reduce_scatter_program_descriptor.py"
)
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)
for G, npo in ((4, 1), (4, 2), (4, 4), (2, 2)):
    for mode in ("alt", "alt_own"):
        print(G, npo, mode)
        for s, lst in pd._line_sim(G, npo, mode).items():
            print("  ", s, " ".join(f"{'EWF'[g]}{o}.{q}" for o, q, g in lst))
