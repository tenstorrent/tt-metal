# pytest plugin: run the op's host with the kernels in $G6C_KDIR (golden suite on experiment kernels).
import os
from pathlib import Path

import ttnn.operations.g6_copy.g6_copy_program_descriptor as _PD

if os.environ.get("G6C_KDIR"):
    _PD.KERNEL_DIR = Path(os.environ["G6C_KDIR"]).resolve()
print(f"G6C_KDIR_PLUGIN kdir={_PD.KERNEL_DIR}", flush=True)
