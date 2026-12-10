"""pytest plugin (-p fi_patch_plugin, this folder on PYTHONPATH): runs the REAL op's suites with this experiment's
descriptor + kernels in place of the op's own, and the candidate's knobs set. The op's files are not touched:
fi_descriptor is registered under the op descriptor's module name before the op package is imported.
FI_KNOBS="NAME=int,..." overrides the candidate knobs (default: FANIN_RUN_PIECES=2,RUN_ADDRESS_MAX_RUNS=32)."""
import os
import sys

if os.environ.get("FI_GRID"):
    os.environ["TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE"] = os.environ["FI_GRID"]

import fi_descriptor

sys.modules["ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor"] = fi_descriptor
for item in os.environ.get("FI_KNOBS", "FANIN_RUN_PIECES=2,RUN_ADDRESS_MAX_RUNS=32").split(","):
    if item.strip():
        name, _, value = item.partition("=")
        assert hasattr(fi_descriptor, name), name
        setattr(fi_descriptor, name, int(value))
print(
    f"FI_PATCH active: {fi_descriptor.__file__} FANIN_RUN_PIECES={fi_descriptor.FANIN_RUN_PIECES} "
    f"RUN_ADDRESS_MAX_RUNS={fi_descriptor.RUN_ADDRESS_MAX_RUNS}",
    flush=True,
)


def pytest_sessionstart(session):
    import importlib

    op = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config")

    assert op.descriptor_module is fi_descriptor, "the op did not pick up the experiment descriptor"
