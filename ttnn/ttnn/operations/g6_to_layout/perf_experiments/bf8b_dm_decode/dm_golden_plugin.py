"""pytest plugin (bf8b_dm_decode): runs the golden suite against dm_program_descriptor.py instead of the op's
own program descriptor. Knobs from DM_GOLDEN_KNOBS (JSON), e.g. {"DM_DECODE_MAX_LIVE_DATUMS": 512}.
Use: PYTHONPATH=<root>:<this dir> scripts/run_safe_pytest.sh eval/golden_tests/g6_to_layout -p dm_golden_plugin"""
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path


def pytest_configure(config):
    importlib.import_module("ttnn.operations.g6_to_layout")
    op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
    name = "g6_dm_golden_pd"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "dm_program_descriptor.py")
    pd = importlib.util.module_from_spec(spec)
    sys.modules[name] = pd
    spec.loader.exec_module(pd)
    knobs = json.loads(os.environ.get("DM_GOLDEN_KNOBS", "{}"))
    for key, value in knobs.items():
        assert hasattr(pd, key), key
        setattr(pd, key, value)
    op_mod.G6ToLayoutProgram = pd.G6ToLayoutProgram
    op_mod.compute_plan = pd.compute_plan
    print(f"\nDM_GOLDEN_PLUGIN: g6_to_layout runs {pd.__file__} with {knobs}", flush=True)
