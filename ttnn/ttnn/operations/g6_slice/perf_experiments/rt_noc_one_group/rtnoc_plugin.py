"""pytest plugin (-p rtnoc_plugin) for the shared bench generated/meta/g6_slice/bench/bench_cases.py, which is not edited.

Env: RTNOC=1 installs the one-group runtime-NoC lean descriptor (rtnoc_descriptor.py); RTNOC_MIN_CORES=<n>
overrides g6_slice.NOC_MIX_MIN_CORES (whole op); RTNOC_MIX_ALL=1 lifts the carve-out for the lean split_noc
program only (rtnoc_descriptor.py). Applied after collection (the bench module is imported,
the device not yet opened)."""
import importlib
import os


def pytest_collection_modifyitems(session, config, items):
    g6 = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
    if os.environ.get("RTNOC_MIN_CORES"):
        g6.NOC_MIX_MIN_CORES = int(os.environ["RTNOC_MIN_CORES"])
    if os.environ.get("RTNOC") in ("1", "2"):
        importlib.import_module("rtnoc_descriptor").install()
    print(
        f"RTNOC_PLUGIN rtnoc={os.environ.get('RTNOC')} min_cores={g6.NOC_MIX_MIN_CORES} period={g6.NOC_MIX_PERIOD}",
        flush=True,
    )
