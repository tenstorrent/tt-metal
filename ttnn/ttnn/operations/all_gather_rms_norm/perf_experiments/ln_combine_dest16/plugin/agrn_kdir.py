"""pytest plugin (-p agrn_kdir): point all_gather_rms_norm at a kernel dir copy (env AGRN_KDIR) without editing the
live op. Experiment-only (perf_experiments/ln_combine_dest16)."""
import os
from pathlib import Path


def pytest_configure(config):
    _patch()


def pytest_runtest_setup(item):
    _patch()


def _patch():
    kdir = os.environ.get("AGRN_KDIR")
    if os.environ.get("AGRN_KDIR_LATE") == "1" and "ttnn" not in __import__("sys").modules:
        return
    if not kdir:
        return
    import ttnn.operations.all_gather_rms_norm.all_gather_rms_norm_program_descriptor as pd

    pd.KERNEL_DIR = Path(kdir)
    print(f"[agrn_kdir] KERNEL_DIR -> {kdir}")


import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """env AGRN_SELECT="a;b": keep only items whose nodeid contains every ';'-separated substring (pytest -k cannot
    express '=' in a selector)."""
    sel = os.environ.get("AGRN_SELECT")
    if not sel:
        return
    want = [s for s in sel.split(";") if s]
    keep = [it for it in items if all(w in it.nodeid for w in want)]
    drop = [it for it in items if it not in keep]
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    """env AGRN_DOMAIN=1: append copies of the reiterate target loose case (73e2c368790d) at other per-chip shapes to
    LOOSE_CASES in place (case ids dom_<shape>), for perf_measure.py's CCL_PERF_CASES=ids:... selection."""
    if os.environ.get("AGRN_DOMAIN") != "1":
        return
    from eval.golden_tests.all_gather_rms_norm import feature_spec as fs

    tgt = [c for c in fs.LOOSE_CASES if c.get("extras", {}).get("case_id") == "73e2c368790d"]
    if not tgt:
        tgt = [c for c in fs.LOOSE_CASES if c.get("extras", {}).get("perf_focus")]
    base = tgt[0]
    for shape in [(1, 1, 640, 128), (1, 1, 2048, 64)]:
        tag = "dom_" + "x".join(map(str, shape))
        extras = {**base["extras"], "case_id": tag, "perf_focus": False, "label": tag}
        fs.LOOSE_CASES.append({**base, "inputs": (shape,), "extras": extras})
    print(f"[agrn_kdir] domain cases appended: {len(fs.LOOSE_CASES)} loose cases")
