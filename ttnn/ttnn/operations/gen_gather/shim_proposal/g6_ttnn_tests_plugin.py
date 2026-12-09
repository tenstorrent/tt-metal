"""pytest plugin: per test, how many calls of the 22 g6 ops it made (reached), how many ran ttnn's own op because the g6 op could not take them (fallback), and the outcome.
usage: G6_SHIM=1 G6_TESTS_OUT=file.jsonl PYTHONPATH=<shim dir> pytest -p g6_ttnn_tests_plugin ..."""
import json, os, sys, pytest
import g6_shim


def _fb():
    out = {}
    for name, mod in list(sys.modules.items()):
        if name.startswith("ttnn.operations.gen_") and name.count(".") == 3 and hasattr(mod, "FALLBACK_CALLS"):
            out[name.split(".")[-1][4:]] = mod.FALLBACK_CALLS
    return out


def _snap():
    return {
        op: (c.get("g6", 0), c.get("strict_refused", 0), c.get("fallback", 0)) for op, c in g6_shim.stats.items()
    }, _fb()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    if call.when == "setup":
        item.stash[_KEY] = _snap()
    outcome = yield
    rep = outcome.get_result()
    if call.when == "call" or (call.when == "setup" and rep.outcome != "passed"):
        (b_stats, b_fb) = item.stash.get(_KEY, ({}, {}))
        (a_stats, a_fb) = _snap()
        d = {}
        for op, (g, r, f) in a_stats.items():
            b = b_stats.get(op, (0, 0, 0))
            fbk = a_fb.get(op, 0) - b_fb.get(op, 0)
            if g - b[0] or r - b[1] or f - b[2]:
                d[op] = [g - b[0], r - b[1], f - b[2], fbk]
        rec = {"id": item.nodeid, "outcome": rep.outcome, "ops": d}
        if rep.failed:
            rec["err"] = str(call.excinfo.exconly())[:300] if call.excinfo else ""
        with open(os.environ["G6_TESTS_OUT"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")


_KEY = pytest.StashKey[tuple]()
