# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_PH_TL (CPU only): the P host timeline (tt/ph_tl.py, the integration copy) on the sizes fork.

* off (default): install wraps nothing (every wrapped method, ttnn.execute_trace unchanged) and prefill_forward never enters the timeline;
* on (a subprocess: install patches classes for the process): every method install wraps by name exists here (nothing in _MISSING), each
  P chunk of a call is recorded with its size (5120 / 3072 / 1024) and traced / eager, and prefill_forward writes one JSON line a call
  (DSV41_PH_TL_FILE) carrying the windows.
"""

import json
import os
import subprocess
import sys
import textwrap

from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_wire_cpu import env  # noqa: F401 (fixture)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))


def test_off_wraps_nothing(env, monkeypatch):
    import importlib

    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    env.delenv("DSV41_PH_TL", raising=False)
    from models.demos.blackhole.deepseek_v41_flash.tt import ph_tl

    ph_tl = importlib.reload(ph_tl)
    before = (PW.PoneBackend.chunk, PW.PoneBackend._final, PD.PPrefill.run, getattr(ttnn, "execute_trace", None))
    ph_tl.install(lambda s: None)
    assert not ph_tl.ON and not ph_tl._C["installed"]
    assert (
        PW.PoneBackend.chunk,
        PW.PoneBackend._final,
        PD.PPrefill.run,
        getattr(ttnn, "execute_trace", None),
    ) == before
    assert not any(getattr(f, "_ph_tl", False) or getattr(f, "_ph_tl_win", False) for f in before if f is not None)

    def boom(*a, **k):
        raise AssertionError("the timeline entered with DSV41_PH_TL unset")

    monkeypatch.setattr(PD, "_ph_tl_call", boom)
    monkeypatch.setattr(PD, "_prefill_forward", lambda *a, **k: "plain")
    assert PD.prefill_forward(object(), None, [5], [0], None) == "plain"


_ON = r"""
import json, os, sys, types
import ttnn
try:
    import ttnn.bringup.grouped_matmul_ttnn  # noqa: F401
except ImportError:
    b, g = types.ModuleType("ttnn.bringup"), types.ModuleType("ttnn.bringup.grouped_matmul_ttnn")
    g.supported = lambda *a, **k: False
    g.__getattr__ = lambda name: (lambda *a, **k: 1)  # (any other name attention imports: max_row_split, ...)
    b.grouped_matmul_ttnn = g
    sys.modules["ttnn.bringup"], sys.modules["ttnn.bringup.grouped_matmul_ttnn"] = b, g
    ttnn.bringup = b
try:
    import ttnn.comparison  # noqa: F401
except ImportError:  # (not built on a CPU host: d_p's model imports it through models.common.utility_functions)
    c = types.ModuleType("ttnn.comparison")
    c.comp_pcc = c.comp_ulp = c.ulp = lambda *a, **k: None
    sys.modules["ttnn.comparison"] = c
for k in list(os.environ):
    if k.startswith(("DSV41_", "DS41_", "PONE_", "P7_", "BRINGUP_")) and k not in ("DSV41_PH_TL", "DSV41_PH_TL_FILE"):
        del os.environ[k]
os.environ["DSV41_PONE_LANE"] = "1"
from models.demos.blackhole.deepseek_v41_flash.tt import ph_tl
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW
logs = []
ph_tl.install(logs.append)
out = dict(missing=list(ph_tl._MISSING), chunk_wrapped=bool(getattr(PW.PoneBackend.chunk, "_ph_tl", False)),
           xt_wrapped=ttnn.execute_trace.__name__ == "xt")
from models.demos.blackhole.deepseek_v41_flash.tests import test_pone_wire_cpu as T
ft, m, p, st, tl, be = T.mk_lane()
rt = p.runtime
rt.ptraces = types.SimpleNamespace(stats={"replayed": 0}, traces={}, frozen=True)
rt.ptrace_why = {}
orig = rt.prefill_chunk
def chunk(*a, **k):
    orig(*a, **k)
    if rt.cur == T.CH:  # (the stand-in: the main size's chunks "replay", the lane's run eager)
        rt.ptraces.stats["replayed"] += 1
    else:
        rt.ptrace_why["no trace"] = rt.ptrace_why.get("no trace", 0) + 1
rt.prefill_chunk = chunk
gen = types.SimpleNamespace(m=types.SimpleNamespace(md=None), pp=types.SimpleNamespace(backend=be, last={"n": 2}))
import torch
def fwd(gen_, tokens, ends, *a, **k):
    for u, n in ((0, 700), (1, 6000)):
        ids = torch.arange(n)
        be.begin(u, f"r{u}", 0, n, True)
        cs = PD.request_size(0, n, be.sizes)
        lo = 0
        while lo < n:
            hi = min(n, lo + cs)
            be.chunk(u, ids, lo, hi, cs, hi == n, None, False)
            lo = hi
        be.first([u], False)
    return {}
PD._prefill_forward = fwd
PD.prefill_forward(gen, None, [700, 6000], [0, 1], None)
lines = [json.loads(x) for x in open(os.environ["DSV41_PH_TL_FILE"]) if x.strip()]
out["calls"] = [x for x in lines if "win" in x]
print("RESULT " + json.dumps(out))
"""


def test_on_wraps_every_method_and_records_windows(tmp_path):
    f = tmp_path / "tl.jsonl"
    e = dict(os.environ, DSV41_PH_TL="1", DSV41_PH_TL_FILE=str(f), PYTHONPATH=ROOT)
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_ON)], env=e, cwd=ROOT, capture_output=True, text=True, timeout=900
    )
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert got, r.stdout[-3000:] + r.stderr[-3000:]
    out = json.loads(got[-1][len("RESULT ") :])
    assert out["missing"] == [] and out["chunk_wrapped"] and out["xt_wrapped"]
    assert len(out["calls"]) == 1
    call = out["calls"][0]
    win = [(w["lo"], w["hi"], w["size"], w["final"], w["traced"]) for w in call["win"]]
    assert win == [(0, 700, 1024, True, False), (0, 5120, 5120, False, True), (5120, 6000, 5120, True, True)]
    assert call["win"][0]["why"] == {"no trace": 1} and call["ends"] == [700, 6000] and call["step"] == {"n": 2}
    assert any(s[0] == "W.chunk" for s in call["sp"])
