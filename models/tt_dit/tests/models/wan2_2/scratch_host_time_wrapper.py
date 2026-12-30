# Runs pytest with the given args and, at exit, prints the host time spent in each ttnn op call site
# (op name and the nearest tt_dit frame), exclusive of nested ttnn ops. Fed to python on stdin:
# `python - <pytest args>`. HOST_TIME_TOP sets how many sites are printed (default 60).
import collections
import os
import sys
import time

import pytest
import ttnn
import ttnn.decorators

_totals = collections.defaultdict(lambda: [0.0, 0])
_depth = [0]
_child = [0.0]


def _site():
    # A frame walk, which costs far less than traceback.extract_stack on every op call.
    f = sys._getframe(2)
    while f is not None:
        name = f.f_code.co_filename
        if "models/tt_dit" in name:
            return f"{name.split('models/tt_dit/')[-1]}:{f.f_lineno}"
        f = f.f_back
    return "?"


def _wrap(cls):
    call = cls.__call__

    def timed(self, *args, **kwargs):
        if _depth[0]:
            return call(self, *args, **kwargs)
        _depth[0] += 1
        t = time.perf_counter()
        try:
            return call(self, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t
            _depth[0] -= 1
            entry = _totals[(str(getattr(self, "python_fully_qualified_name", self)), _site())]
            entry[0] += dt
            entry[1] += 1

    cls.__call__ = timed


ttnn._host_time_reset = _totals.clear
ttnn._host_time_totals = _totals

for name in ("FastOperation", "Operation"):
    cls = getattr(ttnn.decorators, name, None)
    if cls is not None:
        _wrap(cls)

code = pytest.main(sys.argv[1:])
total = sum(v[0] for v in _totals.values())
print(f"HOST_TIME total {total:.2f} s over {sum(v[1] for v in _totals.values())} calls", flush=True)
top = int(os.environ.get("HOST_TIME_TOP", "60"))
for (op, site), (seconds, calls) in sorted(_totals.items(), key=lambda kv: -kv[1][0])[:top]:
    print(f"HOST_TIME {seconds:8.3f} s {calls:7d} calls {1e6 * seconds / calls:8.1f} us  {op}  {site}", flush=True)
sys.exit(code)
