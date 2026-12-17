"""Task 2069 (prof1491.py of task 1491 under a new name): names for the streaming profiler's ops CSV. The CSV has no op names, and a trace replay repeats the
capture run's GLOBAL CALL COUNT ids. So this records, for every tt_dit Module call and every ttnn operation call made
while programs are compiled and traces captured, the device operation id before and after
(ttnn._ttnn.get_device_operation_id() advances only when a workload is enqueued, never in a replay). install() must
run before the pipeline is built. dump() writes the records; split2069.py joins them with the CSV.
A module's path is built from the (parent, child name) pairs seen when the parent is first called."""
import json
import time

import ttnn

_recs = []  # [kind m|o, name, object id, op id before, op id after, depth, seq]
_names = {}  # id(child module) -> [id(parent), child name]
_cls = {}  # id(module) -> class name
_marks = []
_depth = 0
_T0 = time.perf_counter()


class Stop(Exception):
    """Raised by the driver's decode wrapper: a profiled clip ends before the VAE decode."""


def _opid():
    return int(ttnn._ttnn.get_device_operation_id())


def install():
    from models.tt_dit.layers.module import Module
    from ttnn import decorators

    m_call = Module.__call__

    def module_call(self, *a, **k):
        global _depth
        key = id(self)
        if key not in _cls:
            _cls[key] = type(self).__name__
            try:
                for n, c in self.named_children():
                    _names.setdefault(id(c), [key, str(n)])
            except Exception:  # noqa: BLE001
                pass
        i0 = _opid()
        slot = len(_recs)
        _recs.append(None)
        _depth += 1
        try:
            return m_call(self, *a, **k)
        finally:
            _depth -= 1
            i1 = _opid()
            if i1 > i0:
                _recs[slot] = ["m", _cls[key], key, i0, i1, _depth, slot]

    Module.__call__ = module_call

    def wrap(cls):
        o_call = cls.__call__

        def op_call(self, *a, **k):
            i0 = _opid()
            slot = len(_recs)
            _recs.append(None)
            try:
                return o_call(self, *a, **k)
            finally:
                i1 = _opid()
                if i1 > i0:
                    _recs[slot] = ["o", str(getattr(self, "python_fully_qualified_name", "?")), 0, i0, i1, _depth, slot]

        cls.__call__ = op_call

    wrap(decorators.FastOperation)
    wrap(decorators.Operation)


def mark(clip, rec):
    _marks.append({"clip": clip, "opid": _opid(), "pt": round(time.perf_counter() - _T0, 4), **rec})


def ops():
    return _opid()


def dump(path, **extra):
    recs = [r for r in _recs if r]
    out = {
        "recs": recs,
        "names": {str(k): v for k, v in _names.items()},
        "cls": {str(k): v for k, v in _cls.items()},
        "marks": _marks,
        "opid": _opid(),
        **extra,
    }
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    import os

    os.replace(tmp, path)
    return len(recs)
