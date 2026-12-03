"""pone perf-trace: the per-start ARGUMENT DIFF of a P chunk (what a captured chunk would freeze).

``Recorder`` wraps every public callable of ttnn / ttnn.experimental / ttnn.bringup (and their submodules, two levels) and
records each OUTERMOST call made while it is on: the op name, its arguments normalized (a tensor becomes its shape / dtype /
layout / memory kind, its address kept apart; ints / floats / bools / strings stay; containers recurse; other objects become
their type name, a global semaphore its address), and the model frame that called it. Two eager runs of the same chunk
size at two starts of the same position class, compared op by op (aligned on the op names), give:
  * value diffs: an argument that is a host value of the start (a runtime arg / prepared value a trace freezes);
  * address diffs: a tensor / semaphore at another address (a per-chunk allocation or a cycled handle);
  * shape / sequence diffs: a graph change between the two starts (a bucket).
Pure Python apart from the wrapping (``diff`` / ``norm`` are CPU-testable)."""

from __future__ import annotations

import difflib
import inspect
import os
import sys
import types

_SKIP = {
    "synchronize_device",
    "ReadDeviceProfiler",
    "get_device_operation_id",
    "get_device_tensors",
    "to_torch",
    "from_torch",
    "get_memory_view",
    "begin_trace_capture",
    "end_trace_capture",
    "execute_trace",
    "release_trace",
}


def _is_tensor(x) -> bool:
    return type(x).__name__ == "Tensor" and hasattr(x, "shape") and hasattr(x, "dtype")


def norm(x, addrs: list, depth: int = 0):
    """a JSON-able, address-free description of an argument; addresses appended to ``addrs`` in visit order"""
    if depth > 6:
        return "..."
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if _is_tensor(x):
        try:
            a = int(x.buffer_address()) if x.is_allocated() else None
        except Exception:  # noqa: BLE001 (a host tensor / view)
            a = None
        addrs.append(a)
        try:
            mc = x.memory_config()
            mem = f"{mc.buffer_type}{'/sharded' if mc.is_sharded() else ''}"
        except Exception:  # noqa: BLE001
            mem = "host"
        return ["T", [int(v) for v in x.shape], str(x.dtype), str(x.layout), mem]
    if isinstance(x, (list, tuple)):
        return [norm(v, addrs, depth + 1) for v in x]
    if isinstance(x, dict):
        return {str(k): norm(v, addrs, depth + 1) for k, v in x.items()}
    n = type(x).__name__
    if "Semaphore" in n:
        try:
            addrs.append(int(x.address()))
        except Exception:  # noqa: BLE001
            addrs.append(id(x))
        return f"<{n}>"
    if n in ("MemoryConfig", "CoreRangeSet", "CoreCoord", "CoreRange", "DataType", "Layout", "Shape"):
        return f"<{n} {x!r}>"[:300]
    if isinstance(x, types.FunctionType):
        return f"<fn {x.__name__}>"
    return f"<{n}>"


class Recorder:
    def __init__(self, ttnn, roots=("tt/", "pf_two_node/", "moe_block", "store", "p_views")):
        self.ttnn, self.roots = ttnn, roots
        self.rows = []
        self.on = False
        self._depth = 0
        self._undo = []
        self.phase = ""

    def _caller(self):
        f = sys._getframe(2)
        first = None
        while f is not None:
            fn = f.f_code.co_filename
            if "/ttnn/ttnn/" not in fn and any(r in fn for r in self.roots):
                first = f"{os.path.basename(fn)}:{f.f_lineno}:{f.f_code.co_name}"
                break
            f = f.f_back
        return first or "?"

    def _wrap(self, name, fn):
        rec = self

        def g(*a, **k):
            if not rec.on or rec._depth:
                return fn(*a, **k)
            rec._depth += 1
            addrs = []
            args = norm(list(a), addrs)
            kw = norm(dict(k), addrs)
            caller = rec._caller()
            try:
                out = fn(*a, **k)
            finally:
                rec._depth -= 1
            oaddrs = []
            onorm = norm(out, oaddrs) if out is not None else None
            rec.rows.append(
                dict(phase=rec.phase, op=name, args=args, kw=kw, addrs=addrs, out=onorm, out_addrs=oaddrs, caller=caller)
            )
            return out

        g.__wrapped_by_argdiff__ = True
        return g

    def install(self):
        ttnn = self.ttnn
        seen = set()

        def walk(mod, prefix, level):
            if id(mod) in seen:
                return
            seen.add(id(mod))
            for n in dir(mod):
                if n.startswith("_") or n in _SKIP:
                    continue
                try:
                    v = getattr(mod, n)
                except Exception:  # noqa: BLE001
                    continue
                if inspect.isclass(v):
                    continue
                if isinstance(v, types.ModuleType):
                    if level < 2 and getattr(v, "__name__", "").startswith("ttnn") and v is not ttnn:
                        walk(v, f"{prefix}.{n}", level + 1)
                    continue
                if callable(v) and not getattr(v, "__wrapped_by_argdiff__", False):
                    try:
                        setattr(mod, n, self._wrap(f"{prefix}.{n}", v))
                        self._undo.append((mod, n, v))
                    except Exception:  # noqa: BLE001
                        pass

        walk(ttnn.experimental, "ttnn.experimental", 1)
        walk(ttnn.bringup, "ttnn.bringup", 0)
        walk(ttnn, "ttnn", 2)
        return self

    def uninstall(self):
        for mod, n, v in reversed(self._undo):
            setattr(mod, n, v)
        self._undo.clear()

    def take(self):
        r, self.rows = self.rows, []
        return r


def kept(graph) -> list:
    """graph-capture nodes -> [(type, address, size)] of buffers allocated inside the span and NOT freed in it (alive at the
    span's end: the chunk's outputs and everything that crosses chunks, i.e. what a capture would keep; Blocker 4's list)"""
    live = {}
    for node in graph or ():
        kind = node.get("node_type") if isinstance(node, dict) else None
        if kind not in ("buffer_allocate", "buffer_deallocate"):
            continue
        p = node.get("params", {})
        k = (p.get("device_id"), int(p.get("address", 0)), p.get("type"))
        if kind == "buffer_allocate":
            live[k] = int(p.get("size", 0))
        else:
            live.pop(k, None)
    return sorted({(t, a, n) for (_, a, t), n in live.items()}, key=lambda x: (str(x[0]), x[1]))


def attribute(kept_bufs: list, rows: list) -> list:
    """kept buffers -> the recorded call whose output had that address (last writer), as (type, address, size, op@caller)"""
    by = {}
    for r in rows:
        for a in r.get("out_addrs") or ():
            if a is not None:
                by[int(a)] = f"{r['op']}@{r['caller']}"
    return [(t, a, n, by.get(a, "?")) for t, a, n in kept_bufs]


def _paths(a, b, path=""):
    """leaf paths where two normalized values differ"""
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, list):
        if len(a) != len(b):
            return [(path, f"len {len(a)}", f"len {len(b)}")]
        if a and a[0] == "T" and len(a) == 5:  # a tensor: shape / dtype / layout / memory
            return [] if a == b else [(path + ".tensor", a, b)]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _paths(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _paths(a.get(k), b.get(k), f"{path}.{k}")
        return out
    return [] if a == b else [(path, a, b)]


def diff(ra: list, rb: list) -> dict:
    """two recordings of the same chunk size at two starts -> {"value": [...], "address": [...], "sequence": [...]}"""
    na, nb = [r["op"] for r in ra], [r["op"] for r in rb]
    sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
    value, address, sequence = [], [], []
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag != "equal":
            sequence.append(
                dict(
                    tag=tag,
                    a=[f"{r['op']}@{r['caller']}" for r in ra[i0:i1]][:20],
                    b=[f"{r['op']}@{r['caller']}" for r in rb[j0:j1]][:20],
                    at_a=i0,
                    at_b=j0,
                )
            )
            continue
        for i, j in zip(range(i0, i1), range(j0, j1)):
            x, y = ra[i], rb[j]
            d = _paths(x["args"], y["args"], "args") + _paths(x["kw"], y["kw"], "kw")
            if d:
                value.append(
                    dict(i=i, op=x["op"], caller=x["caller"], phase=x["phase"], diffs=[(p, a, b) for p, a, b in d][:12])
                )
            if x["addrs"] != y["addrs"]:
                bad = [k for k, (u, v) in enumerate(zip(x["addrs"], y["addrs"])) if u != v]
                address.append(dict(i=i, op=x["op"], caller=x["caller"], phase=x["phase"], slots=bad[:12]))
    return dict(value=value, address=address, sequence=sequence)


def summary(d: dict) -> dict:
    """per caller site: counts of value / address diffs (the work list)"""
    out = {}
    for kind in ("value", "address"):
        for r in d[kind]:
            k = f"{r['op']} @ {r['caller']}"
            out.setdefault(k, {"value": 0, "address": 0})[kind] += 1
    return dict(sorted(out.items(), key=lambda kv: -(kv[1]["value"] * 1000 + kv[1]["address"])))
