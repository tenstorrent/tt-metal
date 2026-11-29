# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SCRATCH (not for commit): op graph of one sparse-MLA forward with each op's traced host cost.

Whole forward: min of 10 trace replays through sync. Then one eager forward with every top-level ttnn call hooked:
each call outside a sub-device manager is first traced alone (its live inputs, 1 compile run, capture, 20 replays
through sync) and then run for real. The overlap region (top-k || KVPE gather on sub-devices) is traced as a unit
(top-k alone, gather alone, both) and its inner calls are only recorded. A trivial 1-tile op gives the per-replay
floor. Writes JSON to OPGRAPH_OUT (dir)."""

import dataclasses
import json
import os
import statistics
import sys
import time
import types

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    SCENARIO_CACHE_TOKENS,
    build_sparse_perf_case,
    gate_params,
)
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

REPLAYS = 20
K = 6
_NO_MEASURE = {
    "deallocate",
    "synchronize_device",
    "tracy_message",
    "get_device_tensors",
    "is_tensor_storage_on_device",
    "to_torch",
    "from_torch",
    "from_device",
    "get_fabric_config",
}


def _tensors(obj, out, depth=0):
    if depth > 4:
        return out
    if isinstance(obj, ttnn.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _tensors(o, out, depth + 1)
    elif isinstance(obj, dict):
        for o in obj.values():
            _tensors(o, out, depth + 1)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _tensors(getattr(obj, f.name), out, depth + 1)
    return out


def _on_device(t):
    try:
        return ttnn.is_tensor_storage_on_device(t)
    except Exception:
        return False


def _addr(t):
    try:
        return t.buffer_address()
    except Exception:
        return None


def _desc(t):
    try:
        mc = t.memory_config()
        buf = str(mc.buffer_type).split(".")[-1]
        lay = str(mc.memory_layout).split(".")[-1]
    except Exception:
        buf = lay = "?"
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).split(".")[-1],
        "layout": str(t.layout).split(".")[-1],
        "buf": buf,
        "mem": lay,
    }


def _call_site():
    """Model frames (innermost first) that led to this call."""
    f, frames = sys._getframe(2), []
    while f is not None and len(frames) < 6:
        fn = f.f_code.co_filename
        if "/deepseek_v3_d_p/tt/" in fn:
            frames.append(f"{os.path.basename(fn)}:{f.f_code.co_name}:{f.f_lineno}")
        if "/tests/" in fn and frames:
            break
        f = f.f_back
    return frames


class Recorder:
    def __init__(self, mesh_device, floor_fn):
        self.mesh_device = mesh_device
        self.on = False
        self.depth = 0
        self.in_group = None
        self.ops = []
        self.groups = {}

    def measure(self, fn, attach=None, detach=None):
        """Traced host ms of fn() once, and the in-trace cost of one more launch: (T_hi - T_lo) / (hi - lo), T_n = one
        replay of a trace holding fn n times back to back. Both counts sit above the ~0.1 ms replay+sync latency, which
        hides smaller device work."""
        one = self.measure_k(fn, 1, attach, detach)
        lo, hi = (2, 4) if one["min"] > 0.3 else (24, 48)
        try:
            a = self.measure_k(fn, lo, attach, detach)
            b = self.measure_k(fn, hi, attach, detach)
        except Exception as e:
            return {**one, "error_k": repr(e)[:200]}
        return {
            "min": one["min"],
            "med": one["med"],
            "lo": lo,
            "hi": hi,
            "t_lo": a["min"],
            "t_hi": b["min"],
            "inc": (b["min"] - a["min"]) / (hi - lo),
            "inc_med": (b["med"] - a["med"]) / (hi - lo),
        }

    def measure_k(self, fn, k, attach=None, detach=None):
        sync = lambda: ttnn.synchronize_device(self.mesh_device)

        def step():
            if k == 1:
                return fn()
            for _ in range(k):
                free(fn())  # freed inside the trace: memory stays at one copy

        with TracedStep(self.mesh_device, step, attach=attach, detach=detach) as t:
            t.capture()
            xs = []
            for _ in range(REPLAYS):
                sync()
                t0 = time.perf_counter()
                t.replay()
                xs.append((time.perf_counter() - t0) * 1e3)
        return {"min": min(xs), "med": statistics.median(xs)}


class _Hook:
    def __init__(self, rec, name, fn):
        self._rec, self._name, self._fn = rec, name, fn

    def __getattr__(self, a):
        return getattr(self._fn, a)

    def __call__(self, *a, **k):
        rec = self._rec
        if not rec.on or rec.depth:
            rec.depth += 1
            try:
                return self._fn(*a, **k)
            finally:
                rec.depth -= 1
        rec.depth += 1
        try:
            ins = [t for t in _tensors((a, k), []) if _on_device(t)]
        finally:
            rec.depth -= 1
        short = self._name.split(".")[-1]
        entry = {
            "op": self._name,
            "site": _call_site(),
            "in_ids": [id(t) for t in ins],
            "in_desc": [_desc(t) for t in ins],
            "group": rec.in_group,
        }
        only = os.environ.get("OPGRAPH_ONLY")
        if ins and short not in _NO_MEASURE and rec.in_group is None and (not only or only in self._name):
            in_addrs = {_addr(t) for t in ins}

            def step():
                r = self._fn(*a, **k)
                # Keep inputs, preallocated outputs and views alive: free only fresh buffers.
                fresh = [t for t in _tensors(r, []) if _addr(t) not in in_addrs]
                return fresh

            rec.depth += 1
            try:
                ttnn.synchronize_device(rec.mesh_device)
                entry["traced"] = rec.measure(step)
            except Exception as e:
                entry["error"] = repr(e)[:300]
            finally:
                rec.depth -= 1
        rec.depth += 1
        try:
            r = self._fn(*a, **k)
        finally:
            rec.depth -= 1
        outs = _tensors(r, [])
        rec.depth += 1
        try:
            entry["out_desc"] = [_desc(t) for t in outs if _on_device(t)]
        finally:
            rec.depth -= 1
        entry["out_ids"] = [id(t) for t in outs]
        entry["_keep"] = (ins, outs)  # keep ids unique
        if ins or outs:
            rec.ops.append(entry)
        return r


def _wrap(rec, mod, prefix, seen):
    if id(mod) in seen:
        return
    seen.add(id(mod))
    for n in dir(mod):
        if n.startswith("_"):
            continue
        try:
            o = getattr(mod, n)
        except Exception:
            continue
        if isinstance(o, types.ModuleType):
            if o.__name__.startswith("ttnn") and prefix.count(".") < 3:
                _wrap(rec, o, f"{prefix}{n}.", seen)
            continue
        if isinstance(o, type) or not callable(o) or isinstance(o, _Hook):
            continue
        try:
            setattr(mod, n, _Hook(rec, prefix + n, o))
        except Exception:
            pass


def _unwrap(mod, seen):
    if id(mod) in seen:
        return
    seen.add(id(mod))
    for n in dir(mod):
        try:
            o = getattr(mod, n)
        except Exception:
            continue
        if isinstance(o, _Hook):
            setattr(mod, n, o._fn)
        elif isinstance(o, types.ModuleType) and o.__name__.startswith("ttnn"):
            _unwrap(o, seen)


def _named_tensors(mla):
    names = {}
    for k, v in vars(mla).items():
        for t in _tensors(v, []):
            names.setdefault(id(t), f"mla.{k}")
    for sub in ("_indexer", "tt_ccl"):
        obj = getattr(mla, sub, None)
        if obj is None:
            continue
        for k, v in vars(obj).items():
            for t in _tensors(v, []):
                names.setdefault(id(t), f"{sub}.{k}")
    return names
