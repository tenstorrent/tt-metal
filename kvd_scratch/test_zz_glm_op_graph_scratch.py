# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SCRATCH (not for commit): GLM-5.3 real-data op graph (full / shared layer) with each op's traced cost; the overlap
regions (top-k || gather, sparse SDPA || pre-send) are measured as units (each side alone and both). Based on the K3.1
harness. Op graph of one sparse-MLA forward with each op's traced host cost.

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
    GATE_CASES,
    REAL_DATA_CASES,
    REAL_DATA_LAYERS,
    RealData,
    build_sparse_perf_case,
    real_data_params,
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


def _region_measure(rec, name, fn, attach, detach):
    try:
        rec.groups[name] = rec.measure(fn, attach=attach, detach=detach)
    except Exception as e:
        rec.groups[name] = {"error": repr(e)[:300]}


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    "mesh_device, device_params, variant, case_name, layer, data",
    real_data_params(),
    indirect=["mesh_device", "device_params", "variant"],
)
def test_glm_op_graph(request, mesh_device, device_params, variant, case_name, layer, data, config_only):
    real_data = RealData(REAL_DATA_LAYERS[layer])
    if reason := real_data.missing():
        pytest.skip(reason)
    cache, shared_layer = REAL_DATA_CASES[data], GATE_CASES[case_name][1]
    case = build_sparse_perf_case(
        mesh_device,
        variant,
        config_only,
        cache=cache,
        chunk=BOX.chunk,
        topology=per_axis_topology(device_params["fabric_config"]),
        shared_layer=shared_layer,
        sp_axis=BOX.sp_axis,
        real_data=real_data,
    )
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    mla = case.mla
    sync = lambda: ttnn.synchronize_device(mesh_device)
    step = lambda: case.forward(cache)
    attach, detach = mla.set_trace_controller, lambda: mla.set_trace_controller(None)
    for _ in range(5):
        free(step())
        sync()
    tag = f"{case_name} {layer} {data}"

    with TracedStep(mesh_device, step, attach=attach, detach=detach) as t:
        t.capture()
        fwd = []
        for _ in range(10):
            sync()
            t0 = time.perf_counter()
            t.replay()
            fwd.append((time.perf_counter() - t0) * 1e3)
    print(f"\nOPGRAPH {tag} forward traced min {min(fwd):.3f} med {statistics.median(fwd):.3f} ms")

    rec = Recorder(mesh_device, None)
    tiny = ttnn.from_torch(torch.ones(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    floor = rec.measure(lambda: ttnn.multiply(tiny, tiny))
    print(f"OPGRAPH floor {floor}")

    orig_mgr = mla._sub_device_manager
    orig_overlap = getattr(mla, "_select_and_gather_overlapped", None)
    orig_beside = mla._beside_prefetch

    def hooked_mgr(manager_id):
        mgr = orig_mgr(manager_id)

        class _Ctx:
            def __enter__(s):
                r = mgr.__enter__()
                rec.in_group = rec.in_group or f"subdevice_{manager_id}"
                return r

            def __exit__(s, *e):
                rec.in_group = None
                return mgr.__exit__(*e)

        return _Ctx()

    def hooked_overlap(**kw):
        res = mla._sparse_mla_overlap
        was_on, rec.on = rec.on, False

        def topk():
            return mla._indexer.select_local(
                kw["selection_state"],
                subdevice_id=res.topk_subdevice_id,
                sub_core_grids=res.topk_core_grid,
                dram_read_noc=ttnn.NOC.NOC_0,
            )

        def gather():
            mla._gather_kvpe_prefix(
                kw["kvpe_cache"],
                kw["cache_batch_idx"],
                kw["populated_global"],
                block_cyclic_chunk_local=kw["seq_len_local"],
                overlap_resources=res,
                metadata=kw.get("metadata"),
            )

        def region(do_topk, do_gather):
            def s():
                out = None
                with orig_mgr(res.manager_id):
                    if do_topk:
                        out = topk()
                    if do_gather:
                        gather()
                return out

            return s

        sync()
        for name, (a, b) in {"topk": (True, False), "gather": (False, True), "topk||gather": (True, True)}.items():
            _region_measure(rec, name, region(a, b), attach, detach)
        rec.on = was_on
        rec.in_group = "topk||gather"
        try:
            return orig_overlap(**kw)
        finally:
            rec.in_group = None

    def hooked_beside(prefetch, attention):
        if not rec.on:
            return orig_beside(prefetch, attention)
        was_on, rec.on = rec.on, False
        mgr_id = mla._push_prefetch_manager

        def region(do_attn, do_pre):
            def s():
                out = None
                with orig_mgr(mgr_id):
                    if do_attn:
                        out = attention()
                    if do_pre:
                        prefetch()
                return out

            return s

        sync()
        for name, (a, b) in {
            "attention": (True, False),
            "presend": (False, True),
            "attention||presend": (True, True),
        }.items():
            _region_measure(rec, name, region(a, b), attach, detach)
        rec.on = was_on
        rec.in_group = "attention||presend"
        try:
            return orig_beside(prefetch, attention)
        finally:
            rec.in_group = None

    if orig_overlap is not None:
        mla._select_and_gather_overlapped = hooked_overlap
    mla._beside_prefetch = hooked_beside
    mla._sub_device_manager = hooked_mgr
    _wrap(rec, ttnn, "ttnn.", set())
    try:
        sync()
        rec.on = True
        out = step()
        rec.on = False
        sync()
        free(out)
    finally:
        rec.on = False
        _unwrap(ttnn, set())
        if orig_overlap is not None:
            mla._select_and_gather_overlapped = orig_overlap
        mla._beside_prefetch = orig_beside
        mla._sub_device_manager = orig_mgr

    ops = []
    for e in rec.ops:
        e.pop("_keep")
        ops.append(e)
    summary = {
        "case": case_name,
        "layer": layer,
        "data": data,
        "box": BOX.name,
        "mesh": list(BOX.mesh),
        "chunk": BOX.chunk,
        "cache": cache,
        "transport": "dispatch" if os.environ.get("SPARSE_MLA_KVD_SPIKE") == "1" else "push",
        "forward_traced_ms": {"min": min(fwd), "med": statistics.median(fwd)},
        "floor_1op": floor,
        "regions": rec.groups,
        "ops": ops,
    }
    print(f"OPGRAPH {tag}: {len(ops)} ops, regions {json.dumps(rec.groups, default=str)[:600]}")
    for e in ops:
        tr = e.get("traced") or {}
        print(f"OPGRAPH {tag} {e['op']:55s} inc {tr.get('inc', float('nan')):7.3f} {e['group'] or ''} {e['site'][:1]}")
    out_dir = os.environ.get("OPGRAPH_OUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"opgraph_{case_name}_{layer}_{data}.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
