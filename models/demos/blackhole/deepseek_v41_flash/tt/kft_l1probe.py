# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_TAIL_L1PROBE=<json path> (process start, diagnostics only): the L1 budget of every generic_op program the process enqueues.

Per program kind (its kernel source names): static circular-buffer bytes per core (max / min over its cores, cores), and the L1 allocator at
enqueue time (host state, no device sync): lowest allocated address, allocatable base, largest free block. A program's static CBs start at the
base and must end below the lowest allocated L1 buffer, so headroom = (lowest allocated - base) - CB bytes. The worst case per kind over the run
is written at exit (and by ``dump()``). C++ device ops (moe_compute, dispatch, matmuls) are not generic_op programs: see ttnn.device.EnableMemoryReports.
"""

import atexit
import json
import os

import ttnn

_PATH = os.environ.get("DSV41_KF_TAIL_L1PROBE", "")
_ROWS = {}
_ORIG = None


def _cb_per_core(prog):
    per = {}
    for cb in prog.cbs:
        try:
            cores = ttnn.corerange_to_cores(cb.core_ranges, row_wise=True)
        except Exception:  # noqa: BLE001
            continue
        for c in cores:
            per[(c.x, c.y)] = per.get((c.x, c.y), 0) + int(cb.total_size)
    return per


def _kind(prog):
    names = []
    for k in prog.kernels:
        src = str(getattr(k, "kernel_source", ""))
        names.append(os.path.basename(src))
    return "+".join(sorted(set(names)))[:200]


def _alloc_view(md):
    mv = ttnn.get_memory_view(md, ttnn.BufferType.L1)
    lo, base = None, None
    for b in mv.block_table:
        a = int(b.get("address", 0))
        base = a if base is None else min(base, a)
        if str(b.get("allocated", "")).lower() in (
            "yes",
            "true",
            "1",
        ):  # (FreeListOpt::get_memory_block_table writes yes / no)
            lo = a if lo is None else min(lo, a)
    try:  # the allocator base (worker-L1 unreserved base): block addresses below it are base-relative
        abase = int(ttnn.get_allocator_base_address(md, ttnn.BufferType.L1))
    except Exception:  # noqa: BLE001
        abase = None
    lo_abs = None if lo is None or abase is None else (lo if lo >= abase else abase + lo)
    return dict(
        allocator_base=abase,
        lowest_alloc_abs=lo_abs,
        base=base,
        lowest_alloc=lo,
        largest_free=int(mv.largest_contiguous_bytes_free_per_bank),
        alloc=int(mv.total_bytes_allocated_per_bank),
    )


def _record(io, desc):
    md = None
    for t in io:
        try:
            md = t.device()
            break
        except Exception:  # noqa: BLE001
            continue
    progs = [desc] if isinstance(desc, ttnn.ProgramDescriptor) else []
    if not progs:
        try:
            progs = [p for _, p in desc.items()][:1]
        except Exception:  # noqa: BLE001
            progs = []
    if not progs or md is None:
        return
    p = progs[0]
    per = _cb_per_core(p)
    if not per:
        return
    v = _alloc_view(md)
    cb = max(per.values())
    room = (
        (v["lowest_alloc"] - v["base"])
        if v["lowest_alloc"] is not None and v["base"] is not None
        else v["largest_free"]
    )
    row = dict(cores=len(per), cb_max=cb, cb_min=min(per.values()), **v, headroom=room - cb)
    key = _kind(p)
    old = _ROWS.get(key)
    _ROWS[key] = (
        dict(row, calls=1)
        if old is None
        else (
            dict(row, calls=old["calls"] + 1)
            if row["headroom"] < old["headroom"]
            else dict(old, calls=old["calls"] + 1)
        )
    )


def mark(name, md, tag=""):
    """the allocator state at a named point (e.g. right before moe_compute allocates its output shard), keyed by name + tag (the arm's flags):
    the lowest live L1 allocation seen there over the run"""
    if not _PATH:
        return
    try:
        v = _alloc_view(md)
    except Exception:  # noqa: BLE001
        return
    key = f"@{name}{tag}"
    old = _ROWS.get(key)
    lo = v["lowest_alloc"] if v["lowest_alloc"] is not None else 1 << 40
    if old is None or lo < old["lowest_alloc_min"]:
        _ROWS[key] = dict(v, lowest_alloc_min=lo, headroom=lo - (v["base"] or 0), calls=(old or {}).get("calls", 0) + 1)
    else:
        old["calls"] += 1


def dump(path=None):
    path = path or _PATH
    if path:
        with open(path, "w") as f:
            json.dump(dict(sorted(_ROWS.items(), key=lambda kv: kv[1]["headroom"])), f, indent=1)


def install():
    global _ORIG
    if not _PATH or _ORIG is not None:
        return
    _ORIG = ttnn.generic_op

    def wrapped(io, desc, *a, **k):
        try:
            _record(io, desc)
        except Exception:  # noqa: BLE001 (diagnostics never break a run)
            pass
        return _ORIG(io, desc, *a, **k)

    ttnn.generic_op = wrapped
    atexit.register(dump)


install()
