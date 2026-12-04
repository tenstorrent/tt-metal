# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace (relpf/pone/audit_trace.md §12): a trace's SCRATCH against the allocator's blocks at each of its replays.

A replay writes into the addresses its capture used as scratch (buffers allocated and freed inside the capture). Those addresses were
free when the capture ended, so any buffer the allocator holds over them at a replay was allocated after the capture and is
overwritten by it: hazard <=> (allocated blocks at the replay) n (the trace's scratch ranges) != {} (same buffer type, bank
address space). No per-buffer bookkeeping beyond that.

``install()`` (PONE_TRACE_OVERLAP=log | strict; off: nothing is wrapped) wraps ttnn.begin_trace_capture / end_trace_capture /
execute_trace once for the process, so every trace is covered (P's and rel7's):
  begin    opens a graph capture (a caller's own graph capture around it, e.g. PTraceSet.capture's graph_check, nests outside);
  end      closes it: the trace's scratch = every buffer_allocate node freed in the span, [address, address + max_size_per_bank)
           (the per-bank reservation: exact for interleaved, an upper bound for sharded), with its allocating op;
  execute  first reads ttnn.get_memory_view(device, DRAM / L1 / L1_SMALL).block_table (block addresses are relative to the
           allocator's base: ttnn.get_allocator_base_address is added; checked once against a probe buffer) and reports every
           allocated block overlapping the trace's scratch; strict raises before the replay.
``declare_keeps(tid, ranges, why)`` (route 4): an owner's buffers kept by its capture and consumed inside each of its replays, validated
against what the capture kept; such a block under another trace's replay is counted (known_keep_hits), not reported.
Diagnostic only (a memory view per replay): never on by default."""

from __future__ import annotations

import os

BUFFER_TYPES = {"0": "DRAM", "1": "L1", "3": "L1_SMALL"}  # (BufferType enum values in the graph nodes' "buffer_type")
_STATE = {"installed": False, "scratch": {}, "open": [], "reports": [], "checks": 0, "base": {}, "probe": None}


def mode() -> str:
    v = os.environ.get("PONE_TRACE_OVERLAP", "off")
    assert v in ("off", "log", "strict"), f"PONE_TRACE_OVERLAP={v}"
    return v


def _op_of(graph, idx: int) -> str:
    """the op chain a graph node belongs to, outermost first ("ttnn::slice > tt::tt_metal::create_device_tensor"): the enclosing
    function_start nodes found walking back, each at a lower stacking level than the last (at most 4)"""
    node = graph[idx] if isinstance(graph[idx], dict) else {}
    want = int(node.get("stacking_level", 0) or 0)
    chain = []
    for j in range(idx - 1, -1, -1):
        n = graph[j]
        if not isinstance(n, dict) or n.get("node_type") != "function_start":
            continue
        lvl = int(n.get("stacking_level", 0) or 0)
        if lvl <= want and (not chain or lvl < want):
            chain.append(str(n.get("params", {}).get("name", "?")))
            want = lvl
            if lvl <= 0:
                break
    return " > ".join(reversed(chain[:4])) if chain else "?"


def scratch_of(graph) -> list:
    """graph-capture nodes -> [{type, lo, hi, device, op}]: the buffers allocated AND freed inside the span (bank address
    ranges [address, address + max_size_per_bank)); one entry per (type, lo, hi, device) (re-allocations of a range merged)
    """
    live, out, seen = {}, [], set()
    for idx, node in enumerate(graph or ()):
        if not isinstance(node, dict):
            continue
        kind = node.get("node_type")
        if kind not in ("buffer_allocate", "buffer_deallocate"):
            continue
        p = node.get("params", {})
        t = BUFFER_TYPES.get(str(p.get("buffer_type")))
        if t is None:
            continue
        addr = int(p.get("address", 0))
        key = (p.get("device_id"), t, addr)
        if kind == "buffer_allocate":
            size = int(p.get("max_size_per_bank") or p.get("size") or 0)
            live[key] = (size, idx)
            continue
        hit = live.pop(key, None)
        if hit is None:  # (a buffer allocated before the span, freed in it: its range was the caller's, not scratch)
            continue
        size, i0 = hit
        k2 = (t, addr, addr + size, p.get("device_id"))
        if size and k2 not in seen:
            seen.add(k2)
            out.append(dict(type=t, lo=addr, hi=addr + size, device=p.get("device_id"), op=_op_of(graph, i0)))
    return out


def kept_of(graph) -> list:
    """graph-capture nodes -> [{type, lo, hi, device, op}]: the buffers allocated inside the span and NOT freed in it (alive after
    the capture: under TRACE_SAFE only the caller's outputs may be; anything else is a leak whose address a replay owns)
    """
    live = {}
    for idx, node in enumerate(graph or ()):
        if not isinstance(node, dict) or node.get("node_type") not in ("buffer_allocate", "buffer_deallocate"):
            continue
        p = node.get("params", {})
        t = BUFFER_TYPES.get(str(p.get("buffer_type")))
        if t is None:
            continue
        addr = int(p.get("address", 0))
        key = (p.get("device_id"), t, addr)
        if node["node_type"] == "buffer_allocate":
            live[key] = (int(p.get("max_size_per_bank") or p.get("size") or 0), idx)
        else:
            live.pop(key, None)
    out = []
    for (dev, t, addr), (size, idx) in sorted(live.items(), key=lambda kv: (str(kv[0][1]), kv[0][2])):
        if (t, addr) in {
            (x["type"], x["lo"]) for x in out
        }:  # (one entry per range: the mesh's devices allocate in lock-step)
            continue
        out.append(dict(type=t, lo=addr, hi=addr + size, device=dev, op=_op_of(graph, idx)))
    return out


def blocks_of(table, base: int = 0) -> list:
    """a memory view's block_table -> [(lo, hi)] of the allocated blocks, absolute (+ the allocator's base)"""
    out = []
    for b in table or ():
        if str(b.get("allocated", "")).lower() not in ("yes", "true", "1"):
            continue
        lo = int(b["address"]) + int(base)
        out.append((lo, lo + int(b["size"])))
    return sorted(out)


def overlaps(scratch, blocks_by_type) -> list:
    """[(scratch entry, (lo, hi) of the allocated block)] for every allocated block overlapping a scratch range of its type"""
    out = []
    for s in scratch:
        for lo, hi in blocks_by_type.get(s["type"], ()):
            if lo < s["hi"] and s["lo"] < hi:
                out.append((s, (lo, hi)))
    return out


def _views(ttnn, device) -> dict:
    out = {}
    for name in ("DRAM", "L1", "L1_SMALL"):
        bt = getattr(ttnn.BufferType, name, None)
        if bt is None:
            continue
        try:
            view = ttnn.get_memory_view(device, bt)
        except Exception:  # noqa: BLE001 (a type this device has no allocator for)
            continue
        base = _STATE["base"].get(name)
        if base is None:
            try:
                base = int(ttnn.get_allocator_base_address(device, bt))
            except Exception:  # noqa: BLE001
                base = 0
            _STATE["base"][name] = base
        out[name] = blocks_of(view.block_table, base)
    return out


def probe(ttnn, device) -> bool:
    """once: a DRAM buffer's address must fall inside one allocated block of the view (the base offset is right)"""
    if _STATE["probe"] is not None:
        return _STATE["probe"]
    t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    a = int(t.buffer_address())
    ok = any(lo <= a < hi for lo, hi in _views(ttnn, device).get("DRAM", ()))
    ttnn.deallocate(t)
    _STATE["probe"] = ok
    return ok


def report(tid, scratch, hits, log=print) -> dict:
    r = dict(
        trace=str(tid),
        n=len(hits),
        hits=[
            dict(type=s["type"], scratch=[s["lo"], s["hi"]], scratch_op=s["op"], block=[lo, hi])
            for s, (lo, hi) in hits[:20]
        ],
    )
    _STATE["reports"].append(r)
    log(f"PONE_TRACE_OVERLAP {r}")
    return r


def _key3(e) -> tuple:
    if isinstance(e, dict):
        return (str(e.get("type", "DRAM")), int(e["lo"]), int(e["hi"]))
    return (str(e[0]), int(e[1]), int(e[2]))


def declare_keeps(tid, entries, why: str = "", log=None) -> dict:
    """Known keeps (route 4 for rel8's gate, coordinator 12-04; the store's rebuild traces): a trace's buffers allocated in its capture
    and alive after it that their owner declares written AND read inside each replay of that trace (never read after another trace's
    replay), so another trace's replay overwriting them is benign. Called right after the capture (end_trace_capture has recorded what
    it kept). ``entries``: (type, lo, hi) tuples or dicts with type / lo / hi (+ reader, label, ...: logged), the same bank ranges as
    kept_of: [address, address + max_size_per_bank). Validated against the logger's own kept list for ``str(tid)``: only ranges both
    declared and observed become known keeps; a range observed but not declared stays a hazard (PONE_TRACE_KEPT as before), one declared
    but not observed is ignored, both logged once (PONE_TRACE_KEEPS). At another trace's replay an allocated block that IS a known keep
    is counted in known_keep_hits instead of being reported; any other block over the scratch is still a hazard. Contract: a declared
    keep stays allocated until its trace is released (release_trace / a new capture under the same id drops it) or drop_keeps(tid).
    -> dict(trusted, undeclared, unobserved) (lists of (type, lo, hi))."""
    t = str(tid)
    log = log or _STATE.get("log") or print  # (the installed logger's sink)
    extra = {}
    for e in entries or ():
        k = _key3(e)
        extra[k] = {kk: vv for kk, vv in e.items() if kk not in ("type", "lo", "hi")} if isinstance(e, dict) else {}
    declared = set(extra)
    seen = [v for (d, tt), v in _STATE.get("kept", {}).items() if tt == t]
    observed = {(x["type"], x["lo"], x["hi"]) for v in seen for x in v}
    trusted = sorted(declared & observed) if seen else []
    out = dict(
        trusted=trusted,
        undeclared=sorted(observed - declared),
        unobserved=sorted(declared - observed) if seen else sorted(declared),
    )
    drop_keeps(t)
    known = _STATE.setdefault("known", {})
    for k in trusted:
        known[k] = dict(extra[k], trace=t, why=str(why))
    decl = _STATE.setdefault("declared", {})
    decl[t] = dict(declared=len(declared), trusted=len(trusted), undeclared=len(out["undeclared"]), observed=bool(seen))
    log(
        f"PONE_TRACE_KEEPS trace {t}: {len(trusted)} known keep(s) of {len(declared)} declared ({why}); "
        + (
            f"undeclared {out['undeclared'][:8]}, unobserved {out['unobserved'][:8]}"
            if seen
            else "the capture was not observed (logger off or installed after it): none trusted"
        )
    )
    return out


def drop_keeps(tid) -> None:
    """the known keeps of trace ``tid`` dropped (its keeps freed, or the trace released / re-captured)"""
    t = str(tid)
    known = _STATE.get("known", {})
    for k in [k for k, v in known.items() if v["trace"] == t]:
        del known[k]


def install(ttnn=None, log=print) -> bool:
    """wrap ttnn's trace entry points once (PONE_TRACE_OVERLAP log | strict). -> True when installed."""
    if _STATE["installed"] or mode() == "off":
        return _STATE["installed"]
    if ttnn is None:
        import ttnn as _t

        ttnn = _t
    begin, end, execute = ttnn.begin_trace_capture, ttnn.end_trace_capture, ttnn.execute_trace

    def begin_trace_capture(device, *a, **k):
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        _STATE["open"].append(device)
        try:
            return begin(device, *a, **k)
        except BaseException:
            _STATE["open"].pop()
            ttnn.graph.end_graph_capture()
            raise

    def end_trace_capture(device, tid, *a, **k):
        try:
            return end(device, tid, *a, **k)
        finally:
            if _STATE["open"]:
                _STATE["open"].pop()
                graph = ttnn.graph.end_graph_capture()
                _STATE["scratch"][(id(device), str(tid))] = scratch_of(graph)
                drop_keeps(tid)  # (a new capture under this id: the old trace's known keeps are gone)
                kept = kept_of(graph)
                _STATE.setdefault("kept", {})[(id(device), str(tid))] = kept
                if kept:
                    log(
                        f"PONE_TRACE_KEPT trace {tid}: {len(kept)} buffer(s) allocated in the capture and alive after it: {kept[:12]}"
                    )

    def execute_trace(device, tid, *a, **k):
        sc = _STATE["scratch"].get((id(device), str(tid)))
        if (sc or _STATE.get("kept", {}).get((id(device), str(tid)))) and not _STATE.get("disabled"):
            try:  # (a device without memory views, or a probe that fails: the check is off, the run goes on; said once)
                if _STATE["probe"] is None and not probe(ttnn, device):
                    raise RuntimeError("probe: a DRAM buffer's address is in no allocated block (base offset wrong)")
                blocks = _views(ttnn, device)
            except Exception as e:  # noqa: BLE001
                _STATE["disabled"] = f"{type(e).__name__}: {str(e)[:200]}"
                log(f"PONE_TRACE_OVERLAP disabled: {_STATE['disabled']}")
                return execute(device, tid, *a, **k)
            _STATE["checks"] += 1
            # (the trace writes its kept buffers' ranges too: they count as its footprint; a block that is exactly one of them is
            # taken to be that buffer, still alive (its own memory, reported once as PONE_TRACE_KEPT); any other block over them is a
            # hazard like one over the scratch)
            kept = _STATE.get("kept", {}).get((id(device), str(tid)), ())
            own = {(x["type"], x["lo"], x["hi"]) for x in kept}
            hits = [
                (sx, b)
                for sx, b in overlaps(list(sc or ()) + list(kept), blocks)
                if (sx["type"], b[0], b[1]) not in own
            ]
            # (route 4: a block that IS another trace's validated known keep (declare_keeps): overwritten by this replay, benign by its
            # owner's contract (written and read inside its own trace's replays); counted, not reported)
            known = _STATE.get("known", {})
            kh = [(sx, b) for sx, b in hits if (sx["type"], b[0], b[1]) in known]
            if kh:
                hits = [(sx, b) for sx, b in hits if (sx["type"], b[0], b[1]) not in known]
                _STATE["known_keep_hits"] = _STATE.get("known_keep_hits", 0) + len(kh)
            if hits:
                report(tid, sc, hits, log)
                if mode() == "strict":
                    raise RuntimeError(
                        f"PONE_TRACE_OVERLAP: trace {tid}: {len(hits)} allocated block(s) over its scratch"
                    )
        return execute(device, tid, *a, **k)

    ttnn.begin_trace_capture, ttnn.end_trace_capture, ttnn.execute_trace = (
        begin_trace_capture,
        end_trace_capture,
        execute_trace,
    )
    release = getattr(ttnn, "release_trace", None)
    if release is not None:

        def release_trace(device, tid, *a, **k):
            drop_keeps(tid)  # (a released trace's keeps may be freed and their addresses reused)
            return release(device, tid, *a, **k)

        ttnn.release_trace = release_trace
    _STATE["installed"], _STATE["log"] = True, log
    log(f"PONE_TRACE_OVERLAP installed ({mode()})")
    return True


def summary() -> dict:
    return dict(
        checks=_STATE["checks"],
        traces=len(_STATE["scratch"]),
        scratch_ranges=sum(len(v) for v in _STATE["scratch"].values()),
        reports=len(_STATE["reports"]),
        overlaps=sum(r["n"] for r in _STATE["reports"]),
        probe=_STATE["probe"],
        disabled=_STATE.get("disabled"),
        kept={
            k[1]: [(x["type"], x["lo"], x["hi"] - x["lo"], x["op"]) for x in v]
            for k, v in _STATE.get("kept", {}).items()
            if v
        },
        known_keeps=len(_STATE.get("known", {})),
        known_keep_hits=_STATE.get("known_keep_hits", 0),
        declared=dict(_STATE.get("declared", {})),
    )
