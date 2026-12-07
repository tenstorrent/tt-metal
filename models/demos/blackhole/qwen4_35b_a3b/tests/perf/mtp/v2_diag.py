"""Audit-2 F2 diagnostic of the V2 round (report only, no gate): does anything get allocated in L1 around a trace capture and stay alive at a replay, and does anything write outside its allocation?

Instruments (``run_g1 --canary``; the first two are from the hcdense ring rung ``hcdense/ring_rl1.py``):
  * the trace-allocation tracker: the process must be started with ``TT_METAL_TRACE_ALLOC_TRACKING=1``; the shared report-only ``Tracker`` counts the unsafe buffers at every replay instead of raising;
    ``AllocLog`` adds, for every buffer the tracker flags, the shape / dtype / layout / memory config / Python stack (top 6 frames) of its ``ttnn.allocate_tensor_on_device`` call (row ``v2_tracker_detail``).
  * the PRE-capture L1 canary (``arm`` / ``check``, row ``v2_canary``): one 6,144 B page (the size of one absorbed R') on every L1 bank, allocated right after the model build and BEFORE the first capture, so the captured
    intermediates are placed around it. After the cell's replays it must be intact; ``intact`` False = something wrote outside its allocation (the informative test, a real finding).
  * the POST-capture canary (``v2_canary``, row ``v2_canary_post``): allocated after the cell, replayed over. It lands in the L1 range the captured transients were assigned at capture time, so it is overwritten BY
    DESIGN whenever the trace has transient L1 tensors there: a guaranteed positive, kept only to size that range (``lowest_before`` / ``lowest_after``), never read as a defect.
"""
from __future__ import annotations

import gc
import re
import traceback

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense import ring_rl1 as R

_TRACKER: list = []
_DETAIL: dict = {}  # label -> {buffer id: info}, filled by the tracker hook below
_BUF = re.compile(r"Buffer (\d+) \[op: ([^\]]+)\]")


class AllocLog:
    """Shape / dtype / layout / memory config / stack of every ``ttnn.allocate_tensor_on_device`` made from the first ``begin_trace_capture`` on (phase ``during`` a capture, ``after`` it),
    keyed by buffer unique id: the tracker reports only ids and op names."""

    def __init__(self):
        import ttnn

        self.info, self.phase = {}, None
        self._alloc, self._begin, self._end = (
            ttnn.allocate_tensor_on_device,
            ttnn.begin_trace_capture,
            ttnn.end_trace_capture,
        )
        ttnn.allocate_tensor_on_device, ttnn.begin_trace_capture, ttnn.end_trace_capture = (
            self.allocate,
            self.begin,
            self.end,
        )

    def begin(self, *a, **k):
        self.phase = "during"
        return self._begin(*a, **k)

    def end(self, *a, **k):
        self.phase = "after"
        return self._end(*a, **k)

    def allocate(self, *a, **k):
        t = self._alloc(*a, **k)
        if self.phase is not None:
            try:
                stack = [
                    f"{f.filename.split('qwen4_35b_a3b/')[-1]}:{f.lineno} {f.name}"
                    for f in traceback.extract_stack(limit=8)[:-1]
                ][-6:]
                self.info[t.buffer_unique_id()] = dict(
                    phase=self.phase,
                    shape=list(t.shape),
                    dtype=str(t.dtype),
                    layout=str(t.layout),
                    memory_config=str(t.memory_config()),
                    stack=stack,
                )
            except Exception as e:  # a diagnostic never breaks the run
                self.info[("err", len(self.info))] = dict(error=repr(e))
        return t


def _holders(obj, limit: int = 4, skip=()) -> list[str]:
    """Who references ``obj``: ``Owner.attr`` for an instance attribute or a dict value, ``list[n]`` / ``tuple[n]`` / the type name otherwise (one level, cheap; frames and the ``skip`` lists skipped)."""
    out = []
    for r in gc.get_referrers(obj):
        if type(r).__name__ in ("frame", "cell") or any(r is x for x in skip):
            continue
        if isinstance(r, dict):
            keys = [str(k) for k, v in r.items() if v is obj][:2]
            owner = next((type(o).__name__ for o in gc.get_referrers(r) if getattr(o, "__dict__", None) is r), "dict")
            out.append(f"{owner}.{'/'.join(keys)}")
        elif isinstance(r, (list, tuple)):
            out.append(f"{type(r).__name__}[{len(r)}]")
        else:
            names = [str(k) for k, v in getattr(r, "__dict__", {}).items() if v is obj][:2]
            out.append(f"{type(r).__name__}.{'/'.join(names)}" if names else type(r).__name__)
    return out[:limit]


def _find_live(bid: int, tensor_type=None) -> dict | None:
    """Shape / dtype / layout / memory config / holders of the LIVE Python ``ttnn.Tensor`` whose buffer id is ``bid`` (a flagged buffer the allocation log did not see: C++-side allocations, e.g. an op's
    output).  One ``gc`` scan, run once per distinct flagged id.  None when no Python tensor holds the buffer (C++-owned, or already released).
    """
    if tensor_type is None:
        import ttnn

        tensor_type = ttnn.Tensor
    objs = gc.get_objects()
    for o in objs:
        if not isinstance(o, tensor_type):
            continue
        try:
            if o.buffer_unique_id() != bid:
                continue
            return dict(
                live=True,
                shape=list(o.shape),
                dtype=str(o.dtype),
                layout=str(o.layout),
                memory_config=str(o.memory_config()),
                holders=_holders(o, skip=(objs,)),
            )
        except Exception:  # host tensors, deallocated ones: not this buffer
            continue
    return None


def _frames(tb: str, n: int = 8) -> list[str]:
    """The last ``n`` ``File "...", line N, in f`` frames of a formatted Python stack, paths cut to the package."""
    out = []
    for line in tb.splitlines():
        m = re.match(r'\s*File "([^"]+)", line (\d+), in (\S+)', line)
        if m:
            out.append(f"{m[1].split('qwen4_35b_a3b/')[-1]}:{m[2]} {m[3]}")
    return out[-n:]


def _detail_hook(alloc):
    """Wrap the real verify_before_replay (BEFORE ``R.Tracker`` swallows its error) to keep the flagged buffers' ``AllocLog`` records per tracker label."""
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker as T

    orig = T.verify_before_replay.__func__

    def wrapped(cls, mesh_device, trace_id):
        diag = cls._diagnostics_enabled
        cls._diagnostics_enabled = False  # TT_METAL_TRACE_ALLOC_TRACEBACKS=1 still fills ``cls._tracebacks``; its referrer pass (a gc scan per flagged replay) is skipped
        try:
            orig(cls, mesh_device, trace_id)
        except RuntimeError as ex:
            label = _TRACKER[0].cur if _TRACKER else None
            seen = _DETAIL.setdefault(label, {})
            for bid, op in _BUF.findall(str(ex)):
                if int(bid) not in seen and len(seen) < 24:
                    info = alloc.info.get(int(bid))
                    if info is None:  # allocated outside the Python entry point: find the live tensor instead
                        info = dict(
                            note="not allocated through ttnn.allocate_tensor_on_device after a capture began",
                            **(_find_live(int(bid)) or dict(live=False)),
                        )
                    tb = cls._tracebacks.get(int(bid))
                    if (
                        tb
                    ):  # the tracker's own allocation stack (TRACEBACKS=1): the Python frames of the op that allocated it
                        info = dict(info, alloc_stack=_frames(tb))
                    seen[int(bid)] = dict(op=op, **info)
            raise
        finally:
            cls._diagnostics_enabled = diag

    T.verify_before_replay = classmethod(wrapped)


def tracker():
    """The report-only tracker (one per process: it patches the tracker class), or None when the process was not started with ``TT_METAL_TRACE_ALLOC_TRACKING=1``."""
    from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING

    if not TRACE_ALLOC_TRACKING:
        return None
    if not _TRACKER:
        _detail_hook(AllocLog())  # first, so that R.Tracker's ``orig`` is the wrapped function
        _TRACKER.append(R.Tracker())
    return _TRACKER[0]


def _canary_alloc(mesh, nbytes):
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker

    import ttnn

    grid = mesh.compute_with_storage_grid_size()
    banks = grid.x * grid.y
    pat = R.canary_pattern(banks, nbytes)
    low0 = mesh.lowest_occupied_compute_l1_address()
    can = ttnn.from_torch(
        pat,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    low1 = mesh.lowest_occupied_compute_l1_address()
    TraceAllocationTracker.acknowledge_corruptible(
        can
    )  # no-op unless tracking is on: the canary is the one buffer meant to be at risk
    return dict(can=can, pat=pat, banks=banks, nbytes=nbytes, lowest_before=low0, lowest_after=low1)


def _canary_read(c: dict) -> dict:
    import ttnn

    out = R.canary_bad([ttnn.to_torch(t) for t in ttnn.get_device_tensors(c["can"])], c["pat"])
    out.update(
        banks=c["banks"], bytes_per_bank=c["nbytes"], lowest_before=c["lowest_before"], lowest_after=c["lowest_after"]
    )
    ttnn.deallocate(c["can"])
    return out


def arm(mesh, nbytes: int = R.CANARY_BYTES) -> dict:
    """The PRE-capture canary: call right after the model build and BEFORE the first trace capture (see the module docstring)."""
    return _canary_alloc(mesh, nbytes)


def check(armed: dict) -> dict:
    """After the cell's replays: compare and free the pre-capture canary."""
    return _canary_read(armed)


def v2_canary(mesh, m, nbytes: int = R.CANARY_BYTES) -> dict:
    """The POST-capture canary: allocate + fill, replay the V2 round (stages, then the commit), compare per device. Overwritten by design (module docstring). Needs the traces captured (``g1 --trace``)."""
    if m._cm is None or not m._traces:
        return dict(skipped="no captured traces (run with --trace)")
    c = _canary_alloc(mesh, nbytes)
    m.round_us(reps=2, windows=1)
    return _canary_read(c)


def report(emit, mesh, m, label: str, armed: dict | None = None) -> None:
    """After a cell's G1': ``v2_tracker`` (counts of the cell's replays), ``v2_tracker_detail`` (the flagged buffers: shape / dtype / memory config / stack), ``v2_canary`` (the pre-capture canary, the
    informative one; absent when ``armed`` is None) and ``v2_canary_post`` (the by-design positive)."""
    tr = tracker()
    emit(ev="v2_tracker", label=label, tracking=tr is not None, **(tr.log.get(label, {}) if tr is not None else {}))
    if tr is not None:
        emit(ev="v2_tracker_detail", label=label, buffers=[dict(id=i, **d) for i, d in _DETAIL.get(label, {}).items()])
    if armed is not None:
        emit(ev="v2_canary", label=label, kind="pre-capture", **check(armed))
    emit(ev="v2_canary_post", label=label, kind="post-capture (clobbered by design)", **v2_canary(mesh, m))
