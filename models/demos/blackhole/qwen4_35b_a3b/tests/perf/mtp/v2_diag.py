"""Audit-2 F2 diagnostic of the V2 round (report only, no gate): does anything get allocated in L1 AFTER a trace capture and stay alive at a replay?

Two instruments, both from the hcdense ring rung (``hcdense/ring_rl1.py``), applied to the V2 round (stage traces + commit trace) of ``run_g1`` (``--canary``):
  * the trace-allocation tracker: the process must be started with ``TT_METAL_TRACE_ALLOC_TRACKING=1``; the shared report-only ``Tracker`` counts the unsafe buffers at every replay instead of raising;
  * the L1 canary: after the cell, one 6,144 B page (the size of one absorbed R') on every L1 bank is allocated, filled, the captured traces are replayed, and the page is compared.
``intact`` False = the replays write into the range the allocator hands out after a capture (a persistent tensor created later would be silently clobbered).
"""
from __future__ import annotations

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense import ring_rl1 as R

_TRACKER: list = []


def tracker():
    """The report-only tracker (one per process: it patches the tracker class), or None when the process was not started with ``TT_METAL_TRACE_ALLOC_TRACKING=1``."""
    from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING

    if not TRACE_ALLOC_TRACKING:
        return None
    if not _TRACKER:
        _TRACKER.append(R.Tracker())
    return _TRACKER[0]


def v2_canary(mesh, m, nbytes: int = R.CANARY_BYTES) -> dict:
    """Allocate + fill the canary, replay the V2 round (stages, then the commit), compare per device.  Needs the traces captured (``g1 --trace``)."""
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker

    import ttnn

    if m._cm is None or not m._traces:
        return dict(skipped="no captured traces (run with --trace)")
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
    m.round_us(reps=2, windows=1)
    out = R.canary_bad([ttnn.to_torch(t) for t in ttnn.get_device_tensors(can)], pat)
    out.update(banks=banks, bytes_per_bank=nbytes, lowest_before=low0, lowest_after=low1)
    ttnn.deallocate(can)
    return out


def report(emit, mesh, m, label: str) -> None:
    """After a cell's G1': one ``v2_tracker`` row (counts of the cell's replays) and one ``v2_canary`` row."""
    tr = tracker()
    emit(ev="v2_tracker", label=label, tracking=tr is not None, **(tr.log.get(label, {}) if tr is not None else {}))
    emit(ev="v2_canary", label=label, **v2_canary(mesh, m))
