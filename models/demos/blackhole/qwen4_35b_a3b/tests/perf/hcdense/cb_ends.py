# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Static circular-buffer region end of every ``ttnn.generic_op`` program of a run (host only, exact for the fused kernels of the model).

The runtime refuses a program whose static CB region end is above the lowest live L1 buffer ("static CBs clash with L1 buffers"); it never prints the end of a program that passes.
This replays the runtime's own placement (``program_allocation_support.cpp``: ``prepare_ephemeral_allocation`` + ``allocate_dfb``: one region per unique CB core range, base 112576, a CB goes
to the max end of its own regions, aligned, and is marked on every intersecting region) on the ``ProgramDescriptor`` of each ``generic_op`` call, so the per-program end is known without a
clash.  Calibration: the GDN step must come out at 866240 (the number the validator prints).  Stock ops (matmul, eltwise, ccl ...) are not generic_op: bound them with the clash oracle
(``l1_free_map.py --pad-bytes``: pass at lowest == the max printed here proves every other program is below it).

    cb_ends.install()            # before the model is built
    ... run ...
    cb_ends.report(top=5)        # [{"program": "gdn_step.cpp+...", "end": 866240, "calls": 30, "cb_bytes": 753664}, ...]
"""
import os

import ttnn

BASE = (
    112576  # the L1 unreserved base the static CB region grows from (persistent_l1.high_water_mark of an empty arena)
)
ALIGN = 64  # DRAM alignment (allocate_dfb aligns the CB start with it)
SEEN = {}  # (program label) -> dict(end, calls, cb_bytes)


def _flag(x):  # has_buffer / has_global_circular_buffer are methods in the bindings
    return x() if callable(x) else x


def _key(r):
    return (r.start.x, r.start.y, r.end.x, r.end.y)


def _intersects(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def cb_region_end(descriptor):
    """The static CB region end (bytes, max over the regions) of a ProgramDescriptor, in creation order of ``descriptor.cbs`` (globally allocated / buffer-backed CBs excluded)."""
    cbs = [c for c in descriptor.cbs if not (_flag(c.has_buffer) or _flag(c.has_global_circular_buffer))]
    regions = {}  # core range -> [first, last]
    for c in cbs:
        for r in c.core_ranges.ranges():
            regions.setdefault(_key(r), [BASE, BASE])
    for c in cbs:
        keys = [_key(r) for r in c.core_ranges.ranges()]
        addr = max(regions[k][1] for k in keys)
        addr = -(-addr // ALIGN) * ALIGN
        for k in keys:
            for rk, reg in regions.items():
                if not _intersects(rk, k):
                    continue
                allocated = reg[1] > reg[0]
                if rk != k and allocated and addr < reg[1]:
                    continue  # an intersecting region already holds something at this address
                assert addr >= reg[1], (addr, reg)
                reg[1] = addr + c.total_size
    return max((v[1] for v in regions.values()), default=BASE), sum(c.total_size for c in cbs)


def label(descriptor):
    names = sorted(
        {os.path.basename(k.kernel_source) for k in descriptor.kernels if str(k.kernel_source).endswith(".cpp")}
    )
    return "+".join(names) or "?"


def install():
    orig = ttnn.generic_op

    def generic_op(io_tensors, descriptor, *a, **k):
        try:
            end, nbytes = cb_region_end(descriptor)
            e = SEEN.setdefault(label(descriptor), dict(end=0, calls=0, cb_bytes=0))
            e["end"], e["cb_bytes"], e["calls"] = max(e["end"], end), max(e["cb_bytes"], nbytes), e["calls"] + 1
        except Exception as ex:  # noqa: BLE001 (a measurement must never break the run)
            SEEN.setdefault("ERR " + repr(ex)[:80], dict(end=0, calls=0, cb_bytes=0))["calls"] += 1
        return orig(io_tensors, descriptor, *a, **k)

    ttnn.generic_op = generic_op
    return orig


def report(top=5):
    rows = sorted(({"program": k, **v} for k, v in SEEN.items()), key=lambda r: -r["end"])
    return rows[:top] if top else rows
