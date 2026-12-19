# SPDX-License-Identifier: Apache-2.0
"""Check local CB allocations of generic_op programs during warmup.

Run under job.py as tt.audit tt.bench_prompt ... . The timings from that job
are diagnostic only. Assumes QB2 DRAM alignment and the same initial static
L1 base on all workers (no persistent kernels). Excludes pinned tensor CBs.
"""

import functools
import json
import runpy
import sys


def intersects(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


EXPORT = False


@functools.cache
def verify(layout):
    # Model program_allocation_support.cpp::allocate_dfb. An intersecting
    # rectangle may have been marked earlier by a disjoint allocation, which
    # can cause a later update to be skipped. Independently check actual
    # address intervals on the exact set of workers.
    regions = dict.fromkeys((r for _, _, ranges in layout for r in ranges), 0)
    used = []
    for ids, size, ranges in layout:
        start = (max(map(regions.get, ranges)) + 63) & ~63
        end = start + size
        for r in ranges:
            for other, mark in regions.items():
                if intersects(r, other) and start >= mark:
                    regions[other] = end
            for prior, low, high, other in used:
                if start < high and low < end and intersects(r, other):
                    raise ValueError(f"CB{ids} {r} [{start},{end}) overlaps CB{prior} {other} [{low},{high})")
            used.append((ids, start, end, r))
    if EXPORT:
        with open(f"layout_{verify.cache_info().misses}.json", "x") as f:
            json.dump(layout, f)
    high = max(regions.values(), default=0)
    print(
        f"Verified layout {verify.cache_info().misses}, {len(layout)} CBs, high water {high}",
        flush=True,
    )
    return high


def rectangle(r):
    return (r.start.x, r.start.y, r.end.x, r.end.y)


def inspect_program(program):
    return verify(
        tuple(
            (
                tuple(f.buffer_index for f in cb.format_descriptors),
                cb.total_size,
                tuple(rectangle(r) for r in cb.core_ranges.ranges()),
            )
            for cb in program.cbs
            if not cb.has_buffer()
        )
    )


def low_free(blocks):
    # FreeListOpt reports offsets relative to the bank. Small L1,
    # alignment and the config ring have already been reserved here.
    low = min(blocks, key=lambda row: int(row["address"]))
    return int(low["size"]) if low["allocated"] == "no" else 0


def main():
    import ttnn

    generic = ttnn.generic_op

    minimum = None

    def audited(tensors, program, *args, **kwargs):
        nonlocal minimum
        if isinstance(program, ttnn.MeshProgramDescriptor):
            high = max(inspect_program(single) for _, single in program)
        else:
            high = inspect_program(program)
        if margin:
            view = ttnn.get_memory_view(tensors[0].device(), ttnn.BufferType.L1)
            span = low_free(view.block_table)
            if minimum is None or span - high < minimum:
                minimum = span - high
                print(
                    "L1 margin", minimum, "free span", span, "CB", high, "bank", view.total_bytes_per_bank, flush=True
                )
        return generic(tensors, program, *args, **kwargs)

    ttnn.generic_op = audited
    global EXPORT
    sys.argv.pop(0)
    margin = sys.argv[0] == "--margin"
    if margin:
        sys.argv.pop(0)
    if sys.argv[0] == "--layouts":
        EXPORT = True
        sys.argv.pop(0)
    try:
        runpy.run_module("models.autoports.nemochonk." + sys.argv[0], run_name="__main__")
    finally:
        print("Static CB audit", verify.cache_info(), flush=True)
        ttnn.generic_op = generic


if __name__ == "__main__":
    main()
