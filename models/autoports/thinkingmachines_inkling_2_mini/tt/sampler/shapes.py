# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sampler geometry. Run this file directly to check CPU-only layout invariants."""

BUCKETS = (1, 2, 4, 8, 16)


def select_bucket(plans, active):
    """Select only shapes allocated by the generator, including sparse layouts."""
    for rows in BUCKETS:
        if 0 <= active <= rows and rows in plans:
            return rows
    raise ValueError(f"No sampler plan for {active} active requests")


def parallel_layout(rows):
    """Workers for one row on one chip and per-worker vocabulary stride."""
    if rows not in BUCKETS:
        raise ValueError(rows)
    workers = 72 // max(1, rows // 4)
    # A 64-element multiple respects both the vector loop and DRAM alignment.
    stride = ((200064 + 64 * workers - 1) // (64 * workers)) * 64
    return workers, stride


def partial_defines(rows):
    if rows in (1, 16):
        return []
    group, stride = parallel_layout(rows)
    return [
        ("INKLING_SAMPLER_ROWS", str(rows)),
        ("INKLING_SAMPLER_GROUP", str(group)),
        ("INKLING_SAMPLER_STRIDE", str(stride)),
    ]


def check():
    for active in range(17):
        assert select_bucket((1, 16), active) == (1 if active <= 1 else 16)
        assert select_bucket((16, 4, 1, 8), active) == next(n for n in (1, 4, 8, 16) if active <= n)
        assert select_bucket(BUCKETS, active) == next(n for n in BUCKETS if active <= n)
    for rows in BUCKETS:
        group, stride = parallel_layout(rows)
        assert group in (72, 36, 18) and 72 % group == 0
        assert stride <= 11 * 1024 and group * 2048 <= 36 * 4096
        fragments = [[] for _ in range(rows)]
        for rank in range(4):
            for worker in range(72):
                stripe, index = divmod(worker, group)
                row = (rank * (72 // group) + stripe) % rows
                start = index * stride
                end = 200064 if index + 1 == group else start + stride
                assert start % 16 == end % 16 == 0 and 0 < end - start <= stride
                fragments[row].append((start, end))
        for row in fragments:
            distinct = sorted(set(row))
            assert len(distinct) == group and len(row) == group * max(1, 4 // rows)
            assert distinct[0][0] == 0 and distinct[-1][1] == 200064
            assert all(a[1] == b[0] for a, b in zip(distinct, distinct[1:]))
        print(f"{rows=} {group=} {stride=} valid")


if __name__ == "__main__":
    check()
