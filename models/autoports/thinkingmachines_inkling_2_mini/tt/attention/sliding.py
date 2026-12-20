# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-row local KV pages prepared alongside the fused decoder's front."""

import ttnn

from ..layer import buffer, kernel


def sliding_setup(mesh, cores, xy, flags, positions, pages, kv, buffers):
    names = dict(flags)
    required = {
        "INK_PAIRED_ATTN",
        "INK_BYTE_KV",
        "INK_NINTH_BIT",
        "INK_OFFSET_KV",
        "INK_CARRY_BYTES",
        "INK_SAT_BYTES",
        "INK_HEAD_CACHE",
        "INK_FLOAT_RING",
        "INK_RESIDENT",
        "INKLING_FIXED_SPLITS",
        "INKLING_DUAL_KV",
        "INKLING_FAST_DECODE",
        "INK_FUSED_SLIDING",
    }
    if (
        required - names.keys()
        or {"INK_BURST_KV", "INK_TAGGED_KV", "INK_KV_WINDOW", "INK_FUSED_KEY_HELPER"} & names.keys()
    ):
        raise ValueError("Sliding helpers require the single-row resident SAT cache and ordinary packets")

    # The two horizontal rows have one K sender per active owner.
    # V senders use the other NoC from the two rightmost columns.
    # Transport uses (0,9) and (1,9).
    # Workers 32..40 span columns 5..8,0..4. Keep 16 of the 18
    # sends within one column, using 9,10 for the blocked 0,1.
    keys = [(x, 8) for x in range(9)] + [(x, 9) for x in (5, 6, 7, 8, 9, 10, 2, 3, 4)]
    values = [(x, y) for x in (9, 10) for y in range(9)]
    owners = [*range(9), *range(32, 41)]
    helpers = keys + values
    mapped = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in helpers]
    routes = [p.x | p.y << 8 for p in mapped]
    if len(set(routes + xy)) != 108:
        raise ValueError("Sliding helper and decoder workers must be disjoint")

    def span(a, b):
        return ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b))

    k_ranges = [span((0, 8), (8, 8)), span((2, 9), (10, 9))]
    v_ranges = [span((9, 0), (10, 8))]
    all_helpers = ttnn.CoreRangeSet(k_ranges + v_ranges)
    scope = ttnn.CoreRangeSet([*cores.ranges(), *k_ranges, *v_ranges])
    buffers.extend(
        [
            buffer(all_helpers, 0, ttnn.bfloat16, 33),
            buffer(all_helpers, 1, ttnn.uint32, 1),
            buffer(all_helpers, 2, ttnn.uint32, 1),
        ]
    )
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    compute.enable_trisc2_rvv = True
    tensors = [positions, pages, kv]
    addresses = [t.buffer_address() for t in tensors]
    kernels = []
    for value, (points, ranges, config) in enumerate(
        ((keys, k_ranges, ttnn.ReaderConfigDescriptor()), (values, v_ranges, ttnn.WriterConfigDescriptor()))
    ):
        args = []
        for point, owner in zip(points, owners, strict=True):
            source = 12 + owner // 32 + 2 * value
            args.append((ttnn.CoreCoord(*point), [owner, value, xy[owner], xy[source], *addresses]))
        kernels.append(kernel("../attention/sliding_dm.cpp", ttnn.CoreRangeSet(ranges), tensors, config, args, flags))
    runtime = [(ttnn.CoreCoord(*p), [0]) for p in helpers]
    kernels.append(kernel("../attention/sliding_compute.cpp", all_helpers, [], compute, runtime, flags))
    lookup = {owner: (routes[i], routes[i + 18]) for i, owner in enumerate(owners)}
    return scope, lookup, kernels
