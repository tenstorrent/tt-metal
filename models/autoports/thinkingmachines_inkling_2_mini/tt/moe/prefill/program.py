# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grouped prefill MoE. One 9x8 generic_op per TP rank, producing FP32 partials."""

import ttnn

from ...fabric import fp32_compute_config
from ...layer import buffer, kernel, workers
from ..program import FP32_COPIES


def program(
    x,
    weights,
    out,
    rows,
    *,
    records=None,
    exact=False,
    low_x=None,
    low_a=False,
    share=False,
    reuse="",
    dual=False,
    spread=False,
    exchange="full",
    parallel=False,
    pipeline=False,
    paired=False,
    staged=False,
):
    """x is replicated row-major BF16 [padded rows,2304]. out is TILE FP32 with the same shape."""
    blocks = (rows + 31) // 32
    if not 1 <= rows <= 2048 or tuple(x.shape) != (32 * blocks, 2304) or tuple(out.shape) != tuple(x.shape):
        raise ValueError((rows, x.shape, out.shape))
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("Expected row-major BF16 input")
    if out.dtype != ttnn.float32 or out.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Expected tiled FP32 rank output")
    if len(weights) not in (4, 5):
        raise ValueError("Expected router, bias, gate/up, down, and optional factors")
    scaled = len(weights) == 5
    if scaled:
        factor = weights[4]
        if tuple(factor.shape) != (32, 32) or factor.dtype != ttnn.float32 or factor.layout != ttnn.TILE_LAYOUT:
            raise ValueError("Expected packed [32,32] FP32 tiled outer factors")
    coords, cores = workers(72)
    flags = [("INK_MOE_OUTER", "1")] if scaled else []
    split = low_x is not None or low_a
    if split and not (scaled and exact):
        raise ValueError("Low terms require scaled expert weights and exact accumulation")
    if low_x is not None:
        if tuple(low_x.shape) != tuple(x.shape) or low_x.layout != x.layout or low_x.dtype != x.dtype:
            raise ValueError("Expected matching row-major low input")
        flags.append(("INK_MOE_LOW_X", "1"))
    if low_a:
        flags.append(("INK_MOE_LOW_A", "1"))
    if exchange not in ("full", "columns", "compact"):
        raise ValueError("Unrecognized activation exchange")
    if exchange != "full":
        flags.append(("INK_MOE_" + exchange.upper(), "1"))
    if parallel and (not spread or rows > 1024):
        flags.append(("INK_MOE_PARALLEL", "1"))
    if spread and rows <= 1024:
        flags.append(("INK_MOE_ROUTE_GROUP", str(2 if rows <= 128 else 4 if rows <= 256 else 8 if rows <= 512 else 16)))
    if share:
        flags.append(("INK_MOE_SHARE_INPUT", "1"))
    if reuse and (not scaled or not exact or reuse not in ("down", "pair", "both")):
        raise ValueError("Weight reuse is tested with exact, scaled prefill")
    pair = reuse in ("pair", "both")
    if pair:
        flags.append(("INK_MOE_REUSE_PAIR", "1"))
    if reuse in ("down", "both"):
        flags.append(("INK_MOE_REUSE_DOWN", "1"))
    sem_ids = [6, 7]
    if share:
        sem_ids.append(5)
    if pair:
        sem_ids.extend((3, 4))
    if pipeline:
        if not pair:
            raise ValueError("Overlapped broadcasts require gate/up reuse")
        sem_ids.extend((0, 1))
        flags.append(("INK_MOE_PIPELINE", "1"))
    times = records is not None and tuple(records.shape) == (blocks + 72, 32, 32)
    if times:
        flags.append(("INK_MOE_TIMES", "1"))
    compute = fp32_compute_config(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        unpack_to_dest_fp32=FP32_COPIES + ((51,) if exact else ()),
        math_approx_mode=False,
    )
    compute.enable_trisc2_rvv = True
    addresses = [w.buffer_address() for w in weights]
    debug = [] if records is None else [records]
    extra = [r.buffer_address() for r in debug]
    if low_x is not None:
        extra.append(low_x.buffer_address())
    gate_pages, down_pages = (32 if pair else 16), 18
    if dual:
        if not exact or (split and not share):
            raise ValueError("Dual reads require exact accumulation and shared inputs for low terms")
        if low_a and blocks > 32:
            raise ValueError("Two FP32 accumulators leave too little space for dual reads beyond 1024 positions")
        flags.append(("INK_MOE_DUAL_WEIGHT", "1"))
        debug.append(weights[3])
        extra.append(addresses[3])
        if share:
            # Reuse space from the persistent X stripes for longer weight prefetch.
            gate_pages, down_pages = (144, 108) if blocks * (2 if low_a else 1) <= 16 else (96, 72)
        else:
            gate_pages, down_pages = (96, 90) if blocks <= 16 else (32, 72)
    if staged:
        if not paired or low_x is None or rows > 1024:
            raise ValueError("Staging separate inputs requires at most 1024 two-term assignments")
        flags.append(("INK_MOE_STAGED", "1"))
    if paired:
        if (low_a and low_x is None) or not (
            dual
            and share
            and scaled
            and exact
            and reuse == "both"
            and exchange == "columns"
            and parallel
            and not spread
        ):
            raise ValueError(
                "Paired blocks require scaled high or two-term inputs, dual shared weights and column relays"
            )
        flags.append(("INK_MOE_PAIRED", "1"))
        sem_ids.append(2)
        gate_pages, down_pages = 48, 72
        # These tiles have disjoint lifetimes. CB54 is the router input,
        # CB0 the paired expert input and CB47 the paired activations.
        inputs = ttnn.CBDescriptor(
            total_size=144 * 2048,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (0, 47, 54)
            ],
        )
    else:
        inputs = buffer(cores, 0, ttnn.bfloat16, 72)
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../moe/prefill/reader.cpp",
                cores,
                weights[:4],
                ttnn.ReaderConfigDescriptor(),
                [(c, [*addresses[:4], i, rows, *addresses[4:]]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(
                "../moe/prefill/writer.cpp",
                cores,
                [x, out, *debug],
                ttnn.WriterConfigDescriptor(),
                [(c, [x.buffer_address(), out.buffer_address(), i, rows, *extra]) for i, c in enumerate(coords)],
                flags + ([("INK_MOE_RECORDS", "1")] if records is not None else []),
            ),
            kernel(
                "../moe/prefill/compute.cpp",
                cores,
                [],
                compute,
                [(c, [i, rows]) for i, c in enumerate(coords)],
                flags + ([("INK_MOE_EXACT", "1")] if exact else []),
            ),
        ],
        cbs=[
            inputs,
            buffer(cores, 1, ttnn.bfloat16, gate_pages),
            *(
                [] if split or share else [buffer(cores, 6, ttnn.bfloat16, 72)]
            ),  # persistent 32-token row-major X stripe
            *([buffer(cores, 55, ttnn.bfloat16, 72)] if staged else []),
            buffer(cores, 7, ttnn.bfloat16, 72),  # gathered 32 expert inputs
            buffer(cores, 16, ttnn.float32, blocks * (2 if low_a else 1)),
            buffer(cores, 42, ttnn.float32, 1),
            buffer(cores, 43, ttnn.float32, 1),
            buffer(cores, 44, ttnn.float32, 16 if paired else 8),
            buffer(cores, 45, ttnn.float32, 2 if paired else 1),
            buffer(cores, 46, ttnn.bfloat16, 4 if paired else 2),
            *([] if paired else [buffer(cores, 47, ttnn.bfloat16, 72)]),  # router records then activation tiles
            buffer(cores, 48, ttnn.bfloat16, down_pages),
            buffer(cores, 49, ttnn.float32, 1 if exact else 8),
            *([buffer(cores, 51, ttnn.float32, 1)] if exact else []),
            *([buffer(cores, 52, ttnn.float32, 1)] if scaled else []),
            *([buffer(cores, 53, ttnn.uint32, 1)] if times else []),
            buffer(
                cores, 50, ttnn.float32, 25 if staged else 49 if paired and not split else 42
            ),  # expert assignments and valid counts
        ],
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in sem_ids],
    )


def launch(x, weights, out, rows, *, exact=False, low_x=None, low_a=False, fast=False):
    """All fast modes preserve ordered FP32 sums.

    Mode 2 adds column relays and parallel assignments. Mode 3 also
    distributes low-term routing and uses both NoCs through 1024 rows.
    """
    options = {}
    if fast and len(weights) == 5:
        if low_x is not None:
            options = dict(share=True, reuse="both")
        elif not low_a:
            options = dict(dual=True, spread=True, reuse="both", exchange="columns")
        if fast in (2, 3) and options:
            options.update(exchange="columns", parallel=True, share=low_x is not None or rows >= 512)
        if fast == 3 and low_x is not None and rows <= 1024:
            options.update(dual=True, spread=True)
    desc = program(x, weights, out, rows, exact=exact or bool(fast), low_x=low_x, low_a=low_a, **options)
    extra = [] if low_x is None else [low_x]
    ttnn.generic_op([x, *weights, *extra, out], desc)
    return out
