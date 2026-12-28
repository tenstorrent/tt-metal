# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mm_stream_rows``: the streamed decode linear (``mm_stream2``) for the verify rows, 2..8 live rows of one 32-row tile.

The single-user MTP verify pass (R = k + 1 live rows) calls the same DRAM-sharded linears as the decode step; the stock op
streams the weight once per call either way, so ``mm_stream2``'s re-laid, many-core weight stream (the decode's 9.4 us per
call) replaces it for R > 1 too.  ``mm_stream2`` carries R rows through its compact activation (an R x 32 tile per K tile,
64 * P bytes, P = 1/2/4/8 >= R) and writes rows 0..R-1 of every output tile and zeros for the rest of the tile (a fresh tensor of the stock result's spec).  Each
row is bitwise the stock op's (tests/test_fused_mm_stream2_rows_device.py).  ``QWEN38_FUSED_OFF=mm_stream_rows`` keeps the stock
op for R > 1 (the decode row is not affected).  The call sites call ``ttnn/fused/mm_stream.linear(..., live_rows=R)``,
which is admitted by ``mm_stream2.admits`` and falls back to the stock op outside the contract.
"""

from __future__ import annotations

import ttnn

from .registry import BITWISE, FusedKernel, register

NAME = "mm_stream_rows"


def admits(act, weight, *, memory_config, live_rows=None, **_):
    from . import mm_stream2

    rows = mm_stream2.live_rows_of(act, live_rows)
    return rows is not None and rows > 1 and mm_stream2.admits(act, weight, memory_config, live_rows)


def fused(act, weight, *, memory_config, program_config, compute_kernel_config, live_rows=None, **rest):
    from . import mm_stream2

    return mm_stream2.linear(
        act,
        weight,
        memory_config=memory_config,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        live_rows=live_rows,
        **rest,
    )


def composed(act, weight, *, memory_config, program_config, compute_kernel_config, live_rows=None, **rest):
    rest.pop("f32_dram", None)
    return ttnn.linear(
        act,
        weight,
        memory_config=memory_config,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        **rest,
    )


register(
    FusedKernel(
        name=NAME,
        replaces="ttnn.linear (DRAM-sharded decode program) of the verify rows' projections (GDN in/out, QSA merged/out, "
        "MoE router / shared gate-up), the streamed re-laid program over R live rows",
        tolerance=BITWISE,
        fused=fused,
        composed=composed,
        gate=None,
        admits=admits,
    )
)
