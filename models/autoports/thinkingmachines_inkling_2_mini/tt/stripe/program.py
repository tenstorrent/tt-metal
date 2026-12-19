# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resources shared with the block attention and MoE phases."""

import ttnn

from ..controller.program import buffers as ctrl_buffers
from ..layer import buffer, kernel, workers


def buffers(cores, *, tiny=False):
    cbs = ctrl_buffers(cores)
    # Ten FP32 strips per row, 16 rows. Leave CB28 space for fixed-order attention.
    cbs[0] = ttnn.CBDescriptor(
        total_size=11 * 6144,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.float32, page_size=6144)],
    )
    cbs[6] = buffer(cores, 12, ttnn.float32, 6)
    if tiny:
        # Only the controller down projection changes shape. Keep CB16
        # at 32x32 for the remaining projections in the fused layer.
        tile = ttnn.TileDescriptor(ttnn.Tile((8, 32)))
        cbs[3:4] = [
            ttnn.CBDescriptor(
                total_size=pages * size,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size, tile=tile)
                ],
            )
            for i, pages, size, fmt in ((9, 36, 512, ttnn.bfloat16), (52, 1, 1024, ttnn.float32))
        ]
    return cbs


def alias_up_inputs(cores, cbs):
    """The complete CB9 down operation retires before PACK starts CB14."""
    assert len(cbs) == 10
    cbs[3] = ttnn.CBDescriptor(
        total_size=36 * 2048,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (9, 14)
        ],
    )
    del cbs[8]


def probe_descriptor(
    mesh,
    states,
    params,
    weight,
    out,
    groups,
    blocks,
    mlp,
    controlled,
    rows,
    *,
    counters=None,
    variant=(),
    paired_local=False,
):
    assert groups in (1, 3) and 1 <= blocks <= 5
    coords, cores = workers(24 * groups)
    xy = [mesh.worker_core_from_logical_core(c) for c in coords]
    codes = [c.x | (c.y << 8) for c in xy]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = True
    rargs = []
    wargs = []
    for i, c in enumerate(coords):
        branch = 3 if mlp and controlled else i // 24
        rargs.append((c, [i, branch, weight.buffer_address(), int(controlled)]))
        wargs.append(
            (
                c,
                [
                    i,
                    int(controlled),
                    blocks,
                    branch,
                    states.buffer_address(),
                    params.buffer_address(),
                    out.buffer_address(),
                    rows,
                    *codes[i // 24 * 24 : i // 24 * 24 + 24],
                    *([counters.buffer_address()] if counters is not None else []),
                ],
            )
        )
    flags = [(k, "1") for k in variant]
    if paired_local:
        assert "INK_LOCAL_CTRL" in variant and controlled and mlp and rows == 16
        flags.append(("INK_LOCAL_CTRL_PROBE", "1"))
    strips = buffers(cores)
    if "INK_CTRL_UP_INPUT" in variant:
        assert paired_local
        alias_up_inputs(cores, strips)
    cargs = [(c, [i, blocks, int(controlled), rows]) for i, c in enumerate(coords)]
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel("../stripe/probe_reader.cpp", cores, [weight], ttnn.ReaderConfigDescriptor(), rargs),
            kernel(
                "../stripe/probe_writer.cpp",
                cores,
                [states, out, *([] if counters is None else [counters])],
                ttnn.WriterConfigDescriptor(),
                wargs,
                flags + ([] if counters is None else [("INK_STRIPE_COUNTERS", "1")]),
            ),
            kernel("../stripe/probe_compute.cpp", cores, [], cfg, cargs, flags),
        ],
        cbs=[
            *strips,
            *([buffer(cores, 60, ttnn.bfloat16, 24)] if paired_local else []),
            buffer(cores, 16, ttnn.float32, 1),
            *([buffer(cores, 39, ttnn.uint32, 1)] if counters is not None else []),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(8)],
    )
