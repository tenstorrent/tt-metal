# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resources shared with the block attention and MoE phases."""

import ttnn

from ..layer import buffer, kernel, workers


def buffers(cores):
    result = []
    for i, count in ((6, 11), (7, 3), (8, 1)):
        result.append(
            ttnn.CBDescriptor(
                total_size=count * 9216,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=9216)],
            )
        )
    for cb, pages in ((9, 36), (10, 8), (11, 6), (12, 5), (13, 36), (14, 2), (15, 12)):
        result.append(buffer(cores, cb, ttnn.float32 if 10 <= cb <= 12 else ttnn.bfloat16, pages))
    return result


def probe_descriptor(mesh, states, params, weight, out, rows, blocks, mlp):
    assert 0 < rows <= 16 and 1 <= blocks <= 5
    coords, cores = workers(24 if mlp else 72)
    xy = [mesh.worker_core_from_logical_core(c) for c in coords]
    codes = [c.x | (c.y << 8) for c in xy]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = True
    rargs = []
    wargs = []
    for i, c in enumerate(coords):
        branch = 3 if mlp else i // 24
        rargs.append((c, [i, branch, weight.buffer_address()]))
        wargs.append(
            (
                c,
                [
                    i,
                    rows,
                    blocks,
                    branch,
                    states.buffer_address(),
                    params.buffer_address(),
                    out.buffer_address(),
                    *codes[i // 24 * 24 : i // 24 * 24 + 24],
                ],
            )
        )
    cargs = [(c, [i, rows, blocks]) for i, c in enumerate(coords)]
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel("../controller/probe_reader.cpp", cores, [weight], ttnn.ReaderConfigDescriptor(), rargs),
            kernel("../controller/probe_writer.cpp", cores, [states], ttnn.WriterConfigDescriptor(), wargs),
            kernel("../controller/probe_compute.cpp", cores, [], cfg, cargs),
        ],
        cbs=[*buffers(cores), buffer(cores, 16, ttnn.float32, 1)],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(8)],
    )
