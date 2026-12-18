# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build the fused program, including stage-isolation diagnostics."""

from pathlib import Path

import ttnn

from .rectangles import front_routes

KERNELS = Path(__file__).resolve().parent / "kernels"


def kernel(filename, cores, tensors, config, runtime=(), defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / filename),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[arg for t in tensors for arg in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
        config=config,
        runtime_args=list(runtime),
        defines=list(defines),
    )


def buffer(cores, cb, dtype, pages):
    size = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.uint32: 4096}[dtype]
    return ttnn.CBDescriptor(
        total_size=size * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dtype, page_size=size)],
    )


def workers(count):
    coords = [ttnn.CoreCoord(i % 9, i // 9) for i in range(count)]
    rows, tail = divmod(count, 9)
    ranges = [ttnn.CoreRange(coords[0], coords[rows * 9 - 1])] if rows else []
    if tail:
        ranges.append(ttnn.CoreRange(coords[rows * 9], coords[-1]))
    return coords, ttnn.CoreRangeSet(ranges)


def projection_probe(inputs, weight, out, *, half=False):
    coords, cores = workers(70)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "reader.cpp",
                cores,
                [weight],
                ttnn.ReaderConfigDescriptor(),
                [(c, [weight.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel(
                "writer.cpp",
                cores,
                [inputs, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [inputs.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel("../../tests/half_projection.cpp" if half else "compute.cpp", cores, [], compute),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 72),
            buffer(cores, 1, ttnn.bfloat16, 16),
            buffer(cores, 16, ttnn.float32, 1),
        ],
        semaphores=[],
    )


def front_probe(mesh, states, queries, weight, out, *, rows, blocks, groups):
    """Residual attention, RMS, distribution and projection in the same program."""
    if rows not in range(1, 33) or blocks not in range(1, 6) or groups not in (1, 3):
        raise ValueError((rows, blocks, groups))
    coords, cores = workers(72)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    compute.enable_trisc2_rvv = True
    flags = [("INK_FRONT", "1")]
    shared = [rows, blocks, groups]
    xy = [mesh.worker_core_from_logical_core(c) for c in coords]
    routes = front_routes([(c.x, c.y) for c in xy])
    desc = [
        kernel(
            "reader.cpp",
            cores,
            [weight],
            ttnn.ReaderConfigDescriptor(),
            [(c, [weight.buffer_address(), i]) for i, c in enumerate(coords)],
        ),
        kernel(
            "writer.cpp",
            cores,
            [states, out, queries],
            ttnn.WriterConfigDescriptor(),
            [
                (c, [states.buffer_address(), out.buffer_address(), i, queries.buffer_address(), *shared, *routes])
                for i, c in enumerate(coords)
            ],
            flags,
        ),
        kernel("compute.cpp", cores, [], compute, [(c, [i, *shared]) for i, c in enumerate(coords)], flags),
    ]
    cbs = [
        buffer(cores, 0, ttnn.bfloat16, 72),
        buffer(cores, 1, ttnn.bfloat16, 16),
        buffer(cores, 2, ttnn.bfloat16, 72),
        buffer(cores, 16, ttnn.float32, 1),
    ]
    for i, count in ((6, 11), (7, 3)):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=9216 * count,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=9216)],
            )
        )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)]
    return ttnn.ProgramDescriptor(kernels=desc, cbs=cbs, semaphores=sems)
