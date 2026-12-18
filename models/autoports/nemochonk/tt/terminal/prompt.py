# SPDX-License-Identifier: Apache-2.0
"""Exchange column-sharded embeddings and fill row-major prefill residuals."""

from copy import copy
from pathlib import Path

import ttnn

from ..dense import BF16, args, coords
from ..gdp.prefill_op import cb, core_set

HERE = Path(__file__).resolve().parent


def bind_embedding(embedding, tokens, res, rows, *, links=2):
    """Bind [pages,32] UINT32 token pages and [3*T,3072] BF16 residuals."""
    if (
        links not in (1, 2)
        or not 1 <= rows <= 4096
        or len(tokens.shape) != 2
        or tokens.shape[-1] != 32
        or tokens.shape[0] * 32 < rows
        or tokens.dtype != ttnn.uint32
        or tokens.layout != ttnn.ROW_MAJOR_LAYOUT
        or len(res.shape) != 2
        or res.shape[-1] != 3072
        or res.shape[0] < 3 * rows
        or res.dtype != BF16
        or res.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError("Expected RM token pages and wide residuals for up to 4096 rows")

    b = embedding
    grid = b.mesh_device.compute_with_storage_grid_size()
    workers = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) != (b.core.x, b.core.y)]
    # Each helper stores 6144 bytes per assigned row until the four
    # stripes arrive. At T4096 keep CB4 at 516 KiB on the shared grid.
    # Independent half-ranges on complete token pages. Retain a
    # single sender for short prompts and arbitrary ragged probes.
    if rows < 512 or rows % 64:
        links = 1
    span = rows // links
    senders = [b.core, workers[-1]][:links]
    workers = workers[: min(48 if rows > 2048 else 32, rows)]
    count = len(workers) // links
    assert count * links == len(workers)
    helpers = core_set(workers)
    lookup_cores = core_set(senders)
    shared = helpers.merge(lookup_cores)
    depth = (span + count - 1) // count
    lookups = ttnn.RuntimeArgs()
    rt = ttnn.RuntimeArgs()
    ports = []
    for link, core in enumerate(senders):
        offset = link * span
        lookups[core.x][core.y] = [
            tokens.buffer_address(),
            span,
            offset // 32,
            *(w.buffer_address() for w in b.weights),
        ]
        group = workers[link * count : (link + 1) * count]
        xy = b.mesh_device.worker_core_from_logical_core(core)
        for i, c in enumerate(group):
            rt[c.x][c.y] = [res.buffer_address(), span, i, xy.x, xy.y, offset]
        port = copy(b)
        port.core = core
        ports.append((port, [xy.x, xy.y, *coords(b.mesh_device, group)]))
    lookup = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "prompt_lookup.cpp"),
        core_ranges=lookup_cores,
        compile_time_args=[
            *ttnn.TensorAccessorArgs(tokens).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(b.weights[0]).get_compile_time_args(),
        ],
        runtime_args=lookups,
        config=ttnn.ReaderConfigDescriptor(),
    )
    write = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "prompt_write.cpp"),
        core_ranges=helpers,
        compile_time_args=[count, *ttnn.TensorAccessorArgs(res).get_compile_time_args()],
        runtime_args=rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    # Each lookup holds its page-rounded token IDs in CB0.
    assert ((span + 31) // 32) * 128 <= ((span + 511) // 512) * 2048
    cbs = [
        cb(shared, [4], 3 * depth, BF16),
        cb(lookup_cores, [0], (span + 511) // 512, BF16),
        cb(lookup_cores, [15], 16, BF16),
    ]
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, shared, 0) for i in (0, 1)]
    barrier = ttnn.get_global_semaphore_address(b.sems[0])
    program = ttnn.MeshProgramDescriptor()
    for rank in range(4):
        coord = ttnn.MeshCoordinate(0, rank)
        descriptor = ttnn.ProgramDescriptor(kernels=[lookup, write], semaphores=sems, cbs=cbs)
        for link, (port, destinations) in enumerate(ports):
            sender = ttnn.KernelDescriptor(
                kernel_source=str(HERE / "prompt_send.cpp"),
                core_ranges=core_set([port.core]),
                compile_time_args=[count],
                runtime_args=args(port.core, [rank, span, barrier, *destinations]),
                config=ttnn.WriterConfigDescriptor(),
            )
            port._add_sender(coord, descriptor, sender, link)
        program[ttnn.MeshCoordinateRange(coord, coord)] = descriptor
    return lambda: ttnn.generic_op([tokens, *b.weights, res], program)
