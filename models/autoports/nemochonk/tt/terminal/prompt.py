# SPDX-License-Identifier: Apache-2.0
"""Exchange column-sharded embeddings and fill row-major prefill residuals."""

from pathlib import Path

import ttnn

from ..dense import BF16, args, coords
from ..gdp.prefill_op import cb, core_set

HERE = Path(__file__).resolve().parent


def bind_embedding(embedding, tokens, res, rows):
    """Bind [pages,32] UINT32 token pages and [3*T,3072] BF16 residuals."""
    if (
        not 1 <= rows <= 4096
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
    workers = workers[: min(48 if rows > 2048 else 32, rows)]
    count = len(workers)
    helpers = core_set(workers)
    shared = helpers.merge(b.cores)
    destinations = coords(b.mesh_device, workers)
    depth = (rows + count - 1) // count
    lookup = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "prompt_lookup.cpp"),
        core_ranges=b.cores,
        compile_time_args=[
            *ttnn.TensorAccessorArgs(tokens).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(b.weights[0]).get_compile_time_args(),
        ],
        runtime_args=args(b.core, [tokens.buffer_address(), rows, *(w.buffer_address() for w in b.weights)]),
        config=ttnn.ReaderConfigDescriptor(),
    )
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(workers):
        rt[c.x][c.y] = [res.buffer_address(), rows, i, *b.xy]
    copy = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "prompt_write.cpp"),
        core_ranges=helpers,
        compile_time_args=[count, *ttnn.TensorAccessorArgs(res).get_compile_time_args()],
        runtime_args=rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    # Lookup holds all page-rounded uint32 token IDs in CB0.
    assert ((rows + 31) // 32) * 128 <= ((rows + 511) // 512) * 2048
    cbs = [
        cb(shared, [4], 3 * depth, BF16),
        cb(b.cores, [0], (rows + 511) // 512, BF16),
        cb(b.cores, [15], 16, BF16),
    ]
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, shared, 0) for i in (0, 1)]
    barrier = ttnn.get_global_semaphore_address(b.sems[0])
    program = ttnn.MeshProgramDescriptor()
    for rank in range(4):
        coord = ttnn.MeshCoordinate(0, rank)
        descriptor = ttnn.ProgramDescriptor(kernels=[lookup, copy], semaphores=sems, cbs=cbs)
        sender = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prompt_send.cpp"),
            core_ranges=b.cores,
            compile_time_args=[count],
            runtime_args=args(b.core, [rank, rows, barrier, *b.xy, *destinations]),
            config=ttnn.WriterConfigDescriptor(),
        )
        b._add_sender(coord, descriptor, sender)
        program[ttnn.MeshCoordinateRange(coord, coord)] = descriptor
    return lambda: ttnn.generic_op([tokens, *b.weights, res], program)
