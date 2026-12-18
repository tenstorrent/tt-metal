# SPDX-License-Identifier: Apache-2.0
"""One fused TP4 prefill FFN reusing decode-packed weights."""

from pathlib import Path

import ttnn

from ..dense import BF16, HIDDEN, stream
from ..gdp.mixer import WINDOW, Sync, allocate, row_offset_bytes, windows
from ..gdp.prefill_op import cb
from .head import compute

HERE = Path(__file__).resolve().parent


def bind_dense(dense, exchange, res, out, rows):
    """Bind a row-major residual pair for a contiguous prefill sequence."""
    mesh = dense.mesh_device
    x, update = [allocate(mesh, rows, HIDDEN) for _ in range(2)]
    hidden = exchange.scratch("dense_hidden", rows=min(rows, WINDOW), width=HIDDEN, limit=WINDOW)
    partial = exchange.scratch("mixer_partial", rows=min(rows, WINDOW), width=HIDDEN, limit=WINDOW)

    def bind(offset, count):
        return bind_window(dense, exchange, res, out, count, offset, x, update, hidden, partial)

    return windows(rows, bind), x, update


def bind_window(dense, exchange, res, out, rows, offset, x, update, hidden, partial):
    mesh = dense.mesh_device
    layout = stream._BankStreamOp(mesh, dense.readers, exclude=((0, 1), (0, 2)))
    workers = [item[0] for item in layout.assignments]
    m = 1 if rows <= 32 else 2
    cols, chunk = 12 // dense.readers, 16
    sync = Sync(mesh)
    sync.link("up", workers, "down", workers, 1)
    boundary = exchange.plan(
        dense.wide,
        res,
        x,
        partial,
        update,
        out,
        rows,
        layout.cores,
        sync,
        first=("up", workers),
        last=("down", workers),
    )
    boundary.row_offset = offset
    rt, wt, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, bank, reader, _ in layout.assignments:
        rt[c.x][c.y] = [dense.weights.buffer_address(), bank, reader * cols * 2 * 96 * 2048, rows]
        wt[c.x][c.y] = [
            bank * dense.readers + reader,
            rows,
            x.buffer_address() + row_offset_bytes(offset),
            hidden.buffer_address(),
            partial.buffer_address(),
            *sync(c, "up"),
            *sync(c, "down"),
        ]
        ct[c.x][c.y] = [rows]

    args = [m, cols, chunk]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(HERE.parent / "gdp" / "projection" / "read.cpp"),
            core_ranges=layout.cores,
            compile_time_args=[m, 96, cols, cols, 0, 2, chunk],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prompt_dense_io.cpp"),
            core_ranges=layout.cores,
            compile_time_args=[*args, *ttnn.TensorAccessorArgs(x).get_compile_time_args()],
            runtime_args=wt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prompt_dense_compute.cpp"),
            core_ranges=layout.cores,
            compile_time_args=args,
            runtime_args=ct,
            config=compute(),
        ),
    ]
    sizes = [(0, 32), (1, 2 * chunk), (2, 96 * m), (16, 2 * m)]
    cbs = [cb(layout.cores, [i], n, BF16) for i, n in sizes]
    return boundary.bind([(kernels, cbs, [], [dense.weights])], [hidden])
