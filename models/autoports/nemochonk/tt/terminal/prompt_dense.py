# SPDX-License-Identifier: Apache-2.0
"""One fused TP4 prefill FFN reusing decode-packed weights."""

import math
from pathlib import Path

import ttnn

from ..dense import BF16, HIDDEN, coords, stream
from ..gdp.mixer import WINDOW, Sync, allocate, row_offset_bytes, windows
from ..gdp.prefill_op import cb, compute_config
from .head import compute

HERE = Path(__file__).resolve().parent


def bind_dense(dense, exchange, res, out, rows, *, blocked=False, resident=False):
    """Bind a row-major residual pair for a contiguous prefill sequence."""
    mesh = dense.mesh_device
    if exchange.capacity:
        # The prompt trace only consumes the residual. Diagnostic views
        # use the same transient storage as GDP and sparse attention.
        x = exchange.scratch("mixer_input", rows, HIDDEN)
        update = exchange.scratch("mixer_update", rows, HIDDEN)
    else:
        x, update = [allocate(mesh, rows, HIDDEN) for _ in range(2)]
    blocked = blocked or resident
    hidden = None
    if not blocked or 0 < rows % WINDOW <= 64:
        hidden = exchange.scratch("dense_hidden", rows=min(rows, WINDOW), width=HIDDEN, limit=WINDOW)
    partial = exchange.scratch("mixer_partial", rows=min(rows, WINDOW), width=HIDDEN, limit=WINDOW)

    def bind(offset, count):
        if blocked and count > 64:
            return bind_blocked(dense, exchange, res, out, count, offset, x, update, partial, resident)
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


def resident_offsets(reader, decode_readers):
    """Offsets of two up and two down columns in decode's per-bank encoding."""
    cols = 12 // decode_readers
    for phase in range(2):
        for c in (2 * reader, 2 * reader + 1):
            group, local = divmod(c, cols)
            yield ((2 * group + phase) * cols + local) * 96 * 2048


def bind_blocked(dense, exchange, res, out, rows, offset, x, update, partial, resident):
    mesh = dense.mesh_device
    readers = 6 if resident else dense.readers
    layout = stream._BankStreamOp(mesh, readers, exclude=((0, 1), (0, 2)))
    assert dense.readers in (3, 4) and 64 < rows <= WINDOW
    workers = [item[0] for item in layout.assignments]
    m, cols, chunk = (2, 2, 24) if resident else (4, 12 // readers, 12)
    sync = Sync(mesh, counters=math.ceil(rows / 256))
    sync.link("up", workers, "down", workers, 1)
    edge = exchange.plan(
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
    edge.row_offset = offset
    edge.rowwise = resident
    assert len(edge.helpers) == 32
    edge.local_x = layout.cores
    edge.blocks = edge.panels = True
    sync.pipeline("entry", edge.helpers, "up")
    sync.pipeline("down", workers, "publish")

    rt, wt, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    inputs = coords(mesh, edge.helpers)
    hidden = coords(mesh, workers)
    for c, bank, reader, vc in layout.assignments:
        if resident:
            rt[c.x][c.y] = [dense.weights.buffer_address(), bank, vc, *resident_offsets(reader, dense.readers)]
        else:
            rt[c.x][c.y] = [dense.weights.buffer_address(), bank, reader * cols * 2 * 96 * 2048, rows, vc]
        wt[c.x][c.y] = [
            bank * readers + reader,
            rows,
            partial.buffer_address(),
            *inputs,
            *hidden,
            *sync(c, "up"),
            *sync(c, "down"),
        ]
        ct[c.x][c.y] = [rows]
    args = [m, cols, chunk]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(
                HERE / "prompt_dense_resident_read.cpp" if resident else HERE.parent / "gdp" / "projection" / "read.cpp"
            ),
            core_ranges=layout.cores,
            compile_time_args=[] if resident else [m, 96, cols, cols, 0, 2, chunk],
            runtime_args=rt,
            defines=[] if resident else [("NEMO_TAGGED", "1"), ("NEMO_DENSE_BLOCK", "1")],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prompt_dense_block_io.cpp"),
            core_ranges=layout.cores,
            compile_time_args=[*args, *ttnn.TensorAccessorArgs(partial).get_compile_time_args()],
            runtime_args=wt,
            defines=[("NEMO_GDP_PANELS", "1")],
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / ("prompt_dense_resident.cpp" if resident else "prompt_dense_block.cpp")),
            core_ranges=layout.cores,
            compile_time_args=args,
            runtime_args=ct,
            config=compute() if resident else compute_config([18]),
        ),
    ]
    sizes = [
        (1, 192 if resident else 2 * cols * chunk),
        (2, 2 * m * chunk),
        (16, 8 if resident else 2 * cols),
        (54, math.ceil(rows / (32 * m)) * m * cols),
    ]
    cbs = [cb(layout.cores, [i], n, BF16) for i, n in sizes]
    if not resident:
        cbs.append(cb(layout.cores, [18], m * cols))
    return edge.bind([(kernels, cbs, [], [dense.weights])], [])
