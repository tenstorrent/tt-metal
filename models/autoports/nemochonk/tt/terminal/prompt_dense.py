# SPDX-License-Identifier: Apache-2.0
"""One fused TP4 prefill FFN reusing decode-packed weights."""

import math
from pathlib import Path

import ttnn

from ..dense import BF16, HIDDEN, coords, stream
from ..gdp.mixer import WINDOW, Sync, allocate, row_offset_bytes, windows
from ..gdp.prefill_op import cb, compute_config, core_set
from .head import compute

HERE = Path(__file__).resolve().parent


def bind_dense(dense, exchange, res, out, rows, *, blocked=False, resident=False, pipeline=0, alias_down=False):
    """Bind a row-major residual pair for a contiguous prefill sequence."""
    mesh = dense.mesh_device
    if exchange.capacity:
        # The prompt trace only consumes the residual. Diagnostic views
        # use the same transient storage as GDP and sparse attention.
        x = exchange.scratch("mixer_input", rows, HIDDEN)
        update = exchange.scratch("mixer_update", rows, HIDDEN)
    else:
        x, update = [allocate(mesh, rows, HIDDEN) for _ in range(2)]
    if pipeline and rows % 64 == 0:
        partial = exchange.scratch("mixer_partial", rows, HIDDEN)
        return (
            bind_pipeline(dense, exchange, res, out, rows, x, update, partial, pipeline, alias_down=alias_down),
            x,
            update,
        )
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


def bind_pipeline(dense, exchange, res, out, rows, x, update, partial, m, *, alias_down=False):
    """Pipeline three consecutive columns on each of two disjoint grids."""
    mesh = dense.mesh_device
    assert 1 <= m <= 18 and rows >= 64 and rows % 64 == 0
    # 12/13 fuse activation for the two baseline fetch orders. 14/15
    # add full-size weight packets. 16–18 give W1 a head start.
    fused = m >= 12
    full_packet = m >= 14
    delay = max(0, m - 15) * 24000
    if fused:
        m = 1 if m in (12, 14) else 9
    # Pipeline 9 fetches a whole 64-row panel before waiting on
    # either half. Modes 10/11 dedicate one RISC to each direction
    # after the weight load, trying both possible NoC assignments.
    split = m in (10, 11)
    read_activations = m == 10
    panel = m == 9
    if panel or split:
        m = 1
    dual = m >= 5
    groups = 2 if m in (3, 4) else 1
    tiles = 6 if m in (7, 8) else 12
    m = 1 + (m - 1) % 2
    chunk = tiles // m
    variant = [("NEMO_DENSE_DUAL", "1")] if dual else []
    if fused:
        variant.append(("NEMO_PROMPT_ACTIVATION", "1"))
    if panel:
        variant.append(("NEMO_DENSE_PANEL", "1"))
    assert dense.readers in (3, 4)
    used = {(0, 1), (0, 2)}
    shape = mesh.compute_with_storage_grid_size()
    free = {(x, y) for x in range(shape.x) for y in range(shape.y)} - used
    placed = []
    for bank, preferred in enumerate(stream.bank_workers(mesh)):
        for reader in range(8):
            pos = min(free, key=lambda xy: (2 * abs(xy[1] - preferred.y) + abs(xy[0] - preferred.x), xy))
            free.remove(pos)
            placed.append((ttnn.CoreCoord(*pos), bank, reader))
    layout = stream._BankStreamOp(mesh, 8, placed=placed)
    up = [c for c, _, r, _ in layout.assignments if r % 2 == 0]
    down = [c for c, _, r, _ in layout.assignments if r % 2]
    assert len(up) == len(down) == 32
    long = rows > WINDOW
    sync = Sync(mesh, counters=0 if long else math.ceil(rows / 256), streaming=long)
    sync.link("up", up, "down", down, 1, panels=True)
    edge = exchange.plan(
        dense.wide, res, x, partial, update, out, rows, layout.cores, sync, first=("up", up), last=("down", down)
    )
    assert len(edge.helpers) == 32
    # CB52 has to be the first local allocation on the source and
    # destination cores. W2 workers need its base for remote reads
    # from W1, but they never store or pop anything through CB52.
    edge.local_x = core_set(up) if alias_down else layout.cores
    edge.lagged_output = long
    edge.rowwise = edge.panels = edge.blocks = True
    sync.pipeline("entry", edge.helpers, "up")
    sync.pipeline("down", down, "publish")
    rt = [ttnn.RuntimeArgs() for _ in range(2 if split else groups)]
    wt = [[ttnn.RuntimeArgs() for _ in range(groups)] for _ in range(2)]

    sources = [coords(mesh, edge.helpers), coords(mesh, up)]
    decode_cols = 12 // dense.readers
    for c, bank, reader, vc in layout.assignments:
        worker, phase = divmod(reader, 2)
        offsets = []
        for column in range(3 * worker, 3 * worker + 3):
            group, local = divmod(column, decode_cols)
            offsets.append(((2 * group + phase) * decode_cols + local) * 96 * 2048)
        which = worker % groups
        wait = sync(c, "down" if phase else "up")
        read = [dense.weights.buffer_address(), bank, vc, *offsets]
        if delay:
            read.append(phase)
        if dual:
            read.extend([phase, 4 * bank + worker, *sources[phase], *wait[:2]])
        io = [partial.buffer_address(), 4 * bank + worker, *sources[phase], *wait]
        rt[phase if split else which][c.x][c.y] = read + io if split else read
        wt[phase][which][c.x][c.y] = io
    kernels = []
    noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    dm = ttnn.DataMovementConfigDescriptor
    for which in range(0 if split else groups):
        grid = layout.cores if groups == 1 else core_set(up[which::groups] + down[which::groups])
        config = (
            ttnn.ReaderConfigDescriptor()
            if groups == 1
            else dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc[which])
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "prompt_dense_pipeline_read.cpp"),
                core_ranges=grid,
                runtime_args=rt[which],
                compile_time_args=[m, chunk, rows] if dual else [],
                defines=(variant + [("NEMO_GDP_PANELS", "1")] if dual else [])
                + ([("NEMO_DENSE_PACKET", "16384")] if full_packet else [])
                + ([("NEMO_DENSE_DELAY", str(delay))] if delay else []),
                config=config,
            )
        )
    for phase, cores in enumerate((up, down)):
        defs = [*variant, ("NEMO_GDP_PANELS", "1")]
        if long:
            defs.append(("NEMO_GDP_STREAM", "1"))
            if phase:
                # Only the down stage uses peer counter 7.
                defs.append(("NEMO_HELPER_DOWN", "1"))
        args = [m, phase, rows, chunk]
        grid = core_set(cores)
        if split:
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "prompt_dense_pipeline_io.cpp"),
                    core_ranges=grid,
                    compile_time_args=[*args, *ttnn.TensorAccessorArgs(partial).get_compile_time_args()],
                    runtime_args=rt[phase],
                    defines=[*defs, ("NEMO_DENSE_WEIGHTS", "1"), ("NEMO_DENSE_FETCH", str(int(read_activations)))],
                    config=ttnn.ReaderConfigDescriptor(),
                )
            )
            defs.append(("NEMO_DENSE_FETCH", str(int(not read_activations))))
        for which in range(groups):
            config = (
                ttnn.WriterConfigDescriptor()
                if groups == 1
                else dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc[1 - which])
            )
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "prompt_dense_pipeline_io.cpp"),
                    core_ranges=grid if groups == 1 else core_set(cores[which::groups]),
                    compile_time_args=[*args, *ttnn.TensorAccessorArgs(partial).get_compile_time_args()],
                    runtime_args=wt[phase][which],
                    defines=defs,
                    config=config,
                )
            )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "prompt_dense_pipeline.cpp"),
                core_ranges=grid,
                compile_time_args=args,
                defines=variant,
                runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    fp32_dest_acc_en=True,
                    math_approx_mode=False,
                    dst_full_sync_en=m == 2,
                ),
            )
        )
    cbs = [cb(layout.cores, [1], 288, BF16), cb(layout.cores, [2], 12 if dual else 24, BF16)]
    if dual:
        cbs.append(cb(layout.cores, [3], 12, BF16))
    if alias_down:
        # The down workers are disjoint from both the helpers and W1.
        # Their first buffer is the regular two-slot BF16 output. CB16
        # advances normally while the independent CB52 pointer stays put.
        assert not any(edge.local_x.contains(c) or edge.reserved.contains(c) for c in down)
        cbs.insert(0, cb(core_set(down), [52, 16], 6, BF16))
    else:
        cbs.append(cb(core_set(down), [16], 6, BF16))
    return edge.bind([(kernels, cbs, [], [dense.weights])], [])
