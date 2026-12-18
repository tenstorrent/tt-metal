# SPDX-License-Identifier: Apache-2.0
"""B2 to B16 paired projections interleaved with independent GDP or DSA workers."""

import math
from pathlib import Path

import ttnn

from ..attention import Attention
from ..dense import BF16, coords, flat, stream
from ..gdp import op as gdp
from ..terminal.head import compute

HERE = Path(__file__).resolve().parent


def bind_mixer(layer, b, site, res, out, batch):
    mesh = b.mesh_device
    stage = layer.stage
    sparse = isinstance(stage, Attention)
    excluded = stage.excluded_batch if sparse else ()
    striped = not sparse and stage.striped
    depth = 4 if sparse else stage.depth
    assert 3 <= depth <= 15
    workers = stream._BankStreamOp(mesh, layer.readers, exclude=(*b.exclude, *excluded))
    peers = coords(mesh, [item[0] for item in workers.assignments])
    involved = workers.cores.merge(b.cores)
    projected = b.projection
    assert stage.in_width * batch <= 5120 * b.capacity
    if not hasattr(b, "mixed"):
        b.mixed = flat(mesh, b.capacity)
    mixed = b.mixed
    if sparse:
        fragment, mem, signals, state = stage.fragment_batch(involved, projected, mixed, b, peers, batch)
        ready = stage.ready
        done = stage.done
        involved = involved.merge(stage.grid)
        normalized = b.scratch("index_norm", 3)
    else:
        state = [stage.packed, stage.history, stage.state, *stage.routing]
        fragment, mem, signals = gdp.stage(
            mesh, *state[:3], projected, mixed, rows=batch, compact=True, excluded=involved, routing=stage.routing
        )
        ready = coords(mesh, [ttnn.CoreCoord(*xy) for xy in gdp.worker_coords(mesh, batch, involved)])
        done = len(ready)
    rows = min(batch, 8)
    groups = batch // rows
    up = layer.cols
    down = 12 // layer.readers
    dk = stage.out_k
    chunk = math.gcd(dk, 96)
    tiles = 96 * up + dk * down
    rt, wt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, bank, r, vc in workers.assignments:
        idx = bank * layer.readers + r
        src = normalized if sparse and 16 <= idx < 22 else b.x
        rt[c.x][c.y] = [layer.weights.buffer_address(), bank, vc, r * tiles * 2048]
        wt[c.x][c.y] = [
            idx,
            src.buffer_address(),
            projected.buffer_address(),
            mixed.buffer_address(),
            b.partial.buffer_address(),
            *(stage.xy if sparse else (0, 0)),
            *b.rows[:batch],
            *(peers if striped else []),
        ]

    def build():
        def activation(index, count):
            return workers._cb(index, BF16, 64 * rows, count * groups, tiny=True, rows=rows)

        cbs = [
            activation(0, 96),
            workers._cb(1, BF16, 2048, chunk * depth),
            activation(2, dk),
            activation(16, up),
            activation(17, down),
        ]
        if striped:
            cbs.append(workers._cb(18, BF16, 2048, math.ceil(batch * down / 32)))
        reader = ttnn.KernelDescriptor(
            kernel_source=str(stream.KERNEL_DIR / "stream_linear_reader.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[1, chunk, tiles // chunk, 2048, stream._page_bytes(chunk, 2048), depth],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(gdp.HERE / "striped.cpp" if striped else HERE / "transport.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[up, down, dk, rows, batch, stage.in_width],
            runtime_args=wt,
            defines=[("INDEXER", "1")] if sparse else [],
            config=ttnn.WriterConfigDescriptor(),
        )
        project = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "project.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[up, down, dk, chunk, groups],
            runtime_args=[],
            config=compute(),
        )
        extra, kernels = b.program(layer.wide, site, peers, res, out, batch, ready, done)
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, involved, 0) for i in (1, 2)]
        return ttnn.ProgramDescriptor(
            kernels=[reader, writer, project, *fragment, *kernels], semaphores=sems + signals, cbs=cbs + mem + extra
        )

    plan = b.sending_program(build, site, workers.cores, batch)
    tensors = [res, layer.weights, layer.wide.gamma, *b.tensors(site), *state, mixed]
    if projected is not res:
        tensors.append(projected)
    tensors.append(out)
    return lambda: ttnn.generic_op(tensors, plan), b.x, b.update
