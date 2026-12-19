# SPDX-License-Identifier: Apache-2.0
"""Single-program batched dense FFN using the B1 DRAM stream layout."""

import ttnn

from ..dense import BF16, coords, stream
from ..terminal.head import compute
from .wide import HERE


def bind_dense(dense, b, site, res, out, batch):
    """Bind preloaded TP4 weights and the shared multirow boundary."""
    if batch not in (2, 4, 8, 16) or dense.readers not in (3, 4):
        raise ValueError("Expected B2..16 with three or four readers per DRAM bank")
    workers = stream._BankStreamOp(dense.mesh_device, dense.readers, exclude=b.exclude)
    peers = coords(dense.mesh_device, [item[0] for item in workers.assignments])
    rows = min(batch, 8)
    groups = batch // rows
    cols = 12 // dense.readers
    chunk, depth = 32, 4
    rt, wt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, bank, reader, vc in workers.assignments:
        rt[core.x][core.y] = [dense.weights.buffer_address(), bank, vc, reader * cols * 2 * 96 * 2048]
        wt[core.x][core.y] = [
            b.x.buffer_address(),
            b.partial.buffer_address(),
            bank * dense.readers + reader,
            *b.rows[:batch],
            *peers,
        ]

    def build():
        cb = workers._cb
        flags = [("NEMO_WIDE_DENSE", "1")] if dense.wide_dense else []
        pitch = 128 if flags else 64
        hidden = ttnn.float32 if flags else BF16
        cbs = [
            cb(0, BF16, 64 * rows, (1 if flags else 2) * 96 * groups, tiny=True, rows=rows),
            cb(1, BF16, 2048, chunk * depth),
            cb(16, hidden, pitch * rows, cols * groups, tiny=True, rows=rows),
            cb(18, BF16, 2048, (cols * batch + 31) // 32),
        ]
        if flags:
            cbs.extend(
                [
                    cb(2, ttnn.float32, 128 * rows, 96 * groups, tiny=True, rows=rows),
                    cb(17, BF16, 64 * rows, cols * groups, tiny=True, rows=rows),
                ]
            )
        reader = ttnn.KernelDescriptor(
            kernel_source=str(stream.KERNEL_DIR / "stream_linear_reader.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[1, chunk, 2 * cols * (96 // chunk), 2048, stream._page_bytes(chunk, 2048), depth],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "dense_writer.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[cols, groups, rows],
            runtime_args=wt,
            defines=flags,
            config=ttnn.WriterConfigDescriptor(),
        )
        matmul = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "dense_compute.cpp"),
            core_ranges=workers.cores,
            compile_time_args=[cols, groups, chunk],
            runtime_args=[],
            defines=flags + ([("NEMO_FFN_TP", "1")] if dense.dense_tp else []),
            config=compute(),
        )
        extra, kernels = b.program(dense.wide, site, peers, res, out, batch, ffn_tp=dense.dense_tp)
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, workers.cores.merge(b.cores), 0) for i in (1, 2)]
        return ttnn.ProgramDescriptor(kernels=[reader, writer, matmul, *kernels], semaphores=sems, cbs=cbs + extra)

    program = b.sending_program(build, site, workers.cores, batch)
    tensors = [res, dense.weights, dense.wide.gamma, *b.tensors(site), out]
    return lambda: ttnn.generic_op(tensors, program), b.x, b.update
