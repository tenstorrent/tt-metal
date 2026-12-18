# SPDX-License-Identifier: Apache-2.0
"""Mix and RMS-normalize the last wide residual, then stream the TP4 output matrix."""

from pathlib import Path

import torch

import ttnn

from ..dense import BF16, HIDDEN, args, coords, flat, ring, stream

HERE = Path(__file__).resolve().parent


def layout(shard, reader, readers):
    """Place a [65536,3072] vocabulary slice in contiguous 32-token columns per DRAM bank."""
    columns = shard.reshape(8, readers, 256 // readers, 32, HIDDEN)[:, reader]
    return columns.transpose(-1, -2).reshape(8, -1, 32).transpose(0, 1).reshape(-1, 256)


def compute():
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )


class _Readout:
    _cb = ring.DecodeBoundary._cb

    def __init__(self, mesh, ckpt):
        self.core = ttnn.CoreCoord(*ring.BOUNDARY_CORE)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        xy = mesh.worker_core_from_logical_core(self.core)
        self.xy = (xy.x, xy.y)
        self.scalars = [ring._f32_bits(v) for v in ckpt("wide_residual_readout.read_logit").sigmoid().tolist()]
        self.gamma = ttnn.from_torch(
            ckpt.raw("norm.weight").reshape(1, 1, 1, HIDDEN),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def program(self, res, x, peers, batch, rows, offset, metadata, boundary):
        cb = self._cb
        mode = 2 if metadata is not None else int(offset is not None)
        source = metadata.buffer_address() if metadata is not None else offset or 0
        workers = ()
        if boundary is not None:
            mode = 3
            workers = boundary.rows[:batch]
        cbs = [
            cb(3, batch * 9 * 2048, tensor=None if mode else res),
            cb(5, 3 * 2048),
            cb(6, 2048),
            cb(7, 3 * 2048),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 3 * 2048, tensor=x if batch == 1 else None),
            cb(11, 3 * 4096, ttnn.float32),
        ]
        prepare = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prepare.cpp"),
            core_ranges=self.cores,
            compile_time_args=[
                len(peers),
                batch,
                rows,
                mode,
                *ttnn.TensorAccessorArgs(self.gamma).get_compile_time_args(),
            ],
            runtime_args=args(
                self.core,
                [self.gamma.buffer_address(), x.buffer_address(), *peers, res.buffer_address(), source, *workers],
            ),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        readout = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "readout.cpp"),
            core_ranges=self.cores,
            compile_time_args=[batch],
            runtime_args=args(self.core, self.scalars),
            config=compute(),
        )
        return cbs, [prepare, readout]


class Head(stream._BankStreamOp):
    def __init__(self, mesh, ckpt, readers=4):
        if tuple(mesh.shape) != (1, 4) or readers not in (1, 2, 4, 8):
            raise ValueError("Expected TP4 ring and a power of two up to eight readers per bank")
        super().__init__(mesh, readers, exclude=(ring.BOUNDARY_CORE,))
        self.readout = _Readout(mesh, ckpt)
        self.peers = coords(mesh, [a[0] for a in self.assignments])
        w = ckpt.raw("output.weight")
        # A separate tensor for each reader ordinal bounds the largest host transfer.
        self.weights = []
        memory = stream.stream_weight_memory_config(mesh, (256 // readers) * HIDDEN)
        for r in range(readers):
            host = ttnn.from_torch(
                torch.stack([layout(shard, r, readers) for shard in w.chunk(4)]).unsqueeze(0),
                dtype=BF16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=(None, 1)),
            )
            self.weights.append(ttnn.to_device(host, mesh, memory_config=memory))

    def bind(self, res, batch=1, *, scratch=None, offset=None, metadata=None, boundary=None):
        """Return (run, logits) with 64 pages of 1,024 FP32 values per row per rank.

        An offset selects one token (three residual rows) from interleaved
        prompt DRAM. Alternatively a metadata page selects the final valid
        row at replay time. Decode reads from a flat L1 buffer by default.
        With boundary supplied, each of its row cores holds one residual.
        """
        run, logits, _ = self.bind_with_readout(
            res, batch, scratch=scratch, offset=offset, metadata=metadata, boundary=boundary
        )
        return run, logits

    def bind_with_readout(self, res, batch=1, *, scratch=None, offset=None, metadata=None, boundary=None):
        if boundary is not None and (metadata is not None or offset is not None or boundary.capacity < batch):
            raise ValueError("Expected a sharded decode batch within the boundary capacity")
        if metadata is not None:
            if (
                offset is not None
                or metadata.dtype != ttnn.int32
                or metadata.layout != ttnn.ROW_MAJOR_LAYOUT
                or tuple(metadata.shape) != (1, 32)
            ):
                raise ValueError("Use one INT32 [1,32] metadata page instead of a static offset")
            offset = 0
        if offset is not None:
            if (
                batch != 1
                or not isinstance(offset, int)
                or offset < 0
                or len(res.shape) != 2
                or res.shape[-1] != HIDDEN
                or res.shape[0] < 3 * (offset + 1)
                or res.dtype != BF16
                or res.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise ValueError("Expected a valid prompt row in a [3*T,3072] BF16 residual and batch=1")
        elif (
            batch not in (1, 2, 4, 8, 16)
            or list(res.shape)[:3] != [1, 1, 32]
            or res.shape[-1] < 288 * batch
            or res.dtype != BF16
        ):
            raise ValueError("Use a contiguous flat residual with 9 pages per row and a power-of-two batch <= 16")
        rows = min(batch, 8)
        groups = batch // rows
        cols = 256 // self.readers
        # Alternate buckets never run concurrently on CQ0. They may share a
        # single upper-capacity flat buffer for the normalized activations.
        x = flat(self.mesh_device, 3 * batch) if scratch is None else scratch
        if list(x.shape)[:3] != [1, 1, 32] or x.shape[-1] < 96 * batch or x.dtype != BF16:
            raise ValueError("Readout scratch must hold at least 3 flat BF16 pages per row")
        logits = ttnn.empty(
            [batch, 64, 1024],
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        read_rt = ttnn.RuntimeArgs()
        write_rt = ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            read_rt[core.x][core.y] = [self.weights[r].buffer_address(), bank, vc, 0]
            write_rt[core.x][core.y] = [
                logits.buffer_address(),
                x.buffer_address(),
                *self.readout.xy,
                (bank * self.readers + r) * cols,
            ]

        cbs, kernels = self.readout.program(res, x, self.peers, batch, rows, offset, metadata, boundary)
        # Four 32-tile windows leave room for the persistent batched residuals.
        chunk, depth = 32, 4
        cbs += [
            self._cb(0, BF16, 64 * rows, 96 * groups, tiny=True, rows=rows),
            self._cb(1, BF16, 2048, chunk * depth),
            self._cb(16, ttnn.float32, 128 * rows, 4 * groups, tiny=True, rows=rows),
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(stream.KERNEL_DIR / "stream_linear_reader.cpp"),
            core_ranges=self.cores,
            compile_time_args=[1, chunk, cols * (96 // chunk), 2048, stream._page_bytes(chunk, 2048), depth],
            runtime_args=read_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "scatter.cpp"),
            core_ranges=self.cores,
            compile_time_args=[cols, groups, rows, *ttnn.TensorAccessorArgs(logits).get_compile_time_args()],
            runtime_args=write_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        project = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "project.cpp"),
            core_ranges=self.cores,
            compile_time_args=[cols, groups, chunk],
            runtime_args=[],
            config=compute(),
        )
        sem = ttnn.SemaphoreDescriptor(1, ttnn.CoreType.WORKER, self.cores.merge(self.readout.cores), 0)
        program = ttnn.ProgramDescriptor(kernels=[reader, writer, project, *kernels], semaphores=[sem], cbs=cbs)
        tensors = [res, *self.weights, self.readout.gamma, x, *([] if metadata is None else [metadata]), logits]
        return lambda: ttnn.generic_op(tensors, program), logits, x
