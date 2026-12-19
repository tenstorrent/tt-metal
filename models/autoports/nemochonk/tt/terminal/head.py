# SPDX-License-Identifier: Apache-2.0
"""Mix and RMS-normalize the last wide residual, then stream the TP4 output matrix."""

from copy import copy
from pathlib import Path

import torch

import ttnn

from ..dense import BF16, HIDDEN, args, coords, flat, ring, stream
from .plan import plan

HERE = Path(__file__).resolve().parent


def layout(shard, stripe):
    """Place a [65536,3072] vocabulary slice in contiguous 32-token columns per DRAM bank."""
    columns = shard.reshape(8, 256, 32, HIDDEN)[:, stripe.start : stripe.start + stripe.columns]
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

    def program(self, res, x, peers, batch, rows, offset, metadata, boundary, helpers, stripes, segments=()):
        cb = self._cb
        mode = 2 if metadata is not None else int(offset is not None)
        source = metadata.buffer_address() if metadata is not None else offset or 0
        workers = ()
        if boundary is not None:
            mode = 3
            workers = boundary.rows[:batch]
        if segments:
            assert helpers and boundary is None and len(segments) == batch
            mode = 4
            workers = [page.buffer_address() for page in segments]
        local_batch = 1 if helpers else batch
        fp32 = res.dtype == ttnn.float32
        page = 4096 if fp32 else 2048
        cbs = [
            cb(3, local_batch * 9 * page, res.dtype, tensor=None if mode else res),
            cb(5, 3 * 2048),
            cb(6, 2048),
            cb(7, 3 * page, res.dtype),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 3 * 2048, tensor=x if batch == 1 else None),
            cb(11, 3 * 4096, ttnn.float32),
        ]
        if helpers:
            readout_rt = ttnn.RuntimeArgs()
            prepare_rt = ttnn.RuntimeArgs()
            for row, c in enumerate(helpers):
                readout_rt[c.x][c.y] = self.scalars
                prepare_rt[c.x][c.y] = [
                    self.gamma.buffer_address(),
                    x.buffer_address(),
                    res.buffer_address(),
                    workers[row],
                    row,
                    *stripes,
                    *peers,
                ]
        else:
            readout_rt = args(self.core, self.scalars)
            prepare_rt = args(
                self.core,
                [self.gamma.buffer_address(), x.buffer_address(), *peers, res.buffer_address(), source, *workers],
            )
        prepare = ttnn.KernelDescriptor(
            kernel_source=str(HERE / ("prepare_parallel.cpp" if helpers else "prepare.cpp")),
            core_ranges=self.cores,
            compile_time_args=[
                len(peers),
                batch,
                rows,
                mode,
                *ttnn.TensorAccessorArgs(self.gamma).get_compile_time_args(),
            ],
            runtime_args=prepare_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        config = compute()
        flags = []
        if fp32:
            from ..gdp.prefill_op import compute_config

            assert mode in (1, 2, 4) and local_batch == 1
            prepare.defines = [("NEMO_FP32_IN", "1")]
            flags = [("NEMO_FP32_IN", "1"), ("EXACT_MIX", "1"), ("NEMO_RMS_SCALE", "1")]
            config = compute_config([3, 7, 8, 11])
        readout = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "readout.cpp"),
            core_ranges=self.cores,
            compile_time_args=[local_batch],
            runtime_args=readout_rt,
            defines=flags,
            config=config,
        )
        return cbs, [prepare, readout]


class Head(stream._BankStreamOp):
    parallel_readout = True
    native_16 = False
    weight_stream = "control"

    def _helpers(self, batch):
        # Keep the scratch owner first and the projection reader placement
        # unchanged. Prefer the residual owners when free.
        from ..batch.wide import placement

        grid = self.mesh_device.compute_with_storage_grid_size()
        busy = {(c.x, c.y) for c, *_ in self.assignments}
        choices = dict.fromkeys(
            [*placement(self.mesh_device, batch), *((x, y) for y in range(grid.y) for x in range(grid.x))]
        )
        cores = [ttnn.CoreCoord(*xy) for xy in choices if xy not in busy][:batch]
        assert len(cores) == batch and (cores[0].x, cores[0].y) == ring.BOUNDARY_CORE
        return cores

    def __init__(self, mesh, ckpt, readers=4, *, precision="bf16"):
        if tuple(mesh.shape) != (1, 4):
            raise ValueError("Expected TP4 ring")
        self.stripes = plan(precision, readers)
        super().__init__(mesh, readers, exclude=(ring.BOUNDARY_CORE,))
        self.readout = _Readout(mesh, ckpt)
        self.peers = coords(mesh, [a[0] for a in self.assignments])
        w = ckpt.raw("output.weight")
        # A separate tensor for each reader ordinal bounds the largest host transfer.
        self.weights = []
        for stripe in self.stripes:
            memory = stream.stream_weight_memory_config(mesh, stripe.columns * HIDDEN)
            host = ttnn.from_torch(
                torch.stack([layout(shard, stripe) for shard in w.chunk(4)]).unsqueeze(0),
                dtype=ttnn.bfloat8_b if stripe.bfp8 else BF16,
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
                or res.dtype not in (BF16, ttnn.float32)
                or res.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise ValueError("Expected a valid prompt row in a [3*T,3072] BF16 or FP32 residual and batch=1")
        elif (
            batch not in (1, 2, 4, 8, 16)
            or list(res.shape)[:3] != [1, 1, 32]
            or res.shape[-1] < 288 * batch
            or res.dtype != BF16
        ):
            raise ValueError("Use a contiguous flat residual with 9 pages per row and a power-of-two batch <= 16")
        return self._batch(res, batch, scratch, offset, metadata, boundary)

    def bind_segments(self, res, segments, scratch):
        """Select independent final rows and scatter to one logit tensor per sampler."""
        batch = len(segments)
        if not self.parallel_readout or batch not in (4, 8, 16):
            raise ValueError("Segmented readout needs 4, 8 or 16 readout helpers")
        if (
            len(res.shape) != 2
            or res.shape[-1] != HIDDEN
            or res.shape[0] < 3 * 128 * batch
            or res.dtype not in (BF16, ttnn.float32)
            or res.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError("Expected three interleaved BF16 or FP32 residuals per physical prompt row")
        for page in segments:
            if page.dtype != ttnn.int32 or page.layout != ttnn.ROW_MAJOR_LAYOUT or tuple(page.shape) != (1, 32):
                raise ValueError("Use one INT32 [1,32] metadata page per prompt")
        run, logits, _ = self._batch(res, batch, scratch, None, None, None, segments)
        return run, logits

    def _batch(self, res, batch, scratch, offset, metadata, boundary, segments=()):
        # A 16-row native tile and two 8-row tiles need identical CB
        # bytes. Keep the alternate layout local to sharded readout.
        native = batch == 16 and self.native_16 and self.parallel_readout and boundary is not None
        rows = 16 if native else min(batch, 8)
        groups = batch // rows
        # Alternate buckets never run concurrently on CQ0. They may share a
        # single upper-capacity flat buffer for the normalized activations.
        x = flat(self.mesh_device, 3 * batch) if scratch is None else scratch
        if list(x.shape)[:3] != [1, 1, 32] or x.shape[-1] < 96 * batch or x.dtype != BF16:
            raise ValueError("Readout scratch must hold at least 3 flat BF16 pages per row")
        outputs = [
            ttnn.empty(
                [1 if segments else batch, 64, 1024],
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(batch if segments else 1)
        ]
        helpers = (
            self._helpers(batch) if self.parallel_readout and (boundary is not None or segments) and batch > 1 else []
        )
        stripes = coords(self.mesh_device, helpers)
        reader = copy(self.readout)
        if helpers:
            reader.cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in helpers])
        cbs, readout = reader.program(
            res, x, self.peers, batch, rows, offset, metadata, boundary, helpers, stripes, segments
        )
        participants = self.cores.merge(reader.cores)
        if helpers:
            # One descriptor over the entire program places the stripe at
            # the same L1 address on every sender, owner and reader.
            shared = copy(reader)
            shared.cores = participants
            cbs.insert(0, shared._cb(12, 6144))
        # Each precision has its own disjoint CB formats and compile-time
        # block counts. Preserve the global placement and virtual channels.
        kernels = []
        groups_by_format = dict.fromkeys((s.columns, s.bfp8) for s in self.stripes)
        for cols, bfp8 in groups_by_format:
            group = copy(self)
            group._keep(lambda _, r: (self.stripes[r].columns, self.stripes[r].bfp8) == (cols, bfp8))
            buffers, workers = group._projection(
                x, outputs[0], rows, groups, cols, bfp8, stripes, outputs if segments else ()
            )
            cbs.extend(buffers)
            kernels.extend(workers)
        sem = ttnn.SemaphoreDescriptor(1, ttnn.CoreType.WORKER, participants, 0)
        program = ttnn.ProgramDescriptor(kernels=[*kernels, *readout], semaphores=[sem], cbs=cbs)
        tensors = [
            res,
            *self.weights,
            self.readout.gamma,
            x,
            *([] if metadata is None else [metadata]),
            *segments,
            *outputs,
        ]
        logits = outputs if segments else outputs[0]
        return lambda: ttnn.generic_op(tensors, program), logits, x

    def _projection(self, x, logits, rows, groups, cols, bfp8, stripes, targets=()):
        read_rt = ttnn.RuntimeArgs()
        write_rt = ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            read_rt[core.x][core.y] = [self.weights[r].buffer_address(), bank, vc, 0]
            write_rt[core.x][core.y] = [
                logits.buffer_address(),
                x.buffer_address(),
                *self.readout.xy,
                bank * 256 + self.stripes[r].start,
                *stripes,
                *(t.buffer_address() for t in targets),
            ]

        from ..output_stream import weight_plan

        chunk, depth, window = weight_plan(self.weight_stream, rows * groups, bfp8)
        assert 96 % chunk == 0 and depth % window == 0
        dtype = ttnn.bfloat8_b if bfp8 else BF16
        tile_bytes = stream.TILE_BYTES[dtype]
        cbs = [
            self._cb(0, BF16, 64 * rows, 96 * groups, tiny=True, rows=rows),
            self._cb(1, dtype, tile_bytes, chunk * depth),
            self._cb(16, ttnn.float32, 128 * rows, 4 * groups, tiny=True, rows=rows),
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(
                stream.KERNEL_DIR / "stream_linear_reader.cpp" if window == 2 else HERE / "column_reader.cpp"
            ),
            core_ranges=self.cores,
            compile_time_args=[
                1,
                chunk,
                cols * (96 // chunk),
                tile_bytes,
                stream._page_bytes(chunk, tile_bytes),
                depth,
                *([] if window == 2 else [window]),
            ],
            runtime_args=read_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "scatter.cpp"),
            core_ranges=self.cores,
            compile_time_args=[cols, groups, rows, *ttnn.TensorAccessorArgs(logits).get_compile_time_args()],
            runtime_args=write_rt,
            defines=([("STRIPED_READOUT", "1")] if stripes else [])
            + ([("NEMO_SEGMENT_LOGITS", "1")] if targets else []),
            config=ttnn.WriterConfigDescriptor(),
        )
        project = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "project.cpp"),
            core_ranges=self.cores,
            compile_time_args=[cols, groups, chunk],
            runtime_args=[],
            config=compute(),
        )
        return cbs, [reader, writer, project]
