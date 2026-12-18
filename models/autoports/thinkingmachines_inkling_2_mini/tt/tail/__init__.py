# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TT kernels at the entrance and exit of the 48-layer text backbone."""

import logging
import operator
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..layer import buffer, kernel, workers
from ..packing import column_tiles
from ..rectangles import front_routes

_LOG = logging.getLogger(__name__)
VOCAB = 200058
LOCAL = 50016
EMBED = Path(__file__).with_name("embed.cpp")
PROJECT = Path(__file__).with_name("project.cpp")


def _row_buffer(cores, index, dtype, size, count=1):
    return ttnn.CBDescriptor(
        total_size=size * count,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
    )


def _compute():
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    config.enable_trisc2_rvv = True
    return config


def _check(tensor, shape, dtype):
    if list(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"Need row-major {shape} {dtype}, got {tensor.shape} {tensor.dtype} {tensor.layout}")


class Tail:
    def __init__(self, mesh, checkpoint):
        self.mesh = mesh
        ckpt = checkpoint if isinstance(checkpoint, Checkpoint) else Checkpoint(checkpoint)
        # Bound individual mesh transfers even when four ranks replicate the table.
        self.embed_table = []
        for i, chunk in enumerate(ckpt.raw("embed.weight").split(16384)):
            self.embed_table.append(self.replicate(chunk.clone(), ttnn.bfloat16))
            ttnn.synchronize_device(mesh)
            _LOG.info("Embedding section %s uploaded", i)
        self.embed_gamma = self.replicate(ckpt.tensor("embed_norm.weight").reshape(1, -1))
        self.params = self.replicate(
            torch.stack((ckpt.tensor("attn_res.output_query").flatten(), ckpt.tensor("norm.weight").flatten()))
        )
        self.weight = []
        matrix = ckpt.raw("unembed.weight")[: 4 * LOCAL].view(4, LOCAL, 2304)
        for i, part in enumerate(matrix.chunk(3, dim=1)):
            packed = column_tiles(part.reshape(-1, 2304)).reshape(-1, 32)
            host = ttnn.from_torch(
                packed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
            )
            self.weight.append(ttnn.to_device(host, mesh))
            ttnn.synchronize_device(mesh)
            _LOG.info("Projection section %s uploaded", i)
        self.coords, self.cores = workers(72)
        xy = [mesh.worker_core_from_logical_core(c) for c in self.coords]
        self.routes = front_routes([(c.x, c.y) for c in xy])

    def replicate(self, tensor, dtype=ttnn.float32):
        host = ttnn.from_torch(
            tensor.contiguous(),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        return ttnn.to_device(host, self.mesh)

    def allocate(self, rows, cols=2304):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, cols]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def embed(self, ids, rows, *, out=None):
        """Read IDs from replicated int32 [1,round_up(rows,32)]. Return replicated FP32 [rows,2304]."""
        if rows < 1:
            raise ValueError(rows)
        if out is None:
            out = self.allocate(rows)
        _check(ids, [1, ((rows + 31) // 32) * 32], ttnn.int32)
        _check(out, [rows, 2304], ttnn.float32)
        coords, cores = workers(min(rows, 72))
        table, scale = self.embed_table, self.embed_gamma
        desc = ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    EMBED,
                    cores,
                    [ids, table[0], scale],
                    ttnn.ReaderConfigDescriptor(),
                    [
                        (
                            c,
                            [
                                i,
                                rows,
                                ids.buffer_address(),
                                scale.buffer_address(),
                                *[t.buffer_address() for t in table],
                            ],
                        )
                        for i, c in enumerate(coords)
                    ],
                ),
                kernel(
                    EMBED,
                    cores,
                    [out],
                    ttnn.WriterConfigDescriptor(),
                    [(c, [i, rows, out.buffer_address()]) for i, c in enumerate(coords)],
                ),
                kernel(EMBED, cores, [], _compute(), [(c, [i, rows]) for i, c in enumerate(coords)]),
            ],
            cbs=[
                _row_buffer(cores, 0, ttnn.bfloat16, 4608),
                _row_buffer(cores, 1, ttnn.float32, 9216),
                _row_buffer(cores, 2, ttnn.uint32, 128),
                _row_buffer(cores, 3, ttnn.uint32, 128),
                _row_buffer(cores, 16, ttnn.float32, 9216),
            ],
            semaphores=[],
        )
        ttnn.generic_op([ids, *table, scale, out], desc)
        return out

    def project(self, states, rows, *, out=None, hidden=None, last_indices=None):
        """Produce local logits [rows,50016]. Host last_indices selects source rows in the five buffers."""
        if rows not in range(1, 33) or len(states) != 5:
            raise ValueError((rows, len(states)))
        if out is None:
            out = self.allocate(rows, LOCAL)
        _check(out, [rows, LOCAL], ttnn.float32)
        source_rows = rows if last_indices is None else states[0].shape[0]
        selected = list(range(rows)) if last_indices is None else list(map(operator.index, last_indices))
        if len(selected) != rows or min(selected) < 0 or max(selected) >= source_rows:
            raise ValueError((selected, source_rows))
        for state in states:
            _check(state, [source_rows, 2304], ttnn.float32)
        aux = []
        if hidden is not None:
            _check(hidden, [rows, 2304], ttnn.float32)
            aux.append(hidden)
        coords, cores = self.coords, self.cores
        tensors = [*states, self.params, *aux, out]
        rt = [s.buffer_address() for s in states] + [
            self.params.buffer_address(),
            hidden.buffer_address() if aux else 0,
            out.buffer_address(),
        ]
        desc = ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    PROJECT,
                    cores,
                    [self.weight[0]],
                    ttnn.ReaderConfigDescriptor(),
                    [(c, [i, rows, *[w.buffer_address() for w in self.weight]]) for i, c in enumerate(coords)],
                ),
                kernel(
                    PROJECT,
                    cores,
                    [states[0], self.params, out],
                    ttnn.WriterConfigDescriptor(),
                    [(c, [i, rows, *rt, selected[i] if i < rows else 0, *self.routes]) for i, c in enumerate(coords)],
                ),
                kernel(PROJECT, cores, [], _compute(), [(c, [i, rows]) for i, c in enumerate(coords)]),
            ],
            cbs=[
                buffer(cores, 0, ttnn.bfloat16, 72),
                buffer(cores, 1, ttnn.bfloat16, 16),
                buffer(cores, 2, ttnn.bfloat16, 72),
                _row_buffer(cores, 6, ttnn.float32, 9216, 7),
                _row_buffer(cores, 7, ttnn.float32, 9216, 2),
                buffer(cores, 16, ttnn.float32, 2),
            ],
            semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)],
        )
        ttnn.generic_op([*self.weight, *tensors], desc)
        return out

    def to_host(self, logits):
        """Concatenate four column shards and trim to the active vocabulary."""
        rows = logits.shape[0]
        data = ttnn.to_torch(logits, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        shards = data.reshape(4, rows, LOCAL)
        if rows == 1:
            return shards.reshape(1, -1)[:, :VOCAB].contiguous()
        return torch.cat([shards[0], shards[1], shards[2], shards[3, :, : VOCAB - 3 * LOCAL]], dim=1)
