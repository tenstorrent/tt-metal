# SPDX-License-Identifier: Apache-2.0
"""Persistent CQ0 buffers, trace ownership and readback for the QB2 generator."""

import torch

import ttnn

from ..serving.sampler.device import Sampler
from .dispatch import configure_sampler


class Runtime:
    def __init__(self, mesh, *, sampler=True, penalty_capacity=0):
        self.mesh = mesh
        self.mapper = ttnn.ReplicateTensorToMesh(mesh)
        self.sampler = Sampler(mesh, penalty_capacity=penalty_capacity) if sampler else None
        if self.sampler is not None:
            configure_sampler(self.sampler)
        first = ttnn.MeshCoordinate(0, 0)
        self.read_range = ttnn.MeshCoordinateRange(first, first)

    def zeros(self, rows, width, *, unsigned=False):
        dtype = ttnn.uint32 if unsigned else ttnn.int32
        host = ttnn.from_torch(
            torch.zeros(rows, width, dtype=torch.int32),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self.mapper,
        )
        return ttnn.to_device(host, self.mesh)

    def put(self, dst, data):
        host = ttnn.from_torch(
            data.contiguous(), dtype=dst.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.mapper
        )
        ttnn.copy_host_to_device_tensor(host, dst)

    def set_policy(self, packed):
        self.put(self.sampler.params, torch.from_numpy(packed.view("int32")).reshape(1, 64))

    def bind_sample(self, logits, tokens, positions, batch, *, policy=None):
        return self.sampler.bind(logits, tokens, positions, batch, policy=policy)

    def capture(self, op):
        self.mesh.set_program_cache_misses_allowed(False)
        try:
            trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                try:
                    op()
                finally:
                    ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
            except BaseException:
                ttnn.release_trace(self.mesh, trace)
                raise
            return trace
        finally:
            self.mesh.set_program_cache_misses_allowed(True)

    def trace_budget(self, batch):
        dram = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.TRACE)
        print(
            f"Trace arena after B{batch} capture, per chip"
            f" allocated={view.total_bytes_allocated_per_bank * view.num_banks}"
            f" free={view.total_bytes_free_per_bank * view.num_banks}"
            f" total={view.total_bytes_per_bank * view.num_banks} bytes"
            f" DRAM free={dram.total_bytes_free_per_bank * dram.num_banks}"
            f" largest_per_bank={dram.largest_contiguous_bytes_free_per_bank} bytes",
            flush=True,
        )

    def replay(self, trace):
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)

    def sync(self):
        ttnn.synchronize_device(self.mesh)

    def release(self, trace):
        ttnn.release_trace(self.mesh, trace)

    def token_view(self, tokens):
        return ttnn.get_device_tensors(tokens)[0]

    def read(self, tensor, *, tokens, asynchronous):
        host = ttnn.from_device(tensor, blocking=not asynchronous)
        if not asynchronous:
            return host, []
        # Only the replicated token's first chip needs a completion event.
        event = ttnn.record_event(self.mesh, 0, device_range=self.read_range if tokens else None)
        return host, [event]

    def to_host(self, handle, *, tokens, count):
        if tokens:
            return ttnn.to_torch(ttnn.get_device_tensors(handle)[0]).flatten()[:count].to(torch.int64).view(count, 1)
        shards = ttnn.get_device_tensors(handle)
        if len(shards) != 4:
            raise ValueError("Expected TP4 vocabulary shards")
        return torch.cat([ttnn.to_torch(t).reshape(-1, 65536)[:count] for t in shards], 1).unsqueeze(1)
