# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serial prefill runtime. External slot storage and all captured inputs have fixed addresses."""

from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words

from .stage import FlashStage


class FlashRuntime:
    stages_chunk_metadata = True

    def __init__(self, mesh, checkpoint, params):
        self.mesh_device = mesh
        self.config = params
        self.checkpoint = checkpoint
        self.trace = None
        self.sink = None
        self.service = None
        self.stage = None

    def set_layer_completion_sink(self, sink):
        self.sink = sink

    def set_d2h_ack_service(self, service):
        if self.trace is not None:
            raise RuntimeError("Acknowledgement service is fixed for the captured trace")
        self.service = service

    def warmup_ack_count(self):
        return 40 if self.config.use_trace and self.service is not None else 0

    def _device_ack(self, layer):
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(self.service, metadata=self.record)

    def compile(self, kv_cache):
        if self.stage is not None:
            raise RuntimeError("Flash runtime already bound")
        mesh = self.mesh_device
        self.stage = FlashStage(mesh, self.checkpoint, Path(self.config.weight_cache_path), kv_cache)
        self.ids = ttnn.from_torch(
            torch.zeros(8, 1, 640, dtype=torch.int32),
            dtype=ttnn.uint32,
            device=mesh,
            mesh_mapper=ttnn.create_mesh_mapper(
                mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
            ),
        )
        self.record = ttnn.from_torch(torch.tensor([0, 0, 5120]).view(1, 1, 1, 3), dtype=ttnn.uint32, device=mesh)
        for _ in range(2):
            self.stage(self.ids, self.record)
        ttnn.synchronize_device(mesh)

    def claim_persistent_input(self) -> ttnn.Tensor:
        """The shared runner drains H2D tokens straight into the captured address."""
        return self.ids

    def _bound(self, kv_cache):
        if self.stage is None or self.stage.served is not kv_cache:
            raise ValueError("Compile with the same serving cache before dispatch")

    def capture_trace(self, kv_cache):
        self._bound(kv_cache)
        if not self.config.use_trace or self.trace is not None or any(kv_cache.state.ends):
            raise RuntimeError("Capture once on a fresh trace-enabled stage")
        callback = self._device_ack if self.service is not None else None
        self.stage(self.ids, self.record, on_ready=callback)
        ttnn.synchronize_device(self.mesh_device)
        trace = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        try:
            try:
                self.stage(self.ids, self.record, on_ready=callback)
            finally:
                ttnn.end_trace_capture(self.mesh_device, trace, cq_id=0)
        except Exception:
            ttnn.release_trace(self.mesh_device, trace)
            raise
        self.trace = trace

    def release_trace(self):
        if self.trace is not None:
            ttnn.synchronize_device(self.mesh_device)
            ttnn.release_trace(self.mesh_device, self.trace)
            self.trace = None
        self.service = None

    @staticmethod
    def _stage_input(src, dst):
        # Producer uploads must target allocations made before capture. A
        # transient to_device buffer can alias storage used during replay.
        if ttnn.is_tensor_storage_on_device(src):
            if src.buffer_address() != dst.buffer_address():
                ttnn.copy(src, dst)
        else:
            ttnn.copy_host_to_device_tensor(src, dst)

    def prefill_chunk(
        self,
        input_tensor,
        kv_cache,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
    ):
        """Take a single server payload. The host and wire bounds must describe the same request."""
        self._bound(kv_cache)
        trace = self.config.use_trace
        if trace and self.trace is None:
            raise RuntimeError("Trace must be captured before the first request")
        if trace and d2h_service is not None and d2h_service is not self.service:
            raise ValueError("Unexpected service for captured trace")
        chunk = PrefillChunk(slot_id, actual_start, actual_end)
        kv_cache.state.validate(chunk)
        words = forward_metadata_words([chunk], 1)
        if metadata_msg is not None:
            # Direct callers can supply a redundant record. Check every replica
            # before staging anything. The runner passes only the decoded fields.
            if ttnn.is_tensor_storage_on_device(metadata_msg):
                metadata_msg = ttnn.from_device(metadata_msg)
            replicas = ttnn.get_device_tensors(metadata_msg)
            if not replicas or any(ttnn.to_torch(replica).flatten().tolist() != words for replica in replicas):
                raise ValueError(f"Flash metadata does not match {chunk}")

        # Only the admitted chunk drives KV writes, state and acknowledgements.
        host = ttnn.from_torch(
            torch.tensor(words).view(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        ttnn.copy_host_to_device_tensor(host, self.record)
        self._stage_input(input_tensor, self.ids)
        service = self.service if trace else d2h_service

        def ready(layer):
            if service is not None:
                ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(service, metadata=self.record)
            elif self.sink is not None:
                if not trace:
                    ttnn.synchronize_device(self.mesh_device)
                self.sink.layers_completed(layer, layer + 1, slot_id, actual_start, actual_end)

        if trace:
            ttnn.execute_trace(self.mesh_device, self.trace, cq_id=0, blocking=False)
        else:
            self.stage(self.ids, self.record, on_ready=ready)
        ttnn.synchronize_device(self.mesh_device)
        kv_cache.state.commit(chunk)
        if trace and service is None and self.sink is not None:
            for layer in range(40):
                ready(layer)

    def kv_migration_stages(self, kv_cache, first_layer_idx, num_layers):
        from models.demos.common.prefill.runners.migration import KvCacheStage

        self._bound(kv_cache)
        if (first_layer_idx, num_layers) != (0, 40):
            raise ValueError("SC1 has one stage for all 40 logical layers")
        return [KvCacheStage(t.buffer_address(), 0, 40) for t in kv_cache.buffers]

    def build_kv_chunk_table(self, kv_cache, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        self._bound(kv_cache)
        if first_layer_idx or num_my_layers not in (None, 40):
            raise ValueError("Expected one complete SC1 stage")
        table = kv_cache.address_table(stage_layouts)
        ttnn.experimental.disaggregation.export_to_protobuf_file(table, str(path))
        return str(path)
