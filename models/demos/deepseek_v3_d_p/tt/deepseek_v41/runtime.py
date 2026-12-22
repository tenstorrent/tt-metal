# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serial prefill runtime. External slot storage and all captured inputs have fixed addresses."""

import os
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.input_staging import chunk_record_words, chunk_rows, device_record, fill_record
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words, validate_chunks
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import CHUNK
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import CapturedCall, SubDeviceTraceController

from .slot_storage import STRIPE_ROWS, history_stride
from .stage import FlashStage


class FlashRuntime:
    stages_chunk_metadata = True

    def __init__(self, mesh, checkpoint, params, *, dispatch_from=None):
        # None keeps the gather control. Zero forces dispatch from the first chunk.
        if dispatch_from is not None and dispatch_from < 0:
            raise ValueError("Flash KV dispatch threshold must be nonnegative")
        self.dispatch_from = dispatch_from
        self._dispatch_max = None
        self.mesh_device = mesh
        self.config = params
        self.checkpoint = checkpoint
        self.traces = {}
        self.overlap = None
        self.sink = None
        self.service = None
        self.stage = None

    def set_layer_completion_sink(self, sink):
        self.sink = sink

    def set_d2h_ack_service(self, service):
        if self.traces:
            raise RuntimeError("Acknowledgement service is fixed for the captured trace")
        if service is not None and self.config.forward_chunks > 1:
            raise ValueError("Packed Flash uses host acknowledgements")
        self.service = service

    def warmup_ack_count(self):
        return FlashConfig.NUM_LAYERS if self.config.use_trace and self.service is not None else 0

    def _delivery_modes(self):
        if self.dispatch_from is None:
            return (False,)
        return (True,) if self.dispatch_from == 0 else (False, True)

    def _use_dispatch(self, starts):
        # A packed forward has a single trace. Use compact delivery for the
        # entire forward when any real chunk reaches the threshold.
        return self.dispatch_from is not None and any(start >= self.dispatch_from for start in starts)

    def _set_delivery(self, dispatch):
        if self.dispatch_from is not None:
            self.stage.scratch.dispatching = dispatch
            # Reuse the delivery traces. Gather ranks 1024 directly. Dispatch
            # builds maxima and ranks 2048 without a second runtime cutoff.
            self.stage.scratch.block_max = self._dispatch_max if dispatch else None

    def compile(self, kv_cache):
        if self.stage is not None:
            raise RuntimeError("Flash runtime already bound")
        if kv_cache.state.has_history:
            raise RuntimeError("Warmup requires a fresh Flash cache")
        mesh = self.mesh_device
        if self.dispatch_from is not None and (
            self.dispatch_from + CHUNK > kv_cache.max_seq_len
            or not ttnn.experimental.is_sparse_kv_dispatch_supported(
                mesh, STRIPE_ROWS, 32 * history_stride(kv_cache.max_seq_len // 2), self.config.num_links
            )
        ):
            self.dispatch_from = None
        self.stage = FlashStage(
            mesh,
            self.checkpoint,
            Path(self.config.weight_cache_path),
            kv_cache,
            dispatch_from=self.dispatch_from,
            two_level_cutover=0 if self.dispatch_from is not None else None,
            num_links=self.config.num_links,
        )
        if self.dispatch_from is not None:
            self._dispatch_max = self.stage.scratch.block_max
        width = self.config.forward_chunks
        rows = torch.zeros(8, 1, width * (CHUNK // 8), dtype=torch.int32)
        self.ids = _upload_ids(rows, mesh, mesh_shape=(8, 4), sp_axis=0)
        warm = chunk_record_words(PrefillChunk(0, 0, CHUNK))
        self.records = [device_record(warm, mesh) for _ in range(width)]
        profile = os.getenv("TT_SPARSE_MLA_OVERLAP_PROFILE", FlashConfig.sparse_mla_overlap_profile).lower()
        if self.dispatch_from != 0 and profile not in ("", "0", "off", "none"):
            self.overlap = self.stage.scratch
            self.overlap.enable_overlap(profile)
        try:
            for dispatch in self._delivery_modes():
                self._set_delivery(dispatch)
                for _ in range(2):
                    self._run(width)
            ttnn.synchronize_device(mesh)
        except BaseException:
            self.release_trace()
            raise

    def claim_persistent_input(self) -> ttnn.Tensor:
        """The shared runner drains H2D tokens straight into the captured address."""
        return self.ids

    def _run(self, count, *, service=None, on_layer_complete=None):
        def ready(layer, aliases=()):
            send_layer_ack(
                mesh_device=self.mesh_device,
                global_layer_idx=layer,
                alias_layer_ids=aliases,
                d2h_service=service,
                metadata_msg=self.records[0],  # Device ACKs are single-chunk and capture this fixed address.
                on_layer_complete=on_layer_complete,
                trace_controller=None,
            )

        callback = ready if service is not None or on_layer_complete is not None else None
        # Each SP row holds one rotated segment per chunk. Keep the stage's
        # 160-row working set and serialize both segments on the same queue.
        for index in range(count):
            ids = self.ids
            if self.config.forward_chunks > 1:
                ids = chunk_rows(ids, index, CHUNK // 8)
            self.stage(ids, self.records[index], on_ready=callback)

    def _bound(self, kv_cache):
        if self.stage is None or self.stage.served is not kv_cache:
            raise ValueError("Compile with the same serving cache before dispatch")

    def capture_trace(self, kv_cache):
        self._bound(kv_cache)
        if not self.config.use_trace or self.traces or kv_cache.state.has_history:
            raise RuntimeError("Capture once on a fresh trace-enabled stage")
        counts = range(1, self.config.forward_chunks + 1)
        mesh = self.mesh_device
        modes = self._delivery_modes()
        programs = [(count, dispatch) for dispatch in modes for count in counts]
        try:
            # Warm both variants without emitting a second set of service ACKs.
            for count, dispatch in programs:
                self._set_delivery(dispatch)
                self._run(count, service=self.service if dispatch == modes[0] else None)
            ttnn.synchronize_device(mesh)
            # A padded final forward replays only real chunks.
            for count, dispatch in programs:
                self._set_delivery(dispatch)
                if len(programs) > 1:
                    before = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
                if self.overlap is None:
                    trace = self.traces[count, dispatch] = CapturedCall(mesh)
                    trace.capture(lambda count=count: self._run(count, service=self.service))
                else:
                    # Each chunk contains three manager regions. Record the
                    # boundaries in one program per real packed chunk count.
                    trace = self.traces[count, dispatch] = self.overlap.controller = SubDeviceTraceController(mesh)
                    trace.begin_capture()
                    try:
                        self._run(count, service=self.service)
                        trace.end_capture()
                    except BaseException:
                        trace.abort_capture()
                        raise
                    logger.info(f"Flash trace chunks={count} segments={trace.num_segments}")
                if len(programs) > 1:
                    after = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
                    size = (
                        after.total_bytes_allocated_per_bank - before.total_bytes_allocated_per_bank
                    ) * after.num_banks
                    room = after.largest_contiguous_bytes_free_per_bank * after.num_banks
                    logger.info(
                        f"Flash trace chunks={count} dispatch={dispatch} bytes_per_chip={size} contiguous_free={room}"
                    )
                    # Like GLM, allow a quarter extra for the planner/dispatch
                    # capture. Check each following capture before allocating.
                    if count < self.config.forward_chunks and room < 2 * size:
                        raise RuntimeError("Increase PREFILL_TRACE_REGION_SIZE for two packed Flash chunks")
                    if count == 1 and not dispatch and len(modes) == 2:
                        dispatch_size = (5 * size + 3) // 4
                    if (
                        not dispatch
                        and count == self.config.forward_chunks
                        and len(modes) == 2
                        and room < dispatch_size
                    ):
                        raise RuntimeError("Increase PREFILL_TRACE_REGION_SIZE for Flash KV dispatch")
        except BaseException:
            self.release_trace()
            raise

    def release_trace(self):
        if self.traces:
            ttnn.synchronize_device(self.mesh_device)
            for trace in self.traces.values():
                trace.release()
            self.traces.clear()
        if self.overlap is not None:
            self.overlap.release_overlap()
            self.overlap = None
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
        chunk = PrefillChunk(slot_id, actual_start, actual_end)
        self.prefill_forward(
            input_tensor, kv_cache, [chunk], request_id=request_id, d2h_service=d2h_service, metadata_msg=metadata_msg
        )

    def prefill_forward(self, input_tensor, kv_cache, chunks, *, request_id=0, d2h_service=None, metadata_msg=None):
        """Admit the entire forward before staging any record. Replay once per forward."""
        self._bound(kv_cache)
        trace = self.config.use_trace
        width = self.config.forward_chunks
        if width > 1 and d2h_service is not None:
            raise ValueError("Packed Flash uses host acknowledgements")
        if trace and d2h_service is not None and d2h_service is not self.service:
            raise ValueError("Unexpected service for captured trace")
        state = kv_cache.state
        validate_chunks(
            chunks, chunk_size=CHUNK, forward_chunks=width, num_users=len(state.ends), max_seq_len=state.max_seq_len
        )
        real = [c for c in chunks if not c.is_empty]
        dispatch = self._use_dispatch(c.actual_start for c in real)
        if trace and (len(real), dispatch) not in self.traces:
            raise RuntimeError("Trace must be captured before the first request")
        # validate_chunks guarantees one consecutive run per slot. Only
        # the first chunk of a run needs history from a previous forward.
        for i, c in enumerate(real):
            if not i or real[i - 1].slot_id != c.slot_id:
                state.validate(c)
        if metadata_msg is not None:
            # Direct callers can supply a redundant record. The shared runner
            # passes only the decoded fields. Compare uint32 empty sentinels too.
            words = [w & 0xFFFFFFFF for w in forward_metadata_words(chunks, width)]
            if ttnn.is_tensor_storage_on_device(metadata_msg):
                metadata_msg = ttnn.from_device(metadata_msg)
            replicas = ttnn.get_device_tensors(metadata_msg)
            if not replicas or any(ttnn.to_torch(replica).flatten().tolist() != words for replica in replicas):
                raise ValueError(f"Flash metadata does not match {chunks}")

        for index, c in enumerate(real):
            fill_record(self.records[index], chunk_record_words(c))
        self._stage_input(input_tensor, self.ids)
        service = self.service if trace else d2h_service

        def notify(layer):
            for c in real:
                self.sink.layers_completed(layer, layer + 1, c.slot_id, c.actual_start, c.actual_end)

        self._set_delivery(dispatch)
        if trace:
            program = self.traces[len(real), dispatch]
            if self.overlap is None:
                program.replay()
            else:
                try:
                    program.replay(sync=False)
                except BaseException:
                    # A failed segment can leave the overlap manager loaded.
                    self.mesh_device.clear_loaded_sub_device_manager()
                    self.overlap.ccl.reset_sparse_mla_overlap_semaphores()
                    raise
        else:
            eager_sink = notify if width == 1 and self.sink is not None else None
            self._run(len(real), service=service, on_layer_complete=eager_sink)
        ttnn.synchronize_device(self.mesh_device)
        for c in real:
            state.commit(c)
        # The full forward is already fenced. Deliver in layer-major order without another sync.
        if (trace or width > 1) and service is None and self.sink is not None:
            for layer in range(FlashConfig.NUM_LAYERS):
                notify(layer)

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
