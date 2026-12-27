# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash stages on Blaze's chunk, packed forward, D2D and completion interfaces."""


from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words, pad_chunks
from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

from ..reference.weights import FlashWeights
from .decoder import FlashDecoderStage
from .migration import migration_stages, serialize_table
from .model_config import FlashConfig
from .stage import CHUNK


def to_planes(x):
    """The common activation socket carries one plane per residual stream."""
    n = x.shape[2]
    if tuple(x.shape) != (1, 1, n, 4224) or x.dtype != ttnn.bfloat16:
        raise ValueError("Expected a packed Flash residual")
    return ttnn.concat([ttnn.slice(x, [0, 0, 0, i * 1408], [1, 1, n, (i + 1) * 1408]) for i in range(3)], dim=1)


def from_planes(x):
    n = x.shape[2]
    if tuple(x.shape) != (1, 3, n, 1408) or x.dtype != ttnn.bfloat16:
        raise ValueError("Expected three Flash socket planes")
    return ttnn.concat([ttnn.slice(x, [0, i, 0, 0], [1, i + 1, n, 1408]) for i in range(3)], dim=3)


class FlashRuntime(TtPrefillRuntime):
    """Reuse token upload, warm-up inputs, ack records and host sink wiring from Blaze."""

    @classmethod
    def create(cls, mesh, hf_config, p, path):
        topology = per_axis_topology(mesh_device=mesh)
        if topology != (ttnn.Topology.Linear, ttnn.Topology.Ring):
            raise ValueError("Flash requires Y line and X ring on the opened mesh")
        cfg = TtPrefillRuntimeConfig(
            num_layers=p.num_layers,
            first_layer_idx=p.first_layer_idx,
            is_first_rank=p.is_first_rank,
            is_last_rank=p.is_last_rank,
            kv_only_last_layer=p.kv_only_last_layer,
            max_seq_len=p.max_seq_len,
            mesh_shape=p.mesh_shape,
            sp_axis=p.sp_axis,
            tp_axis=p.tp_axis,
            num_links=p.num_links,
            topology=topology,
            capacity_factor=p.capacity_factor,
            gate_fallback_mode=GateComputeMode[p.gate_mode_name],
            chunk_size=p.chunk_size,
            num_users=p.num_users,
            forward_tokens_budget=p.chunk_size * p.forward_chunks,
            use_trace=p.use_trace,
            model_cfg=FlashConfig,
            sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
            moe_impl=FlashConfig.MOE_IMPL,
            tp_shard_kv=True,
            hf_model_path=path,
            weight_cache_path=p.weight_cache_path,
        )
        return cls(mesh, hf_config, {}, cfg)

    @property
    def activation_planes(self):
        return 3

    def _build_model(self, state_dict):
        cfg = self.config
        first = cfg.first_layer_idx
        self.weights = FlashWeights(cfg.hf_model_path)
        self.model = FlashDecoderStage(
            self.mesh_device,
            self.weights,
            first // cfg.num_layers,
            users=cfg.num_users,
            forward_chunks=cfg.forward_chunks,
            kv_only_last_layer=cfg.kv_only_last_layer,
            cache_path=cfg.weight_cache_path,
        )
        self.model_built = True

    def compile(self, kv_caches):
        if self.compiled:
            self._check_state(kv_caches)
            return
        self._state = kv_caches
        width = self.config.forward_chunks
        # A rotated F1 restart can still need the unmasked eager MoE head.
        # Trace preparation warms the masked head and both dynamic cache clears.
        chunks = [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(width)]
        record = None
        if self.config.use_trace and width > 1:
            chunks[-1] = PrefillChunk(0, (width - 1) * CHUNK, width * CHUNK - 1)
            record = self._meta_words_dev(tuple(forward_metadata_words(chunks, width)))
        x = self._packed_warm_input(chunks)
        self._run(x, kv_caches, chunks, None, record)
        if self.config.use_trace:
            self.model.warm_eager_transport(kv_caches)
        ttnn.synchronize_device(self.mesh_device)
        if self.config.use_trace:
            prepare = self._prepare_trace if width == 1 else self._prepare_trace_packed
            prepare(kv_caches)
        # Drop warm-up offsets. Only this map tracks the current request on each slot.
        kv_caches.live_prefixes.clear()
        self.compiled = True

    def capture_trace(self, kv_caches):
        self._check_state(kv_caches)
        if not self.config.use_trace or self._trace_captured:
            return
        super().capture_trace(kv_caches)
        if self._trace_output is not None:
            # The last segment produces this activation and overwrites it
            # on every replay. Keep tracking all program and state buffers.
            acknowledge_corruptible(self._trace_output)

    def _forward_traced(self, kv_caches):
        return self._forward_flash(kv_caches, self.config.forward_chunks)

    def _forward_traced_packed(self, kv_caches, active_chunks=None):
        # Blaze records additional graphs for the live prefixes that fit.
        # Every graph shares the full trace's socket buffers and cache owners.
        width = self.config.forward_chunks
        live = width if active_chunks is None else active_chunks
        if width != 4 or not 1 <= live <= width:
            raise ValueError("Expected 1 to 4 live chunks for an F4 trace")
        return self._forward_flash(kv_caches, live)

    def _forward_flash(self, kv_caches, live):
        """Use the same per-lane records for recurrent state and ordered layer acknowledgments."""
        width = self.config.forward_chunks
        if width == 1:
            # Choose the masked MoE head. The device record supplies the
            # real length for both full chunks and short tails.
            chunks = [PrefillChunk(0, 0, CHUNK - 1)]
            padding = self._trace_metadata_msg
            records = [(self._trace_metadata.scalars, padding)]
        else:
            chunks = [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(live)]
            records = [
                (meta.scalars, ack) for meta, ack in zip(self._packed_metadata, self._packed_ack_records, strict=True)
            ]
            padding = self._packed_padding.forward_metadata

        def ack(layer, lane, chunk):
            send_layer_ack(
                mesh_device=self.mesh_device,
                global_layer_idx=layer,
                tag_layer=True,
                d2h_service=self._trace_d2h_service,
                metadata_msg=records[lane][1],
                on_layer_complete=None,
                trace_controller=self._controller,
            )

        # The startup drain covers only the warm forward at capture.
        # Suppress acknowledgments during the earlier compile passes.
        notify = self.compiled and (self._trace_d2h_service is not None or self._controller.has_layer_ack())
        x = self._trace_input
        out, _ = self.model.forward(
            x if self.config.is_first_rank else from_planes(x),
            kv_caches,
            chunks=pad_chunks(chunks, width),
            prefix_lengths={0: 0},
            device_chunks=records,
            moe_metadata=padding,
            on_write=ack if notify else None,
        )
        return None if self.config.is_last_rank else to_planes(out)

    def _check_state(self, state):
        # Traces capture this allocation and its live prefix lengths together.
        if state is not self._state:
            raise ValueError("Flash was compiled with a different cache")

    def _validated_prefixes(self, chunks):
        prefixes = self._state.live_prefixes.copy()
        for c in chunks:
            if not c.is_empty and c.actual_start == 0:
                prefixes[c.slot_id] = 0
        return prefixes, self.model.stage.validate_forward(chunks, prefix_lengths=prefixes)

    def _run(self, x, state, chunks, d2h_service, metadata_msg):
        if d2h_service is not None and self._layer_completion_sink is not None:
            raise ValueError("Choose one layer completion transport")
        if d2h_service is not None and len(chunks) == 1 and metadata_msg is None:
            raise ValueError("F1 device acknowledgments require socket metadata")
        prefixes, _ = self._validated_prefixes(chunks)
        if d2h_service is not None and len(chunks) > 1:
            self._ensure_packed_ack_records()
            self._write_packed_ack_records(chunks)

        def ack(layer, lane, c):
            record = metadata_msg
            if d2h_service is not None and len(chunks) > 1:
                record = self._packed_ack_records[lane]
            send_layer_ack(
                mesh_device=self.mesh_device,
                global_layer_idx=layer,
                tag_layer=True,
                d2h_service=d2h_service,
                metadata_msg=record,
                on_layer_complete=self._layer_complete_cb(c.slot_id, c.actual_start, c.actual_end),
                trace_controller=None,
            )

        inputs = x if self.config.is_first_rank else from_planes(x)
        notify = d2h_service is not None or self._layer_completion_sink is not None

        out, updated = self.model.forward(
            inputs,
            state,
            chunks=chunks,
            prefix_lengths=prefixes,
            moe_metadata=metadata_msg,
            on_write=ack if notify else None,
            after_layer=self._on_layer_hidden,
        )
        result = None if self.config.is_last_rank else to_planes(out)
        # CQ-ordered submissions may follow immediately. Host callbacks synchronize
        # in send_layer_ack, device records stay ordered behind their writes.
        state.live_prefixes.update(updated)
        return result

    def prefill_chunk(
        self,
        input_tensor,
        kv_caches,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=None,
        d2h_service=None,
        metadata_msg=None,
    ):
        return self.prefill_forward(
            input_tensor,
            kv_caches,
            [PrefillChunk(slot_id, actual_start, actual_end)],
            request_id=request_id,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
        )

    def prefill_forward(self, input_tensor, kv_caches, chunks, *, request_id=None, d2h_service=None, metadata_msg=None):
        if not self.compiled:
            raise RuntimeError("Compile the Flash stage before prefill")
        self._check_state(kv_caches)
        width = len(chunks)
        if width != self.config.forward_chunks:
            raise ValueError("Forward width does not match the Flash socket")
        if not self.config.use_trace:
            return self._run(input_tensor, kv_caches, chunks, d2h_service, metadata_msg)
        if not self._trace_captured:
            raise RuntimeError("Capture the Flash stage before replay")
        if metadata_msg is None or (d2h_service is not None and d2h_service is not self._trace_d2h_service):
            raise ValueError(f"Traced F{width} requires socket metadata and pre-registered completion transport")
        _, updated = self._validated_prefixes(chunks)
        aligned = all(c.is_empty or c.actual_start % CHUNK == 0 for c in chunks)
        first = chunks[0]
        if not aligned:
            # Keep socket addresses stable for rotated restarts.
            if width == 1:
                self._stage_chunk(input_tensor, metadata_msg, None, (), None)
            else:
                self._stage_packed(input_tensor, chunks, metadata_msg)
            out = self._run(self._trace_input, kv_caches, chunks, self._trace_d2h_service, self._trace_metadata_msg)
            self._outputs_into_persistent(out, capture=True)
            return self._trace_output

        if width == 1:
            result = super().prefill_chunk(
                input_tensor,
                kv_caches,
                slot_id=first.slot_id,
                actual_start=first.actual_start,
                actual_end=first.actual_end,
                request_id=request_id,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
            )
        else:
            # Packed recurrent state needs the per-lane records even without D2H.
            if self._trace_d2h_service is None:
                self._write_packed_ack_records(chunks)
            result = super().prefill_forward(
                input_tensor, kv_caches, chunks, request_id, d2h_service, metadata_msg=metadata_msg
            )
        kv_caches.live_prefixes.update(updated)
        return result

    def kv_migration_stages(self, kv_caches, first_layer_idx=None, num_my_layers=None):
        return migration_stages(self.model.stage, kv_caches)

    def build_kv_chunk_table(self, kv_caches, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        return serialize_table(self.weights.cfg, stage_layouts, users=self.config.num_users, path=path)
