# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash stages on Blaze's chunk, packed forward, D2D and completion interfaces."""


from weakref import ref

from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words, pad_chunks
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import FlashWeights
from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

from .migration import build_table, migration_stages
from .stage import CHUNK


class FlashRuntime(TtPrefillRuntime):
    """Reuse token upload, warm-up inputs, ack records and host sink wiring from Blaze."""

    MODEL_CLS = FlashDecoderStage

    @property
    def activation_planes(self):
        return 3

    def _resolve_trunk_weights(self, state_dict):
        # The native checkpoint exposes weights one layer at a time. Every cache miss
        # has real source data, including routed experts loaded by the shared block.
        self.weights = FlashWeights(self.config.hf_model_path)
        return self.weights, False

    def _new_model(self, **kwargs):
        return self.MODEL_CLS(
            kwargs["mesh_device"],
            kwargs["state_dict"],
            kwargs["first_layer_idx"] // kwargs["num_layers"],
            users=self.config.num_users,
            forward_chunks=kwargs["forward_chunks"],
            kv_only_last_layer=kwargs["kv_only_last_layer"],
            cache_path=kwargs["weight_cache_path"],
        )

    def compile(self, kv_caches):
        if self.compiled:
            self._check_state(kv_caches)
            return
        self._bind_cache(kv_caches)
        width = self.config.forward_chunks
        # A rotated F1 restart can still need the unmasked eager MoE head.
        # Trace preparation warms the masked head and device-addressed cache writes.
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
        self.live_prefixes.clear()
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
        if self.config.forward_chunks > 1:
            return self._forward_traced_packed(kv_caches)
        # A short placeholder selects the masked head. The device record supplies
        # the actual length on replay, for both full chunks and short tails.
        return self._run(
            self._trace_input,
            kv_caches,
            [PrefillChunk(0, 0, CHUNK - 1)],
            self._trace_d2h_service,
            self._trace_metadata_msg,
            records=[(self._trace_metadata.scalars, self._trace_metadata_msg)],
        )

    def _forward_traced_packed(self, kv_caches, active_chunks=None):
        width = self.config.forward_chunks
        live = width if active_chunks is None else active_chunks
        if width != 4 or not 1 <= live <= width:
            raise ValueError("Expected 1 to 4 live chunks for an F4 trace")
        chunks = [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(live)]
        records = [(m.scalars, ack) for m, ack in zip(self._packed_metadata, self._packed_ack_records, strict=True)]
        return self._run(
            self._trace_input,
            kv_caches,
            pad_chunks(chunks, width),
            self._trace_d2h_service,
            self._packed_padding.forward_metadata,
            records=records,
        )

    def _bind_cache(self, state):
        # Traces are bound to the engine's allocations. A weak reference guards
        # against substituting another cache without extending its lifetime.
        self._compiled_cache = ref(state)
        self.live_prefixes = {}

    def _check_state(self, state):
        if state is None or state is not self._compiled_cache():
            raise ValueError("Flash was compiled with a different cache")

    def _prefixes(self, chunks):
        # A fresh request may replace an older, longer prefix on this slot.
        prefixes = self.live_prefixes.copy()
        for c in chunks:
            if not c.is_empty and c.actual_start == 0:
                prefixes[c.slot_id] = 0
        return prefixes

    def _run(self, x, state, chunks, d2h_service, metadata_msg, *, records=None):
        """Eager runs and trace captures share the same layer order and completion path."""
        capturing = records is not None
        if capturing:
            # Warm-up precedes the startup drain. Only capture should emit acknowledgments.
            notify = self.compiled and (d2h_service is not None or self._controller.has_layer_ack())
            prefixes = {0: 0}
        else:
            prefixes = self._prefixes(chunks)
            if d2h_service is not None and self._layer_completion_sink is not None:
                raise ValueError("Choose one layer completion transport")
            if d2h_service is not None:
                if len(chunks) > 1:
                    # Reject a malformed pack before touching the live acknowledgment records.
                    self.model.stage.validate_forward(chunks, prefix_lengths=prefixes)
                    self._ensure_packed_ack_records()
                    self._write_packed_ack_records(chunks)
                elif metadata_msg is None:
                    raise ValueError("F1 device acknowledgments require socket metadata")
            notify = d2h_service is not None or self._layer_completion_sink is not None

        def ack(layer, lane, c):
            record = metadata_msg
            if capturing:
                record = records[lane][1]
            elif d2h_service is not None and len(chunks) > 1:
                record = self._packed_ack_records[lane]
            send_layer_ack(
                mesh_device=self.mesh_device,
                global_layer_idx=layer,
                d2h_service=d2h_service,
                metadata_msg=record,
                on_layer_complete=None
                if capturing
                else self._layer_complete_cb(c.slot_id, c.actual_start, c.actual_end),
                trace_controller=self._controller if capturing else None,
            )

        out, updated = self.model.forward(
            x,
            state,
            chunks=chunks,
            prefix_lengths=prefixes,
            device_chunks=records,
            moe_metadata=metadata_msg,
            on_write=ack if notify else None,
            after_layer=None if capturing else self._on_layer_hidden,
        )
        if not capturing:
            self.live_prefixes.update(updated)
        return None if self.config.is_last_rank else out

    def prefill_chunk(self, input_tensor, kv_caches, *, slot_id, actual_start, actual_end, **kwargs):
        chunk = PrefillChunk(slot_id, actual_start, actual_end)
        return self.prefill_forward(input_tensor, kv_caches, [chunk], **kwargs)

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
        updated = self.model.stage.validate_forward(chunks, prefix_lengths=self._prefixes(chunks))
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
        self.live_prefixes.update(updated)
        return result

    def kv_migration_stages(self, kv_caches, first_layer_idx=None, num_my_layers=None):
        return migration_stages(self.model.stage, kv_caches)

    def build_kv_chunk_table(self, kv_caches, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        return build_table(self.weights.cfg, stage_layouts, state=kv_caches, users=self.config.num_users, path=path)
