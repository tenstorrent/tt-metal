# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash stages on Blaze's chunk, packed forward, D2D and completion interfaces."""


from loguru import logger
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words, pad_chunks
from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController

from ..reference.model import NemoChonkReference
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
            moe_impl="block",
            tp_shard_kv=True,
            hf_model_path=path,
        )
        runtime = cls(mesh, hf_config, {}, cfg)
        if p.weight_cache_path is not None:
            # The donor's complete-transformer cache is separate from these
            # optional routed sources. Conversion is lazy at the first FFN.
            from .weight_cache import claim_routed_cache

            folder = claim_routed_cache(p.weight_cache_path, runtime.ref.ckpt, mesh.arch())
            runtime.model.set_routed_cache(folder)
        return runtime

    @property
    def activation_planes(self):
        return 3

    def _build_model(self, state_dict):
        cfg = self.config
        first = cfg.first_layer_idx
        self.ref = NemoChonkReference(
            {"paths.hf": cfg.hf_model_path, "reference.weight_dtype": "bfloat16"},
            layers=range(first, first + cfg.num_layers),
        )
        self.model = FlashDecoderStage(
            self.mesh_device,
            self.ref,
            first // 26,
            users=cfg.num_users,
            forward_chunks=cfg.forward_chunks,
            kv_only_last_layer=cfg.kv_only_last_layer,
        )
        self.model_built = True
        self._prefixes = {}

    def compile(self, kv_caches):
        if self.compiled:
            return
        width = self.config.forward_chunks
        self._use_tail_trace = self.config.use_trace and width == 1
        # Rotated restarts still need eager cache clearing and a padded MoE
        # head. Warm both before persistent buffers overlap trace scratch.
        chunks = [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(width)]
        record = None
        if self.config.use_trace:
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
            if self._use_tail_trace:
                # Prepare both dynamic cache clears without sending D2H
                # acknowledgments, even if the service registered early.
                self._tail_forward(kv_caches, capture=False)
                ttnn.synchronize_device(self.mesh_device)
        # Drop warm-up offsets. Only this map tracks the current request on each slot.
        self._prefixes = kv_caches.live_prefixes
        self._prefixes.clear()
        self.compiled = True

    _tail_traces = None
    _use_tail_trace = False

    def _tail_forward(self, kv_caches, capture):
        # Keep the socket pages and 16 cache slots of the original F1 trace.
        out = self._forward_flash(kv_caches, 1, tail=True)
        self._outputs_into_persistent(out, capture=capture)

    def _capture_trace_chunk(self, kv_caches):
        before = self._controller.trace_bytes() if self._use_tail_trace else 0
        super()._capture_trace_chunk(kv_caches)
        self._mark_trace_output()
        if not self._use_tail_trace:
            return
        # Apply Blaze's capture headroom to the pair. Keep eager tails when
        # there is no room for both paths. The full captures remain usable.
        need = self._controller.trace_bytes() - before
        free = self._trace_room()
        if free < 1.25 * need:
            logger.warning(
                f"[trace] F1 tails stay eager. {free / 2**20:.1f} MiB free, "
                f"{1.25 * need / 2**20:.1f} MiB requested for the extra captures."
            )
            return
        self._tail_traces = {}
        for dispatch in (False, True):
            if dispatch and self._dispatch_captures is None:
                continue
            controller = SubDeviceTraceController(self.mesh_device)
            if self._on_layer_complete is not None:
                controller.set_layer_ack_callback(self._on_layer_complete)
            with self._use_trace_controller(controller, dispatch=dispatch):
                before = self.mesh_device.num_program_cache_entries()
                self._capture_into(controller, lambda: self._tail_forward(kv_caches, capture=True))
                self._tail_traces[dispatch] = controller
                if self.mesh_device.num_program_cache_entries() != before:
                    raise RuntimeError("Flash tail capture compiled a new program")
        logger.info(
            f"[trace] Flash F1 short chunks from layer {self.config.first_layer_idx} "
            f"captured {len(self._tail_traces)} paths, {self._controller.trace_bytes() / 2**20:.2f} MiB total"
        )

    def release_captures(self):
        if self._tail_traces is not None:
            for controller in self._tail_traces.values():
                controller.release()
            self._tail_traces = None
        super().release_captures()

    def _traces_tail(self, start, end):
        return (
            bool(self._tail_traces)
            and start is not None
            and end is not None
            and start % CHUNK == 0
            and 0 < end - start < CHUNK
        )

    def _chunk_trace_controller(self, start, end):
        if self._traces_tail(start, end):
            return self._tail_traces[self._replays_dispatching(start)]
        return super()._chunk_trace_controller(start, end)

    def _capture_trace_packed(self, kv_caches):
        super()._capture_trace_packed(kv_caches)
        self._mark_trace_output()

    def _mark_trace_output(self):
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

    def _forward_flash(self, kv_caches, live, *, tail=False):
        """Use the same per-lane records for recurrent state and ordered layer acknowledgments."""
        width = self.config.forward_chunks
        if width == 1:
            records = [(self._trace_metadata.scalars, self._trace_metadata_msg)]
            padding = self._trace_metadata_msg if tail else None
        else:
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

        # F1 may register D2H before compile. The startup drain covers only
        # capture's warm forward, not the dispatch and gather compile passes.
        notify = self.compiled and (self._trace_d2h_service is not None or self._controller.has_layer_ack())
        x = self._trace_input
        # The placeholder defines a static tile shape only. Every slot, position
        # and read bound in this path comes from the staged metadata.
        chunks = [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(live)]
        if tail:
            # Choose the masked MoE head and both KV clears. The persistent
            # record supplies the real length to every kernel at replay.
            chunks = [PrefillChunk(0, 0, CHUNK - 1)]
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

    def _validated_prefixes(self, chunks):
        prefixes = self._prefixes.copy()
        for c in chunks:
            if not c.is_empty and c.actual_start == 0:
                prefixes[c.slot_id] = 0
        return prefixes, self.model.stage.validate_forward(chunks, prefix_lengths=prefixes)

    def _run(self, x, state, chunks, d2h_service, metadata_msg):
        if len(chunks) != self.config.forward_chunks:
            raise ValueError("Forward width does not match the Flash socket")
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

        def hidden(layer, configs, streams):
            self._on_layer_hidden(layer, streams)

        out, updated = self.model.forward(
            inputs,
            state,
            chunks=chunks,
            prefix_lengths=prefixes,
            moe_metadata=metadata_msg,
            on_write=ack if notify else None,
            after_layer=hidden if self._on_layer_hidden is not None else None,
        )
        result = None if self.config.is_last_rank else to_planes(out)
        # CQ-ordered submissions may follow immediately. Host callbacks synchronize
        # in send_layer_ack, device records stay ordered behind their writes.
        self._prefixes.update(updated)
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
        if not self.compiled:
            raise RuntimeError("Compile the Flash stage before prefill")
        chunks = [PrefillChunk(slot_id, actual_start, actual_end)]
        if not self.config.use_trace:
            return self._run(input_tensor, kv_caches, chunks, d2h_service, metadata_msg)
        if not self._trace_captured:
            raise RuntimeError("Capture the Flash stage before replay")
        # The runner supplies the same service on the eager and traced paths.
        # Replay already owns its D2H destination, so a different one would
        # acknowledge the wrong consumer. Partial chunks use that same service.
        if metadata_msg is None or (d2h_service is not None and d2h_service is not self._trace_d2h_service):
            raise ValueError("Traced F1 requires socket metadata and pre-registered completion transport")
        _, updated = self._validated_prefixes(chunks)
        whole = actual_start % CHUNK == 0 and actual_end - actual_start == CHUNK
        if whole or self._traces_tail(actual_start, actual_end):
            result = super().prefill_chunk(
                input_tensor,
                kv_caches,
                slot_id=slot_id,
                actual_start=actual_start,
                actual_end=actual_end,
                request_id=request_id,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
            )
            self._prefixes.update(updated)
            return result

        # Keep rotated stripes and any uncaptured tails on the warmed eager
        # path, at the same receive, send and ack addresses.
        self._stage_chunk(input_tensor, metadata_msg, None, (), None)
        out = self._run(self._trace_input, kv_caches, chunks, self._trace_d2h_service, self._trace_metadata_msg)
        if out is not None:
            ttnn.copy(out, self._trace_output)
        return self._trace_output

    def prefill_forward(self, input_tensor, kv_caches, chunks, *, request_id=None, d2h_service=None, metadata_msg=None):
        if not self.compiled:
            raise RuntimeError("Compile the Flash stage before prefill")
        if len(chunks) != self.config.forward_chunks:
            raise ValueError("Forward width does not match the Flash socket")
        if self.config.use_trace and len(chunks) == 1:
            c = chunks[0]
            return self.prefill_chunk(
                input_tensor,
                kv_caches,
                slot_id=c.slot_id,
                actual_start=c.actual_start,
                actual_end=c.actual_end,
                request_id=request_id,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
            )
        if not self.config.use_trace:
            return self._run(input_tensor, kv_caches, chunks, d2h_service, metadata_msg)
        if not self._trace_captured:
            raise RuntimeError("Capture the Flash stage before replay")
        if metadata_msg is None or (d2h_service is not None and d2h_service is not self._trace_d2h_service):
            raise ValueError("Traced F4 requires socket metadata and pre-registered completion transport")
        _, updated = self._validated_prefixes(chunks)
        if all(c.is_empty or (c.actual_start % CHUNK == 0 and c.actual_end - c.actual_start == CHUNK) for c in chunks):
            # Blaze refreshes the per-lane records when a D2H service consumes them.
            # The recurrent scan also needs those records in a standalone replay.
            if self._trace_d2h_service is None:
                self._write_packed_ack_records(chunks)
            result = super().prefill_forward(
                input_tensor, kv_caches, chunks, request_id, d2h_service, metadata_msg=metadata_msg
            )
            self._prefixes.update(updated)
            return result

        # Keep the captured socket addresses while running unaligned or short lanes eagerly.
        self._stage_packed(input_tensor, chunks, metadata_msg)
        out = self._run(self._trace_input, kv_caches, chunks, self._trace_d2h_service, self._trace_metadata_msg)
        if out is not None:
            ttnn.copy(out, self._trace_output)
        return self._trace_output

    def kv_migration_stages(self, kv_caches, first_layer_idx=None, num_my_layers=None):
        return migration_stages(self.model.stage, kv_caches)

    def build_kv_chunk_table(self, kv_caches, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        return serialize_table(self.ref.cfg, stage_layouts, users=self.config.num_users, path=path)
