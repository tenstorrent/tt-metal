# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The prefill runner's runtime (models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md): one chunk at a time of
the all-device model (tt/model.py) on the engine-owned cache (tt/kv_cache.py), single rank, eager.

    prefill_chunk   the engine's input [SP, 1, chunk / SP] uint32 (the SP row's positions, PAD_ID past actual_end) ->
                    embed -> every served layer on the slot's state; after each layer, once its cache writes are in
                    DRAM (a device sync), one completion sink.layers_completed(layer, layer + 1, slot, start, end)
    table           build_kv_chunk_table: every record of the cache as decode's P/D table publishes it (tt/kv_layout.py:
                    16 key / value tile-column configs and index_key, Kv, over kv_extent; gdp_state and conv_state,
                    Snapshot, both decode copies); the migration base address is config 0's entry at its first
                    layer (the first DSA layer), position 0, slot 0

A slot's GDP state stands at the end of the last chunk it ran (the model keeps that position); a request starts at 0
(the state restarts from zero) or at that position. Pulled-back chunks are refused (the server sends none with prefix
reuse off, serving_contract.md).
"""

from __future__ import annotations

import ttnn

from .kv_cache import base_address, build_table
from .kv_layout import CONFIGS


class NemoChonkPrefillRuntime:
    def __init__(self, *, mesh_device, hf_config, params):
        if params.first_layer_idx != 0 or not (params.is_first_rank and params.is_last_rank):
            raise ValueError("NemoChonk prefill serves every layer on one rank (first_layer_idx 0, one rank)")
        if params.use_trace or params.forward_chunks != 1:
            raise ValueError("NemoChonk prefill runs eagerly, one chunk per forward (no trace, no packed forward)")
        if params.sp_axis != 0 or tuple(params.mesh_shape) != tuple(mesh_device.shape):
            raise ValueError(f"mesh {tuple(mesh_device.shape)} with SP on axis 0, got {params.mesh_shape}")
        self.mesh_device, self.hf_config, self.config = mesh_device, hf_config, params
        self.layers = list(range(params.num_layers))
        self.model = self.kv = None
        self.states = []
        self.compiled = False
        self._sink = None

    # ---------------------------------------------------------------- set-up
    def compile(self, kv) -> None:
        """Load the device model on the engine's cache (weights from the checkpoint, converted at load)."""
        from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import Checkpoint

        from .model import TtModelState, TtNemoChonkModel

        p = self.config
        self.kv = kv
        self.model = TtNemoChonkModel(
            self.mesh_device,
            Checkpoint(self.hf_config.path),
            self.layers,
            p.chunk_size,
            p.max_seq_len,
            lm_head=False,
            caches=kv,
        )
        self.states = [TtModelState(self.model, p.max_seq_len, slot) for slot in range(p.num_users)]
        ttnn.synchronize_device(self.mesh_device)
        self.compiled = True

    def set_layer_completion_sink(self, sink) -> None:
        """``sink.layers_completed(layer_start, layer_end, slot_id, actual_start, actual_end)`` per served layer per
        chunk, global layer ids, in layer order, after that layer's writes are in DRAM. A plain callable is called as
        ``sink(layer, request_id)``."""
        self._sink = sink

    # ---------------------------------------------------------------- serving
    def validate_chunk(self, slot_id: int, actual_start: int, actual_end: int) -> None:
        p = self.config
        if not 0 <= slot_id < p.num_users:
            raise ValueError(f"slot {slot_id} outside [0, {p.num_users})")
        if not 0 <= actual_start < actual_end <= actual_start + p.chunk_size:
            raise ValueError(f"chunk [{actual_start}, {actual_end}): 1 to {p.chunk_size} real tokens")
        if actual_start + p.chunk_size > p.max_seq_len:
            raise ValueError(f"chunk at {actual_start} runs past the {p.max_seq_len}-token slot")
        blk = p.chunk_size // p.mesh_shape[0]
        if actual_start % blk:
            raise ValueError(f"chunk start {actual_start} is not a multiple of the SP row length {blk}")

    def prefill_chunk(
        self,
        input_tensor,
        kv,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
        **kwargs,
    ):
        if not self.compiled:
            raise RuntimeError("compile(kv) must run before prefill_chunk")
        if kv is not self.kv:
            raise ValueError("prefill_chunk needs the cache compile() was given")
        if d2h_service is not None:
            raise ValueError("device-side layer acks are not built (PREFILL_LAYER_ACK_D2H=0)")
        self.validate_chunk(slot_id, actual_start, actual_end)
        model, state = self.model, self.states[slot_id]
        h = model.embed_device(input_tensor, actual_start, actual_end - actual_start)
        ttnn.deallocate(input_tensor)
        if metadata_msg is not None:
            ttnn.deallocate(metadata_msg)
        for i in self.layers:
            h2 = model.layer(i, h, actual_start, state, end=actual_end)
            model.free(h)
            h = h2
            if self._sink is not None:
                ttnn.synchronize_device(self.mesh_device)  # the layer's cache writes are in DRAM before its ack
                self._ack(i, slot_id, actual_start, actual_end, request_id)
        model.free(h)
        return None

    def _ack(self, layer: int, slot_id: int, actual_start: int, actual_end: int, request_id: int) -> None:
        layer = self.config.first_layer_idx + layer
        done = getattr(self._sink, "layers_completed", None)
        if done is not None:
            done(layer, layer + 1, slot_id, actual_start, actual_end)
        else:
            self._sink(layer, request_id)

    # ---------------------------------------------------------------- migration table
    def kv_migration_stages(self, kv, first_layer_idx=None, num_my_layers=None):
        """One KvCacheStage per table config, in config order (single rank: the table is built from the cache's own
        addresses; these stages only feed the runner's gather)."""
        from models.demos.common.prefill.runners.migration import KvCacheStage

        lay = kv.layout
        return [
            KvCacheStage(kv.config_base(cid, lay.config_layers(cid)[0]), 0, len(lay.layers))
            for cid in range(len(CONFIGS))
        ]

    def kv_migration_base_address(self, kv) -> int:
        return base_address(kv)

    def build_kv_chunk_table(self, kv, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        if first_layer_idx != 0 or num_my_layers not in (None, len(self.layers)):
            raise ValueError("NemoChonk prefill builds the table of every layer on one rank")
        return build_table(kv, self.mesh_device, path)
