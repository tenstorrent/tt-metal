# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A Flash pipeline stage on one 4x4 Galaxy half."""

import ttnn
from models.demos.common.prefill.packed_activations import PackedLayout, activation_prefix, pad_activation
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

from .layer import FlashLayer
from .moe import moe_forward_kwargs
from .stage import FlashStage
from .weight_cache import claim_routed_cache


class FlashEmbedding(TtParallelEmbedding):
    """Expand the TP-local hidden slice into three independent residual streams."""

    def forward(self, token_ids):
        x = super().forward(token_ids)
        x = ttnn.reshape(x, (1, 1, token_ids.shape[-1], self.emb_dim // self.mesh_device.shape[self.tp_axis]))
        return ttnn.concat([x, x, x], dim=3)


class FlashDecoderStage:
    """Hold one set of weights per stage and one set of caches across F1/F4."""

    # Blaze allocates the shared packed MoE metadata before capturing the stage.
    moe_is_block = True
    packed_trace_skips_empty_positions = True

    def __init__(self, mesh, weights, rank, *, users, forward_chunks, kv_only_last_layer=False, cache_path=None):
        if kv_only_last_layer and rank != 1:
            raise ValueError("A state-only Flash layer cannot feed another stage")
        self.kv_only_last_layer = kv_only_last_layer
        self.mesh = mesh
        self.stage = FlashStage.build(weights.cfg, rank, forward_chunks=forward_chunks, users=users)
        # Reject stale shards before materializing either the embedding or any layer.
        cache = None if cache_path is None else claim_routed_cache(cache_path, weights.ckpt, mesh.arch())
        self.embedding = None
        if rank == 0:
            self.embedding = FlashEmbedding(
                mesh,
                vocab_size=weights.cfg["vocab_size"],
                emb_dim=weights.H,
                torch_weight=weights.embed_weight(),
                sp_axis=0,
                tp_axis=1,
            )
        self.layers = self._load_layers(weights, self.stage.layout.layers, cache)

    def _load_layers(self, weights, layer_ids, cache):
        return [
            FlashLayer(self.mesh, weights.cfg, self.stage, i, weights.layer(i), cache_path=cache) for i in layer_ids
        ]

    def warm_eager_transport(self, state):
        """Warm both rotated cache writes at every local DSA layer before trace capture."""
        for layer in self.layers:
            if layer.dsa:
                # The index and main KV writers both hash the compact layer
                # index. A rotated prefix uses a different TP input window.
                layer.attention.warm_eager_transport(state.dsa)

    def set_trace_controller(self, controller):
        for layer in self.layers:
            if layer.dsa:
                layer.attention.set_trace_controller(controller)

    def release_sub_device_managers(self):
        for layer in self.layers:
            if layer.dsa:
                layer.attention.release_sparse_mla_overlap_manager()
                break

    def forward(
        self,
        inputs,
        state,
        *,
        chunks,
        prefix_lengths,
        after_layer=None,
        on_write=None,
        device_chunks=None,
        moe_metadata=None,
    ):
        """Return the packed residual and next offsets. Publish offsets after completion.

        The callback receives the global layer and its output.
        It runs after writes have been queued on the same command queue.
        """
        if device_chunks is not None and len(device_chunks) != len(chunks):
            raise ValueError("Expected one device record per Flash lane")
        stage = self.stage.for_width(len(chunks))
        updated = stage.validate_forward(chunks, prefix_lengths=prefix_lengths)
        moe_kwargs = moe_forward_kwargs(chunks, moe_metadata)
        # Keep hidden taps at the requested capacity. Otherwise do only live
        # work between the fixed-width sockets, including the residual and FFN.
        layout = PackedLayout.for_forward(len(chunks), chunks=chunks, compact=after_layer is None)
        if layout.live < layout.capacity:
            moe_kwargs["active_chunks"] = layout.live
            if layout.compact:
                moe_kwargs["residual_chunks"] = layout.retained
        streams = self.embedding.forward(inputs) if self.embedding is not None else inputs
        if layout.compact:
            streams = activation_prefix(streams, 640 * layout.retained)
            chunks = chunks[: layout.retained]
        # The serving endpoint consumes only the last GDP state. A reference
        # comparison requesting hidden rows still observes the full final layer.
        state_only = self.kv_only_last_layer and after_layer is None
        for layer in self.layers:
            streams = layer(
                streams,
                state,
                chunks=chunks,
                on_write=on_write,
                device_chunks=device_chunks,
                moe_kwargs=moe_kwargs,
                state_only=state_only and layer.layer == stage.layout.layers[-1],
            )
            if after_layer is not None:
                after_layer(layer.layer, streams)
        if state_only:
            assert streams is None
            return None, updated
        if layout.compact:
            streams = pad_activation(streams, 640 * layout.capacity)
        return streams, updated
