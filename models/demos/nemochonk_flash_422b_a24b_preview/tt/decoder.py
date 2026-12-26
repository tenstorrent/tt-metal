# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A Flash pipeline stage on one 4x4 Galaxy half."""

from models.demos.common.prefill.packed_activations import PackedLayout, activation_prefix, pad_activation

from .endpoints import FlashEmbedding
from .layer import FlashLayer
from .moe import moe_forward_kwargs
from .stage import FlashStage


class FlashDecoderStage:
    """Hold one set of weights per stage and one set of caches across F1/F4."""

    # Blaze allocates the shared packed MoE metadata before capturing the stage.
    moe_is_block = True
    packed_trace_skips_empty_positions = True

    def __init__(self, mesh, ref, rank, *, users, forward_chunks, kv_only_last_layer=False):
        if kv_only_last_layer and rank != 1:
            raise ValueError("A state-only Flash layer cannot feed another stage")
        self.kv_only_last_layer = kv_only_last_layer
        self.mesh = mesh
        self.stage = FlashStage.build(ref.cfg, rank, forward_chunks=forward_chunks, users=users)
        self.embedding = None
        if rank == 0:
            self.embedding = FlashEmbedding(
                mesh,
                vocab_size=ref.cfg["vocab_size"],
                emb_dim=ref.H,
                torch_weight=ref.embed_weight(),
                sp_axis=0,
                tp_axis=1,
            )
        self.layers = []
        for i in self.stage.layout.layers:
            layer = FlashLayer(
                mesh,
                ref.cfg,
                self.stage,
                i,
                ref.w[i],
            )
            self.layers.append(layer)

    def set_routed_cache(self, folder):
        """Allow F1 and F4 to reuse the same checkpoint-identified BFP4_B sources."""
        for layer in self.layers:
            if layer.ffn == "moe":
                layer.feed_forward.cache = folder

    def warm_eager_transport(self, state):
        """Warm both rotated cache writes at every local DSA layer before trace capture."""
        for layer in self.layers:
            if layer.dsa:
                # The index and main KV writers both hash the compact layer
                # index. A rotated prefix uses a different TP input window.
                layer.attention.warm_eager_transport(state.dsa)

    def set_trace_controller(self, controller):
        self.trace_controller = controller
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

        The callback receives the global layer, its config IDs and the output.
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
        # The serving endpoint consumes only the last GDP state. A reference
        # comparison requesting hidden rows still observes the full final layer.
        state_only = self.kv_only_last_layer and after_layer is None
        for local, layer in enumerate(self.layers):
            streams = layer(
                streams,
                state,
                chunks=chunks,
                prefix_lengths=prefix_lengths,
                on_write=on_write,
                device_chunks=device_chunks,
                moe_kwargs=moe_kwargs,
                packed_layout=layout,
                state_only=state_only and layer.layer == stage.layout.layers[-1],
            )
            if after_layer is not None:
                after_layer(*stage.completion(local), streams)
        if state_only:
            assert streams is None
            return None, updated
        if layout.compact:
            streams = pad_activation(streams, 640 * layout.capacity)
        return streams, updated
