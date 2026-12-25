# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A Flash pipeline stage on one 4x4 Galaxy half."""

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN

from .endpoints import FlashEmbedding
from .layer import FlashLayer
from .moe import moe_forward_kwargs
from .stage import CHUNK, FlashStage


class FlashDecoderStage:
    """Hold one set of weights per stage and one set of caches across F1/F4."""

    # Blaze allocates the shared packed MoE metadata before capturing the stage.
    moe_is_block = True

    def __init__(self, mesh, ref, rank, *, users, forward_chunks, kv_only_last_layer=False, routed_conversion=None):
        if kv_only_last_layer and rank != 1:
            raise ValueError("A state-only Flash layer cannot feed another stage")
        self.kv_only_last_layer = kv_only_last_layer
        self.mesh = mesh
        self.residual_dtype = ttnn.bfloat16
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
                routed_conversion=routed_conversion,
                balance_experts=self.stage.balance_experts(routed_conversion),
            )
            self.layers.append(layer)

    def set_routed_cache(self, folder):
        """Allow F1 and F4 to reuse the same checkpoint-identified BFP4_B sources."""
        for layer in self.layers:
            if layer.ffn == "moe":
                layer.feed_forward.cache = folder

    def warm_rotated_gathers(self, state):
        """Compile the two shared TP gathers before their semaphores can overlap trace scratch."""
        for layer in self.layers:
            if layer.dsa:
                # The initial eager warm-up filled slot zero. Only the cache
                # writers differ for a window that crosses a TP boundary.
                x = ttnn.zeros((1, 1, 640, 1408), device=self.mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                attn = layer.attention
                attn.indexer.write_k(
                    x, 640, CHUNK_START_ALIGN, cache_user_id=0, index_kbuf=state.dsa.index_key, actual_end=CHUNK
                )
                ttnn.deallocate(attn.write_kv(x, state.dsa, 0, CHUNK_START_ALIGN, CHUNK))
                ttnn.deallocate(x)
                break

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
        streams = self.embedding.forward(inputs) if self.embedding is not None else inputs
        if streams.dtype != self.residual_dtype:
            streams = ttnn.typecast(streams, self.residual_dtype)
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
                state_only=state_only and layer.layer == stage.layout.layers[-1],
            )
            if after_layer is not None:
                after_layer(*stage.completion(local), streams)
        if state_only:
            assert streams is None
            return None, updated
        # The three socket planes are always BF16, independent of local accumulation.
        if streams.dtype != ttnn.bfloat16:
            streams = ttnn.typecast(streams, ttnn.bfloat16)
        return streams, updated
