# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One Flash transformer layer in the stage-local three-stream layout."""

import ttnn

from .dsa_attention import FlashDsa
from .gdp_block import FlashGDP
from .mlp import TtDenseMlp
from .model_config import FlashConfig
from .moe import FlashMoE, moe_forward_kwargs
from .norm import TtWideRead
from .residual import TtWideWrite


class FlashLayer:
    """F1 and packed F4. State belongs to the stage, including the DSA compact layer stride."""

    _share_shortcut_read = True

    def __init__(
        self,
        mesh,
        cfg,
        stage,
        layer,
        w,
        *,
        routed_bf8=FlashConfig.ROUTED_BF8,
        gdp_placement=None,
        gdp_direct_prep=True,
        gdp_compact_state=True,
        gather_qkv=False,
        pin_two_experts=True,
        balance_experts=False,
        up_residuals=None,
        routed_conversion=None,
    ):
        layout = stage.layout
        if layer not in layout.layers:
            raise ValueError("Flash layer is outside this stage")
        self.layer = layer
        self.stage = stage
        self.dsa = layer in layout.dsa
        self.ffn = cfg["ffn_layer_types"][layer]
        eps = cfg["rms_norm_eps"]

        def read(name):
            return TtWideRead(
                mesh, w[name + "_connection.reader.read_logit"], w[name + "_norm.weight"], eps, sharded=True
            )

        def write(name):
            return TtWideWrite(
                mesh,
                w[name + "_connection.writer.write_logit"],
                w[name + "_connection.writer.discount.retention_logit"],
                cfg["wide_residual_max_forget"],
            )

        self.before = read("attention")
        self.after = write("attention")
        if self.dsa:
            self.attention = FlashDsa(
                mesh,
                cfg,
                w,
                layer_idx=layer,
                first_layer_idx=layout.layers[0],
                layer_num=len(layout.layers),
                seq_len=layout.padded_extent,
                slots=stage.token_slots(),
                # The isolated F1 comparison opts into the two TP exchanges.
                gather_qkv=gather_qkv and stage.forward_chunks == 1,
            )
            if self.attention.local != layout.dsa.index(layer) or self.attention.layer_num != len(layout.dsa):
                raise ValueError("Indexer cache stride does not match stage ownership")
        else:
            self.local = layout.gdp.index(layer)
            if gdp_placement is None:
                grid = mesh.compute_with_storage_grid_size()
                gdp_placement = stage.gdp_placement((grid.x, grid.y))
            self.attention = FlashGDP(
                mesh,
                w,
                layout,
                eps=eps,
                placement=gdp_placement,
                direct_prep=gdp_direct_prep and stage.forward_chunks == 1,
                compact_state=gdp_compact_state and stage.forward_chunks == 1,
            )
            # The two recurrence seeds share their input multicast.
            self.attention.scan.parallel_summary_paths = stage.forward_chunks == 1
        if self.ffn != "none":
            self.ffn_read = read("ffn")
            self.ffn_write = write("ffn")
        if self.ffn == "dense":
            self.feed_forward = TtDenseMlp(
                mesh, w["ffn.ffn.w1.weight"], w["ffn.ffn.w2.weight"], cfg["activation_tanh_clamp_scale"]
            )
        elif self.ffn == "moe":
            self.shortcut = TtWideRead(
                mesh, w["shortcut_moe_reader.read_logit"], w["shortcut_moe_pre_norm.weight"], eps, sharded=True
            )
            self.feed_forward = FlashMoE(
                mesh,
                layer,
                w,
                routed_bf8=routed_bf8,
                combine_landing=stage.combine_landing,
                pin_two_experts=pin_two_experts and stage.pin_two_experts(routed_bf8=routed_bf8),
                balance_experts=balance_experts,
                up_residuals=up_residuals,
                routed_conversion=routed_conversion,
            )
        elif self.ffn != "none":
            raise ValueError("Unsupported Flash FFN")

    def _attention(self, x, state, chunk, device_chunk=None, *, state_only=False):
        slot, start, end = chunk.slot_id, chunk.actual_start, chunk.actual_end
        if chunk.is_empty:
            if state_only:
                return None
            return ttnn.zeros_like(ttnn.slice(x, [0, 0, 0, 0], [1, 1, 640, 1408]))
        if self.dsa:
            return self.attention(x, state.dsa, slot=slot, start=start, end=end, device_chunk=device_chunk)
        return self.attention.forward_slot(
            x,
            state,
            layer=self.local,
            slot=slot,
            start=start,
            length=end - start,
            record=None if device_chunk is None else device_chunk[1],
            state_only=state_only,
        )

    def __call__(
        self,
        streams,
        state,
        *,
        chunks,
        prefix_lengths,
        on_write=None,
        device_chunks=None,
        moe_kwargs=None,
        state_only=False,
    ):
        """Validate before writes. The caller commits offsets once the stage finishes."""
        if state_only and (self.dsa or self.layer != 51):
            raise ValueError("State-only Flash execution requires the terminal GDP layer")
        stage = self.stage.for_width(len(chunks))
        stage.validate_forward(chunks, prefix_lengths=prefix_lengths)
        if tuple(streams.shape) != (1, 1, 640 * len(chunks), 4224) or streams.dtype not in (
            ttnn.bfloat16,
            ttnn.float32,
        ):
            raise ValueError("Expected three local 1408-wide BF16 or FP32 stream slices")
        shortcut = None
        if self._share_shortcut_read and self.ffn == "moe" and len(chunks) == 1:
            # Both reads are of the incoming streams. Finish both norms while
            # the two mixtures are in L1, before allocating attention scratch.
            x, shortcut = self.before.read_with_shortcut(streams, self.shortcut)
        else:
            x = self.before(streams)
        if len(chunks) == 1:
            record = None if device_chunks is None else device_chunks[0]
            attn = self._attention(x, state, chunks[0], record, state_only=state_only)
            if on_write is not None and not chunks[0].is_empty:
                on_write(self.layer, 0, chunks[0])
        else:
            # Chunks of a user are consecutive. Advance caches in their wire order.
            # The residual, normalization and feed-forward blocks stay packed.
            pieces = []
            for i, chunk in enumerate(chunks):
                part = ttnn.slice(x, [0, 0, i * 640, 0], [1, 1, (i + 1) * 640, x.shape[3]])
                record = None if device_chunks is None else device_chunks[i]
                pieces.append(self._attention(part, state, chunk, record, state_only=state_only))
                if on_write is not None and not chunk.is_empty:
                    on_write(self.layer, i, chunk)
            if not state_only:
                attn = ttnn.concat(pieces, dim=2)
        if state_only:
            return None
        mid = self.after(streams, attn)
        if self.ffn == "none":
            return mid
        shared = self.ffn_read(mid)
        if self.ffn == "moe":
            # The shortcut is the layer input, before the attention writer.
            if moe_kwargs is None:
                moe_kwargs = moe_forward_kwargs(chunks)
            if shortcut is None:
                shortcut = self.shortcut(streams)
            update = self.feed_forward(shortcut, shared, **moe_kwargs)
        else:
            update = self.feed_forward(shared)
        return self.ffn_write(mid, update)
