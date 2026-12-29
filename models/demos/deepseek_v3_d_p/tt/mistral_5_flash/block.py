# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One Flash transformer layer in the stage-local three-stream layout."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.multi_update import TtMultiUpdateKDA
from models.demos.deepseek_v3_d_p.tt.projections import hifi4_fp32_config
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn

from .model_config import FlashConfig
from .moe import build_moe, moe_forward_kwargs
from .stage import CHUNK
from .wide import TtWideRead, WideMix


class FlashLayer:
    """F1 and packed F4. State belongs to the stage, including the DSA compact layer stride."""

    def __init__(self, mesh, cfg, stage, layer, w, *, cache_path=None):
        layout = stage.layout
        if layer not in layout.layers:
            raise ValueError("Flash layer is outside this stage")
        self.layer = layer
        self.stage = stage
        self.dsa = layer in layout.dsa
        self.ffn = cfg["ffn_layer_types"][layer]
        eps = cfg["rms_norm_eps"]

        # Reserve one RMSNorm semaphore pair at maximum height before tracing any live prefix.
        norm_rows = CHUNK * stage.forward_chunks // mesh.shape[0] if stage.forward_chunks > 1 else None

        def read(name):
            return TtWideRead(
                mesh,
                w[name + "_connection.reader.read_logit"],
                w[name + "_norm.weight"],
                eps,
                row_capacity=norm_rows,
            )

        def write(name):
            return WideMix.writer(
                mesh,
                w[name + "_connection.writer.write_logit"],
                w[name + "_connection.writer.discount.retention_logit"],
                cfg["wide_residual_max_forget"],
            )

        self.before = read("attention")
        self.after = write("attention")
        if self.dsa:
            self.attention = stage.direct_mqa(mesh, cfg, w, layer, cache_path=cache_path)
        else:
            self.attention = TtMultiUpdateKDA(
                mesh,
                w,
                layout.geo,
                chunk_size=layout.chunk,
                max_seq_len=layout.max_seq,
                eps=eps,
                decay_lower_bound=cfg["linear_decay_lower_bound"],
                cache_prefix=cache_path / f"layer_{layer}.multi_update" if cache_path else None,
            )
        if self.ffn != "none":
            self.ffn_read = read("ffn")
            self.ffn_write = write("ffn")
        if self.ffn == "dense":
            self.feed_forward = TtFfn(
                mesh,
                {"up_proj": w["ffn.ffn.w1.weight"], "down_proj": w["ffn.ffn.w2.weight"]},
                emb_dim=FlashConfig.EMB_SIZE,
                weight_cache_path=cache_path,
                cache_name_prefix=f"layer_{layer}.ffn",
                hidden_dim=cfg["intermediate_size"],
                num_links=2,
                topology=ttnn.Topology.Ring,
                compute_kernel_config=hifi4_fp32_config(mesh),
                activation=FlashConfig.FFN_ACTIVATION,
                activation_tanh_clamp_scale=cfg["activation_tanh_clamp_scale"],
                fuse_tp_collectives=True,
            )
            self.feed_forward.prepare_fused(CHUNK // mesh.shape[0])
        elif self.ffn == "moe":
            self.shortcut = TtWideRead(
                mesh,
                w["shortcut_moe_reader.read_logit"],
                w["shortcut_moe_pre_norm.weight"],
                eps,
                row_capacity=norm_rows,
            )
            self.feed_forward = build_moe(mesh, layer, w, cache_path=cache_path)
        elif self.ffn != "none":
            raise ValueError("Unsupported Flash FFN")

    def _attention(self, x, state, chunk, device_chunk=None, *, state_only=False):
        slot, start, end = chunk.slot_id, chunk.actual_start, chunk.actual_end
        if chunk.is_empty:
            if state_only:
                return None
            return ttnn.zeros_like(x)
        if self.dsa:
            return self.attention(x, state, slot=slot, start=start, end=end, device_chunk=device_chunk)
        return self.attention.forward_slot(
            x,
            state.kda_states,
            layer=self.layer,
            slot=slot,
            start=start,
            length=end - start,
            bounds=device_chunk,
            state_only=state_only,
        )

    def __call__(
        self,
        streams,
        state,
        *,
        chunks,
        prefix_lengths=None,
        on_write=None,
        device_chunks=None,
        moe_kwargs=None,
        state_only=False,
        release_input=False,
        keep_output_in_l1=False,
        warm_eager_transport=False,
    ):
        """The decoder validates all lanes before cropping. Standalone calls supply their current prefixes."""
        if state_only and (self.dsa or self.layer != FlashConfig.NUM_LAYERS - 1):
            raise ValueError("State-only Flash execution requires the terminal GDP layer")
        if prefix_lengths is not None:
            if device_chunks is not None and len(device_chunks) != len(chunks):
                raise ValueError("Expected one device record per Flash lane")
            self.stage.for_width(len(chunks)).validate_forward(chunks, prefix_lengths=prefix_lengths)
        rows = self.stage.layout.blk
        shape = (1, 3, rows * len(chunks), FlashConfig.EMB_SIZE // self.stage.layout.tp)
        if tuple(streams.shape) != shape or streams.dtype != ttnn.bfloat16:
            raise ValueError(f"Expected BF16 stream slices of shape {shape}")
        if self.ffn == "moe":
            # Both reads are of the incoming streams. Finish both norms while
            # the two mixtures are in L1, before allocating attention scratch.
            x, shortcut = self.before.read_with_shortcut(streams, self.shortcut)
        else:
            x = self.before(streams)
        # Advance each user's caches in wire order. Keep the residual and FFN packed.
        pieces = []
        for i, chunk in enumerate(chunks):
            part = x if len(chunks) == 1 else ttnn.slice(x, [0, 0, i * rows, 0], [1, 1, (i + 1) * rows, x.shape[3]])
            record = None if device_chunks is None else device_chunks[i]
            pieces.append(self._attention(part, state, chunk, record, state_only=state_only))
            # Warm rotated KV dispatch with the same residual and shortcut live as on a restart.
            if warm_eager_transport and self.dsa and i == 0:
                self.attention.warm_eager_transport(part, state)
            if on_write is not None and not chunk.is_empty:
                on_write(self.layer, i, chunk)
        if state_only:
            return None
        attn = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        if self.ffn == "none":
            return self.after(streams, attn, keep_in_l1=keep_output_in_l1)
        mid, shared = self.ffn_read.update_and_read(self.after, streams, attn)
        # Finish the read before releasing the stage's private residual. MoE
        # needs the entire contiguous L1 arena, including the packed join.
        if release_input:
            ttnn.deallocate(streams)
        del attn
        if self.ffn == "moe":
            # The shortcut is the layer input, before the attention writer.
            if moe_kwargs is None:
                moe_kwargs = moe_forward_kwargs(chunks)
            update = self.feed_forward(shortcut, shared_input=shared, **moe_kwargs)
        else:
            update = self.feed_forward(shared)
        return self.ffn_write(mid, update, keep_in_l1=keep_output_in_l1)
