# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The MTP head on device: drafts the token after next for speculative decoding (tt/spec_verify.py).

The checkpoint's mtp.* weights in the reading perf/mtp_acceptance.py confirmed on 48-layer Galaxy transcripts
(tests/mtp_reference.py "per_stream": 84% of the drafts of generated tokens equal the greedy token, under 50% for the
other readings). For the main model's final residual h at position t (four streams, before its mixer) and the token
at t + 1:
    e = fc_embedding(rmsnorm(embed(token t + 1)) * (1 + w_e))                        [N, H]
    s = fc_hidden(rmsnorm(h_s) * (1 + w_h,s)) for each stream s of h                 [N, 4H]
    x = s + e on every stream
then one decoder layer (full attention with its QSA indexer and KV cache, MoE, hyper-connections: the model's own
layer structure, mtp.layers.0.*), the MTP hyper-connection mixer and the model's lm_head: the logits of token t + 2.

Position t of an MTP pair is the position of h, so the head runs on the main model's passes: its decoder layer takes the
same pass (SlotPass for a prefill chunk or a decode step, spec_verify.VerifyPass for a verify step) as the main layers,
with the pass's token ids shifted by one. Its attention state rolls back with the main model's (rollback name "mtp").
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams

MTP_ROLLBACK_NAME = "mtp"


def mtp_layer_index(args):
    """The layer index the MTP decoder layer is built as: the model's last attention layer, so it gets the attention
    layer type (args.attention_type_list) and no PLE."""
    return max(i for i, t in enumerate(args.attention_type_list) if t != "linear_attention")


class Qwen38MtpHead:
    def __init__(self, model, sd, cache_dir=None):
        """model: the Qwen38FlashNextModel whose embedding and lm_head the head shares; sd: the checkpoint's MTP view
        (checkpoint.mtp(): fc_*, pre_fc_norm_*, layers.0.*, hyper_connection_mixer.*); cache_dir: device-weight cache
        directory of the head."""
        assert len(sd), "the checkpoint has no MTP head (mtp.* tensors)"
        self.model = model
        mesh, args = model.mesh, model.args
        self.dim, self.hc_count = args.dim, args.hc_count
        self.eps = args.norm_eps

        def put(name, t, dtype=ttnn.bfloat16):
            return ttnn.as_tensor(
                t.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                cache_file_name=None if cache_dir is None else str(cache_dir / name),
            )

        # The norms' zero-centred weights as their scales (1 + w), and the projections as [H_in, H_out].
        self.norm_embedding = put(
            "norm_embedding", (1.0 + sd["pre_fc_norm_embedding.weight"].float())[None, None, None]
        )
        self.norm_hidden = put("norm_hidden", (1.0 + sd["pre_fc_norm_hidden.weight"].float())[None, None, None])
        self.fc_embedding = put("fc_embedding", sd["fc_embedding.weight"].T[None, None])
        self.fc_hidden = put("fc_hidden", sd["fc_hidden.weight"].T[None, None])
        attention = next((layer for layer in model.layers if not layer.is_linear), None)
        self.layer = Qwen38FlashNextDecoderLayer(
            mesh,
            args,
            sd.sub("layers.0."),
            mtp_layer_index(args),
            model.tt_ccl,
            cache_dir=None if cache_dir is None else cache_dir / "layers.0",
            indexer_cfg=None if attention is None else attention.attention.indexer.cfg,
            slot_users=model.cols if model.slots is not None else None,
            async_tp_reducer=model.async_tp_reducer,
            max_tokens_per_row=model.prefill_chunk * (model.cols if model.slots is not None else 1),
            fabric2d_buffers=model.fabric2d_buffers,
        )
        self.layer.rollback_name = MTP_ROLLBACK_NAME
        self.mixer = HyperConnection(
            mesh,
            args.dim,
            args.hc_count,
            args.hc_lowrank,
            sd.sub("hyper_connection_mixer."),
            eps=args.norm_eps,
            combine=False,
            cache_dir=None if cache_dir is None else cache_dir / "hyper_connection_mixer",
        )

    def fuse(self, h, tokens, ids=None):
        """The MTP residual: h [1, 1, N, 4H] (the main model's final residual of N rows), tokens [rows, N] host ids of
        the token after each row's (ids: the same on device) -> [1, 1, N, 4H]."""
        n, H, hc = h.shape[-2], self.dim, self.hc_count
        emb = self.model.embed_tokens(tokens, ids)  # [1, 1, N, H]
        normed = ttnn.rms_norm(emb, epsilon=self.eps)
        ttnn.deallocate(emb)
        scaled = ttnn.multiply(normed, self.norm_embedding)
        ttnn.deallocate(normed)
        e = ttnn.linear(scaled, self.fc_embedding)
        ttnn.deallocate(scaled)
        # Per-stream norm: the streams of a row as rows of H ([N, 4H] -> [4N, H]), normed, scaled by their own weights.
        streams = ttnn.reshape(h, (1, 1, n * hc, H))
        normed = ttnn.rms_norm(streams, epsilon=self.eps)
        ttnn.deallocate(streams)
        normed = ttnn.reshape(normed, (1, 1, n, hc * H))
        scaled = ttnn.multiply(normed, self.norm_hidden)
        ttnn.deallocate(normed)
        s = ttnn.linear(ttnn.reshape(scaled, (1, 1, n * hc, H)), self.fc_hidden)  # fc_hidden on every stream
        ttnn.deallocate(scaled)
        s = ttnn.reshape(s, (1, 1, n, hc * H))
        e4 = expand_streams(e, hc)  # the embedding term on every stream
        ttnn.deallocate(e)
        x = ttnn.add(s, e4)
        ttnn.deallocate(s)
        ttnn.deallocate(e4)
        return x

    def forward(self, h, tokens, slots, ids=None):
        """The MTP hidden state [1, 1, N, H] (the lm_head input) of the pass `slots` (the main layers' SlotPass or
        VerifyPass, whose positions are h's): fuse, the MTP decoder layer, the MTP mixer."""
        x = self.fuse(h, tokens, ids)
        out = self.layer.forward(x, mode=slots.mode, slots=slots)
        ttnn.deallocate(x)
        mixed = self.mixer.mix(out)
        ttnn.deallocate(out)
        return mixed

    def logits(self, h, tokens, slots, ids=None):
        """forward, then the model's lm_head -> device logits (vocab sharded over each row's columns): row t's are
        the drafts of token t + 2."""
        mixed = self.forward(h, tokens, slots, ids)
        logits = self.model.lm_head_logits(mixed)
        ttnn.deallocate(mixed)
        return logits
