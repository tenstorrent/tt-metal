# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU reference of the Qwen3.8-Flash-Next MTP head: the checkpoint's 31 mtp.* tensors run on the HF Qwen4Exp layer
classes. HF loads the model without them (_keys_to_ignore_on_load_unexpected), so there is no reference
implementation: this is our reading of the weights, and perf/mtp_acceptance.py checks it on device transcripts (a
right reading drafts the token after next far more often than a wrong one).

What the shapes fix:
- mtp.pre_fc_norm_embedding [H]: an RMSNorm of the next token's embedding (the model's embed_tokens);
- mtp.pre_fc_norm_hidden [4H]: an RMSNorm of the main model's final four-stream residual (the hyper-connections'
  hc_count = 4 streams of H, after the last layer and before the hyper-connection mixer);
- mtp.fc_embedding, mtp.fc_hidden [H, H]: one projection each (where Qwen3.5's MTP has one fc over the concatenation);
- mtp.layers.0: one full-attention decoder layer with its QSA indexer, a 512-expert MoE and its two hyper-connections
  (the model's own layer structure, Qwen4ExpTextDecoderLayer);
- mtp.hyper_connection_mixer: the final mixer of the MTP residual to H; the logits come from the model's lm_head.

What they leave open, as VARIANTS:
- "per_stream" (the reading we expect): the hidden norm per stream (group size H, as every hc_norm), each stream s of
  the MTP residual = fc_hidden(norm(h)_s) + fc_embedding(norm(e));
- "stream_mean": fc_hidden of the mean of the normed streams, plus fc_embedding(norm(e)), repeated over the 4 streams
  (as the model repeats its embedding);
- "per_stream_full_norm": as per_stream with one norm over the whole 4H.
"""

import copy

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

VARIANTS = ("per_stream", "stream_mean", "per_stream_full_norm")
MTP_PREFIX = "mtp."


def mtp_config(text_config):
    """The text config of a one-layer full-attention stack without PLE: the MTP layer's."""
    cfg = copy.deepcopy(text_config)
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["indexed_attention"]  # the config's name for full attention (with the QSA indexer)
    cfg.ple_layer_ids = []
    return cfg


class MtpHead(nn.Module):
    def __init__(self, text_config, variant="per_stream"):
        super().__init__()
        assert variant in VARIANTS, f"variant {variant!r} not in {VARIANTS}"
        self.variant = variant
        cfg = self.config = mtp_config(text_config)
        H, hc = cfg.hidden_size, cfg.hc_count
        self.hc_count = hc
        self.pre_fc_norm_embedding = hf.Qwen4ExpTextRMSNorm(H, eps=cfg.rms_norm_eps)
        group = None if variant == "per_stream_full_norm" else H
        self.pre_fc_norm_hidden = hf.Qwen4ExpTextRMSNorm(hc * H, group_size=group, eps=cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(H, H, bias=False)
        self.fc_hidden = nn.Linear(H, H, bias=False)
        self.layer = hf.Qwen4ExpTextDecoderLayer(cfg, 0)
        self.hyper_connection_mixer = hf.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
        self.rotary_emb = hf.Qwen4ExpTextRotaryEmbedding(cfg)

    @staticmethod
    def module_name(key):
        """Checkpoint key mtp.* -> this module's parameter name."""
        assert key.startswith(MTP_PREFIX), key
        name = key[len(MTP_PREFIX) :]
        return "layer." + name[len("layers.0.") :] if name.startswith("layers.0.") else name

    def load(self, state):
        """state: {checkpoint key: tensor} of the mtp.* weights. Every parameter must be filled."""
        own = {self.module_name(k): v for k, v in state.items() if k.startswith(MTP_PREFIX)}
        missing, unexpected = self.load_state_dict(own, strict=False)
        missing = [m for m in missing if not m.startswith("rotary_emb.")]
        assert not missing and not unexpected, f"MTP weights: missing {missing}, unexpected {unexpected}"
        return self

    def fuse(self, hidden4, next_embeds):
        """The MTP residual: hidden4 [B, T, 4H] (the main model's final residual at t), next_embeds [B, T, H] (the
        embedding of token t + 1) -> [B, T, 4H]."""
        e = self.fc_embedding(self.pre_fc_norm_embedding(next_embeds))  # [B, T, H]
        hs = self.pre_fc_norm_hidden(hidden4).unflatten(-1, (self.hc_count, -1))  # [B, T, 4, H]
        if self.variant == "stream_mean":
            x = (self.fc_hidden(hs.mean(dim=-2)) + e).unsqueeze(-2).expand(*hs.shape)
        else:
            x = self.fc_hidden(hs) + e.unsqueeze(-2)
        return x.flatten(-2)

    def forward(self, hidden4, next_embeds):
        """-> the MTP hidden state [B, T, H] (the lm_head input): position t drafts token t + 2. Causal over the T
        positions (the MTP layer's own attention over the sequence, as when it runs over a whole prompt)."""
        x = self.fuse(hidden4, next_embeds)
        B, T = x.shape[:2]
        positions = torch.arange(T).view(1, 1, -1).expand(4, B, -1)
        text_positions, mrope_positions = positions[0], positions[1:]
        cache = DynamicCache(config=self.config)
        cache.position_ids = mrope_positions  # the indexer reads the full positions from the cache
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=next_embeds,
            attention_mask=None,
            past_key_values=cache,
            position_ids=text_positions,
            allow_is_causal_skip=False,
        )
        position_embeddings = self.rotary_emb(next_embeds, mrope_positions)
        out = self.layer(x, position_embeddings=position_embeddings, attention_mask=mask, past_key_values=cache)
        return self.hyper_connection_mixer(out)


def load_mtp_state(ckpt_dir, extra=("lm_head.weight",)):
    """The mtp.* tensors and the extra ones (lm_head, the embedding) from the checkpoint's safetensors: {key: tensor}."""
    import json
    from pathlib import Path

    from safetensors import safe_open

    index = json.loads((Path(ckpt_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(MTP_PREFIX) or k in extra]
    by_file = {}
    for k in keys:
        by_file.setdefault(index[k], []).append(k)
    out = {}
    for name, file_keys in by_file.items():
        with safe_open(str(Path(ckpt_dir) / name), framework="pt") as f:
            for k in file_keys:
                out[k] = f.get_tensor(k)
    return out
