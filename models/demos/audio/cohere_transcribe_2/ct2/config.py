# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model configuration read from the checkpoint's config.json / generation_config.json (cohere_asr_v2).
Nothing model-size specific is hard-coded: Nano and 2.0 differ only in these values."""
import json
import math
import os
from dataclasses import dataclass


@dataclass
class EncoderCfg:
    d: int
    layers: int
    heads: int
    head_dim: int
    ff: int
    conv_kernel: int
    mel_bins: int
    sub_channels: int
    sub_kernel: int
    sub_stride: int
    sub_factor: int
    eps: float
    rope_theta: float
    mlp_bias: bool
    attn_bias: bool
    attn_out_bias: bool
    conv_bias: bool
    ff_scale: float
    bn_eps: float = 1e-5  # nn.BatchNorm1d default (the reference builds BatchNorm1d(channels))

    @property
    def n_sub_convs(self):
        return int(round(math.log2(self.sub_factor)))

    def sub_len(self, n):
        """Valid frames after the subsampler: the reference's _get_subsampling_output_length."""
        pad = (self.sub_kernel - 1) // 2
        for _ in range(self.n_sub_convs):
            n = (n + 2 * pad - self.sub_kernel) // self.sub_stride + 1
        return n


@dataclass
class DecoderCfg:
    d: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ff: int
    vocab: int
    eps: float
    rope_theta: float
    max_positions: int


@dataclass
class ModelCfg:
    enc: EncoderCfg
    dec: DecoderCfg
    pad_id: int
    eos_id: int
    bos_id: int
    start_id: int
    max_length: int
    name: str

    @classmethod
    def load(cls, model_dir):
        c = json.load(open(os.path.join(model_dir, "config.json")))
        g = {}
        gp = os.path.join(model_dir, "generation_config.json")
        if os.path.exists(gp):
            g = json.load(open(gp))
        e, d = c["encoder_config"], c["decoder_config"]
        assert c["model_type"] == "cohere_asr_v2", c["model_type"]
        assert e.get("qk_norm", True) and e["hidden_act"] == "silu" and d["hidden_act"] == "silu"
        assert e["rope_parameters"]["rope_type"] == "default" and d["rope_parameters"]["rope_type"] == "default"
        heads = e["num_attention_heads"]
        enc = EncoderCfg(
            d=e["hidden_size"], layers=e["num_hidden_layers"], heads=heads,
            head_dim=e.get("head_dim") or e["hidden_size"] // heads, ff=e["intermediate_size"],
            conv_kernel=e["conv_kernel_size"], mel_bins=e["num_mel_bins"], sub_channels=e["subsampling_conv_channels"],
            sub_kernel=e["subsampling_conv_kernel_size"], sub_stride=e["subsampling_conv_stride"],
            sub_factor=e["subsampling_factor"], eps=e["rms_norm_eps"], rope_theta=e["rope_parameters"]["rope_theta"],
            mlp_bias=e["mlp_bias"], attn_bias=e["attention_bias"], attn_out_bias=e.get("attention_output_bias", True),
            conv_bias=e["convolution_bias"], ff_scale=e.get("feed_forward_residual_scale", 0.5))
        dec = DecoderCfg(
            d=d["hidden_size"], layers=d["num_hidden_layers"], heads=d["num_attention_heads"],
            kv_heads=d["num_key_value_heads"], head_dim=d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"],
            ff=d["intermediate_size"], vocab=d["vocab_size"], eps=d["rms_norm_eps"],
            rope_theta=d["rope_parameters"]["rope_theta"], max_positions=d["max_position_embeddings"])
        assert not d["attention_bias"] and not d["mlp_bias"]
        return cls(enc=enc, dec=dec, pad_id=c["pad_token_id"], eos_id=g.get("eos_token_id", c["eos_token_id"]),
                   bos_id=c["bos_token_id"], start_id=g.get("decoder_start_token_id", c["decoder_start_token_id"]),
                   max_length=g.get("max_length", 512), name=os.path.basename(os.path.normpath(model_dir)))
