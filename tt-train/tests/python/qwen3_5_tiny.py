# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A tiny random Qwen3.5 checkpoint and helpers shared by the test_qwen3_5_*.py tests (no checkpoint download).

The tiny model keeps every structural feature of the real ones: 3 Gated DeltaNet layers + 1 gated attention layer,
2 value heads per key head in the DeltaNet (as the 9B), an untied (or tied) LM head, partial RoPE and zero-centered
norms. Its checkpoint uses the released checkpoints' dtypes (bf16, fp32 ``A_log`` and DeltaNet norms), and its
DeltaNet decays are slow (as in trained models), so the recurrent state carries information across many chunks.
Requires torch, transformers (with Qwen3.5) and safetensors; tests importorskip them before importing this module.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import ttml
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

import ttnn
from ttml.models.qwen3_5 import Qwen3_5, create_qwen3_5_config_from_hf, load_from_safetensors
from ttml.models.qwen3_5.packing import packed_arrays

FP32 = ttnn.DataType.FLOAT32
FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")  # stored in fp32 in the released checkpoints
MAX_SEQ = 512  # RoPE table length of the tiny model: covers every sequence the tests run


def make_tiny_checkpoint(path, head_dim: int = 128, num_attention_heads: int = 4, tie: bool = False):
    """Write a random 4-layer Qwen3.5 to ``path`` in the HF ``Qwen3_5ForConditionalGeneration`` layout.

    Returns ``(path, torch reference model, ttml config)``; the reference holds exactly the checkpoint's values.
    """
    text = Qwen3_5TextConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=2,
        head_dim=head_dim,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
        tie_word_embeddings=tie,
    )
    torch.manual_seed(0)
    ref = Qwen3_5ForCausalLM(text).float().eval()
    with torch.no_grad():
        for name, p in ref.named_parameters():
            p.add_(0.05 * torch.randn_like(p))  # off its init (zero-centered norms start at 0, taps at default)
            if name.endswith("A_log"):  # slow decays: A in [0.05, 1], softplus(a + dt_bias) ~ softplus(-4)
                p.copy_(torch.empty_like(p).uniform_(0.05, 1.0).log())
            elif name.endswith("dt_bias"):
                p.fill_(-4.0)
            if not name.endswith(FP32_SUFFIXES):
                p.copy_(p.bfloat16().float())  # the reference holds the bf16 checkpoint values exactly
    state = {}
    for k, v in ref.state_dict().items():
        if tie and k == "lm_head.weight":  # tied checkpoints store only the embedding
            continue
        name = "model.language_model." + k[len("model.") :] if k.startswith("model.") else k
        state[name] = v.contiguous() if name.endswith(FP32_SUFFIXES) else v.bfloat16().contiguous()
    save_file(state, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({"tie_word_embeddings": tie, "text_config": text.to_dict()}))
    return path, ref, create_qwen3_5_config_from_hf(json.loads((path / "config.json").read_text()), MAX_SEQ)


def ttml_model(path, cfg):
    model = Qwen3_5(cfg)
    load_from_safetensors(model, path, cfg)
    model.train()
    return model


def to_tensor(arr, layout=ttnn.Layout.TILE, dtype=ttnn.DataType.BFLOAT16):
    return ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr), layout, dtype)


def grad(model, name):
    params = model.parameters()
    root = next(iter(params)).split("/", 1)[0]
    return params[f"{root}/{name}"].get_grad_tensor().to_numpy(FP32)


def pcc(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def run_packed(model, packs, seq, use_isolation):
    """Forward + backward of the sum over examples of their mean answer-token loss; returns those means."""
    ids, labels, weight, mask, reset, keep, spans = packed_arrays(packs, eos_id=1, seq=seq)
    w = np.zeros_like(weight)
    for lo, hi in spans[0]:
        w[0, lo:hi] = 1.0 / (hi - lo)
    isolation = {}
    if use_isolation:
        isolation = {"deltanet_reset": to_tensor(reset, dtype=FP32), "conv_keep": to_tensor(keep)}
    ids = to_tensor(ids.reshape(1, 1, 1, seq), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    logits = model(ids, to_tensor(mask), **isolation)
    ce = ttml.ops.loss.cross_entropy_loss(
        logits, to_tensor(labels, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), ttml.ops.ReduceType.NONE
    )
    per_token = ce.to_numpy(FP32).reshape(-1)
    ttml.ops.unary.mean(ttml.ops.binary.mul(ce, to_tensor((w * seq).reshape(1, 1, seq, 1), dtype=FP32))).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return [float(per_token[lo:hi].mean()) for lo, hi in spans[0]]
