# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.models.qwen3_5 against HF transformers (fp32, CPU) on a tiny random Qwen3.5: logits and parameter gradients."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("safetensors.torch")

import qwen3_5_tiny as tiny  # noqa: E402
import ttml  # noqa: E402

import ttnn  # noqa: E402

pytestmark = pytest.mark.requires_device

SEQ = 128


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return tiny.make_tiny_checkpoint(tmp_path_factory.mktemp("qwen3_5_tiny"))


def test_forward_and_gradients_match_hf(tiny_checkpoint):
    path, ref, cfg = tiny_checkpoint
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=(1, SEQ))
    w = (rng.standard_normal((1, SEQ, cfg.vocab_size)) / np.sqrt(SEQ * cfg.vocab_size)).astype(np.float32)

    ref.zero_grad()
    logits_ref = ref(input_ids=torch.from_numpy(tokens)).logits
    (logits_ref * torch.from_numpy(w)).sum().backward()

    model = tiny.ttml_model(path, cfg)
    logits = model(
        tiny.to_tensor(tokens.reshape(1, 1, 1, SEQ).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        tiny.to_tensor(np.tril(np.ones((1, 1, SEQ, SEQ), np.float32))),
    )
    weights = tiny.to_tensor(w.reshape(1, 1, SEQ, cfg.vocab_size), dtype=tiny.FP32)
    ttml.ops.unary.mean(ttml.ops.binary.mul(logits, weights)).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert tiny.pcc(logits.to_numpy(tiny.FP32)[..., : cfg.vocab_size], logits_ref.detach().numpy()) > 0.99

    hf = dict(ref.named_parameters())
    lin = "model.layers.0.linear_attn"
    checks = {
        "blocks/0/linear_attn/in_proj_qkv/weight": hf[f"{lin}.in_proj_qkv.weight"].grad,
        "blocks/0/linear_attn/in_proj_a/weight": hf[f"{lin}.in_proj_a.weight"].grad,
        "blocks/0/linear_attn/out_proj/weight": hf[f"{lin}.out_proj.weight"].grad,
        "blocks/0/linear_attn/A_log": hf[f"{lin}.A_log"].grad,
        "blocks/0/linear_attn/dt_bias": hf[f"{lin}.dt_bias"].grad,
        "blocks/0/linear_attn/norm_weight": hf[f"{lin}.norm.weight"].grad,
        "blocks/0/linear_attn/conv_tap3": hf[f"{lin}.conv1d.weight"].grad[:, 0, 3],
        "blocks/0/mlp/down_proj/weight": hf["model.layers.0.mlp.down_proj.weight"].grad,
        "blocks/3/self_attn/o_proj/weight": hf["model.layers.3.self_attn.o_proj.weight"].grad,
        "fc/weight": hf["lm_head.weight"].grad,
    }
    pccs = {name: tiny.pcc(tiny.grad(model, name).reshape(-1)[: g.numel()], g.numpy()) for name, g in checks.items()}
    assert min(pccs.values()) > 0.98, pccs


def test_rejects_sequences_longer_than_the_rope_tables(tiny_checkpoint, expect_error):
    path, _, cfg = tiny_checkpoint
    model = tiny.ttml_model(path, cfg)
    seq = cfg.max_position_embeddings + 64
    tokens = np.zeros((1, 1, 1, seq), np.uint32)
    with expect_error(ValueError, "max_position_embeddings"):
        model(tiny.to_tensor(tokens, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), None)
