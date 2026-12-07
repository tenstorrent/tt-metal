# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for ttml.models.qwen3_5 on a tiny random Qwen3.5 (no checkpoint download).

The tiny model keeps every structural feature of the real ones: 3 Gated DeltaNet layers + 1 gated attention layer,
2 value heads per key head in the DeltaNet (as the 9B), an untied LM head, partial RoPE and zero-centered norms.
  * forward logits and parameter gradients match HF transformers (fp32, CPU);
  * packed sequences: each example's loss and gradients equal those of the example run alone;
  * HF -> ttml -> HF export reproduces the checkpoint.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import ttml

import ttnn

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
configuration = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
safetensors_torch = pytest.importorskip("safetensors.torch")

from ttml.common.utils import apply_precision
from ttml.models.qwen3_5 import (
    Qwen3_5,
    create_qwen3_5_config_from_hf,
    export_hf_safetensors,
    load_from_safetensors,
)
from ttml.models.qwen3_5.packing import GAP, packed_arrays

pytestmark = pytest.mark.requires_device

FP32 = ttnn.DataType.FLOAT32
SEQ = 128
MAX_SEQ = 512  # RoPE table length: covers the packed sequences below


def _pcc(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def make_tiny_checkpoint(path, head_dim: int = 128, num_attention_heads: int = 4):
    """Write a random 4-layer Qwen3.5 to ``path`` in the HF ``Qwen3_5ForConditionalGeneration`` layout.

    Returns ``(path, torch reference model, ttml config)``.
    """
    text = configuration.Qwen3_5TextConfig(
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
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    ref = modeling.Qwen3_5ForCausalLM(text).float().eval()
    with torch.no_grad():  # move every weight off its init (zero-centered norms start at 0, taps at default)
        for p in ref.parameters():
            p.add_(0.05 * torch.randn_like(p))
    state = {
        ("model.language_model." + k[len("model.") :] if k.startswith("model.") else k): v.contiguous()
        for k, v in ref.state_dict().items()
    }
    safetensors_torch.save_file(state, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({"tie_word_embeddings": False, "text_config": text.to_dict()}))
    return path, ref, create_qwen3_5_config_from_hf(json.loads((path / "config.json").read_text()), MAX_SEQ)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return make_tiny_checkpoint(tmp_path_factory.mktemp("qwen3_5_tiny"))


def _ttml_model(path, cfg):
    model = Qwen3_5(cfg)
    load_from_safetensors(model, path, cfg)
    model.train()
    return model


def _tensor(arr, layout=ttnn.Layout.TILE, dtype=ttnn.DataType.BFLOAT16):
    return ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr), layout, dtype)


def _grad(model, name):
    params = model.parameters()
    root = next(iter(params)).split("/", 1)[0]
    return params[f"{root}/{name}"].get_grad_tensor().to_numpy(FP32)


def test_forward_and_gradients_match_hf(tiny_checkpoint):
    path, ref, cfg = tiny_checkpoint
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg.vocab_size, size=(1, SEQ))
    w = (rng.standard_normal((1, SEQ, cfg.vocab_size)) / np.sqrt(SEQ * cfg.vocab_size)).astype(np.float32)

    ref.zero_grad()
    logits_ref = ref(input_ids=torch.from_numpy(tokens)).logits
    (logits_ref * torch.from_numpy(w)).sum().backward()

    model = _ttml_model(path, cfg)
    logits = model(
        _tensor(tokens.reshape(1, 1, 1, SEQ).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        _tensor(np.tril(np.ones((1, 1, SEQ, SEQ), np.float32))),
    )
    loss = ttml.ops.unary.mean(ttml.ops.binary.mul(logits, _tensor(w.reshape(1, 1, SEQ, cfg.vocab_size), dtype=FP32)))
    loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert _pcc(logits.to_numpy(FP32)[..., : cfg.vocab_size], logits_ref.detach().numpy()) > 0.99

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
    worst = {name: _pcc(_grad(model, name).reshape(-1)[: g.numel()], g.numpy()) for name, g in checks.items()}
    assert min(worst.values()) > 0.98, worst


def _run_packed(model, packs, seq, use_isolation):
    """Forward + backward of sum over examples of their mean answer-token loss; returns those means."""
    ids, labels, weight, mask, reset, keep, spans = packed_arrays(packs, eos_id=1, seq=seq, num_v_heads=4)
    w = np.zeros_like(weight)
    for lo, hi in spans[0]:
        w[0, lo:hi] = 1.0 / (hi - lo)
    if use_isolation:
        model.set_sequence_resets(_tensor(reset, dtype=FP32), _tensor(keep))
    else:
        model.set_sequence_resets(None, None)
    logits = model(_tensor(ids.reshape(1, 1, 1, seq), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), _tensor(mask))
    ce = ttml.ops.loss.cross_entropy_loss(
        logits, _tensor(labels, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), ttml.ops.ReduceType.NONE
    )
    per_token = ce.to_numpy(FP32).reshape(-1)
    ttml.ops.unary.mean(ttml.ops.binary.mul(ce, _tensor((w * seq).reshape(1, 1, seq, 1), dtype=FP32))).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return [float(per_token[lo:hi].mean()) for lo, hi in spans[0]]


def test_packing_matches_separate_runs(tiny_checkpoint):
    path, _, cfg = tiny_checkpoint
    rng = np.random.default_rng(1)
    examples = [
        (rng.integers(2, cfg.vocab_size, n_p).tolist(), rng.integers(2, cfg.vocab_size, n_a).tolist())
        for n_p, n_a in ((40, 30), (25, 50), (60, 20), (35, 35))
    ]
    seq = 384
    assert sum(len(p) + len(a) + 1 + GAP for p, a in examples) <= seq

    packed_model, separate_model = _ttml_model(path, cfg), _ttml_model(path, cfg)
    packed = _run_packed(packed_model, [examples], seq, use_isolation=True)
    separate = []
    for ex in examples:
        n = (len(ex[0]) + len(ex[1]) + 1 + GAP + 63) // 64 * 64  # chunk_gated_delta_rule: T % 64 == 0
        separate += _run_packed(separate_model, [[ex]], n, use_isolation=False)

    np.testing.assert_allclose(packed, separate, rtol=0.02)
    for name in (
        "blocks/0/linear_attn/in_proj_qkv/weight",
        "blocks/0/linear_attn/A_log",
        "blocks/0/linear_attn/conv_tap0",
        "blocks/3/self_attn/q_proj/weight",
        "blocks/2/mlp/down_proj/weight",
    ):
        assert _pcc(_grad(packed_model, name), _grad(separate_model, name)) > 0.99, name


def test_export_round_trips_the_checkpoint(tiny_checkpoint, tmp_path):
    path, _, cfg = tiny_checkpoint
    model = Qwen3_5(cfg)
    apply_precision(model, {"master_dtype": "float32"})  # exact fp32 values on device
    load_from_safetensors(model, path, cfg)
    export_hf_safetensors(model, cfg, tmp_path, path)

    source = safetensors_torch.load_file(str(path / "model.safetensors"))
    exported = {}
    for f in tmp_path.glob("*.safetensors"):
        exported.update(safetensors_torch.load_file(str(f)))
    assert set(exported) == set(source)
    for name, src in source.items():
        expected = src.to(torch.bfloat16).float()  # the export is bf16
        got = exported[name].float()
        assert got.shape == expected.shape, name
        # one bf16 ulp: (1 + w) - 1 for the zero-centered norms can differ in the last bit
        torch.testing.assert_close(got, expected, rtol=2**-7, atol=1e-6, msg=name)


def test_rejects_sequences_longer_than_the_rope_tables(tiny_checkpoint, expect_error):
    path, _, cfg = tiny_checkpoint
    model = _ttml_model(path, cfg)
    seq = cfg.max_position_embeddings + 64
    tokens = np.zeros((1, 1, 1, seq), np.uint32)
    with expect_error(ValueError, "max_position_embeddings"):
        model(_tensor(tokens, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32), None)
