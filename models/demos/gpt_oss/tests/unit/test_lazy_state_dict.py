# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only check that GptOssLazyStateDict matches the eager from_pretrained load (#60193).

Builds a tiny MXFP4 GPT-OSS checkpoint with random weights, then loads it both ways through
ModelArgs.load_state_dict and requires the same keys and bit-identical tensors.
"""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import GptOssConfig, GptOssForCausalLM

from models.demos.gpt_oss.tt.model_config import ModelArgs
from models.demos.gpt_oss.utils.lazy_state_dict import GptOssLazyStateDict
from models.demos.gpt_oss.utils.substate import substate

HIDDEN = 128
INTERMEDIATE = 64
NUM_EXPERTS = 4
MXFP4_BLOCK = 32  # values per scale; a block packs two FP4 values per byte


def _write_mxfp4_checkpoint(path, num_shards):
    config = GptOssConfig(
        num_hidden_layers=2,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_local_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        vocab_size=256,
        layer_types=["sliding_attention", "full_attention"],
    )
    torch.manual_seed(0)
    model = GptOssForCausalLM(config).to(torch.bfloat16)
    tensors = {}
    for key, value in model.state_dict().items():
        if key.endswith("mlp.experts.gate_up_proj") or key.endswith("mlp.experts.down_proj"):
            # HF layout is [E, in, out]; the checkpoint stores blocks [E, out, in / 32, 16] + scales [E, out, in / 32]
            experts, in_features, out_features = value.shape
            groups = in_features // MXFP4_BLOCK
            tensors[f"{key}_blocks"] = torch.randint(
                0, 256, (experts, out_features, groups, MXFP4_BLOCK // 2), dtype=torch.uint8
            )
            tensors[f"{key}_scales"] = torch.randint(122, 131, (experts, out_features, groups), dtype=torch.uint8)
        else:
            tensors[key] = value.contiguous()

    # Spread keys round-robin over the shards, keeping each _blocks/_scales pair in one shard as HF does
    bases = sorted({k.removesuffix("_blocks").removesuffix("_scales") for k in tensors})
    shard_of = {base: i % num_shards for i, base in enumerate(bases)}
    weight_map = {}
    for shard in range(num_shards):
        name = f"model-{shard:05d}-of-{num_shards:05d}.safetensors" if num_shards > 1 else "model.safetensors"
        shard_keys = [k for k in tensors if shard_of[k.removesuffix("_blocks").removesuffix("_scales")] == shard]
        save_file({k: tensors[k] for k in shard_keys}, str(path / name))
        weight_map.update({k: name for k in shard_keys})
    if num_shards > 1:
        (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    config_dict = config.to_dict()
    config_dict["quantization_config"] = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": [
            "model.layers.*.self_attn",
            "model.layers.*.mlp.router",
            "model.embed_tokens",
            "lm_head",
        ],
    }
    (path / "config.json").write_text(json.dumps(config_dict))
    return config


@pytest.mark.parametrize("num_shards", [1, 3])
def test_lazy_state_dict_matches_from_pretrained(tmp_path, monkeypatch, num_shards):
    config = _write_mxfp4_checkpoint(tmp_path, num_shards)
    # The release settings' GPTQ dense file (gpt-oss-20b's real weights) would replace this random checkpoint's values.
    monkeypatch.delenv("GPT_OSS_DENSE_ROUNDED_DECODE", raising=False)

    monkeypatch.setenv("GPT_OSS_EAGER_HF_LOAD", "1")
    eager = ModelArgs.load_state_dict(str(tmp_path), convert_to_meta_format=True)
    monkeypatch.delenv("GPT_OSS_EAGER_HF_LOAD")
    lazy = ModelArgs.load_state_dict(str(tmp_path), convert_to_meta_format=True)

    assert isinstance(lazy, GptOssLazyStateDict)
    assert set(lazy) == set(eager)
    for key in eager:
        assert lazy[key].dtype == eager[key].dtype, key
        assert lazy[key].shape == eager[key].shape, key
        assert torch.equal(lazy[key], eager[key]), key

    # Model construction reads the lazy dict only through substate(); it must return plain dicts
    # with the same contents as on the eager dict.
    for layer_idx in range(config.num_hidden_layers):
        lazy_layer = substate(lazy, f"model.layers.{layer_idx}")
        eager_layer = substate(eager, f"model.layers.{layer_idx}")
        assert type(lazy_layer) is dict
        assert lazy_layer.keys() == eager_layer.keys()
        assert all(torch.equal(lazy_layer[k], eager_layer[k]) for k in eager_layer)


def test_eager_load_rejects_dense_rounded(tmp_path, monkeypatch, expect_error):
    # The eager path does not apply the GPTQ-rounded dense weights, whose values name the TT caches: refuse the mix.
    monkeypatch.setenv("GPT_OSS_DENSE_ROUNDED_DECODE", str(tmp_path / "dense_gptq_device.pt"))
    monkeypatch.setenv("GPT_OSS_EAGER_HF_LOAD", "1")
    with expect_error(ValueError, "GPT_OSS_DENSE_ROUNDED_DECODE"):
        ModelArgs.load_state_dict(str(tmp_path), convert_to_meta_format=True)


def test_dense_rounded_overlay(tmp_path, monkeypatch):
    """GPT_OSS_DENSE_ROUNDED_DECODE: its tensors (GPTQ-rounded, q / k already in Meta order) replace the checkpoint's,
    served as stored (not permuted again) under their own names and as "<key>_decode"; every other key is the
    checkpoint's, and no "_decode" alias appears for a key the file does not hold."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    config = _write_mxfp4_checkpoint(ckpt, num_shards=1)
    monkeypatch.delenv("GPT_OSS_DENSE_ROUNDED_DECODE", raising=False)
    plain = GptOssLazyStateDict(str(ckpt), config.head_dim, convert_to_meta_format=True)

    q_key = "model.layers.0.self_attn.q_proj.weight"
    router_key = "model.layers.1.mlp.router.weight"
    rounded = {q_key: torch.randn_like(plain[q_key]), router_key: torch.randn_like(plain[router_key])}
    torch.save(rounded, tmp_path / "dense_gptq_device.pt")
    monkeypatch.setenv("GPT_OSS_DENSE_ROUNDED_DECODE", str(tmp_path / "dense_gptq_device.pt"))
    lazy = GptOssLazyStateDict(str(ckpt), config.head_dim, convert_to_meta_format=True)

    for key, value in rounded.items():
        assert torch.equal(lazy[key], value), f"{key}: not the rounded tensor as stored"
        assert torch.equal(lazy[f"{key}_decode"], value), f"{key}_decode: not the rounded tensor"
        assert f"{key}_decode" in lazy and f"{key}_decode" in set(lazy)
    k_key = "model.layers.0.self_attn.k_proj.weight"
    assert torch.equal(lazy[k_key], plain[k_key])  # not in the file: the checkpoint's (Meta order)
    assert f"{k_key}_decode" not in lazy
    assert set(lazy) == set(plain) | {f"{key}_decode" for key in rounded}


def test_dense_rounded_overlay_meta_format_only(tmp_path, monkeypatch):
    """An HF-order load (convert_to_meta_format=False, a reference model) ignores GPT_OSS_DENSE_ROUNDED_DECODE: the
    file's q / k are in Meta order and its values are for the TT model only."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    config = _write_mxfp4_checkpoint(ckpt, num_shards=1)
    monkeypatch.delenv("GPT_OSS_DENSE_ROUNDED_DECODE", raising=False)
    plain = GptOssLazyStateDict(str(ckpt), config.head_dim, convert_to_meta_format=False)

    q_key = "model.layers.0.self_attn.q_proj.weight"
    torch.save({q_key: torch.randn_like(plain[q_key])}, tmp_path / "dense_gptq_device.pt")
    monkeypatch.setenv("GPT_OSS_DENSE_ROUNDED_DECODE", str(tmp_path / "dense_gptq_device.pt"))
    lazy = GptOssLazyStateDict(str(ckpt), config.head_dim, convert_to_meta_format=False)

    assert torch.equal(lazy[q_key], plain[q_key])  # the checkpoint's, in HF order
    assert f"{q_key}_decode" not in lazy
    assert set(lazy) == set(plain)
