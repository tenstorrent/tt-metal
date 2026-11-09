# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks for the Qwen3.8-Flash-Next (qwen4_exp) config shim and layer-bounded loader.

Uses a tiny synthetic checkpoint with the real Flash-Next tensor names, so no device and no download.
"""
import json

import pytest
import torch
from safetensors.torch import save_file

from models.demos.qwen38_flash_next.tt.qwen4_exp_config import register_qwen4_exp_config
from models.demos.qwen38_flash_next.tt.weight_mapping import (
    Qwen4ExpCheckpoint,
    StateDictCheckpoint,
    check_weight_coverage,
    load_qwen4_exp_state_dict,
    unmapped_tensors,
)

LM = "model.language_model."

# Composite config.json of Qwen/Qwen3.8-Flash-Next with the real text fields, cut to 4 layers. Complete
# enough for the strict official Qwen4ExpConfig validation (transformers main) and for the shim.
_TEXT_KEYS = {
    "hidden_size": 2560,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248320,
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "max_position_embeddings": 262144,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "output_gate_type": "sigmoid",
    "hc_count": 4,
    "hc_lowrank": 320,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20000000,
    "split_ngram_parts": 128,
    "make_ngram_vocab_size_divisible_by": 128,
    "ple_embed_dim": 2560,
    "ple_conv_kernel_size": 4,
    "ple_layer_ids": [2],
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
    },
}
CONFIG = {
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "model_type": "qwen4_exp",
    "vision_config": {"model_type": "qwen4_exp", "depth": 2, "out_hidden_size": 2560},
    "text_config": {
        "model_type": "qwen4_exp_text",
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        **_TEXT_KEYS,
    },
}


# Two n-gram table shards with distinct values; HF concatenates them along rows (shard_0 first).
NGRAM_SHARDS = [(torch.arange(5 * 3).reshape(5, 3) + 100 * s).to(torch.bfloat16) for s in range(2)]


@pytest.fixture
def checkpoint(tmp_path):
    t = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)
    shards = {
        "model-00001.safetensors": {
            f"{LM}embed_tokens.weight": t(8, 4),
            f"{LM}hyper_connection_mixer.hc_norm.weight": t(16),
            "lm_head.weight": t(8, 4),
            f"{LM}layers.0.linear_attn.in_proj_qkv.weight": t(6, 4),
            f"{LM}layers.0.linear_attn.conv1d.weight": t(6, 1, 4),
            f"{LM}layers.0.attn_hyper_connection.block_inject_weight.weight": t(4, 16),
            f"{LM}layers.0.mlp.experts.gate_up_proj": t(2, 4, 4),
        },
        "model-00002.safetensors": {
            f"{LM}layers.1.ple.key_proj.weight": t(16, 4),
            f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": NGRAM_SHARDS[0],
            f"{LM}layers.3.self_attn.indexer.index_qk_proj.weight": t(5, 4),
            "mtp.fc_hidden.weight": t(4, 4),
            "model.visual.patch_embed.proj.weight": t(4, 4),
        },
        "model-00003.safetensors": {
            f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": NGRAM_SHARDS[1],
        },
    }
    weight_map = {}
    for filename, tensors in shards.items():
        save_file(tensors, str(tmp_path / filename))
        weight_map.update({k: filename for k in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    return tmp_path


def test_qwen4_exp_config_shim_parses_flash_next_config(checkpoint):
    from transformers import AutoConfig

    register_qwen4_exp_config()
    cfg = AutoConfig.from_pretrained(checkpoint)
    text = cfg.get_text_config()
    assert cfg.model_type == "qwen4_exp" and text.model_type == "qwen4_exp_text"
    assert (text.hidden_size, text.num_experts, text.num_experts_per_tok) == (2560, 512, 10)
    # Flash-Next-only fields survive as attributes, nested text_config keeps them in to_dict().
    assert (text.output_gate_type, text.hc_count, text.ple_layer_ids) == ("sigmoid", 4, [2])
    assert "hc_count" in cfg.to_dict()["text_config"]
    assert cfg.vision_config.out_hidden_size == 2560


def test_state_dict_remaps_keys_and_skips_vision_mtp_ngram(checkpoint):
    sd = load_qwen4_exp_state_dict(checkpoint)
    assert "tok_embeddings.weight" in sd and "output.weight" in sd
    assert "hyper_connection_mixer.hc_norm.weight" in sd
    # GDN weights stay RAW (fused qkv + conv1d) for the TP loaders.
    assert "layers.0.linear_attn.in_proj_qkv.weight" in sd and "layers.0.linear_attn.conv1d.weight" in sd
    assert "layers.0.attn_hyper_connection.block_inject_weight.weight" in sd
    assert "layers.1.ple.key_proj.weight" in sd
    assert "layers.3.self_attn.indexer.index_qk_proj.weight" in sd
    assert not any("ngram_embedding.shard_" in k or "visual" in k or k.startswith("mtp") for k in sd)


def test_state_dict_loads_only_first_n_layers(checkpoint):
    sd = load_qwen4_exp_state_dict(checkpoint, n_layers=1)
    layers = {int(k.split(".")[1]) for k in sd if k.startswith("layers.")}
    assert layers == {0}
    assert "tok_embeddings.weight" in sd and "output.weight" in sd


def test_state_dict_includes_ngram_table_on_request(checkpoint):
    sd = load_qwen4_exp_state_dict(checkpoint, include_ngram_table=True)
    assert "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" in sd
    assert "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight" in sd


def test_missing_shard_without_hub_repo_raises(checkpoint, expect_error):
    (checkpoint / "model-00002.safetensors").unlink()
    with expect_error(AssertionError, "no hub repo id"):
        load_qwen4_exp_state_dict(checkpoint)
    # A layer bound that avoids the missing shard never touches it.
    sd = load_qwen4_exp_state_dict(checkpoint, n_layers=1)
    assert "layers.0.mlp.experts.gate_up_proj" in sd


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("0", False), ("1", True)], ids=["unset", "0", "1"])
def test_sparse_fabric2d_switch_reaches_the_moe_config(checkpoint, monkeypatch, value, expected):
    """TT_QWEN38_SPARSE_FABRIC2D (the switch demo.open_galaxy reads to raise the fabric payload) also turns on the
    fabric-2D sparse MoE: model args -> MoEConfig.from_args, as the model builds its MoE layers."""
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.moe import MoEConfig
    from models.demos.qwen38_flash_next.tt.sparse_moe import SPARSE_FABRIC2D_ENV

    monkeypatch.setenv("HF_MODEL", str(checkpoint))
    if value is None:
        monkeypatch.delenv(SPARSE_FABRIC2D_ENV, raising=False)
    else:
        monkeypatch.setenv(SPARSE_FABRIC2D_ENV, value)
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_tokenizer", lambda self: None)
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_processor", lambda self: None)
    args = Qwen38FlashNextModelArgs(mesh_device=None)
    assert args.moe_sparse_fabric2d is expected
    assert MoEConfig.from_args(args).sparse_fabric2d is expected


def test_model_args_parse_flash_next_config(checkpoint, monkeypatch):
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs

    monkeypatch.setenv("HF_MODEL", str(checkpoint))
    # The synthetic checkpoint ships no tokenizer/processor files.
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_tokenizer", lambda self: None)
    monkeypatch.setattr(Qwen38FlashNextModelArgs, "create_processor", lambda self: None)
    args = Qwen38FlashNextModelArgs(mesh_device=None)
    assert (args.dim, args.n_layers, args.n_heads, args.n_kv_heads) == (2560, 4, 24, 2)
    assert args.gdn_output_gate == "sigmoid"
    assert args.moe_num_experts == 512 and all(args.is_moe_layer(i) for i in range(args.n_layers))
    assert args.hidden_dim == 640  # moe_intermediate_size stands in for the absent dense intermediate_size
    assert (args.hc_count, args.ple_layer_ids) == (4, [1])  # ple_layer_ids is 1-indexed in the config
    args.n_layers = 1
    assert {int(k.split(".")[1]) for k in args.load_state_dict() if k.startswith("layers.")} == {0}


def test_checkpoint_reads_layer_tensors_lazily(checkpoint, monkeypatch):
    ckpt = Qwen4ExpCheckpoint(checkpoint)
    assert ckpt.num_layers == 3  # layers 0, 1, 3 have tensors in the synthetic checkpoint
    reads = []
    real_read = Qwen4ExpCheckpoint.read
    monkeypatch.setattr(Qwen4ExpCheckpoint, "read", lambda self, key: reads.append(key) or real_read(self, key))

    layer0 = ckpt.layer(0)
    assert set(layer0) == {
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.0.linear_attn.conv1d.weight",
        "layers.0.attn_hyper_connection.block_inject_weight.weight",
        "layers.0.mlp.experts.gate_up_proj",
    }
    assert reads == []  # listing keys reads nothing
    mlp = layer0.sub("layers.0.mlp.")
    assert list(mlp) == ["experts.gate_up_proj"] and mlp["experts.gate_up_proj"].shape == (2, 4, 4)
    assert reads == [f"{LM}layers.0.mlp.experts.gate_up_proj"]  # only the looked-up tensor was read

    # The n-gram table is not part of the layer state dict.
    assert not any("ngram_embedding" in k for k in ckpt.layer(1))
    assert set(ckpt.globals()) == {"tok_embeddings.weight", "hyper_connection_mixer.hc_norm.weight", "output.weight"}


def test_ngram_table_rows_match_hf_concatenated_shards(checkpoint):
    table = Qwen4ExpCheckpoint(checkpoint).ngram_table()
    full = torch.cat(NGRAM_SHARDS, dim=0)  # HF: Concatenate(dim=0) over shard_0..N-1
    assert (table.num_rows, table.dim, table.rows_per_shard) == (10, 3, 5)
    ids = torch.tensor([[9, 0, 4], [5, 5, 7]])
    assert torch.equal(table[ids], full[ids])


def test_weight_coverage_accepts_every_checkpoint_tensor(checkpoint):
    ckpt = Qwen4ExpCheckpoint(checkpoint)
    assert unmapped_tensors(ckpt) == []
    check_weight_coverage(ckpt)


def test_weight_coverage_fails_loudly_on_unmapped_tensor(checkpoint, expect_error):
    ckpt = Qwen4ExpCheckpoint(checkpoint)
    ckpt._layers[0]["layers.0.mlp.renamed_gate.weight"] = f"{LM}layers.0.mlp.renamed_gate.weight"
    with expect_error(ValueError, "layers.0.mlp.renamed_gate.weight"):
        check_weight_coverage(ckpt)


def test_state_dict_checkpoint_matches_lazy_checkpoint(checkpoint):
    ckpt = Qwen4ExpCheckpoint(checkpoint)
    sd = load_qwen4_exp_state_dict(checkpoint, include_ngram_table=True)
    mem = StateDictCheckpoint(sd)
    assert sorted(mem.globals()) == sorted(ckpt.globals())
    assert mem.layer_indices == ckpt.layer_indices
    for i in ckpt.layer_indices:
        assert sorted(mem.layer(i)) == sorted(ckpt.layer(i))
    torch.testing.assert_close(mem.ngram_table(), torch.cat(NGRAM_SHARDS), rtol=0, atol=0)
