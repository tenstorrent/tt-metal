# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic-checkpoint helpers for Llama safetensors load/export tests."""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
from ttml.models import EmbeddingPlacement, WeightTyingType
from ttml.models.llama import LlamaConfig
from ttml.parallel import TPStrategy

N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
MODEL_HIDDEN = 128
INTERMEDIATE = 128
VOCAB = 128
SEQ_LEN = 64
MODEL_HEAD_DIM = MODEL_HIDDEN // N_HEADS


def save_checkpoint(directory, *shards: dict[str, np.ndarray]) -> None:
    """Each dict as one HF-named shard file."""
    save_file = pytest.importorskip("safetensors.numpy").save_file
    for i, shard in enumerate(shards, 1):
        save_file(shard, str(directory / f"model-{i:05d}-of-{len(shards):05d}.safetensors"))


def coverage_config(**overrides):
    defaults = dict(
        hidden_size=MODEL_HIDDEN,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV_HEADS,
        num_hidden_layers=N_LAYERS,
        intermediate_size=INTERMEDIATE,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ_LEN,
    )
    return LlamaConfig(**{**defaults, **overrides})


def e2e_config(tp_strategy: TPStrategy, placement: EmbeddingPlacement, tying=WeightTyingType.Disabled, **overrides):
    return coverage_config(tp_strategy=tp_strategy, embedding_placement=placement, weight_tying=tying, **overrides)


def hf_tensors(
    vocab: int = VOCAB,
    dtype=np.float32,
    tied: bool = False,
    hidden: int = MODEL_HIDDEN,
    heads: int = N_HEADS,
    kv_heads: int = N_KV_HEADS,
    seed: int = 99,
) -> dict[str, np.ndarray]:
    """A synthetic HF Llama checkpoint; real ones are bf16, so *dtype* covers that read path. *hidden*, *heads* and
    *kv_heads* size the attention (the defaults are the coverage config's)."""
    rng = np.random.default_rng(seed)
    head_dim = hidden // heads

    def w(rows, cols):
        return rng.standard_normal((rows, cols)).astype(dtype)

    def gamma():
        return rng.standard_normal(hidden).astype(dtype)

    tensors = {
        "model.embed_tokens.weight": w(vocab, hidden),
        "lm_head.weight": w(vocab, hidden),
        "model.norm.weight": gamma(),
    }
    if tied:
        del tensors["lm_head.weight"]
    for layer in range(N_LAYERS):
        pfx = f"model.layers.{layer}"
        tensors.update(
            {
                f"{pfx}.input_layernorm.weight": gamma(),
                f"{pfx}.post_attention_layernorm.weight": gamma(),
                f"{pfx}.self_attn.q_proj.weight": w(heads * head_dim, hidden),
                f"{pfx}.self_attn.k_proj.weight": w(kv_heads * head_dim, hidden),
                f"{pfx}.self_attn.v_proj.weight": w(kv_heads * head_dim, hidden),
                f"{pfx}.self_attn.o_proj.weight": w(hidden, hidden),
                f"{pfx}.mlp.gate_proj.weight": w(INTERMEDIATE, hidden),
                f"{pfx}.mlp.up_proj.weight": w(INTERMEDIATE, hidden),
                f"{pfx}.mlp.down_proj.weight": w(hidden, INTERMEDIATE),
            }
        )
    return tensors


def write_hf_checkpoint(directory, tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Save *tensors* as two shard files, alternating tensors so each fused group spans both files."""
    items = list(tensors.items())
    save_checkpoint(directory, dict(items[0::2]), dict(items[1::2]))
    return tensors


def hf_llama(directory, tied: bool, rope: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``LlamaForCausalLM`` into *directory* in bf16, as real checkpoints ship.
    Return a prompt and HF's float32 logits for it, computed from those same bf16 weights.
    *rope* adds a RoPE scaling, e.g. ``LLAMA3_ROPE``."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        hidden_size=MODEL_HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV_HEADS,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ_LEN,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0, **(rope or {})},
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so swapping two norms shows
            else:
                # HF's 0.02 init leaves attention near uniform, where skipping the RoPE unpermute passes.
                param.copy_(torch.randn_like(param) * MODEL_HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()  # exact: every bf16 value is a float32

    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ_LEN))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def store_as(model, dtype) -> None:
    """Store every parameter as *dtype*, as a run that trains in that precision does. New parameters are bf16."""
    precision = (
        ttml.autograd.PreferredPrecision.FULL
        if dtype == ttnn.DataType.FLOAT32
        else ttml.autograd.PreferredPrecision.HALF
    )
    for param in model.parameters().values():
        param.set_value(param.get_value(precision))


def read_safetensors_dir(directory) -> dict[str, np.ndarray]:
    """Every tensor of every .safetensors file in *directory*."""
    load_file = pytest.importorskip("safetensors.numpy").load_file
    tensors: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob("*.safetensors")):
        shard = load_file(str(path))
        overlap = tensors.keys() & shard.keys()
        assert not overlap, f"duplicate tensors across shards in {directory}: {sorted(overlap)}"
        tensors.update(shard)
    return tensors


def assert_same_tensors(got: dict[str, np.ndarray], expected: dict[str, np.ndarray]) -> None:
    """The same names, and each tensor of the same dtype, shape and bits."""
    assert sorted(got) == sorted(expected)
    for name, value in expected.items():
        assert (got[name].dtype, got[name].shape) == (value.dtype, value.shape), name
        assert got[name].tobytes() == value.tobytes(), f"{name}: other values than the checkpoint's"


def assert_live_and_offline_export(
    model,
    expected: dict[str, np.ndarray],
    tmp_path,
    *,
    export_dir: str = "export",
    ckpt_dir: str = "ckpt",
    offline_dir: str = "offline",
    max_shard_size: int | str = "5GB",
):
    """Export *model* live and offline via a DCP checkpoint, asserting both match *expected* bit for bit."""
    import ttml.distributed_checkpointing as dcp
    from ttml.formats import hf
    from ttml.models.llama import Llama

    live = hf.export(model, tmp_path / export_dir, max_shard_size=max_shard_size)
    assert_same_tensors(read_safetensors_dir(live), expected)

    ckpt = tmp_path / ckpt_dir
    dcp.save(str(ckpt), model=model)
    offline = hf.export_from_checkpoint(
        ckpt, (Llama, model.config), tmp_path / offline_dir, max_shard_size=max_shard_size
    )
    assert_same_tensors(read_safetensors_dir(offline), expected)
    return live, offline
