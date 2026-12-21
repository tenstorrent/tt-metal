# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.models.check_hf`` / ``from_hf`` (over ``ttml.formats.{hf,peft}``), ``LlamaConfig.check_tensor_parallel``,
and ``sft_collate_fn``'s padding and mesh mapper options."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import ttml
import ttnn
from hf_io_test_helpers import hf_qwen3, ttml_causal_logits
from llama_safetensors_helpers import hf_llama
from ttml.datasets.hf_dataloader import sft_collate_fn
from ttml.models import EmbeddingPlacement, HfLora, LlamaConfig, check_hf, from_hf
from ttml.modules import LoraBlocks, LoraModel
from ttml.parallel import TPStrategy

safetensors_numpy = pytest.importorskip("safetensors.numpy")


def _llama(directory, tied=False):
    return hf_llama(directory, tied)


def _qwen3(directory, tied=False):
    return hf_qwen3(directory, tied)


# ── Device-free: check_hf, LlamaConfig.check_tensor_parallel, HfLora, sft_collate_fn guards ──


def test_models_import_stays_decoupled_from_formats_and_does_not_shadow():
    # Importing ttml.models keeps ttml.formats lazy and exposes builder alongside from_hf without shadowing.
    import ttml.models.builder as builder_mod

    assert callable(ttml.models.from_hf) and builder_mod.from_hf is ttml.models.from_hf
    assert ttml.models.builder is builder_mod
    assert hasattr(builder_mod, "read_hf_config")


def test_check_hf_reads_a_llama_and_its_lora_targets(tmp_path):
    _llama(tmp_path)
    spec = check_hf(tmp_path, max_sequence_length=64, lora=HfLora(("q_proj", "v_proj", "down_proj"), rank=4, alpha=8))
    assert spec.model_type == "llama" and spec.config.hidden_size == 128
    lora = spec.lora_config
    assert lora.rank == 4 and lora.alpha == 8
    assert r"^blocks\.0\.mlp\.w2$" in lora.target_modules
    head_rows, kv_rows = 128, 2 * 32
    assert lora.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, True)
    )


def test_check_hf_reads_a_qwen3_and_defaults_optional_hf_keys(tmp_path, expect_error):
    _qwen3(tmp_path, tied=True)
    spec = check_hf(tmp_path, max_sequence_length=32, lora=HfLora(("k_proj", "v_proj")))
    assert spec.model_type == "qwen3" and spec.config.head_dim == 32
    assert spec.lora_config.target_blocks[r"^blocks\.1\.self_attn\.kv_proj$"].adapted == (True, True)

    # Optional HF keys (rms_norm_eps, num_key_value_heads) default cleanly when omitted from config.json.
    cfg_path = tmp_path / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("rms_norm_eps", None)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert check_hf(tmp_path, max_sequence_length=32).config.rms_norm_eps == 1e-6

    # Invalid max_sequence_length is refused before opening a device (for Qwen3 too).
    for bad_seq in (0, -32):
        with expect_error(ValueError, "max_sequence_length"):
            check_hf(tmp_path, max_sequence_length=bad_seq)


def test_a_tensor_parallel_lora_gets_an_adapter_per_projection(tmp_path):
    """Under tensor parallel too a fused layer gets an adapter per projection, so any of its projections can be
    targeted alone."""
    _llama(tmp_path)
    spec = check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, lora=HfLora(("q_proj",)))
    head_rows, kv_rows = 128, 2 * 32
    assert spec.lora_config.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, False)
    )


@pytest.mark.parametrize("model_type", ["deepseek_v3", "gpt2", "mamba", ""])
def test_unsupported_models_and_malformed_configs_are_refused(tmp_path, expect_error, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    with expect_error(ValueError, "not supported"):
        check_hf(tmp_path, max_sequence_length=64)

    # Explicit empty model_type="" does not silently fall back to config.json's model_type.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    with expect_error(ValueError, "not supported"):
        check_hf(tmp_path, max_sequence_length=64, model_type="")

    # Non-object config.json and missing config.json fail cleanly.
    (tmp_path / "config.json").write_text("[]", encoding="utf-8")
    with expect_error(ValueError, "JSON object"):
        check_hf(tmp_path, max_sequence_length=64)
    with expect_error(FileNotFoundError, "no config.json"):
        check_hf(tmp_path / "missing", max_sequence_length=64)


def test_missing_shape_mismatch_tied_mismatch_and_unknown_target_are_refused(tmp_path, expect_error):
    _llama(tmp_path)
    with expect_error(ValueError, "no HF projections named"):
        check_hf(tmp_path, max_sequence_length=64, lora=HfLora(("c_attn",)))

    tensors = {}
    for path in tmp_path.glob("*.safetensors"):
        tensors.update(safetensors_numpy.load_file(str(path)))
        path.unlink()

    # Shape mismatch is refused by hf.check before opening a device.
    bad_shape = dict(tensors)
    bad_shape["model.layers.0.mlp.down_proj.weight"] = np.zeros((16, 16), dtype=np.float32)
    safetensors_numpy.save_file(bad_shape, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, "has shape"):
        check_hf(tmp_path, max_sequence_length=64)

    # Missing tensor is refused.
    del tensors["model.layers.1.mlp.up_proj.weight"]
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, "model.layers.1.mlp.up_proj.weight"):
        check_hf(tmp_path, max_sequence_length=64)

    # Tied Llama checkpoint shipping a distinct lm_head.weight is refused up front by hf.check.
    tied_dir = tmp_path / "tied_mismatch"
    _llama(tied_dir, tied=True)
    tied_tensors = {}
    for path in tied_dir.glob("*.safetensors"):
        tied_tensors.update(safetensors_numpy.load_file(str(path)))
        path.unlink()
    tied_tensors["lm_head.weight"] = tied_tensors["model.embed_tokens.weight"] + 1.0
    safetensors_numpy.save_file(tied_tensors, str(tied_dir / "model.safetensors"))
    with expect_error(RuntimeError, "differs from"):
        check_hf(tied_dir, max_sequence_length=64)


def test_qwen3_has_no_tensor_parallel(tmp_path, expect_error):
    _qwen3(tmp_path)
    with expect_error(ValueError, "no tensor parallel"):
        check_hf(tmp_path, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR)


def test_tensor_parallel_checks_reject_invalid_splits_and_tied_replicated_without_device(tmp_path, expect_error):
    _llama(tmp_path)  # 4 attention heads, 2 key/value heads
    check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=2)
    with expect_error(ValueError, "key/value heads must be divisible by TP size"):
        check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=4)

    # Invalid tp_size values (0, negative, bool, float) raise ValueError (never ZeroDivisionError or silent pass).
    cfg = LlamaConfig(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, intermediate_size=128)
    for bad_tp in (0, -2, True, 2.0):
        with expect_error(ValueError, "tp_size must be a positive int"):
            cfg.check_tensor_parallel(bad_tp)  # type: ignore[arg-type]

    # Tied Llama without VocabParallel is refused under TP even when tp_size=None.
    tied_dir = tmp_path / "tied"
    _llama(tied_dir, tied=True)
    with expect_error(ValueError, "VocabParallel"):
        check_hf(tied_dir, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR)
    check_hf(
        tied_dir,
        max_sequence_length=64,
        tp_strategy=TPStrategy.TENSOR,
        tp_size=2,
        embedding_placement=EmbeddingPlacement.VocabParallel,
    )


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
def test_a_quantized_checkpoint_is_refused_without_a_device(tmp_path, expect_error, kind):
    seq = 64 if kind == "llama" else 32
    (_llama if kind == "llama" else _qwen3)(tmp_path)

    tensors = {}
    for path in tmp_path.glob("*.safetensors"):
        tensors.update(safetensors_numpy.load_file(str(path)))
        path.unlink()
    name = "model.layers.0.mlp.down_proj.weight"
    tensors[name] = tensors[name].astype(np.int8)
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, f"{name}: stored as I8"):
        check_hf(tmp_path, max_sequence_length=seq)

    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "fp8"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with expect_error(ValueError, r"quantized checkpoints \(fp8\) are not supported"):
        check_hf(tmp_path, max_sequence_length=seq)


@pytest.mark.parametrize(
    "args,error,message",
    [
        (("q_proj",), TypeError, "sequence of projection names"),
        (((),), ValueError, "at least one target"),
        ((("q_proj",),), ValueError, "rank must be a positive int"),
    ],
)
def test_hf_lora_refuses_bad_targets_and_rank_types(expect_error, args, error, message):
    if args == (("q_proj",),):
        for bad_rank in (0, -1, True, 4.5, float("nan")):
            with expect_error(ValueError, message):
                HfLora(("q_proj",), rank=bad_rank)  # type: ignore[arg-type]
    else:
        with expect_error(error, message):
            HfLora(*args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"alpha": 0}, "alpha must be a finite positive"),
        ({"alpha": float("inf")}, "alpha must be a finite positive"),
        ({"alpha": float("nan")}, "alpha must be a finite positive"),
        ({"alpha": True}, "alpha must be a finite positive"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
    ],
)
def test_hf_lora_refuses_settings_no_adapter_has(expect_error, settings, message):
    with expect_error(ValueError, message):
        HfLora(("q_proj",), **settings)


def test_sft_collate_option_guards_are_device_free(expect_error):
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    with expect_error(TypeError, "positional"):
        sft_collate_fn(examples, 32, 0, None)
    with expect_error(ValueError, "for a batch of"):
        sft_collate_fn(examples * 3, 32, 0, batch_size=2)
    with expect_error(ValueError, "pad_to must be positive"):
        sft_collate_fn(examples, 32, 0, pad_to=0)
    with expect_error(ValueError, "shorter than"):
        sft_collate_fn([{"input_ids": list(range(40)), "labels": list(range(40))}], 64, 0, pad_to=32)
    with expect_error(ValueError, "longer than max_seq_len"):
        sft_collate_fn(examples, 32, 0, pad_to=64)


# ── Device ──


@pytest.mark.requires_device
def test_from_hf_builds_a_llama_with_lora_that_starts_as_the_base(tmp_path):
    from ttml.models.llama import Llama

    ids, _ = _llama(tmp_path)
    built = from_hf(tmp_path, max_sequence_length=64, lora=HfLora(("q_proj", "v_proj"), rank=4, alpha=8))
    assert isinstance(built.model, LoraModel) and isinstance(built.base, Llama)
    assert set(built.hf_spec.ttml_names) == {n for n in built.base.parameters() if not n.endswith(("lora_A", "lora_B"))}
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    plain = from_hf(tmp_path, max_sequence_length=64)
    # lora_B starts at zero, so the adapted model computes the base model's logits.
    np.testing.assert_array_equal(
        ttml_causal_logits(built.model, ids, 64, built.base.config.vocab_size),
        ttml_causal_logits(plain.model, ids, 64, plain.base.config.vocab_size),
    )


@pytest.mark.requires_device
def test_from_hf_builds_a_qwen3_with_lora_that_starts_as_the_base(tmp_path):
    from ttml.models.qwen3 import Qwen3

    ids, _ = _qwen3(tmp_path, tied=True)
    built = from_hf(tmp_path, max_sequence_length=32, lora=HfLora(("k_proj", "v_proj")))
    assert isinstance(built.model, LoraModel) and isinstance(built.base, Qwen3)
    assert built.loaded.left_at_init == ()
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    plain = from_hf(tmp_path, max_sequence_length=32)
    np.testing.assert_array_equal(
        ttml_causal_logits(built.model, ids, 32, built.base.config.vocab_size),
        ttml_causal_logits(plain.model, ids, 32, plain.base.config.vocab_size),
    )


@pytest.mark.requires_device
def test_a_load_that_leaves_a_parameter_at_its_initial_value_is_refused(tmp_path, monkeypatch, expect_error):
    """Defense-in-depth: even if a model's HfSpec omits ``prepare_load`` coverage checks and leaves a base parameter
    unmapped, ``from_hf`` refuses to return a model with weights left at random init."""
    from ttml.models.qwen3 import Qwen3

    _qwen3(tmp_path, tied=True)
    full = Qwen3.hf_spec

    @classmethod
    def short_one(cls, config, parameter_names=None, root=None):
        spec = full(config, parameter_names, root=root)
        # Drop prepare_load so hf.load returns LoadResult(left_at_init=(...,)) instead of failing in coverage check.
        return replace(spec, rules=spec.rules[1:], prepare_load=None)

    monkeypatch.setattr(Qwen3, "hf_spec", short_one)
    with expect_error(RuntimeError, "has no tensor for 1 parameters of the model"):
        from_hf(tmp_path, max_sequence_length=32)


@pytest.mark.requires_device
def test_a_short_batch_is_padded_with_masked_rows():
    examples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, 3, 4, 5]} for _ in range(3)]
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4)
    ids = batch.input_ids.to_numpy(ttnn.DataType.UINT32)
    labels = batch.labels.to_numpy(ttnn.DataType.UINT32)
    mask = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert ids.shape == (4, 1, 1, 4) and labels.shape == (4, 4) and mask.shape == (4, 1, 4, 1)
    assert (ids[3] == 99).all() and (labels[3] == 99).all()
    assert not mask[3].any() and mask[:3, 0, 1:, 0].all(), "real tokens scored, padding row zero"
    # The normalised mask is bf16, so its sum is 4 * 4 to bf16 precision.
    assert mask.sum() == pytest.approx(4 * 4, rel=1e-2), "mean(loss * mask) is the mean over the real tokens"


@pytest.mark.requires_device
def test_pad_to_gives_every_batch_one_tile_aligned_length():
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    batch = sft_collate_fn(examples, max_seq_len=64, pad_token_id=99, pad_to=64)
    ids = batch.input_ids.to_numpy(ttnn.DataType.UINT32)
    labels = batch.labels.to_numpy(ttnn.DataType.UINT32)
    mask = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert ids.shape == (1, 1, 1, 64) and labels.shape == (1, 64) and mask.shape == (1, 1, 64, 1)
    assert (ids[0, 0, 0, 3:] == 99).all() and (labels[0, 3:] == 99).all()
    assert not mask[0, 0, 3:].any() and (mask[0, 0, :3] > 0).all()
    assert mask.sum() == pytest.approx(64, rel=1e-2)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_from_hf_builds_tensor_parallel_llama_with_lora(tmp_path):
    """End-to-end ``from_hf`` with ``TPStrategy.TENSOR`` and ``LoraBlocks`` on a 2-device TP mesh."""
    _llama(tmp_path)
    built = from_hf(
        tmp_path,
        max_sequence_length=64,
        tp_strategy=TPStrategy.TENSOR,
        lora=HfLora(("q_proj", "down_proj"), rank=4, alpha=8),
    )
    assert isinstance(built.model, LoraModel)
    assert built.base.config.tp_strategy == TPStrategy.TENSOR
    assert built.loaded.left_at_init == ()
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_the_mapper_splits_the_batch_over_the_mesh():
    """Any data axis: the [1, 2] fixture's second axis stands in for a data-parallel one."""
    examples = [{"input_ids": [i, i + 1, i + 2], "labels": [i + 1, i + 2, i + 3]} for i in range(3)]
    mapper = ttml.mesh().axis_mapper("tp", tdim=0)
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4, mapper=mapper)
    id_shards = ttnn.get_device_tensors(batch.input_ids.get_value())
    label_shards = ttnn.get_device_tensors(batch.labels.get_value())
    mask_shards = ttnn.get_device_tensors(batch.loss_mask.get_value())
    assert [tuple(s.shape) for s in id_shards] == [(2, 1, 1, 3), (2, 1, 1, 3)]
    assert [tuple(s.shape) for s in label_shards] == [(2, 3), (2, 3)]
    assert [tuple(s.shape) for s in mask_shards] == [(2, 1, 3, 1), (2, 1, 3, 1)]
    assert ttnn.to_torch(id_shards[0]).reshape(2, 3).tolist() == [[0, 1, 2], [1, 2, 3]]
    assert ttnn.to_torch(id_shards[1]).reshape(2, 3).tolist() == [[2, 3, 4], [99, 99, 99]]
    assert ttnn.to_torch(label_shards[1]).reshape(2, 3).tolist() == [[3, 4, 5], [99, 99, 99]]
    # Device 1's second row is the masked padding row.
    mask1 = ttnn.to_torch(mask_shards[1]).float().reshape(2, 3)
    assert (mask1[0] > 0).all() and (mask1[1] == 0).all()
