# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.models.check_hf`` / ``from_hf`` against checkpoints ``transformers`` saves, the registry of the model types
they build, and the SFT collate's padding and mesh mapper."""

from __future__ import annotations

import importlib
import json
import re
import shutil

import numpy as np
import pytest

import ttnn
import ttml
from ttml.datasets.hf_dataloader import sft_collate_fn
from ttml.models import (
    HfArchitecture,
    HfLora,
    check_hf,
    from_hf,
    hf_architecture,
    hf_model_types,
    register_hf_model,
)
from ttml.modules import LoraBlocks, LoraModel
from ttml.parallel import TPStrategy

transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")


def _llama(directory, tied=False):
    from test_llama_safetensors_loader import hf_llama

    return hf_llama(directory, tied)


def _qwen3(directory, tied=False):
    from test_qwen3_hf_io import hf_qwen3

    return hf_qwen3(directory, tied)


@pytest.fixture
def test_llama():
    """A model type a bring-up would register from its own module: Llama's pieces as ``test_llama``, loaded by the
    shared ``load_hf`` and with no tensor parallel. Unregistered afterwards."""
    llama = hf_architecture("llama")
    register_hf_model(
        "test_llama",
        HfArchitecture(
            # LlamaConfig.from_hf reads a Llama config.json, whose model_type this one renames.
            config=lambda hf_config, max_sequence_length, **overrides: llama.config(
                {**hf_config, "model_type": "llama"}, max_sequence_length, **overrides
            ),
            model=llama.model,
            spec=llama.spec,
        ),
    )
    yield "test_llama"
    importlib.import_module("ttml.models.from_hf")._ARCHITECTURES.pop("test_llama", None)


def _renamed(source, directory, model_type):
    """A copy of the HF checkpoint at *source* whose config.json names *model_type*."""
    shutil.copytree(source, directory)
    config = json.loads((directory / "config.json").read_text())
    (directory / "config.json").write_text(json.dumps({**config, "model_type": model_type}))
    return directory


# ── Device-free: check_hf ──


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


def test_check_hf_reads_a_qwen3(tmp_path):
    _qwen3(tmp_path, tied=True)
    spec = check_hf(tmp_path, max_sequence_length=32, lora=HfLora(("k_proj", "v_proj")))
    assert spec.model_type == "qwen3" and spec.config.head_dim == 32
    assert spec.lora_config.target_blocks[r"^blocks\.1\.self_attn\.kv_proj$"].adapted == (True, True)


def test_a_tensor_parallel_lora_gets_an_adapter_per_projection(tmp_path):
    """Under tensor parallel too a fused layer gets an adapter per projection, so any of its projections can be
    targeted alone."""
    _llama(tmp_path)
    spec = check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, lora=HfLora(("q_proj",)))
    head_rows, kv_rows = 128, 2 * 32
    assert spec.lora_config.target_blocks[r"^blocks\.0\.attention\.qkv_linear$"] == LoraBlocks(
        (head_rows, kv_rows, kv_rows), (True, False, False)
    )


@pytest.mark.parametrize(
    "model_type,error,message",
    [("deepseek_v3", NotImplementedError, "ttml.distributed_checkpointing"), ("gpt2", ValueError, "not supported")],
)
def test_unsupported_models_are_refused(tmp_path, expect_error, model_type, error, message):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    with expect_error(error, message):
        check_hf(tmp_path, max_sequence_length=64)


def test_an_unregistered_model_type_is_refused_naming_the_registered_ones(tmp_path, expect_error):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mamba"}))
    assert {"llama", "qwen3"} <= set(hf_model_types())
    with expect_error(ValueError, re.escape(f"from_hf builds {hf_model_types()} (ttml.models.register_hf_model")):
        check_hf(tmp_path, max_sequence_length=64)


def test_a_model_type_is_registered_once(expect_error):
    with expect_error(ValueError, "'llama' is already registered"):
        register_hf_model("llama", hf_architecture("llama"))
    with expect_error(TypeError, "takes an HfArchitecture"):
        register_hf_model("mamba", object())
    with expect_error(ValueError, "no model_type 'mamba' is registered"):
        hf_architecture("mamba")


def test_a_registered_model_type_is_checked_like_a_built_in_one(tmp_path, test_llama, expect_error):
    _llama(tmp_path / "llama")
    directory = _renamed(tmp_path / "llama", tmp_path / test_llama, test_llama)
    spec = check_hf(directory, max_sequence_length=64, lora=HfLora(("q_proj",)))
    assert spec.model_type == "test_llama" and spec.lora_config.target_modules
    with expect_error(ValueError, "the test_llama model runs on one device per data-parallel replica"):
        check_hf(directory, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=2)


def test_model_type_picks_another_registered_implementation_of_the_checkpoint(tmp_path, test_llama, expect_error):
    """A Llama checkpoint, as it is, built by ``test_llama``: what a bring-up's second implementation of Llama does."""
    _llama(tmp_path)
    spec = check_hf(tmp_path, max_sequence_length=64, model_type=test_llama, lora=HfLora(("q_proj",)))
    assert spec.model_type == "test_llama" and spec.lora_config.target_modules
    with expect_error(ValueError, "the test_llama model runs on one device per data-parallel replica"):
        check_hf(tmp_path, max_sequence_length=64, model_type=test_llama, tp_strategy=TPStrategy.TENSOR, tp_size=2)
    with expect_error(ValueError, "model_type 'mamba' is not supported"):
        check_hf(tmp_path, max_sequence_length=64, model_type="mamba")


def test_a_missing_tensor_and_an_unknown_target_are_refused(tmp_path, expect_error):
    _llama(tmp_path)
    with expect_error(ValueError, "no HF projections named"):
        check_hf(tmp_path, max_sequence_length=64, lora=HfLora(("c_attn",)))
    tensors = {}
    for path in tmp_path.glob("*.safetensors"):
        tensors.update(safetensors_numpy.load_file(str(path)))
        path.unlink()
    del tensors["model.layers.1.mlp.up_proj.weight"]
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, "missing model.layers.1.mlp.up_proj.weight"):
        check_hf(tmp_path, max_sequence_length=64)


def test_qwen3_has_no_tensor_parallel(tmp_path, expect_error):
    _qwen3(tmp_path)
    with expect_error(ValueError, "no tensor parallel"):
        check_hf(tmp_path, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR)


def test_a_tensor_parallel_split_the_model_cannot_take_is_refused_without_a_device(tmp_path, expect_error):
    _llama(tmp_path)  # 4 attention heads, 2 key/value heads
    check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=2)
    with expect_error(ValueError, "key/value heads must be divisible by TP size"):
        check_hf(tmp_path, max_sequence_length=64, tp_strategy=TPStrategy.TENSOR, tp_size=4)


def test_a_quantized_checkpoint_is_refused_without_a_device(tmp_path, expect_error):
    _llama(tmp_path)
    tensors = {}
    for path in tmp_path.glob("*.safetensors"):
        tensors.update(safetensors_numpy.load_file(str(path)))
        path.unlink()
    name = "model.layers.0.mlp.down_proj.weight"
    tensors[name] = tensors[name].astype(np.int8)  # the shape of the float weight, as some quantizations keep it
    safetensors_numpy.save_file(tensors, str(tmp_path / "model.safetensors"))
    with expect_error(RuntimeError, f"{name}: stored as I8"):
        check_hf(tmp_path, max_sequence_length=64)

    config = json.loads((tmp_path / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "fp8"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with expect_error(ValueError, r"quantized checkpoints \(fp8\) are not supported"):
        check_hf(tmp_path, max_sequence_length=64)


@pytest.mark.parametrize(
    "settings,message",
    [({"rank": 0}, "rank must be positive"), ({"alpha": 0}, "alpha must be positive"), ({"dropout": 1.0}, "dropout")],
)
def test_hf_lora_refuses_settings_no_adapter_has(expect_error, settings, message):
    with expect_error(ValueError, message):
        HfLora(("q_proj",), **settings)


def test_the_collate_options_are_keyword_only(expect_error):
    with expect_error(TypeError, "positional"):
        sft_collate_fn([{"input_ids": [1, 2], "labels": [2, 3]}], 32, 0, None)


# ── Device ──


@pytest.mark.requires_device
def test_from_hf_builds_a_llama_with_lora_that_starts_as_the_base(tmp_path):
    from test_llama_safetensors_loader import ttml_logits

    from ttml.models.llama import Llama

    ids, _ = _llama(tmp_path)
    built = from_hf(tmp_path, max_sequence_length=64, lora=HfLora(("q_proj", "v_proj"), rank=4, alpha=8))
    assert isinstance(built.model, LoraModel) and isinstance(built.base, Llama)
    assert set(built.hf_spec.ttml_names) == {n for n in built.base.parameters() if not n.endswith(("lora_A", "lora_B"))}
    trainable = [n for n, t in built.model.parameters().items() if t.get_requires_grad()]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    plain = from_hf(tmp_path, max_sequence_length=64)
    built.model.eval()
    plain.model.eval()
    # lora_B starts at zero, so the adapted model computes the base model's logits.
    np.testing.assert_array_equal(ttml_logits(built.model.model, ids), ttml_logits(plain.model, ids))


@pytest.mark.requires_device
def test_from_hf_builds_a_registered_model_type_with_the_shared_loader(tmp_path, test_llama):
    """The same checkpoint as Llama and as ``test_llama``, which ``load_hf`` loads through the table alone, gives the
    same logits."""
    from test_llama_safetensors_loader import ttml_logits

    ids, _ = _llama(tmp_path / "llama")
    directory = _renamed(tmp_path / "llama", tmp_path / test_llama, test_llama)
    built = from_hf(directory, max_sequence_length=64, lora=HfLora(("q_proj", "v_proj")))
    assert built.spec.model_type == "test_llama" and built.loaded.left_at_init == ()
    assert set(built.hf_spec.ttml_names) == {n for n in built.base.parameters() if not n.endswith(("lora_A", "lora_B"))}
    llama = from_hf(tmp_path / "llama", max_sequence_length=64)
    built.model.eval()
    llama.model.eval()
    np.testing.assert_array_equal(ttml_logits(built.model.model, ids), ttml_logits(llama.model, ids))
    # The Llama checkpoint itself, built by test_llama.
    picked = from_hf(tmp_path / "llama", max_sequence_length=64, model_type=test_llama)
    assert picked.spec.model_type == "test_llama"
    picked.model.eval()
    np.testing.assert_array_equal(ttml_logits(picked.model, ids), ttml_logits(llama.model, ids))


@pytest.mark.requires_device
def test_from_hf_builds_a_qwen3(tmp_path):
    from ttml.models.qwen3 import Qwen3

    _qwen3(tmp_path, tied=True)
    built = from_hf(tmp_path, max_sequence_length=32, lora=HfLora(("k_proj", "v_proj")))
    assert isinstance(built.base, Qwen3) and built.loaded.left_at_init == ()


@pytest.mark.requires_device
def test_a_load_that_leaves_a_parameter_at_its_initial_value_is_refused(tmp_path, monkeypatch, expect_error):
    """Qwen3's loader leaves a parameter its table doesn't map at its initial value (a LoRA adapter, say). The base
    model from_hf loads has none, so one left at init is a weight the checkpoint lacks, and would train from noise."""
    from dataclasses import replace

    import ttml.models.qwen3.hf_format as qwen3_hf_format

    _qwen3(tmp_path, tied=True)
    full = qwen3_hf_format._build_hf_spec

    def short_one(config, parameter_names=None, root=None):
        spec = full(config, parameter_names, root=root)
        return replace(spec, rules=spec.rules[1:])

    monkeypatch.setattr(qwen3_hf_format, "_build_hf_spec", short_one)
    with expect_error(RuntimeError, "has no tensor for 1 parameters of the model"):
        from_hf(tmp_path, max_sequence_length=32)


@pytest.mark.requires_device
def test_a_short_batch_is_padded_with_masked_rows():
    examples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, 3, 4, 5]} for _ in range(3)]
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=0, batch_size=4)
    mask = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)
    assert batch.input_ids.to_numpy(ttnn.DataType.UINT32).shape == (4, 1, 1, 4)
    assert not mask[3].any(), "the padding row takes no loss"
    # The normalised mask is bf16, so its sum is 4 * 4 to bf16 precision.
    assert mask.sum() == pytest.approx(4 * 4, rel=1e-2), "mean(loss * mask) is the mean over the real tokens"


@pytest.mark.requires_device
def test_pad_to_gives_every_batch_one_tile_aligned_length(expect_error):
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    batch = sft_collate_fn(examples, max_seq_len=64, pad_token_id=0, pad_to=64)
    assert batch.input_ids.to_numpy(ttnn.DataType.UINT32).shape == (1, 1, 1, 64)
    assert batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32)[0, 0, 3:].sum() == 0, "the padding takes no loss"
    with expect_error(ValueError, "shorter than"):
        sft_collate_fn([{"input_ids": list(range(40)), "labels": list(range(40))}], 64, 0, pad_to=32)
    with expect_error(ValueError, "longer than max_seq_len"):
        sft_collate_fn(examples, 32, 0, pad_to=64)


@pytest.mark.requires_device
@pytest.mark.usefixtures("tp_mesh")
def test_the_mapper_splits_the_batch_over_the_mesh():
    """Any data axis: the [1, 2] fixture's second axis stands in for a data-parallel one."""
    examples = [{"input_ids": [i, i + 1, i + 2], "labels": [i + 1, i + 2, i + 3]} for i in range(4)]
    mapper = ttml.mesh().axis_mapper("tp", tdim=0)
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=0, mapper=mapper)
    shards = ttnn.get_device_tensors(batch.input_ids.get_value())
    assert [tuple(s.shape) for s in shards] == [(2, 1, 1, 3), (2, 1, 1, 3)]
    assert ttnn.to_torch(shards[1]).flatten().tolist()[:3] == [2, 3, 4], "device 1 holds the second half"
