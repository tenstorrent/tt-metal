# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training presets (``ttml.jobs.presets``): registering them, laying a job over one, and the checks that keep a
job within what the preset was run at, all with no device. tests/e2e/test_training_presets.py runs the built-in ones
at their limits."""

from __future__ import annotations

import copy
import importlib
import json
import sys
import uuid

import pytest
import yaml

from ttml.jobs import (
    apply_preset,
    find_presets,
    get_preset,
    get_trainable_model,
    load_plugins,
    presets,
    read_config,
    register_preset,
    register_trainable_model,
    registered_components,
    trainable_models,
)
from ttml.jobs.config import read_device
from ttml.jobs.device import plan_mesh
from ttml.jobs.presets import builtin_models_dir, builtin_presets_dir

PRESET = {
    "preset": {
        "name": "test/two-devices-lora",
        "model": "org/model",
        "method": "lora",
    },
    "device": {"type": "P150", "mesh_shape": [1, 2], "enable_ddp": True},
    "limits": {
        "general": {"max_sequence_length": 256},
        "model": {"lora": {"max_rank": 8, "target_modules": ["q_proj", "v_proj"]}},
    },
    "components": {
        "model": {"runner_type": "memory_efficient"},
        "optimizer": {"master_dtype": "float32"},
    },
}


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)


@pytest.fixture
def registry():
    """The registered trainable models and presets as the test found them, afterwards."""
    module = importlib.import_module("ttml.jobs.presets")
    module._load_builtins()
    saved_models = dict(module._MODELS)
    saved_models_loaded = module._builtin_models_loaded
    saved_presets = dict(module._PRESETS)
    saved_loaded = module._builtins_loaded
    register_trainable_model({"id": "org/model"})
    yield module
    module._MODELS.clear()
    module._MODELS.update(saved_models)
    module._builtin_models_loaded = saved_models_loaded
    module._PRESETS.clear()
    module._PRESETS.update(saved_presets)
    module._builtins_loaded = saved_loaded


def _job(model="org/model", lora=True, length=128, **training) -> dict:
    sft = {"data": {"provider": "sst2"}}
    if lora:
        sft["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj"]}
    keys = {"model_source": model, "batch_size": 8, "max_steps": 2, "optimizer": {"type": "AdamW", "lr": 1e-4}}
    return {
        "training_config": {**keys, "sft_config": sft, **training},
        "transformer_config": {"max_sequence_length": length},
    }


def test_the_built_in_presets_are_valid_configs_at_their_limits(expect_error):
    model_ids = {m.id for m in trainable_models()}
    assert "meta-llama/Llama-3.1-8B-Instruct" in model_ids
    assert "meta-llama/Llama-3.1-8B-Instruct" in registered_components()["trainable_models"]
    names = {preset.name for preset in presets()}
    llama_8b = {
        f"llama-3.1-8b-instruct/sft-{name}-1k" for name in ("p150-lora", "p300-lora", "p300x2-lora", "p300x2-full")
    }
    assert llama_8b <= names
    from ttml.jobs.presets import builtin_presets_dir

    builtin_root = str(builtin_presets_dir())
    for preset in (p for p in presets() if p.source.startswith(builtin_root)):
        length = preset.limits.max_sequence_length
        mesh = plan_mesh(read_device({"training_config": {}, "device_config": dict(preset.device_config)}))
        optimizer = {k: v for k, v in {"type": "AdamW", "lr": 1e-4}.items() if k not in preset.optimizer_config}
        job = _job(
            preset.model_id,
            lora=preset.method == "lora",
            length=length,
            batch_size=mesh.dp_size,
            optimizer=optimizer,
        )
        settings = read_config(apply_preset(preset, job))
        assert list(settings.device.mesh_shape) == list(preset.device_config["mesh_shape"]), preset.name
        assert settings.model.provider == "hf", preset.name
        assert settings.model.runner_type == preset.runner_type, preset.name
        assert settings.optimizer["type"] == "AdamW", preset.name
        assert settings.loss is not None and settings.loss.type == "cross_entropy", preset.name
        if preset.method == "lora":
            assert preset.allowed_lora_targets == (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ), preset.name
        plan_mesh(settings.device).check_batch(settings.data.batch_size, "training_config.batch_size")
        too_long = _job(
            preset.model_id,
            lora=preset.method == "lora",
            length=length + 32,
            batch_size=mesh.dp_size,
            optimizer=optimizer,
        )
        with expect_error(ValueError, "max_sequence_length"):
            apply_preset(preset, too_long)


def test_a_job_is_laid_over_the_preset_without_mutating_inputs(registry, expect_error):
    preset = register_preset(PRESET)
    assert get_preset(preset.name) is preset and preset.device_type == "p150"
    assert find_presets("org/model", "P150", "lora") == [preset] and not find_presets("org/model", "p150", "full")

    # Registered preset mappings are deeply immutable (including inside tuples) so callers cannot poison _PRESETS,
    # and _thaw / apply_preset safely handle frozen MappingProxyType values inside lists or job dicts.
    from ttml.jobs.presets import _thaw

    with expect_error(TypeError, "does not support item assignment"):
        preset.device["mesh_shape"] = [1, 1]  # type: ignore[index]
    with expect_error(TypeError, "does not support item assignment"):
        preset.components["model"] = {}  # type: ignore[index]
    from pydantic import ValidationError

    with expect_error(ValidationError, "frozen"):
        preset.limits.general.max_sequence_length = 999999  # type: ignore[misc]
    with expect_error(ValidationError, "frozen"):
        preset.limits.model.lora.max_rank = 999  # type: ignore[misc,union-attr]
    assert isinstance(preset.limits.model.lora.target_modules, tuple)
    assert preset.max_lora_rank == 8 and preset.model_type is None

    tuple_preset = register_preset(
        {
            **PRESET,
            "preset": {**PRESET["preset"], "name": "test/tuple-frozen"},
            "components": {"model": {"provider": "p", "options": {"items": ({"k": "v"},)}}},
        }
    )
    with expect_error(TypeError, "does not support item assignment"):
        tuple_preset.model_options["items"][0]["k"] = "mutated"  # type: ignore[index]
    assert _thaw({"items": [tuple_preset.model_options]}) == {"items": [{"items": [{"k": "v"}]}]}
    job_with_frozen = _job()
    job_with_frozen["training_config"]["sft_config"]["data"]["options"] = tuple_preset.model_options
    assert apply_preset(preset.name, job_with_frozen)["training_config"]["sft_config"]["data"]["options"] == {
        "items": [{"k": "v"}]
    }

    job = _job()
    before = copy.deepcopy(job)
    config = apply_preset(preset.name, job)
    assert job == before, "apply_preset must not mutate caller's job dict"
    settings = read_config(config)
    assert list(settings.device.mesh_shape) == [1, 2] and settings.device.enable_ddp
    assert settings.model.runner_type == "memory_efficient" and settings.precision == {"master_dtype": "float32"}
    assert settings.loss is not None and settings.loss.type == "cross_entropy"
    assert settings.data.batch_size == 8 and settings.model.lora.rank == 4, "the job's own"


@pytest.mark.parametrize(
    "job,message",
    [
        (
            {**_job(), "device_config": {"mesh_shape": [1, 1]}},
            r"sets device_config; the job may not set \['mesh_shape'\]",
        ),
        (
            {**_job(), "transformer_config": {"max_sequence_length": 128, "runner_type": "default"}},
            r"sets transformer_config \['runner_type'\]: the job may not",
        ),
        (
            _job(precision={"master_dtype": "bfloat16"}),
            r"sets training_config.precision \['master_dtype'\]: the job may not",
        ),
        (_job(model="other/model"), r"trains 'org/model', not 'other/model'"),
        (_job(lora=False), "is for lora training, and the job's is full"),
        (
            _job(length=512),
            "transformer_config.max_sequence_length 512 is past the preset 'test/two-devices-lora''s 256",
        ),
        (
            {
                **_job(),
                "training_config": {
                    **_job()["training_config"],
                    "sft_config": {
                        "data": {"provider": "sst2"},
                        "lora": {"r": 16, "alpha": 32, "target_modules": ["q_proj"]},
                    },
                },
            },
            r"lora\.r 16 is past the preset 'test/two-devices-lora''s limits\.model\.lora\.max_rank \(8\)",
        ),
        (
            {
                **_job(),
                "training_config": {
                    **_job()["training_config"],
                    "sft_config": {
                        "data": {"provider": "sst2"},
                        "lora": {"r": 4, "alpha": 8, "target_modules": ["q_proj", "k_proj"]},
                    },
                },
            },
            r"lora\.target_modules \['k_proj'\] are not in the preset 'test/two-devices-lora''s limits\.model\.lora\.target_modules",
        ),
    ],
    ids=["mesh", "runner", "precision", "model", "method", "sequence length", "lora rank", "lora target"],
)
def test_a_job_the_preset_was_not_run_at_is_refused(registry, job, message, expect_error):
    register_preset(PRESET)
    with expect_error(ValueError, message):
        apply_preset("test/two-devices-lora", job)


def test_a_local_directory_is_covered_by_the_values_of_its_config(registry, tmp_path, monkeypatch, expect_error):
    """A copy or a fine-tune of a covered model, in a local directory: its config.json has the values the trainable
    model's hf_config lists, which its presets' limits depend on. A hub id is covered by its name only: nothing is
    downloaded."""
    register_trainable_model(
        {
            "model": {
                "id": "org/hf-model",
                "hf_config": {
                    "model_type": "llama",
                    "hidden_size": 64,
                    "tie_word_embeddings": False,
                    "quantization_config": {"load_in_4bit": False},
                    "flags": [True, 0],
                },
            }
        }
    )
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    preset["preset"]["model"] = "org/hf-model"
    name = register_preset(preset).name

    def local(directory, raw_text: str | None = None, **config):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
        if raw_text is not None:
            (tmp_path / directory / "config.json").write_text(raw_text, encoding="utf-8")
        elif config:
            (tmp_path / directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(tmp_path / directory)

    copy_dir = local(
        "copy",
        model_type="llama",
        hidden_size=64,
        tie_word_embeddings=False,
        quantization_config={"load_in_4bit": False},
        flags=[True, 0],
        vocab_size=100,
    )
    assert read_config(apply_preset(name, _job(copy_dir))).model.name == copy_dir
    assert find_presets(copy_dir, "p150", "lora") == [get_preset(name)] and get_preset(name).covers("org/hf-model")

    # Tilde-expanded local path resolves through Path.expanduser().
    monkeypatch.setenv("HOME", str(tmp_path))
    assert get_preset(name).covers("~/copy")

    # Nested dict and list bool-vs-int mismatches are strictly rejected.
    nested_int_dict = local(
        "nested_dict",
        model_type="llama",
        hidden_size=64,
        tie_word_embeddings=False,
        quantization_config={"load_in_4bit": 0},
        flags=[True, 0],
    )
    assert not get_preset(name).covers(nested_int_dict)
    nested_int_list = local(
        "nested_list",
        model_type="llama",
        hidden_size=64,
        tie_word_embeddings=False,
        quantization_config={"load_in_4bit": False},
        flags=[1, False],
    )
    assert not get_preset(name).covers(nested_int_list)

    refused = r"trains 'org/hf-model' or a local directory whose config\.json has its hf_config, not '.*{}'{}$"
    wider = local("wider", model_type="llama", hidden_size=128)
    wrong = ": its config.json has hidden_size 128, not 64; no tie_word_embeddings; no quantization_config; no flags"
    with expect_error(ValueError, refused.format("wider", wrong)):
        apply_preset(name, _job(wider))
    with expect_error(ValueError, refused.format("empty", ": it has no config.json")):
        apply_preset(name, _job(local("empty")))
    with expect_error(ValueError, "its config.json can't be read"):
        apply_preset(name, _job(local("corrupt", raw_text="{bad json")))
    with expect_error(ValueError, refused.format("org/copy", "")):
        apply_preset(name, _job("org/copy"))
    builtin_models = [m for m in trainable_models() if m.source.startswith(str(builtin_models_dir()))]
    assert builtin_models and all(m.hf_config for m in builtin_models), "every built-in trainable model has hf_config"
    builtin = [p for p in presets() if p.source.startswith(str(builtin_presets_dir()))]
    assert builtin and all(p.hf_config for p in builtin), "every built-in preset covers local copies of its model"


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda p: p.pop("limits"), "needs a limits block"),
        (
            lambda p: p["limits"]["general"].pop("max_sequence_length"),
            "limits.general.max_sequence_length: Field required",
        ),
        (lambda p: p["limits"]["general"].update(max_tokens_per_device=1024), "max_tokens_per_device: Extra inputs"),
        (lambda p: p["limits"]["model"].update(lora={}), "must set 'max_rank' and/or 'target_modules'"),
        (lambda p: p["preset"].update(method="full"), "limits.model.lora is only valid for method 'lora'"),
        (lambda p: p["device"].pop("type"), "device.type must be a non-empty string"),
        (lambda p: p["device"].update(type="  "), "device.type must be a non-empty string"),
        (lambda p: p["preset"].update(method="qlora"), "preset.method: Input should be 'lora' or 'full'"),
        (
            lambda p: p["preset"].update(model="org/unregistered-model"),
            "no trainable model named 'org/unregistered-model'",
        ),
        (lambda p: p["preset"].update(hf_config={"a": 1}), "preset.hf_config: Extra inputs are not permitted"),
        (lambda p: p.update(data={"provider": "sst2"}), r"\['data'\] are the job's"),
        (lambda p: p.update(training_config={"batch_size": 8}), r"\['training_config'\] are the job's"),
        (lambda p: p.update(precision={"master_dtype": "float32"}), r"\['precision'\] are the job's"),
        (
            lambda p: p["components"]["optimizer"].update(master_dtype="float16"),
            "master_dtype|precision|float16",
        ),
        (
            lambda p: p["components"]["model"].update(reduce_dtype="float16"),
            "reduce_dtype|precision|float16",
        ),
        (
            lambda p: p["components"]["model"].update(embedding_placement="vocab_parallel"),
            "requires device.enable_tp: true",
        ),
        (
            lambda p: p["components"].update(data={"provider": "sst2"}),
            r"of components, an sft preset sets \['model', 'optimizer', 'loss'\] only; \['data'\] are unsupported",
        ),
        (
            lambda p: p["components"]["model"].update(revision="main"),
            r"of components.model, a preset sets .* only; \['revision'\] are the job's",
        ),
        (
            lambda p: p["components"]["model"].update(provider="  "),
            "components.model.provider must be a non-empty string",
        ),
        (
            lambda p: p["components"].update(loss={"type": "my_loss", "extra": 1}),
            r"of components.loss, a preset sets \['type', 'options'\] only; \['extra'\] are the job's",
        ),
        (
            lambda p: p["components"].update(loss={"type": "  "}),
            "components.loss.type must be a non-empty string",
        ),
        (
            lambda p: p["components"].update(loss={"options": {"a": 1}}),
            "components.loss.type must be a non-empty string",
        ),
        (
            lambda p: p["components"].update(loss={"type": "my_loss", "options": {"a": float("nan")}}),
            "must not contain non-finite float",
        ),
        (
            lambda p: p["components"].update(optimizer="AdamW"),
            "components.optimizer must be a non-empty mapping",
        ),
        (
            lambda p: p["components"].update(optimizer={"options": {"kahan_summation": True}}),
            "components.optimizer.options requires components.optimizer.type",
        ),
        (
            lambda p: p["components"].update(optimizer={"type": "AdamW", "lr": 1e-4}),
            r"of components.optimizer, a preset sets \['type', 'master_dtype', 'options'\] only; \['lr'\] are the job's",
        ),
        (
            lambda p: p["components"].update(optimizer={"type": "AdamW", "options": {"type": "SGD"}}),
            r"components.optimizer.options may not contain \['type'\]",
        ),
        (
            lambda p: p["components"].update(optimizer={"type": "AdamW", "options": {"lr": float("inf")}}),
            "must not contain non-finite float",
        ),
        (
            lambda p: p["preset"].update(strategy="grpo"),
            "preset.strategy 'grpo': supported preset strategies are",
        ),
    ],
    ids=[
        "no limits",
        "no max_sequence_length",
        "removed max_tokens_per_device",
        "empty lora limits",
        "lora limits on full method",
        "missing device.type",
        "blank device.type",
        "method",
        "unregistered model",
        "hf_config on preset",
        "a job's block",
        "legacy training_config block",
        "top-level precision block",
        "invalid master_dtype",
        "invalid reduce_dtype",
        "embedding_placement without tp",
        "unsupported component",
        "model revision",
        "blank provider",
        "loss extra key",
        "blank loss type",
        "missing loss type",
        "nan loss options",
        "non-mapping optimizer",
        "optimizer options without type",
        "optimizer extra key",
        "optimizer options duplicate type",
        "inf optimizer option",
        "unknown strategy",
    ],
)
def test_a_preset_that_sets_more_or_less_than_a_preset_does_is_refused(registry, change, message, expect_error):
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    change(preset)
    with expect_error(ValueError, message):
        register_preset(preset)


def test_a_preset_can_pin_model_provider_options_and_embedding_placement(registry, expect_error):
    """A model package's preset can route default jobs to its registered ModelProvider and pin embedding_placement
    and reduce_dtype under components.model, preserving job-level model fields like revision and refusing clashes."""
    preset_dict = yaml.safe_load(yaml.safe_dump(PRESET))
    preset_dict["preset"]["name"] = "test/plugin-provider-lora"
    preset_dict["device"] = {"type": "p150", "mesh_shape": [1, 2], "enable_tp": True}
    preset_dict["components"] = {
        "model": {
            "provider": "my_bringup_provider",
            "options": {"variant": "fast"},
            "runner_type": "memory_efficient",
            "embedding_placement": "vocab_parallel",
            "reduce_dtype": "float32",
        },
        "optimizer": {"master_dtype": "float32"},
    }
    preset = register_preset(preset_dict)
    assert preset.model_provider == "my_bringup_provider"
    assert preset.model_options == {"variant": "fast"}
    assert preset.embedding_placement == "vocab_parallel"
    assert preset.reduce_dtype == "float32"
    assert preset.master_dtype == "float32"
    assert dict(preset.precision) == {"reduce_dtype": "float32", "master_dtype": "float32"}
    with expect_error(TypeError, "does not support item assignment"):
        preset.model_options["variant"] = "mutated"  # type: ignore[index]

    settings = read_config(apply_preset(preset, _job()))
    assert settings.model.provider == "my_bringup_provider"
    assert settings.model.options == {"variant": "fast"}
    assert settings.model.embedding_placement == "vocab_parallel"
    assert settings.precision == {"reduce_dtype": "float32", "master_dtype": "float32"}

    job_with_rev = _job()
    job_with_rev["training_config"]["sft_config"]["model"] = {"revision": "v1", "provider": None, "options": {}}
    settings_rev = read_config(apply_preset(preset, job_with_rev))
    assert settings_rev.model.revision == "v1"
    assert settings_rev.model.provider == "my_bringup_provider"
    assert settings_rev.model.options == {"variant": "fast"}

    job_clash_provider = _job()
    job_clash_provider["training_config"]["sft_config"]["model"] = {"provider": "hf"}
    with expect_error(ValueError, r"sets training_config.sft_config.model \['provider'\]: the job may not"):
        apply_preset(preset, job_clash_provider)

    job_clash_opts = _job()
    job_clash_opts["training_config"]["sft_config"]["model"] = {"options": {"variant": "other"}}
    with expect_error(ValueError, r"sets training_config.sft_config.model \['options'\]: the job may not"):
        apply_preset(preset, job_clash_opts)

    job_clash_prec = _job(precision={"master_dtype": "bfloat16"})
    with expect_error(ValueError, r"sets training_config.precision \['master_dtype'\]: the job may not"):
        apply_preset(preset, job_clash_prec)

    job_clash_reduce = _job(precision={"reduce_dtype": "bfloat16"})
    with expect_error(ValueError, r"sets training_config.precision \['reduce_dtype'\]: the job may not"):
        apply_preset(preset, job_clash_reduce)


def test_a_preset_can_pin_optimizer_and_loss(registry, expect_error):
    """A preset can pin components.optimizer (type, master_dtype, options — key-merged so the job still sets lr) and
    components.loss (type and optional options), refusing explicit clashes on pinned keys."""
    preset_dict = yaml.safe_load(yaml.safe_dump(PRESET))
    preset_dict["preset"]["name"] = "test/custom-opt-loss-lora"
    preset_dict["components"] = {
        "model": {"provider": "my_provider", "runner_type": "memory_efficient", "reduce_dtype": "float32"},
        "optimizer": {"type": "MyCustomOpt", "master_dtype": "float32", "options": {"kahan_summation": True}},
        "loss": {"type": "my_custom_loss", "options": {"scale": 2.0}},
    }
    preset = register_preset(preset_dict)
    assert preset.strategy == "sft"
    assert preset.optimizer_type == "MyCustomOpt"
    assert preset.master_dtype == "float32"
    assert dict(preset.optimizer_options) == {"kahan_summation": True}
    assert dict(preset.optimizer_config) == {"type": "MyCustomOpt", "kahan_summation": True}
    assert preset.loss_type == "my_custom_loss"
    assert dict(preset.loss_options) == {"scale": 2.0}
    assert find_presets("org/model", "p150", "lora", strategy="sft") == [preset]
    assert find_presets("org/model", "p150", "lora", strategy="other") == []

    with expect_error(TypeError, "does not support item assignment"):
        preset.optimizer_component["type"] = "AdamW"  # type: ignore[index]
    with expect_error(TypeError, "does not support item assignment"):
        preset.loss_options["scale"] = 1.0  # type: ignore[index]

    # Job omits optimizer.type and loss; both merge cleanly from the preset while preserving job lr.
    job = _job(optimizer={"lr": 2.5e-4, "weight_decay": 0.01})
    settings = read_config(apply_preset(preset, job))
    assert settings.optimizer == {"type": "MyCustomOpt", "kahan_summation": True, "lr": 2.5e-4, "weight_decay": 0.01}
    assert settings.precision == {"reduce_dtype": "float32", "master_dtype": "float32"}
    assert settings.loss is not None
    assert settings.loss.type == "my_custom_loss" and settings.loss.options == {"scale": 2.0}
    assert settings.model.provider == "my_provider"

    # Explicit None / empty options in job are treated as unset, matching sft_config.model.
    job_unset = _job(optimizer={"type": None, "lr": 1e-4})
    job_unset["training_config"]["sft_config"]["loss"] = {"type": None, "options": {}}
    settings_unset = read_config(apply_preset(preset, job_unset))
    assert settings_unset.optimizer["type"] == "MyCustomOpt"
    assert settings_unset.loss is not None and settings_unset.loss.options == {"scale": 2.0}

    # Explicit clashes on pinned optimizer or loss keys are refused.
    with expect_error(ValueError, r"sets training_config.optimizer \['type'\]: the job may not"):
        apply_preset(preset, _job(optimizer={"type": "AdamW", "lr": 1e-4}))
    with expect_error(ValueError, r"sets training_config.optimizer \['kahan_summation'\]: the job may not"):
        apply_preset(preset, _job(optimizer={"lr": 1e-4, "kahan_summation": False}))

    job_clash_loss = _job(optimizer={"lr": 1e-4})
    job_clash_loss["training_config"]["sft_config"]["loss"] = {"type": "cross_entropy"}
    with expect_error(ValueError, r"sets training_config.sft_config.loss \['type'\]: the job may not"):
        apply_preset(preset, job_clash_loss)

    job_clash_loss_opts = _job(optimizer={"lr": 1e-4})
    job_clash_loss_opts["training_config"]["sft_config"]["loss"] = {"options": {"scale": 1.0}}
    with expect_error(ValueError, r"sets training_config.sft_config.loss \['options'\]: the job may not"):
        apply_preset(preset, job_clash_loss_opts)

    # When preset pins only model.reduce_dtype (without master_dtype), job may still set master_dtype cleanly.
    reduce_only = yaml.safe_load(yaml.safe_dump(PRESET))
    reduce_only["preset"]["name"] = "test/reduce-only"
    reduce_only["components"] = {"model": {"reduce_dtype": "float32"}, "loss": {"type": "my_custom_loss"}}
    p_reduce = register_preset(reduce_only)
    job_prec_and_loss = _job(precision={"master_dtype": "float32"})
    job_prec_and_loss["training_config"]["sft_config"]["loss"] = {"options": {"margin": 0.5}}
    s_reduce = read_config(apply_preset(p_reduce, job_prec_and_loss))
    assert s_reduce.precision == {"reduce_dtype": "float32", "master_dtype": "float32"}
    assert (
        s_reduce.loss is not None
        and s_reduce.loss.type == "my_custom_loss"
        and s_reduce.loss.options == {"margin": 0.5}
    )

    # Job omitting optimizer entirely inherits a complete preset-pinned optimizer; non-mapping job optimizer / loss
    # and non-finite model.options are refused; strategy mismatch (missing/non-mapping sft_config or foreign strategy)
    # is refused before merging.
    full_opt_preset = yaml.safe_load(yaml.safe_dump(PRESET))
    full_opt_preset["preset"].update(name="test/full-opt-full", method="full")
    full_opt_preset["limits"].pop("model", None)
    full_opt_preset["components"]["optimizer"] = {"type": "AdamW", "options": {"lr": 1e-4}}
    p_full_opt = register_preset(full_opt_preset)
    job_no_opt = _job(lora=False)
    del job_no_opt["training_config"]["optimizer"]
    assert read_config(apply_preset(p_full_opt, job_no_opt)).optimizer == {"type": "AdamW", "lr": 1e-4}

    with expect_error(ValueError, "training_config.optimizer must be a mapping"):
        apply_preset(preset, _job(optimizer="bad"))
    bad_loss_job = _job(optimizer={"lr": 1e-4})
    bad_loss_job["training_config"]["sft_config"]["loss"] = "bad"
    with expect_error(ValueError, "training_config.sft_config.loss must be a mapping"):
        apply_preset(preset, bad_loss_job)

    bad_model_opts = yaml.safe_load(yaml.safe_dump(PRESET))
    bad_model_opts["preset"]["name"] = "test/nan-model-opts"
    bad_model_opts["components"]["model"] = {"options": {"x": float("nan")}}
    with expect_error(ValueError, "must not contain non-finite float"):
        register_preset(bad_model_opts)

    for bad_strategy_job in (
        {"training_config": {"model_source": "org/model", "batch_size": 2, "max_steps": 1}},
        {"training_config": {"model_source": "org/model", "sft_config": "bad"}},
    ):
        with expect_error(ValueError, "is for strategy 'sft'.*training_config.sft_config"):
            apply_preset(p_full_opt, bad_strategy_job)

    # Foreign registered strategy block on a job is refused even if sft_config is absent or present.
    strategies_mod = importlib.import_module("ttml.jobs.strategies")

    class _ForeignStrategy:
        name = "foreign_test"
        config_key = "foreign_config"

        def read_config(self, cfg):
            return cfg

        def resume_identity(self, cfg):
            return {}

        def prepare(self, cfg, *, dataset=None):
            return None

        def build_trainer(self, prepared, built, callbacks):
            return None

    saved_strats = dict(strategies_mod._STRATEGIES)
    saved_by_key = dict(strategies_mod._BY_CONFIG_KEY)
    try:
        strategies_mod.register_strategy(_ForeignStrategy())
        foreign_job = {
            "training_config": {"model_source": "org/model", "foreign_config": {"x": 1}},
            "transformer_config": {"max_sequence_length": 64},
        }
        with expect_error(ValueError, r"is for strategy 'sft'.*foreign_config"):
            apply_preset(p_full_opt, foreign_job)
    finally:
        strategies_mod._STRATEGIES.clear()
        strategies_mod._STRATEGIES.update(saved_strats)
        strategies_mod._BY_CONFIG_KEY.clear()
        strategies_mod._BY_CONFIG_KEY.update(saved_by_key)


def test_a_name_is_registered_once_malformed_yaml_and_atomic_builtin_load(
    registry, tmp_path, monkeypatch, expect_error
):
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(PRESET))
    assert register_preset(path).source == str(path)
    with expect_error(ValueError, "a preset named 'test/two-devices-lora' is already registered"):
        register_preset(PRESET)
    with expect_error(ValueError, "no preset named 'nope'; registered: .*test/two-devices-lora"):
        get_preset("nope")

    # Malformed YAML reports the file path as ValueError.
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("preset: [unterminated\n", encoding="utf-8")
    with expect_error(ValueError, r"broken\.yaml: invalid YAML"):
        register_preset(bad_yaml)

    # Whitespace around header name / model / device_type is normalized symmetrically with _not_covered.
    sp_model = register_trainable_model({"id": "  org/spaced  "})
    assert sp_model.id == "org/spaced" and get_trainable_model("org/spaced") is sp_model
    with expect_error(ValueError, "a trainable model named 'org/spaced' is already registered"):
        register_trainable_model({"id": "org/spaced"})
    with expect_error(ValueError, "model.hf_config: Dictionary should have at least 1 item"):
        register_trainable_model({"id": "org/empty-hf", "hf_config": {}})
    with expect_error(ValueError, "must not contain non-finite float"):
        register_trainable_model({"id": "org/nan-hf", "hf_config": {"a": float("nan")}})
    spaced = yaml.safe_load(yaml.safe_dump(PRESET))
    spaced["preset"].update(name="  test/spaced  ", model="  org/spaced  ")
    spaced["device"]["type"] = "  P300  "
    sp_preset = register_preset(spaced)
    assert sp_preset.name == "test/spaced" and sp_preset.model_id == "org/spaced" and sp_preset.device_type == "p300"
    assert sp_preset.covers("org/spaced") and find_presets("org/spaced", " P300 ", "lora") == [sp_preset]

    # _load_builtins stages all files before mutating _PRESETS so a failure in file 2 never poisons retries.
    broken_dir = tmp_path / "builtins"
    broken_dir.mkdir()
    ok_preset = yaml.safe_load(yaml.safe_dump(PRESET))
    ok_preset["preset"]["name"] = "test/staged-first"
    (broken_dir / "01_ok.yaml").write_text(yaml.safe_dump(ok_preset))
    (broken_dir / "02_bad.yaml").write_text("preset: [unterminated\n")
    registry._PRESETS.clear()
    registry._builtins_loaded = False
    monkeypatch.setattr(registry, "builtin_presets_dir", lambda: broken_dir)
    for _ in range(2):
        with expect_error(ValueError, r"02_bad\.yaml: invalid YAML"):
            registry._load_builtins()
    assert not registry._PRESETS and not registry._builtins_loaded


def test_a_plugin_registers_its_presets(registry, tmp_path, monkeypatch):
    (tmp_path / "presets").mkdir()
    (tmp_path / "presets" / "one.yaml").write_text(yaml.safe_dump(PRESET))
    name = f"bringup_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{name}.py").write_text(
        "from pathlib import Path\n"
        "from ttml.jobs import register_preset\n"
        "for path in sorted((Path(__file__).parent / 'presets').glob('*.yaml')):\n"
        "    register_preset(path)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        load_plugins([name])
        assert get_preset("test/two-devices-lora").source.endswith("one.yaml")
    finally:
        sys.modules.pop(name, None)
        importlib.import_module("ttml.jobs.plugins")._loaded.pop(name, None)


def test_the_command_line_lists_presets_and_rejects_bad_cli_args(tmp_path, capsys, expect_error):
    from ttml.jobs.__main__ import main

    assert main(["--list-models"]) == 0
    models_out = capsys.readouterr().out
    assert "meta-llama/Llama-3.1-8B-Instruct (" in models_out

    assert main(["--list-presets"]) == 0
    out = capsys.readouterr().out
    assert "llama-3.1-8b-instruct/sft-p150-lora-1k: sft/lora on p150, meta-llama/Llama-3.1-8B-Instruct;" in out

    assert main(["--list-models", "--list-presets"]) == 0
    both_out = capsys.readouterr().out
    assert "meta-llama/Llama-3.1-8B-Instruct (" in both_out
    assert "llama-3.1-8b-instruct/sft-p150-lora-1k: sft/lora on p150" in both_out

    with expect_error(SystemExit, "2"):
        main([])
    job_file = tmp_path / "job.yaml"
    job_file.write_text(yaml.safe_dump(_job()))
    with expect_error(ValueError, "no preset named 'nonexistent'"):
        main([str(job_file), "--preset", "nonexistent"])


def test_preset_validation_null_blocks_defaults_and_config_json_guards(registry, tmp_path, monkeypatch, expect_error):
    """Edge cases: null YAML blocks, model_config clash, strict types, allowlist guards, MPI env, and rollback."""
    register_trainable_model({"id": "org/guarded", "hf_config": {"model_type": "llama", "tie_word_embeddings": False}})
    preset = register_preset(
        {
            **PRESET,
            "preset": {
                **PRESET["preset"],
                "name": "test/guarded",
                "model": "org/guarded",
            },
        }
    )

    # Non-mapping job and invalid preset object are refused cleanly.
    with expect_error(ValueError, "must be a mapping"):
        apply_preset(preset, ["not", "a", "mapping"])  # type: ignore[arg-type]
    with expect_error(TypeError, "preset must be a Preset or str"):
        apply_preset(123, _job())  # type: ignore[arg-type]

    # Null device_config / transformer_config merge cleanly.
    base_job = _job("org/guarded", length=64, batch_size=4)
    with_nulls = {**base_job, "device_config": None, "transformer_config": None}
    merged = apply_preset(preset, with_nulls)
    assert merged["device_config"] == {"mesh_shape": [1, 2], "enable_ddp": True}
    assert "type" not in merged["device_config"]
    assert merged["transformer_config"]["runner_type"] == "memory_efficient"

    # training_config.model_config clashes with preset transformer_config.
    with_model_cfg = _job("org/guarded", length=64, batch_size=2)
    del with_model_cfg["transformer_config"]
    with_model_cfg["training_config"]["model_config"] = "m.yaml"
    with expect_error(ValueError, "training_config.model_config"):
        apply_preset(preset, with_model_cfg)

    # Non-object config.json and bool/int mismatch in hf_config.
    bad_json_dir = tmp_path / "list_cfg"
    bad_json_dir.mkdir()
    (bad_json_dir / "config.json").write_text("[1, 2]\n")
    assert not preset.covers(str(bad_json_dir))
    int_bool_dir = tmp_path / "int_bool"
    int_bool_dir.mkdir()
    (int_bool_dir / "config.json").write_text(json.dumps({"model_type": "llama", "tie_word_embeddings": 0}))
    assert not preset.covers(str(int_bool_dir))

    # Strict schema checks: bool in Limits, non-multiple-of-32 max_sequence_length, blank name, FSDP+LoRA.
    for bad_preset, pat in [
        (
            {
                **PRESET,
                "preset": {**PRESET["preset"], "name": "test/bad1"},
                "limits": {"general": {"max_sequence_length": True}},
            },
            "max_sequence_length",
        ),
        (
            {
                **PRESET,
                "preset": {**PRESET["preset"], "name": "test/bad2"},
                "limits": {"general": {"max_sequence_length": 48}},
            },
            "multiple of 32",
        ),
        (
            {**PRESET, "preset": {**PRESET["preset"], "name": "   "}},
            "preset.name",
        ),
        (
            {
                **PRESET,
                "preset": {**PRESET["preset"], "name": "test/bad_fsdp"},
                "device": {"type": "p300x2", "mesh_shape": [1, 2], "enable_fsdp": True},
            },
            "LoRA under FSDP",
        ),
    ]:
        with expect_error(ValueError, pat):
            register_preset(bad_preset)

    # Set / mixed-type / unhashable target_modules cannot bypass or crash _check_model_limits; qualified HF paths match leaf.
    for bad_targets, pat in [
        ({"lm_head"}, "must be a sequence of projection names"),
        (["q_proj", 123], "must contain non-empty strings"),
        ([{"a": 1}], "must contain non-empty strings"),
        (["model.layers.0.self_attn.k_proj"], r"lora\.target_modules \['model\.layers\.0\.self_attn\.k_proj'\]"),
    ]:
        bad_job = _job("org/guarded")
        bad_job["training_config"]["sft_config"]["lora"]["target_modules"] = bad_targets
        with expect_error(ValueError, pat):
            apply_preset(preset, bad_job)
    qual_job = _job("org/guarded")
    qual_job["training_config"]["sft_config"]["lora"]["target_modules"] = ["model.layers.0.self_attn.q_proj"]
    assert read_config(apply_preset(preset, qual_job)).model.lora.target_modules == ["model.layers.0.self_attn.q_proj"]

    # Preset with device: {type: p150} (no extra keys) still owns device_config and refuses job overrides.
    minimal_dev = register_preset(
        {
            **PRESET,
            "preset": {**PRESET["preset"], "name": "test/minimal-dev", "model": "org/guarded"},
            "device": {"type": "p150"},
        }
    )
    with expect_error(ValueError, r"sets device_config; the job may not set \['enable_fsdp'\]"):
        apply_preset(minimal_dev, {**_job("org/guarded"), "device_config": {"enable_fsdp": True}})

    # Explicit null values in components.model and components.optimizer are rejected.
    for key, comp, pat in [
        ("model", {"runner_type": None}, "components.model.runner_type must be a non-empty string"),
        ("model", {"reduce_dtype": None}, "components.model.reduce_dtype must be a non-empty string"),
        ("optimizer", {"master_dtype": None}, "components.optimizer.master_dtype must be a non-empty string"),
    ]:
        null_p = yaml.safe_load(yaml.safe_dump(PRESET))
        null_p["preset"]["name"] = f"test/null-{key}-{next(iter(comp))}"
        null_p["components"] = {key: comp}
        with expect_error(ValueError, pat):
            register_preset(null_p)

    # Empty / null training_config fails on strategy check before model coverage, and huge paths don't raise OSError.
    for empty_job in ({}, {"training_config": None}):
        with expect_error(ValueError, "is for strategy 'sft'.*training_config.sft_config"):
            apply_preset(preset, empty_job)
    assert not preset.covers("a" * 5000)

    # Presets preserve a job's custom loss when components.loss is omitted, normalize whitespace on components/targets,
    # and can be registered/loaded even when MPI env vars are set (while read_config still refuses multi-rank).
    custom_loss_job = _job("org/guarded")
    custom_loss_job["training_config"]["sft_config"]["loss"] = {"type": "custom_loss", "options": {"k": 1}}
    assert apply_preset(preset, custom_loss_job)["training_config"]["sft_config"]["loss"] == {
        "type": "custom_loss",
        "options": {"k": 1},
    }
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    monkeypatch.delenv("TT_METAL_MPI_INIT", raising=False)
    mpi_preset = register_preset(
        {
            "preset": {"name": "test/mpi-spaced", "model": "org/guarded", "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {
                "general": {"max_sequence_length": 128},
                "model": {"lora": {"max_rank": 4, "target_modules": ["  q_proj  ", "q_proj"]}},
            },
            "components": {
                "model": {"provider": "  hf  ", "model_type": "  llama  ", "runner_type": "  memory_efficient  "},
                "optimizer": {"type": "  AdamW  ", "master_dtype": "  float32  "},
                "loss": {"type": "  cross_entropy  "},
            },
        }
    )
    assert mpi_preset.model_provider == "hf" and mpi_preset.model_type == "llama"
    assert mpi_preset.optimizer_type == "AdamW" and mpi_preset.loss_type == "cross_entropy"
    assert mpi_preset.allowed_lora_targets == ("q_proj",) and mpi_preset.max_lora_rank == 4
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(apply_preset(mpi_preset, _job("org/guarded", optimizer={"lr": 1e-4})))

    # Non-finite numpy/bfloat16 values, mutable set/bytearray freezing, malformed lora in apply_preset, and mixed YAML keys.
    import ml_dtypes
    import numpy as np

    with expect_error(ValueError, "must not contain non-finite float"):
        register_trainable_model({"id": "org/np-nan", "hf_config": {"rope_theta": np.float32("nan")}})
    with expect_error(ValueError, "must not contain non-finite float"):
        register_preset(
            {
                "preset": {"name": "test/bf16-inf", "model": "org/guarded", "method": "lora"},
                "device": {"type": "p150", "mesh_shape": [1, 1]},
                "limits": {"general": {"max_sequence_length": 128}},
                "components": {"optimizer": {"type": "AdamW", "options": {"eps": ml_dtypes.bfloat16("inf")}}},
            }
        )
    frozen_preset = register_preset(
        {
            "preset": {"name": "test/frozen-set", "model": "org/guarded", "method": "lora"},
            "device": {"type": "p150", "mesh_shape": [1, 1]},
            "limits": {"general": {"max_sequence_length": 128}},
            "components": {"model": {"provider": "p", "options": {"tags": {"a"}, "raw": bytearray(b"x")}}},
        }
    )
    assert isinstance(frozen_preset.model_options["tags"], frozenset)
    assert isinstance(frozen_preset.model_options["raw"], bytes)

    bad_lora_job = _job("org/guarded", optimizer={"lr": 1e-4})
    bad_lora_job["training_config"]["sft_config"]["lora"] = "not-a-map"
    with expect_error(ValueError, "must be a mapping"):
        apply_preset(mpi_preset, bad_lora_job)
    for bad_r in (True, 4.0, "4", 0):
        j = _job("org/guarded", optimizer={"lr": 1e-4})
        j["training_config"]["sft_config"]["lora"]["r"] = bad_r
        with expect_error(ValueError, "positive integer"):
            apply_preset(mpi_preset, j)
    empty_targets = _job("org/guarded", optimizer={"lr": 1e-4})
    empty_targets["training_config"]["sft_config"]["lora"]["target_modules"] = []
    with expect_error(ValueError, "must not be empty"):
        apply_preset(mpi_preset, empty_targets)
    with expect_error(ValueError, "unexpected"):
        register_trainable_model({"model": {"id": "org/mixed"}, 1: "a", "extra": "b"})

    # Extra top-level keys on TrainableModel and atomic rollback on _load_builtin_models.
    with expect_error(ValueError, r"unexpected \['extra'\]"):
        register_trainable_model({"model": {"id": "org/extra"}, "extra": 1})
    broken_models = tmp_path / "broken_models"
    broken_models.mkdir()
    (broken_models / "01_ok.yaml").write_text(yaml.safe_dump({"model": {"id": "org/staged-ok"}}))
    (broken_models / "02_bad.yaml").write_text("model: [unterminated\n")
    registry._MODELS.clear()
    registry._builtin_models_loaded = False
    monkeypatch.setattr(registry, "builtin_models_dir", lambda: broken_models)
    for _ in range(2):
        with expect_error(ValueError, r"02_bad\.yaml: invalid YAML"):
            registry._load_builtin_models()
    assert not registry._MODELS and not registry._builtin_models_loaded


@pytest.mark.requires_device
def test_the_command_line_runs_a_job_over_a_plugins_preset(registry, tmp_path, monkeypatch, release_metal_env, capsys):
    """A bring-up's plug-in registers a preset for its model; the job names it with --preset."""
    from llama_safetensors_helpers import hf_llama

    from ttml.jobs.__main__ import main

    release_metal_env()
    model_dir = tmp_path / "model"
    hf_llama(model_dir, tied=False)
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    preset["preset"].update(name=f"test/{uuid.uuid4().hex[:8]}", model=str(model_dir), method="full")
    preset["limits"].pop("model", None)
    preset["device"] = {"type": "p150", "mesh_shape": [1, 1]}
    (tmp_path / "preset.yaml").write_text(yaml.safe_dump(preset))
    name = f"bringup_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{name}.py").write_text(
        "from ttml.jobs import register_preset, register_trainable_model\n"
        f"register_trainable_model({{'id': {str(model_dir)!r}}})\n"
        f"register_preset({str(tmp_path / 'preset.yaml')!r})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    from test_sft_data import _jsonl, word_tokenizer

    rows = [{"instruction": "add two numbers", "input": f"{i} 2", "output": "3"} for i in (1, 2, 3)] * 4

    word_tokenizer().save_pretrained(model_dir)
    train = _jsonl(tmp_path / "rows.jsonl", rows)
    job = _job(str(model_dir), lora=False, length=64, batch_size=2, max_steps=2)
    job["training_config"]["sft_config"]["data"] = {"provider": "custom", "options": {"train_path": str(train)}}
    (tmp_path / "job.yaml").write_text(yaml.safe_dump(job))
    try:
        assert main([str(tmp_path / "job.yaml"), "--preset", preset["preset"]["name"], "--plugin", name]) == 0
    finally:
        release_metal_env()
        sys.modules.pop(name, None)
        importlib.import_module("ttml.jobs.plugins")._loaded.pop(name, None)
    assert "step 2/2" in capsys.readouterr().out
