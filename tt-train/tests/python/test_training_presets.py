# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training presets (``ttml.jobs.presets``): registering them, laying a job over one, and the checks that keep a
job within what the preset was run at, all with no device. tests/e2e/test_training_presets.py runs the built-in ones
at their limits."""

from __future__ import annotations

import importlib
import json
import sys
import uuid

import pytest
import yaml

from ttml.jobs import apply_preset, find_presets, get_preset, load_plugins, presets, read_config, register_preset
from ttml.jobs.presets import builtin_presets_dir

PRESET = {
    "preset": {
        "name": "test/two-devices-lora",
        "models": ["org/model"],
        "device_type": "P150",
        "method": "lora",
        "limits": {"max_sequence_length": 256, "max_tokens_per_device": 1024},
    },
    "device_config": {"mesh_shape": [1, 2], "enable_ddp": True},
    "transformer_config": {"runner_type": "memory_efficient"},
    "training_config": {"precision": {"master_dtype": "float32"}},
}


@pytest.fixture
def registry():
    """The registered presets as the test found them, afterwards."""
    module = importlib.import_module("ttml.jobs.presets")
    module._load_builtins()
    saved = dict(module._PRESETS)
    yield module
    module._PRESETS.clear()
    module._PRESETS.update(saved)


def _job(model="org/model", lora=True, length=128, **training) -> dict:
    sft = {"data": {"provider": "sst2"}}
    if lora:
        sft["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj"]}
    keys = {"model_source": model, "batch_size": 8, "max_steps": 2, "optimizer": {"type": "AdamW", "lr": 1e-4}}
    return {
        "training_config": {**keys, "sft_config": sft, **training},
        "transformer_config": {"max_sequence_length": length},
    }


def test_the_built_in_presets_are_valid_configs_at_their_limits():
    names = {preset.name for preset in presets()}
    llama_8b = {f"llama-3.1-8b/{name}" for name in ("p150-lora", "p300-lora", "p300x2-lora", "p300x2-full")}
    assert llama_8b <= names
    for preset in presets():
        job = _job(
            preset.models[0], lora=preset.method == "lora", length=preset.limits.max_sequence_length, batch_size=1
        )
        settings = read_config(apply_preset(preset, job))
        assert list(settings.device.mesh_shape) == list(preset.config["device_config"]["mesh_shape"]), preset.name
        assert settings.model.runner_type == preset.config["transformer_config"]["runner_type"], preset.name


def test_a_job_is_laid_over_the_preset(registry):
    preset = register_preset(PRESET)
    assert get_preset(preset.name) is preset and preset.device_type == "p150"
    assert find_presets("org/model", "P150", "lora") == [preset] and not find_presets("org/model", "p150", "full")
    config = apply_preset(preset.name, _job())
    settings = read_config(config)
    assert list(settings.device.mesh_shape) == [1, 2] and settings.device.enable_ddp
    assert settings.model.runner_type == "memory_efficient" and settings.precision == {"master_dtype": "float32"}
    assert settings.data.batch_size == 8 and settings.model.lora.rank == 4, "the job's own"


@pytest.mark.parametrize(
    "job,message",
    [
        ({**_job(), "device_config": {"mesh_shape": [1, 1]}}, r"sets device_config \['mesh_shape'\]: the job may not"),
        (
            {**_job(), "transformer_config": {"max_sequence_length": 128, "runner_type": "default"}},
            r"sets transformer_config \['runner_type'\]: the job may not",
        ),
        (_job(model="other/model"), r"trains \['org/model'\], not 'other/model'"),
        (_job(lora=False), "is for lora training, and the job's is full"),
        (
            _job(length=512),
            "transformer_config.max_sequence_length 512 is past the preset 'test/two-devices-lora''s 256",
        ),
        (_job(batch_size=32), "is 2048 tokens a device: past the preset 'test/two-devices-lora''s 1024"),
    ],
    ids=["mesh", "runner", "model", "method", "sequence length", "tokens a device"],
)
def test_a_job_the_preset_was_not_run_at_is_refused(registry, job, message, expect_error):
    register_preset(PRESET)
    with expect_error(ValueError, message):
        apply_preset("test/two-devices-lora", job)


def test_a_local_directory_is_covered_by_the_values_of_its_config(registry, tmp_path, expect_error):
    """A copy or a fine-tune of a covered model, in a local directory: its config.json has the values the preset's
    hf_config lists, which its limits depend on. A hub id is covered by its name only: nothing is downloaded."""
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    preset["preset"]["hf_config"] = {"model_type": "llama", "hidden_size": 64, "tie_word_embeddings": False}
    name = register_preset(preset).name

    def local(directory, **config):
        (tmp_path / directory).mkdir()
        if config:
            (tmp_path / directory / "config.json").write_text(json.dumps(config))
        return str(tmp_path / directory)

    copy = local("copy", model_type="llama", hidden_size=64, tie_word_embeddings=False, vocab_size=100)
    assert read_config(apply_preset(name, _job(copy))).model.name == copy
    assert find_presets(copy, "p150", "lora") == [get_preset(name)] and get_preset(name).covers("org/model")
    refused = r"trains \['org/model'\] or a local directory whose config.json has its hf_config, not '.*{}'{}$"
    wider = local("wider", model_type="llama", hidden_size=128)
    wrong = ": its config.json has hidden_size 128, not 64; no tie_word_embeddings"
    with expect_error(ValueError, refused.format("wider", wrong)):
        apply_preset(name, _job(wider))
    with expect_error(ValueError, refused.format("empty", ": it has no config.json")):
        apply_preset(name, _job(local("empty")))
    with expect_error(ValueError, refused.format("org/copy", "")):
        apply_preset(name, _job("org/copy"))
    builtin = [p for p in presets() if p.source.startswith(str(builtin_presets_dir()))]
    assert builtin and all(p.hf_config for p in builtin), "every built-in preset covers local copies of its models"


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda p: p["preset"].pop("limits"), "preset.limits: Field required"),
        (lambda p: p["preset"].update(method="qlora"), "preset.method: Input should be 'lora' or 'full'"),
        (lambda p: p["preset"].update(hf_config={}), "preset.hf_config: Dictionary should have at least 1 item"),
        (lambda p: p.update(data={"provider": "sst2"}), "data is the job's"),
        (lambda p: p["training_config"].update(batch_size=8), r"\['batch_size'\] are the job's"),
        (
            lambda p: p["training_config"].update(sft_config={"data": {"provider": "sst2"}}),
            r"of training_config.sft_config, a preset sets \['model'\] only; \['data'\] are the job's",
        ),
        (
            lambda p: p["training_config"].update(sft_config={"model": {"revision": "main"}}),
            r"of training_config.sft_config.model, a preset sets \['provider', 'options'\] only; \['revision'\] are the job's",
        ),
        (
            lambda p: p["training_config"].update(sft_config={"model": {"provider": "  "}}),
            "training_config.sft_config.model.provider must be a non-empty string",
        ),
    ],
    ids=[
        "no limits",
        "method",
        "an empty hf_config",
        "a job's block",
        "a job's key",
        "sft data",
        "model revision",
        "blank provider",
    ],
)
def test_a_preset_that_sets_more_or_less_than_a_preset_does_is_refused(registry, change, message, expect_error):
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    change(preset)
    with expect_error(ValueError, message):
        register_preset(preset)


def test_a_preset_can_pin_model_provider_options_and_embedding_placement(registry, expect_error):
    """A bring-up's preset can route default jobs to its registered ModelProvider and pin embedding_placement,
    preserving job-level model fields like revision and refusing explicit clashes."""
    preset_dict = yaml.safe_load(yaml.safe_dump(PRESET))
    preset_dict["preset"]["name"] = "test/plugin-provider-lora"
    preset_dict["device_config"] = {"mesh_shape": [1, 2], "enable_tp": True}
    preset_dict["transformer_config"]["embedding_placement"] = "vocab_parallel"
    preset_dict["training_config"]["sft_config"] = {
        "model": {"provider": "my_bringup_provider", "options": {"variant": "fast"}}
    }
    preset = register_preset(preset_dict)
    assert preset.model_provider == "my_bringup_provider"
    assert preset.model_options == {"variant": "fast"}

    settings = read_config(apply_preset(preset, _job()))
    assert settings.model.provider == "my_bringup_provider"
    assert settings.model.options == {"variant": "fast"}
    assert settings.model.embedding_placement == "vocab_parallel"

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


def test_a_name_is_registered_once_and_an_unknown_one_lists_them(registry, tmp_path, expect_error):
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(PRESET))
    assert register_preset(path).source == str(path)
    with expect_error(ValueError, "a preset named 'test/two-devices-lora' is already registered"):
        register_preset(PRESET)
    with expect_error(ValueError, "no preset named 'nope'; registered: .*test/two-devices-lora"):
        get_preset("nope")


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


def test_the_command_line_lists_the_presets(capsys):
    from ttml.jobs.__main__ import main

    assert main(["--list-presets"]) == 0
    out = capsys.readouterr().out
    assert "llama-3.1-8b/p150-lora: lora on p150, meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.1-8B;" in out


def test_preset_validation_null_blocks_and_config_json_guards(registry, tmp_path, expect_error):
    """Edge cases: null YAML blocks, validation_batch_size limit, model_config clash, strict types, config.json."""
    preset = register_preset(
        {
            **PRESET,
            "preset": {
                **PRESET["preset"],
                "name": "test/guarded",
                "hf_config": {"model_type": "llama", "tie_word_embeddings": False},
            },
        }
    )

    # Null device_config / transformer_config / batch_size=None (with smaller limits to test default handling).
    base_job = _job("org/model", length=64, batch_size=4)
    with_nulls = {**base_job, "device_config": None, "transformer_config": None}
    merged = apply_preset(preset, with_nulls)
    assert merged["device_config"] == PRESET["device_config"]
    assert merged["transformer_config"]["runner_type"] == "memory_efficient"

    # validation_batch_size exceeding max_tokens_per_device is refused.
    big_val = _job("org/model", length=256, batch_size=2)
    big_val["training_config"]["validation_batch_size"] = 10  # ceil(10/2)*256 = 1280 > 1024
    with expect_error(ValueError, "validation_batch_size"):
        apply_preset(preset, big_val)

    # training_config.model_config clashes with preset transformer_config.
    with_model_cfg = _job("org/model", length=64, batch_size=2)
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

    # Strict schema checks: bool in Limits, max_tokens_per_device < max_sequence_length, blank name, FSDP+LoRA.
    for bad_preset, pat in [
        (
            {
                **PRESET,
                "preset": {
                    **PRESET["preset"],
                    "name": "test/bad1",
                    "limits": {"max_sequence_length": 256, "max_tokens_per_device": True},
                },
            },
            "max_tokens_per_device",
        ),
        (
            {
                **PRESET,
                "preset": {
                    **PRESET["preset"],
                    "name": "test/bad2",
                    "limits": {"max_sequence_length": 256, "max_tokens_per_device": 128},
                },
            },
            "must be at least max_sequence_length",
        ),
        (
            {**PRESET, "preset": {**PRESET["preset"], "name": "   "}},
            "preset.name",
        ),
        (
            {
                **PRESET,
                "preset": {**PRESET["preset"], "name": "test/bad_fsdp"},
                "device_config": {"mesh_shape": [1, 2], "enable_fsdp": True},
            },
            "LoRA under FSDP",
        ),
    ]:
        with expect_error(ValueError, pat):
            register_preset(bad_preset)


@pytest.mark.requires_device
def test_the_command_line_runs_a_job_over_a_plugins_preset(registry, tmp_path, monkeypatch, release_metal_env, capsys):
    """A bring-up's plug-in registers a preset for its model; the job names it with --preset."""
    from llama_safetensors_helpers import hf_llama

    from ttml.jobs.__main__ import main

    release_metal_env()
    model_dir = tmp_path / "model"
    hf_llama(model_dir, tied=False)
    preset = yaml.safe_load(yaml.safe_dump(PRESET))
    preset["preset"].update(name=f"test/{uuid.uuid4().hex[:8]}", models=[str(model_dir)], method="full")
    preset["device_config"] = {"mesh_shape": [1, 1]}
    (tmp_path / "preset.yaml").write_text(yaml.safe_dump(preset))
    name = f"bringup_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{name}.py").write_text(
        f"from ttml.jobs import register_preset\nregister_preset({str(tmp_path / 'preset.yaml')!r})\n"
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
        sys.modules.pop(name, None)
        importlib.import_module("ttml.jobs.plugins")._loaded.pop(name, None)
    assert "step 2/2" in capsys.readouterr().out
