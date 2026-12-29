# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Core ``ttml.jobs.TrainingJob`` with the built-in SFT strategy: config schemas, pre-device checks, lifecycle,
error hooks, trainer parity, precision, gradient checkpointing, data parallel, and tensor parallel."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

import ttml
import ttnn
from jobs_test_helpers import (
    SEQ,
    KeepWeights,
    Record,
    examples,
    job_config,
    provider,
    refused_before_device,
    restore_registries,
    run_job,
    sft_block,
    snapshot_registries,
)
from ttml.jobs import (
    Block,
    BuiltModel,
    EmptyOptions,
    InMemoryProvider,
    JobCallback,
    RunSettings,
    TrainingJob,
    read_config,
    register_dataset_provider,
    register_loss,
    register_model_provider,
    register_strategy,
)
from ttml.jobs.config import lr_lambda, run_length
from ttml.trainers import TrainerCallback


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``TrainingJob`` opens and closes its own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module")
def tied_hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama_tied")
    hf_llama(directory, tied=True)
    return directory


@pytest.fixture(scope="module")
def qwen3_hf_dir(tmp_path_factory):
    from hf_io_test_helpers import hf_qwen3

    directory = tmp_path_factory.mktemp("qwen3")
    hf_qwen3(directory, tied=True)
    return directory


@pytest.fixture
def registries():
    """Restore every component registry after the test."""
    saved = snapshot_registries()
    yield
    restore_registries(saved)


# ── Device-free: Pydantic config schemas & defaults ──


def test_config_schemas_refuse_unknown_keys_and_invalid_values(expect_error):
    with expect_error(ValueError, "max_steps or training_config.num_epochs"):
        read_config(job_config(max_steps=0))

    unknown_sft = job_config()
    sft_block(unknown_sft)["unknown"] = 1
    with expect_error(ValueError, r"sft_config\.unknown: Extra inputs"):
        read_config(unknown_sft)

    bad_seq = job_config()
    bad_seq["transformer_config"]["max_sequence_length"] = 48
    with expect_error(ValueError, "multiple of 32"):
        read_config(bad_seq)

    with expect_error(ValueError, r"transformer_config\.max_seq_len: Extra inputs"):
        read_config({**job_config(), "transformer_config": {"max_seq_len": 64}})

    with expect_error(ValueError, r"scheduler_type"):
        read_config(job_config(scheduler_type="cosine"))
    with expect_error(ValueError, r"runner_type"):
        read_config({**job_config(), "transformer_config": {"runner_type": "fast"}})
    with expect_error(ValueError, "model_source"):
        read_config(job_config(model_source=None))
    with expect_error(ValueError, "model_source"):
        read_config(job_config(model_source="   "))
    with expect_error(ValueError, r"optimizer\.type"):
        read_config(job_config(optimizer={"lr": 1e-3}))
    with expect_error(ValueError, "no strategy block"):
        read_config({"training_config": {"max_steps": 2}})
    with expect_error(ValueError, "doesn't run GRPO yet"):
        read_config({"training_config": {"grpo_config": {}}})

    # Unknown keys at top-level, training_config (listing YAML alias model_config, not model_config_path), and device_config.
    with expect_error(ValueError, r"unknown top-level config key\(s\): \['device_confg'\]"):
        read_config({**job_config(), "device_confg": {"mesh_shape": [1, 2]}})
    with expect_error(ValueError, r"eval_interval: Extra inputs.*model_config(?!_path)"):
        read_config(job_config(eval_interval=10))
    cfg_both = job_config(model_source="org/dummy")
    cfg_both["training_config"]["grpo_config"] = {}
    with expect_error(ValueError, "doesn't run GRPO yet"):
        read_config(cfg_both)
    with expect_error(ValueError, r"device_config\.enable_dp: Extra inputs"):
        read_config({**job_config(), "device_config": {"enable_dp": True}})
    with expect_error(ValueError, r"device_config\.enable_tp"):
        read_config({**job_config(), "device_config": {"enable_tp": "false"}})
    with expect_error(ValueError, "device_config must be a mapping"):
        read_config({**job_config(), "device_config": []})
    with expect_error(ValueError, "transformer_config must be a mapping"):
        read_config({**job_config(), "transformer_config": []})

    # Strict types: bool/float ints, non-finite optimizer/precision/clip floats, sets on sequence fields, precision errors.
    with expect_error(ValueError, r"batch_size"):
        read_config(job_config(batch_size=True))
    with expect_error(ValueError, r"seed"):
        read_config(job_config(seed=2**32))
    with expect_error(ValueError, r"clip_grad_norm_max_norm"):
        read_config(job_config(use_clip_grad_norm=False, clip_grad_norm_max_norm=-1.0))
    with expect_error(ValueError, r"optimizer\.lr must be finite"):
        read_config(job_config(optimizer={"type": "AdamW", "lr": float("nan")}))
    with expect_error(ValueError, r"optimizer\.muon\.lr must be finite"):
        read_config(job_config(optimizer={"type": "MuonWithAdamW", "muon": {"lr": float("inf")}}))
    with expect_error(ValueError, r"precision"):
        read_config(job_config(precision={"bad_key": "float32"}))
    with expect_error(ValueError, r"precision"):
        read_config(job_config(precision={"master_dtype": 123}))
    with expect_error(ValueError, r"precision"):
        read_config(job_config(precision="float32"))
    with expect_error(ValueError, r"sft_config.*valid dictionary|dictionary"):
        read_config({"training_config": {"max_steps": 1, "optimizer": {"type": "AdamW"}, "sft_config": None}})
    bad_lora_set = job_config()
    sft_block(bad_lora_set)["lora"]["target_modules"] = {"q_proj"}
    with expect_error(ValueError, "sequence of projection names"):
        read_config(bad_lora_set)
    with expect_error(ValueError, "sequence of regex patterns"):
        read_config({**job_config(), "device_config": {"fsdp_replicate_params": {"embed"}}})
    # Non-HF provider accepts model_source=None without opening a device.
    non_hf_cfg = job_config(model_source=None, lora=False)
    sft_block(non_hf_cfg)["model"] = {"provider": "custom_non_hf"}
    assert read_config(non_hf_cfg).model.name is None

    # Explicit null caps and null-as-default YAML fields fall back to defaults.
    epochs_only = read_config(job_config(max_steps=None, num_epochs=2))
    assert epochs_only.run.max_steps is None and epochs_only.run.num_epochs == 2
    steps_only = read_config(job_config(max_steps=3, num_epochs=None))
    assert steps_only.run.max_steps == 3 and steps_only.run.num_epochs is None
    assert read_config({**job_config(), "device_config": None}).device.mesh_shape == [1, 1]
    assert read_config({**job_config(), "device_config": {"moe_axis": None}}).device.moe_axis == -1

    null_defaults = job_config(
        scheduler_type=None,
        use_clip_grad_norm=None,
        warmup_ratio=None,
        min_lr_ratio=None,
        lr_schedule_steps=None,
    )
    null_defaults["transformer_config"]["max_sequence_length"] = None
    parsed_nulls = read_config(null_defaults)
    assert parsed_nulls.run.scheduler_type == "identity" and parsed_nulls.run.max_grad_norm == 0.0
    assert parsed_nulls.run.warmup_ratio == pytest.approx(0.1) and parsed_nulls.run.min_lr_ratio == pytest.approx(0.01)
    assert parsed_nulls.run.lr_schedule_steps == 0 and parsed_nulls.model.max_sequence_length == 128

    # Normalized mesh_shape / device_ids are stored as lists on DeviceConfig.
    norm_dev = read_config(
        {**job_config(), "device_config": {"mesh_shape": (1, 2), "enable_ddp": True, "device_ids": (0, 1)}}
    ).device
    assert norm_dev.mesh_shape == [1, 2] and norm_dev.device_ids == [0, 1]

    # Non-finite bfloat16 scalars in optimizer and non-finite floats in schemaless options dicts are rejected.
    import ml_dtypes

    bf16_nan_cfg = job_config(optimizer={"type": "AdamW", "lr": ml_dtypes.bfloat16("nan")})
    with expect_error(ValueError, "must be finite"):
        read_config(bf16_nan_cfg)
    for key in ("model", "data", "loss"):
        opt_nan_cfg = job_config()
        if key == "loss":
            sft_block(opt_nan_cfg)["loss"] = {"type": "cross_entropy", "options": {"x": float("nan")}}
        else:
            sft_block(opt_nan_cfg).setdefault(key, {"provider": "hf"})["options"] = {"x": float("inf")}
        with expect_error(ValueError, "must be finite"):
            read_config(opt_nan_cfg)


def test_training_config_defaults_and_model_config_file(tmp_path, expect_error):
    """Shared defaults match TrainingConfig, and model_config YAML files retain legacy from-scratch fields."""
    minimal = {
        "training_config": {
            "model_source": "org/dummy",
            "max_steps": 1,
            "optimizer": {"type": "AdamW", "lr": 1e-3},
            "sft_config": {"data": {"provider": "in_memory"}},
        }
    }
    settings = read_config(minimal)
    assert (settings.run.seed, settings.data.batch_size, settings.data.validation_batch_size) == (42, 64, 32)
    assert (settings.run.eval_interval, settings.run.gradient_accumulation_steps, settings.run.max_grad_norm) == (
        200,
        1,
        0.0,
    )
    assert settings.model.max_sequence_length == 128 and settings.model.runner_type is None
    assert read_config(job_config(use_clip_grad_norm=True, clip_grad_norm_max_norm=0.5)).run.max_grad_norm == 0.5

    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(
        "transformer_config:\n"
        "  model_type: llama\n"
        "  runner_type: memory_efficient\n"
        "  max_sequence_length: 64\n"
        "  num_blocks: 32\n"  # legacy from-scratch field ignored in model_config files
    )
    from_file = job_config(model_config=str(model_yaml))
    del from_file["transformer_config"]
    model = read_config(from_file).model
    assert (model.model_type, model.runner_type, model.max_sequence_length) == ("llama", "memory_efficient", 64)

    with expect_error(ValueError, "not both"):
        read_config(job_config(model_config=str(model_yaml)))

    # Falsy/empty or missing-section model_config YAML files and mixed top-level keys raise ValueError.
    empty_list_yaml = tmp_path / "list.yaml"
    empty_list_yaml.write_text("[]\n")
    bad_file_cfg = job_config(model_config=str(empty_list_yaml))
    del bad_file_cfg["transformer_config"]
    with expect_error(ValueError, "must contain a YAML mapping"):
        read_config(bad_file_cfg)
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("")
    empty_cfg = job_config(model_config=str(empty_yaml))
    del empty_cfg["transformer_config"]
    with expect_error(ValueError, "must contain a YAML mapping"):
        read_config(empty_cfg)
    no_section_yaml = tmp_path / "flat.yaml"
    no_section_yaml.write_text("model_type: llama\nmax_sequence_length: 2048\n")
    no_section_cfg = job_config(model_config=str(no_section_yaml))
    del no_section_cfg["transformer_config"]
    with expect_error(ValueError, "must contain a 'transformer_config' mapping"):
        read_config(no_section_cfg)
    with expect_error(ValueError, "must contain a YAML mapping"):
        read_config({**job_config(), "multihost_config": str(empty_list_yaml)})
    with expect_error(ValueError, "unknown top-level config key"):
        read_config({**job_config(), 1: "a", "bad_key": "b"})


def test_run_length_and_lr_lambda_use_shared_common_helpers(expect_error):
    """run_length uses exact integer ceiling (no float overshoot) and lr_lambda delegates to ttml.common.schedulers."""
    from ttml.common.schedulers import build_lr_lambda

    def _run(**fields) -> RunSettings:
        base = dict(
            max_steps=None,
            num_epochs=None,
            gradient_accumulation_steps=1,
            max_grad_norm=0.0,
            seed=0,
            eval_interval=0,
            eval_on_start=True,
            eval_on_end=True,
            scheduler_type="identity",
            warmup_steps=None,
            warmup_ratio=0.1,
            min_lr_ratio=0.01,
            lr_schedule_steps=0,
        )
        return RunSettings(**{**base, **fields})

    assert run_length(_run(num_epochs=2, gradient_accumulation_steps=2), batches_per_epoch=5) == 5
    assert run_length(_run(max_steps=3, num_epochs=2, gradient_accumulation_steps=2), batches_per_epoch=5) == 3
    # Exact integer ceiling: 27 * 7 / 3 == 63 (avoids float math.ceil(27 * (7 / 3)) == 64 overshoot).
    assert run_length(_run(num_epochs=27, gradient_accumulation_steps=3), batches_per_epoch=7) == 63
    with expect_error(ValueError, "No stop condition"):
        run_length(_run(), batches_per_epoch=5)
    from ttml.common.schedulers import resolve_effective_max_steps

    for bad_units in ((5, 0), (5, -2), (0, 2)):
        with expect_error(ValueError, "must be positive"):
            resolve_effective_max_steps(None, 2, epoch_units=bad_units)
    with expect_error(ValueError, "lr_schedule_steps must be >= 0"):
        build_lr_lambda("warmup_linear", 10, lr_schedule_steps=-5)
    with expect_error(ValueError, "total_steps must be positive"):
        build_lr_lambda("warmup_linear", 0)

    # Analytical check: lr_schedule_steps=20 decays more slowly than lr_schedule_steps=0 over a 10-step run.
    sched_20 = read_config(
        job_config(max_steps=10, scheduler_type="warmup_linear", warmup_steps=2, min_lr_ratio=0.1, lr_schedule_steps=20)
    ).run
    sched_10 = read_config(
        job_config(max_steps=10, scheduler_type="warmup_linear", warmup_steps=2, min_lr_ratio=0.1, lr_schedule_steps=0)
    ).run
    fn_20, fn_10 = lr_lambda(sched_20, total_steps=10), lr_lambda(sched_10, total_steps=10)
    assert fn_20(0) == pytest.approx(0.5) and fn_20(1) == pytest.approx(1.0)
    assert fn_10(9) == pytest.approx(0.2125) and fn_20(9) > fn_10(9) and fn_20(20) == pytest.approx(0.1)


# ── Device-free: pre-device checks, parallelisms, registries, lifecycle ──


def test_unsupported_parallelisms_and_cp_keys_refused_before_cpp_device_config(tmp_path, expect_error):
    """CP, FSDP, SP, MoE EP, multihost, and multi-device without parallelism raise ValueError before C++ DeviceConfig."""
    assert (
        read_config(
            {**job_config(), "device_config": {"enable_cp": False, "cp_reuse_forward_kv": False}}
        ).device.enable_cp
        is False
    )
    for dc, pat in [
        ({"mesh_shape": [1, 2], "enable_fsdp": True}, "doesn't run device_config.enable_fsdp yet"),
        ({"mesh_shape": [1, 2], "enable_cp": True}, "doesn't run device_config.enable_cp yet"),
        ({"enable_cp": False, "cp_reuse_forward_kv": True}, "doesn't run device_config.enable_cp yet"),
        ({"enable_cp": True, "cp_sharding": "bogus"}, "doesn't run device_config.enable_cp yet"),
        ({"mesh_shape": [1, 2], "enable_tp": True, "enable_sp": True}, "doesn't run device_config.enable_sp yet"),
        ({"mesh_shape": [1, 2], "enable_tp": True, "moe_axis": 0}, "doesn't run device_config.moe_axis yet"),
        ({"mesh_shape": [1, 2]}, "no parallelism enabled"),
        ({"mesh_shape": [2]}, "mesh_shape"),
        ({"mesh_shape": [1, 2], "enable_ddp": True, "device_ids": [0, 0]}, "duplicates"),
        ({"mesh_shape": [1, 2], "enable_ddp": True, "device_ids": [0]}, "expected 2"),
        ({"mesh_shape": [1, 1], "device_ids": []}, "expected 1"),
        ({"mesh_shape": [1, 2], "enable_ddp": True, "device_ids": []}, "expected 2"),
    ]:
        with expect_error(ValueError, pat):
            read_config({**job_config(), "device_config": dc})

    mh_on = tmp_path / "mh_on.yaml"
    mh_on.write_text("multihost_config:\n  enabled: true\n")
    with expect_error(ValueError, "doesn't run multihost_config yet"):
        read_config({**job_config(), "multihost_config": str(mh_on)})
    with expect_error(ValueError, "doesn't run multihost_config yet"):
        read_config(job_config(multihost_config={"enabled": True}))

    mh_null = tmp_path / "mh_null.yaml"
    mh_null.write_text("multihost_config: null\n")
    assert read_config({**job_config(), "multihost_config": str(mh_null)}).run.max_steps == 4


def test_multi_rank_context_and_mpi_env_are_refused(monkeypatch, expect_error):
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config())

    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)
    monkeypatch.delenv("TT_METAL_MPI_INIT", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config())
    monkeypatch.setenv("TT_METAL_MPI_INIT", "never")
    assert read_config(job_config()).run.max_steps == 4


def test_pre_device_checks_refuse_missing_model_bad_providers_tp_and_batch_splits(
    hf_dir, tied_hf_dir, qwen3_hf_dir, tmp_path, monkeypatch, expect_error
):
    from ttml.jobs.model import _hf_tokenizer, resolve_hf_dir

    # Missing model directory, local file, and revision on local dir.
    refused_before_device(job_config(tmp_path / "missing"), FileNotFoundError, "is not a directory", expect_error)
    local_file = tmp_path / "weights.bin"
    local_file.write_bytes(b"x")
    with expect_error(FileNotFoundError, "is not a directory"):
        resolve_hf_dir(str(local_file))
    with expect_error(ValueError, "is a local directory"):
        resolve_hf_dir(str(hf_dir), revision="v1")

    # Tilde expansion + Hub snapshot_download forwarding + tokenizer loading.
    monkeypatch.setenv("HOME", str(hf_dir.parent))
    assert resolve_hf_dir(f"~/{hf_dir.name}") == str(hf_dir)
    seen_hub: list[dict] = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kw: (seen_hub.append(kw), str(hf_dir))[1],
    )
    assert resolve_hf_dir("org/model", revision="rev1") == str(hf_dir)
    assert seen_hub == [
        {
            "repo_id": "org/model",
            "revision": "rev1",
            "allow_patterns": ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
        }
    ]
    assert _hf_tokenizer(str(hf_dir)) is None
    tok_dir = tmp_path / "with_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda d: ("loaded", d))
    assert _hf_tokenizer(str(tok_dir)) == ("loaded", str(tok_dir))

    # Unknown dataset / model / optimizer / loss fail before opening a device.
    cfg_bad_data = job_config(hf_dir)
    sft_block(cfg_bad_data)["data"] = {"provider": "unknown_data"}
    refused_before_device(
        cfg_bad_data, ValueError, "no dataset provider named 'unknown_data'", expect_error, dataset=None
    )
    cfg_bad_model = job_config(hf_dir)
    sft_block(cfg_bad_model)["model"] = {"provider": "unknown_model"}
    refused_before_device(cfg_bad_model, ValueError, "no model provider named 'unknown_model'", expect_error)
    refused_before_device(
        job_config(hf_dir, optimizer={"type": "Lion", "lr": 1e-3}), ValueError, "not an optimizer", expect_error
    )
    cfg_bad_loss = job_config(hf_dir)
    sft_block(cfg_bad_loss)["loss"] = {"type": "focal"}
    refused_before_device(cfg_bad_loss, ValueError, "no loss named 'focal'", expect_error)

    # Static placement checks reject bad embedding_placement BEFORE calling resolve_hf_dir (no Hub download).
    monkeypatch.setattr(
        "ttml.jobs.model.resolve_hf_dir",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolve_hf_dir must not run before placement check")),
    )
    cfg_no_tp = job_config("org/unreached")
    cfg_no_tp["transformer_config"]["embedding_placement"] = "vocab_parallel"
    refused_before_device(cfg_no_tp, ValueError, "requires device_config.enable_tp: true", expect_error)
    cfg_qwen_place = {**job_config("org/unreached"), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}}
    cfg_qwen_place["transformer_config"].update(model_type="qwen3", embedding_placement="vocab_parallel")
    refused_before_device(cfg_qwen_place, ValueError, "only supported for 'llama' models", expect_error)
    monkeypatch.undo()

    # TP head divisibility, tied-Llama auto-VocabParallel, and DP batch divisibility.
    bad_tp = {**job_config(hf_dir), "device_config": {"mesh_shape": [1, 4], "enable_tp": True}}
    refused_before_device(bad_tp, ValueError, "key/value heads must be divisible by TP size", expect_error)
    tied_tp = read_config({**job_config(tied_hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}})
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import build_model_provider

    assert build_model_provider(tied_tp.model, plan_mesh(tied_tp.device)).spec.config.embedding_placement == (
        ttml.models.EmbeddingPlacement.VocabParallel
    )
    bad_dp = {**job_config(hf_dir, batch_size=3), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    refused_before_device(bad_dp, ValueError, "must divide by the 2 data-parallel devices", expect_error)
    bad_val_dp = {
        **job_config(hf_dir, batch_size=2, validation_batch_size=3),
        "device_config": {"mesh_shape": [1, 2], "enable_ddp": True},
    }
    refused_before_device(bad_val_dp, ValueError, "validation_batch_size.*must divide by the 2", expect_error)
    # Qwen3 refuses TP pre-device.
    qwen_tp = {**job_config(qwen3_hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}}
    refused_before_device(qwen_tp, ValueError, "no tensor parallel", expect_error)


def test_registry_strict_options_and_strategy_registration_guards(hf_dir, registries, expect_error):
    from ttml.jobs.model import (
        HfModelProvider,
        ModelSettings,
        _runner_overrides,
        build_model_provider,
        check_model_options,
    )
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.strategies.sft import build_trainer

    # Built-in HfModelProvider declares Options = EmptyOptions; subclasses with custom Options work cleanly.
    assert HfModelProvider.Options is EmptyOptions
    with expect_error(ValueError, r"model\.options\.bad: Extra inputs"):
        check_model_options(ModelSettings(provider="hf", name="org/m", max_sequence_length=32, options={"bad": 1}))

    class _SubOpts(Block):
        tag: str

    class _SubHf(HfModelProvider):
        Options = _SubOpts

        def __init__(self, settings, mesh):
            self.tag = settings.options["tag"]
            super().__init__(settings, mesh)

    register_model_provider("sub_hf", _SubHf)
    sub_settings = ModelSettings(provider="sub_hf", name=str(hf_dir), max_sequence_length=32, options={"tag": "v1"})
    check_model_options(sub_settings)
    assert build_model_provider(sub_settings, plan_mesh(read_config(job_config(hf_dir)).device)).tag == "v1"

    # _runner_overrides rejects unknown runner_type instead of falling back silently.
    with expect_error(ValueError, "must be 'default' or 'memory_efficient'"):
        _runner_overrides(ModelSettings(provider="hf", name=str(hf_dir), max_sequence_length=32, runner_type="fast"))

    # Pre-device _pad_token_id check refuses invalid tokenizer pad/eos ids before opening a device.
    class _BadTokProvider:
        Options = EmptyOptions
        exports_hf = False
        base_model = None
        tokenizer = SimpleNamespace(pad_token_id=-1, eos_token_id=None)

        def __init__(self, settings, mesh):
            pass

    register_model_provider("bad_tok", _BadTokProvider)
    cfg_bad_tok = job_config(model_source=None, lora=False)
    sft_block(cfg_bad_tok)["model"] = {"provider": "bad_tok"}
    refused_before_device(cfg_bad_tok, ValueError, r"pad/eos token id", expect_error)

    # Out-of-vocabulary token IDs and pad_token_id >= vocab_size are rejected pre-device (while -100 labels stay valid).
    oob_data = InMemoryProvider([{"input_ids": [1, 128], "labels": [-100, 128]}] * 2)
    refused_before_device(
        job_config(hf_dir), ValueError, r"ints in \[0, 127\], got 128", expect_error, dataset=oob_data
    )
    oob_val = InMemoryProvider(examples(4, seed=0), [{"input_ids": [1, 2], "labels": [-100, 128]}])
    refused_before_device(job_config(hf_dir), ValueError, r"ints in \[0, 127\], got 128", expect_error, dataset=oob_val)

    class _OobPadProvider:
        Options = EmptyOptions
        exports_hf = False
        base_model = None
        vocab_size = 64
        tokenizer = SimpleNamespace(pad_token_id=64, eos_token_id=None)

        def __init__(self, settings, mesh):
            pass

    register_model_provider("oob_pad", _OobPadProvider)
    cfg_oob_pad = job_config(model_source=None, lora=False)
    sft_block(cfg_oob_pad)["model"] = {"provider": "oob_pad"}
    refused_before_device(cfg_oob_pad, ValueError, r"pad/eos token id must be in \[0, 63\]", expect_error)

    # eos_token_id fallback >= vocab_size is rejected, boundary vocab_size - 1 passes, and a DatasetProvider that
    # mutates tokenizer.pad_token_id to an out-of-vocab ID is still caught pre-device.
    from ttml.jobs.strategies.sft import _pad_token_id

    assert _pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=63), vocab_size=64) == 63
    with expect_error(ValueError, r"pad/eos token id must be in \[0, 63\]"):
        _pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=64), vocab_size=64)
    with expect_error(ValueError, "vocab_size"):
        _pad_token_id(SimpleNamespace(pad_token_id=0, eos_token_id=0), vocab_size=0)

    class _MutatingPadModel:
        Options = EmptyOptions
        exports_hf = False
        base_model = None
        vocab_size = 64

        def __init__(self, settings, mesh):
            self.tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=63)

    class _MutatingPadDataset:
        Options = EmptyOptions

        def __init__(self, options, tokenizer, max_sequence_length):
            tokenizer.pad_token_id = 64  # out-of-bounds pad token added by dataset provider

        def train_examples(self):
            return [{"input_ids": [1, 2], "labels": [1, 2]}] * 2

        def validation_examples(self):
            return None

    register_model_provider("mut_pad_model", _MutatingPadModel)
    register_dataset_provider("mut_pad_data", _MutatingPadDataset)
    cfg_mut_pad = job_config(model_source=None, lora=False)
    sft_block(cfg_mut_pad)["model"] = {"provider": "mut_pad_model"}
    sft_block(cfg_mut_pad)["data"] = {"provider": "mut_pad_data"}
    refused_before_device(cfg_mut_pad, ValueError, r"pad/eos token id must be in \[0, 63\]", expect_error, dataset=None)

    # Pre-parsed SFTSettings with validation_batch_size <= 0 (or bool) is refused pre-device by load_examples/check_batch.
    from dataclasses import replace as dc_replace

    for bad_vbs, err_cls in ((0, ValueError), (-2, ValueError), (True, TypeError)):
        bad_parsed = read_config(job_config(hf_dir, lora=False))
        bad_parsed = dc_replace(bad_parsed, data=dc_replace(bad_parsed.data, validation_batch_size=bad_vbs))
        refused_before_device(bad_parsed, err_cls, "validation_batch_size", expect_error)

    # Built-in cross_entropy refuses extra options, and a loss factory returning None raises TypeError.
    cfg_bad_ce = job_config(hf_dir)
    sft_block(cfg_bad_ce)["loss"] = {"type": "cross_entropy", "options": {"extra": 1}}
    refused_before_device(cfg_bad_ce, ValueError, r"loss\.options\.extra: Extra inputs", expect_error)
    register_loss("returns_none", lambda opts, ctx: None)
    cfg_none_loss = read_config(job_config(hf_dir, lora=False))
    from ttml.jobs import LossSettings
    from ttml.jobs.data import Examples

    with expect_error(TypeError, "must return a callable"):
        build_trainer(
            dc_replace(cfg_none_loss, loss=LossSettings(type="returns_none")),
            BuiltModel(model=SimpleNamespace(), base=SimpleNamespace()),
            Examples(examples(4, seed=0), None, 2),
            plan_mesh(cfg_none_loss.device),
            None,
            2,
            [],
        )

    # Registry.register rejects non-BaseModel Options and BaseModel Options missing extra='forbid' or allow_inf_nan=False.
    class _BadModelOpts(BaseModel):
        x: int = 1

    class _ForbidNanOpts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: float = 1.0

    def _bad_opt_factory(opts, tok, seq):
        return provider()

    _bad_opt_factory.Options = _BadModelOpts  # type: ignore[attr-defined]
    with expect_error(TypeError, "extra='forbid'"):
        register_dataset_provider("non_strict_opts", _bad_opt_factory)

    def _nan_opt_factory(opts, tok, seq):
        return provider()

    _nan_opt_factory.Options = _ForbidNanOpts  # type: ignore[attr-defined]
    with expect_error(TypeError, "allow_inf_nan=False"):
        register_dataset_provider("nan_strict_opts", _nan_opt_factory)

    def _not_model_factory(opts, tok, seq):
        return provider()

    _not_model_factory.Options = {"x": int}  # type: ignore[attr-defined]
    with expect_error(TypeError, "BaseModel subclass or None"):
        register_dataset_provider("dict_opts", _not_model_factory)

    class _GoodOpts(Block):
        limit: int = 1

    def _good_factory(opts, tok, seq):
        return provider()

    _good_factory.Options = _GoodOpts  # type: ignore[attr-defined]
    register_dataset_provider("good_opts", _good_factory)
    cfg_bad = job_config()
    sft_block(cfg_bad)["data"] = {"provider": "good_opts", "options": {"typo": 1}}
    refused_before_device(cfg_bad, ValueError, r"data\.options\.typo: Extra inputs", expect_error, dataset=None)

    # register_strategy validates name, config_key, required methods, and uniqueness.
    with expect_error(ValueError, "non-empty name"):
        register_strategy(
            SimpleNamespace(
                name="", config_key="k", read_config=lambda c: c, prepare=lambda c: c, build_trainer=lambda *a: None
            )
        )
    with expect_error(ValueError, "non-empty config_key"):
        register_strategy(
            SimpleNamespace(
                name="s", config_key=" ", read_config=lambda c: c, prepare=lambda c: c, build_trainer=lambda *a: None
            )
        )
    with expect_error(TypeError, "callable prepare"):
        register_strategy(
            SimpleNamespace(
                name="s", config_key="k", read_config=lambda c: c, prepare=None, build_trainer=lambda *a: None
            )
        )
    with expect_error(ValueError, "already registered by strategy 'sft'"):
        register_strategy(
            SimpleNamespace(
                name="s2",
                config_key="sft_config",
                read_config=lambda c: c,
                prepare=lambda c, dataset=None: None,
                build_trainer=lambda *a: None,
            )
        )


def test_load_examples_and_job_lifecycle_with_parsed_settings(registries, caplog, expect_error):
    from ttml.jobs.data import DataSettings, load_examples

    # load_examples validates arrays, object-ndarray validation splits, vocab_size bounds, batch sizes, and guards.
    ds = DataSettings(provider="in_memory", batch_size=2, validation_batch_size=2)
    arr_provider = InMemoryProvider(
        [
            {"input_ids": np.array([1, 2, 3], dtype=np.int64), "labels": np.array([-100, 2, 3], dtype=np.int64)},
            {"input_ids": np.array([4, 5, 6], dtype=np.uint32), "labels": np.array([4, 5, 6], dtype=np.uint32)},
        ]
    )
    assert load_examples(arr_provider, ds, vocab_size=7).batches_per_epoch == 1
    with expect_error(ValueError, r"ints in \[0, 5\]"):
        load_examples(arr_provider, ds, vocab_size=6)
    oob_int64_arr = InMemoryProvider(
        [{"input_ids": np.array([1, 2], dtype=np.int64), "labels": np.array([-100, 8], dtype=np.int64)}]
    )
    with expect_error(ValueError, r"ints in \[0, 7\]"):
        load_examples(oob_int64_arr, DataSettings("p", 1, 1), vocab_size=8)
    with expect_error(ValueError, r"ints in \[0,"):
        load_examples(InMemoryProvider([{"input_ids": [-100, 1], "labels": [1, 1]}]), DataSettings("p", 1, 1))
    for bad_vs in (0, -1, True):
        with expect_error((TypeError, ValueError), "vocab_size"):
            load_examples(arr_provider, ds, vocab_size=bad_vs)
    obj_val = np.empty(2, dtype=object)
    obj_val[0] = {"input_ids": [1, 2], "labels": [1, 2]}
    obj_val[1] = {"input_ids": [3, 4], "labels": [3, 4]}
    obj_prov = SimpleNamespace(train_examples=lambda: list(obj_val), validation_examples=lambda: obj_val)
    assert len(load_examples(obj_prov, ds).validation) == 2
    for bad_vbs in (0, -2, True):
        with expect_error((TypeError, ValueError), "validation_batch_size"):
            load_examples(obj_prov, DataSettings("p", 2, bad_vbs))
    empty_obj_val = np.empty(0, dtype=object)
    assert (
        load_examples(
            SimpleNamespace(train_examples=lambda: list(obj_val), validation_examples=lambda: empty_obj_val), ds
        ).validation
        is None
    )
    for bad_bs in (0, -2):
        with expect_error(ValueError, "must be positive"):
            load_examples(arr_provider, DataSettings("p", bad_bs, 1))
    with expect_error(TypeError, "sequence of examples"):
        InMemoryProvider(set())  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of examples or None"):
        InMemoryProvider([{"input_ids": [1], "labels": [1]}], validation=set())  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of mappings"):
        load_examples(SimpleNamespace(train_examples=lambda: list, validation_examples=lambda: None), ds)
    with expect_error(TypeError, "sequence of mappings"):
        load_examples(
            SimpleNamespace(train_examples=lambda: np.empty((2, 1), dtype=object), validation_examples=lambda: None), ds
        )
    with expect_error(ValueError, "do not fill one batch"):
        load_examples(InMemoryProvider([{"input_ids": [1, 2], "labels": [1, 2]}]), ds)
    with expect_error(ValueError, r"must contain -100 or ints in \[0,"):
        load_examples(InMemoryProvider([{"input_ids": [1, 2], "labels": [-2, 2]}]), DataSettings("p", 1, 1))

    # TrainingJob lifecycle: train() before setup(), auto-cleanup on re-setup, GradMode.DISABLED restoration,
    # callback fault isolation (Exception + SystemExit isolated, KeyboardInterrupt propagates), and cleanup() never
    # masking an actively unwinding exception when mesh.close() fails.
    events: list[str] = []
    grad_modes_seen: list[Any] = []
    fail_close = False

    class _FakeMesh:
        def open(self):
            events.append("open")

        def close(self):
            events.append("close")
            if fail_close:
                raise OSError("wedged device on close")

    class _FakeStrategy:
        name = "fake"
        config_key = "fake_config"
        fail_build = False
        fail_train = False

        def read_config(self, cfg):
            return SimpleNamespace(strategy="fake")

        def prepare(self, cfg, *, dataset=None):
            from ttml.jobs import PreparedRun

            def _build():
                if self.fail_build:
                    err = RuntimeError("build failed after mesh.open")
                    err.exceptions = None  # type: ignore[attr-defined]
                    raise err
                return BuiltModel(model="m", base="m")

            return PreparedRun(
                strategy=self,
                config=cfg,
                seed=0,
                mesh=_FakeMesh(),
                model_provider=SimpleNamespace(tokenizer=None, build=_build),
                total_steps=1,
            )

        def build_trainer(self, prepared, built, callbacks):
            def _train():
                grad_modes_seen.append(ttml.autograd.AutoContext.get_instance().get_gradient_mode())
                events.append("train")
                if self.fail_train:
                    raise RuntimeError("train exploded")

            return SimpleNamespace(train=_train)

    class _RuntimeErrCb(JobCallback):
        def on_setup_error(self, job, exc):
            events.append("runtime_err_cb")
            raise RuntimeError("broken runtime cb")

        def on_train_error(self, trainer, exc):
            events.append("train_err_cb")
            raise RuntimeError("broken train cb")

    class _SysExitCb(JobCallback):
        def on_setup_error(self, job, exc):
            events.append("sysexit_cb")
            raise SystemExit(1)

        def on_train_error(self, trainer, exc):
            events.append("train_sysexit_cb")
            raise SystemExit(1)

    class _PlainCb(TrainerCallback):
        pass

    strat = _FakeStrategy()
    register_strategy(strat)
    record = Record()
    job = TrainingJob([_RuntimeErrCb(), _SysExitCb(), _PlainCb(), record])
    with expect_error(RuntimeError, "setup\\(config\\) must succeed before train"):
        job.train()

    # Stale GradMode.DISABLED is flipped to ENABLED during the job and restored on cleanup().
    ctx = ttml.autograd.AutoContext.get_instance()
    orig_mode = ctx.get_gradient_mode()
    ctx.set_gradient_mode(ttml.autograd.GradMode.DISABLED)
    try:
        job.setup(SimpleNamespace(strategy="fake"))
        # Calling setup() again without explicit cleanup() auto-cleans the prior run first.
        job.setup(SimpleNamespace(strategy="fake"))
        job.train()
        with expect_error(RuntimeError, "runs once per setup"):
            job.train()
        job.cleanup()
        job.cleanup()
        assert grad_modes_seen == [ttml.autograd.GradMode.ENABLED]
        assert ctx.get_gradient_mode() == ttml.autograd.GradMode.DISABLED
    finally:
        ctx.set_gradient_mode(orig_mode)
    assert events == ["open", "close", "open", "train", "close"]

    # Post-mesh-open setup failure isolates both RuntimeError and SystemExit callbacks and closes mesh in cleanup().
    events.clear()
    record.events.clear()
    caplog.clear()
    strat.fail_build = True
    with caplog.at_level(logging.ERROR, logger="ttml.jobs.job"):
        with expect_error(RuntimeError, "build failed after mesh.open"):
            job.setup(SimpleNamespace(strategy="fake"))
    assert events == ["open", "runtime_err_cb", "sysexit_cb"]
    assert record.events == [("setup_error", "RuntimeError")]
    assert "_RuntimeErrCb.on_setup_error failed" in caplog.text and "_SysExitCb.on_setup_error failed" in caplog.text
    job.cleanup()
    assert events == ["open", "runtime_err_cb", "sysexit_cb", "close"] and job.trainer is None

    # Train failure isolates RuntimeError + SystemExit in on_train_error, and mesh.close() failure during an unwinding
    # finally block is logged instead of masking the original train failure (while normal cleanup() still raises).
    events.clear()
    record.events.clear()
    caplog.clear()
    strat.fail_build = False
    strat.fail_train = True
    fail_close = True
    with caplog.at_level(logging.ERROR, logger="ttml.jobs.job"):
        with expect_error(RuntimeError, "train exploded"):
            try:
                job.setup(SimpleNamespace(strategy="fake"))
                job.train()
            finally:
                job.cleanup()
    assert events == ["open", "train", "train_err_cb", "train_sysexit_cb", "close"]
    assert record.events == [("train_error", "train exploded")]
    assert "mesh.close() failed during cleanup" in caplog.text

    strat.fail_train = False
    job.setup(SimpleNamespace(strategy="fake"))
    with expect_error(OSError, "wedged device on close"):
        job.cleanup()

    # Auto-cleanup inside setup() called from an except handler must NOT swallow a mesh.close() failure.
    events.clear()
    job.setup(SimpleNamespace(strategy="fake"))
    with expect_error(OSError, "wedged device on close"):
        try:
            raise RuntimeError("outer failure")
        except RuntimeError:
            job.setup(SimpleNamespace(strategy="fake"))
    assert events == ["open", "close", "runtime_err_cb", "sysexit_cb"]
    fail_close = False

    # KeyboardInterrupt in an error hook still propagates out of _fire() so Ctrl+C aborts promptly.
    class _CtrlCCb(JobCallback):
        def on_setup_error(self, job, exc):
            raise KeyboardInterrupt("ctrl-c")

    strat.fail_build = True
    kb_job = TrainingJob([_CtrlCCb()])
    with expect_error(KeyboardInterrupt, "ctrl-c"):
        kb_job.setup(SimpleNamespace(strategy="fake"))
    kb_job.cleanup()


def test_import_ttml_jobs_stays_lightweight():
    """Importing ttml does not transitively import ttml.jobs, and importing ttml.jobs avoids heavy HF libraries."""
    import os
    from pathlib import Path

    env = dict(os.environ)
    ttml_root = str(Path(ttml.__file__).resolve().parents[1])
    env["PYTHONPATH"] = f"{ttml_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ttml_root
    probe = (
        "import os, sys, traceback\n"
        "code = 0\n"
        "try:\n"
        "    import ttml\n"
        "    leaked = [m for m in sys.modules if m == 'ttml.jobs' or m.startswith('ttml.jobs.')]\n"
        "    assert not leaked, f'leaked modules: {leaked}'\n"
        "    import ttml.jobs\n"
        "    heavy = [m for m in ('transformers', 'datasets', 'huggingface_hub') if m in sys.modules]\n"
        "    assert not heavy, f'heavy modules: {heavy}'\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "    code = 1\n"
        "finally:\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(code)\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ── Device tests (single chip & 2-chip QB2) ──


@pytest.mark.requires_device
def test_the_validation_batch_size_batches_validation_alone(hf_dir):
    """``validation_batch_size`` rebatches validation without changing the training loader or the scored loss."""
    rng = np.random.default_rng(1)
    val = []
    for _ in range(6):
        ids = rng.integers(1, 128, SEQ + 1).tolist()
        val.append({"input_ids": ids[:-1], "labels": [-100] * 7 + ids[8:]})
    prov = InMemoryProvider(examples(8, seed=0), val)

    by_two, by_three = Record(), Record()
    j2 = TrainingJob([by_two], dataset=prov)
    try:
        j2.setup(job_config(hf_dir, max_steps=1, eval_on_end=False))
        assert j2.trainer.train_dataloader.batch_size == 2
        assert j2.trainer.eval_dataloader.batch_size == 2 and len(j2.trainer.eval_dataloader) == 3
        j2.train()
    finally:
        j2.cleanup()

    j3 = TrainingJob([by_three], dataset=prov)
    try:
        j3.setup(job_config(hf_dir, max_steps=1, eval_on_end=False, validation_batch_size=3))
        assert j3.trainer.train_dataloader.batch_size == 2
        assert j3.trainer.eval_dataloader.batch_size == 3 and len(j3.trainer.eval_dataloader) == 2
        j3.train()
    finally:
        j3.cleanup()

    assert [s for s, _ in by_two.of("eval")] == [0] and [s for s, _ in by_three.of("eval")] == [0]
    for val_loss in (
        by_two.step_losses[1],
        by_three.step_losses[1],
        by_two.of("eval")[0][1],
        by_three.of("eval")[0][1],
    ):
        assert math.isfinite(val_loss) and val_loss > 0
    assert by_three.step_losses[1] == pytest.approx(by_two.step_losses[1], rel=1e-4)
    # Different batch groupings reduce the same 6 examples in different bf16 order (~2e-2 max relative drift).
    assert by_three.of("eval")[0][1] == pytest.approx(by_two.of("eval")[0][1], rel=2e-2)


@pytest.mark.requires_device
def test_a_validation_interval_without_validation_data_is_reported(hf_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="ttml.jobs"):
        run_job(
            TrainingJob(dataset=InMemoryProvider(examples(8, seed=0))), job_config(hf_dir, max_steps=1, eval_every=1)
        )
    assert "the data has no validation examples: the run won't validate" in caplog.text


@pytest.mark.requires_device
def test_a_callback_failure_reaches_on_train_error_and_skips_on_train_end(hf_dir, expect_error):
    class Fails(JobCallback):
        def on_step_end(self, trainer, step, *args, **kwargs):
            if step == 2:
                raise RuntimeError("cancelled at step 2")

    record = Record()
    job = TrainingJob([Fails(), record], dataset=provider())
    try:
        job.setup(job_config(hf_dir))
        with expect_error(RuntimeError, "cancelled at step 2"):
            job.train()
        assert ("train_error", "cancelled at step 2") in record.events and ("end",) not in record.events
    finally:
        job.cleanup()
        job.cleanup()


@pytest.mark.requires_device
def test_one_training_job_runs_one_config_after_another(hf_dir):
    record = Record()
    job = TrainingJob([record], dataset=provider())
    run_job(job, job_config(hf_dir, max_steps=1))
    run_job(job, job_config(hf_dir, lora=False, max_steps=1))
    assert record.events.count(("end",)) == 2


@pytest.mark.requires_device
@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_run_is_the_trainer_built_by_hand(hf_dir, accumulation):
    """Full fine-tuning (including built-in loss: cross_entropy): matches a hand-built SFTTrainer bit-for-bit."""
    from sft_test_helpers import canonical_param_bytes
    from ttml.common.utils import set_seed
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.models import from_hf
    from ttml.trainers import SFTConfig, SFTTrainer

    final: dict[str, bytes] = {}
    cfg = job_config(
        hf_dir,
        lora=False,
        max_steps=2,
        eval_on_start=False,
        eval_on_end=False,
        gradient_accumulation_steps=accumulation,
    )
    if accumulation == 1:
        sft_block(cfg)["loss"] = {"type": "cross_entropy"}
    run_job(TrainingJob([KeepWeights(final)], dataset=provider()), cfg)

    ttml.open_device_mesh((1, 1))
    try:
        set_seed(0)
        built = from_hf(hf_dir, max_sequence_length=SEQ)
        loader = InMemoryDataloader(
            examples(8, seed=0),
            partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0, pad_to_max_seq_len=True),
            batch_size=2,
            shuffle=True,
            seed=0,
        )
        trainer = SFTTrainer(
            built.model,
            loader,
            None,
            SFTConfig(
                max_steps=2,
                gradient_accumulation_steps=accumulation,
                eval_interval=0,
                save_interval=0,
                disable_progress_bar=True,
            ),
            optimizer=ttml.optimizers.create_optimizer({"type": "AdamW", "lr": 1e-3}, built.model.parameters()),
            lr_lambda=lambda step: 1.0,
        )
        trainer.train()
        assert canonical_param_bytes(built.model) == final
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "precision,dtype", [(None, ttnn.bfloat16), ({"master_dtype": "float32"}, ttnn.float32)], ids=["none", "float32"]
)
def test_the_precision_block_sets_the_dtype_the_weights_train_in(hf_dir, precision, dtype):
    """``training_config.precision``, as train.py has it: the trainer applies it before it creates the optimizer."""
    cfg = job_config(hf_dir, lora=False, max_steps=1, eval_on_start=False, eval_on_end=False)
    if precision is not None:
        cfg["training_config"]["precision"] = precision
    record = Record()
    job = TrainingJob([record], dataset=provider())
    try:
        job.setup(cfg)
        stored = {t.dtype() for t in job.model.parameters().values() if t.get_requires_grad()}
        assert stored == {dtype}
        job.train()
    finally:
        job.cleanup()
    assert len(record.step_losses) == 1 and math.isfinite(record.step_losses[1]) and record.step_losses[1] > 0


@pytest.mark.requires_device
def test_gradient_checkpointing_trains_as_the_default_runner_does(hf_dir):
    """``transformer_config.runner_type: memory_efficient`` recomputes each block in the backward pass."""
    from ttml.distributed_checkpointing import canonical_parameters

    runners = {"default": ttml.models.RunnerType.Default, "memory_efficient": ttml.models.RunnerType.MemoryEfficient}
    losses: dict[str, list[float]] = {}
    final_params: dict[str, dict[str, np.ndarray]] = {}

    for runner, expected in runners.items():
        cfg = job_config(hf_dir, lora=False, max_steps=3, eval_on_start=False, eval_on_end=False)
        cfg["transformer_config"]["runner_type"] = runner
        rec = Record()
        job = TrainingJob([rec], dataset=provider())
        try:
            job.setup(cfg)
            assert job.built.base.config.runner_type == expected
            init = {k: v.astype(np.float32) for k, v in canonical_parameters(job.built.model)}
            job.train()
            after = {k: v.astype(np.float32) for k, v in canonical_parameters(job.built.model)}
        finally:
            job.cleanup()
        assert any(not np.array_equal(init[k], after[k]) for k in init), f"{runner} did not update any weight"
        losses[runner] = [rec.step_losses[step] for step, _ in rec.of("step")]
        final_params[runner] = after
    assert len(losses["memory_efficient"]) == 3
    assert all(math.isfinite(x) and x > 0 for x in losses["default"] + losses["memory_efficient"])
    assert losses["memory_efficient"] == pytest.approx(losses["default"], rel=1e-2)
    for name, ref in final_params["default"].items():
        np.testing.assert_allclose(final_params["memory_efficient"][name], ref, rtol=2e-2, atol=1e-3)


@pytest.mark.requires_device
def test_a_non_hf_model_and_qwen3_train_through_training_job(qwen3_hf_dir, registries):
    """Built-in Qwen3 and a custom non-HF ModelProvider (no model_source, exports_hf=False) train through TrainingJob."""
    from hf_io_test_helpers import QWEN3_VOCAB
    from sft_test_helpers import tiny_llama

    qwen_rec = Record()
    run_job(TrainingJob([qwen_rec], dataset=provider(vocab=QWEN3_VOCAB)), job_config(qwen3_hf_dir, max_steps=2))
    qwen_losses = [qwen_rec.step_losses[s] for s, _ in qwen_rec.of("step")]
    assert len(qwen_losses) == 2 and all(math.isfinite(x) and x > 0 for x in qwen_losses)

    class RandomLlamaProvider:
        tokenizer = None
        base_model = None
        exports_hf = False

        def __init__(self, settings, mesh):
            self.seq = settings.max_sequence_length

        def build(self):
            model = tiny_llama(num_hidden_layers=1, vocab_size=128, seq_len=self.seq)
            return BuiltModel(model=model, base=model, hf_spec=None, hf_source_dir=None)

    register_model_provider("random_llama", RandomLlamaProvider)
    non_hf = {
        "training_config": {
            "seed": 0,
            "batch_size": 2,
            "validation_batch_size": 2,
            "max_steps": 2,
            "eval_every": 0,
            "optimizer": {"type": "AdamW", "lr": 1e-3},
            "sft_config": {
                "model": {"provider": "random_llama"},
                "data": {"provider": "in_memory"},
                "eval_on_start": False,
                "eval_on_end": False,
            },
        },
        "transformer_config": {"max_sequence_length": SEQ},
    }
    rec = Record()
    run_job(TrainingJob([rec], dataset=provider()), non_hf)
    losses = [rec.step_losses[step] for step, _ in rec.of("step")]
    assert len(losses) == 2 and all(math.isfinite(x) and x > 0 for x in losses) and rec.of("end") == [()]


@pytest.mark.timeout(600)
@pytest.mark.requires_device
def test_a_data_parallel_run_trains_as_one_device_does(hf_dir, fresh_metal_env, skip_if_host_too_small):
    """Two devices with half of every batch each give the losses one device gives and keep replicas identical."""
    skip_if_host_too_small((1, 2), "a data-parallel run")
    from ttml.distributed_checkpointing import canonical_parameters

    class Losses(JobCallback):
        def __init__(self, *, check_dp_placement: bool = False) -> None:
            self.check_dp_placement = check_dp_placement
            self.train: list[float] = []
            self.val: list[float] = []
            self.rows: set[tuple[int, ...]] = set()
            self.checked_params = 0
            self.shard_counts: set[int] = set()
            self.replica_mismatches: list[str] = []
            self.final_trainable: dict[str, np.ndarray] = {}

        def on_after_forward(self, trainer, batch, loss):
            self.rows.add(tuple(shard.shape[0] for shard in ttnn.get_device_tensors(batch.input_ids.get_value())))

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

        def on_eval_end(self, trainer, step, eval_loss):
            self.val.append(eval_loss)

        def on_train_end(self, trainer):
            dp_axis = ttml.mesh().axis_index("dp") if self.check_dp_placement else None
            trainable_names: list[str] = []
            for name, param in trainer.model.parameters().items():
                if param.get_requires_grad():
                    trainable_names.append(name)
                    shards = ttnn.get_device_tensors(param.get_value())
                    self.checked_params += 1
                    self.shard_counts.add(len(shards))
                    if dp_axis is not None and ttml.sharding.shard_dim(param, dp_axis) is not None:
                        self.replica_mismatches.append(f"{name}: sharded along dp")
                    ref = ttnn.to_torch(shards[0]).float().numpy()
                    if not np.all(np.isfinite(ref)):
                        self.replica_mismatches.append(f"{name}: non-finite")
                    for other in shards[1:]:
                        if not np.array_equal(ref, ttnn.to_torch(other).float().numpy()):
                            self.replica_mismatches.append(name)
            self.final_trainable = {
                k: v.astype(np.float32) for k, v in canonical_parameters(trainer.model, trainable_names)
            }

    one, two = Losses(), Losses(check_dp_placement=True)
    run_job(TrainingJob([one], dataset=provider()), job_config(hf_dir, max_steps=3))
    cfg = {**job_config(hf_dir, max_steps=3), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    with fresh_metal_env((1, 2), what="a data-parallel run"):
        run_job(TrainingJob([two], dataset=provider()), cfg)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}
    assert one.checked_params > 0 and one.shard_counts == {1} and not one.replica_mismatches
    assert two.checked_params > 0 and two.shard_counts == {2} and not two.replica_mismatches
    assert any(np.max(np.abs(v)) > 0 for k, v in two.final_trainable.items() if "lora_B" in k)
    for name, ref in one.final_trainable.items():
        np.testing.assert_allclose(two.final_trainable[name], ref, rtol=5e-2, atol=1e-3)
    assert len(two.train) == 3 and len(two.val) == 2
    assert all(math.isfinite(x) and x > 0 for x in one.train + two.train + one.val + two.val)
    # All-reduce gradient averaging across 2 bf16 replicas accumulates ~1-2% relative drift over 3 steps.
    assert two.train == pytest.approx(one.train, rel=2e-2)
    assert two.val == pytest.approx(one.val, rel=2e-2)


@pytest.mark.timeout(600)
@pytest.mark.requires_device
def test_a_tied_llama_runs_tensor_parallel_with_auto_vocab_parallel(
    tied_hf_dir, fresh_metal_env, skip_if_host_too_small
):
    """Tied-embedding Llama (like Llama-3.2-1B) trains under enable_tp: true via auto-VocabParallel."""
    skip_if_host_too_small((1, 2), "a tensor-parallel run")
    from ttml.distributed_checkpointing import canonical_parameters

    # 3 steps so step 2's partial-gradient all-reduce on lora_A feeds into step 3's forward pass.
    one_record = Record()
    one_job = TrainingJob([one_record], dataset=provider())
    try:
        one_job.setup(job_config(tied_hf_dir, max_steps=3, eval_on_start=False, eval_on_end=False))
        trainable_names = [n for n, p in one_job.built.model.parameters().items() if p.get_requires_grad()]
        one_init = {k: v.astype(np.float32) for k, v in canonical_parameters(one_job.built.model, trainable_names)}
        one_job.train()
        one_final = {k: v.astype(np.float32) for k, v in canonical_parameters(one_job.built.model, trainable_names)}
    finally:
        one_job.cleanup()
    one_losses = [one_record.step_losses[step] for step, _ in one_record.of("step")]

    class _TpCheck(JobCallback):
        def __init__(self) -> None:
            self.sharded_checked = 0
            self.replicated_checked = 0
            self.mismatches: list[str] = []
            self.final_trainable: dict[str, np.ndarray] = {}

        def on_train_end(self, trainer):
            tp_axis = ttml.mesh().axis_index("tp")
            tp_trainable: list[str] = []
            for name, param in trainer.model.parameters().items():
                if not param.get_requires_grad():
                    continue
                shards = ttnn.get_device_tensors(param.get_value())
                sdim = ttml.sharding.shard_dim(param, tp_axis)
                tp_trainable.append(name)
                if len(shards) != 2:
                    self.mismatches.append(f"{name}: expected 2 TP shards, got {len(shards)}")
                    continue
                if "lora_B" in name:
                    self.sharded_checked += 1
                    if sdim != 2:
                        self.mismatches.append(f"{name}: expected shard dim 2, got {sdim}")
                elif "lora_A" in name:
                    self.replicated_checked += 1
                    if sdim is not None:
                        self.mismatches.append(f"{name}: expected replicated lora_A, got shard dim {sdim}")
                    ref = ttnn.to_torch(shards[0]).float().numpy()
                    other = ttnn.to_torch(shards[1]).float().numpy()
                    if not (np.all(np.isfinite(ref)) and np.array_equal(ref, other)):
                        self.mismatches.append(f"{name}: TP lora_A replicas diverged")
            self.final_trainable = {
                k: v.astype(np.float32) for k, v in canonical_parameters(trainer.model, tp_trainable)
            }

    record = Record()
    tp_check = _TpCheck()
    cfg = {
        **job_config(tied_hf_dir, max_steps=3, eval_on_start=False, eval_on_end=False),
        "device_config": {"mesh_shape": [1, 2], "enable_tp": True},
    }
    with fresh_metal_env((1, 2), what="a tensor-parallel run"):
        job = TrainingJob([record, tp_check], dataset=provider())
        try:
            job.setup(cfg)
            base = job.built.base
            assert base.config.embedding_placement == ttml.models.EmbeddingPlacement.VocabParallel
            assert isinstance(base.tok_emb, ttml.modules.VocabParallelEmbedding)
            assert base.tok_emb.weight is base.fc.weight
            tp_axis = ttml.mesh().axis_index("tp")
            assert ttml.sharding.shard_dim(base.tok_emb.weight.tensor, tp_axis) == 2
            assert len(ttnn.get_device_tensors(base.tok_emb.weight.tensor.get_value())) == 2
            job.train()
        finally:
            job.cleanup()
    tp_losses = [record.step_losses[step] for step, _ in record.of("step")]
    assert len(tp_losses) == 3 and all(math.isfinite(x) and x > 0 for x in one_losses + tp_losses)
    assert tp_check.sharded_checked > 0 and tp_check.replicated_checked > 0
    assert not tp_check.mismatches, tp_check.mismatches
    # Verify both lora_B and partial-gradient-synced lora_A actually moved from initialization and match 1-chip.
    assert any(not np.array_equal(one_init[k], tp_check.final_trainable[k]) for k in one_init if "lora_A" in k)
    assert any(np.max(np.abs(v)) > 0 for k, v in tp_check.final_trainable.items() if "lora_B" in k)
    for name, ref in one_final.items():
        np.testing.assert_allclose(tp_check.final_trainable[name], ref, rtol=5e-2, atol=1e-3)
    assert tp_losses == pytest.approx(one_losses, rel=2e-2)
    assert record.of("end") == [()]
