# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Core ``ttml.jobs.TrainingJob`` with the built-in SFT strategy: config schemas, pre-device checks, lifecycle,
error hooks, trainer parity, precision, gradient checkpointing, data parallel, and tensor parallel."""

from __future__ import annotations

import asyncio
import logging
import math
import subprocess
import sys
from functools import partial
from types import SimpleNamespace
from typing import Any

import ml_dtypes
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


def _with_sft(key: str, value: Any) -> dict:
    cfg = job_config()
    sft_block(cfg)[key] = value
    return cfg


def _with_sft_opt_nan(key: str) -> dict:
    cfg = job_config()
    if key == "loss":
        sft_block(cfg)["loss"] = {"type": "cross_entropy", "options": {"x": float("nan")}}
    else:
        sft_block(cfg).setdefault(key, {"provider": "hf"})["options"] = {"x": float("inf")}
    return cfg


@pytest.mark.parametrize(
    "cfg, pattern",
    [
        (job_config(max_steps=0), "max_steps or training_config.num_epochs"),
        (_with_sft("unknown", 1), r"sft_config\.unknown: Extra inputs"),
        ({**job_config(), "transformer_config": {"max_sequence_length": 48}}, "multiple of 32"),
        ({**job_config(), "transformer_config": {"max_seq_len": 64}}, r"transformer_config\.max_seq_len: Extra inputs"),
        (job_config(scheduler_type="cosine"), r"scheduler_type"),
        ({**job_config(), "transformer_config": {"runner_type": "fast"}}, r"runner_type"),
        (job_config(model_source=None), "model_source"),
        (job_config(model_source="   "), "model_source"),
        (job_config(optimizer={"lr": 1e-3}), r"optimizer\.type"),
        ({"training_config": {"max_steps": 2}}, "no strategy block"),
        ({"training_config": {"grpo_config": {}}}, "doesn't run GRPO yet"),
        (
            {
                **job_config(model_source="org/dummy"),
                "training_config": {**job_config()["training_config"], "grpo_config": {}},
            },
            "doesn't run GRPO yet",
        ),
        (
            {**job_config(), "device_confg": {"mesh_shape": [1, 2]}},
            r"unknown top-level config key\(s\): \['device_confg'\]",
        ),
        (
            {**job_config(), "multihost_config": {"enabled": True}},
            r"unknown top-level config key\(s\): \['multihost_config'\]",
        ),
        (job_config(multihost_config={"enabled": True}), r"multihost_config: Extra inputs"),
        (job_config(eval_interval=10), r"eval_interval: Extra inputs.*model_config(?!_path)"),
        ({**job_config(), "device_config": {"enable_dp": True}}, r"device_config\.enable_dp: Extra inputs"),
        ({**job_config(), "device_config": {"enable_tp": "false"}}, r"device_config\.enable_tp"),
        ({**job_config(), "device_config": []}, "device_config must be a mapping"),
        ({**job_config(), "transformer_config": []}, "transformer_config must be a mapping"),
        (job_config(use_clip_grad_norm=False, clip_grad_norm_max_norm=-1.0), r"clip_grad_norm_max_norm"),
        (job_config(optimizer={"type": "AdamW", "lr": float("nan")}), r"optimizer\.lr must be finite"),
        (job_config(optimizer={"type": "AdamW", "lr": ml_dtypes.bfloat16("nan")}), "must be finite"),
        (
            job_config(optimizer={"type": "MuonWithAdamW", "muon": {"lr": float("inf")}}),
            r"optimizer\.muon\.lr must be finite",
        ),
        (_with_sft_opt_nan("model"), "must be finite"),
        (_with_sft_opt_nan("data"), "must be finite"),
        (_with_sft_opt_nan("loss"), "must be finite"),
        (job_config(precision={"bad_key": "float32"}), r"precision"),
        (job_config(precision={"master_dtype": 123}), r"precision"),
        (job_config(precision="float32"), r"precision"),
        (
            {"training_config": {"max_steps": 1, "optimizer": {"type": "AdamW"}, "sft_config": None}},
            r"sft_config.*dictionary",
        ),
        (_with_sft("lora", {"r": 4, "alpha": 8, "target_modules": {"q_proj"}}), "sequence of projection names"),
        ({**job_config(), "device_config": {"fsdp_replicate_params": {"embed"}}}, "sequence of regex patterns"),
    ],
    ids=[
        "zero_max_steps",
        "unknown_sft_key",
        "seq_not_mult_32",
        "unknown_transformer_key",
        "bad_scheduler",
        "bad_runner",
        "missing_model_source",
        "blank_model_source",
        "missing_optimizer_type",
        "no_strategy_block",
        "grpo_only",
        "grpo_with_sft",
        "unknown_top_level_key",
        "top_level_multihost_unknown",
        "training_multihost_unknown",
        "unknown_training_key_alias",
        "unknown_device_key",
        "string_bool_enable_tp",
        "list_device_config",
        "list_transformer_config",
        "negative_clip_norm",
        "nan_optimizer_lr",
        "bf16_nan_optimizer_lr",
        "inf_nested_optimizer_lr",
        "inf_model_options",
        "inf_data_options",
        "nan_loss_options",
        "unknown_precision_key",
        "bad_precision_dtype",
        "string_precision",
        "null_sft_config",
        "set_lora_targets",
        "set_fsdp_patterns",
    ],
)
def test_invalid_config_is_refused(cfg, pattern, expect_error):
    with expect_error(ValueError, pattern):
        read_config(cfg)


def test_config_null_defaults_and_non_hf_model_source(registries):
    # Registered non-HF provider accepts model_source=None without opening a device.
    class _CustomModel:
        Options = EmptyOptions

    register_model_provider("custom_non_hf", _CustomModel)
    non_hf_cfg = job_config(model_source=None, lora=False)
    sft_block(non_hf_cfg)["model"] = {"provider": "custom_non_hf"}
    assert read_config(non_hf_cfg, has_dataset=True).model.name is None

    # Explicit null caps and null-as-default YAML fields fall back to defaults.
    epochs_only = read_config(job_config(max_steps=None, num_epochs=2), has_dataset=True)
    assert epochs_only.run.max_steps is None and epochs_only.run.num_epochs == 2
    steps_only = read_config(job_config(max_steps=3, num_epochs=None), has_dataset=True)
    assert steps_only.run.max_steps == 3 and steps_only.run.num_epochs is None
    assert read_config({**job_config(), "device_config": None}, has_dataset=True).device.mesh_shape == [1, 1]
    assert read_config({**job_config(), "device_config": {"moe_axis": None}}, has_dataset=True).device.moe_axis == -1

    null_defaults = job_config(
        scheduler_type=None,
        use_clip_grad_norm=None,
        warmup_ratio=None,
        min_lr_ratio=None,
        lr_schedule_steps=None,
    )
    null_defaults["transformer_config"]["max_sequence_length"] = None
    parsed_nulls = read_config(null_defaults, has_dataset=True)
    assert parsed_nulls.run.scheduler_type == "identity" and parsed_nulls.run.max_grad_norm == 0.0
    assert parsed_nulls.run.warmup_ratio == pytest.approx(0.1) and parsed_nulls.run.min_lr_ratio == pytest.approx(0.01)
    assert parsed_nulls.run.lr_schedule_steps == 0 and parsed_nulls.model.max_sequence_length == 128

    norm_dev = read_config(
        {**job_config(), "device_config": {"mesh_shape": (1, 2), "enable_ddp": True, "device_ids": (0, 1)}},
        has_dataset=True,
    ).device
    assert norm_dev.mesh_shape == [1, 2] and norm_dev.device_ids == [0, 1]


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
    settings = read_config(minimal, has_dataset=True)
    assert (settings.run.seed, settings.data.batch_size, settings.data.validation_batch_size) == (42, 64, 64)
    assert (settings.run.eval_interval, settings.run.gradient_accumulation_steps, settings.run.max_grad_norm) == (
        200,
        1,
        0.0,
    )
    assert settings.model.max_sequence_length == 128 and settings.model.runner_type is None
    assert (
        read_config(
            job_config(use_clip_grad_norm=True, clip_grad_norm_max_norm=0.5), has_dataset=True
        ).run.max_grad_norm
        == 0.5
    )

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
    model = read_config(from_file, has_dataset=True).model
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
        job_config(
            max_steps=10, scheduler_type="warmup_linear", warmup_steps=2, min_lr_ratio=0.1, lr_schedule_steps=20
        ),
        has_dataset=True,
    ).run
    sched_10 = read_config(
        job_config(max_steps=10, scheduler_type="warmup_linear", warmup_steps=2, min_lr_ratio=0.1, lr_schedule_steps=0),
        has_dataset=True,
    ).run
    fn_20, fn_10 = lr_lambda(sched_20, total_steps=10), lr_lambda(sched_10, total_steps=10)
    assert fn_20(0) == pytest.approx(0.5) and fn_20(1) == pytest.approx(1.0)
    assert fn_10(9) == pytest.approx(0.2125) and fn_20(9) > fn_10(9) and fn_20(20) == pytest.approx(0.1)


# ── Device-free: pre-device checks, parallelisms, registries, lifecycle ──


def test_unsupported_parallelisms_and_cp_keys_refused_before_cpp_device_config(tmp_path, expect_error):
    """CP, FSDP, SP, MoE EP, multihost, and multi-device without parallelism raise ValueError before C++ DeviceConfig."""
    assert (
        read_config(
            {**job_config(), "device_config": {"enable_cp": False, "cp_reuse_forward_kv": False}},
            has_dataset=True,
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
            read_config({**job_config(), "device_config": dc}, has_dataset=True)


def test_multi_rank_context_and_mpi_env_are_refused(monkeypatch, expect_error):
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config(), has_dataset=True)

    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)
    monkeypatch.delenv("TT_METAL_MPI_INIT", raising=False)
    for var in (
        "OMPI_COMM_WORLD_SIZE",
        "PMIX_SIZE",
        "SLURM_NTASKS",
        "PMI_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "PMIX_RANK",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config(), has_dataset=True)
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE")
    # srun --mpi=pmix -n 2 sets PMIX_RANK + SLURM_NTASKS without PMIX_SIZE: refuse both rank 0 and rank 1.
    monkeypatch.setenv("PMIX_RANK", "0")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config(), has_dataset=True)
    monkeypatch.delenv("SLURM_NTASKS")
    monkeypatch.setenv("PMIX_RANK", "1")
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(job_config(), has_dataset=True)
    monkeypatch.setenv("TT_METAL_MPI_INIT", "never")
    assert read_config(job_config(), has_dataset=True).run.max_steps == 4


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
    # Shared ttml.formats.hf.resolve_hf_dir supports allow_patterns and custom downloaders, and GRPO's
    # resolve_model_source allows a local directory whose path matches a PINNED_REVISIONS key when revision=None.
    from ttml.formats.hf import resolve_hf_dir as hf_resolve_hf_dir
    from ttml.trainers.grpo_trainer import grpo_ttml_model

    dl_calls: list[tuple[str, object]] = []
    assert (
        hf_resolve_hf_dir("org/custom", "rev2", downloader=lambda repo, rev: (dl_calls.append((repo, rev)), "ok")[1])
        == "ok"
    )
    assert dl_calls == [("org/custom", "rev2")]
    seen_hub.clear()
    assert hf_resolve_hf_dir("org/cfg_only", allow_patterns=("*.json",)) == str(hf_dir)
    assert seen_hub == [{"repo_id": "org/cfg_only", "revision": None, "allow_patterns": ["*.json"]}]

    pinned_id = next(iter(grpo_ttml_model.PINNED_REVISIONS))
    local_pinned = tmp_path / pinned_id
    local_pinned.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert grpo_ttml_model.resolve_model_source(pinned_id) == pinned_id
    with expect_error(ValueError, "is a local directory"):
        grpo_ttml_model.resolve_model_source(pinned_id, revision="explicit-rev")
    grpo_dl: list[tuple] = []
    monkeypatch.setattr(grpo_ttml_model, "_download_hf_repo", lambda *args: (grpo_dl.append(args), "hub-dir")[1])
    assert grpo_ttml_model.resolve_model_source("unpinned/repo") == "hub-dir"
    assert grpo_ttml_model.resolve_model_source("unpinned/repo", revision="rev3") == "hub-dir"
    assert grpo_dl == [("unpinned/repo",), ("unpinned/repo", "rev3")]

    # Finite NumPy / bf16 scalars and tuples in OptimizerBlock are coerced to native Python types for C++ YAML.
    coerced = read_config(
        job_config(
            hf_dir,
            optimizer={
                "type": "AdamW",
                "lr": np.float32(1e-4),
                "weight_decay": ml_dtypes.bfloat16(0.01),
                "amsgrad": np.bool_(True),
                "param_groups": ({"modules": ("tok_emb",), "lr": np.float64(2e-4)},),
            },
        ),
        has_dataset=True,
    ).optimizer
    assert type(coerced["lr"]) is float and np.isclose(coerced["lr"], 1e-4)
    assert type(coerced["weight_decay"]) is float
    assert type(coerced["amsgrad"]) is bool and coerced["amsgrad"] is True
    assert isinstance(coerced["param_groups"], list) and isinstance(coerced["param_groups"][0]["modules"], list)
    assert type(coerced["param_groups"][0]["lr"]) is float

    # Unsupported Python types, non-string nested keys, and out-of-range ints are rejected pre-device for built-in C++
    # optimizers instead of silently becoming YAML nulls or escaping as raw nanobind TypeErrors.
    from decimal import Decimal

    from ttml.jobs.config import check_optimizer

    for bad_opt, pat in [
        ({"type": "AdamW", "lr": Decimal("1e-4")}, "unsupported value type Decimal"),
        ({"type": "AdamW", "param_groups": {"gamma"}}, "unsupported value type set"),
        ({"type": "AdamW", "lr": np.array(1e-4)}, "unsupported value type ndarray"),
        ({"type": "AdamW", "param_groups": [{1: 0.0, "modules": ["gamma"]}]}, "keys must be strings"),
        ({"type": "MuonComposite", "ns_steps": 10**30}, "out of int64 range"),
    ]:
        with expect_error(ValueError, pat):
            check_optimizer(bad_opt)
    assert _hf_tokenizer(str(hf_dir)) is None
    tok_dir = tmp_path / "with_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda d: ("loaded", d))
    assert _hf_tokenizer(str(tok_dir)) == ("loaded", str(tok_dir))

    # Unknown dataset / model / optimizer / loss fail immediately in read_config() (zero I/O, zero device).
    cfg_bad_data = job_config(hf_dir)
    sft_block(cfg_bad_data)["data"] = {"provider": "unknown_data"}
    with expect_error(ValueError, "no dataset provider named 'unknown_data'"):
        read_config(cfg_bad_data)
    refused_before_device(
        cfg_bad_data, ValueError, "no dataset provider named 'unknown_data'", expect_error, dataset=None
    )
    cfg_bad_model = job_config(hf_dir)
    sft_block(cfg_bad_model)["model"] = {"provider": "unknown_model"}
    with expect_error(ValueError, "no model provider named 'unknown_model'"):
        read_config(cfg_bad_model, has_dataset=True)
    refused_before_device(cfg_bad_model, ValueError, "no model provider named 'unknown_model'", expect_error)
    with expect_error(ValueError, "not an optimizer"):
        read_config(job_config(hf_dir, optimizer={"type": "Lion", "lr": 1e-3}), has_dataset=True)
    refused_before_device(
        job_config(hf_dir, optimizer={"type": "Lion", "lr": 1e-3}), ValueError, "not an optimizer", expect_error
    )
    with expect_error(ValueError, r"Unknown AdamW optimizer option\(s\): learning_rate"):
        read_config(job_config(hf_dir, optimizer={"type": "AdamW", "learning_rate": 2.0e-5}), has_dataset=True)
    refused_before_device(
        job_config(hf_dir, optimizer={"type": "AdamW", "learning_rate": 2.0e-5}),
        ValueError,
        r"Unknown AdamW optimizer option\(s\): learning_rate",
        expect_error,
    )
    cfg_bad_loss = job_config(hf_dir)
    sft_block(cfg_bad_loss)["loss"] = {"type": "focal"}
    with expect_error(ValueError, "no loss named 'focal'"):
        read_config(cfg_bad_loss, has_dataset=True)
    refused_before_device(cfg_bad_loss, ValueError, "no loss named 'focal'", expect_error)

    # Static placement checks reject bad embedding_placement directly in read_config() (no Hub download).
    monkeypatch.setattr(
        "ttml.jobs.model.resolve_hf_dir",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolve_hf_dir must not run before placement check")),
    )
    cfg_no_tp = job_config("org/unreached")
    cfg_no_tp["transformer_config"]["embedding_placement"] = "vocab_parallel"
    with expect_error(ValueError, "requires device_config.enable_tp: true"):
        read_config(cfg_no_tp, has_dataset=True)
    refused_before_device(cfg_no_tp, ValueError, "requires device_config.enable_tp: true", expect_error)
    cfg_qwen_place = {**job_config("org/unreached"), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}}
    cfg_qwen_place["transformer_config"].update(model_type="qwen3", embedding_placement="vocab_parallel")
    with expect_error(ValueError, "only supported for 'llama' models"):
        read_config(cfg_qwen_place, has_dataset=True)
    refused_before_device(cfg_qwen_place, ValueError, "only supported for 'llama' models", expect_error)
    monkeypatch.undo()

    # Non-string entries inside param_groups[*].modules are rejected pre-device (not coerced to "0"/"true").
    for bad_mod in (0, True):
        with expect_error(ValueError, "must be a string"):
            read_config(
                job_config(hf_dir, optimizer={"type": "AdamW", "param_groups": [{"modules": [bad_mod]}]}),
                has_dataset=True,
            )

    # Python-registered optimizers reject unsupported param_groups / weight_decay_skip_1d right in read_config(),
    # while treating param_groups: None as unset (matching built-in C++ optimizers).
    py_reg = getattr(ttml.optimizers, "_py_optimizer_registry", {})
    ttml.optimizers.register_optimizer("_JobsTestPyOpt", lambda cfg, params: None)
    try:
        for bad_py_opt, pat in [
            ({"type": "_JobsTestPyOpt", "param_groups": [{"modules": ["tok_emb"], "lr": 1e-4}]}, "param_groups"),
            ({"type": "_JobsTestPyOpt", "weight_decay_skip_1d": True}, "weight_decay_skip_1d"),
        ]:
            with expect_error(ValueError, pat):
                read_config(job_config(hf_dir, optimizer=bad_py_opt), has_dataset=True)
        assert read_config(
            job_config(hf_dir, optimizer={"type": "_JobsTestPyOpt", "param_groups": None}), has_dataset=True
        ).optimizer == {"type": "_JobsTestPyOpt", "param_groups": None}
    finally:
        py_reg.pop("_JobsTestPyOpt", None)

    # TP head divisibility, tied-Llama auto-VocabParallel, and DP batch divisibility (checked at read_config()).
    bad_tp = {**job_config(hf_dir), "device_config": {"mesh_shape": [1, 4], "enable_tp": True}}
    refused_before_device(bad_tp, ValueError, "key/value heads must be divisible by TP size", expect_error)
    tied_tp = read_config(
        {**job_config(tied_hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}},
        has_dataset=True,
    )
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import build_model_provider

    assert build_model_provider(tied_tp.model, plan_mesh(tied_tp.device)).spec.config.embedding_placement == (
        ttml.models.EmbeddingPlacement.VocabParallel
    )
    bad_dp = {**job_config(hf_dir, batch_size=3), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    with expect_error(ValueError, "must divide by the 2 data-parallel devices"):
        read_config(bad_dp, has_dataset=True)
    refused_before_device(bad_dp, ValueError, "must divide by the 2 data-parallel devices", expect_error)
    bad_val_dp = {
        **job_config(hf_dir, batch_size=2, validation_batch_size=3),
        "device_config": {"mesh_shape": [1, 2], "enable_ddp": True},
    }
    with expect_error(ValueError, "validation_batch_size.*must divide by the 2"):
        read_config(bad_val_dp, has_dataset=True)
    refused_before_device(bad_val_dp, ValueError, "validation_batch_size.*must divide by the 2", expect_error)
    # Qwen3 refuses TP pre-device.
    qwen_tp = {**job_config(qwen3_hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}}
    refused_before_device(qwen_tp, ValueError, "no tensor parallel", expect_error)


def test_registry_requires_strict_options_and_passes_parsed_block(hf_dir, registries, expect_error):
    from ttml.jobs.data import DataSettings, build_dataset_provider
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import HfModelProvider, ModelSettings, build_model_provider, check_model_options

    # Built-in HfModelProvider declares Options = EmptyOptions; subclasses receive parsed Options with defaults.
    assert HfModelProvider.Options is EmptyOptions
    with expect_error(ValueError, r"model\.options\.bad: Extra inputs"):
        check_model_options(ModelSettings(provider="hf", name="org/m", max_sequence_length=32, options={"bad": 1}))

    class _SubOpts(Block):
        tag: str = "default_tag"

    class _SubHf(HfModelProvider):
        Options = _SubOpts

        def __init__(self, settings, mesh):
            assert isinstance(settings.options, _SubOpts)
            self.tag = settings.options.tag
            super().__init__(settings, mesh)

    register_model_provider("sub_hf", _SubHf)
    mesh = plan_mesh(read_config(job_config(hf_dir), has_dataset=True).device)
    sub_default = ModelSettings(provider="sub_hf", name=str(hf_dir), max_sequence_length=32, options={})
    assert build_model_provider(sub_default, mesh).tag == "default_tag"
    sub_v1 = ModelSettings(provider="sub_hf", name=str(hf_dir), max_sequence_length=32, options={"tag": "v1"})
    assert build_model_provider(sub_v1, mesh).tag == "v1"

    # Registry.register requires a strict Block Options schema (rejects missing/None, plain BaseModel, non-model).
    with expect_error(TypeError, "must declare an Options schema"):
        register_dataset_provider("no_opts", lambda opts, tok, seq: provider())

    def _none_opts(opts, tok, seq):
        return provider()

    _none_opts.Options = None  # type: ignore[attr-defined]
    with expect_error(TypeError, "must declare an Options schema"):
        register_dataset_provider("none_opts", _none_opts)

    class _PlainOpts(BaseModel):
        x: int = 1

    class _ForbidNanOpts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: float = 1.0

    for bad_schema, pat in [
        (_PlainOpts, "extra='forbid'"),
        (_ForbidNanOpts, "allow_inf_nan=False"),
        ({"x": int}, "ttml.jobs.Block subclass"),
    ]:
        fn = lambda opts, tok, seq: provider()
        fn.Options = bad_schema  # type: ignore[attr-defined]
        with expect_error(TypeError, pat):
            register_dataset_provider("bad_opts", fn)

    # Dataset factory receives parsed Options instance with defaults populated; unknown keys fail pre-device.
    seen_opts: list[Any] = []

    class _GoodOpts(Block):
        limit: int = 7

    def _good_factory(opts, tok, seq):
        seen_opts.append(opts)
        return provider()

    _good_factory.Options = _GoodOpts  # type: ignore[attr-defined]
    register_dataset_provider("good_opts", _good_factory)
    build_dataset_provider(
        DataSettings(provider="good_opts", batch_size=2, validation_batch_size=2, options={}), None, 32
    )
    assert len(seen_opts) == 1 and isinstance(seen_opts[0], _GoodOpts) and seen_opts[0].limit == 7

    cfg_bad = job_config()
    sft_block(cfg_bad)["data"] = {"provider": "good_opts", "options": {"typo": 1}}
    refused_before_device(cfg_bad, ValueError, r"data\.options\.typo: Extra inputs", expect_error, dataset=None)


def test_pre_device_vocab_and_pad_token_validation(hf_dir, registries, expect_error):
    from ttml.jobs.strategies.sft import _pad_token_id

    # Invalid pad/eos token IDs and out-of-vocabulary tokens are refused before opening a device.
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
            tokenizer.pad_token_id = 64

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


def test_build_trainer_wires_schedule_clipping_eval_and_loss(hf_dir, registries, monkeypatch, expect_error):
    """Device-free check that build_trainer forwards lr_lambda, max_grad_norm, eval_interval, precision, and loss."""
    from dataclasses import replace as dc_replace

    from ttml.jobs import LossSettings
    from ttml.jobs.data import Examples
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.strategies.sft import build_trainer

    # Built-in cross_entropy refuses extra options and selects SFTTrainer's own default loss (compute_loss_func=None).
    cfg_bad_ce = job_config(hf_dir)
    sft_block(cfg_bad_ce)["loss"] = {"type": "cross_entropy", "options": {"extra": 1}}
    refused_before_device(cfg_bad_ce, ValueError, r"loss\.options\.extra: Extra inputs", expect_error)

    captured: list[dict[str, Any]] = []

    def _fake_sft_trainer(model, train_loader, val_loader, sft_cfg, **kwargs):
        captured.append({"sft_cfg": sft_cfg, "val_loader": val_loader, **kwargs})
        return SimpleNamespace(sft_cfg=sft_cfg, **kwargs)

    monkeypatch.setattr("ttml.trainers.SFTTrainer", _fake_sft_trainer)

    import ttml.jobs as ttml_jobs

    assert not hasattr(ttml_jobs, "LossContext")

    class _ScaleOpts(Block):
        scale: float = 2.5

    seen_loss_opts: list[Any] = []
    custom_fn = lambda logits, batch: None

    def _scaled_loss(opts):
        seen_loss_opts.append(opts)
        return custom_fn

    _scaled_loss.Options = _ScaleOpts  # type: ignore[attr-defined]
    register_loss("scaled", _scaled_loss)

    raw = job_config(
        hf_dir,
        lora=False,
        max_steps=6,
        eval_every=2,
        use_clip_grad_norm=True,
        clip_grad_norm_max_norm=0.75,
        scheduler_type="warmup_linear",
        warmup_steps=2,
        min_lr_ratio=0.1,
        precision={"master_dtype": "float32"},
    )
    sft_block(raw)["loss"] = {"type": "scaled"}
    parsed = read_config(raw, has_dataset=True)
    built = BuiltModel(model=SimpleNamespace(), base=SimpleNamespace())
    ex = Examples(examples(4, seed=0), examples(2, seed=1), 2)
    mesh = plan_mesh(parsed.device)

    build_trainer(parsed, built, ex, mesh, None, 6, [Record()], None)
    assert len(seen_loss_opts) == 1 and isinstance(seen_loss_opts[0], _ScaleOpts) and seen_loss_opts[0].scale == 2.5
    call = captured[-1]
    assert call["sft_cfg"].eval_interval == 2 and call["sft_cfg"].max_grad_norm == pytest.approx(0.75)
    assert call["compute_loss_func"] is custom_fn
    assert call["precision"] == {"master_dtype": "float32"}
    assert call["lr_lambda"](0) == pytest.approx(0.5) and call["lr_lambda"](1) == pytest.approx(1.0)
    assert call["lr_lambda"](5) < 1.0

    # Built-in cross_entropy selects SFTTrainer's own default loss (compute_loss_func=None).
    build_trainer(dc_replace(parsed, loss=LossSettings(type="cross_entropy")), built, ex, mesh, None, 6, [], None)
    assert captured[-1]["compute_loss_func"] is None

    # A custom loss factory returning None raises TypeError.
    def _returns_none(opts):
        return None

    _returns_none.Options = EmptyOptions  # type: ignore[attr-defined]
    register_loss("returns_none", _returns_none)
    with expect_error(TypeError, "must return a callable"):
        build_trainer(dc_replace(parsed, loss=LossSettings(type="returns_none")), built, ex, mesh, None, 6, [], None)


def test_register_strategy_guards(registries, expect_error):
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
                name="s",
                config_key="k",
                read_config=lambda c: c,
                resume_identity=lambda c: {},
                prepare=None,
                build_trainer=lambda *a: None,
            )
        )
    with expect_error(TypeError, "callable resume_identity"):
        register_strategy(
            SimpleNamespace(
                name="s",
                config_key="k",
                read_config=lambda c: c,
                resume_identity=None,
                prepare=lambda c, dataset=None: None,
                build_trainer=lambda *a: None,
            )
        )
    with expect_error(ValueError, "already registered by strategy 'sft'"):
        register_strategy(
            SimpleNamespace(
                name="s2",
                config_key="sft_config",
                read_config=lambda c: c,
                resume_identity=lambda c: {},
                prepare=lambda c, dataset=None: None,
                build_trainer=lambda *a: None,
            )
        )


def test_load_examples_validation_and_truncation_warnings(caplog, expect_error):
    from ttml.jobs.data import DataSettings, load_examples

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

    # Examples exceeding max_sequence_length (and those keeping zero scored labels after truncation) log a warning.
    long_prov = InMemoryProvider(
        [
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, -100, -100, 5]},  # truncated, 0 scored labels kept
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},  # truncated, keeps scored labels
        ]
    )
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.data"):
        load_examples(long_prov, ds, max_sequence_length=4)
    assert "2 of 2 examples exceed transformer_config.max_sequence_length (4)" in caplog.text
    assert "1 keep no scored labels after truncation" in caplog.text

    # Mixed split (1 truncated with scored labels + 1 short with all -100 labels) does not blame truncation for the
    # short un-truncated example.
    caplog.clear()
    mixed_prov = InMemoryProvider(
        [
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},
            {"input_ids": [1, 2], "labels": [-100, -100]},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.data"):
        load_examples(mixed_prov, ds, max_sequence_length=4)
    assert "1 of 2 examples exceed transformer_config.max_sequence_length (4) and will be truncated" in caplog.text
    assert "keep no scored labels after truncation" not in caplog.text
    assert "1 of 2 examples have no scored labels (all labels are -100)" in caplog.text

    obj_val = np.empty(2, dtype=object)
    obj_val[0] = {"input_ids": [1, 2], "labels": [1, 2]}
    obj_val[1] = {"input_ids": [3, 4], "labels": [3, 4]}
    obj_prov = SimpleNamespace(train_examples=lambda: list(obj_val), validation_examples=lambda: obj_val)
    assert len(load_examples(obj_prov, ds).validation) == 2
    empty_obj_val = np.empty(0, dtype=object)
    assert (
        load_examples(
            SimpleNamespace(train_examples=lambda: list(obj_val), validation_examples=lambda: empty_obj_val), ds
        ).validation
        is None
    )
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


def test_training_job_lifecycle_error_hooks_grad_mode_and_asyncio_cleanup(registries, caplog, expect_error):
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

        def resume_identity(self, cfg):
            return {}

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
            class _FakeTrainer:
                def train(_self):
                    grad_modes_seen.append(ttml.autograd.AutoContext.get_instance().get_gradient_mode())
                    events.append("train")
                    if self.fail_train:
                        raise RuntimeError("train exploded")

            return _FakeTrainer()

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

    fake_cfg = {"training_config": {"fake_config": {}}}
    strat = _FakeStrategy()
    register_strategy(strat)
    record = Record()
    job = TrainingJob([_RuntimeErrCb(), _SysExitCb(), _PlainCb(), record])
    with expect_error(RuntimeError, "setup\\(config\\) must succeed before train"):
        job.train()
    with expect_error(ValueError, "config must be a mapping"):
        job.setup(SimpleNamespace(strategy="fake"))  # type: ignore[arg-type]

    # Stale GradMode.DISABLED is flipped to ENABLED during the job and restored on cleanup().
    ctx = ttml.autograd.AutoContext.get_instance()
    orig_mode = ctx.get_gradient_mode()
    ctx.set_gradient_mode(ttml.autograd.GradMode.DISABLED)
    try:
        events.clear()
        job.setup(fake_cfg)
        job.setup(fake_cfg)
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
            job.setup(fake_cfg)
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
                job.setup(fake_cfg)
                job.train()
            finally:
                job.cleanup()
    assert events == ["open", "train", "train_err_cb", "train_sysexit_cb", "close"]
    assert record.events == [("train_error", "train exploded")]
    assert "mesh.close() failed during cleanup" in caplog.text

    strat.fail_train = False
    job.setup(fake_cfg)
    with expect_error(OSError, "wedged device on close"):
        job.cleanup()

    # Auto-cleanup inside setup() called from an except handler must NOT swallow a mesh.close() failure.
    events.clear()
    job.setup(fake_cfg)
    with expect_error(OSError, "wedged device on close"):
        try:
            raise RuntimeError("outer failure")
        except RuntimeError:
            job.setup(fake_cfg)
    assert events == ["open", "close", "runtime_err_cb", "sysexit_cb"]
    fail_close = False

    # asyncio.to_thread(job.cleanup) after a failed train() must not clear the caller coroutine's frames.
    strat.fail_train = True
    async_job = TrainingJob()

    async def _run_in_service() -> str:
        caller_local = "intact"
        try:
            await asyncio.to_thread(async_job.setup, fake_cfg)
            await asyncio.to_thread(async_job.train)
        except RuntimeError:
            await asyncio.to_thread(async_job.cleanup)
            return caller_local
        raise AssertionError("expected RuntimeError")

    assert asyncio.run(_run_in_service()) == "intact"

    # Chained failure when a service tries a fallback config inside an except block must also leave caller frames intact.
    async def _run_fallback_in_service() -> str:
        caller_local = "fallback_intact"
        try:
            try:
                await asyncio.to_thread(async_job.setup, fake_cfg)
                await asyncio.to_thread(async_job.train)
            except RuntimeError:
                await asyncio.to_thread(async_job.setup, fake_cfg)
                await asyncio.to_thread(async_job.train)
        except RuntimeError:
            await asyncio.to_thread(async_job.cleanup)
            return caller_local
        raise AssertionError("expected RuntimeError")

    assert asyncio.run(_run_fallback_in_service()) == "fallback_intact"

    # KeyboardInterrupt in an error hook still propagates out of _fire() AND its frames are cleared before mesh.close().
    import weakref

    class _CtrlCCb(JobCallback):
        def on_setup_error(self, job, exc):
            raise KeyboardInterrupt("ctrl-c")

        def on_train_error(self, trainer, exc):
            raise KeyboardInterrupt("ctrl-c-train")

    strat.fail_train = False
    strat.fail_build = True
    kb_job = TrainingJob([_CtrlCCb()])
    with expect_error(KeyboardInterrupt, "ctrl-c"):
        kb_job.setup(fake_cfg)
    kb_job.cleanup()

    strat.fail_build = False
    strat.fail_train = True
    kb_train_job = TrainingJob([_CtrlCCb()])
    kb_train_job.setup(fake_cfg)
    trainer_ref = weakref.ref(kb_train_job.trainer)
    built_ref = weakref.ref(kb_train_job.built)
    alive_at_close: list[tuple[bool, bool]] = []
    orig_close = kb_train_job._mesh.close

    def _check_collected_close():
        alive_at_close.append((trainer_ref() is not None, built_ref() is not None))
        orig_close()

    kb_train_job._mesh.close = _check_collected_close
    with expect_error(KeyboardInterrupt, "ctrl-c-train"):
        kb_train_job.train()
    kb_train_job.cleanup()
    assert alive_at_close == [(False, False)]

    # Fused / specialized strategy returning PreparedRun(..., model_provider=None) skips model_provider.build().
    seen_built: list[Any] = []

    class _FusedStrategy:
        name = "fused"
        config_key = "fused_config"

        def read_config(self, cfg):
            return SimpleNamespace(strategy="fused")

        def prepare(self, cfg, *, dataset=None):
            from ttml.jobs import PreparedRun

            return PreparedRun(strategy=self, config=cfg, seed=0, mesh=_FakeMesh(), model_provider=None)

        def build_trainer(self, prepared, built, callbacks):
            seen_built.append(built)

            class _FusedTrainer:
                def train(_self):
                    events.append("fused_train")

            return _FusedTrainer()

    register_strategy(_FusedStrategy())
    events.clear()
    fused_job = TrainingJob()
    fused_job.setup({"training_config": {"fused_config": {}}})
    assert fused_job.built is None and fused_job.model is None and fused_job.tokenizer is None
    assert seen_built == [None]
    fused_job.train()
    fused_job.cleanup()
    assert events == ["open", "fused_train", "close"]

    # read_config(..., has_dataset=True) works with 1-arg, has_dataset-aware, and **kwargs custom strategies.
    assert read_config({"training_config": {"fused_config": {}}}, has_dataset=True).strategy == "fused"

    class _KwDatasetStrategy:
        name = "kw_ds"
        config_key = "kw_ds_config"

        def read_config(self, cfg, *, has_dataset=False):
            return SimpleNamespace(strategy="kw_ds", has_dataset=has_dataset)

        def prepare(self, cfg, *, dataset=None):
            return PreparedRun(strategy=self, config=cfg, seed=0, mesh=_FakeMesh(), model_provider=None)

        def build_trainer(self, prepared, built, callbacks):
            return SimpleNamespace(train=lambda: None)

    class _VarKwStrategy:
        name = "varkw_ds"
        config_key = "varkw_ds_config"

        def read_config(self, cfg, **kwargs):
            return SimpleNamespace(strategy="varkw_ds", kwargs=kwargs)

        def prepare(self, cfg, *, dataset=None):
            return PreparedRun(strategy=self, config=cfg, seed=0, mesh=_FakeMesh(), model_provider=None)

        def build_trainer(self, prepared, built, callbacks):
            return SimpleNamespace(train=lambda: None)

    register_strategy(_KwDatasetStrategy())
    register_strategy(_VarKwStrategy())
    assert read_config({"training_config": {"kw_ds_config": {}}}, has_dataset=True).has_dataset is True
    assert read_config({"training_config": {"kw_ds_config": {}}}, has_dataset=False).has_dataset is False
    assert read_config({"training_config": {"varkw_ds_config": {}}}, has_dataset=True).kwargs == {"has_dataset": True}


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


def _assert_weight_deltas_match(
    ref_init: dict[str, np.ndarray],
    ref_final: dict[str, np.ndarray],
    got_init: dict[str, np.ndarray],
    got_final: dict[str, np.ndarray],
    *,
    max_rel_l2: float,
) -> float:
    """Compare parameter updates (final - init) via relative L2; returns the largest measured relative L2 error."""
    worst = 0.0
    moved_any = False
    for name in ref_init:
        d_ref = ref_final[name] - ref_init[name]
        d_got = got_final[name] - got_init[name]
        ref_norm = float(np.linalg.norm(d_ref))
        if ref_norm == 0.0:
            assert float(np.linalg.norm(d_got)) == 0.0, f"{name}: unexpected non-zero update"
            continue
        moved_any = True
        rel_l2 = float(np.linalg.norm(d_got - d_ref) / ref_norm)
        worst = max(worst, rel_l2)
        assert rel_l2 <= max_rel_l2, f"{name}: weight-delta rel_l2={rel_l2:.4f} > {max_rel_l2}"
    assert moved_any, "no parameter moved during training"
    return worst


@pytest.mark.requires_device
def test_gradient_checkpointing_trains_as_the_default_runner_does(hf_dir):
    """``transformer_config.runner_type: memory_efficient`` recomputes each block in the backward pass."""
    from ttml.distributed_checkpointing import canonical_parameters

    runners = {"default": ttml.models.RunnerType.Default, "memory_efficient": ttml.models.RunnerType.MemoryEfficient}
    losses: dict[str, list[float]] = {}
    inits: dict[str, dict[str, np.ndarray]] = {}
    finals: dict[str, dict[str, np.ndarray]] = {}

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
        losses[runner] = [rec.step_losses[step] for step, _ in rec.of("step")]
        inits[runner], finals[runner] = init, after
    assert len(losses["memory_efficient"]) == 3
    assert all(math.isfinite(x) and x > 0 for x in losses["default"] + losses["memory_efficient"])
    assert losses["memory_efficient"] == pytest.approx(losses["default"], rel=1e-2)
    _assert_weight_deltas_match(
        inits["default"], finals["default"], inits["memory_efficient"], finals["memory_efficient"], max_rel_l2=0.15
    )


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
        Options = EmptyOptions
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
            self.init_trainable: dict[str, np.ndarray] = {}
            self.final_trainable: dict[str, np.ndarray] = {}

        def on_train_begin(self, trainer):
            names = [n for n, p in trainer.model.parameters().items() if p.get_requires_grad()]
            self.init_trainable = {k: v.astype(np.float32) for k, v in canonical_parameters(trainer.model, names)}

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
    dp_delta_err = _assert_weight_deltas_match(
        one.init_trainable, one.final_trainable, two.init_trainable, two.final_trainable, max_rel_l2=0.15
    )
    logging.getLogger(__name__).info("DP max weight-delta rel_l2: %.4f", dp_delta_err)
    assert len(two.train) == 3 and len(two.val) == 2
    assert all(math.isfinite(x) and x > 0 for x in one.train + two.train + one.val + two.val)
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
    # Use fp32 master weights and epsilon=1e-2 so 1-chip vs 2-chip TP weight deltas measure TP parity instead of
    # AdamW's step-1/2 g/(|g|+1e-8) ~ sign(g) discontinuity amplifying <1% near-zero bf16 gradient sign flips into
    # ~20% lora_B / ~35% lora_A delta error (and so partial-gradient scale errors are not masked by sign normalization).
    tp_base_cfg = job_config(
        tied_hf_dir,
        max_steps=3,
        optimizer={"type": "AdamW", "lr": 1e-2, "epsilon": 1e-2},
        precision={"master_dtype": "float32"},
        eval_on_start=False,
        eval_on_end=False,
    )
    one_record = Record()
    one_job = TrainingJob([one_record], dataset=provider())
    try:
        one_job.setup(tp_base_cfg)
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
            self.init_trainable: dict[str, np.ndarray] = {}
            self.final_trainable: dict[str, np.ndarray] = {}

        def on_train_begin(self, trainer):
            names = [n for n, p in trainer.model.parameters().items() if p.get_requires_grad()]
            self.init_trainable = {k: v.astype(np.float32) for k, v in canonical_parameters(trainer.model, names)}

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
        **tp_base_cfg,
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
    # Verify both lora_B and partial-gradient-synced lora_A actually moved and their weight deltas match 1-chip.
    assert any(not np.array_equal(one_init[k], tp_check.final_trainable[k]) for k in one_init if "lora_A" in k)
    assert any(np.max(np.abs(v)) > 0 for k, v in tp_check.final_trainable.items() if "lora_B" in k)
    tp_delta_err = _assert_weight_deltas_match(
        one_init, one_final, tp_check.init_trainable, tp_check.final_trainable, max_rel_l2=0.15
    )
    logging.getLogger(__name__).info("TP max weight-delta rel_l2: %.4f", tp_delta_err)
    assert tp_losses == pytest.approx(one_losses, rel=2e-2)
    assert record.of("end") == [()]
