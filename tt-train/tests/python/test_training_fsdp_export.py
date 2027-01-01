# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.jobs`` at scale: a full fine-tune sharded with FSDP, and its ``tt`` checkpoints exported on the host with no
device (``ttml.jobs.export`` -> HuggingFace model for full fine-tunes, PEFT adapter for LoRA runs)."""

from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from jobs_test_helpers import (
    assert_weight_deltas_match,
    job_config as _config,
    provider as _provider,
    run_job as _run,
    sft_block as _sft,
    write_minimal_dcp_state as _write_minimal_dcp_state,
)
from llama_safetensors_helpers import assert_same_tensors, hf_llama, read_safetensors_dir
from lora_test_helpers import assert_same_adapter_dir
from ttml.jobs import JobCallback, TrainingJob, export_training_checkpoint, read_config
from ttml.jobs.export import main


pytest.importorskip("safetensors.numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``TrainingJob`` opens and closes its own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


FSDP = {"mesh_shape": [1, 2], "enable_fsdp": True}


def _make_config_only_hf(hf_dir: Path, tmp_path: Path) -> Path:
    config_only = tmp_path / "config_only_hf"
    config_only.mkdir(exist_ok=True)
    shutil.copy2(hf_dir / "config.json", config_only / "config.json")
    assert not list(config_only.glob("*.safetensors"))
    return config_only


def _make_full_ckpt(tmp_path: Path) -> Path:
    ckpt = tmp_path / "ckpt-step-4"
    identity = {
        "schema_version": 1,
        "strategy": "sft",
        "model": {
            "source": str(tmp_path / "deleted_original_hf_dir"),
            "provider": "hf",
            "revision": None,
            "options": {},
            "model_type": None,
            "max_sequence_length": 32,
        },
        "lora": None,
    }
    _write_minimal_dcp_state(ckpt / "state", {"step": 4, "job": identity})
    return ckpt


# ── Device-free ──


def test_fsdp_is_read_and_what_it_does_not_run_is_refused(hf_dir, expect_error):
    from ttml.common.config import DeviceConfig
    from ttml.jobs.device import MeshPlan

    config = {
        **_config(hf_dir, lora=False),
        "device_config": {**FSDP, "fsdp_replicate_params": [r"ln_fc"], "lazy_parameter_init": False},
    }
    device = read_config(config, has_dataset=True).device
    assert device.enable_fsdp and device.fsdp_replicate_params == [r"ln_fc"] and device.lazy_parameter_init is False
    plan = MeshPlan(device, None)
    assert plan.lazy_parameter_init is False and plan.data_axis == "fsdp"

    hsdp_plan = MeshPlan(DeviceConfig({"device_config": {"enable_ddp": True, "enable_fsdp": True}}), None)
    with expect_error(ValueError, "HSDP"):
        _ = hsdp_plan.data_axis

    for bad_patterns in ("ln_fc", [123]):
        with expect_error(ValueError, "fsdp_replicate_params"):
            read_config(
                {**_config(hf_dir, lora=False), "device_config": {**FSDP, "fsdp_replicate_params": bad_patterns}},
                has_dataset=True,
            )

    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        read_config({**_config(hf_dir), "device_config": FSDP}, has_dataset=True)
    with expect_error(ValueError, r"doesn't run device_config.enable_ddp with enable_fsdp \(HSDP\) yet"):
        read_config(
            {
                **_config(hf_dir, lora=False),
                "device_config": {"mesh_shape": [2, 2], "enable_ddp": True, "enable_fsdp": True},
            },
            has_dataset=True,
        )
    with expect_error(ValueError, "doesn't run device_config.enable_tp with enable_fsdp yet"):
        read_config(
            {
                **_config(hf_dir, lora=False),
                "device_config": {"mesh_shape": [2, 2], "enable_tp": True, "enable_fsdp": True},
            },
            has_dataset=True,
        )


@pytest.mark.parametrize(
    "kwargs, exc, pattern",
    [
        ({"tp_strategy": "TENSOR", "fsdp": []}, ValueError, "FSDP with tensor parallel isn't supported yet"),
        ({"fsdp": "ln_fc"}, TypeError, "fsdp must be a list of regex patterns"),
        ({"fsdp": [123]}, TypeError, "fsdp patterns must be strings"),
        ({"fsdp": ["["]}, ValueError, "invalid pattern"),
        ({"fsdp": [""]}, ValueError, "empty string"),
        ({"fsdp_lazy_init": "no"}, TypeError, "fsdp_lazy_init must be bool"),
        ({"fsdp": [], "fsdp_lazy_init": "no"}, TypeError, "fsdp_lazy_init must be bool"),
        ({"tp_strategy": "bad", "fsdp": []}, TypeError, "tp_strategy must be a TPStrategy"),
        ({"lora": "bad", "fsdp": []}, TypeError, "lora must be a LoraConfig"),
        ({"lora": "VALID", "fsdp": []}, ValueError, "LoRA under FSDP isn't supported yet"),
    ],
    ids=[
        "tp_and_fsdp",
        "str_fsdp",
        "int_pattern",
        "bad_regex",
        "empty_pattern",
        "bad_lazy_no_fsdp",
        "bad_lazy_with_fsdp",
        "bad_tp_strategy",
        "bad_lora_type",
        "lora_and_fsdp",
    ],
)
def test_from_hf_fsdp_rejects_bad_args(hf_dir, kwargs, exc, pattern, expect_error):
    from ttml.models import from_hf
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    call: dict[str, Any] = {"max_sequence_length": 32, **kwargs}
    if call.get("tp_strategy") == "TENSOR":
        call["tp_strategy"] = TPStrategy.TENSOR
    if call.get("lora") == "VALID":
        call["lora"] = LoraConfig(rank=4, alpha=8, target_modules=["q_proj"])
    with expect_error(exc, pattern):
        from_hf(hf_dir, **call)


def test_from_hf_fsdp_spec_guards_mesh_check_and_unmatched_pattern_warning(hf_dir, monkeypatch, caplog, expect_error):
    from ttml.models import check_hf, from_hf
    from ttml.models.builder import _sharded
    from ttml.modules import LoraConfig
    from ttml.parallel import TPStrategy

    lora_cfg = LoraConfig(rank=4, alpha=8, target_modules=["q_proj"])
    spec_none = check_hf(hf_dir, max_sequence_length=32, tp_strategy=TPStrategy.NONE)
    with expect_error(ValueError, "LoRA under FSDP isn't supported yet"):
        from_hf(replace(spec_none, lora_config=lora_cfg), fsdp=[])
    tp_cfg_spec = replace(spec_none, config=replace(spec_none.config, tp_strategy=TPStrategy.TENSOR))
    with expect_error(ValueError, "FSDP with tensor parallel isn't supported yet"):
        from_hf(tp_cfg_spec, fsdp=[])

    # _sharded checks mesh.has_axis("fsdp") before constructing the model (even with lazy_init=False).
    built_called = False

    def _never_construct(_cfg):
        nonlocal built_called
        built_called = True
        return SimpleNamespace()

    with monkeypatch.context() as mp:
        mp.setattr(ttml, "mesh", lambda: SimpleNamespace(has_axis=lambda _axis: False))
        with expect_error(ValueError, "requires an open mesh with an 'fsdp' axis"):
            _sharded(_never_construct, object(), [], lazy_init=False)
    assert not built_called

    # _sharded runs unmatched_replicate_patterns AFTER fully_shard wraps blocks and root.
    events: list[str] = []

    class _FakeModel:
        def __init__(self, _cfg):
            self.blocks = [SimpleNamespace(name="b0")]

    with monkeypatch.context() as mp:
        mp.setattr(ttml, "mesh", lambda: SimpleNamespace(has_axis=lambda axis: axis == "fsdp"))
        mp.setattr(
            ttml.fsdp, "fully_shard", lambda mod, replicate=(): events.append(f"shard:{getattr(mod, 'name', 'root')}")
        )
        mp.setattr(
            ttml.fsdp,
            "unmatched_replicate_patterns",
            lambda _m, _p: (events.append("check_unmatched"), ["missing_pattern"])[1],
        )
        with caplog.at_level(logging.WARNING, logger="ttml.models.builder"):
            _sharded(_FakeModel, object(), ["missing_pattern"], lazy_init=False)
    assert events == ["shard:b0", "shard:root", "check_unmatched"]
    assert any("matched no parameters: ['missing_pattern']" in r.getMessage() for r in caplog.records)


def test_check_rank_zero_handles_initialized_context_and_mpi_env_edge_cases(tmp_path, monkeypatch, expect_error):
    from ttml.formats import check_rank_zero

    # Initialized multi-rank ttnn context blocks non-rank-0; initialized 1-rank context ignores stale MPI env vars.
    with monkeypatch.context() as mp:
        mp.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
        mp.setattr(ttnn, "distributed_context_get_size", lambda: 2)
        mp.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
        with expect_error(RuntimeError, "rank 0 only"):
            export_training_checkpoint(tmp_path / "missing", tmp_path / "out")

    with monkeypatch.context() as mp:
        mp.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
        mp.setattr(ttnn, "distributed_context_get_size", lambda: 1)
        mp.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
        mp.setenv("OMPI_COMM_WORLD_SIZE", "2")
        mp.setenv("OMPI_COMM_WORLD_RANK", "1")
        check_rank_zero("test_caller")

    # Uninitialized host process catches PMIX_RANK without PMIX_SIZE, OMPI=1 -> PMIX=2, and fails closed on blank rank.
    with monkeypatch.context() as mp:
        mp.setattr(ttnn, "distributed_context_is_initialized", lambda: False)
        mp.delenv("TT_METAL_MPI_INIT", raising=False)
        for var in ("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK", "PMIX_SIZE", "PMIX_RANK"):
            mp.delenv(var, raising=False)

        mp.setenv("PMIX_RANK", "1")
        with expect_error(RuntimeError, "PMIX_RANK"):
            check_rank_zero("test_caller")
        mp.delenv("PMIX_RANK", raising=False)

        mp.setenv("OMPI_COMM_WORLD_SIZE", "2")
        mp.setenv("OMPI_COMM_WORLD_RANK", "1")
        with expect_error(RuntimeError, "rank 0 only"):
            export_training_checkpoint(tmp_path / "missing", tmp_path / "out")

        mp.setenv("OMPI_COMM_WORLD_SIZE", "2")
        mp.setenv("OMPI_COMM_WORLD_RANK", "")
        mp.setenv("PMIX_SIZE", "2")
        mp.setenv("PMIX_RANK", "1")
        with expect_error(RuntimeError, "PMIX_RANK"):
            check_rank_zero("test_caller")

        mp.delenv("OMPI_COMM_WORLD_SIZE", raising=False)
        mp.delenv("OMPI_COMM_WORLD_RANK", raising=False)
        mp.setenv("PMIX_RANK", "")
        with expect_error(RuntimeError, "PMIX_SIZE=2"):
            check_rank_zero("test_caller")

        mp.setenv("PMIX_RANK", "0")
        check_rank_zero("test_caller")


@pytest.mark.parametrize(
    "bad_header, msg",
    [
        ({}, "no ttml.jobs run saved"),
        ({"job": "not_a_mapping"}, "invalid 'job' identity"),
        ({"job": {"custom_strategy": True}}, "unsupported schema_version"),
        (
            {"job": {"schema_version": 2, "model": {"provider": "hf", "max_sequence_length": 32}}},
            "unsupported schema_version",
        ),
        (
            {"job": {"schema_version": True, "model": {"provider": "hf", "max_sequence_length": 32}}},
            "unsupported schema_version",
        ),
        (
            {"job": {"schema_version": 1.0, "model": {"provider": "hf", "max_sequence_length": 32}}},
            "unsupported schema_version",
        ),
        (
            {"job": {"schema_version": 1, "model": {"provider": 123, "max_sequence_length": 32}}},
            "missing model metadata",
        ),
        (
            {"job": {"schema_version": 1, "model": {"provider": "hf", "max_sequence_length": True}}},
            "invalid model.max_sequence_length",
        ),
        (
            {"job": {"schema_version": 1, "model": {"provider": "hf", "max_sequence_length": 0}}},
            "invalid model.max_sequence_length",
        ),
        (
            {"job": {"schema_version": 1, "model": {"provider": "hf", "max_sequence_length": 32, "revision": 123}}},
            "invalid model.revision",
        ),
        (
            {"job": {"schema_version": 1, "model": {"provider": "hf", "options": 123, "max_sequence_length": 32}}},
            "invalid model.options",
        ),
    ],
    ids=[
        "empty",
        "non_mapping_job",
        "missing_schema_version",
        "wrong_schema_version",
        "bool_schema_version",
        "float_schema_version",
        "non_str_provider",
        "bool_max_seq_len",
        "zero_max_seq_len",
        "non_str_revision",
        "bad_model_options",
    ],
)
def test_export_training_checkpoint_rejects_bad_headers(tmp_path, monkeypatch, bad_header, msg, expect_error):
    ckpt = tmp_path / "fake_ckpt"
    (ckpt / "state").mkdir(parents=True)
    monkeypatch.setattr(dcp, "is_complete", lambda p: str(p).endswith("/state"))
    monkeypatch.setattr(dcp, "read_header", lambda _p: bad_header)
    with expect_error(ValueError, msg):
        export_training_checkpoint(ckpt, tmp_path / "out")


@pytest.mark.parametrize(
    "bad_lora, pat",
    [
        ({"r": 4}, "invalid lora metadata"),
        ({"r": 4, "alpha": 0, "target_modules": ["q_proj"]}, "invalid lora.alpha"),
        ({"r": 4, "alpha": -8.0, "target_modules": ["q_proj"]}, "invalid lora.alpha"),
        ({"r": 4, "alpha": True, "target_modules": ["q_proj"]}, "invalid lora.alpha"),
        ({"r": 4, "alpha": 8, "target_modules": "q_proj"}, "invalid lora.target_modules"),
        ({"r": 4, "alpha": 8, "target_modules": [123]}, "invalid lora.target_modules"),
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "use_rslora": "false"}, "use_rslora"),
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "dropout": False}, "dropout"),
        ({"r": 4, "alpha": 8, "target_modules": ["q_proj"], "dropout": None}, "dropout"),
    ],
    ids=[
        "missing_keys",
        "zero_alpha",
        "neg_alpha",
        "bool_alpha",
        "str_targets",
        "int_target",
        "str_use_rslora",
        "bool_dropout",
        "none_dropout",
    ],
)
def test_export_training_checkpoint_rejects_bad_lora_headers(tmp_path, monkeypatch, bad_lora, pat, expect_error):
    ckpt = tmp_path / "fake_ckpt"
    (ckpt / "state").mkdir(parents=True)
    hdr = {
        "job": {
            "schema_version": 1,
            "strategy": "sft",
            "model": {"source": str(tmp_path), "provider": "hf", "max_sequence_length": 32},
            "lora": bad_lora,
        }
    }
    monkeypatch.setattr(dcp, "is_complete", lambda p: str(p).endswith("/state"))
    monkeypatch.setattr(dcp, "read_header", lambda _p: hdr)
    monkeypatch.setattr(
        "ttml.jobs.export._provider",
        lambda *_a, **_kw: SimpleNamespace(exports_hf=True, hf_spec=lambda _n: None, base_model="base"),
    )
    with expect_error(ValueError, pat):
        export_training_checkpoint(ckpt, tmp_path / "out")


def test_export_training_checkpoint_path_and_non_hf_provider_guards(tmp_path, monkeypatch, expect_error):
    from ttml.jobs.export import _recorded_base_model, _resolve_state_dir

    with expect_error(FileNotFoundError, "holds no complete dcp state"):
        export_training_checkpoint(tmp_path / "ckpt-step-1", tmp_path / "out")

    ckpt = tmp_path / "rel_ckpt"
    _write_minimal_dcp_state(ckpt / "state", {"step": 1})
    (ckpt / "trainer_state.json").write_text('{"base_model": "org/recorded-base"}', encoding="utf-8")

    for bad_ckpt in ("", "   "):
        with expect_error(ValueError, "checkpoint"):
            export_training_checkpoint(bad_ckpt, tmp_path / "out")
    for bad_out in ("", "   "):
        with expect_error(ValueError, "out_dir"):
            export_training_checkpoint(ckpt, bad_out)

    non_hf_header = {
        "job": {
            "schema_version": 1,
            "strategy": "sft",
            "model": {"source": None, "provider": "no_hf", "max_sequence_length": 32},
            "lora": None,
        }
    }
    with monkeypatch.context() as mp:
        mp.setattr(dcp, "read_header", lambda _p: non_hf_header)
        mp.setattr("ttml.jobs.export._provider", lambda *_a, **_kw: SimpleNamespace(exports_hf=False, hf_spec=None))
        with expect_error(ValueError, "no HuggingFace form"):
            export_training_checkpoint(ckpt, tmp_path / "out")

    # Resolving '.' inside state/ (and '~' paths) still finds parent trainer_state.json's base_model.
    with monkeypatch.context() as mp:
        mp.chdir(ckpt / "state")
        root, resolved_state = _resolve_state_dir(".")
        assert _recorded_base_model(root) == "org/recorded-base" and resolved_state == Path(".")
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(tmp_path))
        root_t, _ = _resolve_state_dir("~/rel_ckpt")
        assert root_t == ckpt


def test_export_training_checkpoint_host_config_only_and_tilde_override(hf_dir, tmp_path, monkeypatch, expect_error):
    from ttml.formats import hf as hf_mod

    config_only = _make_config_only_hf(hf_dir, tmp_path)
    ckpt = _make_full_ckpt(tmp_path)
    seen_hf: dict = {}

    def _fake_hf_export(state, spec, out_dir, *, hf_source_dir, max_shard_size, dtype):
        seen_hf.update(
            state=state,
            spec=spec(None),
            out_dir=out_dir,
            hf_source_dir=hf_source_dir,
            max_shard_size=max_shard_size,
            dtype=dtype,
        )
        return Path(out_dir)

    with monkeypatch.context() as mp:
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        out = export_training_checkpoint(
            ckpt / "state",
            tmp_path / "hf_out",
            hf_source_dir=config_only,
            max_shard_size="256MB",
            dtype="float32",
        )
    assert out == tmp_path / "hf_out" and seen_hf["state"] == ckpt / "state"
    assert seen_hf["hf_source_dir"] == str(config_only)
    assert seen_hf["max_shard_size"] == "256MB" and seen_hf["dtype"] == "float32" and seen_hf["spec"].rules

    seen_hf.clear()
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(tmp_path))
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        export_training_checkpoint(ckpt, tmp_path / "tilde_out", hf_source_dir="~/config_only_hf")
    assert seen_hf["hf_source_dir"] == str(config_only)
    with expect_error(ValueError, "hf_source_dir"):
        export_training_checkpoint(ckpt, tmp_path / "blank_out", hf_source_dir="")


def test_hf_model_provider_for_export_validates_options_and_excludes_weights_on_hub_download(
    hf_dir, tmp_path, monkeypatch, expect_error
):
    import huggingface_hub
    from ttml.common.config import DeviceConfig
    from ttml.jobs import EmptyOptions
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import HfModelProvider, ModelSettings

    config_only = _make_config_only_hf(hf_dir, tmp_path)
    empty_mesh = plan_mesh(DeviceConfig({}))

    # Hub ID download must exclude *.safetensors via allow_patterns (include_weights=False).
    seen_hub: dict = {}

    def _fake_snapshot(repo_id, *, revision=None, allow_patterns=None, **kw):
        seen_hub.update(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns)
        return str(config_only)

    with monkeypatch.context() as mp:
        mp.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
        exp_prov = HfModelProvider.for_export(
            ModelSettings(
                provider="hf", name="org/llama-hub", revision="rev-1", max_sequence_length=32, options=EmptyOptions()
            ),
            empty_mesh,
        )
    assert exp_prov.directory == str(config_only)
    assert seen_hub["repo_id"] == "org/llama-hub" and seen_hub["revision"] == "rev-1"
    assert seen_hub["allow_patterns"] is not None
    assert not any("safetensors" in pat for pat in seen_hub["allow_patterns"])

    for bad_opts in ({"unknown": 1}, 123):
        with expect_error(ValueError, "model.options"):
            HfModelProvider.for_export(
                ModelSettings(provider="hf", name=str(config_only), max_sequence_length=32, options=bad_opts),
                empty_mesh,
            )

    # check_hf(..., check_checkpoint=False) still requires tp_size for tensor-parallel strategies.
    from ttml.models import check_hf
    from ttml.parallel import TPStrategy

    with expect_error(ValueError, "check_hf requires tp_size"):
        check_hf(config_only, max_sequence_length=32, tp_strategy=TPStrategy.TENSOR, check_checkpoint=False)


def test_export_training_checkpoint_supports_registered_custom_model_provider(hf_dir, tmp_path, monkeypatch):
    from jobs_test_helpers import restore_registries, snapshot_registries
    from ttml.formats import hf as hf_mod
    from ttml.jobs import EmptyOptions, register_model_provider
    from ttml.models import check_hf

    config_only = _make_config_only_hf(hf_dir, tmp_path)
    custom_spec = check_hf(config_only, max_sequence_length=32, check_checkpoint=False).hf_spec
    override_dir = tmp_path / "override_hf"
    override_dir.mkdir()

    class _CustomExportProvider:
        Options = EmptyOptions
        exports_hf = True
        base_model = "custom/model"
        tokenizer = None

        def __init__(self, settings, mesh):
            self.hf_source_dir = str(config_only)

        def hf_spec(self, _names=None):
            return custom_spec

    ckpt = tmp_path / "custom-ckpt-step-1"
    identity = {
        "schema_version": 1,
        "strategy": "sft",
        "model": {
            "source": "custom/model",
            "provider": "custom_export_prov",
            "options": {},
            "model_type": None,
            "max_sequence_length": 32,
        },
        "lora": None,
    }
    _write_minimal_dcp_state(ckpt / "state", {"step": 1, "job": identity})

    seen: dict = {}

    def _fake_hf_export(state, spec, out_dir, *, hf_source_dir, max_shard_size, dtype):
        seen.update(state=state, spec=spec(None), hf_source_dir=hf_source_dir)
        return Path(out_dir)

    saved = snapshot_registries()
    try:
        register_model_provider("custom_export_prov", _CustomExportProvider)
        with monkeypatch.context() as mp:
            mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
            export_training_checkpoint(ckpt, tmp_path / "custom_out", hf_source_dir=override_dir)
    finally:
        restore_registries(saved)
    assert seen["state"] == ckpt / "state" and seen["spec"] is custom_spec
    assert seen["hf_source_dir"] == str(override_dir)

    # A custom ModelProvider that defines for_export() gets called via for_export() instead of __init__().
    for_export_calls: list[dict] = []

    class _CustomForExportProvider:
        Options = EmptyOptions
        exports_hf = True
        base_model = "custom/model"
        tokenizer = None

        def __init__(self, settings, mesh):
            raise AssertionError("__init__ must not be called when for_export is defined")

        @classmethod
        def for_export(cls, settings, mesh, *, hf_source_dir=None):
            for_export_calls.append({"source": settings.name, "hf_source_dir": hf_source_dir})
            inst = object.__new__(cls)
            inst.hf_source_dir = str(hf_source_dir or config_only)
            return inst

        def hf_spec(self, _names=None):
            return custom_spec

    seen.clear()
    saved = snapshot_registries()
    try:
        register_model_provider("custom_export_prov", _CustomForExportProvider)
        with monkeypatch.context() as mp:
            mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
            export_training_checkpoint(ckpt, tmp_path / "custom_for_export_out", hf_source_dir=override_dir)
    finally:
        restore_registries(saved)
    assert for_export_calls == [{"source": "custom/model", "hf_source_dir": str(override_dir)}]
    assert seen["hf_source_dir"] == str(override_dir)


def test_export_cli_forwards_flags_and_rejects_module_colon_plugin(hf_dir, tmp_path, monkeypatch, capsys, expect_error):
    from ttml.formats import hf as hf_mod
    from ttml.jobs import PluginError

    config_only = _make_config_only_hf(hf_dir, tmp_path)
    ckpt = _make_full_ckpt(tmp_path)

    with expect_error(PluginError, "not 'module:function'"):
        main([str(ckpt), str(tmp_path / "cli_out"), "--plugin", "my.plugin:register"])

    loaded_plugins: list[list[str]] = []
    seen_hf: dict = {}

    def _fake_hf_export(state, spec, out_dir, *, hf_source_dir, max_shard_size, dtype):
        seen_hf.update(hf_source_dir=hf_source_dir, max_shard_size=max_shard_size, dtype=dtype)
        return Path(out_dir)

    with monkeypatch.context() as mp:
        mp.setattr("ttml.jobs.export.load_plugins", lambda ps: loaded_plugins.append(list(ps)))
        mp.setattr(hf_mod, "export_from_checkpoint", _fake_hf_export)
        assert (
            main(
                [
                    str(ckpt),
                    str(tmp_path / "cli_out"),
                    "--plugin",
                    "my.plugin",
                    "--hf-source-dir",
                    str(config_only),
                    "--max-shard-size",
                    "128MB",
                    "--dtype",
                    "bfloat16",
                ]
            )
            == 0
        )
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli_out")
    assert loaded_plugins == [["my.plugin"]]
    assert seen_hf == {"hf_source_dir": str(config_only), "max_shard_size": "128MB", "dtype": "bfloat16"}


def test_export_training_checkpoint_host_lora_dispatches_to_peft(hf_dir, tmp_path, monkeypatch):
    from ttml.formats import peft as peft_mod

    config_only = _make_config_only_hf(hf_dir, tmp_path)
    lora_ckpt = tmp_path / "lora-ckpt-step-2"
    lora_identity = {
        "schema_version": 1,
        "strategy": "sft",
        "model": {
            "source": "meta-llama/Llama-3.2-1B",
            "provider": "hf",
            "revision": "rev-1",
            "options": {},
            "model_type": None,
            "max_sequence_length": 32,
        },
        "lora": {
            "r": 4,
            "alpha": 8.0,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "use_rslora": True,
        },
    }
    _write_minimal_dcp_state(lora_ckpt / "state", {"step": 2, "job": lora_identity})
    (lora_ckpt / "trainer_state.json").write_text(json.dumps({"base_model": "custom/base"}), encoding="utf-8")

    seen_peft: dict = {}

    def _fake_peft_export(
        state, spec, out_dir, base_model, target_modules, lora_alpha, *, use_rslora, lora_dropout, revision, dtype
    ):
        seen_peft.update(
            state=state,
            spec=spec,
            out_dir=out_dir,
            base_model=base_model,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            lora_dropout=lora_dropout,
            revision=revision,
            dtype=dtype,
        )
        return Path(out_dir)

    with monkeypatch.context() as mp:
        mp.setattr(peft_mod, "export_peft_from_checkpoint", _fake_peft_export)
        out_peft = export_training_checkpoint(lora_ckpt, tmp_path / "peft_out", hf_source_dir=config_only)
    assert out_peft == tmp_path / "peft_out"
    assert seen_peft["state"] == lora_ckpt / "state"
    assert seen_peft["base_model"] == "custom/base"
    assert seen_peft["target_modules"] == ["q_proj", "v_proj"]
    assert seen_peft["lora_alpha"] == 8.0
    assert seen_peft["use_rslora"] is True and seen_peft["lora_dropout"] == pytest.approx(0.05)
    assert seen_peft["revision"] == "rev-1" and seen_peft["dtype"] is np.float32


# ── Device ──


@pytest.mark.timeout(1800)
@pytest.mark.requires_device
@pytest.mark.usefixtures("strict_ccl_topology")
def test_an_fsdp_run_trains_as_one_device_does_with_every_weight_sharded(
    hf_dir, tmp_path, fresh_metal_env, skip_if_host_too_small, monkeypatch, caplog
):
    """Two devices, each with half of every weight (except ``fsdp_replicate_params``) and of every batch: matches one
    device's losses and weight deltas, logs unmatched replicate patterns, and exports identically offline."""
    skip_if_host_too_small((1, 2), "an FSDP run")

    class Losses(JobCallback):
        def __init__(self, *, check_replicas: bool = False) -> None:
            self.check_replicas = check_replicas
            self.train: list[float] = []
            self.rows: set[tuple[int, ...]] = set()
            self.sharded: dict[str, bool] = {}
            self.replica_mismatches: list[str] = []

        def on_train_begin(self, trainer):
            for name, tensor in trainer.model.parameters().items():
                placements = ttml.Sharding.from_tensor(tensor).placements
                self.sharded[name] = any(isinstance(p, ttnn.PlacementShard) for p in placements)

        def on_after_forward(self, trainer, batch, loss):
            self.rows.add(tuple(shard.shape[0] for shard in ttnn.get_device_tensors(batch.input_ids.get_value())))

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

        def on_train_end(self, trainer):
            if not self.check_replicas:
                return
            for name, tensor in trainer.model.parameters().items():
                if not self.sharded.get(name, True):
                    shards = ttnn.get_device_tensors(tensor.get_value())
                    ref = ttnn.to_torch(shards[0]).float().numpy()
                    if len(shards) != 2 or not np.all(np.isfinite(ref)):
                        self.replica_mismatches.append(f"{name}: bad shards")
                        continue
                    if not np.array_equal(ref, ttnn.to_torch(shards[1]).float().numpy()):
                        self.replica_mismatches.append(name)

    one, two = Losses(), Losses(check_replicas=True)
    keys = dict(lora=False, max_steps=3, eval_on_start=False, eval_on_end=False, model_save_interval=3)
    _run(TrainingJob([one], dataset=_provider()), _config(hf_dir, tmp_path / "one", **keys))
    config = {
        **_config(hf_dir, tmp_path / "two", **keys),
        "device_config": {**FSDP, "fsdp_replicate_params": ["ln_fc", "nonexistent_param_xyz"]},
    }
    _sft(config)["checkpoint"]["resume_state"] = True
    with fresh_metal_env((1, 2), what="an FSDP run"):
        with caplog.at_level(logging.WARNING, logger="ttml.models.builder"):
            _run(TrainingJob([two], dataset=_provider()), config)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}
    assert one.sharded and not any(one.sharded.values())
    assert two.sharded and not two.replica_mismatches
    replicated = [n for n, is_sharded in two.sharded.items() if not is_sharded]
    assert replicated and all("ln_fc" in n for n in replicated), f"expected only ln_fc replicated, got {replicated}"
    assert any("nonexistent_param_xyz" in r.getMessage() for r in caplog.records)
    assert len(two.train) == 3 and all(math.isfinite(x) and x > 0 for x in one.train + two.train)
    assert two.train == pytest.approx(one.train, rel=2e-2)

    init_weights = {k: v.astype(np.float32) for k, v in read_safetensors_dir(hf_dir).items()}
    ones = read_safetensors_dir(tmp_path / "one" / "ckpt-step-3")
    twos = read_safetensors_dir(tmp_path / "two" / "ckpt-step-3")
    assert ones and ones.keys() == twos.keys()
    fsdp_delta_err = assert_weight_deltas_match(
        init_weights,
        {k: v.astype(np.float32) for k, v in ones.items()},
        init_weights,
        {k: v.astype(np.float32) for k, v in twos.items()},
        max_rel_l2=0.15,
    )
    print(f"FSDP vs 1-device max weight-delta rel_l2={fsdp_delta_err:.4f}")
    # Exporting the 2-device FSDP DCP state offline on the host matches its in-process HF checkpoint bit-for-bit.
    monkeypatch.setattr(
        ttml, "open_device_mesh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened device"))
    )
    offline = export_training_checkpoint(tmp_path / "two" / "ckpt-step-3", tmp_path / "two_exported")
    assert_same_tensors(read_safetensors_dir(offline), twos)


@pytest.mark.requires_device
def test_a_tt_checkpoint_exports_as_the_hf_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """An hf checkpoint with resume_state holds both: the HF files written in-process, and the state exported here
    with no device must give the same model bit-for-bit."""
    config = _config(hf_dir, tmp_path / "run", lora=False, fmt="hf", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(TrainingJob(dataset=_provider()), config)
    checkpoint = tmp_path / "run" / "ckpt-step-2"

    def no_device(*args, **kwargs):
        raise AssertionError("the export opened a device")

    monkeypatch.setattr(ttml, "open_device_mesh", no_device)
    exported = export_training_checkpoint(checkpoint, tmp_path / "exported")
    written, read = read_safetensors_dir(checkpoint), read_safetensors_dir(exported)
    assert written
    assert_same_tensors(read, written)
    assert json.loads((exported / "config.json").read_text()) == json.loads((checkpoint / "config.json").read_text())

    assert main([str(checkpoint), str(tmp_path / "cli"), "--dtype", "float32"]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli")
    cli_tensors = read_safetensors_dir(tmp_path / "cli")
    assert cli_tensors and {array.dtype for array in cli_tensors.values()} == {np.dtype(np.float32)}
    cli_cfg = json.loads((tmp_path / "cli" / "config.json").read_text())
    assert cli_cfg.get("torch_dtype") == "float32" or cli_cfg.get("dtype") == "float32"

    ids = np.array([[1, 5, 9, 13, 17, 21, 25, 29]])
    with torch.no_grad():
        logits = [
            transformers.AutoModelForCausalLM.from_pretrained(str(d)).eval()(torch.from_numpy(ids)).logits
            for d in (checkpoint, exported)
        ]
    assert torch.equal(logits[0], logits[1])


@pytest.mark.requires_device
def test_a_lora_tt_checkpoint_exports_as_the_peft_checkpoint_of_its_step(hf_dir, tmp_path, monkeypatch, capsys):
    """A LoRA checkpoint with resume_state holds both the in-process PEFT adapter and state/: exporting state/ on the
    host with no device matches the in-process PEFT adapter directory bit-for-bit."""
    config = _config(hf_dir, tmp_path / "lora_run", lora=True, fmt="peft", max_steps=2)
    _sft(config)["checkpoint"]["resume_state"] = True
    _run(TrainingJob(dataset=_provider()), config)
    checkpoint = tmp_path / "lora_run" / "ckpt-step-2"

    monkeypatch.setattr(
        ttml, "open_device_mesh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened device"))
    )
    exported = export_training_checkpoint(checkpoint, tmp_path / "exported_peft")
    assert_same_adapter_dir(checkpoint, exported)

    assert main([str(checkpoint / "state"), str(tmp_path / "cli_peft")]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli_peft")
    assert_same_adapter_dir(checkpoint, tmp_path / "cli_peft")
