# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoints and resume for ``ttml.jobs``: formats (``peft``, ``hf``, ``tt``), atomic commit & rotation,
resume identity, optimizer hyperparameter re-application, and device round-trips."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import stat
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
from jobs_test_helpers import (
    SEQ,
    KeepWeights,
    Record,
    job_config,
    provider,
    refused_before_device,
    restore_registries,
    run_job,
    sft_block,
    snapshot_registries,
)
from ttml.jobs import (
    BuiltModel,
    CheckpointSettings,
    PreparedRun,
    TrainingJob,
    read_config,
    register_model_provider,
    register_strategy,
)
from ttml.jobs.checkpoint import Checkpoints, _RunLosses, optimizer_identity, precision_identity
from ttml.jobs.strategies.sft import sft_resume_identity


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    release_metal_env()
    yield
    release_metal_env()


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture
def registries():
    saved = snapshot_registries()
    yield
    restore_registries(saved)


def _write_minimal_dcp_state(state_dir, user_header: dict) -> None:
    """Write a real minimal DCP index.json + header.json on disk (host-only, no mocks)."""
    from ttml.distributed_checkpointing import _index

    state_dir.mkdir(parents=True, exist_ok=True)
    _index.write_index(
        str(state_dir),
        dcp.Index(checkpoint_id=state_dir.name, world={"group_size": 1, "ranks": []}, files=[], entries={}, scalars={}),
    )
    _index.write_header(
        str(state_dir),
        {
            "format": _index.FORMAT,
            "version": _index.VERSION,
            "checkpoint_id": state_dir.name,
            "user": user_header,
            "train_state": {},
        },
    )


# ── Device-free: format rules, constructor/filesystem guards, _RunLosses, symlinks, rotation, identity, resume ──


def test_checkpoint_format_cadence_constructor_and_path_guards(tmp_path, monkeypatch, expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        ckpt = read_config(job_config(out=tmp_path, lora=lora, fmt=fmt)).checkpoint
        assert ckpt is not None and ckpt.format == fmt

    with expect_error(ValueError, "needs training_config.sft_config.lora"):
        read_config(job_config(out=tmp_path, lora=False, fmt="peft"))
    with expect_error(ValueError, "adapters are not merged"):
        read_config(job_config(out=tmp_path, lora=True, fmt="hf"))
    with expect_error(ValueError, r"format: Input should be 'peft', 'hf' or 'tt'"):
        read_config(job_config(out=tmp_path, fmt="auto"))

    # Schema checks for missing format, bool/zero keep_last, blank checkpoint_dir / base_model, and null defaults.
    missing_fmt = job_config(out=tmp_path)
    sft_block(missing_fmt)["checkpoint"] = {}
    with expect_error(ValueError, r"checkpoint\.format"):
        read_config(missing_fmt)
    for bad_keep in (True, 0, -1):
        bad_cfg = job_config(out=tmp_path)
        sft_block(bad_cfg)["checkpoint"]["keep_last"] = bad_keep
        with expect_error(ValueError, "keep_last"):
            read_config(bad_cfg)
    with expect_error(ValueError, "checkpoint_dir"):
        read_config(job_config(out="   "))
    null_defaults = job_config(out=tmp_path, checkpoint_dir=None, model_save_interval=None)
    parsed_nulls = read_config(null_defaults)
    assert parsed_nulls.checkpoint.output_dir == "checkpoints" and parsed_nulls.checkpoint.every is None

    # model_save_interval > 0 without sft_config.checkpoint is refused rather than silently saving nothing.
    no_ckpt_block = job_config(model_save_interval=2)
    with expect_error(ValueError, "sft_config\\.checkpoint is not set"):
        read_config(no_ckpt_block)

    # save_last=False with model_save_interval=0 (or invalid every / bool flags on CheckpointSettings) is refused.
    no_save = job_config(out=tmp_path, model_save_interval=0)
    sft_block(no_save)["checkpoint"]["save_last"] = False
    with expect_error(ValueError, "no checkpoints would be saved"):
        read_config(no_save)
    for bad_every in (0, -1, True):
        with expect_error(ValueError, r"every|positive"):
            Checkpoints(
                CheckpointSettings(output_dir=str(tmp_path), format="tt", every=bad_every, save_last=False),
                {},
                SimpleNamespace(),
            )
    with expect_error(ValueError, "save_last must be a bool"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="tt", save_last="yes"),  # type: ignore[arg-type]
            {},
            SimpleNamespace(),
        )
    with expect_error(ValueError, "resume_state must be a bool"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="tt", resume_state=1),  # type: ignore[arg-type]
            {},
            SimpleNamespace(),
        )
    with expect_error(ValueError, "no checkpoints would be saved"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="tt", every=None, save_last=False),
            {},
            SimpleNamespace(),
        )

    periodic_only = job_config(out=tmp_path, model_save_interval=2)
    sft_block(periodic_only)["checkpoint"]["save_last"] = False
    assert read_config(periodic_only).checkpoint.save_last is False and read_config(periodic_only).checkpoint.every == 2

    # checkpoint_dir expands `~`; regular files and regular-file ancestors are rejected pre-device.
    monkeypatch.setenv("HOME", str(tmp_path))
    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/dummy")
    tilde_ckpts = Checkpoints(CheckpointSettings(output_dir="~/runs/sft", format="tt"), {}, fake_provider)
    assert tilde_ckpts.output_dir == tmp_path / "runs" / "sft"

    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a dir")
    for bad_out in (str(blocker), str(blocker / "nested"), "   "):
        with expect_error(ValueError, r"not a directory|non-empty"):
            Checkpoints(CheckpointSettings(output_dir=bad_out, format="tt"), {}, fake_provider)

    # Non-JSON identity, custom base_model_name_or_path, and non-HF provider guards.
    with expect_error(ValueError, "not valid JSON"):
        Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {"x": float("nan")}, fake_provider)
    custom_base = Checkpoints(
        CheckpointSettings(output_dir=str(tmp_path), format="peft", base_model_name_or_path="org/override"),
        {},
        fake_provider,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    assert custom_base.base_model == "org/override"
    with expect_error(ValueError, "base_model_name_or_path"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="peft"),
            {},
            SimpleNamespace(exports_hf=True, base_model=None),
            lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
        )

    no_hf = SimpleNamespace(exports_hf=False, base_model=None)
    for fmt in ("peft", "hf"):
        with expect_error(ValueError, "save 'tt' checkpoints"):
            Checkpoints(
                CheckpointSettings(output_dir=str(tmp_path), format=fmt),
                {},
                no_hf,
                lora=SimpleNamespace() if fmt == "peft" else None,
            )
    tt_no_hf = Checkpoints(
        CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, no_hf, provider_name="custom_p"
    )
    assert tt_no_hf.base_model == "custom_p"
    # _state_io() caches DcpCheckpointing and bases trainable_only on lora.
    io1 = tt_no_hf._state_io()
    assert tt_no_hf._state_io() is io1 and io1.trainable_only is False
    tt_lora = Checkpoints(
        CheckpointSettings(output_dir=str(tmp_path), format="tt"),
        {},
        no_hf,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    assert tt_lora._state_io().trainable_only is True


def test_run_losses_freshness_nan_sanitization_and_umask_permissions(tmp_path, monkeypatch):
    losses = _RunLosses()
    losses.on_step_end(None, 1, 2.5, 1e-3)
    assert losses.train_loss == 2.5 and losses.train_step == 1
    losses.on_step_end(None, 2, loss=1.75)
    assert losses.train_loss == 1.75 and losses.train_step == 2
    losses.on_step_end(None, 3, {"train_loss": 0.9})
    assert losses.train_loss == 0.9 and losses.train_step == 3
    losses.on_step_end(None, 4, metrics={"loss": 0.5})
    assert losses.train_loss == 0.5 and losses.train_step == 4
    losses.on_eval_end(None, 4, 1.25)
    assert losses.eval_loss == 1.25 and losses.eval_step == 4

    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, fake_provider)
    ckpts.losses = losses
    monkeypatch.setattr(ckpts, "_state_io", lambda: SimpleNamespace(save=lambda tr, p: None))

    # Step 4 matches both train_step and eval_step; trainer_state.json respects umask (not hardcoded 0o600).
    old_umask = os.umask(0o022)
    try:
        ckpts.save(SimpleNamespace(step=4, epoch=0))
    finally:
        os.umask(old_umask)
    marker4 = tmp_path / "ckpt-step-4" / "trainer_state.json"
    assert stat.S_IMODE(marker4.stat().st_mode) == 0o644
    state4 = json.loads(marker4.read_text())
    assert state4["train_loss"] == 0.5 and state4["val_loss"] == 1.25

    # Stale train_step/eval_step and NaN losses serialize as null.
    ckpts.save(SimpleNamespace(step=5, epoch=1))
    state5 = json.loads((tmp_path / "ckpt-step-5" / "trainer_state.json").read_text())
    assert state5["train_loss"] is None and state5["val_loss"] is None
    losses.on_step_end(None, 6, float("nan"))
    losses.on_eval_end(None, 6, float("inf"))
    ckpts.save(SimpleNamespace(step=6, epoch=1))
    state6 = json.loads((tmp_path / "ckpt-step-6" / "trainer_state.json").read_text())
    assert state6["train_loss"] is None and state6["val_loss"] is None


def test_symlink_hardening_pre_overwrite_invalidation_stale_state_and_rotation(tmp_path, monkeypatch, expect_error):
    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/dummy")
    out = tmp_path / "run"
    out.mkdir()
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(out), format="tt", keep_last=1), {"k": 1}, fake_provider)

    # Symlinked state/ and trainer_state.json are rejected by latest_state() and _is_complete_checkpoint().
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "index.json").write_text("{}")
    ext_marker = tmp_path / "ext_marker.json"
    ext_marker.write_text("{}")

    sym_state = out / "ckpt-step-10"
    sym_state.mkdir()
    (sym_state / "trainer_state.json").write_text("{}")
    (sym_state / "state").symlink_to(ext)
    assert ckpts.latest_state() is None and not ckpts._is_complete_checkpoint(sym_state)

    sym_marker = out / "ckpt-step-11"
    sym_marker.mkdir()
    (sym_marker / "state").mkdir()
    (sym_marker / "state" / "index.json").write_text("{}")
    (sym_marker / "trainer_state.json").symlink_to(ext_marker)
    assert ckpts.latest_state() is None and not ckpts._is_complete_checkpoint(sym_marker)

    # Pre-overwrite invalidation: trainer_state.json as directory raises ValueError; failing save unlinks old marker.
    bad_marker_dir = out / "ckpt-step-2"
    bad_marker_dir.mkdir()
    (bad_marker_dir / "trainer_state.json").mkdir()
    with expect_error(ValueError, "exists and is a directory"):
        ckpts.save(SimpleNamespace(step=2, epoch=0))

    existing = out / "ckpt-step-3"
    existing.mkdir()
    (existing / "state").mkdir()
    (existing / "state" / "index.json").write_text("{}")
    (existing / "trainer_state.json").write_text('{"step": 3}')
    assert ckpts.latest_state() == str(existing)
    monkeypatch.setattr(
        ckpts,
        "_state_io",
        lambda: SimpleNamespace(save=lambda tr, p: (_ for _ in ()).throw(OSError("disk full"))),
    )
    with expect_error(OSError, "disk full"):
        ckpts.save(SimpleNamespace(step=3, epoch=0))
    assert not (existing / "trainer_state.json").exists()
    assert ckpts.latest_state() is None

    # keep_last=1 rotation reserves one slot for the just-saved step even when higher-step checkpoints exist, deletes
    # all other complete checkpoints, leaves incomplete/symlink/non-ASCII dirs untouched, and cleans stale state/ when
    # resume_state=False.
    rot_out = tmp_path / "rot"
    rot_out.mkdir()
    for step in (1, 20):
        (rot_out / f"ckpt-step-{step}").mkdir()
        (rot_out / f"ckpt-step-{step}" / "trainer_state.json").write_text("{}")
    (rot_out / "ckpt-step-5").mkdir()  # incomplete (no trainer_state.json)
    (rot_out / "ckpt-step-²").mkdir()  # non-ASCII digit ignored
    (rot_out / "ckpt-step-99").symlink_to(ext)
    stale_state = rot_out / "ckpt-step-2" / "state"
    stale_state.mkdir(parents=True)
    (stale_state / "stale.txt").write_text("old")

    peft_ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(rot_out), format="peft", resume_state=False, keep_last=1),
        {"k": 1},
        fake_provider,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    with expect_error(RuntimeError, "Checkpoints.built must be set"):
        peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
    peft_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    monkeypatch.setattr("ttml.formats.peft.export_peft", lambda *a, **kw: None)
    peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not (rot_out / "ckpt-step-1").exists(), "oldest complete checkpoint rotated"
    assert not (rot_out / "ckpt-step-20").exists(), "keep_last=1 trims higher-step checkpoint when saving older step"
    assert (rot_out / "ckpt-step-2").is_dir() and not stale_state.exists(), "just-saved kept and stale state/ removed"
    assert (rot_out / "ckpt-step-5").is_dir() and (rot_out / "ckpt-step-²").is_dir()
    assert (rot_out / "ckpt-step-99").is_symlink()

    # keep_last=2 keeps the just-saved older step plus the single newest other complete checkpoint.
    rot2 = tmp_path / "rot2"
    rot2.mkdir()
    for step in (1, 10, 20):
        (rot2 / f"ckpt-step-{step}").mkdir()
        (rot2 / f"ckpt-step-{step}" / "trainer_state.json").write_text("{}")
    rot2_ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(rot2), format="peft", resume_state=False, keep_last=2),
        {"k": 1},
        fake_provider,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    rot2_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    rot2_ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert not (rot2 / "ckpt-step-1").exists() and not (rot2 / "ckpt-step-10").exists()
    assert (rot2 / "ckpt-step-2").is_dir() and (rot2 / "ckpt-step-20").is_dir()

    # Format='hf' refuses wrapped model (built.model is not built.base), refuses symlinked target dir, and strips
    # stale PEFT adapter artifacts after a successful overwrite of a previous PEFT step directory.
    hf_ckpts = Checkpoints(CheckpointSettings(output_dir=str(rot_out), format="hf"), {}, fake_provider)
    hf_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    with expect_error(ValueError, "does not export wrapped/LoRA models"):
        hf_ckpts.save(SimpleNamespace(step=7, epoch=0))
    with expect_error(ValueError, "exists and is a file or symlink"):
        hf_ckpts.save(SimpleNamespace(step=99, epoch=0))

    hf_out = tmp_path / "hf_overwrite"
    prev_peft = hf_out / "ckpt-step-4"
    prev_peft.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "config.json"):
        (prev_peft / name).write_text("stale")
    (prev_peft / "trainer_state.json").write_text('{"step": 4, "format": "peft"}')
    base_obj = object()
    hf_overwrite = Checkpoints(
        CheckpointSettings(output_dir=str(hf_out), format="hf", resume_state=False), {}, fake_provider
    )
    hf_overwrite.built = BuiltModel(model=base_obj, base=base_obj, hf_spec=object(), hf_source_dir=None)
    monkeypatch.setattr("ttml.formats.hf.export", lambda *a, **kw: (prev_peft / "model.safetensors").write_text("new"))
    hf_overwrite.save(SimpleNamespace(step=4, epoch=0))
    assert (prev_peft / "model.safetensors").is_file()
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "config.json"):
        assert not (
            prev_peft / name
        ).exists(), f"stale file {name} should be removed after HF overwrite (no source_dir)"

    # Symmetric cross-format overwrites: PEFT overwriting HF removes stale HF weights/config + adapter_model.bin;
    # TT overwriting HF + PEFT removes both HF and PEFT artifacts.
    peft_over_hf = tmp_path / "peft_over_hf"
    step_dir = peft_over_hf / "ckpt-step-4"
    step_dir.mkdir(parents=True)
    for name in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "adapter_model.bin",
    ):
        (step_dir / name).write_text("stale")
    peft_over = Checkpoints(
        CheckpointSettings(output_dir=str(peft_over_hf), format="peft", resume_state=False),
        {},
        fake_provider,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    peft_over.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    monkeypatch.setattr(
        "ttml.formats.peft.export_peft", lambda *a, **kw: (step_dir / "adapter_config.json").write_text("{}")
    )
    peft_over.save(SimpleNamespace(step=4, epoch=0))
    assert (step_dir / "adapter_config.json").is_file()
    for name in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "adapter_model.bin",
    ):
        assert not (step_dir / name).exists(), f"stale file {name} should be removed after PEFT overwrite"

    tt_over = tmp_path / "tt_over"
    tt_step = tt_over / "ckpt-step-4"
    tt_step.mkdir(parents=True)
    for name in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "config.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    ):
        (tt_step / name).write_text("stale")
    tt_ckpts = Checkpoints(CheckpointSettings(output_dir=str(tt_over), format="tt"), {}, fake_provider)
    monkeypatch.setattr(tt_ckpts, "_state_io", lambda: SimpleNamespace(save=lambda tr, p: None))
    tt_ckpts.save(SimpleNamespace(step=4, epoch=0))
    for name in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "config.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    ):
        assert not (tt_step / name).exists(), f"stale file {name} should be removed after TT overwrite"


def test_optimizer_identity_hyperparam_reapplication_and_find_resume(
    tmp_path, monkeypatch, caplog, registries, expect_error
):
    from ttml.common.muon_optimizer import DEFAULT_ADAMW_MODULES

    # SGD momentum <= 0.0 allocates no momentum buffers; SGDComposite allocates unconditionally regardless of momentum.
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.0}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": -0.1}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.9}) == {"type": "SGD", "has_momentum": True}
    assert optimizer_identity({"type": "SGDComposite", "lr": 0.01, "momentum": 0.0}) == optimizer_identity(
        {"type": "SGDComposite", "lr": 0.01, "momentum": 0.9}
    )

    # MuonWithAdamW normalizes explicit DEFAULT_ADAMW_MODULES and nested muon defaults.
    assert optimizer_identity({"type": "MuonWithAdamW"}) == optimizer_identity(
        {"type": "MuonWithAdamW", "adamw_modules": list(DEFAULT_ADAMW_MODULES)}
    )
    assert optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}}) == optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.95}}
    )
    assert optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.0}}
    ) != optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}})
    assert precision_identity(None) is None and precision_identity({"master_dtype": "float32"}) == {
        "master_dtype": "float32"
    }

    # Resuming preserves progress counters/loss_scale, updates nested scalars, does NOT truncate float->int, and skips
    # set_state_dict when scalars already match.
    class _FakeOptimizer:
        def __init__(self, state):
            self.state = state
            self.set_calls = 0

        def get_state_dict(self):
            return self.state

        def set_state_dict(self, state):
            self.set_calls += 1
            self.state = state

    fresh_opt = _FakeOptimizer(
        {
            "steps": 0,
            "loss_scale": 1.0,
            "param_groups.0.lr": 5e-4,
            "param_groups.0.steps": 0,
            "param_groups.0.weight_decay": 0.05,
            "muon": {"ns_steps": 7, "nesterov": False, "param_groups.0.lr": 2e-3},
        }
    )
    restored_state = {
        "steps": 10,
        "loss_scale": 256.0,
        "param_groups.0.lr": 1e-3,
        "param_groups.0.steps": 10,
        "param_groups.0.weight_decay": 0,  # int 0 in restored state must not truncate fresh float 0.05
        "muon": {"ns_steps": 5, "nesterov": True, "param_groups.0.lr": 1e-3},
    }

    class _FakeStateIO:
        def load(self, trainer, path):
            trainer.optimizer.set_state_dict(
                {k: (dict(v) if isinstance(v, dict) else v) for k, v in restored_state.items()}
            )
            return 10

    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, fake_provider)
    monkeypatch.setattr(ckpts, "_state_io", lambda: _FakeStateIO())
    trainer = SimpleNamespace(optimizer=fresh_opt)
    assert ckpts.load(trainer, str(tmp_path / "ckpt-step-10")) == 10
    assert fresh_opt.state["steps"] == 10 and fresh_opt.state["loss_scale"] == 256.0
    assert fresh_opt.state["param_groups.0.steps"] == 10
    assert fresh_opt.state["param_groups.0.lr"] == 5e-4
    assert fresh_opt.state["param_groups.0.weight_decay"] == 0.05
    assert fresh_opt.state["muon"] == {"ns_steps": 7, "nesterov": False, "param_groups.0.lr": 2e-3}
    assert fresh_opt.set_calls == 2  # 1 load + 1 scalar reapply

    # No-op reapply skips redundant set_state_dict.
    same_opt = _FakeOptimizer({k: (dict(v) if isinstance(v, dict) else v) for k, v in restored_state.items()})
    assert ckpts.load(SimpleNamespace(optimizer=same_opt), str(tmp_path / "ckpt-step-10")) == 10
    assert same_opt.set_calls == 1

    # Real on-disk DCP index/header find_resume: mismatch detection, step>=total_steps warning, missing/invalid header.
    tt_dir = tmp_path / "tt_resume"
    base_cfg = read_config(job_config(out=tt_dir, fmt="tt"))
    _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / "state", {"step": 2, "job": sft_resume_identity(base_cfg)})
    (tt_dir / "ckpt-step-2" / "trainer_state.json").write_text('{"step": 2}')

    matching = Checkpoints(base_cfg.checkpoint, sft_resume_identity(base_cfg), fake_provider)
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
        assert matching.find_resume(total_steps=2) == str(tt_dir / "ckpt-step-2")
    assert "has nothing left to train" in caplog.text

    # resume_state=False ignores existing state/ directories completely (even with mismatched identity).
    no_resume_ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(tt_dir), format="hf", resume_state=False),
        {"different": True},
        SimpleNamespace(exports_hf=True, base_model="org/dummy"),
    )
    assert no_resume_ckpts.find_resume(total_steps=10) is None

    # SFTStrategy.prepare() fails fast on mismatched resume state BEFORE building/loading the dataset provider.
    from ttml.jobs.strategies import get_strategy

    mismatch_cfg = read_config(job_config(out=tt_dir, fmt="tt", seed=99, lora=False))
    from dataclasses import replace as dc_replace

    mismatch_cfg = dc_replace(
        mismatch_cfg,
        model=dc_replace(mismatch_cfg.model, provider="stub_res_model"),
        data=dc_replace(mismatch_cfg.data, provider="should_not_build"),
    )
    from ttml.jobs import EmptyOptions, register_dataset_provider

    built_dataset: list[bool] = []
    register_model_provider(
        "stub_res_model",
        type(
            "M",
            (),
            {
                "Options": EmptyOptions,
                "exports_hf": False,
                "base_model": None,
                "tokenizer": None,
                "__init__": lambda s, *a: None,
            },
        ),
    )

    def _should_not_build(*a):
        built_dataset.append(True)

    _should_not_build.Options = EmptyOptions  # type: ignore[attr-defined]
    register_dataset_provider("should_not_build", _should_not_build)
    with expect_error(ValueError, r"seed: 0 when it was saved, 99 now"):
        get_strategy("sft").prepare(mismatch_cfg)
    assert not built_dataset, "find_resume() should fail before building/loading the dataset"

    for overrides, pattern in [
        ({"gradient_accumulation_steps": 2}, r"gradient_accumulation_steps: 1 when it was saved, 2 now"),
        ({"optimizer": {"type": "AdamW", "lr": 1e-3, "amsgrad": True}}, r"amsgrad: missing when it was saved"),
        ({"precision": {"master_dtype": "float32"}}, r"precision: None when it was saved"),
    ]:
        diff_cfg = read_config(job_config(out=tt_dir, fmt="tt", **overrides))
        with expect_error(ValueError, pattern):
            Checkpoints(diff_cfg.checkpoint, sft_resume_identity(diff_cfg), fake_provider).find_resume(10)

    bad_hdr_dir = tmp_path / "bad_hdr"
    _write_minimal_dcp_state(bad_hdr_dir / "ckpt-step-1" / "state", {"step": 1})
    (bad_hdr_dir / "ckpt-step-1" / "trainer_state.json").write_text('{"step": 1}')
    with expect_error(ValueError, "no ttml.jobs run saved it"):
        Checkpoints(CheckpointSettings(output_dir=str(bad_hdr_dir), format="tt"), {}, fake_provider).find_resume(10)

    bad_step_dir = tmp_path / "bad_step"
    _write_minimal_dcp_state(bad_step_dir / "ckpt-step-1" / "state", {"step": True, "job": {}})
    (bad_step_dir / "ckpt-step-1" / "trainer_state.json").write_text('{"step": 1}')
    with expect_error(ValueError, "invalid 'step'"):
        Checkpoints(CheckpointSettings(output_dir=str(bad_step_dir), format="tt"), {}, fake_provider).find_resume(10)


def test_mid_setup_resume_failure_cleans_up_trainer_before_closing_mesh(registries, expect_error):
    events: list[str] = []
    trainer_ref: list[weakref.ref] = []

    class _FakeMesh:
        def open(self):
            events.append("open")

        def close(self):
            assert trainer_ref and trainer_ref[0]() is None, "trainer must be GC'd before mesh.close()"
            events.append("close")

    class _FailingResumeTrainer:
        def load_checkpoint(self, path):
            raise RuntimeError("corrupt shard during resume")

    class _ResumeFailStrategy:
        name = "resume_fail"
        config_key = "resume_fail_config"

        def read_config(self, cfg):
            return SimpleNamespace(strategy="resume_fail")

        def resume_identity(self, cfg):
            return {}

        def prepare(self, cfg, *, dataset=None):
            return PreparedRun(
                strategy=self,
                config=cfg,
                seed=0,
                mesh=_FakeMesh(),
                model_provider=SimpleNamespace(tokenizer=None, build=lambda: BuiltModel(model="m", base="m")),
                total_steps=4,
                resume_path="/tmp/ckpt-step-2",
            )

        def build_trainer(self, prepared, built, callbacks):
            tr = _FailingResumeTrainer()
            trainer_ref.append(weakref.ref(tr))
            return tr

    register_strategy(_ResumeFailStrategy())
    rec = Record()
    job = TrainingJob([rec])
    with expect_error(RuntimeError, "corrupt shard during resume"):
        job.setup({"training_config": {"resume_fail_config": {}}})
    assert job.trainer is None and rec.events == [("setup_error", "RuntimeError")]
    job.cleanup()
    assert events == ["open", "close"]
    with expect_error(RuntimeError, "must succeed before train"):
        job.train()


# ── Device tests: PEFT/HF/TT save, keep_last, resume parity, updated LR, and non-HF tt resume ──


@pytest.mark.requires_device
def test_a_lora_run_validates_and_saves_peft_adapters_with_keep_last(hf_dir, tmp_path):
    """LoRA run writes PEFT adapter + trainer_state.json, rotates with keep_last, and tracks epoch."""
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from safetensors.numpy import load_file

    # 8 examples, batch_size=2, grad_accum=2 -> 2 optimizer steps/epoch, so steps 3 and 4 run in epoch 1.
    cfg = job_config(
        hf_dir,
        tmp_path,
        max_steps=4,
        gradient_accumulation_steps=2,
        eval_every=2,
        model_save_interval=1,
    )
    sft_block(cfg)["checkpoint"]["keep_last"] = 2
    record = Record()
    run_job(TrainingJob([record], dataset=provider()), cfg)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-3", "ckpt-step-4"]
    assert [step for step, _ in record.of("eval")] == [0, 2, 4]
    assert record.of("save") == [(s, str(tmp_path / f"ckpt-step-{s}")) for s in (1, 2, 3, 4)]
    evals = dict(record.of("eval"))
    for step in (3, 4):
        ckpt_dir = tmp_path / f"ckpt-step-{step}"
        files = sorted(p.name for p in ckpt_dir.iterdir())
        assert files == ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
        adapter_cfg = json.loads((ckpt_dir / "adapter_config.json").read_text())
        assert adapter_cfg["base_model_name_or_path"] == str(hf_dir) and adapter_cfg["r"] == 4
        state = json.loads((ckpt_dir / "trainer_state.json").read_text())
        assert state["step"] == step and state["epoch"] == 1
        assert state["train_loss"] == pytest.approx(record.step_losses[step])
        assert state["val_loss"] == (pytest.approx(evals[step]) if step in evals else None)

    adapter_tensors = load_file(str(tmp_path / "ckpt-step-4" / "adapter_model.safetensors"))
    assert adapter_tensors and all(np.all(np.isfinite(arr.astype(np.float32))) for arr in adapter_tensors.values())
    assert any(np.max(np.abs(arr.astype(np.float32))) > 0 for k, arr in adapter_tensors.items() if "lora_B" in k)
    base = transformers.AutoModelForCausalLM.from_pretrained(str(hf_dir))
    assert peft.PeftModel.from_pretrained(base, str(tmp_path / "ckpt-step-4")) is not None


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "fmt,lora,sched",
    [("peft", True, "identity"), ("tt", True, "warmup_linear"), ("hf", False, "identity")],
    ids=["peft_with_resume_state", "tt_lora_warmup_linear", "hf_full_with_resume_state"],
)
def test_a_run_resumes_from_its_last_state(hf_dir, tmp_path, fmt, lora, sched):
    straight: dict[str, bytes] = {}
    mid: dict[str, bytes] = {}

    def make_cfg(out, steps):
        extra = {"scheduler_type": sched, "warmup_steps": 2, "lr_schedule_steps": 4} if sched != "identity" else {}
        c = job_config(
            hf_dir, out, lora=lora, fmt=fmt, max_steps=steps, eval_on_start=False, eval_on_end=False, **extra
        )
        if fmt != "tt":
            sft_block(c)["checkpoint"]["resume_state"] = True
        return c

    run_job(TrainingJob([KeepWeights(straight)], dataset=provider()), make_cfg(tmp_path / "straight", 4))
    run_job(TrainingJob([KeepWeights(mid)], dataset=provider()), make_cfg(tmp_path / "resumed", 2))

    resumed: dict[str, bytes] = {}
    rec = Record()
    job = TrainingJob([rec, KeepWeights(resumed)], dataset=provider())
    try:
        job.setup(make_cfg(tmp_path / "resumed", 4))
        assert job.trainer.step == 2, "must resume from step-2 checkpoint"
        job.train()
        assert job.trainer.step == 4
    finally:
        job.cleanup()
    assert [step for step, _ in rec.of("step")] == [3, 4]
    assert straight and straight != mid, "steps 3-4 must update trained weights"
    assert resumed == straight


@pytest.mark.requires_device
def test_a_run_resumes_only_a_state_its_config_matches_and_applies_new_lr(hf_dir, tmp_path, caplog, expect_error):
    base_dir = tmp_path / "base"
    run_job(
        TrainingJob(dataset=provider()),
        job_config(hf_dir, base_dir, fmt="tt", max_steps=2, eval_on_start=False, eval_on_end=False),
    )
    different = job_config(hf_dir, base_dir, fmt="tt", max_steps=4, seed=99, eval_on_start=False, eval_on_end=False)
    refused_before_device(different, ValueError, r"seed: 0 when it was saved, 99 now", expect_error)

    # Resuming at step == max_steps with a new lr warns, updates live optimizer LRs, and preserves optimizer step count.
    at_end = job_config(
        hf_dir,
        base_dir,
        fmt="tt",
        max_steps=2,
        optimizer={"type": "AdamW", "lr": 5e-4},
        eval_on_start=False,
        eval_on_end=False,
    )
    job = TrainingJob(dataset=provider())
    try:
        with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
            job.setup(at_end)
        assert job.trainer.step == 2 and job.trainer.optimizer.get_steps() == 2
        assert job.trainer.optimizer.get_group_lrs() == [pytest.approx(5e-4)]
        assert job.trainer.optimizer.get_initial_group_lrs() == [pytest.approx(5e-4)]
        job.train()
    finally:
        job.cleanup()
    assert "has nothing left to train" in caplog.text

    # Running an actual training step after scalar re-application advances optimizer step and diverges from original lr.
    out_same, out_low = tmp_path / "same_lr", tmp_path / "low_lr"
    shutil.copytree(base_dir, out_same)
    shutil.copytree(base_dir, out_low)
    same_weights: dict[str, bytes] = {}
    low_weights: dict[str, bytes] = {}
    run_job(
        TrainingJob([KeepWeights(same_weights)], dataset=provider()),
        job_config(
            hf_dir,
            out_same,
            fmt="tt",
            max_steps=3,
            optimizer={"type": "AdamW", "lr": 1e-3},
            eval_on_start=False,
            eval_on_end=False,
        ),
    )
    low_rec = Record()
    low_job = TrainingJob([low_rec, KeepWeights(low_weights)], dataset=provider())
    try:
        low_job.setup(
            job_config(
                hf_dir,
                out_low,
                fmt="tt",
                max_steps=3,
                optimizer={"type": "AdamW", "lr": 5e-4},
                eval_on_start=False,
                eval_on_end=False,
            )
        )
        low_job.train()
        assert low_job.trainer.optimizer.get_steps() == 3
    finally:
        low_job.cleanup()
    assert math.isfinite(low_rec.step_losses[3]) and low_rec.step_losses[3] > 0
    assert low_weights and low_weights != same_weights


@pytest.mark.requires_device
def test_a_full_fine_tune_saves_a_huggingface_model(hf_dir, tmp_path):
    transformers = pytest.importorskip("transformers")
    from safetensors.numpy import load_file

    cfg = job_config(hf_dir, tmp_path, lora=False, fmt="hf", max_steps=2, eval_on_start=False, eval_on_end=False)
    run_job(TrainingJob(dataset=provider()), cfg)
    ckpt_dir = tmp_path / "ckpt-step-2"
    files = {p.name for p in ckpt_dir.iterdir()}
    assert {"model.safetensors", "config.json", "trainer_state.json"} <= files
    ttml.models.check_hf(str(ckpt_dir), max_sequence_length=SEQ)
    init_weights = load_file(str(hf_dir / "model.safetensors"))
    saved_weights = load_file(str(ckpt_dir / "model.safetensors"))
    assert saved_weights and all(np.all(np.isfinite(arr.astype(np.float32))) for arr in saved_weights.values())
    assert any(not np.array_equal(init_weights[k], saved_weights[k]) for k in init_weights)
    assert transformers.AutoModelForCausalLM.from_pretrained(str(ckpt_dir)) is not None


@pytest.mark.requires_device
@pytest.mark.parametrize("lora", [True, False], ids=["lora_trainable_only", "full_weights"])
def test_a_tt_checkpoint_is_the_dcp_state_alone(hf_dir, tmp_path, lora):
    cfg = job_config(hf_dir, tmp_path, lora=lora, fmt="tt", max_steps=2, eval_on_start=False, eval_on_end=False)
    run_job(TrainingJob(dataset=provider()), cfg)
    ckpt_dir = tmp_path / "ckpt-step-2"
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["state", "trainer_state.json"]
    state = json.loads((ckpt_dir / "trainer_state.json").read_text())
    assert state["format"] == "tt"
    param_names = [k for k, entry in dcp.read_index(str(ckpt_dir / "state")).entries.items() if entry.role == "param"]
    assert param_names
    if lora:
        assert all("lora_A" in n or "lora_B" in n for n in param_names)
    else:
        assert any("qkv_linear" in n for n in param_names)


@pytest.mark.requires_device
def test_a_non_hf_model_saves_and_resumes_tt_checkpoints(tmp_path, registries):
    from sft_test_helpers import tiny_llama

    from ttml.jobs import EmptyOptions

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
    tt_cfg = {
        "training_config": {
            "seed": 0,
            "batch_size": 2,
            "validation_batch_size": 2,
            "max_steps": 2,
            "eval_every": 0,
            "checkpoint_dir": str(tmp_path),
            "model_save_interval": 2,
            "optimizer": {"type": "AdamW", "lr": 1e-3},
            "sft_config": {
                "model": {"provider": "random_llama"},
                "data": {"provider": "in_memory"},
                "eval_on_start": False,
                "eval_on_end": False,
                "checkpoint": {"format": "tt"},
            },
        },
        "transformer_config": {"max_sequence_length": SEQ},
    }
    run_job(TrainingJob(dataset=provider()), tt_cfg)
    assert sorted(p.name for p in (tmp_path / "ckpt-step-2").iterdir()) == ["state", "trainer_state.json"]

    resumed_cfg = {**tt_cfg, "training_config": {**tt_cfg["training_config"], "max_steps": 3}}
    job = TrainingJob(dataset=provider())
    try:
        job.setup(resumed_cfg)
        assert job.trainer.step == 2
        job.train()
        assert job.trainer.step == 3
    finally:
        job.cleanup()
    state3 = json.loads((tmp_path / "ckpt-step-3" / "trainer_state.json").read_text())
    assert state3["step"] == 3 and math.isfinite(state3["train_loss"]) and state3["train_loss"] > 0
