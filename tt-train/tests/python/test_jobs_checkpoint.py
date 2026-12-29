# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoints and resume for ``ttml.jobs``: formats (``peft``, ``hf``, ``tt``), atomic commit & rotation,
resume identity, optimizer hyperparameter re-application, and device round-trips."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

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
    TrainingJob,
    read_config,
    register_model_provider,
)
from ttml.jobs.checkpoint import Checkpoints, _RunLosses, optimizer_identity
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


# ── Device-free: format rules, _RunLosses, symlinks, pre-overwrite invalidation, identity, hyperparam resume ──


def test_checkpoint_format_save_cadence_and_tilde_expansion(tmp_path, monkeypatch, expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        ckpt = read_config(job_config(out=tmp_path, lora=lora, fmt=fmt)).checkpoint
        assert ckpt is not None and ckpt.format == fmt

    with expect_error(ValueError, "needs training_config.sft_config.lora"):
        read_config(job_config(out=tmp_path, lora=False, fmt="peft"))
    with expect_error(ValueError, "adapters are not merged"):
        read_config(job_config(out=tmp_path, lora=True, fmt="hf"))
    with expect_error(ValueError, r"format: Input should be 'peft', 'hf' or 'tt'"):
        read_config(job_config(out=tmp_path, fmt="auto"))

    # save_last=False with model_save_interval=0 would save nothing while still triggering resume -> refused.
    no_save = job_config(out=tmp_path, model_save_interval=0)
    sft_block(no_save)["checkpoint"]["save_last"] = False
    with expect_error(ValueError, "no checkpoints would be saved"):
        read_config(no_save)
    with expect_error(ValueError, "no checkpoints would be saved"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="tt", every=None, save_last=False),
            {},
            SimpleNamespace(),
        )

    periodic_only = job_config(out=tmp_path, model_save_interval=2)
    sft_block(periodic_only)["checkpoint"]["save_last"] = False
    assert read_config(periodic_only).checkpoint.save_last is False and read_config(periodic_only).checkpoint.every == 2

    # checkpoint_dir expands `~` symmetrically with model_source and model_config.
    monkeypatch.setenv("HOME", str(tmp_path))
    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/dummy")
    tilde_ckpts = Checkpoints(CheckpointSettings(output_dir="~/runs/sft", format="tt"), {}, fake_provider)
    assert tilde_ckpts.output_dir == tmp_path / "runs" / "sft"

    # Non-HF provider (exports_hf=False) accepts format='tt' and refuses 'peft'/'hf'.
    no_hf = SimpleNamespace(exports_hf=False, base_model=None)
    for fmt in ("peft", "hf"):
        with expect_error(ValueError, "save 'tt' checkpoints"):
            Checkpoints(
                CheckpointSettings(output_dir=str(tmp_path), format=fmt),
                {},
                no_hf,
                lora=SimpleNamespace() if fmt == "peft" else None,
            )


def test_run_losses_accepts_positional_kwarg_and_dict_metrics_with_step_freshness(tmp_path, monkeypatch):
    losses = _RunLosses()
    losses.on_step_end(None, 1, 2.5, 1e-3)
    assert losses.train_loss == 2.5 and losses.train_step == 1
    losses.on_step_end(None, 2, loss=1.75)
    assert losses.train_loss == 1.75 and losses.train_step == 2
    losses.on_step_end(None, 3, {"train_loss": 0.9})
    assert losses.train_loss == 0.9 and losses.train_step == 3
    losses.on_step_end(None, 4, metrics={"loss": 0.5})
    assert losses.train_loss == 0.5 and losses.train_step == 4

    # Freshness: saving at step 5 when last recorded train_step was 4 writes train_loss=None.
    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, fake_provider)
    ckpts.losses = losses
    monkeypatch.setattr(ckpts, "_state_io", lambda: SimpleNamespace(save=lambda tr, p: None))
    ckpts.save(SimpleNamespace(step=5, epoch=1))
    state = json.loads((tmp_path / "ckpt-step-5" / "trainer_state.json").read_text())
    assert state["train_loss"] is None and state["val_loss"] is None


def test_symlink_hardening_pre_overwrite_invalidation_and_rotation(tmp_path, monkeypatch, expect_error):
    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    out = tmp_path / "run"
    out.mkdir()
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(out), format="tt", keep_last=1), {"k": 1}, fake_provider)

    # Create a real external state directory and symlink state/ and trainer_state.json inside ckpt-step-10.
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

    # Incomplete directory (trainer_state.json without state/index.json) is ignored during saves_state=True rotation.
    incomplete = out / "ckpt-step-1"
    incomplete.mkdir()
    (incomplete / "trainer_state.json").write_text("{}")
    assert not ckpts._is_complete_checkpoint(incomplete)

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


def test_optimizer_identity_and_hyperparameter_reapplication_on_resume(tmp_path, monkeypatch, expect_error):
    from ttml.common.muon_optimizer import DEFAULT_ADAMW_MODULES

    # SGD momentum <= 0.0 allocates no momentum buffers in C++ sgd.cpp -> has_momentum must be absent.
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.0}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": -0.1}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.9}) == {"type": "SGD", "has_momentum": True}

    # MuonWithAdamW normalizes explicit DEFAULT_ADAMW_MODULES to match omitted, and defaults muon.momentum to 0.95.
    assert optimizer_identity({"type": "MuonWithAdamW"}) == optimizer_identity(
        {"type": "MuonWithAdamW", "adamw_modules": list(DEFAULT_ADAMW_MODULES)}
    )
    assert optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}}) == optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.95}}
    )
    assert optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.0}}
    ) != optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}})

    # Resuming re-applies allowlisted hyperparameters while preserving restored per-group progress counters.
    class _FakeOptimizer:
        def __init__(self, state):
            self.state = state

        def get_state_dict(self):
            return self.state

        def set_state_dict(self, state):
            self.state = state

    fresh_opt = _FakeOptimizer(
        {"steps": 0, "param_groups.0.lr": 5e-4, "param_groups.0.steps": 0, "param_groups.0.weight_decay": 0.05}
    )
    restored_state = {
        "steps": 10,
        "param_groups.0.lr": 1e-3,
        "param_groups.0.steps": 10,
        "param_groups.0.weight_decay": 0.01,
    }

    class _FakeStateIO:
        def load(self, trainer, path):
            trainer.optimizer.set_state_dict(dict(restored_state))
            return 10

    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, fake_provider)
    monkeypatch.setattr(ckpts, "_state_io", lambda: _FakeStateIO())
    trainer = SimpleNamespace(optimizer=fresh_opt)
    assert ckpts.load(trainer, str(tmp_path / "ckpt-step-10")) == 10
    assert fresh_opt.state["steps"] == 10
    assert fresh_opt.state["param_groups.0.steps"] == 10
    assert fresh_opt.state["param_groups.0.lr"] == 5e-4
    assert fresh_opt.state["param_groups.0.weight_decay"] == 0.05

    # Resume identity catches gradient_accumulation_steps and structural optimizer mismatches before device open.
    tt_dir = tmp_path / "tt_resume"
    state_dir = tt_dir / "ckpt-step-2" / "state"
    state_dir.mkdir(parents=True)
    base_cfg = read_config(job_config(out=tt_dir, fmt="tt"))
    (tt_dir / "ckpt-step-2" / "trainer_state.json").write_text('{"step": 2}')
    (state_dir / "index.json").write_text("{}")
    monkeypatch.setattr(dcp, "read_header", lambda _p: {"step": 2, "job": sft_resume_identity(base_cfg)})
    changed_accum = read_config(job_config(out=tt_dir, fmt="tt", gradient_accumulation_steps=2))
    with expect_error(ValueError, "gradient_accumulation_steps: 1 when it was saved, 2 now"):
        Checkpoints(changed_accum.checkpoint, sft_resume_identity(changed_accum), fake_provider).find_resume(10)


# ── Device tests: PEFT/HF/TT save, keep_last, resume parity, and non-HF tt resume ──


@pytest.mark.requires_device
def test_a_lora_run_validates_and_saves_peft_adapters_with_keep_last(hf_dir, tmp_path):
    """LoRA run writes PEFT adapter + trainer_state.json, rotates with keep_last, and tracks epoch."""
    cfg = job_config(hf_dir, tmp_path, max_steps=4, eval_every=2, model_save_interval=1)
    sft_block(cfg)["checkpoint"]["keep_last"] = 2
    record = Record()
    run_job(TrainingJob([record], dataset=provider()), cfg)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-3", "ckpt-step-4"]
    for step in (3, 4):
        files = sorted(p.name for p in (tmp_path / f"ckpt-step-{step}").iterdir())
        assert files == ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
        state = json.loads((tmp_path / f"ckpt-step-{step}" / "trainer_state.json").read_text())
        assert state["step"] == step and state["epoch"] == 1 and math.isfinite(state["train_loss"])


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "fmt,lora",
    [("peft", True), ("tt", True), ("hf", False)],
    ids=["peft_with_resume_state", "tt_lora", "hf_full_with_resume_state"],
)
def test_a_run_resumes_from_its_last_state(hf_dir, tmp_path, fmt, lora):
    straight: dict[str, bytes] = {}

    def make_cfg(out, steps):
        c = job_config(hf_dir, out, lora=lora, fmt=fmt, max_steps=steps, eval_on_start=False, eval_on_end=False)
        if fmt != "tt":
            sft_block(c)["checkpoint"]["resume_state"] = True
        return c

    run_job(TrainingJob([KeepWeights(straight)], dataset=provider()), make_cfg(tmp_path / "straight", 4))
    run_job(TrainingJob(dataset=provider()), make_cfg(tmp_path / "resumed", 2))
    resumed: dict[str, bytes] = {}
    run_job(TrainingJob([KeepWeights(resumed)], dataset=provider()), make_cfg(tmp_path / "resumed", 4))
    assert resumed == straight


@pytest.mark.requires_device
def test_a_run_resumes_only_a_state_its_config_matches(hf_dir, tmp_path, expect_error):
    run_job(
        TrainingJob(dataset=provider()),
        job_config(hf_dir, tmp_path, fmt="tt", max_steps=2, eval_on_start=False, eval_on_end=False),
    )
    different = job_config(hf_dir, tmp_path, fmt="tt", max_steps=4, seed=99, eval_on_start=False, eval_on_end=False)
    refused_before_device(different, ValueError, r"seed: 0 when it was saved, 99 now", expect_error)


@pytest.mark.requires_device
def test_a_non_hf_model_saves_and_resumes_tt_checkpoints(tmp_path, registries):
    from sft_test_helpers import tiny_llama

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
