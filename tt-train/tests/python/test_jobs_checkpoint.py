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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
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
    BuiltModel,
    CheckpointSettings,
    InMemoryProvider,
    JobCallback,
    PreparedRun,
    TrainingJob,
    read_config,
    register_model_provider,
    register_strategy,
)
from ttml.jobs.checkpoint import Checkpoints, optimizer_identity, precision_identity
from ttml.jobs.strategies.sft import sft_resume_identity, sft_run_config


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


# ── Device-free: format rules, constructor/filesystem guards, trainer.metrics, symlinks, rotation, identity, resume ──


def test_checkpoint_format_cadence_constructor_and_path_guards(tmp_path, monkeypatch, expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        ckpt = read_config(job_config(out=tmp_path, lora=lora, fmt=fmt), has_dataset=True).checkpoint
        assert ckpt is not None and ckpt.format == fmt

    with expect_error(ValueError, "needs training_config.sft_config.lora"):
        read_config(job_config(out=tmp_path, lora=False, fmt="peft"), has_dataset=True)
    with expect_error(ValueError, "adapters are not merged"):
        read_config(job_config(out=tmp_path, lora=True, fmt="hf"), has_dataset=True)
    with expect_error(ValueError, r"format: Input should be 'peft', 'hf' or 'tt'"):
        read_config(job_config(out=tmp_path, fmt="auto"), has_dataset=True)

    # Schema checks for missing format, bool/zero keep_last, blank checkpoint_dir / base_model, and null defaults.
    missing_fmt = job_config(out=tmp_path)
    sft_block(missing_fmt)["checkpoint"] = {}
    with expect_error(ValueError, r"checkpoint\.format"):
        read_config(missing_fmt, has_dataset=True)
    for bad_keep in (True, 0, -1):
        bad_cfg = job_config(out=tmp_path)
        sft_block(bad_cfg)["checkpoint"]["keep_last"] = bad_keep
        with expect_error(ValueError, "keep_last"):
            read_config(bad_cfg, has_dataset=True)
    with expect_error(ValueError, "checkpoint_dir"):
        read_config(job_config(out="   "), has_dataset=True)
    blank_base = job_config(out=tmp_path)
    sft_block(blank_base)["checkpoint"]["base_model_name_or_path"] = "   "
    with expect_error(ValueError, "base_model_name_or_path"):
        read_config(blank_base, has_dataset=True)
    null_defaults = job_config(out=tmp_path, checkpoint_dir=None, model_save_interval=None)
    parsed_nulls = read_config(null_defaults, has_dataset=True)
    assert parsed_nulls.checkpoint.output_dir == "checkpoints" and parsed_nulls.checkpoint.every is None

    # model_save_interval > 0 without sft_config.checkpoint is refused rather than silently saving nothing.
    no_ckpt_block = job_config(model_save_interval=2)
    with expect_error(ValueError, "sft_config\\.checkpoint is not set"):
        read_config(no_ckpt_block, has_dataset=True)

    # save_last=False with model_save_interval=0 (or invalid every / bool flags on CheckpointSettings) is refused.
    no_save = job_config(out=tmp_path, model_save_interval=0)
    sft_block(no_save)["checkpoint"]["save_last"] = False
    with expect_error(ValueError, "no checkpoints would be saved"):
        read_config(no_save, has_dataset=True)
    for bad_every in (0, -1, True):
        with expect_error(ValueError, r"every|greater than 0|valid integer"):
            CheckpointSettings(output_dir=str(tmp_path), format="tt", every=bad_every, save_last=False)
    with expect_error(ValueError, r"save_last|valid boolean"):
        CheckpointSettings(output_dir=str(tmp_path), format="tt", save_last="yes")  # type: ignore[arg-type]
    with expect_error(ValueError, r"resume_state|valid boolean"):
        CheckpointSettings(output_dir=str(tmp_path), format="tt", resume_state=1)  # type: ignore[arg-type]
    with expect_error(ValueError, r"fresh|valid boolean"):
        CheckpointSettings(output_dir=str(tmp_path), format="tt", fresh="yes")  # type: ignore[arg-type]
    with expect_error(ValueError, "no checkpoints would be saved"):
        CheckpointSettings(output_dir=str(tmp_path), format="tt", every=None, save_last=False)

    periodic_only = job_config(out=tmp_path, model_save_interval=2)
    sft_block(periodic_only)["checkpoint"]["save_last"] = False
    parsed_periodic = read_config(periodic_only, has_dataset=True)
    assert parsed_periodic.checkpoint.save_last is False and parsed_periodic.checkpoint.every == 2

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

    # Non-JSON identity / run_config, custom base_model_name_or_path, and non-HF provider guards.
    with expect_error(ValueError, "not valid JSON"):
        Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {"x": float("nan")}, fake_provider)
    with expect_error(ValueError, "run_config is not valid JSON"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tmp_path), format="tt"),
            {},
            fake_provider,
            run_config={"lr": float("inf")},
        )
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

    # model_source inside checkpoint_dir is refused pre-device so saving/rotation can never overwrite or delete it
    # (both for HfModelProvider.directory and custom ModelProvider.hf_source_dir).
    src_inside = tmp_path / "run_owned" / "ckpt-step-2"
    src_inside.mkdir(parents=True)
    for model_stub in (
        SimpleNamespace(exports_hf=True, base_model=str(src_inside), directory=str(src_inside)),
        SimpleNamespace(exports_hf=True, base_model=str(src_inside), hf_source_dir=str(src_inside)),
    ):
        with expect_error(ValueError, "is inside training_config.checkpoint_dir"):
            Checkpoints(
                CheckpointSettings(output_dir=str(tmp_path / "run_owned"), format="peft"),
                {},
                model_stub,
                lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
            )

    # atomic_write_text cleans up its sibling temp file when os.replace fails.
    from ttml.common.utils import atomic_write_text

    fail_dir = tmp_path / "atomic_fail"
    fail_dir.mkdir()
    monkeypatch.setattr("ttml.common.utils.os.replace", lambda *_a: (_ for _ in ()).throw(OSError("replace failed")))
    with expect_error(OSError, "replace failed"):
        atomic_write_text(fail_dir / "out.json", "{}\n")
    assert list(fail_dir.iterdir()) == [], "temp file must be unlinked on failure"


def test_trainer_metrics_freshness_nan_sanitization_and_umask_permissions(tmp_path, monkeypatch, expect_error):
    fake_provider = SimpleNamespace(exports_hf=False, base_model=None)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), {}, fake_provider)
    monkeypatch.setattr(ckpts, "_state_io", lambda: SimpleNamespace(save=lambda tr, p: None))

    # Step 4 matches val_step; trainer_state.json respects umask (not hardcoded 0o600).
    old_umask = os.umask(0o022)
    try:
        ckpts.save(SimpleNamespace(step=4, epoch=0, metrics={"train_loss": 0.5, "val_loss": 1.25, "val_step": 4}))
    finally:
        os.umask(old_umask)
    marker4 = tmp_path / "ckpt-step-4" / "trainer_state.json"
    assert stat.S_IMODE(marker4.stat().st_mode) == 0o644
    state4 = json.loads(marker4.read_text())
    assert state4["train_loss"] == 0.5 and state4["val_loss"] == 1.25 and state4["metrics"]["val_loss"] == 1.25

    # Stale val_step and non-finite losses serialize as null (both top-level and inside metrics).
    ckpts.save(SimpleNamespace(step=5, epoch=1, metrics={"train_loss": 0.4, "val_loss": 1.25, "val_step": 4}))
    state5 = json.loads((tmp_path / "ckpt-step-5" / "trainer_state.json").read_text())
    assert state5["train_loss"] == 0.4 and state5["val_loss"] is None and state5["metrics"]["val_loss"] == 1.25
    ckpts.save(
        SimpleNamespace(step=6, epoch=1, metrics={"train_loss": float("nan"), "val_loss": float("inf"), "val_step": 6})
    )
    state6 = json.loads((tmp_path / "ckpt-step-6" / "trainer_state.json").read_text())
    assert state6["train_loss"] is None and state6["metrics"]["train_loss"] is None
    assert state6["val_loss"] is None and state6["metrics"]["val_loss"] is None
    for bad_step in (-1, True, 1.5):
        with expect_error(ValueError, "trainer.step"):
            ckpts.save(SimpleNamespace(step=bad_step, epoch=0))


def test_symlink_hardening_pre_overwrite_invalidation_stale_state_and_rotation(tmp_path, monkeypatch, expect_error):
    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/dummy")
    out = tmp_path / "run"
    out.mkdir()
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(out), format="tt", keep_last=1), {"k": 1}, fake_provider)

    # Symlinked state/ and trainer_state.json are rejected by _is_complete_checkpoint() and find_resume().
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "index.json").write_text("{}")
    ext_marker = tmp_path / "ext_marker.json"
    ext_marker.write_text("{}")

    sym_state = out / "ckpt-step-10"
    sym_state.mkdir()
    (sym_state / "trainer_state.json").write_text("{}")
    (sym_state / "state").symlink_to(ext)
    assert not ckpts._is_complete_checkpoint(sym_state)
    with expect_error(ValueError, "no resumable state in newest checkpoint ckpt-step-10"):
        ckpts.find_resume(20)

    sym_marker = out / "ckpt-step-11"
    sym_marker.mkdir()
    (sym_marker / "state").mkdir()
    (sym_marker / "state" / "index.json").write_text("{}")
    (sym_marker / "trainer_state.json").symlink_to(ext_marker)
    assert not ckpts._is_complete_checkpoint(sym_marker) and not ckpts._has_marker(sym_marker)

    # Pre-overwrite invalidation: trainer_state.json as directory raises ValueError; failing save unlinks old marker.
    bad_marker_dir = out / "ckpt-step-2"
    bad_marker_dir.mkdir()
    (bad_marker_dir / "trainer_state.json").mkdir()
    with expect_error(ValueError, "exists and is a directory"):
        ckpts.save(SimpleNamespace(step=2, epoch=0))

    # Failing save inside export_peft invalidates the overwritten step, never commits trainer_state.json, and leaves
    # an older complete checkpoint alongside it untouched (rotation never runs before the write succeeds).
    older = out / "ckpt-step-1"
    older.mkdir()
    (older / "state").mkdir()
    (older / "state" / "index.json").write_text("{}")
    (older / "trainer_state.json").write_text('{"step": 1}')

    existing = out / "ckpt-step-3"
    existing.mkdir()
    (existing / "state").mkdir()
    (existing / "state" / "index.json").write_text("{}")
    (existing / "state.partial-killed").mkdir()
    (existing / "trainer_state.json").write_text('{"step": 3}')
    assert ckpts._is_complete_checkpoint(existing)

    peft_fail = Checkpoints(
        CheckpointSettings(output_dir=str(out), format="peft", resume_state=True, keep_last=1),
        {"k": 1},
        fake_provider,
        lora=SimpleNamespace(use_rslora=False, lora_dropout=0.0),
    )
    peft_fail.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    monkeypatch.setattr(peft_fail, "_state_io", lambda: SimpleNamespace(save=lambda tr, p: p.mkdir(parents=True)))
    monkeypatch.setattr(
        "ttml.formats.peft.export_peft",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full during export_peft")),
    )
    with expect_error(OSError, "disk full during export_peft"):
        peft_fail.save(SimpleNamespace(step=3, epoch=0))
    assert not (existing / "trainer_state.json").exists(), "failed overwrite must not commit trainer_state.json"
    assert not (existing / "state.partial-killed").exists(), "whole-dir cleanup removes killed state.partial-* dirs"
    assert (older / "trainer_state.json").is_file(), "older complete checkpoint must survive failed save"
    assert not peft_fail._is_complete_checkpoint(existing) and peft_fail._is_complete_checkpoint(older)

    # keep_last=1 rotation unlinks old trainer_state.json BEFORE shutil.rmtree runs, reserves one slot for the
    # just-saved step even when higher-step checkpoints exist, deletes all other complete checkpoints, leaves
    # incomplete/symlink/non-ASCII dirs untouched, and cleans stale state/ when resume_state=False.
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

    marker_gone_at_rmtree: list[tuple[str, bool]] = []
    real_rmtree = shutil.rmtree

    def _spy_rmtree(path, *a, **kw):
        p = Path(path)
        marker_gone_at_rmtree.append((p.name, not (p / "trainer_state.json").exists()))
        return real_rmtree(path, *a, **kw)

    monkeypatch.setattr("ttml.jobs.checkpoint.shutil.rmtree", _spy_rmtree)
    peft_ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(rot_out), format="peft", resume_state=False, keep_last=1),
        {"k": 1},
        fake_provider,
        lora=SimpleNamespace(use_rslora=True, lora_dropout=0.1),
        revision="rev-1",
    )
    with expect_error(RuntimeError, "Checkpoints.built must be set"):
        peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
    peft_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    peft_kwargs: list[dict] = []
    monkeypatch.setattr("ttml.formats.peft.export_peft", lambda *a, **kw: peft_kwargs.append(kw))
    peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert peft_kwargs == [
        {"base_model_name_or_path": "org/dummy", "revision": "rev-1", "use_rslora": True, "lora_dropout": 0.1}
    ]
    assert ("ckpt-step-1", True) in marker_gone_at_rmtree and ("ckpt-step-20", True) in marker_gone_at_rmtree
    assert not (rot_out / "ckpt-step-1").exists(), "oldest complete checkpoint rotated"
    assert not (rot_out / "ckpt-step-20").exists(), "keep_last=1 trims higher-step checkpoint when saving older step"
    assert (rot_out / "ckpt-step-2").is_dir() and not stale_state.exists(), "just-saved kept and stale state/ removed"
    assert (rot_out / "ckpt-step-5").is_dir() and (rot_out / "ckpt-step-²").is_dir()
    assert (rot_out / "ckpt-step-99").is_symlink()

    # Defense-in-depth: save() also refuses built.hf_source_dir inside output_dir before touching files.
    src_in_rot = rot_out / "ckpt-step-2"
    peft_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=str(src_in_rot))
    with expect_error(ValueError, "is inside training_config.checkpoint_dir"):
        peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
    assert (src_in_rot / "trainer_state.json").is_file()
    peft_ckpts.built = BuiltModel(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)

    # Pre-overwrite save() and clear_for_fresh() fail loudly (strict=True) when directory rename/removal fails.
    with monkeypatch.context() as mp:
        mp.setattr("ttml.jobs.checkpoint.os.rename", lambda *_a: (_ for _ in ()).throw(OSError("busy dir")))
        with expect_error(OSError, "busy dir"):
            peft_ckpts.save(SimpleNamespace(step=2, epoch=0))
        fresh_fail = Checkpoints(
            CheckpointSettings(output_dir=str(rot_out), format="tt", fresh=True), {}, fake_provider
        )
        with expect_error(OSError, "busy dir"):
            fresh_fail.clear_for_fresh()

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

    # Rotation aborts before rmtree if trainer_state.json cannot be unlinked, avoiding partial-delete corruption.
    from ttml.jobs.checkpoint import _remove_checkpoint_dir

    abort_dir = tmp_path / "abort_rot" / "ckpt-step-1"
    (abort_dir / "state").mkdir(parents=True)
    (abort_dir / "trainer_state.json").write_text('{"step": 1}')
    (abort_dir / "state" / "index.json").write_text("{}")
    with monkeypatch.context() as mp:
        mp.setattr(
            "ttml.jobs.checkpoint._unlink_if_file",
            lambda _p: (_ for _ in ()).throw(PermissionError("cannot unlink marker")),
        )
        _remove_checkpoint_dir(abort_dir, strict=False)
    assert (abort_dir / "trainer_state.json").is_file() and (abort_dir / "state" / "index.json").is_file()


def test_optimizer_identity_hyperparam_reapplication_and_find_resume(
    tmp_path, monkeypatch, caplog, registries, expect_error
):
    from ttml.common.muon_optimizer import DEFAULT_ADAMW_MODULES

    # SGD momentum <= 0.0 allocates no momentum buffers; YAML 1.1 scientific-notation strings like '9e-1' parse as
    # positive floats in C++ yaml-cpp; SGDComposite allocates unconditionally regardless of momentum.
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.0}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": -0.1}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": 0.9}) == {"type": "SGD", "has_momentum": True}
    assert optimizer_identity({"type": "SGD", "lr": "1e-2", "momentum": "9e-1"}) == {
        "type": "SGD",
        "has_momentum": True,
    }
    assert optimizer_identity(
        {"type": "SGD", "lr": 0.01, "momentum": 0.0, "param_groups": [{"modules": ["fc"], "momentum": "9e-1"}]}
    ) == {"type": "SGD", "param_groups": [{"modules": ["fc"], "has_momentum": True}]}
    assert optimizer_identity({"type": "SGD", "lr": 0.01, "momentum": "0e0"}) == {"type": "SGD"}
    assert optimizer_identity({"type": "SGDComposite", "lr": 0.01, "momentum": 0.0}) == optimizer_identity(
        {"type": "SGDComposite", "lr": 0.01, "momentum": 0.9}
    )
    # Explicit default booleans (amsgrad=False, kahan_summation=False) and construction-only allow_empty_param_groups
    # match omitted defaults on built-in optimizers, while True stays part of the identity.
    assert optimizer_identity({"type": "AdamW", "lr": 1e-4, "amsgrad": False, "allow_empty_param_groups": True}) == {
        "type": "AdamW"
    }
    assert optimizer_identity({"type": "AdamW", "amsgrad": True}) == {"type": "AdamW", "amsgrad": True}
    assert optimizer_identity(
        {"type": "AdamWComposite", "amsgrad": False, "kahan_summation": False, "allow_empty_param_groups": False}
    ) == {"type": "AdamWComposite"}
    assert optimizer_identity({"type": "AdamWComposite", "kahan_summation": True}) == {
        "type": "AdamWComposite",
        "kahan_summation": True,
    }
    assert optimizer_identity({"type": "MuonWithAdamW", "adamw": {"amsgrad": False}}) == optimizer_identity(
        {"type": "MuonWithAdamW"}
    )
    # Custom registered-optimizer options and per-group SGD has_momentum are preserved in identity; mutable keys stripped.
    assert optimizer_identity({"type": "CustomOpt", "lr": 1e-3, "custom_flag": True}) == {
        "type": "CustomOpt",
        "custom_flag": True,
    }
    assert optimizer_identity(
        {
            "type": "SGD",
            "momentum": 0.9,
            "param_groups": [{"modules": ["bias"], "momentum": 0.0}, {"modules": ["weight"], "lr": 1e-4}],
        }
    ) == {
        "type": "SGD",
        "has_momentum": True,
        "param_groups": [
            {"modules": ["bias"], "has_momentum": False},
            {"modules": ["weight"], "has_momentum": True},
        ],
    }

    # MuonWithAdamW normalizes explicit DEFAULT_ADAMW_MODULES, custom adamw_modules, and nested adamw/muon options.
    assert optimizer_identity({"type": "MuonWithAdamW"}) == optimizer_identity(
        {"type": "MuonWithAdamW", "adamw_modules": list(DEFAULT_ADAMW_MODULES)}
    )
    custom_muon = optimizer_identity({"type": "MuonWithAdamW", "adamw_modules": ("tok_emb", "fc", "tok_emb")})
    assert custom_muon == {"type": "MuonWithAdamW", "adamw_modules": ["fc", "tok_emb"]}
    assert custom_muon != optimizer_identity({"type": "MuonWithAdamW"})
    assert optimizer_identity({"type": "MuonWithAdamW", "adamw": {"lr": 1e-4}}) == optimizer_identity(
        {"type": "MuonWithAdamW"}
    )
    assert optimizer_identity({"type": "MuonWithAdamW", "adamw": {"amsgrad": True}}) == {
        "type": "MuonWithAdamW",
        "adamw": {"amsgrad": True},
    }
    assert optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}}) == optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.95}}
    )
    assert optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.0}}
    ) != optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}})
    assert precision_identity(None) is None and precision_identity({"master_dtype": "float32"}) == {
        "master_dtype": "float32"
    }

    # Resuming preserves progress counters/loss_scale, updates nested AND top-level (custom Python optimizer) mutable
    # scalars, does NOT truncate float->int, and skips set_state_dict when scalars already match.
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
            "lr": 5e-4,
            "weight_decay": 0.05,
            "param_groups.0.lr": 5e-4,
            "param_groups.0.steps": 0,
            "param_groups.0.weight_decay": 0.05,
            "muon": {"ns_steps": 7, "nesterov": False, "param_groups.0.lr": 2e-3},
        }
    )
    restored_state = {
        "steps": 10,
        "loss_scale": 256.0,
        "lr": 1e-3,
        "weight_decay": 0.01,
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
    assert fresh_opt.state["lr"] == 5e-4 and fresh_opt.state["weight_decay"] == 0.05
    assert fresh_opt.state["param_groups.0.steps"] == 10
    assert fresh_opt.state["param_groups.0.lr"] == 5e-4
    assert fresh_opt.state["param_groups.0.weight_decay"] == 0.05
    assert fresh_opt.state["muon"] == {"ns_steps": 7, "nesterov": False, "param_groups.0.lr": 2e-3}
    assert fresh_opt.set_calls == 2  # 1 load + 1 scalar reapply

    # No-op reapply skips redundant set_state_dict.
    same_opt = _FakeOptimizer({k: (dict(v) if isinstance(v, dict) else v) for k, v in restored_state.items()})
    assert ckpts.load(SimpleNamespace(optimizer=same_opt), str(tmp_path / "ckpt-step-10")) == 10
    assert same_opt.set_calls == 1

    # Real on-disk DCP index/header find_resume: picks newest step (10 over 9), logs config diffs on load,
    # enforces run-owned checkpoint_dir unless fresh=True, and checks every sft_resume_identity field.
    tt_dir = tmp_path / "tt_resume"
    base_cfg = read_config(job_config(out=tt_dir, fmt="tt", max_steps=10), has_dataset=True)
    base_identity = sft_resume_identity(base_cfg)
    assert base_identity["schema_version"] == 1 and base_identity["strategy"] == "sft"
    assert set(base_identity) == {
        "schema_version",
        "strategy",
        "model",
        "lora",
        "data",
        "optimizer",
        "precision",
        "run",
    }
    for st in (9, 10):
        _write_minimal_dcp_state(
            tt_dir / f"ckpt-step-{st}" / "state",
            {"step": st, "job": base_identity, "job_config": sft_run_config(base_cfg)},
        )
        (tt_dir / f"ckpt-step-{st}" / "trainer_state.json").write_text(json.dumps({"step": st}))

    matching = Checkpoints(base_cfg.checkpoint, base_identity, fake_provider, run_config=sft_run_config(base_cfg))
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
        assert matching.find_resume(total_steps=10) == str(tt_dir / "ckpt-step-10")
    assert "has nothing left to train" in caplog.text

    # load() logs non-identity settings that changed since the saved checkpoint (e.g. max_steps, lr).
    extended_cfg = read_config(
        job_config(out=tt_dir, fmt="tt", max_steps=20, optimizer={"type": "AdamW", "lr": 5e-4}), has_dataset=True
    )
    ext_ckpts = Checkpoints(
        extended_cfg.checkpoint,
        sft_resume_identity(extended_cfg),
        fake_provider,
        run_config=sft_run_config(extended_cfg),
    )
    monkeypatch.setattr(ext_ckpts, "_state_io", lambda: _FakeStateIO())
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="ttml.jobs.checkpoint"):
        ext_ckpts.load(SimpleNamespace(optimizer=same_opt), str(tt_dir / "ckpt-step-10"))
    assert "with changed settings:" in caplog.text and "max_steps: saved 10 != expected 20" in caplog.text

    # Run-owned checkpoint_dir: a non-resumable run (resume_state=False) or a resumable run facing only non-resumable
    # complete checkpoints refuses the directory unless checkpoint.fresh=True (which returns None and clears on demand).
    with expect_error(ValueError, "already holds complete checkpoints"):
        Checkpoints(
            CheckpointSettings(output_dir=str(tt_dir), format="hf", resume_state=False),
            {"different": True},
            SimpleNamespace(exports_hf=True, base_model="org/dummy"),
        ).find_resume(total_steps=10)

    peft_only_dir = tmp_path / "peft_only"
    (peft_only_dir / "ckpt-step-300").mkdir(parents=True)
    (peft_only_dir / "ckpt-step-300" / "trainer_state.json").write_text('{"step": 300}')
    with expect_error(ValueError, "with no resumable state"):
        Checkpoints(CheckpointSettings(output_dir=str(peft_only_dir), format="tt"), {}, fake_provider).find_resume(10)

    # A newer committed checkpoint without state/ next to an older resumable checkpoint is refused (never rewound).
    mixed_dir = tmp_path / "mixed_committed"
    _write_minimal_dcp_state(mixed_dir / "ckpt-step-5" / "state", {"step": 5, "job": sft_resume_identity(base_cfg)})
    (mixed_dir / "ckpt-step-5" / "trainer_state.json").write_text('{"step": 5}')
    (mixed_dir / "ckpt-step-10").mkdir(parents=True)
    (mixed_dir / "ckpt-step-10" / "trainer_state.json").write_text('{"step": 10}')
    with expect_error(ValueError, "newest checkpoint ckpt-step-10"):
        Checkpoints(
            CheckpointSettings(output_dir=str(mixed_dir), format="tt"), sft_resume_identity(base_cfg), fake_provider
        ).find_resume(20)

    fresh_ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(peft_only_dir), format="tt", fresh=True), {}, fake_provider
    )
    assert fresh_ckpts.find_resume(10) is None
    assert (peft_only_dir / "ckpt-step-300").is_dir(), "find_resume() itself must not delete before checks pass"
    fresh_ckpts.clear_for_fresh()
    assert not (peft_only_dir / "ckpt-step-300").exists()

    # TrainingJob.setup() with fresh=True preserves prior checkpoints on pre-device/build/source-overlap failures
    # and clears + logs them only after build_trainer succeeds.
    fresh_job_dir = tmp_path / "fresh_job"
    (fresh_job_dir / "ckpt-step-8").mkdir(parents=True)
    (fresh_job_dir / "ckpt-step-8" / "trainer_state.json").write_text('{"step": 8}')
    src_inside = fresh_job_dir / "base_model"
    src_inside.mkdir()
    fresh_events: list[str] = []

    class _FreshMesh:
        def open(self):
            fresh_events.append(f"open:exists={(fresh_job_dir / 'ckpt-step-8').exists()}")

        def close(self):
            fresh_events.append("close")

    class _FreshStrat:
        name = "fresh_test"
        config_key = "fresh_test_config"
        fail_prepare = True
        fail_build = False
        hf_source_dir: str | None = None

        def read_config(self, cfg):
            return SimpleNamespace(strategy="fresh_test")

        def resume_identity(self, cfg):
            return {}

        def prepare(self, cfg, *, dataset=None):
            ck = Checkpoints(
                CheckpointSettings(output_dir=str(fresh_job_dir), format="tt", fresh=True), {}, fake_provider
            )
            if self.fail_prepare:
                raise ValueError("pre-device check failed")

            def _build_model():
                if self.fail_build:
                    raise RuntimeError("model build failed")
                return BuiltModel(model="m", base="m", hf_source_dir=self.hf_source_dir)

            return PreparedRun(
                strategy=self,
                config=cfg,
                seed=0,
                mesh=_FreshMesh(),
                model_provider=SimpleNamespace(tokenizer=None, build=_build_model),
                total_steps=1,
                checkpoints=ck,
            )

        def build_trainer(self, prepared, built, callbacks):
            fresh_events.append(f"build_trainer:exists={(fresh_job_dir / 'ckpt-step-8').exists()}")
            return SimpleNamespace(train=lambda: None)

    fresh_strat = _FreshStrat()
    register_strategy(fresh_strat)
    fj = TrainingJob()
    with expect_error(ValueError, "pre-device check failed"):
        fj.setup({"training_config": {"fresh_test_config": {}}})
    assert (fresh_job_dir / "ckpt-step-8").is_dir(), "pre-device failure must not wipe checkpoints"

    fresh_strat.fail_prepare = False
    fresh_strat.fail_build = True
    with expect_error(RuntimeError, "model build failed"):
        fj.setup({"training_config": {"fresh_test_config": {}}})
    fj.cleanup()
    assert (fresh_job_dir / "ckpt-step-8").is_dir(), "failed model build must not wipe checkpoints"

    fresh_strat.fail_build = False
    fresh_strat.hf_source_dir = str(src_inside)
    with expect_error(ValueError, "is inside training_config.checkpoint_dir"):
        fj.setup({"training_config": {"fresh_test_config": {}}})
    fj.cleanup()
    assert (fresh_job_dir / "ckpt-step-8").is_dir(), "source inside checkpoint_dir must fail before fresh delete"

    fresh_strat.hf_source_dir = None
    fresh_events.clear()
    with caplog.at_level(logging.INFO, logger="ttml.jobs.checkpoint"):
        fj.setup({"training_config": {"fresh_test_config": {}}})
    fj.cleanup()
    assert fresh_events == ["open:exists=True", "build_trainer:exists=True", "close"]
    assert not (fresh_job_dir / "ckpt-step-8").exists()
    assert any(
        "checkpoint.fresh is true; clearing 1 prior checkpoint(s)" in r.getMessage() and "ckpt-step-8" in r.getMessage()
        for r in caplog.records
    )

    # _hash_examples iterates via range(len(split)), so a lazy dataset that ignores IndexError terminates cleanly;
    # sft_run_config includes loss and model_save_interval for resume change logging.
    from ttml.jobs.data import Examples
    from ttml.jobs.strategies.sft import _hash_examples

    class _LazyNoStopSplit:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict:
            return {"input_ids": [1, 2, idx], "labels": [-100, 2, idx]}

    digest = _hash_examples(Examples(_LazyNoStopSplit(), None, 1))
    assert len(digest) == 64
    run_cfg_logged = sft_run_config(
        read_config(
            {
                **job_config(out=tt_dir, fmt="tt", lora=False, model_save_interval=5),
                "training_config": {
                    **job_config(out=tt_dir, fmt="tt", lora=False, model_save_interval=5)["training_config"],
                    "sft_config": {
                        **job_config(out=tt_dir, fmt="tt", lora=False, model_save_interval=5)["training_config"][
                            "sft_config"
                        ],
                        "loss": {"type": "cross_entropy", "options": {}},
                    },
                },
            },
            has_dataset=True,
        )
    )
    assert run_cfg_logged["model_save_interval"] == 5
    assert run_cfg_logged["loss"] == {"type": "cross_entropy", "options": {}}

    # SFTStrategy.prepare() fails fast on mismatched resume state BEFORE building/loading the dataset provider.
    from ttml.jobs.strategies import get_strategy

    mismatch_cfg = read_config(job_config(out=tt_dir, fmt="tt", seed=99, lora=False), has_dataset=True)
    from dataclasses import replace as dc_replace

    mismatch_cfg = dc_replace(
        mismatch_cfg,
        model=dc_replace(mismatch_cfg.model, provider="stub_res_model"),
        data=dc_replace(mismatch_cfg.data, provider="should_not_build"),
    )
    from ttml.jobs import EmptyOptions, InMemoryProvider, register_dataset_provider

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
    with expect_error(ValueError, r"run\.seed: saved 0 != expected 99"):
        get_strategy("sft").prepare(mismatch_cfg)
    assert not built_dataset, "find_resume() should fail before building/loading the dataset"

    # Happy-path dataset=None resume warns once when step >= total_steps without reading the DCP header twice.
    def _stub_data(*_a):
        return InMemoryProvider([{"input_ids": [1, 2, 3, 4], "labels": [2, 3, 4, 1]}] * 2)

    _stub_data.Options = EmptyOptions  # type: ignore[attr-defined]
    register_dataset_provider("stub_res_data", _stub_data)
    ok_res_dir = tmp_path / "ok_res_none"
    base_ok_res = read_config(job_config(out=ok_res_dir, fmt="tt", max_steps=10, lora=False), has_dataset=True)
    ok_res_cfg = dc_replace(
        base_ok_res,
        model=dc_replace(base_ok_res.model, provider="stub_res_model"),
        data=dc_replace(base_ok_res.data, provider="stub_res_data"),
    )
    _write_minimal_dcp_state(
        ok_res_dir / "ckpt-step-10" / "state", {"step": 10, "job": sft_resume_identity(ok_res_cfg)}
    )
    (ok_res_dir / "ckpt-step-10" / "trainer_state.json").write_text('{"step": 10}')
    header_reads = 0
    real_read_header = dcp.read_header

    def _counting_read_header(p):
        nonlocal header_reads
        header_reads += 1
        return real_read_header(p)

    with monkeypatch.context() as mp:
        mp.setattr(dcp, "read_header", _counting_read_header)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
            prep_ok = get_strategy("sft").prepare(ok_res_cfg)
    assert prep_ok.resume_path == str(ok_res_dir / "ckpt-step-10")
    assert header_reads == 1, "prepare() should not re-read checkpoint header twice"
    assert "has nothing left to train" in caplog.text

    # build_trainer wires save_last=False -> save_on_end=False, save_interval, checkpoint_dir, saver, and loader.
    from ttml.jobs.strategies.sft import build_trainer

    captured_sft_cfg: list[tuple] = []

    def _fake_sft_trainer(model, train_loader, val_loader, sft_cfg, **kw):
        captured_sft_cfg.append((sft_cfg, kw))
        return SimpleNamespace(sft_cfg=sft_cfg, kw=kw)

    with monkeypatch.context() as mp:
        mp.setattr("ttml.trainers.SFTTrainer", _fake_sft_trainer)
        no_last_raw = job_config(out=tmp_path / "wired", fmt="tt", model_save_interval=2, lora=False)
        sft_block(no_last_raw)["checkpoint"]["save_last"] = False
        no_last_cfg = read_config(no_last_raw, has_dataset=True)
        wired_ckpts = Checkpoints(no_last_cfg.checkpoint, {}, fake_provider)
        build_trainer(
            no_last_cfg,
            BuiltModel(model="m", base="m"),
            prep_ok.state,
            prep_ok.mesh,
            None,
            4,
            (),
            wired_ckpts,
        )
    sft_cfg_wired, kw_wired = captured_sft_cfg[0]
    assert sft_cfg_wired.save_interval == 2 and sft_cfg_wired.save_on_end is False
    assert sft_cfg_wired.checkpoint_dir == str(wired_ckpts.output_dir)
    assert kw_wired["checkpoint_saver"] == wired_ckpts.save and kw_wired["checkpoint_loader"] == wired_ckpts.load

    # Per-field sft_resume_identity coverage: changing any single identity field refuses resume naming the field.
    def _mutated_cfg(mutator):
        raw = job_config(out=tt_dir, fmt="tt", max_steps=10)
        mutator(raw)
        return read_config(raw, has_dataset=True)

    for diff_cfg, pattern in [
        (
            _mutated_cfg(lambda c: c["training_config"].update(model_source="/other/base")),
            r"model\.source:.*'/other/base'",
        ),
        (_mutated_cfg(lambda c: c["training_config"].update(seed=99)), r"run\.seed: saved 0 != expected 99"),
        (_mutated_cfg(lambda c: c["training_config"].update(batch_size=4)), r"run\.batch_size: saved 2 != expected 4"),
        (
            _mutated_cfg(lambda c: c["training_config"].update(gradient_accumulation_steps=2)),
            r"run\.gradient_accumulation_steps: saved 1 != expected 2",
        ),
        (
            _mutated_cfg(
                lambda c: c["training_config"].update(optimizer={"type": "AdamW", "lr": 1e-3, "amsgrad": True})
            ),
            r"optimizer\.amsgrad: missing \(expected True\)",
        ),
        (
            _mutated_cfg(lambda c: c["training_config"].update(precision={"master_dtype": "float32"})),
            r"precision: saved None != expected",
        ),
        (
            dc_replace(base_cfg, model=dc_replace(base_cfg.model, provider="other_prov")),
            r"model\.provider:.*'other_prov'",
        ),
        (
            _mutated_cfg(lambda c: sft_block(c).setdefault("model", {}).update(revision="rev-2")),
            r"model\.revision:.*'rev-2'",
        ),
        (
            dc_replace(base_cfg, model=dc_replace(base_cfg.model, options={"k": 1})),
            r"model\.options\.k: missing \(expected 1\)",
        ),
        (_mutated_cfg(lambda c: sft_block(c)["lora"].update(r=8)), r"lora\.r: saved 4 != expected 8"),
        (
            dc_replace(base_cfg, data=dc_replace(base_cfg.data, provider="other_data")),
            r"data\.provider:.*'other_data'",
        ),
        (
            dc_replace(base_cfg, data=dc_replace(base_cfg.data, options={"limit": 5})),
            r"data\.options\.limit: missing \(expected 5\)",
        ),
        (
            _mutated_cfg(lambda c: sft_block(c)["data"].update(shuffle=False)),
            r"data\.shuffle: saved True != expected False",
        ),
        (
            _mutated_cfg(lambda c: c["transformer_config"].update(model_type="qwen3")),
            r"model\.model_type: saved None != expected 'qwen3'",
        ),
        (
            _mutated_cfg(lambda c: c["transformer_config"].update(max_sequence_length=64)),
            r"model\.max_sequence_length: saved 32 != expected 64",
        ),
        (dc_replace(base_cfg, strategy="grpo"), r"strategy: saved 'sft' != expected 'grpo'"),
    ]:
        with expect_error(ValueError, pattern):
            Checkpoints(diff_cfg.checkpoint, sft_resume_identity(diff_cfg), fake_provider).find_resume(10)

    with expect_error(ValueError, r"schema_version: saved 1 != expected 2"):
        Checkpoints(base_cfg.checkpoint, {**base_identity, "schema_version": 2}, fake_provider).find_resume(10)

    # In-memory dataset= examples are hashed into resume_identity so swapping examples refuses resume.
    inmem_dir = tmp_path / "inmem_resume"
    ds_a = InMemoryProvider([{"input_ids": [1, 2, 3, 4], "labels": [2, 3, 4, 1]}] * 2)
    ds_b = InMemoryProvider([{"input_ids": [5, 6, 7, 8], "labels": [6, 7, 8, 5]}] * 2)
    base_inmem = read_config(job_config(out=inmem_dir, fmt="tt", max_steps=4, lora=False), has_dataset=True)
    inmem_cfg = dc_replace(base_inmem, model=dc_replace(base_inmem.model, provider="stub_res_model"))
    prep_a = get_strategy("sft").prepare(inmem_cfg, dataset=ds_a)
    _write_minimal_dcp_state(inmem_dir / "ckpt-step-2" / "state", {"step": 2, "job": prep_a.checkpoints.identity})
    (inmem_dir / "ckpt-step-2" / "trainer_state.json").write_text('{"step": 2}')
    assert get_strategy("sft").prepare(inmem_cfg, dataset=ds_a).resume_path == str(inmem_dir / "ckpt-step-2")
    with expect_error(ValueError, "examples_sha256"):
        get_strategy("sft").prepare(inmem_cfg, dataset=ds_b)

    bad_hdr_dir = tmp_path / "bad_hdr"
    _write_minimal_dcp_state(bad_hdr_dir / "ckpt-step-1" / "state", {"step": 1})
    (bad_hdr_dir / "ckpt-step-1" / "trainer_state.json").write_text('{"step": 1}')
    with expect_error(ValueError, "no ttml.jobs run saved it"):
        Checkpoints(CheckpointSettings(output_dir=str(bad_hdr_dir), format="tt"), {}, fake_provider).find_resume(10)

    bad_step_dir = tmp_path / "bad_step"
    _write_minimal_dcp_state(bad_step_dir / "ckpt-step-1" / "state", {"step": True, "job": {}})
    (bad_step_dir / "ckpt-step-1" / "trainer_state.json").write_text('{"step": 1}')
    with expect_error(ValueError, r"must be an int|invalid 'step'"):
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
        # Save mid-warmup (step 2 of warmup_steps=4, lr_factor=0.5 != 1.0) so LambdaScheduler offset parity is verified.
        extra = {"scheduler_type": sched, "warmup_steps": 4, "lr_schedule_steps": 6} if sched != "identity" else {}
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
    saved_hdr = dcp.read_header(str(base_dir / "ckpt-step-2" / "state"))
    assert "job" in saved_hdr and saved_hdr["job"]["schema_version"] == 1 and "training_config" not in saved_hdr["job"]
    assert "job_config" in saved_hdr and saved_hdr["job_config"]["max_steps"] == 2
    different = job_config(hf_dir, base_dir, fmt="tt", max_steps=4, seed=99, eval_on_start=False, eval_on_end=False)
    refused_before_device(different, ValueError, r"run\.seed: saved 0 != expected 99", expect_error)

    # Resuming at step == max_steps warns, updates live optimizer LRs, logs changed settings, and runs 0 new steps.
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
        with caplog.at_level(logging.INFO, logger="ttml.jobs.checkpoint"):
            job.setup(at_end)
        assert job.trainer.step == 2 and job.trainer.optimizer.get_steps() == 2
        assert job.trainer.optimizer.get_group_lrs() == [pytest.approx(5e-4)]
        assert job.trainer.optimizer.get_initial_group_lrs() == [pytest.approx(5e-4)]
        job.train()
    finally:
        job.cleanup()
    assert "has nothing left to train" in caplog.text
    assert "with changed settings:" in caplog.text

    # Running a real resumed step with a changed LR advances step & optimizer step with finite positive loss.
    step_rec = Record()
    step_job = TrainingJob([step_rec], dataset=provider())
    try:
        step_job.setup(
            job_config(
                hf_dir,
                base_dir,
                fmt="tt",
                max_steps=3,
                optimizer={"type": "AdamW", "lr": 5e-4},
                eval_on_start=False,
                eval_on_end=False,
            )
        )
        step_job.train()
        assert step_job.trainer.step == 3 and step_job.trainer.optimizer.get_steps() == 3
    finally:
        step_job.cleanup()
    assert math.isfinite(step_rec.step_losses[3]) and step_rec.step_losses[3] > 0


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


@pytest.mark.requires_device
def test_checkpoints_record_the_trainer_metrics_and_keep_the_best(hf_dir, tmp_path):
    scores = {1: 9.0, 2: 1.0, 3: 2.0, 4: 3.0}

    class Score(JobCallback):
        def on_step_end(self, trainer, step, loss, lr):
            trainer.metrics["score"] = scores[step]

    record = Record()
    cfg = job_config(hf_dir, tmp_path, eval_every=2, model_save_interval=1)
    sft_block(cfg)["checkpoint"].update(
        resume_state=True, keep_last=1, keep_best=1, best_metric="score", best_mode="max"
    )
    run_job(TrainingJob([Score(), record], dataset=provider()), cfg)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-1", "ckpt-step-4"], "the best and the newest"
    evals = dict(record.of("eval"))
    first = json.loads((tmp_path / "ckpt-step-1" / "trainer_state.json").read_text())
    assert first["val_loss"] is None, "step 1 wasn't validated"
    assert first["metrics"]["score"] == 9.0 and first["metrics"]["val_step"] == 0
    last = json.loads((tmp_path / "ckpt-step-4" / "trainer_state.json").read_text())
    assert last["val_loss"] == pytest.approx(evals[4]) and last["metrics"]["val_step"] == 4
    assert last["metrics"]["train_loss"] == last["train_loss"]
    assert dcp.read_header(str(tmp_path / "ckpt-step-4" / "state"))["metrics"] == last["metrics"]


@pytest.mark.parametrize(
    "keys, validation, why",
    [
        ({"eval_every": 0, "eval_on_end": False}, True, "it never validates"),
        (
            {"eval_every": 3, "eval_on_end": False},
            True,
            "none of the steps it saves in its 4 steps is one it validates",
        ),
        ({}, False, "the data has no validation examples"),
    ],
    ids=["never_validated", "validated_between_saves", "no_validation_data"],
)
def test_keep_best_by_val_loss_needs_a_saved_step_it_validates(hf_dir, tmp_path, keys, validation, why, expect_error):
    cfg = job_config(hf_dir, tmp_path, **keys)
    sft_block(cfg)["checkpoint"]["keep_best"] = 1
    refused_before_device(
        cfg,
        ValueError,
        rf"keep_best ranks checkpoints by val_loss, but no checkpoint this run saves is validated \({why}",
        expect_error,
        dataset=provider() if validation else InMemoryProvider(examples(8, seed=0)),
    )


@pytest.mark.requires_device
def test_keep_best_by_a_metric_the_trainer_does_not_record_is_warned_about_once(hf_dir, tmp_path, caplog):
    cfg = job_config(hf_dir, tmp_path, eval_every=2, model_save_interval=1)
    sft_block(cfg)["checkpoint"].update(keep_best=1, best_metric="scroe")
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
        run_job(TrainingJob(dataset=provider()), cfg)
    warned = [r.getMessage() for r in caplog.records if "best_metric 'scroe' is not a metric" in r.getMessage()]
    assert len(warned) == 1, warned
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-4"], "nothing ranks: only the newest stays"
