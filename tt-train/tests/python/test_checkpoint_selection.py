# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Which checkpoints a run keeps (``keep_last`` / ``keep_best``) and the metrics they are ranked by. No device."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
from ttml.jobs.checkpoint import STATE_DIR, TRAINER_STATE, Checkpoints, CheckpointSettings, validated_save
from ttml.jobs.config import RunSettings
from ttml.jobs.strategies.sft import CheckpointFormat
from ttml.trainers import DcpCheckpointing
from ttml.trainers.dcp_checkpointing import (
    validate_header,
    measured_at,
    recorded_metrics,
    select_checkpoints,
    unrecorded_metric,
)


def _write_dcp_dir(parent: Path, name: str, user_header: dict | None = None, *, raw_header: str | None = None) -> Path:
    from ttml.distributed_checkpointing import _index

    p = parent / name
    p.mkdir(parents=True, exist_ok=True)
    _index.write_index(
        str(p),
        dcp.Index(checkpoint_id=name, world={"group_size": 1, "ranks": []}, files=[], entries={}, scalars={}),
    )
    if raw_header is not None:
        (p / "header.json").write_text(raw_header, encoding="utf-8")
    elif user_header is not None:
        _index.write_header(
            str(p),
            {
                "format": _index.FORMAT,
                "version": _index.VERSION,
                "checkpoint_id": name,
                "user": user_header,
                "train_state": {},
            },
        )
    return p


def _write_job_ckpt(parent: Path, name: str, state_text: str, *, with_state: bool = True) -> Path:
    p = parent / name
    p.mkdir(parents=True, exist_ok=True)
    (p / TRAINER_STATE).write_text(state_text, encoding="utf-8")
    if with_state:
        _write_dcp_dir(p, STATE_DIR, {"step": int(name.split("-")[-1])})
    return p


def test_without_a_policy_every_checkpoint_stays():
    assert select_checkpoints([(3, 1.0), (1, None), (2, 0.5)], None, None) == {1, 2, 3}
    assert select_checkpoints([], 2, 1) == set()


def test_keep_last_keeps_the_newest():
    assert select_checkpoints([(4, None), (1, None), (3, None), (2, None)], 2, None) == {3, 4}
    # Duplicate step entries are deduplicated before slicing keep_last and keep_best.
    assert select_checkpoints([(5, 0.9), (10, 0.5), (10, 0.2)], 2, None) == {5, 10}
    assert select_checkpoints([(5, 0.9), (10, 0.5), (10, 0.2)], None, 2, mode="min") == {5, 10}
    assert select_checkpoints([(5, 0.1), (10, 0.5), (10, 0.8)], None, 2, mode="max") == {5, 10}


def test_keep_best_keeps_the_best_and_the_newest_and_breaks_ties():
    entries = [(1, 3.0), (2, 1.0), (3, 2.0), (4, 5.0)]
    assert select_checkpoints(entries, None, 1) == {2, 4}, "the newest stays for a resume"
    assert select_checkpoints(entries, None, 2) == {2, 3, 4}
    assert select_checkpoints(entries, None, 1, mode="max") == {4}
    assert select_checkpoints(entries, 1, 1, mode="max") == {4}
    assert select_checkpoints(entries, 2, 1) == {2, 3, 4}
    # Stable sort breaks ties in favor of the earlier step for both min and max.
    tied = [(1, 2.0), (2, 1.0), (3, 1.0), (4, 3.0)]
    assert select_checkpoints(tied, None, 1, mode="min") == {2, 4}
    assert select_checkpoints([(1, 1.0), (2, 5.0), (3, 5.0), (4, 0.0)], None, 1, mode="max") == {2, 4}


def test_only_finite_numeric_measured_values_rank():
    entries = [(1, math.nan), (2, None), (3, 7.0), (4, math.inf), (5, -math.inf), (6, None)]
    assert select_checkpoints(entries, None, 1, mode="min") == {3, 6}
    assert select_checkpoints(entries, None, 1, mode="max") == {3, 6}
    assert select_checkpoints([(1, None), (2, math.nan)], None, 1) == {2}
    # Booleans and non-numeric values never rank or crash select_checkpoints.
    mixed = [(1, True), (2, 0.5), (3, "bad"), (4, 0.2)]
    assert select_checkpoints(mixed, None, 1, mode="max") == {2, 4}  # type: ignore[arg-type]
    assert select_checkpoints(mixed, None, 1, mode="min") == {4}  # type: ignore[arg-type]


def test_measured_at_enforces_step_stamps_types_and_finiteness():
    metrics = {"train_loss": 2.5, "val_loss": 1.25, "val_step": 10, "score": 3}
    assert measured_at(metrics, 10, "val_loss") == 1.25
    assert measured_at(metrics, 11, "val_loss") is None, "a checkpoint between validations"
    assert measured_at(metrics, 11, "train_loss") == 2.5
    assert measured_at(metrics, 11, "score") == 3.0
    assert measured_at({"val_loss": 1.25}, 10, "val_loss") is None, "missing val_step"

    # Custom callback metric paired with <name>_step counts only at its measured step.
    assert measured_at({"acc": 0.9, "acc_step": 2}, 2, "acc") == pytest.approx(0.9)
    assert measured_at({"acc": 0.9, "acc_step": 2}, 3, "acc") is None

    # Boolean step stamps (True == 1, False == 0), non-finite floats, huge ints, and non-mappings return None.
    assert measured_at({"val_loss": 0.5, "val_step": True}, 1, "val_loss") is None
    assert measured_at({"val_loss": 0.5, "val_step": False}, 0, "val_loss") is None
    assert measured_at({"acc": 0.9, "acc_step": True}, 1, "acc") is None
    assert measured_at({"train_loss": float("nan")}, 1, "train_loss") is None
    assert measured_at({"train_loss": float("inf")}, 1, "train_loss") is None
    assert measured_at({"train_loss": float("-inf")}, 1, "train_loss") is None
    assert measured_at({"huge": 10**400}, 1, "huge") is None
    assert measured_at(None, 2, "val_loss") is None  # type: ignore[arg-type]

    non_numeric = {"val_loss": None, "val_step": 4, "name": "best", "flag": True}
    for name in ("val_loss", "name", "flag", "missing"):
        assert measured_at(non_numeric, 4, name) is None, name


def test_recorded_metrics_recursively_sanitize_for_strict_json():
    class Trainer:
        metrics = {
            "train_loss": np.float32(0.5),
            "val_step": np.int64(3),
            "nan_top": np.float32("nan"),
            "inf_top": float("inf"),
            "ninf_top": float("-inf"),
            "nested": {"a": float("nan"), "b": [np.float32(1.5), float("-inf"), (np.int64(2),)]},
            "note": "x",
        }

    recorded = recorded_metrics(Trainer())
    assert recorded == {
        "train_loss": 0.5,
        "val_step": 3,
        "nan_top": None,
        "inf_top": None,
        "ninf_top": None,
        "nested": {"a": None, "b": [1.5, None, [2]]},
        "note": "x",
    }
    assert type(recorded["train_loss"]) is float and type(recorded["val_step"]) is int
    json.dumps(recorded, allow_nan=False)
    assert recorded_metrics(object()) == {}, "a trainer without metrics records none"


@pytest.mark.parametrize(
    "fn, exc, pattern",
    [
        (lambda: DcpCheckpointing(keep_best=0), ValueError, "keep_best must be positive"),
        (lambda: DcpCheckpointing(keep_best=1, best_metric="   "), ValueError, "best_metric"),
        (lambda: DcpCheckpointing(best_mode="median"), ValueError, "best_mode must be 'min' or 'max'"),
        (lambda: select_checkpoints([(1, 1.0)], keep_last=1, keep_best=None, mode="MAX"), ValueError, "mode must be"),
        (lambda: select_checkpoints([(1, 1.0)], keep_last=0, keep_best=1), ValueError, "keep_last must be positive"),
        (lambda: select_checkpoints([(1, 1.0)], keep_last=True, keep_best=None), TypeError, "keep_last must be int"),
        (lambda: select_checkpoints([(1, 1.0)], keep_last=None, keep_best=True), TypeError, "keep_best must be int"),
    ],
    ids=[
        "dcp_keep_best_zero",
        "dcp_blank_metric",
        "dcp_bad_mode",
        "select_bad_mode",
        "select_keep_last_zero",
        "select_bool_keep_last",
        "select_bool_keep_best",
    ],
)
def test_invalid_selection_policies_are_refused(fn, exc, pattern, expect_error):
    with expect_error(exc, pattern):
        fn()


def test_checkpoint_format_header_and_dir_name_validation(tmp_path):
    settings = CheckpointFormat(format="tt", keep_best=2, best_metric="score", best_mode="max")
    assert (settings.keep_best, settings.best_metric, settings.best_mode) == (2, "score", "max")
    # validate_header skips managed "metrics" alongside "step" and "tt_metal_version".
    validate_header(
        {"tag": "a", "metrics": {"old": 1}}, {"step": 2, "tag": "a", "metrics": {"train_loss": 0.5}}, str(tmp_path)
    )
    assert dcp.parse_dir_name("step_٢") is None
    assert dcp.parse_dir_name("step_0000001\n") is None


@pytest.mark.parametrize(
    "eval_every, eval_on_end, save_every, save_last, steps, start_step, validated",
    [
        (10, False, 5, False, 30, 1, True),  # steps 10, 20 and 30 are both
        (3, False, 5, False, 10, 1, False),  # validated at 3, 6, 9; saved at 5, 10
        (3, True, 5, False, 10, 1, True),  # the last step: validated at the end, saved on its interval
        (3, False, 5, True, 10, 1, False),  # the last step is saved, but not validated
        (4, False, None, True, 12, 1, True),  # the last step: on the validation interval, saved at the end
        (0, True, 5, True, 7, 1, True),  # only the last step, validated and saved at the end
        (0, False, 5, True, 30, 1, False),  # never validated
        (5, True, None, False, 10, 1, False),  # never saved
        (5, False, 5, False, 0, 1, False),  # 0-step run saves nothing
        (10, False, 5, False, 15, 11, False),  # resumed past step 10; only remaining save (15) is not validated
        (10, False, 5, False, 20, 11, True),  # resumed past step 10; step 20 is both validated and saved
    ],
)
def test_a_saved_step_is_validated(eval_every, eval_on_end, save_every, save_last, steps, start_step, validated):
    assert validated_save(eval_every, eval_on_end, save_every, save_last, steps, start_step=start_step) is validated


def test_a_metric_the_trainer_does_not_record_is_named():
    class Trainer:
        metrics = {"train_loss": 1.0, "score": 2.0}

    assert unrecorded_metric(Trainer(), "val_loss") is None, "the trainer records it at each validation"
    assert unrecorded_metric(Trainer(), "score") is None, "a callback set it"
    problem = unrecorded_metric(Trainer(), "val_los")
    assert "best_metric 'val_los' is not a metric the trainer records (score, train_loss, val_loss so far)" in problem


def test_dcp_checkpointing_rotate_skips_headers_when_keep_best_none_and_tolerates_corrupt_headers(
    tmp_path, monkeypatch
):
    # When keep_best is None, _rotate must not call dcp.read_header at all.
    keep_last_dir = tmp_path / "keep_last_only"
    keep_last_dir.mkdir()
    for step in (1, 2, 3):
        _write_dcp_dir(keep_last_dir, dcp.step_dir_name(step))
    with monkeypatch.context() as mp:
        mp.setattr(dcp, "read_header", lambda _p: (_ for _ in ()).throw(AssertionError("read_header must not run")))
        DcpCheckpointing(keep_last=1)._rotate(str(keep_last_dir), None)
    assert sorted(p.name for p in keep_last_dir.iterdir()) == [dcp.step_dir_name(3)]

    # With keep_best=1, valid best (step 1) and newest (step 4) survive alongside corrupt and missing headers.
    best_dir = tmp_path / "keep_best"
    best_dir.mkdir()
    _write_dcp_dir(best_dir, dcp.step_dir_name(1), {"step": 1, "metrics": {"val_loss": 0.2, "val_step": 1}})
    _write_dcp_dir(best_dir, dcp.step_dir_name(2), raw_header="{corrupt json")
    _write_dcp_dir(best_dir, dcp.step_dir_name(3))  # missing header.json
    _write_dcp_dir(best_dir, dcp.step_dir_name(4), {"step": 4, "metrics": {"val_loss": 0.9, "val_step": 4}})
    DcpCheckpointing(keep_last=1, keep_best=1)._rotate(str(best_dir), None)
    assert sorted(p.name for p in best_dir.iterdir()) == [dcp.step_dir_name(1), dcp.step_dir_name(4)]


def test_dcp_checkpointing_saver_warns_once_when_val_loss_cannot_rank(tmp_path, monkeypatch, caplog):
    io = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io, "_save_impl", lambda _t, _d: str(tmp_path / dcp.step_dir_name(1)))
    monkeypatch.setattr(io, "_rotate", lambda *_a, **_kw: None)

    trainer_no_eval = SimpleNamespace(
        eval_dataloader=None,
        metrics={"train_loss": 1.0},
        config=SimpleNamespace(
            checkpoint_dir=str(tmp_path),
            checkpoint_prefix="",
            eval_interval=2,
            eval_on_end=False,
            save_interval=1,
            save_on_end=True,
            max_steps=4,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io.saver(trainer_no_eval)
        io.saver(trainer_no_eval)
    msgs = [r.getMessage() for r in caplog.records if "no eval_dataloader" in r.getMessage()]
    assert len(msgs) == 1, msgs

    io_misaligned = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io_misaligned, "_save_impl", lambda _t, _d: str(tmp_path / dcp.step_dir_name(5)))
    monkeypatch.setattr(io_misaligned, "_rotate", lambda *_a, **_kw: None)
    trainer_misaligned = SimpleNamespace(
        eval_dataloader=object(),
        metrics={"train_loss": 1.0},
        config=SimpleNamespace(
            checkpoint_dir=str(tmp_path),
            checkpoint_prefix="",
            eval_interval=3,
            eval_on_end=False,
            save_interval=5,
            save_on_end=False,
            max_steps=10,
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io_misaligned.saver(trainer_misaligned)
    assert any("never overlaps a validated step" in r.getMessage() for r in caplog.records)

    # First save at step > 1 scans existing complete checkpoints without crashing: warns when none recorded val_loss,
    # and stays silent when an existing checkpoint already measured val_loss at its step.
    step5_dir = tmp_path / "step_gt_1"
    step5_dir.mkdir()
    io_step5 = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io_step5, "_save_impl", lambda _t, _d: str(step5_dir / dcp.step_dir_name(5)))
    monkeypatch.setattr(io_step5, "_rotate", lambda *_a, **_kw: None)
    tr_step5 = SimpleNamespace(
        step=5,
        eval_dataloader=object(),
        metrics={"train_loss": 1.0},
        config=SimpleNamespace(
            checkpoint_dir=str(step5_dir),
            checkpoint_prefix="",
            eval_interval=3,
            eval_on_end=False,
            save_interval=5,
            save_on_end=False,
            max_steps=10,
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io_step5.saver(tr_step5)
    assert any("never overlaps a validated step" in r.getMessage() for r in caplog.records)

    # Add a prior validated checkpoint at step 3 -> no warning on first save at step 5 (including when checkpoint_dir="").
    _write_dcp_dir(
        step5_dir, dcp.step_dir_name(3), user_header={"step": 3, "metrics": {"val_loss": 0.8, "val_step": 3}}
    )
    io_step5_resumed = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io_step5_resumed, "_save_impl", lambda _t, _d: str(step5_dir / dcp.step_dir_name(5)))
    monkeypatch.setattr(io_step5_resumed, "_rotate", lambda *_a, **_kw: None)
    tr_step5_cwd = SimpleNamespace(
        step=5,
        eval_dataloader=object(),
        metrics={"train_loss": 1.0},
        config=SimpleNamespace(
            checkpoint_dir="",
            checkpoint_prefix="",
            eval_interval=3,
            eval_on_end=False,
            save_interval=5,
            save_on_end=False,
            max_steps=10,
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io_step5_resumed.saver(tr_step5_cwd)
    assert not caplog.records

    # Non-finite val_loss on the final save step N must warn (step N already finished without a rankable value).
    nan_dir = tmp_path / "nan_final"
    nan_dir.mkdir()
    io_nan = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io_nan, "_save_impl", lambda _t, _d: str(nan_dir / dcp.step_dir_name(5)))
    monkeypatch.setattr(io_nan, "_rotate", lambda *_a, **_kw: None)
    tr_nan = SimpleNamespace(
        step=5,
        eval_dataloader=object(),
        metrics={"train_loss": 1.0, "val_loss": float("nan"), "val_step": 5},
        config=SimpleNamespace(
            checkpoint_dir=str(nan_dir),
            checkpoint_prefix="",
            eval_interval=5,
            eval_on_end=False,
            save_interval=5,
            save_on_end=False,
            max_steps=5,
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io_nan.saver(tr_nan)
    assert any("never overlaps a validated step" in r.getMessage() for r in caplog.records)

    # Valid 1-step run with finite val_loss at step 1 stays silent.
    io_step1 = DcpCheckpointing(keep_best=1, best_metric="val_loss")
    monkeypatch.setattr(io_step1, "_save_impl", lambda _t, _d: str(nan_dir / dcp.step_dir_name(1)))
    monkeypatch.setattr(io_step1, "_rotate", lambda *_a, **_kw: None)
    tr_step1 = SimpleNamespace(
        step=1,
        eval_dataloader=object(),
        metrics={"train_loss": 1.0, "val_loss": 0.5, "val_step": 1},
        config=SimpleNamespace(
            checkpoint_dir=str(nan_dir),
            checkpoint_prefix="",
            eval_interval=1,
            eval_on_end=False,
            save_interval=1,
            save_on_end=False,
            max_steps=1,
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io_step1.saver(tr_step1)
    assert not caplog.records


def test_dcp_checkpointing_rotate_uncommits_index_before_removing_shards_and_logs_errors(tmp_path, monkeypatch, caplog):
    import os
    import shutil
    from ttml.distributed_checkpointing import _index

    rot_dir = tmp_path / "atomic_rot"
    rot_dir.mkdir()
    old = _write_dcp_dir(rot_dir, dcp.step_dir_name(1))
    _write_dcp_dir(rot_dir, dcp.step_dir_name(2))
    events: list[str] = []
    real_unlink = os.unlink
    real_rmtree = shutil.rmtree

    def _spy_unlink(path, *a, **kw):
        events.append(f"unlink:{Path(path).name}")
        return real_unlink(path, *a, **kw)

    def _spy_rmtree(path, *a, **kw):
        events.append(f"rmtree:{dcp.is_complete(path)}")
        assert not dcp.is_complete(path), "index.json must be unlinked before rmtree deletes shards"
        if kw.get("onerror") is not None:
            kw["onerror"](os.unlink, str(Path(path) / "stub"), (PermissionError, PermissionError("denied"), None))
        return real_rmtree(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", _spy_unlink)
    monkeypatch.setattr(shutil, "rmtree", _spy_rmtree)
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        DcpCheckpointing(keep_last=1)._rotate(str(rot_dir), None)
    assert events[:2] == [f"unlink:{_index.INDEX_NAME}", "rmtree:False"]
    assert not old.exists()
    assert any("failed to remove" in r.getMessage() for r in caplog.records)

    # If unlinking index.json fails with OSError, rmtree must NOT run (never delete shards beneath a live index.json).
    perm_dir = tmp_path / "perm_rot"
    perm_dir.mkdir()
    locked = _write_dcp_dir(perm_dir, dcp.step_dir_name(1))
    _write_dcp_dir(perm_dir, dcp.step_dir_name(2))
    rmtree_called: list[str] = []
    monkeypatch.setattr(os, "unlink", lambda _p, *a, **kw: (_ for _ in ()).throw(PermissionError("locked")))
    monkeypatch.setattr(shutil, "rmtree", lambda p, *a, **kw: rmtree_called.append(str(p)))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        DcpCheckpointing(keep_last=1)._rotate(str(perm_dir), None)
    assert not rmtree_called and dcp.is_complete(str(locked))
    assert any("failed to unlink" in r.getMessage() for r in caplog.records)


def _fake_job_provider():
    return SimpleNamespace(exports_hf=False, base_model=None, tokenizer=None)


def _run_settings(*, max_steps: int, eval_interval: int) -> RunSettings:
    return RunSettings(
        max_steps=max_steps,
        num_epochs=None,
        gradient_accumulation_steps=1,
        max_grad_norm=0.0,
        seed=0,
        eval_interval=eval_interval,
        eval_on_start=False,
        eval_on_end=False,
        scheduler_type="identity",
        warmup_steps=0,
        warmup_ratio=0.0,
        min_lr_ratio=0.0,
        lr_schedule_steps=0,
    )


def test_jobs_checkpoints_rotate_tolerates_corrupt_json_and_dedups_steps(tmp_path, monkeypatch):
    # keep_best=1 by default val_loss/min keeps best (step 2) + newest (step 5), tolerating corrupt & non-object JSON
    # without AttributeError and never letting a corrupt duplicate (ckpt-step-02) mask ckpt-step-2.
    rot_dir = tmp_path / "rot"
    _write_job_ckpt(rot_dir, "ckpt-step-1", json.dumps({"metrics": {"val_loss": 0.25, "val_step": 1}}))
    _write_job_ckpt(rot_dir, "ckpt-step-02", "[]")
    _write_job_ckpt(rot_dir, "ckpt-step-2", json.dumps({"metrics": {"val_loss": 0.10, "val_step": 2}}))
    _write_job_ckpt(rot_dir, "ckpt-step-3", "{bad json")
    _write_job_ckpt(rot_dir, "ckpt-step-4", "123")
    _write_job_ckpt(rot_dir, "ckpt-step-5", json.dumps({"metrics": {"val_loss": 0.80, "val_step": 5}}))
    ckpts = Checkpoints(
        CheckpointSettings(output_dir=str(rot_dir), format="tt", keep_last=1, keep_best=1), {}, _fake_job_provider()
    )
    ckpts._rotate()
    assert sorted(p.name for p in rot_dir.iterdir()) == ["ckpt-step-02", "ckpt-step-2", "ckpt-step-5"]

    # keep_last=2 deduplicates duplicate step dirs and does not read trainer_state.json when keep_best is None.
    dedup_dir = tmp_path / "dedup"
    _write_job_ckpt(dedup_dir, "ckpt-step-1", "[]")
    _write_job_ckpt(dedup_dir, "ckpt-step-02", "[]")
    _write_job_ckpt(dedup_dir, "ckpt-step-2", "[]")
    ckpts_last = Checkpoints(
        CheckpointSettings(output_dir=str(dedup_dir), format="tt", keep_last=2), {}, _fake_job_provider()
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "ttml.jobs.checkpoint._read_state_metrics",
            lambda _p: (_ for _ in ()).throw(AssertionError("_read_state_metrics must not run when keep_best is None")),
        )
        ckpts_last._rotate()
    assert sorted(p.name for p in dedup_dir.iterdir()) == ["ckpt-step-02", "ckpt-step-1", "ckpt-step-2"]


def test_jobs_checkpoints_save_validates_metrics_pre_unlink_and_warns_once_on_unrecorded_metric(
    tmp_path, monkeypatch, caplog, expect_error
):
    save_dir = tmp_path / "pre_unlink"
    prior_ckpt = _write_job_ckpt(save_dir, "ckpt-step-2", json.dumps({"step": 2, "metrics": {}}))
    prior_state = prior_ckpt / TRAINER_STATE
    ckpts_save = Checkpoints(CheckpointSettings(output_dir=str(save_dir), format="tt"), {}, _fake_job_provider())
    with expect_error(ValueError, "trainer.metrics is not valid JSON"):
        ckpts_save.save(SimpleNamespace(step=2, epoch=0, metrics={"bad": {0: object()}}))
    assert prior_state.is_file(), "prior commit marker must stay intact when metric validation fails"

    # Unrecorded best_metric logs once with the config path prefix.
    warn_dir = tmp_path / "warn_metric"
    ckpts_warn = Checkpoints(
        CheckpointSettings(output_dir=str(warn_dir), format="tt", keep_best=1, best_metric="val_los"),
        {},
        _fake_job_provider(),
    )
    monkeypatch.setattr(ckpts_warn, "_state_io", lambda *_: SimpleNamespace(save=lambda _tr, _p: None))
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
        ckpts_warn.save(SimpleNamespace(step=1, epoch=0, metrics={"train_loss": 1.0}))
        ckpts_warn.save(SimpleNamespace(step=2, epoch=0, metrics={"train_loss": 0.9}))
    msgs = [
        r.getMessage()
        for r in caplog.records
        if "training_config.sft_config.checkpoint.best_metric 'val_los'" in r.getMessage()
    ]
    assert len(msgs) == 1, msgs


def test_jobs_checkpoints_check_ranking_handles_custom_metric_and_resume_step(tmp_path, expect_error):
    Checkpoints(
        CheckpointSettings(output_dir=str(tmp_path / "custom_m"), format="tt", keep_best=1, best_metric="train_loss"),
        {},
        _fake_job_provider(),
    ).check_ranking(_run_settings(max_steps=10, eval_interval=0), validates=False, total_steps=10)

    resume_dir = tmp_path / "resume_rank"
    resume_ckpt = _write_job_ckpt(resume_dir, "ckpt-step-10", json.dumps({"step": 10, "metrics": {"train_loss": 1.0}}))
    ckpts_resume = Checkpoints(
        CheckpointSettings(output_dir=str(resume_dir), format="tt", every=5, save_last=False, keep_best=1),
        {},
        _fake_job_provider(),
    )
    with expect_error(ValueError, "no checkpoint this run saves is validated"):
        ckpts_resume.check_ranking(
            _run_settings(max_steps=15, eval_interval=10), validates=True, total_steps=15, resume_path=str(resume_ckpt)
        )
    # Already-validated prior checkpoint on disk satisfies check_ranking without raising.
    _write_job_ckpt(resume_dir, "ckpt-step-10", json.dumps({"step": 10, "metrics": {"val_loss": 0.4, "val_step": 10}}))
    ckpts_resume.check_ranking(
        _run_settings(max_steps=15, eval_interval=10), validates=True, total_steps=15, resume_path=str(resume_ckpt)
    )


def test_selection_metrics_and_rotate_checkpoints_edge_cases(tmp_path, expect_error):
    from ttml.trainers.dcp_checkpointing import rotate_checkpoints

    assert select_checkpoints([(1, 10**400), (2, 0.5)], keep_last=None, keep_best=1) == {2}
    cyclic: list = []
    cyclic.append(cyclic)
    with expect_error(dcp.CheckpointError, "cyclic"):
        recorded_metrics(SimpleNamespace(metrics={"c": cyclic}))
    with expect_error(dcp.CheckpointError, "must be a mapping"):
        recorded_metrics(SimpleNamespace(metrics=[1, 2]))
    assert unrecorded_metric(SimpleNamespace(metrics=42), "val_loss") is None
    assert not validated_save(-5, False, 5, False, 10)
    assert not validated_save(5, False, -5, False, 10)
    assert not validated_save(-2, False, 0, True, 10)

    older_dir = tmp_path / "older_keep_best"
    p1 = _write_job_ckpt(older_dir, "ckpt-step-1", json.dumps({"metrics": {"val_loss": 0.9, "val_step": 1}}))
    p2 = _write_job_ckpt(older_dir, "ckpt-step-2", json.dumps({"metrics": {"val_loss": 0.1, "val_step": 2}}))
    p4 = _write_job_ckpt(older_dir, "ckpt-step-4", json.dumps({"metrics": {"val_loss": 0.8, "val_step": 4}}))
    with expect_error(ValueError, "mode must be"):
        rotate_checkpoints(
            [(1, p1), (2, p2), (4, p4)],
            keep_last=1,
            keep_best=1,
            best_metric="val_loss",
            best_mode="bogus",  # type: ignore[arg-type]
            read_metrics=lambda p: json.loads((Path(p) / TRAINER_STATE).read_text())["metrics"],
            keep=p1,
        )
    with expect_error(ValueError, "keep_best"):
        rotate_checkpoints(
            [(1, p1), (2, p2), (4, p4)],
            keep_last=1,
            keep_best=-1,
            best_metric="val_loss",
            best_mode="min",
            read_metrics=lambda p: json.loads((Path(p) / TRAINER_STATE).read_text())["metrics"],
            keep=p1,
        )
    rotate_checkpoints(
        [(1, p1), (2, p2), (4, p4)],
        keep_last=None,
        keep_best=1,
        best_metric="val_loss",
        best_mode="min",
        read_metrics=lambda p: json.loads((Path(p) / TRAINER_STATE).read_text())["metrics"],
        keep=p1,
    )
    assert sorted(p.name for p in older_dir.iterdir()) == ["ckpt-step-1", "ckpt-step-2"]


def test_prepare_accepts_1d_ndarray_validation_split_with_checkpoints(tmp_path):
    """SFTStrategy.prepare() does not call bool() on a 1-D numpy.ndarray validation split."""
    from jobs_test_helpers import restore_registries, snapshot_registries
    from ttml.jobs import EmptyOptions, read_config, register_model_provider
    from ttml.jobs.strategies import get_strategy

    rows = [{"input_ids": [1, 2, 3, 4], "labels": [2, 3, 4, 1]}] * 2
    val_arr = np.empty(2, dtype=object)
    val_arr[0], val_arr[1] = rows[0], rows[1]
    ds = SimpleNamespace(train_examples=lambda: rows, validation_examples=lambda: val_arr)

    saved = snapshot_registries()
    try:
        register_model_provider(
            "arr_val_stub",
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
        cfg = read_config(
            {
                "training_config": {
                    "model_source": None,
                    "batch_size": 2,
                    "validation_batch_size": 2,
                    "max_steps": 2,
                    "eval_every": 1,
                    "checkpoint_dir": str(tmp_path / "arr_ckpt"),
                    "optimizer": {"type": "AdamW", "lr": 1e-3},
                    "sft_config": {
                        "model": {"provider": "arr_val_stub"},
                        "data": {"provider": "in_memory"},
                        "checkpoint": {"format": "tt", "keep_best": 1},
                    },
                },
                "transformer_config": {"max_sequence_length": 32},
            },
            has_dataset=True,
        )
        prepared = get_strategy("sft").prepare(cfg, dataset=ds)
        assert prepared.checkpoints is not None and len(prepared.state.validation) == 2
    finally:
        restore_registries(saved)


def test_rotate_checkpoints_protects_keep_across_symlink_parent_and_saver_gates_non_coordinator(
    tmp_path, monkeypatch, caplog
):
    """rotate_checkpoints matches keep via realpath across symlinked parents, and DcpCheckpointing.saver skips the
    first-save val_loss history scan and warning on non-coordinator ranks."""
    from ttml.jobs.checkpoint import TRAINER_STATE
    from ttml.trainers.dcp_checkpointing import rotate_checkpoints

    real_root = tmp_path / "real_runs"
    real_root.mkdir()
    link_root = tmp_path / "link_runs"
    link_root.symlink_to(real_root)

    p1 = _write_job_ckpt(real_root, "ckpt-step-1", json.dumps({"metrics": {"val_loss": 0.9, "val_step": 1}}))
    p2 = _write_job_ckpt(real_root, "ckpt-step-2", json.dumps({"metrics": {"val_loss": 0.1, "val_step": 2}}))
    p3 = _write_job_ckpt(real_root, "ckpt-step-3", json.dumps({"metrics": {"val_loss": 0.8, "val_step": 3}}))
    # step_paths go through symlinked parent while keep is canonical realpath (p1 < p3, so without realpath match p1
    # would be deleted).
    rotate_checkpoints(
        [(1, link_root / "ckpt-step-1"), (2, link_root / "ckpt-step-2"), (3, link_root / "ckpt-step-3")],
        keep_last=None,
        keep_best=1,
        best_metric="val_loss",
        best_mode="min",
        read_metrics=lambda p: json.loads((Path(p) / TRAINER_STATE).read_text())["metrics"],
        keep=p1.resolve(),
    )
    assert sorted(p.name for p in real_root.iterdir()) == ["ckpt-step-1", "ckpt-step-2"]

    # Non-coordinator rank skips _list_complete_checkpoints scan and warning in DcpCheckpointing.saver.
    ckpt_dir = tmp_path / "non_coord"
    ckpt_dir.mkdir()
    io = DcpCheckpointing(keep_best=1, best_metric="val_loss", best_mode="min")
    trainer = SimpleNamespace(
        step=5,
        metrics={},
        eval_dataloader=None,
        config=SimpleNamespace(
            checkpoint_dir=str(ckpt_dir),
            checkpoint_prefix="",
            eval_interval=0,
            eval_on_end=False,
            save_interval=5,
            save_on_end=False,
            max_steps=10,
        ),
    )
    monkeypatch.setattr(io, "_save_impl", lambda tr, _d: str(ckpt_dir / "step_5"))
    monkeypatch.setattr("ttml.trainers.dcp_checkpointing._is_coordinator", lambda: False)
    monkeypatch.setattr(
        "ttml.trainers.dcp_checkpointing._list_complete_checkpoints",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("non-coordinator must not scan scan_dir")),
    )
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        io.saver(trainer)
    assert not caplog.records and io._metric_checked is False
