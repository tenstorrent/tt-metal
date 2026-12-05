# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Which checkpoints a run keeps (``keep_last`` / ``keep_best``) and the metrics they are ranked by. No device."""

from __future__ import annotations

import json
import math

import numpy as np
from pydantic import ValidationError

from ttml.jobs import CheckpointSettings
from ttml.trainers import DcpCheckpointing
from ttml.trainers.dcp_checkpointing import measured_at, recorded_metrics, select_checkpoints


def test_without_a_policy_every_checkpoint_stays():
    assert select_checkpoints([(3, 1.0), (1, None), (2, 0.5)], None, None) == {1, 2, 3}
    assert select_checkpoints([], 2, 1) == set()


def test_keep_last_keeps_the_newest():
    assert select_checkpoints([(4, None), (1, None), (3, None), (2, None)], 2, None) == {3, 4}


def test_keep_best_keeps_the_best_and_the_newest():
    entries = [(1, 3.0), (2, 1.0), (3, 2.0), (4, 5.0)]
    assert select_checkpoints(entries, None, 1) == {2, 4}, "the newest stays for a resume"
    assert select_checkpoints(entries, None, 2) == {2, 3, 4}
    assert select_checkpoints(entries, None, 1, mode="max") == {4}
    assert select_checkpoints(entries, 1, 1, mode="max") == {4}
    assert select_checkpoints(entries, 2, 1) == {2, 3, 4}


def test_only_finite_measured_values_rank():
    entries = [(1, math.nan), (2, None), (3, 7.0), (4, math.inf), (5, None)]
    assert select_checkpoints(entries, None, 1) == {3, 5}
    assert select_checkpoints(entries, None, 1, mode="max") == {3, 5}
    assert select_checkpoints([(1, None), (2, math.nan)], None, 1) == {2}


def test_a_validation_loss_counts_only_at_the_step_it_was_measured_at():
    metrics = {"train_loss": 2.5, "val_loss": 1.25, "val_step": 10, "score": 3}
    assert measured_at(metrics, 10, "val_loss") == 1.25
    assert measured_at(metrics, 11, "val_loss") is None, "a checkpoint between validations"
    assert measured_at(metrics, 11, "train_loss") == 2.5
    assert measured_at(metrics, 11, "score") == 3.0


def test_a_metric_without_a_number_is_not_measured():
    metrics = {"val_loss": None, "val_step": 4, "name": "best", "flag": True}
    for name in ("val_loss", "name", "flag", "missing"):
        assert measured_at(metrics, 4, name) is None, name


def test_recorded_metrics_are_plain_json():
    class Trainer:
        metrics = {"train_loss": np.float32(0.5), "val_step": np.int64(3), "note": "x"}

    recorded = recorded_metrics(Trainer())
    assert recorded == {"train_loss": 0.5, "val_step": 3, "note": "x"}
    assert type(recorded["train_loss"]) is float and type(recorded["val_step"]) is int
    json.dumps(recorded)
    assert recorded_metrics(object()) == {}, "a trainer without metrics records none"


def test_the_policies_are_checked(expect_error):
    with expect_error(ValueError, "keep_best must be at least 1"):
        DcpCheckpointing(keep_best=0)
    with expect_error(ValueError, "best_mode must be 'min' or 'max'"):
        DcpCheckpointing(best_mode="median")
    with expect_error(ValidationError, "greater than 0"):
        CheckpointSettings(output_dir="out", format="tt", keep_best=0)
    with expect_error(ValidationError, "best_mode"):
        CheckpointSettings(output_dir="out", format="tt", best_mode="median")
    settings = CheckpointSettings(output_dir="out", format="tt", keep_best=2, best_metric="score", best_mode="max")
    assert (settings.keep_best, settings.best_metric, settings.best_mode) == (2, "score", "max")
