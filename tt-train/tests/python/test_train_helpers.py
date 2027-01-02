# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python helpers from the ``examples/train`` entry point; no device needed."""

from __future__ import annotations

import os
import sys
import types

import pytest

from ttml.checkpointing import save_checkpoint

# Not part of the installed ``ttml`` wheel, so force this dir to the front of sys.path and evict a ``train`` or
# ``callbacks`` module that another test may have imported from elsewhere.
_TRAIN_EXAMPLE_DIR = os.path.realpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "sources", "examples", "train")
)
if _TRAIN_EXAMPLE_DIR in sys.path:
    sys.path.remove(_TRAIN_EXAMPLE_DIR)
sys.path.insert(0, _TRAIN_EXAMPLE_DIR)
for _name in ("train", "callbacks"):
    _cached = sys.modules.get(_name)
    if _cached is not None and not os.path.realpath(getattr(_cached, "__file__", "") or "").startswith(
        _TRAIN_EXAMPLE_DIR
    ):
        del sys.modules[_name]

import checkpointing  # noqa: E402
from callbacks import EpochCallback  # noqa: E402
from ttml.common.utils import build_mesh  # noqa: E402
from ttml.datasets import causal_lm_cp_collate_fn  # noqa: E402
from train import (  # noqa: E402
    DeviceConfig,
    TrainingConfig,
    build_collate,
    build_lr_lambda,
    init_context_parallel,
    resolve_data_parallel_axes,
    resolve_effective_max_steps,
    resolve_moe_axis,
    resolve_warmup_steps,
)


def _config(**training_config) -> TrainingConfig:
    return TrainingConfig({"training_config": training_config})


# ── resolve_warmup_steps ──────────────────────────────────────────────────────


def test_warmup_defaults_to_ratio_of_schedule():
    assert resolve_warmup_steps(_config(), 1000) == 100


def test_warmup_ratio_is_configurable():
    assert resolve_warmup_steps(_config(warmup_ratio=0.25), 1000) == 250


def test_explicit_warmup_steps_overrides_ratio():
    assert resolve_warmup_steps(_config(warmup_ratio=0.25, warmup_steps=7), 1000) == 7


def test_warmup_steps_zero_means_no_warmup():
    # Distinct from unset: 0 must not fall through to warmup_ratio.
    assert resolve_warmup_steps(_config(warmup_ratio=0.25, warmup_steps=0), 1000) == 0


def test_warmup_is_clamped_to_the_schedule_length():
    assert resolve_warmup_steps(_config(warmup_steps=5000), 1000) == 1000


def test_negative_warmup_steps_clamps_to_zero():
    assert resolve_warmup_steps(_config(warmup_steps=-5), 1000) == 0


# ── build_lr_lambda ───────────────────────────────────────────────────────────

_PEAK_LR = 1.0


def _schedule(total_steps: int = 1000, **training_config):
    training_config.setdefault("scheduler_type", "warmup_linear")
    return build_lr_lambda(_config(**training_config), total_steps)


def test_warmup_ramps_to_peak_over_the_warmup_window():
    schedule = _schedule()  # warmup_ratio 0.1 of 1000 steps
    # The step index is 0-based, so the first step is at peak/warmup rather than at 0,
    # and the peak is reached on the last warmup step.
    assert schedule(0) == pytest.approx(_PEAK_LR / 100)
    assert schedule(49) == pytest.approx(0.5)
    assert schedule(99) == pytest.approx(_PEAK_LR)


def test_zero_warmup_starts_at_peak_and_decays_immediately():
    # The step index is 0-based, so an inclusive warmup bound would return 0.0 here.
    schedule = _schedule(warmup_steps=0)
    assert schedule(0) == pytest.approx(_PEAK_LR)
    assert schedule(1) < _PEAK_LR


def test_decay_reaches_min_lr_at_the_horizon():
    schedule = _schedule(min_lr_ratio=0.05)
    assert schedule(1000) == pytest.approx(_PEAK_LR * 0.05)


def test_constant_schedule_ignores_the_warmup_knobs():
    schedule = _schedule(scheduler_type="identity", warmup_steps=100)
    assert schedule(0) == pytest.approx(_PEAK_LR)
    assert schedule(1000) == pytest.approx(_PEAK_LR)


# ── resolve_effective_max_steps ───────────────────────────────────────────────


def test_step_cap_alone_sets_the_run_length():
    assert resolve_effective_max_steps(_config(max_steps=1000), steps_per_epoch=10.0) == 1000


def test_epoch_cap_alone_sets_the_run_length():
    assert resolve_effective_max_steps(_config(max_steps=0, num_epochs=3), steps_per_epoch=10.0) == 30


def test_epoch_cap_rounds_up_to_cover_the_last_partial_step():
    assert resolve_effective_max_steps(_config(max_steps=0, num_epochs=1), steps_per_epoch=10.9) == 11


def test_epoch_cap_is_at_least_one_step():
    assert resolve_effective_max_steps(_config(max_steps=0, num_epochs=1), steps_per_epoch=0.2) == 1


@pytest.mark.parametrize(
    ("max_steps", "num_epochs", "expected"),
    [(1000, 3, 30), (10, 3, 10)],
)
def test_the_first_of_the_two_caps_wins(max_steps, num_epochs, expected):
    cfg = _config(max_steps=max_steps, num_epochs=num_epochs)
    assert resolve_effective_max_steps(cfg, steps_per_epoch=10.0) == expected


def test_no_cap_at_all_is_rejected(expect_error):
    with expect_error(ValueError, "No stop condition"):
        resolve_effective_max_steps(_config(max_steps=0, num_epochs=0), steps_per_epoch=10.0)


# ── EpochCallback ─────────────────────────────────────────────────────────────


def _run_steps(callback: EpochCallback, steps, start_step: int = 0) -> None:
    trainer = types.SimpleNamespace(step=start_step)
    callback.on_train_begin(trainer)
    for step in steps:
        callback.on_step_end(trainer, step, 0.0, 1e-3)


def test_epoch_printed_once_per_crossing(capsys):
    callback = EpochCallback(steps_per_epoch=4.0)
    _run_steps(callback, range(1, 9))
    assert capsys.readouterr().out.splitlines() == ["Epoch 1 completed", "Epoch 2 completed"]


def test_resuming_does_not_replay_completed_epochs(capsys):
    callback = EpochCallback(steps_per_epoch=4.0)
    _run_steps(callback, range(9, 13), start_step=8)
    assert capsys.readouterr().out.splitlines() == ["Epoch 3 completed"]


def test_multiple_epochs_in_one_step_are_all_reported(capsys):
    # Corpus smaller than a single step's token budget.
    callback = EpochCallback(steps_per_epoch=0.5)
    _run_steps(callback, [1])
    assert capsys.readouterr().out.splitlines() == ["Epoch 1 completed", "Epoch 2 completed"]


# ── resolve_data_parallel_axes ────────────────────────────────────────────────


def _mesh(**axes):
    return types.SimpleNamespace(has_axis=lambda a: a in axes, axis_size=lambda a: axes[a])


@pytest.mark.parametrize(
    ("axes", "expected_axes", "expected_size"),
    [
        ({}, [], 1),
        ({"dp": 8}, ["dp"], 8),
        ({"fsdp": 8}, ["fsdp"], 8),
        ({"dp": 2, "fsdp": 4}, ["dp", "fsdp"], 8),
        ({"fsdp": 4, "tp": 2}, ["fsdp"], 4),
        ({"dp": 1, "fsdp": 8}, ["fsdp"], 8),
    ],
    ids=["single_device", "ddp", "fsdp", "hsdp", "fsdp_tp", "size_one_dp"],
)
def test_data_parallel_size_counts_only_batch_sharding_axes(axes, expected_axes, expected_size):
    assert resolve_data_parallel_axes(_mesh(**axes)) == (expected_axes, expected_size)


def test_context_parallel_rejects_non_llama(expect_error):
    device_cfg = DeviceConfig({"device_config": {"enable_cp": True, "mesh_shape": [1, 2]}})
    with expect_error(NotImplementedError, "llama only"):
        init_context_parallel(device_cfg, "gpt2")


def test_build_collate_takes_the_cp_collate_under_cp():
    device_cfg = DeviceConfig({"device_config": {"enable_cp": True, "mesh_shape": [1, 2]}})
    collate, data_parallel_size = build_collate(_mesh(cp=2), _config(), device_cfg, seq_len=64)
    assert collate.func is causal_lm_cp_collate_fn
    assert data_parallel_size == 1


# ── checkpoint discovery and resume ───────────────────────────────────────────


def _save(path, step):
    save_checkpoint(str(path), header={"step": step, "model_config": None})


@pytest.mark.parametrize("final_step, expected", [(10, "model_step_20.pkl"), (20, "model_final.pkl")])
def test_latest_checkpoint_is_the_one_with_the_highest_step(tmp_path, final_step, expected):
    _save(tmp_path / "model_final.pkl", final_step)
    _save(tmp_path / "model_step_20.pkl", 20)

    assert checkpointing.find_latest_checkpoint(str(tmp_path), "model") == str(tmp_path / expected)


@pytest.mark.parametrize("content", [None, b"", b"not a checkpoint"])
def test_resume_from_an_unreadable_checkpoint_stops(tmp_path, content, expect_error):
    path = tmp_path / "model_step_5.pkl"
    if content is not None:
        path.write_bytes(content)

    with expect_error(SystemExit, "cannot resume from"):
        checkpointing.resolve_resume(str(path), "", "model")


def test_resume_without_a_checkpoint_starts_fresh(tmp_path):
    assert checkpointing.resolve_resume("", str(tmp_path), "model") == (None, None, None)


# ── resolve_moe_axis ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("device_config", "message"),
    [
        ({"enable_ddp": True, "mesh_shape": [2, 1], "moe_axis": 0}, "data-parallel 'dp'"),
        ({"enable_fsdp": True, "mesh_shape": [2, 1], "moe_axis": 0}, "data-parallel 'fsdp'"),
    ],
)
def test_moe_axis_on_a_data_parallel_axis_is_rejected(device_config, message, expect_error):
    cfg = DeviceConfig({"device_config": device_config})
    mesh = build_mesh(cfg)
    with expect_error(ValueError, message):
        resolve_moe_axis(cfg, mesh)


def test_moe_axis_on_a_placeholder_axis_is_renamed_to_moe_ep():
    cfg = DeviceConfig({"device_config": {"mesh_shape": [2, 1], "moe_axis": 0}})
    mesh, axis = resolve_moe_axis(cfg, build_mesh(cfg))
    assert axis == "moe_ep"
    assert tuple(mesh.axis_names) == ("moe_ep", "_1")


def test_moe_axis_keeps_an_existing_axis_name():
    cfg = DeviceConfig({"device_config": {"mesh_shape": [2, 1], "enable_tp": True, "moe_axis": 0}})
    mesh, axis = resolve_moe_axis(cfg, build_mesh(cfg))
    assert axis == "tp"
    assert tuple(mesh.axis_names) == ("tp", "_1")


def test_moe_axis_on_a_size_one_data_parallel_axis_is_kept():
    cfg = DeviceConfig({"device_config": {"mesh_shape": [1, 1], "enable_ddp": True, "moe_axis": 0}})
    _, axis = resolve_moe_axis(cfg, build_mesh(cfg))
    assert axis == "dp"


def test_moe_axis_disabled_returns_none():
    cfg = DeviceConfig({"device_config": {"mesh_shape": [1, 1]}})
    mesh = build_mesh(cfg)
    resolved_mesh, axis = resolve_moe_axis(cfg, mesh)
    assert axis is None
    assert resolved_mesh is mesh


def test_moe_axis_out_of_range_is_rejected(expect_error):
    cfg = DeviceConfig({"device_config": {"mesh_shape": [2, 1], "moe_axis": 2}})
    with expect_error(ValueError, "out of range"):
        resolve_moe_axis(cfg, build_mesh(cfg))
