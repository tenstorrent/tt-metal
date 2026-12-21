# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python helpers from the ``examples/train`` entry point; no device needed."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

import ttml
from ttml.checkpointing import save_checkpoint
from ttml.common.config import load_config

# Not part of the installed ``ttml`` wheel. examples/qwen3 also ships a top-level ``train`` module and
# other tests put that dir on sys.path, so force ours to the front and evict a stale cache hit.
_TRAIN_EXAMPLE_DIR = os.path.realpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "sources", "examples", "train")
)
if _TRAIN_EXAMPLE_DIR in sys.path:
    sys.path.remove(_TRAIN_EXAMPLE_DIR)
sys.path.insert(0, _TRAIN_EXAMPLE_DIR)
for _name in ("train", "callbacks", "cli", "model_builders"):
    _cached = sys.modules.get(_name)
    if _cached is not None and not os.path.realpath(getattr(_cached, "__file__", "") or "").startswith(
        _TRAIN_EXAMPLE_DIR
    ):
        del sys.modules[_name]

from callbacks import EpochCallback  # noqa: E402
from cli import _build_parser  # noqa: E402
import model_builders  # noqa: E402
import train  # noqa: E402
from model_builders import LlamaSpec, _build_llama, parse_model_config  # noqa: E402
from ttml.datasets import causal_lm_cp_collate_fn  # noqa: E402
from train import (  # noqa: E402
    DeviceConfig,
    TrainingConfig,
    _apply_sdpa_backward_override,
    build_collate,
    build_lr_lambda,
    init_context_parallel,
    resolve_data_parallel_axes,
    resolve_effective_max_steps,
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


# ── sdpa_backward config parsing ──────────────────────────────────────────────


def test_sdpa_backward_from_string(expect_error):
    assert ttml.ops.attention.SDPABackward.from_string("default") == ttml.ops.attention.SDPABackward.Default
    assert ttml.ops.attention.SDPABackward.from_string("relay") == ttml.ops.attention.SDPABackward.Relay
    with expect_error(ValueError, "Unknown sdpa_backward"):
        ttml.ops.attention.SDPABackward.from_string("unknown")


def test_parse_model_config_sdpa_backward_and_example_yaml(monkeypatch, expect_error):
    default_cfg = parse_model_config({"transformer_config": {"model_type": "llama"}})
    assert isinstance(default_cfg.spec, LlamaSpec)
    assert default_cfg.spec.sdpa_backward == ttml.ops.attention.SDPABackward.Default

    tt_train_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("TT_METAL_RUNTIME_ROOT", str(tt_train_root.parent))
    train_yaml_path = tt_train_root / "configs" / "training_configs" / "training_shakespeare_tinyllama_char_relay.yaml"
    train_cfg = TrainingConfig(load_config(str(train_yaml_path)))
    relay_cfg = parse_model_config(load_config(train_cfg.model_config, str(tt_train_root)))
    assert isinstance(relay_cfg.spec, LlamaSpec)
    assert relay_cfg.spec.sdpa_backward == ttml.ops.attention.SDPABackward.Relay

    with expect_error(ValueError, "model_type=llama"):
        parse_model_config({"transformer_config": {"model_type": "gpt2", "sdpa_backward": "relay"}})


def test_sdpa_backward_cli_and_builder_wiring(monkeypatch, expect_error):
    parsed = _build_parser().parse_args(["--sdpa-backward", "relay"])
    assert parsed.sdpa_backward == "relay"

    llama_cfg = parse_model_config({"transformer_config": {"model_type": "llama", "vocab_size": 64}})
    _apply_sdpa_backward_override(llama_cfg, "relay")
    assert llama_cfg.spec.sdpa_backward == ttml.ops.attention.SDPABackward.Relay

    captured = {}
    monkeypatch.setattr(model_builders, "Llama", lambda cfg: captured.setdefault("cfg", cfg))
    _build_llama(llama_cfg, ttml.parallel.TPStrategy.NONE)
    assert captured["cfg"].sdpa_backward == ttml.ops.attention.SDPABackward.Relay

    with expect_error(SystemExit, "Unknown sdpa_backward"):
        _apply_sdpa_backward_override(llama_cfg, "bogus")

    gpt2_cfg = parse_model_config({"transformer_config": {"model_type": "gpt2"}})
    with expect_error(SystemExit, "model_type=llama"):
        _apply_sdpa_backward_override(gpt2_cfg, "relay")


def test_sdpa_backward_override_uses_resumed_model(tmp_path, monkeypatch, expect_error):
    path = str(tmp_path / "llama.pkl")
    cfg = parse_model_config({"transformer_config": {"model_type": "llama", "sdpa_backward": "relay"}})
    save_checkpoint(path, header={"step": 42, "model_config": cfg})
    _, restored = train.peek_checkpoint(path)
    assert restored.spec.sdpa_backward == ttml.ops.attention.SDPABackward.Relay

    # The default training YAML selects GPT-2; the Llama checkpoint determines the actual model.
    args = _build_parser().parse_args(["--resume", path, "--sdpa-backward", "default"])
    monkeypatch.setenv("TT_METAL_RUNTIME_ROOT", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setattr(train, "parse_args", lambda: args)
    monkeypatch.setattr(train, "ttml", Mock(ops=ttml.ops))
    monkeypatch.setattr(train, "np", Mock())
    monkeypatch.setattr(train, "random", Mock())
    monkeypatch.setattr(train, "build_dataset", lambda *args: (None, None))
    build = Mock(side_effect=RuntimeError("stop before model construction"))
    monkeypatch.setattr(train, "instantiate_model_from_config", build)

    with expect_error(RuntimeError, "stop before model construction"):
        train.main()
    assert build.call_args.args[0].spec.sdpa_backward == ttml.ops.attention.SDPABackward.Default


def test_sdpa_backward_rejects_composite_and_context_parallel(monkeypatch, expect_error):
    from ttml.models.llama import LlamaConfig
    import ttml.models.llama.gqattn as gqattn

    with expect_error(ValueError, "use_composite_sdpa"):
        LlamaConfig(
            hidden_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
            max_position_embeddings=256,
            use_composite_sdpa=True,
            sdpa_backward=ttml.ops.attention.SDPABackward.Relay,
        )

    monkeypatch.setattr(gqattn, "context_parallel_axis", lambda: "cp")
    with expect_error(ValueError, "context parallelism"):
        gqattn.GroupedQueryAttention(
            embedding_size=128,
            num_heads=2,
            num_groups=1,
            dropout=0.0,
            rope_params=None,
            sdpa_backward=ttml.ops.attention.SDPABackward.Relay,
        )
