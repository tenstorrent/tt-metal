# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for the MiniMax-H3 adapter settings resolver (args > env > checkpoint defaults).
A mis-scaled or mis-shifted adapter still produces video, so these are checked here."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from models.tt_dit.pipelines.minimax_h3 import weights_minimax_h3 as weights

DEFAULTS = {"default_video_shift": 12.0, "default_audio_shift": 3.0}
_FL2V_4STEP = "/adapters/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"


@pytest.fixture
def clean_env(monkeypatch):
    for name in (weights.LORA_PATH_ENV, weights.LORA_STRENGTH_ENV, weights.VIDEO_SHIFT_ENV, weights.AUDIO_SHIFT_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_nothing_set_runs_the_base_model_at_checkpoint_shifts(clean_env):
    settings = weights.resolve_adapter_settings(**DEFAULTS)
    assert settings == weights.AdapterSettings(lora_path=None, lora_strength=1.0, video_shift=12.0, audio_shift=3.0)


def test_environment_fills_every_unset_field(clean_env):
    clean_env.setenv(weights.LORA_PATH_ENV, "/adapters/turbo.safetensors")
    clean_env.setenv(weights.LORA_STRENGTH_ENV, "0.5")
    clean_env.setenv(weights.VIDEO_SHIFT_ENV, "6")
    clean_env.setenv(weights.AUDIO_SHIFT_ENV, "3.0")
    settings = weights.resolve_adapter_settings(**DEFAULTS)
    assert settings.lora_path == Path("/adapters/turbo.safetensors")
    assert settings.lora_strength == 0.5
    assert (settings.video_shift, settings.audio_shift) == (6.0, 3.0)


def test_explicit_arguments_win_over_the_environment(clean_env):
    clean_env.setenv(weights.LORA_PATH_ENV, "/adapters/env.safetensors")
    clean_env.setenv(weights.LORA_STRENGTH_ENV, "0.5")
    clean_env.setenv(weights.VIDEO_SHIFT_ENV, "6")
    settings = weights.resolve_adapter_settings(
        lora_path="/adapters/arg.safetensors", lora_strength=2.0, video_shift=12.0, **DEFAULTS
    )
    assert settings.lora_path == Path("/adapters/arg.safetensors")
    assert settings.lora_strength == 2.0
    assert settings.video_shift == 12.0


def test_shift_overrides_apply_without_an_adapter(clean_env):
    clean_env.setenv(weights.VIDEO_SHIFT_ENV, "6")
    settings = weights.resolve_adapter_settings(**DEFAULTS)
    assert settings.lora_path is None
    assert settings.video_shift == 6.0


def test_empty_path_variable_means_no_adapter(clean_env):
    clean_env.setenv(weights.LORA_PATH_ENV, "")
    assert weights.resolve_adapter_settings(**DEFAULTS).lora_path is None


@pytest.mark.parametrize("field", ["lora_strength", "video_shift", "audio_shift"])
def test_non_positive_values_are_rejected(clean_env, field, expect_error):
    with expect_error(ValueError, field):
        weights.resolve_adapter_settings(**{field: 0.0}, **DEFAULTS)


@pytest.mark.parametrize(
    "lora_path, video_shift",
    [
        (_FL2V_4STEP, 6.0),
        ("/adapters/minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors", 6.0),
        ("/adapters/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", 12.0),
        ("/adapters/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", 12.0),
        ("/adapters/minimax_h3_hyperflow_8step_v1.0.safetensors", 12.0),
    ],
)
def test_an_adapter_without_a_shift_runs_at_its_files_video_shift(clean_env, lora_path, video_shift):
    settings = weights.resolve_adapter_settings(lora_path=lora_path, **DEFAULTS)
    assert (settings.video_shift, settings.audio_shift) == (video_shift, 3.0)
    clean_env.setenv(weights.LORA_PATH_ENV, lora_path)
    assert weights.resolve_adapter_settings(**DEFAULTS).video_shift == video_shift


def test_argument_and_environment_win_over_the_files_video_shift(clean_env):
    assert weights.resolve_adapter_settings(lora_path=_FL2V_4STEP, video_shift=12.0, **DEFAULTS).video_shift == 12.0
    clean_env.setenv(weights.VIDEO_SHIFT_ENV, "9")
    assert weights.resolve_adapter_settings(lora_path=_FL2V_4STEP, **DEFAULTS).video_shift == 9.0


@pytest.mark.parametrize("video_shift, expected", [(None, 6.0), (12.0, 12.0)])
def test_turbo_pipeline_without_a_shift_runs_the_file_at_its_own(clean_env, tmp_path, video_shift, expected):
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo

    lora_path = tmp_path / Path(_FL2V_4STEP).name
    save_file({"delta": torch.zeros(1)}, str(lora_path))
    built = []
    clean_env.setattr(turbo.MiniMaxH3Pipeline, "__init__", lambda self, **kwargs: built.append(kwargs))
    turbo.MiniMaxH3TurboPipeline(lora_path=lora_path, **({} if video_shift is None else {"video_shift": video_shift}))
    assert [(kwargs["video_shift"], kwargs["audio_shift"]) for kwargs in built] == [(expected, 3.0)]
