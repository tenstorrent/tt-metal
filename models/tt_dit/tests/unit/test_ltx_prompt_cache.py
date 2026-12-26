# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch

from models.tt_dit.pipelines.ltx.pipeline_ltx import LTXPipeline


def _pipeline(checkpoint_name, gemma_path, mode, value):
    pipeline = LTXPipeline.__new__(LTXPipeline)
    pipeline.checkpoint_name = checkpoint_name
    pipeline.gemma_path = gemma_path
    pipeline.mode = mode
    audio = torch.tensor([-value]) if mode == "av" else None
    pipeline.gemma_encoder_pair = Mock()
    pipeline.gemma_encoder_pair.encode.return_value = [(torch.tensor([value]), audio)]
    return pipeline


@pytest.mark.parametrize(
    "checkpoint_name,gemma_path,mode",
    [
        ("distilled.safetensors", "gemma", "av"),
        ("dev.safetensors", "other-gemma", "av"),
        ("dev.safetensors", "gemma", "video"),
    ],
    ids=["checkpoint", "gemma", "mode"],
)
def test_prompt_cache_isolates_encoder_config(tmp_path, monkeypatch, checkpoint_name, gemma_path, mode):
    monkeypatch.setenv("TT_DIT_CACHE_DIR", str(tmp_path))
    prompts = ["a cat playing piano"]
    original = _pipeline("dev.safetensors", "gemma", "av", 1.0)
    original.encode_prompts(prompts)

    changed = _pipeline(checkpoint_name, gemma_path, mode, 2.0)
    [(video, audio)] = changed.encode_prompts(prompts)
    assert video.item() == 2.0
    changed.gemma_encoder_pair.encode.assert_called_once_with(prompts)

    matching = _pipeline(checkpoint_name, gemma_path, mode, 3.0)
    [(cached_video, cached_audio)] = matching.encode_prompts(prompts)
    assert cached_video.item() == 2.0
    if mode == "av":
        assert audio.item() == cached_audio.item() == -2.0
    else:
        assert audio is cached_audio is None
    matching.gemma_encoder_pair.encode.assert_not_called()
