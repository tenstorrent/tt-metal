# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import types

import pytest

import ttnn
from models.tt_dit.pipelines.qwenimage import pipeline_qwenimage
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline

# The diffusers class of each checkpoint, without the hub: _mode only needs it to pick the checkpoint's kind.
_CLASSES = {"Qwen/Qwen-Image": "QwenImagePipeline", "Qwen/Qwen-Image-Edit-2511": "QwenImageEditPlusPipeline"}


@pytest.mark.parametrize("checkpoint_name", list(_CLASSES))
def test_create_pipeline_takes_edit_from_the_checkpoint(checkpoint_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Host only: with no pipeline config, an edit checkpoint gets the edit config, as on main."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: True)
    monkeypatch.setattr(pipeline_qwenimage, "_mode", lambda name: pipeline_qwenimage._MODES[_CLASSES[name]])
    built = []
    monkeypatch.setattr(QwenImagePipeline, "__init__", lambda self, *, device, config: built.append(config))
    QwenImagePipeline.create_pipeline(mesh_device=types.SimpleNamespace(shape=(4, 8)), checkpoint_name=checkpoint_name)
    assert built[0].max_images == pipeline_qwenimage._mode(checkpoint_name).max_images


def test_create_pipeline_refuses_a_config_that_does_not_match_the_checkpoint(
    expect_error, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: True)
    monkeypatch.setattr(pipeline_qwenimage, "_mode", lambda name: pipeline_qwenimage._MODES[_CLASSES[name]])
    monkeypatch.setattr(QwenImagePipeline, "__init__", lambda self, *, device, config: None)
    with expect_error(ValueError, "does not match"):
        QwenImagePipeline.create_pipeline(
            mesh_device=types.SimpleNamespace(shape=(4, 8)),
            checkpoint_name="Qwen/Qwen-Image-Edit-2511",
            pipeline_config=QwenImagePipeline.get_pipeline_config((4, 8)),
        )
