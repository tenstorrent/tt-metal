# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ttnn
from models.tt_dit.parallel.config import DiTParallelConfig
from models.tt_dit.pipelines.fibo.pipeline_fibo import FiboPipelineConfig
from models.tt_dit.pipelines.motif.pipeline_motif import MotifPipelineConfig
from models.tt_dit.pipelines.qwenimage import pipeline_qwenimage as qwenimage
from models.tt_dit.pipelines.stable_diffusion_35_large import pipeline_stable_diffusion_35_large as sd35


@pytest.mark.parametrize(
    "config_type, blackhole, mesh, enabled_factor",
    [
        (MotifPipelineConfig, False, (2, 4), 2),
        (MotifPipelineConfig, False, (4, 8), 2),
        (sd35.StableDiffusion3PipelineConfig, False, (2, 4), 2),
        (sd35.StableDiffusion3PipelineConfig, False, (4, 8), 2),
        (FiboPipelineConfig, False, (2, 4), 2),
        (FiboPipelineConfig, True, (2, 2), 2),
        (FiboPipelineConfig, True, (4, 8), 2),
        (qwenimage.QwenImagePipelineConfig, False, (2, 4), 1),
        (qwenimage.QwenImagePipelineConfig, False, (4, 8), 2),
        (qwenimage.QwenImagePipelineConfig, True, (2, 2), 2),
        (qwenimage.QwenImagePipelineConfig, True, (2, 4), 2),
        (qwenimage.QwenImagePipelineConfig, True, (4, 8), 2),
    ],
)
def test_cfg_disabled_uses_one_submesh(monkeypatch, config_type, blackhole, mesh, enabled_factor):
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: blackhole)
    if config_type is qwenimage.QwenImagePipelineConfig:
        checkpoint = SimpleNamespace(load_config=lambda _: {"_class_name": "QwenImagePipeline"})
        monkeypatch.setattr(qwenimage, "diffusers", SimpleNamespace(DiffusionPipeline=checkpoint))
    kwargs = {"edit": False} if config_type is FiboPipelineConfig else {}
    shape = ttnn.MeshShape(*mesh)
    enabled = config_type.default(mesh_shape=shape, cfg_enabled=True, **kwargs)
    disabled = config_type.default(mesh_shape=shape, cfg_enabled=False, **kwargs)

    assert enabled.dit_parallel_config.cfg_parallel.factor == enabled_factor
    assert disabled.dit_parallel_config.cfg_parallel.factor == 1
    assert disabled.dit_parallel_config.tensor_parallel == enabled.dit_parallel_config.tensor_parallel
    assert disabled.dit_parallel_config.sequence_parallel == enabled.dit_parallel_config.sequence_parallel
    if config_type is sd35.StableDiffusion3PipelineConfig:
        assert enabled.enable_t5_text_encoder == disabled.enable_t5_text_encoder == (mesh == (4, 8))


def test_sd35_cfg_disabled_places_vae_on_single_submesh(monkeypatch):
    submesh = Mock(shape=ttnn.MeshShape(4, 4))
    mesh = Mock(shape=ttnn.MeshShape(4, 8))
    mesh.create_submeshes.return_value = [submesh]
    config = sd35.StableDiffusion3PipelineConfig.default(
        mesh_shape=mesh.shape,
        cfg_enabled=False,
        dit_parallel_config=DiTParallelConfig.from_tuples(cfg=(1, 1), sp=(4, 0), tp=(4, 1)),
    )
    for name in (
        "CCLManager",
        "SD35Checkpoint",
        "FlowMatchEulerDiscreteScheduler",
        "TextEncoder",
        "Tracer",
        "VAEDecoderAdapter",
    ):
        monkeypatch.setattr(sd35, name, Mock())
    monkeypatch.setattr(ttnn, "synchronize_device", Mock())
    monkeypatch.setattr(sd35.StableDiffusion3Pipeline, "_reshape_encoder", lambda self: nullcontext())
    monkeypatch.setattr(sd35.StableDiffusion3Pipeline, "__call__", Mock())

    pipeline = sd35.StableDiffusion3Pipeline(device=mesh, config=config)

    assert pipeline.vae_device is pipeline.encoder_device is submesh
    assert pipeline.vae_submesh_idx == 0
