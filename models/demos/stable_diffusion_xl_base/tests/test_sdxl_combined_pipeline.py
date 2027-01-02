# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.stable_diffusion_xl_base.tt.tt_sdxl_combined_pipeline import (
    TtSDXLCombinedPipeline,
    TtSDXLCombinedPipelineConfig,
)


def make_pipeline(config, scheduler, settings):
    pipeline = Mock(pipeline_config=config)
    pipeline.encode_prompts.return_value = None, None
    for name in settings:
        getattr(pipeline, f"set_{name}").side_effect = partial(setattr, config, name)

    def generate_input_tensors(denoising_start=None, **kwargs):
        steps = config.num_inference_steps
        step_ratio = scheduler.num_train_timesteps // steps
        scheduler.torch_timesteps = list(reversed(range(1, step_ratio * steps, step_ratio)))
        if denoising_start is not None:
            cutoff = round(scheduler.num_train_timesteps * (1.0 - denoising_start))
            steps = sum(timestep < cutoff for timestep in scheduler.torch_timesteps)
        pipeline.num_inference_steps = steps
        return None, [None], [None]

    def generate_images(**kwargs):
        return {name: getattr(config, name) for name in settings}, pipeline.num_inference_steps

    pipeline.generate_input_tensors.side_effect = generate_input_tensors
    pipeline.generate_images.side_effect = generate_images
    return pipeline


@pytest.mark.parametrize("use_refiner", [False, True], ids=["base", "base_and_refiner"])
@pytest.mark.parametrize("explicit_defaults", [False, True], ids=["implicit_defaults", "explicit_defaults"])
def test_generate_restores_defaults_after_overrides(use_refiner, explicit_defaults):
    config = TtSDXLCombinedPipelineConfig(
        image_resolution=(1024, 1024),
        num_inference_steps=20,
        guidance_scale=5.0,
        is_galaxy=False,
        use_cfg_parallel=False,
        vae_on_device=False,
        encoders_on_device=False,
        capture_trace=False,
        use_refiner=use_refiner,
        denoising_split=0.8 if use_refiner else 1.0,
    )
    defaults = {
        "num_inference_steps": 20,
        "guidance_scale": 5.0,
        "crop_coords_top_left": (0, 0),
        "guidance_rescale": 0.0,
    }
    overrides = {
        "num_inference_steps": 30,
        "guidance_scale": 7.0,
        "crop_coords_top_left": (64, 64),
        "guidance_rescale": 0.7,
    }
    pipeline = TtSDXLCombinedPipeline.__new__(TtSDXLCombinedPipeline)
    pipeline.config = config
    pipeline.batch_size = 1
    pipeline._compiled = True
    pipeline.shared_scheduler = SimpleNamespace(
        num_train_timesteps=1000, torch_timesteps=list(range(951, 0, -50)), set_step_index=Mock()
    )
    pipeline.base_pipeline = make_pipeline(config.create_base_config(), pipeline.shared_scheduler, defaults)
    if use_refiner:
        pipeline.refiner_pipeline = make_pipeline(config.create_refiner_config(), pipeline.shared_scheduler, defaults)

    override_images = pipeline.generate("a prompt", "", **overrides)
    default_images = pipeline.generate("a prompt", "", **(defaults if explicit_defaults else {}))

    assert default_images == (defaults, 4 if use_refiner else 20)
    assert override_images == (overrides, 7 if use_refiner else 30)
    assert len(pipeline.shared_scheduler.torch_timesteps) == 20
    if use_refiner:
        assert pipeline.refiner_pipeline.generate_input_tensors.call_args_list[0].kwargs["torch_image"] == (
            overrides,
            23,
        )
        assert pipeline.refiner_pipeline.generate_input_tensors.call_args.kwargs["torch_image"] == (defaults, 16)
