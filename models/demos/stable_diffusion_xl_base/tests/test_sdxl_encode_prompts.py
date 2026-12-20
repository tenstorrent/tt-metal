# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch

from models.demos.stable_diffusion_xl_base.tt import tt_sdxl_pipeline


@pytest.mark.parametrize(
    "prompts, negative_prompts, expected_batches",
    [
        pytest.param("a cat", "blurry", [(["a cat"], "blurry")], id="single-string"),
        pytest.param("", "blurry", [([""], "blurry")], id="empty-string"),
        pytest.param(
            ["a cat", "a dog"], ["blurry", "dark"], [(["a cat"], ["blurry"]), (["a dog"], ["dark"])], id="list"
        ),
    ],
)
def test_encode_prompts_on_device(monkeypatch, prompts, negative_prompts, expected_batches):
    batches = []

    def encode_batch(*args, prompt, negative_prompt, **kwargs):
        batch = [prompt] if isinstance(prompt, str) else prompt
        batches.append((batch, negative_prompt))
        embeddings = torch.zeros(len(batch), 2, 3)
        pooled_embeddings = torch.zeros(len(batch), 4)
        return embeddings, embeddings, pooled_embeddings, pooled_embeddings

    monkeypatch.setattr(tt_sdxl_pipeline, "batch_encode_prompt_on_device", encode_batch)
    monkeypatch.setattr(tt_sdxl_pipeline, "profiler", Mock())

    pipeline = tt_sdxl_pipeline.TtSDXLPipeline.__new__(tt_sdxl_pipeline.TtSDXLPipeline)
    pipeline.pipeline_config = tt_sdxl_pipeline.TtSDXLPipelineConfig(1, 5.0, False)
    pipeline.encoders_compiled = True
    pipeline.batch_size = 1
    pipeline.cpu_device = "cpu"
    pipeline.torch_pipeline = None
    pipeline.tt_text_encoder = None
    pipeline.tt_text_encoder_2 = None
    pipeline.ttnn_device = None

    embeddings, pooled_embeddings = pipeline.encode_prompts(prompts, negative_prompts)

    assert batches == expected_batches
    assert embeddings.shape == (len(expected_batches), 2, 2, 3)
    assert pooled_embeddings.shape == (len(expected_batches), 2, 4)
