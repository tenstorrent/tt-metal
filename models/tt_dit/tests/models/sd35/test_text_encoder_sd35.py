# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from models.tt_dit.pipelines.stable_diffusion_35_large import text_encoder


def test_clip_pooled_embeddings_follow_prompt_order(monkeypatch):
    input_ids = torch.tensor([[1, 2], [3, 4]])
    sequence = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    pooled = torch.tensor([[10.0, 11.0], [20.0, 21.0]])
    encoder = SimpleNamespace(
        forward=lambda **_: ([sequence, sequence], sequence),
        pooled_output=lambda **_: pooled,
    )

    monkeypatch.setattr(text_encoder.tensor, "from_torch", lambda value, **_: value)
    monkeypatch.setattr(text_encoder.ttnn, "get_device_tensors", lambda value: [value])
    monkeypatch.setattr(text_encoder.ttnn, "to_torch", lambda value: value)

    prompt_embeds, pooled_embeds = text_encoder._get_clip_prompt_embeds(
        prompt=["first", "second"],
        num_images_per_prompt=2,
        tokenizer=lambda *args, **kwargs: SimpleNamespace(input_ids=input_ids),
        text_encoder=encoder,
        tokenizer_max_length=2,
        ttnn_device=None,
    )

    torch.testing.assert_close(prompt_embeds, sequence[[0, 0, 1, 1]])
    torch.testing.assert_close(pooled_embeds, pooled[[0, 0, 1, 1]])
