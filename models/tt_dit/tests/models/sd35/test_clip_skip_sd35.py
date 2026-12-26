# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from models.tt_dit.pipelines.stable_diffusion_35_large import text_encoder


def test_clip_skip_applies_only_to_positive_prompts(monkeypatch):
    monkeypatch.setattr(text_encoder.tensor, "from_torch", lambda value, **kwargs: value)
    monkeypatch.setattr(text_encoder.ttnn, "get_device_tensors", lambda value: [value])
    monkeypatch.setattr(text_encoder.ttnn, "to_torch", lambda value: value)

    tokenizer = Mock(return_value=SimpleNamespace(input_ids=torch.zeros((1, 1), dtype=torch.long)))
    tokenizer.model_max_length = 1

    def make_clip_encoder(offset):
        hidden_states = tuple(torch.full((1, 1, 1), float(offset + layer)) for layer in range(3))
        return SimpleNamespace(
            forward=Mock(return_value=(hidden_states, None)),
            pooled_output=Mock(return_value=torch.zeros((1, 1))),
        )

    encoder = text_encoder.TextEncoder.__new__(text_encoder.TextEncoder)
    encoder._device = None
    encoder._tokenizer_1 = encoder._tokenizer_2 = tokenizer
    encoder._text_encoder_1 = make_clip_encoder(10)
    encoder._text_encoder_2 = make_clip_encoder(20)
    encoder._tokenizer_3 = encoder._text_encoder_3 = None
    encoder._max_t5_sequence_length = 1
    encoder._joint_attention_dim = 2

    embeddings, _ = encoder.encode_cfg(
        (["positive"],) * 3,
        (["negative"],) * 3,
        num_images_per_prompt=1,
        cfg_enabled=True,
        clip_skip=1,
    )

    torch.testing.assert_close(embeddings[:, 0, :], torch.tensor([[11.0, 21.0], [10.0, 20.0]]))
