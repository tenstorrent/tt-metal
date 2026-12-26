# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.tt_dit.pipelines.stable_diffusion_35_large.text_encoder import _get_t5_prompt_embeds


@pytest.mark.parametrize("max_sequence_length", [128, 256])
def test_disabled_t5_prompt_embeds_use_configured_length(max_sequence_length):
    prompt_embeds = _get_t5_prompt_embeds(
        prompt=["first prompt", "second prompt"],
        device=None,
        joint_attention_dim=8,
        max_sequence_length=max_sequence_length,
        num_images_per_prompt=2,
        text_encoder=None,
        tokenizer_max_length=77,
        tokenizer=None,
    )

    assert prompt_embeds.shape == (4, max_sequence_length, 8)
    assert prompt_embeds.dtype == torch.bfloat16
    assert torch.count_nonzero(prompt_embeds).item() == 0
