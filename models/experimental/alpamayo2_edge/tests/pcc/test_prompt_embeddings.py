# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.reference.prompt import merge_image_tokens
from models.experimental.alpamayo2_edge.tests.text_common import (
    driving_prompt,
    lm_head_state_dict,
    text_config,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tests.vision_common import (
    projector_state_dict,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel
from models.experimental.alpamayo2_edge.tt.vision.frames import plan_groups, unpad_frames


@torch.no_grad()
def test_prompt_embeddings(device):
    """Image rows hold the tower's tokens and text rows their token embeddings, bit for bit."""
    prompt = driving_prompt()
    tt_model = TtVisionLanguageModel(
        device,
        vision_config(),
        text_config(),
        visual_state_dict(),
        projector_state_dict(),
        text_state_dict(),
        lm_head_state_dict(),
    )
    image_tokens = tt_model.encode_images(prompt)
    merge = vision_config().spatial_merge_size ** 2
    tower_tokens = torch.cat(
        [
            unpad_frames(ttnn.to_torch(t).reshape(-1, t.shape[-1]), prompt.grid_thw[g.frame_start : g.frame_end], merge)
            for t, g in zip(image_tokens, plan_groups(prompt.grid_thw))
        ]
    )
    table = text_state_dict()["embed_tokens.weight"].to(torch.bfloat16)
    expected = merge_image_tokens(table[prompt.input_ids], prompt.image_mask, tower_tokens)

    out = tt_model.prompt_embeddings(prompt, image_tokens)
    actual = ttnn.to_torch(out).reshape(-1, out.shape[-1])[: len(prompt)]
    assert torch.equal(expected, actual), f"{int((expected != actual).any(-1).sum())} of {len(prompt)} rows differ"
