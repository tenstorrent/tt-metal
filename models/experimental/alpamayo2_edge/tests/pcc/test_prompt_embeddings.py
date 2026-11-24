# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.reference.model import merge_image_tokens
from models.experimental.alpamayo2_edge.tests.common import driving_prompt, text_config, vision_config
from models.experimental.alpamayo2_edge.tests.text_common import text_state_dict
from models.experimental.alpamayo2_edge.tt.model import TtVisionLanguageModel


@torch.no_grad()
def test_prompt_embeddings(device):
    """Image rows hold the tower's tokens and text rows their token embeddings, bit for bit."""
    prompt = driving_prompt()
    with TtVisionLanguageModel.from_checkpoint(device, vision_config(), text_config()) as tt_model:
        inputs = tt_model.prepare_prefill(prompt)
        image_tokens = tt_model.encode_images(inputs)
        tower_tokens = tt_model.vision.tokens_to_torch(image_tokens, prompt.grid_thw)
        for t in image_tokens:
            ttnn.deallocate(t)
        # Runs the tower again; it is deterministic, so its tokens are the ones above.
        out = tt_model.prompt_embeddings(inputs)
        inputs.deallocate()

    table = text_state_dict()["embed_tokens.weight"].to(torch.bfloat16)
    expected = merge_image_tokens(table[prompt.input_ids], prompt.image_mask, tower_tokens)
    actual = ttnn.to_torch(out).reshape(-1, out.shape[-1])[: len(prompt)]
    assert torch.equal(expected, actual), f"{int((expected != actual).any(-1).sum())} of {len(prompt)} rows differ"
