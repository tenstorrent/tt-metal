# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic example inputs for the pi0.7 minimal variant (4 cameras, fixed-length prompt)."""
import torch

from models.experimental.pi0_7.reference.torch_pi07 import Pi07Config

PROMPT = "Task: pick up the red cup and put it on the plate. Subtask: reach for the cup. Speed: 5. Quality: 5. Mistake: no. Control Mode: joint.\n"
MAX_TEXT_TOKENS = 63  # 4*256 image + 63 text + 1 state = 1088 = 34 tiles


def example_inputs(cfg: Pi07Config, tokenizer_path, num_cams=4, batch=1, seed=0):
    from transformers import AutoTokenizer

    g = torch.Generator().manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    ids = tok(PROMPT, return_tensors="pt").input_ids[0][:MAX_TEXT_TOKENS]
    tokens = torch.zeros(batch, MAX_TEXT_TOKENS, dtype=torch.long)
    mask = torch.zeros(batch, MAX_TEXT_TOKENS, dtype=torch.bool)
    tokens[:, : len(ids)], mask[:, : len(ids)] = ids, True
    images = torch.rand(batch, num_cams, 3, cfg.image_size, cfg.image_size, generator=g) * 2 - 1
    state = torch.randn(batch, cfg.state_dim, generator=g)
    noise = torch.randn(batch, cfg.action_horizon, cfg.action_dim, generator=g)
    return images, tokens, mask, state, noise
