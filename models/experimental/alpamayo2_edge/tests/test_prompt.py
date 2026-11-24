# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The driving prompt's layout, checked on the host."""

import torch

from models.experimental.alpamayo2_edge.reference.preprocessing import MERGE_SIZE
from models.experimental.alpamayo2_edge.tests.common import HISTORY_STEP_S, SPEED_MPS
from models.experimental.alpamayo2_edge.tests.text_common import driving_prompt, prompt_config
from models.experimental.alpamayo2_edge.weights import load_tokenizer


def test_image_tokens_follow_frames():
    """One run of image tokens per frame, sized by its patch grid, between the vision markers."""
    prompt = driving_prompt()
    tokenizer = load_tokenizer()
    start, end = tokenizer.convert_tokens_to_ids(["<|vision_start|>", "<|vision_end|>"])
    starts = (prompt.input_ids == start).nonzero().flatten()
    ends = (prompt.input_ids == end).nonzero().flatten()
    expected = (prompt.grid_thw.prod(-1) // MERGE_SIZE**2).tolist()
    assert [int(e - s - 1) for s, e in zip(starts, ends)] == expected
    assert all(bool(prompt.image_mask[s + 1 : e].all()) for s, e in zip(starts, ends))
    assert int(prompt.image_mask.sum()) == sum(expected)


def test_text_lists_cameras_times_and_navigation():
    prompt = driving_prompt()
    text = load_tokenizer().decode(prompt.input_ids[~prompt.image_mask])
    assert "<|im_start|>user\nFront left camera: <t=-1.0s><|vision_start|><|vision_end|><t=-0.1s>" in text
    assert "Front camera: <t=-2.0s>" in text
    assert "Navigation input is: Continue straight." in text
    assert text.endswith("<|im_start|>assistant\n<think></think>")


def test_history_tokens_encode_the_ego_motion():
    """Every step moves the ego car by the same distance straight ahead."""
    config = prompt_config()
    prompt = driving_prompt()
    history = prompt.input_ids[
        (prompt.input_ids >= config.history_id0) & (prompt.input_ids < config.history_id0 + config.history_vocab_size)
    ]
    assert len(history) == config.tokens_per_history_traj
    low, high = torch.tensor(config.history_xyz_min), torch.tensor(config.history_xyz_max)
    deltas = (history - config.history_id0).reshape(-1, 3) / (config.history_vocab_size - 1) * (high - low) + low
    bin_width = (high - low) / (config.history_vocab_size - 1)
    expected = torch.tensor([SPEED_MPS * HISTORY_STEP_S, 0.0, 0.0])
    assert ((deltas - expected).abs() <= bin_width / 2).all()


def test_positions():
    """Text advances every M-RoPE axis by one; decoding continues after the last position."""
    prompt = driving_prompt()
    positions = prompt.position_ids
    text = ~prompt.image_mask
    assert (positions[0] == positions[1])[text].all() and (positions[0] == positions[2])[text].all()
    assert int(positions.max()) + 1 == len(prompt) + prompt.rope_delta
