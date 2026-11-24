# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The driving prompt, checked on the host against upstream (``upstream_prompt.py``) and for its
input contract."""

import hashlib
import itertools
from dataclasses import replace

import torch

from models.experimental.alpamayo2_edge.host.prompt import (
    Observation,
    build_prompt,
    history_tokens,
    relative_time_labels,
)
from models.experimental.alpamayo2_edge.tests.common import (
    driving_observation,
    driving_prompt,
    prompt_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tests import upstream_prompt as upstream
from models.experimental.alpamayo2_edge.weights import load_tokenizer

# Upstream resizes with another torchvision release, whose bicubic rounds some pixels one uint8
# level (2 / 255 after normalization) away: a few dozen per sampled row, and on average about none.
PIXEL_ROW_SUM_TOLERANCE = 1.0
PIXEL_MEAN_TOLERANCE = 1e-4


def small_observation(**changes) -> Observation:
    """The shared observation with small frames, which the prompt upsamples to the cameras' minimum size."""
    observation = driving_observation()
    frames = torch.randint(
        0, 256, (len(observation.frames), 3, 64, 96), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    return replace(observation, frames=frames, **changes)


def test_prompt_matches_upstream():
    prompt = driving_prompt()
    runs = [(token, len(list(run))) for token, run in itertools.groupby(prompt.input_ids.tolist())]
    assert runs == upstream.INPUT_ID_RUNS
    image_starts = (prompt.image_mask & ~prompt.image_mask.roll(1)).nonzero().flatten()
    assert [tuple(prompt.position_ids[:, i].tolist()) for i in image_starts] == upstream.FRAME_START_POSITIONS
    positions = prompt.position_ids.to(torch.int32).contiguous().numpy().tobytes()
    assert hashlib.sha256(positions).hexdigest() == upstream.POSITION_IDS_SHA256
    assert prompt.rope_delta == upstream.ROPE_DELTA
    assert [tuple(grid) for grid in prompt.grid_thw.tolist()] == upstream.GRID_THW
    row_sums = prompt.pixel_values[:: upstream.PIXEL_ROW_STRIDE].sum(-1)
    assert (row_sums - torch.tensor(upstream.PIXEL_ROW_SUMS)).abs().max() <= PIXEL_ROW_SUM_TOLERANCE
    assert abs(float(prompt.pixel_values.mean()) - upstream.PIXEL_MEAN) <= PIXEL_MEAN_TOLERANCE


def test_image_tokens_follow_frames():
    """One run of image tokens per frame, sized by its patch grid, between the vision markers."""
    prompt = driving_prompt()
    start, end = load_tokenizer().convert_tokens_to_ids(["<|vision_start|>", "<|vision_end|>"])
    starts = (prompt.input_ids == start).nonzero().flatten()
    ends = (prompt.input_ids == end).nonzero().flatten()
    expected = (prompt.grid_thw.prod(-1) // vision_config().patches_per_token).tolist()
    assert [int(e - s - 1) for s, e in zip(starts, ends)] == expected
    assert all(bool(prompt.image_mask[s + 1 : e].all()) for s, e in zip(starts, ends))
    assert int(prompt.image_mask.sum()) == sum(expected)


def test_frame_order_does_not_matter():
    observation = small_observation()
    order = torch.randperm(len(observation.frames), generator=torch.Generator().manual_seed(2))
    shuffled = replace(
        observation,
        frames=observation.frames[order],
        cameras=observation.cameras[order],
        timestamps_us=observation.timestamps_us[order],
    )
    args = (vision_config(), prompt_config(), load_tokenizer())
    expected, actual = build_prompt(observation, *args), build_prompt(shuffled, *args)
    assert torch.equal(expected.input_ids, actual.input_ids)
    assert torch.equal(expected.pixel_values, actual.pixel_values)
    assert torch.equal(expected.grid_thw, actual.grid_thw)


def test_wrong_frame_counts_are_rejected(expect_error):
    observation = small_observation()
    cameras = observation.cameras.clone()
    cameras[0] = 1
    with expect_error(AssertionError, "frames per camera"):
        build_prompt(replace(observation, cameras=cameras), vision_config(), prompt_config(), load_tokenizer())


def test_time_labels_round_to_tenths_without_negative_zero():
    assert relative_time_labels(torch.tensor([-1_040_000, -40_000, 0])) == ["<t=-1.0s>", "<t=0.0s>", "<t=0.0s>"]


def test_history_tokens_bin_every_axis_and_clamp():
    config = prompt_config()
    history = torch.zeros(config.history_steps, 3)
    # One step moves 1 m ahead, 0.5 m right and 30 m up, past the z bins' 10 m bound.
    history[-1] = torch.tensor([1.0, -0.5, 30.0])
    tokens = history_tokens(history, config) - config.history_first_id
    last_bin = config.history_vocab_size - 1
    # A zero delta sits in the middle of every axis' symmetric range.
    assert tokens[:-3].tolist() == [round(last_bin / 2)] * 3 * (config.history_steps - 2)
    assert tokens[-3:].tolist() == [round(5 / 8 * last_bin), round(3.5 / 8 * last_bin), last_bin]
