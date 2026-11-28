# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the windows the H3 token refiner's attention gets for a padded prompt."""

import pytest

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import PROMPT_PAD_WINDOWS, prompt_window_bounds

REF2VA_PROMPT_CAP = 61440
DEFAULT_PROMPT_CAP = 5120  # every other task's


@pytest.mark.parametrize("prompt_len", [1, 777, 30001, 57344])
def test_padding_is_cut_into_a_fixed_count_of_tile_aligned_windows(prompt_len):
    bounds = prompt_window_bounds(prompt_len, REF2VA_PROMPT_CAP)
    assert bounds[:2] == [0, prompt_len] and bounds[-1] == REF2VA_PROMPT_CAP
    assert len(bounds) == PROMPT_PAD_WINDOWS + 2
    assert all(b % 32 == 0 and b - a >= 32 for a, b in zip(bounds[1:], bounds[2:]))


@pytest.mark.parametrize("prompt_len", [57345, REF2VA_PROMPT_CAP - 1])
def test_a_short_padding_is_one_window_and_keeps_the_count(prompt_len):
    assert prompt_window_bounds(prompt_len, REF2VA_PROMPT_CAP) == [
        0,
        prompt_len,
        *[REF2VA_PROMPT_CAP] * PROMPT_PAD_WINDOWS,
    ]


@pytest.mark.parametrize("prompt_len", [1, 1635, DEFAULT_PROMPT_CAP - 1])
def test_a_small_cap_keeps_the_padding_as_one_window(prompt_len):
    assert prompt_window_bounds(prompt_len, DEFAULT_PROMPT_CAP) == [0, prompt_len, DEFAULT_PROMPT_CAP]
