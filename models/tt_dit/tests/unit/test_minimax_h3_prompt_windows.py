# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the windows the H3 token refiner's attention gets for a padded prompt."""

import pytest

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import (
    PROMPT_PAD_WINDOWS,
    PROMPT_REFINE_RUNG,
    prompt_refine_rows,
    prompt_window_bounds,
)

REF2VA_PROMPT_CAP = 61440
DEFAULT_PROMPT_CAP = 5120  # every other task's


@pytest.mark.parametrize("prompt_len", [1, 777, 30001, 57344, 57345, REF2VA_PROMPT_CAP - 1])
def test_padding_is_cut_into_a_fixed_count_of_tile_aligned_windows(prompt_len):
    bounds = prompt_window_bounds(prompt_len, REF2VA_PROMPT_CAP)
    assert bounds[:2] == [0, prompt_len] and bounds[-1] == REF2VA_PROMPT_CAP
    assert len(bounds) == PROMPT_PAD_WINDOWS + 2
    piece = -(-(REF2VA_PROMPT_CAP - prompt_len) // PROMPT_PAD_WINDOWS) + 32  # a 64th of the padding, to its tile row
    assert all(b % 32 == 0 and 0 <= b - a <= piece for a, b in zip(bounds[1:], bounds[2:]))


@pytest.mark.parametrize("prompt_len", [1, 1635, DEFAULT_PROMPT_CAP - 1])
def test_a_small_cap_keeps_the_padding_as_one_window(prompt_len):
    assert prompt_window_bounds(prompt_len, DEFAULT_PROMPT_CAP) == [0, prompt_len, DEFAULT_PROMPT_CAP]


@pytest.mark.parametrize(
    "prompt_rows, rows",
    [(1, 8192), (8192, 8192), (8193, 16384), (17000, 24576), (57345, REF2VA_PROMPT_CAP), (REF2VA_PROMPT_CAP, REF2VA_PROMPT_CAP)],
)
def test_the_refiner_runs_at_the_prompt_rounded_to_a_rung_not_at_the_cap(prompt_rows, rows):
    assert prompt_refine_rows(prompt_rows, REF2VA_PROMPT_CAP, traced=False) == rows
    assert rows % PROMPT_REFINE_RUNG == 0 or rows == REF2VA_PROMPT_CAP


@pytest.mark.parametrize("prompt_rows", [1, 1635, DEFAULT_PROMPT_CAP])
def test_a_small_cap_and_a_traced_request_keep_the_cap(prompt_rows):
    assert prompt_refine_rows(prompt_rows, DEFAULT_PROMPT_CAP, traced=False) == DEFAULT_PROMPT_CAP
    assert prompt_refine_rows(prompt_rows, REF2VA_PROMPT_CAP, traced=True) == REF2VA_PROMPT_CAP
