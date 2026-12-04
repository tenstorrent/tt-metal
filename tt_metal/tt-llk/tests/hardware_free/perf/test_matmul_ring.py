# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests of the matmul L1 ring sizing and the LOOP_FACTOR template/runtime dual."""

import pytest
from helpers.matmul_sweep import matmul_ring_tile_counts
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    MATMUL_RING_TILES,
    RuntimeParameter,
    TemplateParameter,
)

TILE = 2048
START = 0x21000


def counts(rt, ct, kt, res, block, end):
    return matmul_ring_tile_counts(rt, ct, kt, res, block, TILE, TILE, TILE, START, end)


def test_ring_is_the_real_matrix_when_it_fits():
    assert counts(2, 3, 4, 12, 6, START + 100 * TILE) == (8, 12, 12)


def test_ring_shrinks_to_the_l1_budget_and_keeps_one_block():
    end = START + 200 * TILE
    a, b, res = counts(1, 16, 32, 16, 16, end)
    assert (a, b, res) != (32, 512, 16)
    assert a >= 1 and b >= 16 and res >= 16
    assert (a + b + res) * TILE <= end - START
    assert b < 512


def test_ring_raises_when_one_block_does_not_fit():
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError
    ):
        counts(8, 8, 32, 64, 64, START + 10 * TILE)


def test_loop_factor_is_a_template_and_a_runtime_parameter():
    param = LOOP_FACTOR(7)
    assert isinstance(param, TemplateParameter)
    assert isinstance(param, RuntimeParameter)
    assert param.convert_to_cpp() == "constexpr std::uint32_t LOOP_FACTOR = 7;"
    assert param.convert_to_struct_fields() == ("std::uint32_t LOOP_FACTOR;", "I")


def test_matmul_ring_tiles_struct_layout():
    fields, fmt = MATMUL_RING_TILES(1, 2, 3).convert_to_struct_fields()
    assert fmt == "III"
    assert fields.count("std::uint32_t") == 3
