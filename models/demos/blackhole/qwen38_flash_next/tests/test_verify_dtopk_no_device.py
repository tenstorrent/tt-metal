# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The distributed verify top-k's width rule without a device."""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module


def test_on_for_a_supported_context() -> None:
    assert qsa_module._verify_dtopk_width(65536, 8) == 8192


@pytest.mark.parametrize("blocks, width", [(8192, 1024), (16384, 2048), (32768, 4096), (65536, 8192)])
def test_width_is_the_per_device_slice(blocks: int, width: int) -> None:
    assert qsa_module._verify_dtopk_width(blocks, 8) == width


@pytest.mark.parametrize(
    "blocks, tp",
    [
        (65536 + 32, 8),  # not divisible by tp * tile
        (2048, 8),  # slice 256 < k
        (24576, 8),  # slice 3072 is not a power of two
        (262144, 8),  # slice 32768 > TOPK_CLASSIC_MAX_WIDTH
        (0, 8),
    ],
)
def test_width_zero_when_not_applicable(blocks: int, tp: int) -> None:
    assert qsa_module._verify_dtopk_width(blocks, tp) == 0


def test_slice_equal_to_k_applies() -> None:
    assert qsa_module._verify_dtopk_width(4096, 8) == 512


def test_candidates_must_fit_one_body() -> None:
    assert qsa_module._verify_dtopk_width(65536 * 4, 64) == 0  # 64 * 512 > 16384 candidates
