# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contract of the router weight's storage dtype (QWEN38_ROUTER_WEIGHT_DTYPE)."""

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import moe
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dense_weight_name


@pytest.mark.parametrize("choice, dtype", [(None, ttnn.bfloat8_b), ("bf8", ttnn.bfloat8_b), ("BF16", ttnn.bfloat16)])
def test_router_weight_dtype_choices(monkeypatch, choice, dtype):
    if choice is None:
        monkeypatch.delenv(moe.ROUTER_DTYPE_ENV, raising=False)
    else:
        monkeypatch.setenv(moe.ROUTER_DTYPE_ENV, choice)
    assert moe.router_weight_dtype() == dtype


def test_unknown_router_weight_dtype_raises(monkeypatch, expect_error):
    monkeypatch.setenv(moe.ROUTER_DTYPE_ENV, "bf4")
    with expect_error(ValueError, moe.ROUTER_DTYPE_ENV):
        moe.router_weight_dtype()


def test_bf8_router_cache_name_differs_from_bf16():
    name = "router_replicated_dram_sharded"
    assert dense_weight_name(name, ttnn.bfloat16) == name
    assert dense_weight_name(name, ttnn.bfloat8_b) != name
