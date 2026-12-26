# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contract of the GR matmul weights' storage dtype (QWEN38_GR_WEIGHT_DTYPE) and the fused CBs that follow it."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import gr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

DEFAULT = ttnn.bfloat8_b if TP_SIZE == 4 else ttnn.bfloat16


@pytest.mark.parametrize(
    "choice, down, up",
    [
        (None, DEFAULT, DEFAULT),
        ("bf16", ttnn.bfloat16, ttnn.bfloat16),
        ("bf8", ttnn.bfloat8_b, ttnn.bfloat8_b),
        ("bf8-down", ttnn.bfloat8_b, ttnn.bfloat16),
        ("bf8-up", ttnn.bfloat16, ttnn.bfloat8_b),
    ],
)
def test_weight_dtype_choices(monkeypatch, choice, down, up):
    if choice is None:
        monkeypatch.delenv("QWEN38_GR_WEIGHT_DTYPE", raising=False)
    else:
        monkeypatch.setenv("QWEN38_GR_WEIGHT_DTYPE", choice)
    assert gr.weight_dtype("down_inject") == down and gr.weight_dtype("up") == up
    assert gr.weight_dtype("norm_scale") == ttnn.float32


def test_unknown_weight_dtype_raises(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN38_GR_WEIGHT_DTYPE", "bf4")
    with expect_error(ValueError, "QWEN38_GR_WEIGHT_DTYPE"):
        gr.weight_dtype("up")


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_weight_cb_follows_the_tensor(monkeypatch, expect_error, dtype):
    monkeypatch.setattr(
        fp, "cb_descriptor", lambda index, d, page, pages, cores: SimpleNamespace(index=index, dtype=d, page=page)
    )
    weight = SimpleNamespace(dtype=dtype, shape=(1, 1, 384, 2560), layout=ttnn.TILE_LAYOUT)
    cb = gr_read._weight_cb(9, weight, 48, None)
    assert (cb.index, cb.dtype, cb.page) == (9, dtype, fp.TILE_BYTES[dtype])
    gr_read._expect_weight(weight, (1, 1, 384, 2560), "GR up")
    with expect_error(ValueError, "GR up"):
        gr_read._expect_weight(
            SimpleNamespace(dtype=ttnn.float32, shape=weight.shape, layout=ttnn.TILE_LAYOUT), weight.shape, "GR up"
        )
