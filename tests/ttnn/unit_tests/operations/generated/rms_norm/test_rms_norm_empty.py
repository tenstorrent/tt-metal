# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""An input with no elements.

  * the result has the input's shape, dtype and layout and no elements;
  * it is placed as any result is: the input's buffer for `memory_config=None`, the named interleaved buffer otherwise;
  * nothing is computed: no device program is dispatched (`ttnn.generic_op` is never called);
  * malformed calls are still refused (a weight of the wrong width raises ValueError).
"""

import pytest
import torch

import ttnn
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.rms_norm import rms_norm

TILE = ttnn.TILE_LAYOUT
BUFFERS = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}


@pytest.fixture
def no_dispatch(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("rms_norm dispatched a program for an input with no elements")

    monkeypatch.setattr(ttnn, "generic_op", refuse)


@pytest.mark.parametrize("shape", [(1, 1, 0, 64), (0, 32, 128), (2, 0)], ids=["h0", "batch0", "rank2_w0"])
@pytest.mark.parametrize("source,target", [("DRAM", None), ("L1", None), ("DRAM", "L1"), ("L1", "DRAM")])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_empty_result(device, no_dispatch, shape, source, target, dtype):
    x = ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=TILE, device=device, memory_config=BUFFERS[source])
    width = shape[-1]
    weight = (
        None if width == 0 else ttnn.from_torch(torch.randn(width), dtype=ttnn.bfloat16, layout=TILE, device=device)
    )
    y = rms_norm(x, epsilon=1e-5, weight=weight, memory_config=None if target is None else BUFFERS[target])
    assert list(y.shape) == list(shape)
    assert y.dtype == dtype and y.layout == TILE
    assert memory_axes(y) == {"memory_config": target or source, "sharding": "interleaved"}
    assert ttnn.to_torch(y).numel() == 0


def test_empty_malformed_still_refused(device, no_dispatch, expect_error):
    x = ttnn.from_torch(torch.zeros((1, 1, 0, 64)), dtype=ttnn.bfloat16, layout=TILE, device=device)
    wrong = ttnn.from_torch(torch.randn(32), dtype=ttnn.bfloat16, layout=TILE, device=device)
    with expect_error(ValueError, "a tile-layout `weight` must be one row of W = 64 values"):
        rms_norm(x, weight=wrong)
