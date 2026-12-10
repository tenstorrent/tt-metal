# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""argmax against torch.argmax on the calls Qwen3-VL makes, and the calls the op refuses."""

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.argmax import argmax

# Qwen3-VL searches its logits along the last dimension: bfloat16, row-major, interleaved in DRAM.
MODEL_SHAPES = [
    (1, 1, 32, 151936),  # greedy decode: the largest logit of the 151,936-wide vocabulary for each of 32 users
    (1, 1, 2, 151936),  # two rows of the full vocabulary width
    (1, 1, 32, 4096),  # 32 rows, one per user, at a narrower width
]

# One small shape for each alignment of the last two dimensions to the 32 x 32 tile.
SMALL_SHAPES = [
    (1, 1, 32, 64),  # both aligned
    (1, 1, 32, 50),  # width not aligned
    (1, 1, 17, 64),  # height not aligned
]


def _tensor(shape, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=None, seed=42):
    """A random tensor as torch holds it after rounding to bfloat16, and the same tensor on the device."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    return x, ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


@pytest.mark.parametrize("shape", MODEL_SHAPES + SMALL_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_argmax_matches_torch(device, shape):
    x, t = _tensor(shape, device)

    out = argmax(t, dim=-1, keepdim=False, sub_core_grids=None, output_tensor=None)

    assert tuple(out.shape) == shape[:-1]
    assert out.dtype == ttnn.uint32
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    # An index is exact or wrong; among equal maxima torch returns the first, and so does the op.
    expected = torch.argmax(x.double(), dim=-1)
    got = ttnn.to_torch(out).to(torch.int64).reshape(expected.shape)
    assert torch.equal(got, expected), f"{(got != expected).sum().item()} of {expected.numel()} indices differ"


def test_argmax_refuses_malformed_calls(device, expect_error):
    _, t = _tensor((1, 1, 32, 64), device)
    with expect_error(IndexError, "dim=4 is out of range"):
        argmax(t, dim=4)
    with expect_error(TypeError, "dim must be an int or None"):
        argmax(t, dim=-1.0)
    with expect_error(ValueError, "output_tensor must be None"):
        argmax(t, dim=-1, output_tensor=t)


# (the property refused, the input, the arguments): each call differs from a supported one in that property only.
UNSUPPORTED_CALLS = [
    ("dtype=", {"shape": (1, 1, 32, 64), "dtype": ttnn.float32}, {"dim": -1}),
    ("layout=", {"shape": (1, 1, 32, 64), "layout": ttnn.TILE_LAYOUT}, {"dim": -1}),
    ("memory_config='L1'", {"shape": (1, 1, 32, 64), "memory_config": ttnn.L1_MEMORY_CONFIG}, {"dim": -1}),
    ("dim=None", {"shape": (1, 1, 32, 64)}, {}),
    ("dim=-2", {"shape": (1, 1, 32, 64)}, {"dim": 2}),
    ("keepdim=True", {"shape": (1, 1, 32, 64)}, {"dim": -1, "keepdim": True}),
    ("rank=3", {"shape": (1, 32, 64)}, {"dim": -1}),
]


@pytest.mark.parametrize(
    "refused, tensor, arguments", UNSUPPORTED_CALLS, ids=[c[0].rstrip("=") for c in UNSUPPORTED_CALLS]
)
def test_argmax_refuses_unsupported_calls(device, expect_error, refused, tensor, arguments):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    _, t = _tensor(device=device, **tensor)
    with expect_error(UnsupportedAxisValue, f"argmax: {refused}"):
        argmax(t, **arguments)
