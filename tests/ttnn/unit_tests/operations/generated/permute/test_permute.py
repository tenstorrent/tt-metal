# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""permute against torch.permute on the calls YOLOv8 makes, and the calls the op refuses."""

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.permute import permute

TILE, ROW_MAJOR = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

# (shape, dims, layout, memory config) of a bfloat16 input.
MODEL_CALLS = [
    # YOLOv8l on a 640-pixel image.
    ((1, 16, 640, 640), (0, 2, 3, 1), ROW_MAJOR, DRAM),  # the stem's NCHW to NHWC, the input padded to 16 channels
    ((1, 4, 16, 8400), (0, 1, 3, 2), TILE, L1),  # the DFL transpose on 8,400 anchors
    ((1, 4, 8400, 1), (0, 3, 1, 2), TILE, L1),  # the DFL's NHWC to NCHW after its convolution
    ((1, 8400, 144), (0, 2, 1), TILE, L1),  # the detection head's anchors and channels swapped
    # The same permutes as YOLOv8's op tests make them: row-major in DRAM, and on 400 anchors in tile layout in L1.
    ((1, 16, 20, 20), (0, 2, 3, 1), ROW_MAJOR, DRAM),
    ((1, 4, 16, 8400), (0, 1, 3, 2), ROW_MAJOR, DRAM),
    ((1, 4, 16, 400), (0, 1, 3, 2), ROW_MAJOR, DRAM),
    ((1, 4, 8400, 1), (0, 3, 1, 2), ROW_MAJOR, DRAM),
    ((1, 4, 16, 400), (0, 1, 3, 2), TILE, L1),
    ((1, 4, 400, 1), (0, 3, 1, 2), TILE, L1),
    ((1, 400, 144), (0, 2, 1), TILE, L1),
]

# Larger tensors with H and W swapped, in each layout, in DRAM.
LARGER_CALLS = [
    ((2, 4, 128, 512), (0, 1, 3, 2), ROW_MAJOR, DRAM),
    ((2, 512, 1024), (0, 2, 1), TILE, DRAM),
]


def _call_id(call):
    shape, dims, layout, memory = call
    return "-".join(
        [
            "x".join(map(str, shape)),
            "dims" + ".".join(map(str, dims)),
            "tile" if layout == TILE else "row_major",
            "L1" if memory is L1 else "DRAM",
        ]
    )


def _tensor(shape, device, layout=ROW_MAJOR, memory_config=DRAM, dtype=ttnn.bfloat16, seed=42):
    """A random tensor as torch holds it after rounding to bfloat16, and the same tensor on the device."""
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    return x, ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


@pytest.mark.parametrize(
    "shape, dims, layout, memory", MODEL_CALLS + LARGER_CALLS, ids=[_call_id(c) for c in MODEL_CALLS + LARGER_CALLS]
)
def test_permute_matches_torch(device, shape, dims, layout, memory):
    x, t = _tensor(shape, device, layout, memory)

    out = permute(t, dims)

    expected = torch.permute(x, dims)
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16
    assert out.layout == layout
    # The output is allocated where the input is, interleaved.
    assert out.memory_config().buffer_type == memory.buffer_type
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    # The op only moves elements, so the result is exact.
    got = ttnn.to_torch(out)
    assert torch.equal(got, expected), f"{(got != expected).sum().item()} of {expected.numel()} elements differ"


def test_permute_reads_dims_as_torch_does(device):
    """`dims` is a list or a tuple, and a negative entry counts from the last dimension."""
    x, t = _tensor((2, 3, 20, 50), device)
    expected = torch.permute(x, (0, 1, 3, 2))
    for dims in ([0, 1, 3, 2], (0, 1, 3, 2), [0, 1, -1, -2], (-4, -3, -1, -2)):
        assert torch.equal(ttnn.to_torch(permute(t, dims)), expected), dims


def test_permute_refuses_malformed_calls(device, expect_error):
    x, t = _tensor((1, 1, 32, 64), device)
    with expect_error(ValueError, "has 3 entries; the tensor has rank 4"):
        permute(t, (0, 2, 1))
    with expect_error(ValueError, "names a dimension twice"):
        permute(t, (0, 1, 3, -1))
    with expect_error(IndexError, "dims entry 4 outside"):
        permute(t, (0, 1, 2, 4))
    with expect_error(TypeError, "input_tensor must be a ttnn.Tensor"):
        permute(x, (0, 1, 3, 2))


def _height_sharded(device):
    """A (1, 1, 64, 64) tile tensor in L1, height-sharded over two cores."""
    memory_config = ttnn.create_sharded_memory_config(
        shape=(32, 64),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    return _tensor((1, 1, 64, 64), device, TILE, memory_config)[1]


# (the property refused, how the input is made, dims): each call differs from a supported one in that property only.
UNSUPPORTED_CALLS = [
    ("dtype=", lambda device: _tensor((1, 1, 32, 64), device, dtype=ttnn.float32)[1], (0, 1, 3, 2)),
    ("rank=2", lambda device: _tensor((32, 64), device)[1], (1, 0)),
    ("rank=5", lambda device: _tensor((1, 1, 2, 32, 64), device)[1], (0, 1, 2, 4, 3)),
    ("sharding='height'", _height_sharded, (0, 1, 3, 2)),
]


@pytest.mark.parametrize("refused, make_input, dims", UNSUPPORTED_CALLS, ids=["dtype", "rank2", "rank5", "sharded"])
def test_permute_refuses_unsupported_calls(device, expect_error, refused, make_input, dims):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    t = make_input(device)
    with expect_error(UnsupportedAxisValue, f"permute: {refused}"):
        permute(t, dims)
