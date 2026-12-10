# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""fold against the same fold computed in torch, on the calls ResNet-50 makes and on small ones, the special
values it must move unchanged, and the calls the op refuses."""

import math

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.fold import fold

# Where a call's input is and where its result goes.
DRAM = "DRAM"  # interleaved in DRAM
L1_HEIGHT = "L1/height"  # height-sharded in L1, the rows dealt evenly to the largest number of cores that divides them
EVERY_CORE = "L1/height/every_core"  # height-sharded in L1 as ResNet-50 sizes its result: ceil(rows / cores) a core

# (shape, stride_h, stride_w, padding, channels first, where the input is, where the result goes)
MODEL_CALLS = {
    # ResNet-50's stem at batch 16 as the model calls it: the image channels first and height-sharded in L1, a border
    # of 3 and one padded channel (the padding a list), the result [16, 115, 115, 16] on every core.
    "resnet50_stem_nchw_l1": ((16, 3, 224, 224), 2, 2, [3, 3, 3, 3, 0, 1], True, L1_HEIGHT, EVERY_CORE),
    # The same fold as the model's port to Quasar calls it: the image channels last, its channels padded to 8 on the
    # host, interleaved in DRAM, the result [16, 115, 115, 32] in DRAM.
    "resnet50_stem_nhwc_dram": ((16, 224, 224, 8), 2, 2, [3, 3, 3, 3], False, DRAM, DRAM),
}

SMALL_CALLS = {
    "stem_small": ((2, 3, 32, 32), 2, 2, [3, 3, 3, 3, 0, 1], True, L1_HEIGHT, L1_HEIGHT),  # [2, 19, 19, 16]
    "stem_uneven_shards": ((2, 3, 32, 32), 2, 2, [3, 3, 3, 3, 0, 1], True, L1_HEIGHT, EVERY_CORE),  # last shard short
    "stem_smallest": ((1, 3, 8, 8), 2, 2, (3, 3, 3, 3, 0, 1), True, L1_HEIGHT, L1_HEIGHT),  # [1, 7, 7, 16]
    "two_values": ((1, 1, 8, 8), 2, 4, (1, 2), True, L1_HEIGHT, L1_HEIGHT),  # one channel, strides differ: [1, 5, 3, 8]
    "stride_w_1": ((1, 8, 6, 8), 3, 1, (0, 0), True, L1_HEIGHT, L1_HEIGHT),  # no padding: [1, 2, 8, 24]
    "channels_only": ((1, 5, 16, 16), 4, 4, (0, 0, 0, 0, 0, 3), True, L1_HEIGHT, L1_HEIGHT),  # [1, 4, 4, 128]
    "nchw_into_dram": ((1, 3, 16, 24), 2, 2, (1, 1, 2, 2, 0, 1), True, L1_HEIGHT, DRAM),  # [1, 9, 14, 16]
    "port_small": ((2, 32, 32, 8), 2, 2, (3, 3, 3, 3), False, DRAM, DRAM),  # [2, 19, 19, 32]
    "nhwc_strides_differ": ((2, 8, 12, 16), 2, 3, (1, 0), False, DRAM, DRAM),  # rows padded: [2, 5, 4, 96]
    "nhwc_into_shards": ((2, 8, 8, 16), 2, 2, (1, 1), False, DRAM, L1_HEIGHT),  # [2, 5, 5, 64]
}


def _six(padding):
    """`padding` in its two-, four- or six-value form as (top, bottom, left, right, c_front, c_back)."""
    p = tuple(padding)
    return (p[0], p[0], p[1], p[1], 0, 0) if len(p) == 2 else p + (0, 0) if len(p) == 4 else p


def _reference(x, stride_h, stride_w, nchw, padding):
    """fold in torch, in float64 (the values are only moved, so each is exact): the images brought to channels last,
    zero-padded, cut into blocks of stride_h x stride_w positions, and each block laid out along the channels: block
    row, then block column, then channel."""
    images = x.double().permute(0, 2, 3, 1) if nchw else x.double()
    top, bottom, left, right, front, back = _six(padding)
    padded = torch.nn.functional.pad(images, (front, back, left, right, top, bottom))
    n, h, w, c = padded.shape
    blocks = padded.reshape(n, h // stride_h, stride_h, w // stride_w, stride_w, c).permute(0, 1, 3, 2, 4, 5)
    return blocks.reshape(n, h // stride_h, w // stride_w, stride_h * stride_w * c)


def _config(where, shape, device):
    """The memory config of a row-major tensor of `shape` placed `where`."""
    if where == DRAM:
        return ttnn.DRAM_MEMORY_CONFIG
    grid = device.compute_with_storage_grid_size()
    rows, width = math.prod(shape[:-1]), shape[-1]
    if where == EVERY_CORE:
        height = -(-rows // (grid.x * grid.y))
        cores = -(-rows // height)
    else:
        cores = next(n for n in range(min(grid.x * grid.y, rows), 0, -1) if rows % n == 0)
        height = rows // cores
    return ttnn.create_sharded_memory_config(
        shape=(1, 1, height, width),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _tensor(x, device, where=DRAM, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        x, dtype=dtype, layout=layout, device=device, memory_config=_config(where, tuple(x.shape), device)
    )


def _random(shape, seed=42):
    """A random tensor as torch holds it after rounding to bfloat16."""
    torch.manual_seed(seed)
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)


def _check(out, expected, config, input_tensor):
    assert tuple(out.shape) == tuple(expected.shape)
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config() == config  # the result is where the call said, shard shape and cores included
    # The elements are only moved: every one is exact, and every padded one is 0.
    got = ttnn.to_torch(out).double().reshape(expected.shape)
    assert torch.equal(got, expected), f"{(got != expected).sum().item()} of {expected.numel()} elements differ"
    assert input_tensor.is_allocated()  # the caller frees the input


@pytest.mark.parametrize("call", [*MODEL_CALLS.values(), *SMALL_CALLS.values()], ids=[*MODEL_CALLS, *SMALL_CALLS])
def test_fold_matches_torch(device, call):
    shape, stride_h, stride_w, padding, nchw, source, to = call
    x = _random(shape)
    expected = _reference(x, stride_h, stride_w, nchw, padding)
    t = _tensor(x, device, source)
    config = _config(to, tuple(expected.shape), device)

    out = fold(t, stride_h, stride_w, nchw, padding, config, False)

    _check(out, expected, config, t)


def test_fold_default_arguments(device):
    """`padding` and `collapse_output` left to their defaults: nothing is padded, the result is [N, H', W', C']."""
    x = _random((2, 2, 8, 16))
    expected = _reference(x, 2, 2, True, (0, 0))  # [2, 4, 8, 8]
    t = _tensor(x, device, L1_HEIGHT)
    config = _config(L1_HEIGHT, tuple(expected.shape), device)

    out = fold(t, 2, 2, use_transpose_as_fold=True, override_memory_config=config)

    _check(out, expected, config, t)


# ---------------------------------------------------------------------------
# Special values: an element is moved, never computed with
# ---------------------------------------------------------------------------

SPECIALS_KEPT = [0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x8001, 0x807F, 0x8040]  # -0, +Inf, -Inf, qNaN, negative denormals
SPECIALS_LOST = [0x0001, 0x007F, 0x0040, 0xFFC1]  # positive denormals; a NaN with a payload bit


def _moved_wrongly(device, patterns):
    """fold of a small padded batch that holds the bfloat16 bit `patterns` among random values, compared bit for bit
    with the fold of the raw 16-bit patterns in torch (exact in float64, so a NaN's payload survives the reference
    too): [(expected, got)] of the elements that differ."""
    bits = _random((1, 3, 8, 8), seed=0).view(torch.int16).clone()
    flat = bits.view(-1)
    for k, v in enumerate(patterns):
        flat[k * 17] = torch.tensor(v, dtype=torch.int32).to(torch.int16)
    padding = (3, 3, 3, 3, 0, 1)
    expected = _reference(bits, 2, 2, True, padding).to(torch.int16)
    t = _tensor(bits.view(torch.bfloat16), device, L1_HEIGHT)
    out = fold(t, 2, 2, True, padding, _config(L1_HEIGHT, tuple(expected.shape), device))
    got = ttnn.to_torch(out).to(torch.bfloat16).contiguous().view(torch.int16).reshape(expected.shape)
    bad = (got != expected).nonzero()
    return [(hex(int(expected[tuple(i)]) & 0xFFFF), hex(int(got[tuple(i)]) & 0xFFFF)) for i in bad.tolist()]


def test_fold_moves_special_values_unchanged(device):
    assert _moved_wrongly(device, SPECIALS_KEPT) == []


@pytest.mark.xfail(
    strict=True,
    reason="on the simulator a positive bfloat16 denormal reads as zero through the datacopies (the zero-flag "
    "detection of the source registers) and a NaN's payload bit is dropped",
)
def test_fold_moves_positive_denormals_and_nan_payload(device):
    assert _moved_wrongly(device, SPECIALS_LOST) == []


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_fold_refuses_malformed_calls(device, expect_error):
    x = _random((1, 2, 8, 16))
    t = _tensor(x, device)
    with expect_error(ValueError, "stride_h must be an int of 1 or more"):
        fold(t, 0, 2, True, (0, 0), ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(ValueError, "is not a whole number of"):  # 8 rows in blocks of 3: a block would be cut
        fold(t, 3, 2, True, (0, 0), ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(ValueError, "the input must be of rank 4"):
        fold(_tensor(_random((2, 8, 16)), device), 2, 2, True, (0, 0), ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(ValueError, "padding must be 2, 4 or 6 ints"):
        fold(t, 2, 2, True, (1, 1, 1), ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(ValueError, "a padding is an int of 0 or more"):
        fold(t, 2, 2, True, (-1, -1), ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(ValueError, "collapse_output=True with use_transpose_as_fold=True"):
        fold(t, 2, 2, True, (0, 0), ttnn.DRAM_MEMORY_CONFIG, True)
    with expect_error(ValueError, "the input tensor is not on a device"):
        fold(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), 2, 2, True, (0, 0))
    with expect_error(TypeError, "override_memory_config must be a ttnn.MemoryConfig or None"):
        fold(t, 2, 2, True, (0, 0), "L1")


def test_fold_refuses_a_config_that_cannot_hold_the_result(device, expect_error):
    """A height-sharded `override_memory_config` whose shards have fewer rows in all than the result, or are not C'
    elements wide. The result of this call is [1, 4, 8, 8]: 32 rows of 8 elements."""
    t = _tensor(_random((1, 2, 8, 16)), device)
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})

    def shards(rows, width):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core, [rows, width], ttnn.ShardOrientation.ROW_MAJOR),
        )

    with expect_error(ValueError, "cannot hold the result's 32 rows"):
        fold(t, 2, 2, True, (0, 0), shards(16, 8))
    with expect_error(ValueError, "shards are 16 elements wide"):
        fold(t, 2, 2, True, (0, 0), shards(32, 16))


# (the property refused, the input, the arguments after the strides): each call differs from a supported one, a
# channels-last [1, 16, 16, 8] folded 2 x 2 from DRAM into DRAM, in that property only.
UNSUPPORTED_CALLS = [
    ("dtype=", {"dtype": ttnn.float32}, (False, (0, 0), ttnn.DRAM_MEMORY_CONFIG)),
    ("layout=", {"layout": ttnn.TILE_LAYOUT}, (False, (0, 0), ttnn.DRAM_MEMORY_CONFIG)),
    ("pad='asymmetric'", {}, (False, (1, 3, 0, 0), ttnn.DRAM_MEMORY_CONFIG)),
    ("output_memory=None", {}, (False, (0, 0), None)),
    ("output_memory='L1'", {}, (False, (0, 0), ttnn.L1_MEMORY_CONFIG)),
    ("form='collapsed'", {}, (False, (0, 0), ttnn.DRAM_MEMORY_CONFIG, True)),
]


@pytest.mark.parametrize(
    "refused, tensor, arguments", UNSUPPORTED_CALLS, ids=[c[0].rstrip("=") for c in UNSUPPORTED_CALLS]
)
def test_fold_refuses_unsupported_calls(device, expect_error, refused, tensor, arguments):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    x = torch.randn((1, 16, 16, 8), dtype=torch.float32)
    t = _tensor(x, device, **tensor)
    with expect_error(UnsupportedAxisValue, f"fold: {refused}"):
        fold(t, 2, 2, *arguments)
