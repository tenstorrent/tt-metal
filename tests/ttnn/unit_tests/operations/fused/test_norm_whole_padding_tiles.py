# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Softmax and normalization ops on TILE tensors whose padded shape has whole tiles past the tile-rounded
logical shape (https://github.com/tenstorrent/tt-metal/issues/65486). tilize_with_val_padding makes one
when asked for a larger padded shape. Each op must give bit-identical results to the same op on a
tensor made from the same logical values with the default padding.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal

pytestmark = pytest.mark.use_module_device

# (logical shape, padded shape): extra tile columns, extra tile rows, both with a partial last
# tile, padding in every tile dim of a rank-4 batch, rank 3, padding in an outer dim, and rank 5.
_SHAPES = [
    ([1, 1, 64, 96], [1, 1, 64, 128]),
    ([1, 1, 64, 96], [1, 1, 128, 96]),
    ([1, 1, 50, 70], [1, 1, 96, 128]),
    ([2, 3, 64, 64], [2, 3, 96, 96]),
    ([3, 40, 72], [3, 64, 128]),
    ([1, 2, 64, 64], [2, 2, 64, 64]),
    ([2, 2, 1, 64, 96], [2, 2, 1, 64, 128]),
]

_PAD_VALUE = 7.0


def _padded(device, torch_tensor, padded_shape):
    row_major = ttnn.from_torch(torch_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(padded.padded_shape) == padded_shape
    return padded


_OPS = {
    "softmax_w": lambda t: ttnn.softmax(t, dim=-1),
    "softmax_h": lambda t: ttnn.softmax(t, dim=-2),
    "scale_mask_softmax": lambda t: ttnn.scale_mask_softmax(t),
    "layer_norm": lambda t: ttnn.layer_norm(t),
    "rms_norm": lambda t: ttnn.rms_norm(t),
}


@pytest.mark.parametrize("op", list(_OPS))
@pytest.mark.parametrize("logical_shape, padded_shape", _SHAPES, ids=[str(p) for _, p in _SHAPES])
def test_whole_padding_tiles(device, op, logical_shape, padded_shape):
    if op == "scale_mask_softmax" and len(logical_shape) > 4:
        pytest.skip("scale_mask_softmax supports up to rank 4")
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(_OPS[op](plain))
    result = ttnn.to_torch(_OPS[op](_padded(device, torch_input, padded_shape)))
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_residual_and_weight_with_whole_padding_tiles(device, norm):
    torch.manual_seed(0)
    logical_shape, padded_shape = [1, 1, 64, 96], [1, 1, 128, 128]
    torch_input = torch.randn(logical_shape).bfloat16()
    torch_residual = torch.randn(logical_shape).bfloat16()
    torch_weight = torch.randn([1, 1, 1, 96]).bfloat16()

    def run(make):
        return ttnn.to_torch(
            norm(
                make(torch_input, padded_shape),
                residual_input_tensor=make(torch_residual, padded_shape),
                weight=make(torch_weight, [1, 1, 64, 128]),
            )
        )

    expected = run(lambda t, _: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device))
    result = run(lambda t, shape: _padded(device, t, shape))
    assert_equal(expected, result)


def test_scale_mask_softmax_mask_with_whole_padding_tiles(device):
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 64, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 96]) < 0.3, -1e4, 0.0).bfloat16()

    def run(make):
        return ttnn.to_torch(
            ttnn.scale_mask_softmax(
                make(torch_input, [2, 1, 128, 128]), scale=0.5, mask=make(torch_mask, [2, 1, 32, 128])
            )
        )

    expected = run(lambda t, _: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device))
    result = run(lambda t, shape: _padded(device, t, shape))
    assert_equal(expected, result)


def test_scale_mask_softmax_mask_over_the_padded_width(device):
    """A mask as wide as the input's padded width keeps applying to the input's columns once the input is rebuilt."""
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 64, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 128]) < 0.3, -1e4, 0.0).bfloat16()

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=tile(torch_mask[..., :96])))
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(_padded(device, torch_input, [2, 1, 64, 128]), scale=0.5, mask=tile(torch_mask))
    )
    assert_equal(expected, result)


def test_scale_mask_softmax_mask_padding_masks_input_columns(device):
    """On an input already on the default grid, a mask whose -inf padding covers real input columns is left as is."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([1, 1, 1, 64]) < 0.3, -1e4, 0.0).bfloat16()
    mask_rm = ttnn.from_torch(torch_mask, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded_mask = ttnn.tilize_with_val_padding(mask_rm, ttnn.Shape([1, 1, 32, 96]), -float("inf"))
    full_mask = torch.cat([torch_mask, torch.full([1, 1, 1, 32], -float("inf")).bfloat16()], dim=-1)

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=tile(full_mask)))
    result = ttnn.to_torch(ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=padded_mask))
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_row_major_affine_over_the_padded_width(device, norm):
    """Row-major gamma and beta with a page for each 32 columns of the input's padded width (4 for 128) are trimmed
    to the rebuilt input's 3 pages."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_gamma = torch.randn([1, 1, 4, 32]).bfloat16()
    torch_beta = torch.randn([1, 1, 4, 32]).bfloat16()

    def rm(t):
        return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    kwargs = lambda n: dict(weight=rm(torch_gamma[:, :, :n]), bias=rm(torch_beta[:, :, :n]))
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(norm(plain, **kwargs(3)))
    result = ttnn.to_torch(norm(_padded(device, torch_input, [1, 1, 64, 128]), **kwargs(4)))
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_residual_wider_than_the_input_is_rejected(device, norm, expect_error):
    """A residual as wide as the input's padded width is not the input's shape, so it is rejected, not trimmed."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    residual = ttnn.from_torch(torch.randn([1, 1, 64, 128]).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "residual logical and padded shapes must match"):
        norm(_padded(device, torch_input, [1, 1, 64, 128]), residual_input_tensor=residual)


def _neg_inf_padded_mask(device, torch_mask, padded_shape):
    mask_rm = ttnn.from_torch(torch_mask, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    return ttnn.tilize_with_val_padding(mask_rm, ttnn.Shape(padded_shape), -float("inf"))


@pytest.mark.parametrize(
    "input_shape, input_padded_shape, mask_width",
    [
        ([1, 1, 32, 96], [1, 1, 32, 128], 80),
        ([1, 1, 32, 128], [1, 1, 64, 128], 64),
    ],
    ids=["width_rebuilt", "height_rebuilt"],
)
def test_scale_mask_softmax_mask_padding_survives_input_rebuild(device, input_shape, input_padded_shape, mask_width):
    """A mask whose -inf padding covers real input columns keeps masking them once the input is rebuilt on the default
    grid, whether the input loses padded columns or only padded rows."""
    torch.manual_seed(0)
    width = input_shape[-1]
    torch_input = torch.randn(input_shape).bfloat16()
    torch_mask = torch.where(torch.rand([1, 1, 1, mask_width]) < 0.3, -1e4, 0.0).bfloat16()
    full_mask = torch.cat([torch_mask, torch.full([1, 1, 1, width - mask_width], -float("inf")).bfloat16()], dim=-1)
    mask = _neg_inf_padded_mask(device, torch_mask, [1, 1, 32, input_padded_shape[-1]])

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=tile(full_mask)))
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(_padded(device, torch_input, input_padded_shape), scale=0.5, mask=mask)
    )
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
@pytest.mark.parametrize("affine_width", [96, 128])
def test_norm_rank_one_tile_affine_with_whole_padding_tiles(device, norm, affine_width):
    """Rank-one TILE gamma and beta at the input's padded width (128) are regridded to the rebuilt input's width (96),
    whether their logical width is the input's or the padded one."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_gamma = torch.randn([affine_width]).bfloat16()
    torch_beta = torch.randn([affine_width]).bfloat16()

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    def rank_one_at_width_128(t):
        if t.shape[-1] == 128:
            return tile(t)
        row_major = ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        return ttnn.tilize_with_val_padding(row_major, ttnn.Shape([32, 128]), _PAD_VALUE)

    plain = tile(torch_input)
    expected = ttnn.to_torch(norm(plain, weight=tile(torch_gamma[:96]), bias=tile(torch_beta[:96])))
    gamma, beta = rank_one_at_width_128(torch_gamma), rank_one_at_width_128(torch_beta)
    assert gamma.padded_shape[-1] == 128
    result = ttnn.to_torch(norm(_padded(device, torch_input, [1, 1, 64, 128]), weight=gamma, bias=beta))
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_row_major_affine_with_leading_dims_over_the_padded_width(device, norm):
    """A row-major gamma and beta whose 4 pages span a non-singleton leading dim ([1, 2, 2, 32]) keep their first 3
    pages for the rebuilt input."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_gamma = torch.randn([1, 2, 2, 32]).bfloat16()
    torch_beta = torch.randn([1, 2, 2, 32]).bfloat16()

    def rm(t):
        return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    def first_pages(t):
        return t.reshape(4, 32)[:3].reshape(1, 1, 3, 32)

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(norm(plain, weight=rm(first_pages(torch_gamma)), bias=rm(first_pages(torch_beta))))
    result = ttnn.to_torch(
        norm(_padded(device, torch_input, [1, 1, 64, 128]), weight=rm(torch_gamma), bias=rm(torch_beta))
    )
    assert_equal(expected, result)


def test_scale_mask_softmax_row_major_mask_over_the_padded_width(device):
    """A row-major mask as wide as the input's padded width is trimmed to the rebuilt input's width."""
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 64, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 128]) < 0.3, -1e4, 0.0).bfloat16()

    def rm(t):
        return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(plain, scale=0.5, mask=rm(torch_mask[..., :96])))
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(_padded(device, torch_input, [2, 1, 64, 128]), scale=0.5, mask=rm(torch_mask))
    )
    assert_equal(expected, result)


def _tile_mask_with_padding(device, torch_full_mask, logical_shape):
    """A TILE mask whose padding holds the rest of `torch_full_mask`: uploaded at the full shape, then viewed with a
    smaller logical shape."""
    full = ttnn.from_torch(torch_full_mask, layout=ttnn.TILE_LAYOUT, device=device)
    mask = ttnn.reshape(full, ttnn.Shape(logical_shape), ttnn.Shape(list(torch_full_mask.shape)))
    assert list(mask.padded_shape) == list(torch_full_mask.shape)
    return mask


def test_scale_mask_softmax_causal_mask_rows_survive_input_rebuild(device):
    """A causal mask uses every row of its tile, so the rows past its logical height keep their values when the input
    drops a padding batch."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 32, 96]) < 0.3, -1e4, 0.0).bfloat16()

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(
        ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=tile(torch_mask[:1]), is_causal_mask=True)
    )
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(
            _padded(device, torch_input, [2, 1, 32, 96]),
            scale=0.5,
            mask=_tile_mask_with_padding(device, torch_mask, [1, 1, 1, 96]),
            is_causal_mask=True,
        )
    )
    assert_equal(expected, result)


def test_scale_mask_softmax_mask_batches_from_padding(device):
    """A mask whose second batch is padding still masks the input's second batch once the input is rebuilt."""
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 32, 96]) < 0.3, -1e4, 0.0).bfloat16()

    def tile(t):
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(ttnn.scale_mask_softmax(tile(torch_input), scale=0.5, mask=tile(torch_mask)))
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(
            _padded(device, torch_input, [2, 1, 64, 96]),
            scale=0.5,
            mask=_tile_mask_with_padding(device, torch_mask, [1, 1, 1, 96]),
        )
    )
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_deallocated_affine_is_rejected(device, norm, expect_error):
    """A deallocated weight reaches the norm's validation, which rejects it, instead of being regridded."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    row_major = ttnn.from_torch(torch.randn([96]).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weight = ttnn.tilize_with_val_padding(
        row_major, ttnn.Shape([32, 128]), _PAD_VALUE, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    ttnn.deallocate(weight)
    with expect_error(RuntimeError, "allocated"):
        norm(_padded(device, torch_input, [1, 1, 64, 128]), weight=weight)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["row_major", "tile"])
def test_scale_mask_softmax_surplus_mask_batches_are_trimmed(device, layout):
    """A two-batch mask for an input whose second batch is padding keeps only its first batch once the input is
    rebuilt."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 96]) < 0.3, -1e4, 0.0).bfloat16()

    def make(t):
        return ttnn.from_torch(t, layout=layout, device=device)

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(plain, scale=0.5, mask=make(torch_mask[:1])))
    result = ttnn.to_torch(
        ttnn.scale_mask_softmax(_padded(device, torch_input, [2, 1, 32, 96]), scale=0.5, mask=make(torch_mask))
    )
    assert_equal(expected, result)


def test_scale_mask_softmax_explicitly_padded_row_major_mask(device):
    """A row-major mask logical [1, 1, 1, 80] padded to the input's padded width 128 is tilized to the rebuilt input's
    width 96, with -inf past its logical width as softmax would fill it."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([1, 1, 1, 128]) < 0.3, -1e4, 0.0).bfloat16()
    host_mask = ttnn.reshape(
        ttnn.from_torch(torch_mask, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.Shape([1, 1, 1, 80]), ttnn.Shape([1, 1, 1, 128])
    )
    mask = ttnn.to_device(host_mask, device)
    assert list(mask.shape) == [1, 1, 1, 80] and list(mask.padded_shape) == [1, 1, 1, 128]

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected_mask = _neg_inf_padded_mask(device, torch_mask[..., :80], [1, 1, 32, 96])
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(plain, scale=0.5, mask=expected_mask))
    result = ttnn.to_torch(ttnn.scale_mask_softmax(_padded(device, torch_input, [1, 1, 32, 128]), scale=0.5, mask=mask))
    assert_equal(expected, result)


@pytest.mark.parametrize("norm", [ttnn.layer_norm, ttnn.rms_norm], ids=["layer_norm", "rms_norm"])
def test_norm_row_major_affine_padded_past_its_logical_width(device, norm):
    """A row-major gamma and beta of logical [1, 1, 4, 24] padded to [1, 1, 4, 32] are read as 4 physical 32-wide
    pages; the rebuilt input keeps the first 3."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_gamma = torch.randn([1, 1, 4, 32]).bfloat16()
    torch_beta = torch.randn([1, 1, 4, 32]).bfloat16()

    def padded_rm(t):
        host = ttnn.reshape(
            ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.Shape([1, 1, 4, 24]), ttnn.Shape([1, 1, 4, 32])
        )
        return ttnn.to_device(host, device)

    def rm(t):
        return ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(norm(plain, weight=rm(torch_gamma[:, :, :3]), bias=rm(torch_beta[:, :, :3])))
    result = ttnn.to_torch(
        norm(_padded(device, torch_input, [1, 1, 64, 128]), weight=padded_rm(torch_gamma), bias=padded_rm(torch_beta))
    )
    assert_equal(expected, result)


def _host_padded_row_major(device, torch_full, logical_shape):
    host = ttnn.reshape(
        ttnn.from_torch(torch_full, layout=ttnn.ROW_MAJOR_LAYOUT),
        ttnn.Shape(logical_shape),
        ttnn.Shape(list(torch_full.shape)),
    )
    return ttnn.to_device(host, device)


def test_scale_mask_softmax_row_major_mask_with_a_padded_batch(device):
    """A row-major mask whose second batch is padding only follows the input down to one batch."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 96]) < 0.3, -1e4, 0.0).bfloat16()
    mask = _host_padded_row_major(device, torch_mask, [1, 1, 1, 96])
    assert list(mask.padded_shape) == [2, 1, 1, 96]

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    rm = ttnn.from_torch(torch_mask[:1], layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(plain, scale=0.5, mask=rm))
    result = ttnn.to_torch(ttnn.scale_mask_softmax(_padded(device, torch_input, [2, 1, 32, 96]), scale=0.5, mask=mask))
    assert_equal(expected, result)


def test_scale_mask_softmax_row_major_mask_batch_trim_and_width_padding(device):
    """A row-major mask logical [2, 1, 1, 80] padded to [2, 1, 1, 128] loses its second batch and is padded with -inf
    to the rebuilt input's width."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96]).bfloat16()
    torch_mask = torch.where(torch.rand([2, 1, 1, 128]) < 0.3, -1e4, 0.0).bfloat16()
    mask = _host_padded_row_major(device, torch_mask, [2, 1, 1, 80])

    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    expected_mask = _neg_inf_padded_mask(device, torch_mask[:1, :, :, :80], [1, 1, 32, 96])
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(plain, scale=0.5, mask=expected_mask))
    result = ttnn.to_torch(ttnn.scale_mask_softmax(_padded(device, torch_input, [2, 1, 32, 128]), scale=0.5, mask=mask))
    assert_equal(expected, result)
