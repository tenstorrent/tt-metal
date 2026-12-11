# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""MX (OCP microscaling) through the ttnn.experimental.quasar copies of the layout, normalization and binary ops.

The MX tests of the mainline ops (test_layout_cache_mx.py, test_reduce_mx.py) call ttnn.untilize / ttnn.to_layout /
ttnn.sum, which are other device operations than the Quasar copies. This file calls the copies:

- tilize, tilize_with_val_padding, tilize_with_zero_padding: a bfloat16 / float32 row-major input packed to an MX
  tile output (the unpacker reads the sticks, the packer writes MX), per reachable program factory.
- untilize, untilize_with_unpadding: an MX tile input unpacked to Float16_b and written as bfloat16 row-major, per
  reachable program factory.
- batch_norm: an MX input with bfloat16 statistics; the output keeps the MX format.
- softmax: MX formats beyond the one masked mxfp8_e4m3 case of test_softmax.py.
- the binary front end: subtract, divide, maximum and minimum of two MX tensors (the native binary_ng slice), and the
  explicit refusal of every path that would hand an MX tensor to a unary, ternary, typecast or matmul op.

A golden is the op in torch on the values the MX input holds, quantized again where the output is MX.
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)

DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxfp4]
SHAPE = (1, 1, 64, 96)  # 2 x 3 tiles
UNALIGNED_SHAPE = (1, 1, 40, 50)  # padded to 2 x 2 tiles

quasar = ttnn.experimental.quasar


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _height_sharded(shape, shard_shape):
    """L1 height shards of `shard_shape`, one per core, over a tensor of `shape` (H x W in the last two dims)."""
    num_shards = (shape[-2] * shape[-1]) // (shard_shape[0] * shard_shape[1])
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=num_shards),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _row_major(device, x, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)


def _check_mx_tile(out, dtype, golden):
    assert out.dtype == dtype, f"output dtype {out.dtype}, expected {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def _check_bf16_row_major(out, dtype, golden):
    assert out.dtype == ttnn.bfloat16, f"output dtype {out.dtype}, expected bfloat16"
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# tilize: bfloat16 / float32 row-major -> MX tiles
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_tilize_to_mx(device, dtype):
    """TilizeMultiCoreDefaultProgramFactory."""
    torch.manual_seed(0)
    x = torch.randn(SHAPE).to(torch.bfloat16)
    out = quasar.tilize(_row_major(device, x), dtype=dtype)
    _check_mx_tile(out, dtype, mx_round_trip(x.float(), dtype))


def test_tilize_to_mx_single_core(device):
    """TilizeSingleCoreProgramFactory."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    x = torch.randn(SHAPE).to(torch.bfloat16)
    out = quasar.tilize(_row_major(device, x), dtype=dtype, use_multicore=False)
    _check_mx_tile(out, dtype, mx_round_trip(x.float(), dtype))


def test_tilize_fp32_to_mx(device):
    """A float32 input tilizes through a 32-bit DEST, which the packer encodes to MX."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    x = torch.randn(SHAPE)
    out = quasar.tilize(_row_major(device, x, ttnn.float32), dtype=dtype)
    _check_mx_tile(out, dtype, mx_round_trip(x, dtype))


def test_tilize_to_mx_height_sharded(device):
    """TilizeMultiCoreShardedProgramFactory: the packer writes MX tiles straight into the borrowed output shard."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    shape = (1, 1, 64, 64)
    x = torch.randn(shape).to(torch.bfloat16)
    out = quasar.tilize(_row_major(device, x, memory_config=_height_sharded(shape, (32, 64))), dtype=dtype)
    assert out.memory_config().is_sharded()
    _check_mx_tile(out, dtype, mx_round_trip(x.float(), dtype))


# ---------------------------------------------------------------------------------------------------------------------
# tilize_with_val_padding / tilize_with_zero_padding: the pad value is packed in the input's format before the tilize
# ---------------------------------------------------------------------------------------------------------------------


def _padded_golden(x, dtype, pad_value):
    """The logical values of the MX output: the pad value shares MX blocks with the last real rows and columns."""
    padded = torch.full((1, 1, 64, 64), float(pad_value))
    padded[..., : x.shape[-2], : x.shape[-1]] = x.float()
    return mx_round_trip(padded, dtype)[..., : x.shape[-2], : x.shape[-1]]


@pytest.mark.parametrize("dtype", DTYPES)
def test_tilize_with_val_padding_to_mx(device, dtype):
    """TilizeWithValPaddingMultiCoreDefaultFactory."""
    torch.manual_seed(0)
    x = torch.randn(UNALIGNED_SHAPE).to(torch.bfloat16)
    out = quasar.tilize_with_val_padding(_row_major(device, x), [1, 1, 64, 64], 0.0, dtype=dtype)
    assert tuple(out.padded_shape) == (1, 1, 64, 64)
    _check_mx_tile(out, dtype, _padded_golden(x, dtype, 0.0))


def test_tilize_with_val_padding_to_mx_single_core_nonzero_pad(device):
    """TilizeWithValPaddingSingleCoreFactory, with a pad value that is not zero."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    x = torch.randn(UNALIGNED_SHAPE).to(torch.bfloat16)
    out = quasar.tilize_with_val_padding(_row_major(device, x), [1, 1, 64, 64], 0.5, dtype=dtype, use_multicore=False)
    _check_mx_tile(out, dtype, _padded_golden(x, dtype, 0.5))


def test_tilize_with_zero_padding_to_mx(device):
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    x = torch.randn(UNALIGNED_SHAPE).to(torch.bfloat16)
    out = quasar.tilize_with_zero_padding(_row_major(device, x), output_dtype=dtype)
    _check_mx_tile(out, dtype, _padded_golden(x, dtype, 0.0))


# ---------------------------------------------------------------------------------------------------------------------
# untilize: MX tiles -> bfloat16 row-major
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_untilize_from_mx(device, dtype):
    """The multi-core interleaved route."""
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = quasar.untilize(to_device(device, x, dtype))
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype))


def test_untilize_from_mx_single_core(device):
    """UntilizeSingleCoreProgramFactory."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    x = torch.randn(SHAPE)
    out = quasar.untilize(to_device(device, x, dtype), use_multicore=False)
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype))


@pytest.mark.parametrize("sharded_output", [False, True], ids=["interleaved_out", "same_shards_out"])
def test_untilize_from_mx_height_sharded(device, sharded_output):
    """An MX input shard is borrowed as the input ring (1,056 B entries for an 8-bit MX format). With the input's shard
    spec on the output the op takes the identical-shard-spec factory, else the multi-core factory."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    shape = (1, 1, 64, 32)
    x = torch.randn(shape)
    cfg = _height_sharded(shape, (32, 32))
    tt = to_device(device, x, dtype, memory_config=cfg)
    out = quasar.untilize(tt, memory_config=cfg if sharded_output else ttnn.DRAM_MEMORY_CONFIG)
    assert out.memory_config().is_sharded() == sharded_output
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype))


# ---------------------------------------------------------------------------------------------------------------------
# untilize_with_unpadding: MX tiles -> bfloat16 row-major, cut to output_tensor_end
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_untilize_with_unpadding_from_mx(device, dtype):
    """UntilizeWithUnpaddingMultiCoreInterleavedProgramFactory."""
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = quasar.untilize_with_unpadding(to_device(device, x, dtype), [0, 0, 39, 69])
    assert list(out.shape) == [1, 1, 40, 70]
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype)[..., :40, :70])


def test_untilize_with_unpadding_from_mx_single_core(device):
    """UntilizeWithUnpaddingSingleCoreProgramFactory."""
    torch.manual_seed(0)
    dtype = ttnn.mxint8
    x = torch.randn(SHAPE)
    out = quasar.untilize_with_unpadding(to_device(device, x, dtype), [0, 0, 39, 69], use_multicore=False)
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype)[..., :40, :70])


def test_untilize_with_unpadding_from_mx_height_sharded(device):
    """UntilizeWithUnpaddingMultiCoreShardedProgramFactory: sharded MX input, interleaved output."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    shape = (1, 1, 64, 32)
    x = torch.randn(shape)
    tt = to_device(device, x, dtype, memory_config=_height_sharded(shape, (32, 32)))
    out = quasar.untilize_with_unpadding(tt, [0, 0, 39, 31], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert list(out.shape) == [1, 1, 40, 32]
    _check_bf16_row_major(out, dtype, mx_round_trip(x, dtype)[..., :40, :])


# ---------------------------------------------------------------------------------------------------------------------
# batch_norm: MX input and output, bfloat16 statistics
# ---------------------------------------------------------------------------------------------------------------------

_BN_SHAPE = (1, 4, 32, 64)  # 4 planes of 2 tiles


def _batch_norm_params(affine):
    c = _BN_SHAPE[1]
    mean = torch.randn((1, c, 1, 1)).to(torch.bfloat16)
    var = (torch.rand((1, c, 1, 1)) + 0.5).to(torch.bfloat16)
    weight = torch.randn((1, c, 1, 1)).to(torch.bfloat16) if affine else None
    bias = torch.randn((1, c, 1, 1)).to(torch.bfloat16) if affine else None
    return mean, var, weight, bias


def _run_batch_norm_mx(device, dtype, affine):
    torch.manual_seed(0)
    c = _BN_SHAPE[1]
    x = torch.randn(_BN_SHAPE)
    mean, var, weight, bias = _batch_norm_params(affine)
    golden = torch.nn.functional.batch_norm(
        mx_round_trip(x, dtype),
        mean.float().reshape(c),
        var.float().reshape(c),
        weight=weight.float().reshape(c) if affine else None,
        bias=bias.float().reshape(c) if affine else None,
        training=False,
        eps=1e-5,
    )
    bf16 = lambda t: to_device(device, t, ttnn.bfloat16) if t is not None else None
    out = quasar.batch_norm(
        to_device(device, x, dtype),
        running_mean=bf16(mean),
        running_var=bf16(var),
        eps=1e-5,
        weight=bf16(weight),
        bias=bf16(bias),
    )
    _check_mx_tile(out, dtype, mx_round_trip(golden, dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_norm_mx(device, dtype):
    _run_batch_norm_mx(device, dtype, affine=True)


def test_batch_norm_mx_no_affine(device):
    _run_batch_norm_mx(device, ttnn.mxint8, affine=False)


def test_batch_norm_rejects_mx_statistics(device, expect_error):
    # The statistics hold one value per channel in a tile of their own, so MX buys nothing there.
    x = to_device(device, torch.randn(_BN_SHAPE), ttnn.mxint8)
    mean, var, _, _ = _batch_norm_params(affine=False)
    with expect_error(RuntimeError, "running_mean must be BFLOAT16"):
        quasar.batch_norm(
            x, running_mean=to_device(device, mean, ttnn.mxint8), running_var=to_device(device, var, ttnn.bfloat16)
        )


# ---------------------------------------------------------------------------------------------------------------------
# softmax: test_softmax.py covers mxfp8_e4m3 with padded columns only
# ---------------------------------------------------------------------------------------------------------------------


def _run_softmax_mx(device, dtype, shape, numeric_stable=True):
    torch.manual_seed(0)
    x = torch.randn(shape)
    if not numeric_stable:
        x = x.clamp(-4, 4)  # keep exp(x) in range without the max subtraction
    golden = torch.softmax(mx_round_trip(x, dtype), dim=-1)
    out = quasar.softmax(to_device(device, x, dtype), dim=-1, numeric_stable=numeric_stable)
    _check_mx_tile(out, dtype, mx_round_trip(golden, dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_mx_tile_aligned(device, dtype):
    """No padded columns: no mask ring, every tile of a row goes from the MX input ring straight to the reduce."""
    _run_softmax_mx(device, dtype, (1, 1, 32, 64))


def test_softmax_mx_not_numeric_stable(device):
    _run_softmax_mx(device, ttnn.mxint8, (1, 1, 32, 64), numeric_stable=False)


def test_softmax_mxfp4_padded_columns(device):
    """The masked last tile is packed to a bfloat16 ring and read back beside MXFP4 tiles of the same row."""
    _run_softmax_mx(device, ttnn.mxfp4, (1, 1, 32, 40))


# ---------------------------------------------------------------------------------------------------------------------
# binary front end
# ---------------------------------------------------------------------------------------------------------------------

_BINARY_SHAPE = (1, 1, 64, 64)
_BINARY_OPS = {
    "subtract": (quasar.subtract, torch.subtract),
    "divide": (quasar.divide, torch.divide),
    "maximum": (quasar.maximum, torch.maximum),
    "minimum": (quasar.minimum, torch.minimum),
}


@pytest.mark.parametrize("op", list(_BINARY_OPS))
def test_binary_mx_tensor_tensor(device, op):
    """The ops of the native MX slice that test_binary_ng_mx.py does not run (it runs add and multiply)."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    tt_op, torch_op = _BINARY_OPS[op]
    a = torch.randn(_BINARY_SHAPE)
    b = torch.rand(_BINARY_SHAPE) + 0.5  # away from zero, for divide
    out = tt_op(to_device(device, a, dtype), to_device(device, b, dtype))
    golden = torch_op(mx_round_trip(a, dtype), mx_round_trip(b, dtype))
    _check_mx_tile(out, dtype, mx_round_trip(golden, dtype))


def _mx(device, dtype=ttnn.mxint8):
    return to_device(device, torch.rand(1, 1, 32, 32) + 0.5, dtype)


# Each of these would hand an MX tensor to an op outside binary_ng (unary, ternary, typecast, matmul), none of which
# decodes MX. The front end refuses them by name before any program is built.
_FRONT_END_REFUSALS = {
    "maximum_scalar": (lambda d: quasar.maximum(_mx(d), 0.5), r"maximum: MX dtype"),
    "pow_scalar": (lambda d: quasar.pow(_mx(d), 2.0), r"pow: MX dtype"),
    "prelu_scalar": (lambda d: quasar.prelu(_mx(d), 0.25), r"prelu: MX dtype"),
    "fmod_scalar": (lambda d: quasar.fmod(_mx(d), 0.75), r"fmod: MX dtype"),
    "div_rounding_mode": (lambda d: quasar.div(_mx(d), _mx(d), rounding_mode="floor"), r"divide: MX dtype"),
    "div_no_nan": (lambda d: quasar.div_no_nan(_mx(d), _mx(d)), r"div_no_nan: MX dtype"),
    "where": (lambda d: quasar.where(_mx(d, ttnn.bfloat16), _mx(d), _mx(d)), r"where: MX dtype"),
}


@pytest.mark.parametrize("case", list(_FRONT_END_REFUSALS))
def test_binary_front_end_refuses_mx(device, expect_error, case):
    call, message = _FRONT_END_REFUSALS[case]
    torch.manual_seed(0)
    with expect_error(RuntimeError, message):
        call(device)
