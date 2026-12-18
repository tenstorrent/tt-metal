# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Normalization, reduction, cache and matmul-family ttnn ops with MX (OCP microscaling) tensors on Quasar.

Three groups:
  * native: the op unpacks MX to Float16_b, keeps its scratch rings in Float16_b and packs an MX output
    (batch_norm in evaluation mode, softmax over the last dim, fast_reduce_nc, update_cache), or copies whole MX
    tiles (fill_cache);
  * bfloat16 route: the op typecasts the MX input to bfloat16, runs, and packs a float result back to the input's MX
    format (prod, topk values, a sum / mean / max over H and W in one call) or returns what it returns for bfloat16
    (argmax indices, cumsum with an explicit dtype);
  * rejected on the host with an explicit error (attn_matmul and group_attn_matmul, upsample, the losses,
    batch_norm training, softmax outside the attention-optimized factory, cumsum / cumprod without a dtype).

The layer_norm cases at the end cover paths test_layernorm_mx.py does not: an output dtype different from the input's
and a sharded call that is not in place.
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
TWO_DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8]
EPS = 1e-5


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


# ---- batch_norm ----


def _bn_params(device, C):
    mean = torch.randn(1, C, 1, 1).bfloat16().float()
    var = (torch.rand(1, C, 1, 1) + 0.5).bfloat16().float()
    weight = torch.randn(1, C, 1, 1).bfloat16().float()
    bias = torch.randn(1, C, 1, 1).bfloat16().float()
    on_device = [to_device(device, t, ttnn.bfloat16) for t in (mean, var, weight, bias)]
    return (mean, var, weight, bias), on_device


# ---- softmax ----


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_mx_last_dim(device, dtype):
    torch.manual_seed(1)
    x = torch.randn(1, 1, 32, 64)
    out = ttnn.softmax(to_device(device, x, dtype), dim=-1)
    assert out.dtype == dtype
    golden = torch.softmax(mx_round_trip(x, dtype), dim=-1)
    check(mx_round_trip(golden, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_softmax_mx_rejects_other_dim(device, expect_error):
    x = to_device(device, torch.randn(1, 1, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "supports an MX input"):
        ttnn.softmax(x, dim=-2)


# ---- reductions ----


@pytest.mark.parametrize("op", ["sum", "mean", "max"])
def test_reduce_mx_h_and_w_in_one_call(device, op):
    # Both tile axes in one call take the bfloat16 route, one axis per device call. Three values (one per channel):
    # PCC says little, so compare each value. Positive data keeps the sums away from zero.
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(2)
    x = torch.rand(1, 3, 64, 96) + 0.5
    tt_op = {"sum": ttnn.sum, "mean": ttnn.mean, "max": ttnn.max}[op]
    torch_op = {
        "sum": lambda t: t.sum((-2, -1), keepdim=True),
        "mean": lambda t: t.mean((-2, -1), keepdim=True),
        "max": lambda t: t.amax((-2, -1), keepdim=True),
    }[op]
    out = tt_op(to_device(device, x, dtype), dim=[-2, -1], keepdim=True)
    assert out.dtype == dtype
    # The result is packed back to MX, so the golden is quantized the same way.
    golden = mx_round_trip(torch_op(mx_round_trip(x, dtype)), dtype)
    actual = ttnn.to_torch(out).to(torch.float32)
    assert tuple(actual.shape) == tuple(golden.shape)
    torch.testing.assert_close(actual, golden, rtol=0.1, atol=0.0)


def test_reduce_mx_h_and_w_in_one_call_squeezed(device):
    dtype = ttnn.mxint8
    torch.manual_seed(3)
    x = torch.rand(1, 3, 64, 96) + 0.5
    out = ttnn.sum(to_device(device, x, dtype), dim=[-2, -1], keepdim=False)
    assert out.dtype == dtype
    golden = mx_round_trip(x, dtype).sum((-2, -1))
    actual = ttnn.to_torch(out).to(torch.float32)
    assert tuple(actual.shape) == tuple(golden.shape)
    torch.testing.assert_close(actual, golden, rtol=0.1, atol=0.0)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_prod_mx(device, dtype):
    # Factors near 1 keep the product of four channels in range.
    torch.manual_seed(4)
    x = torch.rand(1, 4, 32, 32) * 0.5 + 0.75
    out = ttnn.prod(to_device(device, x, dtype), dim=1, keepdim=True)
    assert out.dtype == dtype
    golden = mx_round_trip(x, dtype).prod(dim=1, keepdim=True)
    check(mx_round_trip(golden, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_topk_mx(device, dtype):
    torch.manual_seed(6)
    k = 32
    x = torch.randn(1, 1, 32, 64)
    values, indices = ttnn.topk(to_device(device, x, dtype), k=k, dim=-1, largest=True, sorted=True)
    assert values.dtype == dtype
    xq = mx_round_trip(x, dtype)
    golden = torch.topk(xq, k, dim=-1, largest=True, sorted=True).values
    # The k values are packed back to MX as their own tensor, so they are quantized once more.
    check(mx_round_trip(golden, dtype), ttnn.to_torch(values), pcc_floor(dtype))
    idx = ttnn.to_torch(indices).to(torch.int64)
    assert tuple(idx.shape) == tuple(golden.shape)
    assert int(idx.min()) >= 0 and int(idx.max()) < x.shape[-1]
    # Ties make the index order ambiguous: the values the indices select must be the top-k values.
    torch.testing.assert_close(xq.gather(-1, idx), golden, rtol=0.0, atol=0.0)


def test_topk_mx_clears_value_padding(device):
    """k = 1 of a width-padded input. The sort leaves the next candidates (zeros, then -100) in the tile padding of
    the values, in the MX blocks of column 0; left there, the -100 sets the block scale and the 0.01 packs as 0."""
    torch.manual_seed(3)
    dtype = ttnn.mxint8
    x = torch.full((1, 1, 32, 40), -100.0)
    x[..., 32:] = 0.0
    x[..., 32] = torch.rand(1, 1, 32) * 0.01 + 0.01
    values, _ = ttnn.topk(to_device(device, x, dtype), k=1, dim=-1, largest=True, sorted=True)
    assert values.dtype == dtype
    golden = mx_round_trip(torch.topk(mx_round_trip(x, dtype), 1, dim=-1, largest=True).values, dtype)
    assert float(golden.min()) > 0.0
    torch.testing.assert_close(ttnn.to_torch(values).to(torch.float32), golden, rtol=0.0, atol=0.0)


def test_topk_mx_rank_1(device):
    torch.manual_seed(3)
    dtype = ttnn.mxint8
    x = torch.randn(64)
    values, _ = ttnn.topk(to_device(device, x, dtype), k=3, dim=-1, largest=True, sorted=True)
    assert values.dtype == dtype
    golden = mx_round_trip(torch.topk(mx_round_trip(x, dtype), 3, dim=-1).values, dtype)
    torch.testing.assert_close(ttnn.to_torch(values).to(torch.float32), golden, rtol=0.0, atol=0.0)


def test_topk_mx_rejects_preallocated_outputs(device, expect_error):
    x = to_device(device, torch.randn(1, 1, 32, 64), ttnn.mxint8)
    values = to_device(device, torch.zeros(1, 1, 32, 32), ttnn.mxint8)
    indices = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "does not support preallocated output tensors with an MX input"):
        ttnn.topk(x, k=32, dim=-1, output_tensor=(values, indices))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fast_reduce_nc_mx(device, dtype):
    torch.manual_seed(7)
    x = torch.randn(1, 4, 32, 64)
    out = ttnn.experimental.fast_reduce_nc(to_device(device, x, dtype), dims=[1])
    assert out.dtype == dtype
    golden = mx_round_trip(x, dtype).sum(dim=1, keepdim=True)
    check(mx_round_trip(golden, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_cumsum_mx_with_dtype(device, dtype):
    # An MX input accumulates in the requested bfloat16; the result is bfloat16.
    torch.manual_seed(8)
    x = torch.randn(1, 1, 32, 64)
    out = ttnn.cumsum(to_device(device, x, dtype), dim=-1, dtype=ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    check(torch.cumsum(mx_round_trip(x, dtype), dim=-1), ttnn.to_torch(out), 0.99)


def test_cumsum_mx_rejects_mx_result(device, expect_error):
    x = to_device(device, torch.randn(1, 1, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "do not support an MX input without an explicit dtype"):
        ttnn.cumsum(x, dim=-1)


# ---- kv cache ----


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_fill_cache_mx(device, dtype):
    # Whole MX tiles are copied: the filled slot holds exactly the input's MX values, the rest is untouched.
    torch.manual_seed(9)
    num_users, num_heads, max_seq_len, head_dim, seq_len = 2, 1, 64, 64, 32
    cache = torch.randn(num_users, num_heads, max_seq_len, head_dim)
    x = torch.randn(1, num_heads, seq_len, head_dim)
    tt_cache = ttnn.fill_cache(to_device(device, cache, dtype), to_device(device, x, dtype), 1)
    assert tt_cache.dtype == dtype
    got = ttnn.to_torch(tt_cache).to(torch.float32)
    expected = mx_round_trip(cache, dtype)
    expected[1:2, :, :seq_len, :] = mx_round_trip(x, dtype)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_update_cache_mx(device, dtype):
    # One token row per user is written into an MX cache; the tiles it touches are packed back to MX.
    torch.manual_seed(10)
    num_users, num_heads, max_seq_len, head_dim, update_idx = 2, 1, 64, 64, 5
    cache = torch.randn(num_users, num_heads, max_seq_len, head_dim)
    token = torch.randn(1, num_heads, 32, head_dim).bfloat16().float()  # user batch padded to 32 rows
    tt_cache = ttnn.update_cache(to_device(device, cache, dtype), to_device(device, token, ttnn.bfloat16), update_idx)
    assert tt_cache.dtype == dtype
    got = ttnn.to_torch(tt_cache).to(torch.float32)
    for user in range(num_users):
        check(
            mx_round_trip(token[:, :, user : user + 1, :], dtype).reshape(1, -1),
            got[user, :, update_idx : update_idx + 1, :].reshape(1, -1),
            pcc_floor(dtype),
        )
    # A tile the update does not touch keeps its values.
    check(mx_round_trip(cache, dtype)[:, :, 32:, :], got[:, :, 32:, :], pcc_floor(dtype))


# ---- explicit rejections ----


def test_attn_matmul_mx_rejected(device, expect_error):
    a = to_device(device, torch.randn(1, 2, 32, 32), ttnn.mxint8)
    b = to_device(device, torch.randn(32, 1, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "attn_matmul does not support MX operands"):
        ttnn.experimental.attn_matmul(a, b, compute_with_storage_grid_size=ttnn.CoreCoord(1, 1))


def test_group_attn_matmul_mx_rejected(device, expect_error):
    a = to_device(device, torch.randn(1, 2, 32, 32), ttnn.mxint8)
    b = to_device(device, torch.randn(32, 1, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "group_attn_matmul does not support MX operands"):
        ttnn.experimental.group_attn_matmul(a, b, compute_with_storage_grid_size=ttnn.CoreCoord(1, 1))


def test_upsample_mx_rejected(device, expect_error):
    x = to_device(device, torch.randn(1, 32, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "upsample does not support MX tensors"):
        ttnn.upsample(x, 2)


def test_mse_loss_mx_rejected(device, expect_error):
    ref = to_device(device, torch.randn(1, 1, 32, 32), ttnn.mxint8)
    pred = to_device(device, torch.randn(1, 1, 32, 32), ttnn.mxint8)
    with expect_error(RuntimeError, "do not support MX tensors"):
        ttnn.mse_loss(ref, pred)


# ---- layer_norm paths test_layernorm_mx.py does not cover ----

LN_SHAPE = (1, 1, 64, 96)


def _ln_affine(device, width):
    gamma = torch.randn(width).bfloat16()
    beta = torch.randn(width).bfloat16()
    return (
        gamma,
        beta,
        to_device(device, gamma.reshape(1, 1, 1, -1), ttnn.bfloat16),
        to_device(device, beta.reshape(1, 1, 1, -1), ttnn.bfloat16),
    )


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_layer_norm_bf16_in_mx_out(device, dtype):
    torch.manual_seed(11)
    x = torch.randn(LN_SHAPE).bfloat16().float()
    gamma, beta, tt_gamma, tt_beta = _ln_affine(device, LN_SHAPE[-1])
    out = ttnn.layer_norm(to_device(device, x, ttnn.bfloat16), epsilon=EPS, weight=tt_gamma, bias=tt_beta, dtype=dtype)
    assert out.dtype == dtype
    golden = torch.nn.functional.layer_norm(x, (LN_SHAPE[-1],), gamma.float(), beta.float(), EPS)
    check(mx_round_trip(golden, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_layer_norm_mx_in_bf16_out(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(12)
    x = torch.randn(LN_SHAPE)
    gamma, beta, tt_gamma, tt_beta = _ln_affine(device, LN_SHAPE[-1])
    out = ttnn.layer_norm(to_device(device, x, dtype), epsilon=EPS, weight=tt_gamma, bias=tt_beta, dtype=ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    golden = torch.nn.functional.layer_norm(mx_round_trip(x, dtype), (LN_SHAPE[-1],), gamma.float(), beta.float(), EPS)
    check(golden, ttnn.to_torch(out), 0.995)


def test_layer_norm_mx_sharded_not_inplace(device):
    # Block-sharded input over a 2x2 grid (one 32x128 shard per core), sharded output in a new tensor.
    dtype = ttnn.mxfp8_e4m3
    grid_size = device.compute_with_storage_grid_size()
    if grid_size.x < 2 or grid_size.y < 2:
        pytest.skip("needs a 2x2 grid")
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
    shape = (1, 1, 64, 256)
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, 128), ttnn.ShardOrientation.COL_MAJOR),
    )
    torch.manual_seed(13)
    x = torch.randn(shape)
    gamma, beta, tt_gamma, tt_beta = _ln_affine(device, shape[-1])
    cfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(2, 2), subblock_w=4, block_h=1, block_w=4, inplace=False
    )
    out = ttnn.layer_norm(
        to_device(device, x, dtype, memory_config=mem),
        epsilon=EPS,
        weight=tt_gamma,
        bias=tt_beta,
        memory_config=mem,
        program_config=cfg,
    )
    assert out.dtype == dtype
    golden = torch.nn.functional.layer_norm(mx_round_trip(x, dtype), (shape[-1],), gamma.float(), beta.float(), EPS)
    check(mx_round_trip(golden, dtype), ttnn.to_torch(out), pcc_floor(dtype))
