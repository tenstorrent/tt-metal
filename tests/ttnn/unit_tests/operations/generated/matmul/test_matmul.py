# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul against torch.matmul on the projections Llama 3.2 1B and Qwen3-VL 4B make, and on small products."""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul

TILE = 32


def _width_sharded(shape, device):
    """Width-sharded in L1 over the device: the columns of a [1, 1, 32, W] tensor dealt evenly, in whole tiles, to
    the largest number of cores that divides them."""
    grid = device.compute_with_storage_grid_size()
    tiles = shape[-1] // TILE
    cores = next(n for n in range(min(grid.x * grid.y, tiles), 0, -1) if tiles % n == 0)
    return ttnn.create_sharded_memory_config(
        shape=(shape[-2], shape[-1] // cores),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _relative_rms(got, expected):
    """The RMS of the error over the spread of the reference's elements."""
    return float((got - expected).pow(2).mean().sqrt() / expected.std())


def _operands(M, K, N, seed=42):
    """Standard-normal a [1, 1, M, K] and b [1, 1, K, N] as bfloat16 holds them."""
    torch.manual_seed(seed)
    return torch.randn(1, 1, M, K).to(torch.bfloat16), torch.randn(1, 1, K, N).to(torch.bfloat16)


# The models' projections, (M, K, N): a [1, 1, M, K] activation times a [1, 1, K, N] weight, bfloat16 in tile layout,
# called without a compute config. The models keep their weights in block formats sharded in DRAM; here the weight is
# bfloat16, interleaved in DRAM.
# In decode the activation holds one row per user (M = 32) and is width-sharded in L1, and so is the result
# (`memory_config` a width-sharded L1 config, `dtype=ttnn.bfloat16`).
DECODE_CALLS = [
    (32, 2048, 8192),  # Llama 3.2 1B: the MLP's up projections
    (32, 8192, 2048),  # ... its down projection
    (32, 2048, 3072),  # ... the attention's query, key and value projection
    (32, 2560, 9728),  # Qwen3-VL 4B: the MLP's up projections
    (32, 9728, 2560),  # ... its down projection
    (32, 2560, 6144),  # ... the attention's query, key and value projection
    (32, 4096, 2560),  # ... the attention's output projection
]
# In prefill everything is interleaved in DRAM and every argument is left at its default.
PREFILL_CALLS = [
    (1024, 2048, 8192),  # Llama 3.2 1B, a prefill of 1,024 tokens: the MLP's up projections
]

# What the models' own tests ask of a projection, and the relative RMS that goes with it.
MODEL_PCC, MODEL_RMS = 0.99, 0.15


def _check_model_call(out, ta, tb):
    expected = torch.matmul(ta.double(), tb.double())
    got = ttnn.to_torch(out).double()
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert torch.isfinite(got).all()
    assert_with_pcc(expected, got, MODEL_PCC)
    assert _relative_rms(got, expected) <= MODEL_RMS


@pytest.mark.parametrize("M, K, N", DECODE_CALLS)
def test_matmul_decode_projection(device, M, K, N):
    ta, tb = _operands(M, K, N)
    a = ttnn.from_torch(
        ta,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_width_sharded((1, 1, M, K), device),
    )
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    where = _width_sharded((1, 1, M, N), device)

    out = matmul(a, b, memory_config=where, dtype=ttnn.bfloat16)

    assert out.memory_config() == where
    _check_model_call(out, ta, tb)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("M, K, N", PREFILL_CALLS)
def test_matmul_prefill_projection(device, M, K, N):
    ta, tb = _operands(M, K, N)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = matmul(a, b)

    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    _check_model_call(out, ta, tb)


# Small bfloat16 products, everything interleaved in DRAM: one tile of output, several output tiles with a K of
# sixteen tiles, a tall result with a short K, and a K of 128 tiles summed in the 16-bit accumulator.
SMALL_SHAPES = [(32, 64, 32), (128, 512, 256), (2048, 64, 64), (64, 4096, 64)]
# With no compute config the op runs its default for a bfloat16 result (HiFi2, a 16-bit accumulator).
COMPUTE_CONFIGS = {
    "default": None,
    "hifi4": ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
    ),
}
# What tt-metal's own matmul tests ask of a bfloat16 product, and the relative RMS that goes with it.
BFLOAT16_PCC, BFLOAT16_RMS = 0.998, 0.07


@pytest.mark.parametrize("config", list(COMPUTE_CONFIGS))
@pytest.mark.parametrize("M, K, N", SMALL_SHAPES)
def test_matmul_matches_torch(device, M, K, N, config):
    ta, tb = _operands(M, K, N)
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = matmul(a, b, compute_kernel_config=COMPUTE_CONFIGS[config])

    assert tuple(out.shape) == (1, 1, M, N)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    expected = torch.matmul(ta.double(), tb.double())
    got = ttnn.to_torch(out).double()
    assert torch.isfinite(got).all()
    assert_with_pcc(expected, got, BFLOAT16_PCC)
    assert _relative_rms(got, expected) <= BFLOAT16_RMS
    # No uniform scale error: over the elements that are not near zero, the median of got / expected is 1 to
    # within rounding.
    large = expected.abs() > 1e-3 * expected.abs().max()
    assert abs(float((got[large] / expected[large]).median()) - 1.0) < 0.01
