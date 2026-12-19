# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Power-of-two FP8 quantization for the sparse MLA KV cache."""

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.nightly.unit_tests.operations.experimental.deepseek_prefill import ci_pruning
from tests.ttnn.utils_for_testing import comp_pcc

pytestmark = pytest.mark.use_module_device

BLOCK_W = 128
E4M3_MAX = 448.0


@pytest.fixture(autouse=True)
def _require_blackhole():
    if not is_blackhole():
        pytest.skip("FP8_E4M3 path requires Blackhole")


def _scale_shape(shape):
    """Expected scale shape for an input shape: leading dims preserved, last dim -> H / 128."""
    return tuple(shape[:-1]) + (shape[-1] // BLOCK_W,)


def _decode_fp8(e4m3_tt, scale_tt):
    # Every E4M3 value is representable in BF16. Apply the block scales on the host
    # so encoder correctness does not depend on the standalone cast-back kernel.
    values = ttnn.to_torch(ttnn.typecast(e4m3_tt, ttnn.bfloat16)).float()
    scales = ttnn.to_torch(scale_tt).float()
    return values * scales.repeat_interleave(BLOCK_W, dim=-1)


def _ref_power_of_two_scale(x_fp32):
    """Sparse MLA KV scale: 2^ceil(log2(clamp(amax, 1e-4) / E4M3_MAX))."""
    *leading, H = x_fp32.shape
    blocks = x_fp32.reshape(*leading, H // BLOCK_W, BLOCK_W)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-4)
    return torch.pow(2.0, torch.ceil(torch.log2(amax / E4M3_MAX)))


def assert_quality(result, ref, *, pcc_threshold, rtol, atol, label=""):
    """Assert PCC >= pcc_threshold and torch.allclose(result, ref, rtol, atol), with logging."""
    passed_pcc, pcc = comp_pcc(result, ref, pcc_threshold)
    close = torch.allclose(result, ref, rtol=rtol, atol=atol)
    status = "PASS" if passed_pcc and close else "FAIL"
    logger.info(f"[{status}] {label}: pcc={pcc:.6f} (min={pcc_threshold}), allclose={close} (rtol={rtol}, atol={atol})")
    assert passed_pcc, f"{label}: PCC {pcc:.6f} below {pcc_threshold}"
    assert close, f"{label}: values not allclose (rtol={rtol}, atol={atol})"


@pytest.mark.uncollect_if(pred=ci_pruning.bh_row_major_input)
@pytest.mark.parametrize("input_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("shape", [(1, 512), (30, 512), (2, 3, 32, 512)])
def test_cast_to_fp8_power_of_two_scale_for_sparse_kv(device, dtype, shape, input_layout):
    """Opt-in sparse-KV mode keeps the existing op contract but emits TT-safe UE8M0-style scales."""
    torch.manual_seed(23)
    torch_dtype = getattr(torch, dtype)
    ttnn_dtype = getattr(ttnn, dtype)
    x = (torch.randn(*shape) * 0.01).to(torch_dtype)
    # Give the four 128-wide blocks distinct dynamic ranges.
    x = x * torch.tensor([1.0, 8.0, 64.0, 512.0], dtype=torch_dtype).repeat_interleave(BLOCK_W)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn_dtype, layout=input_layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    e4m3_tt, scale_tt = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(x_tt, round_scale_to_power_of_two=True)
    scale = ttnn.to_torch(scale_tt).float()
    ref_scale = _ref_power_of_two_scale(x.float())

    assert e4m3_tt.dtype == ttnn.fp8_e4m3
    assert scale_tt.dtype == ttnn.float32
    assert e4m3_tt.layout == scale_tt.layout == ttnn.ROW_MAJOR_LAYOUT
    assert tuple(e4m3_tt.shape) == shape
    assert tuple(scale_tt.shape) == _scale_shape(shape)
    # The device row-max reduction can quantize an FP32 amax at a power-of-two
    # boundary. Its rounded scale must remain the same or an adjacent power.
    scale_ratio = scale / ref_scale
    assert torch.all((scale_ratio == 0.5) | (scale_ratio == 1.0) | (scale_ratio == 2.0)), (
        f"Expected scale ratio to be 0.5, 1.0, or 2.0; got ratios={scale_ratio.tolist()}, "
        f"scales={scale.tolist()}, reference_scales={ref_scale.tolist()}"
    )
    assert torch.all(
        torch.log2(scale) == torch.round(torch.log2(scale))
    ), f"Expected power-of-two scales; got scales={scale.tolist()}"

    # Blackhole's truncating packer reserves normalized magnitudes >= 480 for
    # 0x7F. Check the safety property against the unquantized host amax.
    blocks = x.float().reshape(*x.shape[:-1], x.shape[-1] // BLOCK_W, BLOCK_W)
    normalized_amax = blocks.abs().amax(dim=-1) / scale
    assert torch.all(normalized_amax < 480.0), (
        f"Normalized amax must be below 480; got max={normalized_amax.max().item()}, "
        f"values={normalized_amax.tolist()}"
    )

    y = _decode_fp8(e4m3_tt, scale_tt)
    assert_quality(y, x.float(), pcc_threshold=0.999, rtol=0.15, atol=1e-3, label=f"sparse KV {dtype} {shape}")


def test_cast_to_fp8_power_of_two_scale_e4m3fn_boundary(device):
    """Exponent-15 E4M3FN values through 448 are finite and must not increase the scale."""
    block_maxima = torch.tensor([240.0, 256.0, 448.0, 449.0], dtype=torch.float32)
    x = torch.zeros(1, 4 * BLOCK_W, dtype=torch.float32)
    x[0, ::BLOCK_W] = block_maxima
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    e4m3_tt, scale_tt = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(x_tt, round_scale_to_power_of_two=True)

    scale = ttnn.to_torch(scale_tt).float().reshape(-1)
    expected_scale = torch.tensor([1.0, 1.0, 1.0, 2.0])
    assert torch.equal(
        scale, expected_scale
    ), f"Unexpected boundary scales: got {scale.tolist()}, expected {expected_scale.tolist()}"

    y = _decode_fp8(e4m3_tt, scale_tt)
    # Power-of-two scales and their reciprocals are exact, so every boundary
    # value is representable after scaling and must round-trip exactly.
    expected_output = (block_maxima / expected_scale).to(torch.float8_e4m3fn).float() * expected_scale
    actual_output = y[0, ::BLOCK_W]
    assert torch.equal(
        actual_output, expected_output
    ), f"Unexpected E4M3FN boundary outputs: got {actual_output.tolist()}, expected {expected_output.tolist()}"


def test_cast_to_fp8_rounds_to_nearest(device):
    """The e4m3 output rounds to nearest even, as torch's float8_e4m3fn cast does, not toward zero.

    Toward-zero rounding shrinks every magnitude by ~4% on average. The error is one-sided, so it does
    not average out over a reduction: in the scaled-FP8 MLA KV cache it acts like a softmax temperature
    change on every attended key.
    """
    torch.manual_seed(5)
    x = torch.randn(64, 512).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    e4m3_tt, scale_tt = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(x_tt, round_scale_to_power_of_two=True)
    y = _decode_fp8(e4m3_tt, scale_tt)
    scale = ttnn.to_torch(scale_tt).float().repeat_interleave(BLOCK_W, dim=-1)

    xf = x.float()
    normalized = xf / scale
    normal = normalized.abs() >= 2.0**-6  # e4m3 subnormals are out of scope here
    err = (y - xf)[normal]
    # Signed error along each value's own sign, relative to the mean magnitude: ~-0.04 when truncating.
    bias = ((err * xf[normal].sign()).mean() / xf[normal].abs().mean()).item()
    msg = f"bias {bias:+.5f}"
    # Power-of-two scales make x / scale exact, so every normal value must match the RNE golden.
    golden = normalized.to(torch.float8_e4m3fn).float() * scale
    exact = (y[normal] == golden[normal]).float().mean().item()
    msg += f", exact match vs float8_e4m3fn golden {exact:.4f}"
    logger.info(f"round to nearest (pow2 scale): {msg}")
    assert abs(bias) < 0.005, f"e4m3 cast is biased: {msg}"
    assert exact >= 0.999, f"e4m3 cast does not round to nearest even: {msg}"
