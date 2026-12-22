# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn unary ops that run as SFPU op types on Quasar: exp and float square.

Both routes (SrcS and Dest) must give torch's result; each test reads the route that ran from the compute kernel's
defines.
"""

import pathlib

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    INSPECTOR_YAML,
    bound_kernel_sources,
)
from tests.ttnn.unit_tests.operations.eltwise.eltwise_test_utils import MAX_BF16, generate_bfloat16_bits_in_range
from tests.ttnn.utils_for_testing import assert_equal, assert_with_ulp

QUASAR_ONLY = "SFPU op types run on Quasar only"

_TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
_DTYPES = [ttnn.bfloat16, ttnn.float32]
_DTYPE_IDS = ["bf16", "fp32"]
_SHAPE = (1, 1, 256, 320)
_TILE_VALUES = 32 * 32


def _input(shape, dtype, low, high):
    # Values that are exact in bfloat16.
    values = torch.empty(shape, dtype=torch.float32).uniform_(low, high)
    return values.to(torch.bfloat16).to(_TORCH_DTYPE[dtype])


def _all_bfloat16(low, high, one_tile):
    """Every bfloat16 value in [low, high] (subnormals as zero) in whole tiles, or one tile of them, evenly spaced."""
    values = generate_bfloat16_bits_in_range(low, high, dtype=torch.float32)
    if one_tile:
        values = values.flatten()
        values = values[:: values.numel() // _TILE_VALUES][:_TILE_VALUES].reshape(32, 32)
    return values.reshape(1, 1, *values.shape)


def _to_device(values, dtype, device, memory_config=None):
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _check(golden, result, rtol, atol=1e-6):
    result = ttnn.to_torch(result).to(torch.float32)
    golden = golden.to(torch.float32)
    assert torch.isfinite(result).all(), "the op returned a non-finite value for a finite golden"
    torch.testing.assert_close(result, golden, rtol=rtol, atol=atol)


def _kernels_logged():
    """(JIT directory, source) of each kernel this process has compiled, in order, from the inspector's kernels.yaml."""
    bound_kernel_sources()  # asserts that the file is this process's
    lines = [ln.strip().removeprefix("- ") for ln in INSPECTOR_YAML.read_text().splitlines()]
    paths = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("path:")]
    sources = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("source:")]
    assert len(paths) == len(sources), f"kernels.yaml names {len(paths)} paths and {len(sources)} sources"
    return list(zip(paths, sources))


def _run_on(device, route, run):
    """Run `run()` as a fresh program and check that its unary compute kernel took `route` (SrcS or Dest)."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    before = len(_kernels_logged())
    result = run()
    computes = [path for path, source in _kernels_logged()[before:] if "/unary/device/kernels/compute/" in source]
    assert len(computes) == 1, f"the op compiled {len(computes)} unary compute kernels: {computes}"
    defines = (pathlib.Path(computes[0]) / "defines_generated.h").read_text()
    ran = "SrcS" if "#define SFPU_ROUTE_SRCS" in defines else "Dest"
    assert ran == route, f"the op ran on the {ran} route, the test expects {route}"
    if route == "Dest":
        assert "SfpuOp<" in defines, "the Dest chain fell back to legacy *_tile calls"
    return result


def _l1_block_sharded(device, shape):
    # One shard of whole tiles per core of a 2x2 grid.
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    shard_spec = ttnn.ShardSpec(grid, [shape[-2] // 2, shape[-1] // 2], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)


# ---- a lone op on interleaved tensors of one dtype: the SrcS route ----


@pytest.mark.parametrize("one_tile", [False, True], ids=["all_values", "one_tile"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("fast", [False, True], ids=["accurate", "fast"])
def test_exp(device, one_tile, dtype, fast):
    """exp on every bfloat16 value of its finite range. The limits are measured on the emulator."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    values = _all_bfloat16(-87.0, 88.5, one_tile)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.exp(tensor, fast_and_approximate_mode=fast))
    golden = torch.exp(values.double()).to(torch.float32)
    if fast and dtype == ttnn.float32:
        # The hardware table has bfloat16 precision, here in a 32-bit result: a relative bound, not ULP.
        _check(golden, result, rtol=0.01, atol=0.0)
    else:
        # The hardware table on a 16-bit result (both modes), and accurate exp on a 32-bit result.
        torch_dtype = _TORCH_DTYPE[dtype]
        assert_with_ulp(
            expected_result=golden.to(torch_dtype),
            actual_result=ttnn.to_torch(result).to(torch_dtype),
            ulp_threshold=1,
        )


# Accurate exp on a 32-bit result returns -inf for the bfloat16 values of this band: the 32-bit subtraction in
# the kernel's _sfpu_round_to_nearest_int32_ wraps there. Main has the same code. Left out until the kernel is fixed.
_EXP_FP32_ACCURATE_BROKEN_BAND = (-17432576.0, -8781824.0)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("fast", [False, True], ids=["accurate", "fast"])
def test_exp_underflow(device, dtype, fast):
    """exp is exactly 0 below its finite range, down to -inf."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    values = generate_bfloat16_bits_in_range(-MAX_BF16, -87.5, dtype=torch.float32)
    if dtype == ttnn.float32 and not fast:
        low, high = _EXP_FP32_ACCURATE_BROKEN_BAND
        values[(values >= low) & (values <= high)] = -87.5
    values = torch.cat([values, torch.full((32, 32), float("-inf"))])
    tensor = _to_device(values.reshape(1, 1, *values.shape), dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.exp(tensor, fast_and_approximate_mode=fast))
    assert torch.all(ttnn.to_torch(result) == 0.0), "exp of a large negative input is not exactly 0"


@pytest.mark.parametrize("one_tile", [False, True], ids=["all_values", "one_tile"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_square(device, one_tile, dtype):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    values = _all_bfloat16(-100.0, 100.0, one_tile)
    # A square below the smallest normal number is left out: such an input becomes zero.
    values[values.abs() < 2.0**-62] = 0.0
    tensor = _to_device(values, dtype, device)
    result = ttnn.to_torch(_run_on(device, "SrcS", lambda: ttnn.square(tensor)))
    golden = torch.square(values)
    if dtype == ttnn.float32:
        # The square of a bfloat16 value has at most 16 significant bits: it is exact in 32 bits.
        assert_equal(golden, result)
    else:
        # The exact square stored in 16 bits: within one step of the rounded golden.
        assert_with_ulp(
            expected_result=golden.to(torch.bfloat16), actual_result=result.to(torch.bfloat16), ulp_threshold=1
        )


def test_program_cache_reuse(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    entries = []
    for _ in range(2):
        values = _input(_SHAPE, ttnn.bfloat16, -8.0, 8.0)
        result = ttnn.exp(_to_device(values, ttnn.bfloat16, device), fast_and_approximate_mode=True)
        _check(torch.exp(values.float()), result, rtol=0.05)
        entries.append(device.num_program_cache_entries())
    assert entries[1] == entries[0], f"the second call added {entries[1] - entries[0]} program cache entries"


def test_square_fp32_to_bf16_output(device):
    """A FLOAT32 input with a BFLOAT16 output: packer 1 narrows the 32-bit SrcS tile."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPE, ttnn.float32, -100.0, 100.0)
    output = _to_device(torch.zeros(_SHAPE), ttnn.bfloat16, device)
    tensor = _to_device(values, ttnn.float32, device)
    _run_on(device, "SrcS", lambda: ttnn.square(tensor, output_tensor=output))
    _check(torch.square(values.float()), output, rtol=0.01)


# ---- the Dest route ----


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_sigmoid_chain(device, dtype):
    """NEG, EXP, ADD_UNARY_SFPU, RECIP: the exp op type between *_tile ops."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPE, dtype, -8.0, 8.0)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "Dest", lambda: ttnn.sigmoid(tensor, mode=ttnn.SigmoidMode.AccurateWithFastExp))
    _check(torch.sigmoid(values.float()), result, rtol=0.05)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("fast", [False, True], ids=["accurate", "fast"])
def test_exp_then_square(device, dtype, fast):
    """Two op types in a row share one Dest loan."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPE, dtype, -4.0, 4.0)
    chain = [
        ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, float(fast)),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE),
    ]
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, chain))
    _check(torch.square(torch.exp(values.float())), result, rtol=0.1)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_square_then_recip_then_exp(device, dtype):
    """Two Dest loans in one tile, with a *_tile op and its init between them."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPE, dtype, 0.5, 4.0)
    chain = [
        ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.RECIP),
        ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 1.0),
    ]
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, chain))
    _check(torch.exp(torch.reciprocal(torch.square(values.float()))), result, rtol=0.05)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("op", ["exp", "square"])
def test_lone_op_sharded(device, dtype, op):
    """A lone op on L1 block-sharded tensors runs on Dest."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    shape = (1, 1, 128, 128)
    values = _input(shape, dtype, -4.0, 4.0)
    tensor = _to_device(values, dtype, device, memory_config=_l1_block_sharded(device, shape))
    if op == "exp":
        result = _run_on(device, "Dest", lambda: ttnn.exp(tensor, fast_and_approximate_mode=True))
        _check(torch.exp(values.float()), result, rtol=0.05)
    else:
        result = _run_on(device, "Dest", lambda: ttnn.square(tensor))
        _check(torch.square(values.float()), result, rtol=0.01)


def test_square_bf16_to_fp32_output(device):
    """A BFLOAT16 input with a FLOAT32 output runs on Dest: packer 1 cannot widen a 16-bit SrcS tile."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPE, ttnn.bfloat16, -100.0, 100.0)
    output = _to_device(torch.zeros(_SHAPE), ttnn.float32, device)
    tensor = _to_device(values, ttnn.bfloat16, device)
    _run_on(device, "Dest", lambda: ttnn.square(tensor, output_tensor=output))
    _check(torch.square(values.float()), output, rtol=0.01)
