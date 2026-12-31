# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn unary ops that run as SfpuOps on Quasar.

A lone float op on interleaved BFLOAT16 or FLOAT32 tensors runs on SrcS; a chain, an INT32 op, a FILL and an op on
sharded tensors run on Dest. Each test reads the route that ran from the compute kernel's defines and compares the
result with torch.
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
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc, assert_with_ulp

QUASAR_ONLY = "SfpuOps run on Quasar only"

Op = ttnn.UnaryOpType
P = ttnn.UnaryWithParam
F = torch.nn.functional

_TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
_DTYPES = [ttnn.bfloat16, ttnn.float32]
_DTYPE_IDS = ["bf16", "fp32"]
# Many tiles, and one tile.
_SHAPES = [(1, 1, 256, 320), (1, 1, 32, 32)]
_TILE_VALUES = 32 * 32

# name -> (op, torch golden, input range, rtol of a BFLOAT16 result, rtol of a FLOAT32 result). A FLOAT32 rtol of 0 is
# an exact compare, for the ops that move bits or select a value, or whose result needs no rounding.
_FLOAT_OPS = {
    # No values. The mode of EXP is a template argument of its op tag.
    "exp": (P(Op.EXP, 0.0), torch.exp, (-8.0, 8.0), 0.05, 0.01),
    "exp_fast": (P(Op.EXP, 1.0), torch.exp, (-8.0, 8.0), 0.05, 0.05),
    "square": (P(Op.SQUARE), torch.square, (-100.0, 100.0), 0.01, 0.01),
    # A tile() value.
    "relu_max": (P(Op.RELU_MAX, 6.0), lambda x: torch.clamp(x, 0.0, 6.0), (-8.0, 8.0), 0.01, 0.0),
    # init() values: the divisor and its reciprocal. The inputs stay clear of the multiples of 3.
    "fmod": (P(Op.FMOD, 3.0), lambda x: torch.fmod(x, 3.0), (6.5, 8.5), 0.01, 0.01),
}

# The same columns: the other float ops with an op tag (get_quasar_sfpu_op in unary_op_utils.cpp), each on one tile.
# rtol is the bound, so a range keeps the golden clear of the op's roots. SOFTCAP has a tag and is not here: the unary
# op refuses it on Quasar. FILL, the fast GELU, the rounded RDIV and the ops with a 0 or 1 result have their own tests
# below.
_OTHER_FLOAT_OPS = {
    "abs": (P(Op.ABS), torch.abs, (-100.0, 100.0), 0.01, 0.0),
    "neg": (P(Op.NEG), torch.neg, (-100.0, 100.0), 0.01, 0.0),
    "sign": (P(Op.SIGN), torch.sign, (-100.0, 100.0), 0.01, 0.01),
    "recip": (P(Op.RECIP), torch.reciprocal, (0.5, 8.0), 0.01, 0.01),
    "sqrt": (P(Op.SQRT), torch.sqrt, (0.5, 100.0), 0.01, 0.01),
    "rsqrt": (P(Op.RSQRT), torch.rsqrt, (0.5, 100.0), 0.01, 0.01),
    "cbrt": (P(Op.CBRT), lambda x: torch.sgn(x) * torch.abs(x) ** (1.0 / 3), (-100.0, 100.0), 0.01, 0.01),
    "floor": (P(Op.FLOOR), torch.floor, (-8.0, 8.0), 0.01, 0.01),
    "ceil": (P(Op.CEIL), torch.ceil, (-8.0, 8.0), 0.01, 0.01),
    "trunc": (P(Op.TRUNC), torch.trunc, (-8.0, 8.0), 0.01, 0.01),
    "frac": (P(Op.FRAC), torch.frac, (-8.0, 8.0), 0.01, 0.01),
    "round": (P(Op.ROUND, 0.0), torch.round, (-8.0, 8.0), 0.01, 0.01),
    "exp2": (P(Op.EXP2), torch.exp2, (-8.0, 8.0), 0.01, 0.01),
    "expm1": (P(Op.EXPM1), torch.expm1, (0.2, 4.0), 0.01, 0.01),
    "log": (P(Op.LOG), torch.log, (1.5, 100.0), 0.01, 0.01),
    "log_fast": (P(Op.LOG, 1.0), torch.log, (1.5, 100.0), 0.01, 0.01),
    "log10": (P(Op.LOG10), torch.log10, (1.5, 100.0), 0.01, 0.01),
    "log10_fast": (P(Op.LOG10, 1.0), torch.log10, (1.5, 100.0), 0.01, 0.01),
    "log2": (P(Op.LOG2), torch.log2, (1.5, 100.0), 0.01, 0.01),
    "log2_fast": (P(Op.LOG2, 1.0), torch.log2, (1.5, 100.0), 0.01, 0.01),
    "log1p": (P(Op.LOG1P), torch.log1p, (0.2, 8.0), 0.01, 0.01),
    "power_iterative": (P(Op.POWER_ITERATIVE, 3.0), lambda x: x**3, (-4.0, 4.0), 0.01, 0.01),
    "rpow": (P(Op.RPOW, 2.0), lambda x: torch.pow(2.0, x), (-4.0, 4.0), 0.01, 0.01),
    "sin": (P(Op.SIN), torch.sin, (0.2, 2.9), 0.01, 0.01),
    "cos": (P(Op.COS), torch.cos, (-1.3, 1.3), 0.01, 0.01),
    "tan": (P(Op.TAN), torch.tan, (0.2, 1.3), 0.01, 0.01),
    "asin": (P(Op.ASIN), torch.asin, (0.1, 0.9), 0.01, 0.01),
    "acos": (P(Op.ACOS), torch.acos, (-0.9, 0.9), 0.01, 0.01),
    "atan": (P(Op.ATAN), torch.atan, (0.2, 8.0), 0.01, 0.01),
    "sinh": (P(Op.SINH), torch.sinh, (0.2, 4.0), 0.01, 0.01),
    "cosh": (P(Op.COSH), torch.cosh, (-4.0, 4.0), 0.01, 0.01),
    "tanh": (P(Op.TANH), torch.tanh, (0.2, 4.0), 0.01, 0.01),
    "asinh": (P(Op.ASINH), torch.asinh, (0.2, 8.0), 0.01, 0.01),
    "acosh": (P(Op.ACOSH), torch.acosh, (1.2, 8.0), 0.01, 0.01),
    "atanh": (P(Op.ATANH), torch.atanh, (0.1, 0.9), 0.01, 0.01),
    "relu": (P(Op.RELU), torch.relu, (-8.0, 8.0), 0.01, 0.0),
    "relu6": (P(Op.RELU6), F.relu6, (-8.0, 8.0), 0.01, 0.01),
    "relu_min": (P(Op.RELU_MIN, -2.0), lambda x: torch.clamp(x, min=-2.0), (-8.0, 8.0), 0.01, 0.01),
    "leaky_relu": (P(Op.LEAKY_RELU, 0.1), lambda x: F.leaky_relu(x, 0.1), (-8.0, 8.0), 0.01, 0.01),
    "prelu": (P(Op.PRELU_SFPU, 0.25), lambda x: F.leaky_relu(x, 0.25), (-8.0, 8.0), 0.01, 0.01),
    "elu": (P(Op.ELU, 1.0), F.elu, (-8.0, 8.0), 0.01, 0.01),
    "celu": (P(Op.CELU, 1.0), F.celu, (-8.0, 8.0), 0.01, 0.01),
    # The scale, then alpha.
    "selu": (P(Op.SELU, 1.0507, 1.67326), F.selu, (-8.0, 8.0), 0.01, 0.01),
    "gelu": (P(Op.GELU), F.gelu, (-2.0, 4.0), 0.01, 0.01),
    "sigmoid": (P(Op.SIGMOID), torch.sigmoid, (-4.0, 4.0), 0.01, 0.01),
    "hardsigmoid": (P(Op.HARDSIGMOID), F.hardsigmoid, (-8.0, 8.0), 0.01, 0.01),
    "silu": (P(Op.SILU), F.silu, (-4.0, 4.0), 0.02, 0.01),
    "mish": (P(Op.MISH, 0.0), F.mish, (-4.0, 4.0), 0.01, 0.01),
    "mish_fast": (P(Op.MISH, 1.0), F.mish, (-4.0, 4.0), 0.02, 0.01),
    "hardmish": (P(Op.HARDMISH), lambda x: x * torch.clamp(x * 0.5 + 1.0, 0.0, 1.0), (-4.0, 4.0), 0.01, 0.01),
    # beta, then the threshold.
    "softplus": (P(Op.SOFTPLUS, 1.0, 20.0), F.softplus, (-4.0, 8.0), 0.01, 0.01),
    "softsign": (P(Op.SOFTSIGN), F.softsign, (-8.0, 8.0), 0.01, 0.01),
    "softshrink": (P(Op.SOFTSHRINK, 0.5), lambda x: F.softshrink(x, 0.5), (-4.0, 4.0), 0.01, 0.01),
    "hardshrink": (P(Op.HARDSHRINK, 0.5), lambda x: F.hardshrink(x, 0.5), (-4.0, 4.0), 0.01, 0.01),
    "tanhshrink": (P(Op.TANHSHRINK), lambda x: x - torch.tanh(x), (1.0, 4.0), 0.01, 0.01),
    # alpha_p, then alpha_n.
    "xielu": (
        P(Op.XIELU, 0.8, 0.8),
        lambda x: ttnn.get_golden_function(ttnn.xielu)(x, alpha_p=0.8, alpha_n=0.8),
        (-1.5, 4.0),
        0.01,
        0.01,
    ),
    # The threshold, then the value below it.
    "threshold": (P(Op.THRESHOLD, 1.0, 10.0), lambda x: F.threshold(x, 1.0, 10.0), (-4.0, 4.0), 0.01, 0.01),
    "heaviside": (P(Op.HEAVISIDE, 0.5), lambda x: torch.heaviside(x, torch.tensor(0.5)), (-4.0, 4.0), 0.01, 0.01),
    "clamp": (P(Op.CLAMP_TSS, -2.0, 3.0), lambda x: torch.clamp(x, -2.0, 3.0), (-8.0, 8.0), 0.01, 0.01),
    "hardtanh": (P(Op.HARDTANH, -1.0, 1.0), F.hardtanh, (-4.0, 4.0), 0.01, 0.01),
    "maximum": (P(Op.MAXIMUM, 1.5), lambda x: torch.clamp(x, min=1.5), (-8.0, 8.0), 0.01, 0.01),
    "minimum": (P(Op.MINIMUM, 1.5), lambda x: torch.clamp(x, max=1.5), (-8.0, 8.0), 0.01, 0.01),
    "erf": (P(Op.ERF), torch.erf, (0.1, 2.5), 0.01, 0.01),
    "erf_fast": (P(Op.ERF, 1.0), torch.erf, (0.1, 2.5), 0.02, 0.01),
    "erfc": (P(Op.ERFC), torch.erfc, (-2.0, 1.5), 0.01, 0.01),
    "erfinv": (P(Op.ERFINV), torch.erfinv, (0.1, 0.9), 0.01, 0.01),
    "digamma": (P(Op.DIGAMMA), torch.digamma, (2.0, 8.0), 0.01, 0.01),
    # The order, then its scale, (-1)^(order + 1) * order!.
    "polygamma": (P(Op.POLYGAMMA, 1.0, 1.0), lambda x: torch.polygamma(1, x), (1.0, 8.0), 0.01, 0.01),
    "i0": (P(Op.I0), torch.i0, (-4.0, 4.0), 0.01, 0.01),
    "i1": (P(Op.I1), torch.special.i1, (0.2, 4.0), 0.01, 0.01),
    # One fp32 add or multiply: FLOAT32 is held to 1e-6. x - 3 on this range needs no rounding, so it is exact.
    "add_scalar": (P(Op.ADD_UNARY_SFPU, 3.0), lambda x: x + 3.0, (-2.0, 8.0), 0.01, 1e-6),
    "sub_scalar": (P(Op.SUB_UNARY_SFPU, 3.0), lambda x: x - 3.0, (4.0, 12.0), 0.01, 0.0),
    "mul_scalar": (P(Op.MUL_UNARY_SFPU, 3.0), lambda x: x * 3.0, (-8.0, 8.0), 0.01, 1e-6),
    "div_scalar": (P(Op.DIV_UNARY_SFPU, 3.0), lambda x: x / 3.0, (-8.0, 8.0), 0.01, 0.01),
    "rsub_scalar": (P(Op.RSUB, 3.0), lambda x: 3.0 - x, (4.0, 12.0), 0.01, 0.01),
    # The dividend, then the rounding mode: none.
    "rdiv": (P(Op.RDIV, 7.3, 0.0), lambda x: 7.3 / x, (0.5, 8.0), 0.01, 0.01),
    # Negative inputs, where the result takes the divisor's sign and fmod's does not.
    "remainder": (P(Op.REMAINDER, 3.0), lambda x: torch.remainder(x, 3.0), (-8.5, -6.5), 0.01, 0.01),
}

# name -> (op, torch golden): the ops whose result is 1 or 0, on float and on INT32 tiles. The inputs are whole numbers,
# so every compare meets ties.
_COMPARES = {
    "eqz": (P(Op.EQZ), lambda x: x == 0),
    "nez": (P(Op.NEZ), lambda x: x != 0),
    "ltz": (P(Op.LTZ), lambda x: x < 0),
    "gtz": (P(Op.GTZ), lambda x: x > 0),
    "lez": (P(Op.LEZ), lambda x: x <= 0),
    "gez": (P(Op.GEZ), lambda x: x >= 0),
    "eq": (P(Op.UNARY_EQ, 2.0), lambda x: x == 2),
    "ne": (P(Op.UNARY_NE, 2.0), lambda x: x != 2),
    "gt": (P(Op.UNARY_GT, 2.0), lambda x: x > 2),
    "lt": (P(Op.UNARY_LT, 2.0), lambda x: x < 2),
    "ge": (P(Op.UNARY_GE, 2.0), lambda x: x >= 2),
    "le": (P(Op.UNARY_LE, 2.0), lambda x: x <= 2),
    "logical_not": (P(Op.LOGICAL_NOT_UNARY), lambda x: x == 0),
    "signbit": (P(Op.SIGNBIT), lambda x: x < 0),
}

# The same columns: the float classes. Their inputs also hold both infinities and a NaN.
_FLOAT_CLASSES = {
    "isfinite": (P(Op.ISFINITE), torch.isfinite),
    "isinf": (P(Op.ISINF), torch.isinf),
    "isposinf": (P(Op.ISPOSINF), torch.isposinf),
    "isneginf": (P(Op.ISNEGINF), torch.isneginf),
    "isnan": (P(Op.ISNAN), torch.isnan),
}

# name -> (op, torch golden)
_INT32_OPS = {
    "abs": (P(Op.ABS_INT32), torch.abs),
    "neg": (P(Op.NEG), torch.neg),
    "relu": (P(Op.RELU), torch.relu),
    # A tile() value.
    "relu_min": (P(Op.RELU_MIN, -100.0), lambda x: torch.clamp(x, min=-100)),
    "maximum": (P(Op.MAXIMUM, 100.0), lambda x: torch.clamp(x, min=100)),
    "minimum": (P(Op.MINIMUM, 100.0), lambda x: torch.clamp(x, max=100)),
    "add": (P(Op.ADD_UNARY_SFPU, 77.0), lambda x: x + 77),
    "sub": (P(Op.SUB_UNARY_SFPU, 77.0), lambda x: x - 77),
    "rsub": (P(Op.RSUB, 77.0), lambda x: 77 - x),
    "bitwise_not": (P(Op.BITWISE_NOT), torch.bitwise_not),
    "bitwise_and": (P(Op.BITWISE_AND, 255.0), lambda x: x & 255),
    "bitwise_or": (P(Op.BITWISE_OR, 255.0), lambda x: x | 255),
    "bitwise_xor": (P(Op.BITWISE_XOR, 255.0), lambda x: x ^ 255),
    "left_shift": (P(Op.LEFT_SHIFT, 3.0), lambda x: x << 3),
    "right_shift": (P(Op.RIGHT_SHIFT, 3.0), lambda x: x >> 3),
    "fill": (P(Op.FILL, 7.0), lambda x: torch.full_like(x, 7)),
}

# name -> (op chain, torch golden, input range, rtol, SfpuOps in the chain text, Dest loans in it)
_CHAINS = {
    # Two SfpuOps share one Dest loan.
    "exp_square": ([P(Op.EXP, 1.0), P(Op.SQUARE)], lambda x: torch.square(torch.exp(x)), (-4.0, 4.0), 0.1, 2, 1),
    "exp_accurate_square": (
        [P(Op.EXP, 0.0), P(Op.SQUARE)],
        lambda x: torch.square(torch.exp(x)),
        (-4.0, 4.0),
        0.1,
        2,
        1,
    ),
    # Three SfpuOps share one Dest loan.
    "square_recip_exp": (
        [P(Op.SQUARE), P(Op.RECIP), P(Op.EXP, 1.0)],
        lambda x: torch.exp(torch.reciprocal(torch.square(x))),
        (0.5, 4.0),
        0.05,
        3,
        1,
    ),
    # The chain of ttnn.sigmoid in AccurateWithFastExp mode: four SfpuOps, one with a tile() value.
    "sigmoid": (
        [P(Op.NEG), P(Op.EXP, 1.0), P(Op.ADD_UNARY_SFPU, 1.0), P(Op.RECIP)],
        torch.sigmoid,
        (-8.0, 8.0),
        0.05,
        4,
        1,
    ),
    # POWER has no op tag: its *_tile call runs between two Dest loans.
    "square_power_relu_max": (
        [P(Op.SQUARE), P(Op.POWER, 1.5), P(Op.RELU_MAX, 2.0)],
        lambda x: torch.clamp(torch.pow(torch.square(x), 1.5), 0.0, 2.0),
        (0.5, 1.5),
        0.05,
        2,
        2,
    ),
}


def _input(shape, dtype, low, high):
    # BFLOAT16 values are exact in bfloat16. FLOAT32 values keep their full mantissa on every other row, which a 16-bit
    # path would cut; the rows between stay exact in bfloat16, so the rounding ops still meet ties.
    values = torch.empty(shape, dtype=torch.float32).uniform_(low, high)
    exact = values.to(torch.bfloat16).float()
    if dtype == ttnn.float32:
        exact[..., 1::2, :] = values[..., 1::2, :]
    return exact.to(_TORCH_DTYPE[dtype])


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


def _check(golden, result, rtol):
    result = ttnn.to_torch(result).to(torch.float32)
    golden = golden.to(torch.float32)
    assert torch.isfinite(result).all(), "the op returned a non-finite value for a finite golden"
    assert_with_pcc(golden, result, 0.999)
    torch.testing.assert_close(result, golden, rtol=rtol, atol=1e-6 if rtol else 0.0)


def _kernels_logged():
    """(JIT directory, source) of each kernel this process has compiled, in order, from the inspector's kernels.yaml."""
    bound_kernel_sources()  # asserts that the file is this process's
    lines = [ln.strip().removeprefix("- ") for ln in INSPECTOR_YAML.read_text().splitlines()]
    paths = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("path:")]
    sources = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("source:")]
    assert len(paths) == len(sources), f"kernels.yaml names {len(paths)} paths and {len(sources)} sources"
    return list(zip(paths, sources))


def _run_on(device, route, run, sfpu_ops=None, loans=None):
    """Run `run()` as a fresh program and check that its unary compute kernel took `route` (SrcS or Dest).

    With `sfpu_ops` and `loans`, the chain text must hold that many SfpuOps and that many Dest loans.
    """
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    before = len(_kernels_logged())
    result = run()
    computes = [path for path, source in _kernels_logged()[before:] if "/unary/device/kernels/compute/" in source]
    assert len(computes) == 1, f"the op compiled {len(computes)} unary compute kernels: {computes}"
    defines = (pathlib.Path(computes[0]) / "defines_generated.h").read_text()
    assert "SfpuReg::Dest" in defines, "the kernel's chain names no SfpuOp"
    ran = "SrcS" if "#define SFPU_ROUTE_SRCS" in defines else "Dest"
    assert ran == route, f"the op ran on the {ran} route, the test expects {route}"
    if sfpu_ops is not None:
        assert defines.count(">::tile(") == sfpu_ops, f"the chain text holds {defines.count('>::tile(')} SfpuOps"
        assert defines.count("tile_regs_borrow<") == loans, f"it holds {defines.count('tile_regs_borrow<')} Dest loans"
    return result


def _l1_block_sharded(device, shape):
    # One shard of whole tiles per core of a 2x2 grid, or of the device's grid where that is smaller: a fixed grid has
    # no L1 bank on a one-cluster emulator.
    device_grid = device.compute_with_storage_grid_size()
    cols, rows = min(2, device_grid.x), min(2, device_grid.y)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rows - 1))})
    shard_spec = ttnn.ShardSpec(grid, [shape[-2] // rows, shape[-1] // cols], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)


# ---- a lone float op on interleaved tensors: the SrcS route ----


def _check_lone_op(device, row, dtype, shape):
    op, golden, (low, high), rtol_bf16, rtol_fp32 = row
    torch.manual_seed(0)
    values = _input(shape, dtype, low, high)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.unary_chain(tensor, [op]))
    _check(golden(values.float()), result, rtol=rtol_bf16 if dtype == ttnn.bfloat16 else rtol_fp32)


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("name", _FLOAT_OPS)
def test_lone_op(device, name, dtype, shape):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    _check_lone_op(device, _FLOAT_OPS[name], dtype, shape)


_OTHER_OP_DTYPES = [(name, dtype) for name in _OTHER_FLOAT_OPS for dtype in _DTYPES]


@pytest.mark.parametrize(
    "name, dtype",
    _OTHER_OP_DTYPES,
    ids=[f"{name}-{_DTYPE_IDS[_DTYPES.index(dtype)]}" for name, dtype in _OTHER_OP_DTYPES],
)
def test_other_lone_op(device, name, dtype):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    _check_lone_op(device, _OTHER_FLOAT_OPS[name], dtype, _SHAPES[1])


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_gelu_fast(device, dtype):
    """The fast GELU is a table of six segments: it runs on SrcS and stays within 0.03 of gelu."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPES[1], dtype, -2.0, 4.0)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.unary_chain(tensor, [P(Op.GELU, 1.0)]))
    # The largest distance measured on the emulator is 0.024.
    torch.testing.assert_close(ttnn.to_torch(result).float(), F.gelu(values.float()), rtol=0.0, atol=0.03)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("mode, golden", [(1.0, torch.trunc), (2.0, torch.floor)], ids=["trunc", "floor"])
def test_rdiv_rounded(device, mode, golden, dtype):
    """A rounded 7.3 / x runs on SrcS and matches torch on every element.

    The quotients are negative, where trunc and floor differ, and stay about a quarter clear of the whole numbers: the
    BFLOAT16 kernel rounds the reciprocal to BFLOAT16 before the multiply, which moves a quotient by up to 0.4%.
    """
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    quotients = -(torch.randint(1, 12, _SHAPES[1]) + torch.empty(_SHAPES[1]).uniform_(0.25, 0.75))
    values = (7.3 / quotients).to(torch.bfloat16).to(_TORCH_DTYPE[dtype])
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.unary_chain(tensor, [P(Op.RDIV, 7.3, mode)]))
    assert torch.equal(ttnn.to_torch(result).float(), golden(7.3 / values.float()))


def _whole_numbers(shape, torch_dtype):
    # -4 to 4, each many times.
    return torch.randint(-4, 5, shape).to(torch_dtype)


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("name", [*_COMPARES, *_FLOAT_CLASSES])
def test_lone_compare(device, name, dtype):
    """A lone op with a 1 or 0 result runs on SrcS and matches torch on every element."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    op, golden = (_COMPARES | _FLOAT_CLASSES)[name]
    torch.manual_seed(0)
    values = _whole_numbers(_SHAPES[1], _TORCH_DTYPE[dtype])
    if name in _FLOAT_CLASSES:
        values[..., 0::8] = torch.inf
        values[..., 1::8] = -torch.inf
        values[..., 2::8] = torch.nan
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.unary_chain(tensor, [op]))
    assert torch.equal(ttnn.to_torch(result).float(), golden(values).float())


# ---- exp and square on every bfloat16 value of their range ----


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
        actual = ttnn.to_torch(result).to(torch.float32)
        assert torch.isfinite(actual).all(), "exp returned a non-finite value for a finite golden"
        torch.testing.assert_close(actual, golden, rtol=0.01, atol=0.0)
    else:
        # The hardware table on a 16-bit result (both modes), and accurate exp on a 32-bit result.
        torch_dtype = _TORCH_DTYPE[dtype]
        assert_with_ulp(
            expected_result=golden.to(torch_dtype),
            actual_result=ttnn.to_torch(result).to(torch_dtype),
            ulp_threshold=1,
        )


# Accurate exp on a 32-bit result returns -inf for the bfloat16 values of this band (#70958): the 32-bit
# subtraction in the kernel's _sfpu_round_to_nearest_int32_ wraps there. Left out until the kernel is fixed.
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
    """The tile() value of a SrcS op is a run-time argument: a second value runs the first value's program."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    entries = []
    for threshold in (6.0, 2.0):
        values = _input(_SHAPES[0], ttnn.bfloat16, -8.0, 8.0)
        tensor = _to_device(values, ttnn.bfloat16, device)
        run = lambda: ttnn.unary_chain(tensor, [P(Op.RELU_MAX, threshold)])
        # The first value builds the program, on SrcS.
        result = run() if entries else _run_on(device, "SrcS", run)
        _check(torch.clamp(values.float(), 0.0, threshold), result, rtol=0.01)
        entries.append(device.num_program_cache_entries())
    assert entries[1] == entries[0], f"the second call added {entries[1] - entries[0]} program cache entries"


def test_square_fp32_to_bf16_output(device):
    """A FLOAT32 input with a BFLOAT16 output: packer 1 narrows the 32-bit SrcS tile."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPES[0], ttnn.float32, -100.0, 100.0)
    output = _to_device(torch.zeros(_SHAPES[0]), ttnn.bfloat16, device)
    tensor = _to_device(values, ttnn.float32, device)
    _run_on(device, "SrcS", lambda: ttnn.square(tensor, output_tensor=output))
    _check(torch.square(values.float()), output, rtol=0.01)


# ---- the Dest route ----


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("name", _CHAINS)
def test_chain(device, name, dtype):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    chain, golden, (low, high), rtol, sfpu_ops, loans = _CHAINS[name]
    torch.manual_seed(0)
    values = _input(_SHAPES[0], dtype, low, high)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, chain), sfpu_ops, loans)
    _check(golden(values.float()), result, rtol=rtol)


@pytest.mark.parametrize("name", _INT32_OPS)
def test_int32_op(device, name):
    """A lone INT32 op runs on Dest."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    op, golden = _INT32_OPS[name]
    torch.manual_seed(0)
    values = torch.randint(-1000, 1000, _SHAPES[0], dtype=torch.int32)
    tensor = _to_device(values, ttnn.int32, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, [op]))
    assert torch.equal(ttnn.to_torch(result), golden(values))


@pytest.mark.parametrize("name", _COMPARES)
def test_int32_compare(device, name):
    """A lone INT32 op with a 1 or 0 result runs on Dest."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    op, golden = _COMPARES[name]
    torch.manual_seed(0)
    values = _whole_numbers(_SHAPES[1], torch.int32)
    tensor = _to_device(values, ttnn.int32, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, [op]))
    assert torch.equal(ttnn.to_torch(result), golden(values).to(torch.int32))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_fill(device, dtype):
    """A lone float FILL runs on Dest: it has no input for the SFPU pipeline to unpack."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPES[1], dtype, -8.0, 8.0)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, [P(Op.FILL, 2.5)]))
    assert torch.equal(ttnn.to_torch(result).float(), torch.full(_SHAPES[1], 2.5))


@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("name", ["exp_fast", "square"])
def test_lone_op_sharded(device, name, dtype):
    """A lone op on L1 block-sharded tensors runs on Dest."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    op, golden, _, rtol_bf16, rtol_fp32 = _FLOAT_OPS[name]
    torch.manual_seed(0)
    shape = (1, 1, 128, 128)
    values = _input(shape, dtype, -4.0, 4.0)
    tensor = _to_device(values, dtype, device, memory_config=_l1_block_sharded(device, shape))
    result = _run_on(device, "Dest", lambda: ttnn.unary_chain(tensor, [op]))
    _check(golden(values.float()), result, rtol=rtol_bf16 if dtype == ttnn.bfloat16 else rtol_fp32)


def test_square_bf16_to_fp32_output(device):
    """A BFLOAT16 input with a FLOAT32 output runs on Dest: packer 1 cannot widen a 16-bit SrcS tile."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPES[0], ttnn.bfloat16, -100.0, 100.0)
    output = _to_device(torch.zeros(_SHAPES[0]), ttnn.float32, device)
    tensor = _to_device(values, ttnn.bfloat16, device)
    _run_on(device, "Dest", lambda: ttnn.square(tensor, output_tensor=output))
    _check(torch.square(values.float()), output, rtol=0.01)
