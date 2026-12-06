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
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "SFPU op types run on Quasar only"

_TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
_DTYPES = [ttnn.bfloat16, ttnn.float32]
_DTYPE_IDS = ["bf16", "fp32"]
# Many tiles, and one tile.
_SHAPES = [(1, 1, 256, 320), (1, 1, 32, 32)]


def _input(shape, dtype, low, high):
    # Values that are exact in bfloat16.
    values = torch.empty(shape, dtype=torch.float32).uniform_(low, high)
    return values.to(torch.bfloat16).to(_TORCH_DTYPE[dtype])


def _to_device(values, dtype, device, memory_config=None):
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _check(golden, result, rtol):
    result = ttnn.to_torch(result).to(torch.float32)
    golden = golden.to(torch.float32)
    assert torch.isfinite(result).all(), "the op returned a non-finite value for a finite golden"
    assert_with_pcc(golden, result, 0.999)
    torch.testing.assert_close(result, golden, rtol=rtol, atol=1e-6)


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
    return result


def _l1_block_sharded(device, shape):
    # One shard of whole tiles per core of a 2x2 grid.
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    shard_spec = ttnn.ShardSpec(grid, [shape[-2] // 2, shape[-1] // 2], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)


# ---- a lone op on interleaved tensors of one dtype: the SrcS route ----


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("fast", [False, True], ids=["accurate", "fast"])
def test_exp(device, shape, dtype, fast):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(shape, dtype, -8.0, 8.0)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.exp(tensor, fast_and_approximate_mode=fast))
    # Accurate exp on a 16-bit register is the same hardware table as the fast mode.
    _check(torch.exp(values.float()), result, rtol=0.05 if fast or dtype == ttnn.bfloat16 else 0.01)


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
def test_square(device, shape, dtype):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(shape, dtype, -100.0, 100.0)
    tensor = _to_device(values, dtype, device)
    result = _run_on(device, "SrcS", lambda: ttnn.square(tensor))
    _check(torch.square(values.float()), result, rtol=0.01)


def test_program_cache_reuse(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    entries = []
    for _ in range(2):
        values = _input(_SHAPES[0], ttnn.bfloat16, -8.0, 8.0)
        result = ttnn.exp(_to_device(values, ttnn.bfloat16, device), fast_and_approximate_mode=True)
        _check(torch.exp(values.float()), result, rtol=0.05)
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
def test_sigmoid_chain(device, dtype):
    """NEG, EXP, ADD_UNARY_SFPU, RECIP: the exp op type between *_tile ops."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    values = _input(_SHAPES[0], dtype, -8.0, 8.0)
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
    values = _input(_SHAPES[0], dtype, -4.0, 4.0)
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
    values = _input(_SHAPES[0], dtype, 0.5, 4.0)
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
    values = _input(_SHAPES[0], ttnn.bfloat16, -100.0, 100.0)
    output = _to_device(torch.zeros(_SHAPES[0]), ttnn.float32, device)
    tensor = _to_device(values, ttnn.bfloat16, device)
    _run_on(device, "Dest", lambda: ttnn.square(tensor, output_tensor=output))
    _check(torch.square(values.float()), output, rtol=0.01)
