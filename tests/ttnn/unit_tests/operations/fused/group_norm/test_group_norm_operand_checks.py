# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
The operand checks ttnn.group_norm runs before it plans or launches.

  * input, weight and bias must be allocated tensors on one device; output_tensor too.
  * a TILE operand must use 32x32 tiles: the planner and the CB page sizes assume them.
  * a caller's output_tensor on the sharded-to-interleaved fallback is checked against the output spec like any other
    (it is copied into, so the launch alone would never see it).

The input, weight and bias checks run in the planner (group_norm_plan) too, so each is asserted through both.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import EPS, group_norm_plan

pytestmark = pytest.mark.use_module_device

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED

SHAPE, G = (1, 1, 64, 64), 4


def _run_group_norm(x, **kwargs):
    return ttnn.group_norm(x, G, epsilon=EPS, **kwargs)


def _run_plan(x, **kwargs):
    return group_norm_plan(x, G, epsilon=EPS, **kwargs)


# What check_support calls the operands the caller passes as weight and bias.
OPERAND = {"weight": "gamma", "bias": "beta"}

on_each_entry = pytest.mark.parametrize("run", [_run_group_norm, _run_plan], ids=["group_norm", "plan"])


def _device_input(device):
    return ttnn.from_torch(torch.randn(SHAPE), dtype=BF16, layout=TILE, device=device, memory_config=DRAM)


def _affine(device=None, tile=None):
    return ttnn.from_torch(
        torch.randn(1, 1, 1, SHAPE[-1]),
        dtype=BF16,
        layout=TILE if tile else RM,
        tile=tile,
        device=device,
        memory_config=DRAM if device is not None else None,
    )


@on_each_entry
def test_host_input_refused(device, run, expect_error):
    host_x = ttnn.from_torch(torch.randn(SHAPE), dtype=BF16, layout=TILE)
    with expect_error(ValueError, "input must be an allocated device tensor"):
        run(host_x)


@on_each_entry
@pytest.mark.parametrize("name", ["weight", "bias"])
def test_host_affine_refused(device, run, name, expect_error):
    with expect_error(ValueError, f"{OPERAND[name]} must be an allocated tensor on the input's device"):
        run(_device_input(device), **{name: _affine()})


@on_each_entry
@pytest.mark.parametrize("name", ["input", "weight", "bias"])
def test_non_32x32_tile_refused(device, run, name, expect_error):
    tile = ttnn.Tile((16, 32))
    x = _device_input(device)
    kwargs = {}
    if name == "input":
        x = ttnn.from_torch(torch.randn(SHAPE), dtype=BF16, layout=TILE, tile=tile, device=device, memory_config=DRAM)
    else:
        kwargs[name] = _affine(device, tile=tile)
    with expect_error(ValueError, f"{OPERAND.get(name, name)} must use 32x32 tiles, got 16x32"):
        run(x, **kwargs)


def test_host_output_tensor_refused(device, expect_error):
    host_out = ttnn.from_torch(torch.zeros(SHAPE), dtype=BF16, layout=TILE)
    with expect_error(RuntimeError, "output_tensor must be an allocated tensor on the input's device"):
        ttnn.group_norm(_device_input(device), G, epsilon=EPS, output_tensor=host_out)


def test_sharded_fallback_output_tensor_dtype_refused(device, expect_error):
    """ROW_MAJOR shard sticks padded to the L1 alignment (4 bf16 channels are 8 B) run through the interleaved op on a
    DRAM copy; an output_tensor with another dtype is refused rather than cast into."""
    shape = (1, 1, 1024, 4)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    spec = ttnn.ShardSpec(cores, [128, 4], ttnn.ShardOrientation.ROW_MAJOR)
    mem = ttnn.MemoryConfig(HEIGHT, ttnn.BufferType.L1, spec)
    tt_x = ttnn.from_torch(torch.randn(shape), dtype=BF16, layout=RM, device=device, memory_config=mem)
    assert group_norm_plan(tt_x, 1, epsilon=EPS, inplace=False)["sharded_fallback"]
    out = ttnn.from_torch(torch.zeros(shape), dtype=F32, layout=RM, device=device, memory_config=mem)
    with expect_error(RuntimeError, "output_tensor dtype"):
        ttnn.group_norm(tt_x, 1, epsilon=EPS, inplace=False, output_tensor=out)
