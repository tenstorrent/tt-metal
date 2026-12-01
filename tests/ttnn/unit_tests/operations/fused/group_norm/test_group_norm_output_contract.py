# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
What ttnn.group_norm derives on its own instead of taking it as an argument.

  * group membership: derived from num_groups alone; with HW % 32 != 0, whatever the TILE pad rows hold must not
    change the output.
  * output dtype: always the input dtype.
  * output layout: TILE for a TILE interleaved input; the input's layout for a block-sharded input.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import EPS, block_shard_memory_config

pytestmark = pytest.mark.use_module_device

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _affine(C):
    torch.manual_seed(1)
    return torch.randn(C).to(torch.bfloat16), torch.randn(C).to(torch.bfloat16)


def _run(device, tt_x, num_groups, gamma, beta):
    C = gamma.numel()
    tt_g = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tt_b = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    return ttnn.group_norm(tt_x, num_groups, weight=tt_g, bias=tt_b, epsilon=EPS)


def _tile_input_with_pad(device, x, pad_fill):
    """TILE tensor of logical shape x.shape whose pad rows (HW up to a multiple of 32) hold pad_fill."""
    N, _, HW, C = x.shape
    Hp = -(-HW // 32) * 32
    xp = torch.full((N, 1, Hp, C), pad_fill, dtype=x.dtype)
    xp[:, :, :HW, :] = x
    tt_x = ttnn.from_torch(xp, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    tt_x = ttnn.reshape(tt_x, [N, 1, HW, C], [N, 1, Hp, C])
    assert tuple(tt_x.shape) == (N, 1, HW, C)
    return tt_x


@pytest.mark.parametrize(
    "shape, num_groups",
    [
        pytest.param((1, 1, 200, 1024), 32, id="hw200"),
        pytest.param((2, 1, 80, 1024), 32, id="n2_hw80"),
    ],
)
def test_pad_rows_ignored(device, shape, num_groups):
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])

    # Keyed by name: float("nan") != float("nan"), so a nan key cannot be looked up again.
    fills = {"zero": 0.0, "1e4": 1.0e4, "nan": float("nan")}
    outs = {
        name: ttnn.to_torch(_run(device, _tile_input_with_pad(device, x, fill), num_groups, gamma, beta))
        for name, fill in fills.items()
    }
    for name in ("1e4", "nan"):
        assert torch.equal(outs["zero"], outs[name]), f"pad rows holding {fills[name]} changed the output"


@pytest.mark.parametrize("dtype", [BF16, F32, B8], ids=["bf16", "fp32", "bf8b"])
def test_output_dtype_is_input_dtype(device, dtype):
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 64, 256), 8
    tt_x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=TILE, device=device, memory_config=DRAM)
    out = ttnn.group_norm(tt_x, num_groups, epsilon=EPS)
    assert out.dtype == dtype


def test_output_layout_dram(device):
    """Interleaved: a TILE input gives a TILE output."""
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 256, 512), 32
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    out = _run(device, tt_x, num_groups, gamma, beta)
    assert out.layout == TILE


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_output_layout_sharded(device, layout):
    """Block sharded: the output keeps the input layout."""
    torch.manual_seed(0)
    shape, num_groups, grid = (1, 1, 256, 640), 32, (4, 4)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])
    mem = block_shard_memory_config(shape, grid, layout=layout, dtype=BF16, device=device)
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=mem)
    out = _run(device, tt_x, num_groups, gamma, beta)
    assert out.layout == layout
