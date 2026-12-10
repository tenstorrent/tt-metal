# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A tile-layout weight: `[W]` or `[1, 1, 1, W]` in tile layout, in DRAM or L1, beside an interleaved and a
width-sharded input. The weight reader reads its tile pages whole (gamma[j] = weight.reshape(-1)[j]), whose row 0 the
row broadcast reads."""

import pytest
import torch

import ttnn
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    assert_close,
    reference,
    sharded_memory_config,
)


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _tile_weight(device, width, rank, buffer):
    """A tile-layout weight: [W] or [1, 1, 1, W]."""
    tg = torch.randn(width, dtype=torch.bfloat16)
    shape = (width,) if rank == 1 else (1, 1, 1, width)
    g = ttnn.from_torch(
        tg.reshape(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if buffer == "L1" else ttnn.DRAM_MEMORY_CONFIG,
    )
    return tg, g


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("weight_buffer", ["DRAM", "L1"])
@pytest.mark.parametrize("rank", [1, 4], ids=["tile1", "tile4"])
@pytest.mark.parametrize(
    "shape,x_buffer",
    [((1, 1, 64, 96), "DRAM"), ((1, 1, 32, 2048), "L1"), ((4, 8, 47, 256), "DRAM"), ((1, 1, 128, 4096), "DRAM")],
    ids=["64x96", "llama_l1", "h47_batched", "128x4096"],
)
def test_tile_weight_interleaved(device, shape, x_buffer, rank, weight_buffer, fp32):
    torch.manual_seed(0)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        tx,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if x_buffer == "L1" else ttnn.DRAM_MEMORY_CONFIG,
    )
    tg, g = _tile_weight(device, shape[-1], rank, weight_buffer)
    out = rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=_config(fp32))
    assert memory_axes(out) == memory_axes(x)
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("shape", [(1, 1, 64, 96), (1, 1, 32, 2048), (1, 1, 32, 2560)], ids=["64x96", "llama", "qwen"])
def test_tile_weight_width_sharded(device, shape, fp32):
    """Each core reads only its column slice of the weight's tile pages."""
    torch.manual_seed(1)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    config = sharded_memory_config("width", shape, ttnn.TILE_LAYOUT, device)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    tg, g = _tile_weight(device, shape[-1], 4, "DRAM")
    out = rms_norm(x, epsilon=1e-6, weight=g, memory_config=x.memory_config(), compute_kernel_config=_config(fp32))
    assert out.memory_config() == x.memory_config()
    assert_close(ttnn.to_torch(out), reference(tx, 1e-6, weight=tg))


@pytest.mark.parametrize("row_read", [False, True], ids=["whole_page", "row_read"])
@pytest.mark.parametrize("weight_buffer", ["DRAM", "L1"])
@pytest.mark.parametrize("sharded", [False, True], ids=["interleaved", "width"])
def test_tile_weight_read_forms(device, monkeypatch, row_read, weight_buffer, sharded):
    """Both settings of the GAMMA_TILE_ROW_READ knob: whole tile pages, or row 0 of faces 0 and 1 only."""
    monkeypatch.setattr(artifacts, "GAMMA_TILE_ROW_READ", row_read)
    shape = (1, 1, 64, 256)
    torch.manual_seed(2)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    config = sharded_memory_config("width", shape, ttnn.TILE_LAYOUT, device) if sharded else ttnn.DRAM_MEMORY_CONFIG
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    tg, g = _tile_weight(device, shape[-1], 4, weight_buffer)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))


def test_tile_weight_narrower_refused(device, expect_error):
    """A tile weight whose padded width is not the input's is refused."""
    x = ttnn.from_torch(torch.randn(1, 1, 32, 64, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(torch.randn(1, 1, 1, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(ValueError, "a tile-layout `weight` must be one row of W = 64 values"):
        rms_norm(x, weight=g)


@pytest.mark.parametrize("row_read", [False, True], ids=["whole_page", "row_read"])
def test_tile_weight_session(device, monkeypatch, row_read):
    """One device session: the tile weight made on the device by tt-metal's to_layout (a program before ours), the
    tile-weight rms_norm, then tt-metal's to_layout of the result (a program after ours), then rms_norm again."""
    monkeypatch.setattr(artifacts, "GAMMA_TILE_ROW_READ", row_read)
    shape = (1, 1, 4096, 128)
    torch.manual_seed(4)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 1, shape[-1], dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.to_layout(
        ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device), ttnn.TILE_LAYOUT
    )
    out = rms_norm(x, epsilon=1e-5, weight=g)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
    assert_close(got, reference(tx, 1e-5, weight=tg))
    assert_close(ttnn.to_torch(rms_norm(x, epsilon=1e-5, weight=g)), reference(tx, 1e-5, weight=tg))
