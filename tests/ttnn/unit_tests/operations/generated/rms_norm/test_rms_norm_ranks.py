# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ranks 1 to 3 and 5 and above: every dimension before the last two is a batch dimension, so a rank-3 input [B, H, W]
is B images of H rows, each padded to a whole number of tile-rows on its own. A rank-1 input is one row (one tile-row,
H padded to 32); the leading dimensions of an input of rank 5 or more are batch.

  * structure (host): tile-rows are counted per image (buffer pages / Wt), so (8, 24, 42) is 8 tile-rows, not
    ceil(8 * 24 / 32) = 6; a rank-2 input is one image;
  * values on every path a rank-2 or rank-3 input can take: rows resident and streamed, the interleaved W split (one
    tile-row), width- and block-sharded; H and W padded and not;
  * one device session: a rank-3 call after a rank-2 one, and before a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    memory_config_for,
    pcc as pcc_of,
    program_config_for,
    reference,
)

TILE = ttnn.TILE_LAYOUT


@pytest.fixture
def regime(monkeypatch):
    def set_regime(name):
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", name)

    return set_regime


def _run(device, shape, placement, eps=1e-6):
    tx = torch.randn(shape, dtype=torch.bfloat16)
    tg = torch.randn(shape[-1], dtype=torch.bfloat16)
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(tx, layout=TILE, device=device, memory_config=config)
    g = ttnn.from_torch(tg, layout=TILE, device=device)
    pc = program_config_for(x) if placement in ("width", "block") else None
    mc = x.memory_config() if placement in ("width", "block") else None
    y = rms_norm(x, epsilon=eps, weight=g, memory_config=mc, program_config=pc)
    assert list(y.shape) == list(shape)
    out = ttnn.to_torch(y)
    pcc = pcc_of(out, reference(tx, eps, weight=tg))
    assert pcc > 0.999, f"{shape} {placement}: PCC {pcc}"
    return y


@pytest.mark.parametrize(
    "shape,tile_rows",
    [
        ((8, 24, 42), 8),  # 24 rows per image: each image's last tile-row padded on its own
        ((1, 17, 128), 1),
        ((4, 128, 512), 16),
        ((2, 32, 127), 2),
        ((17, 64), 1),
        ((512, 1024), 16),
        ((64,), 1),  # rank 1: one row
        ((50,), 1),
        ((2, 1, 1, 32, 64), 2),  # rank 5
        ((1, 2, 1, 2, 17, 50), 4),  # rank 6: 4 images of 17 rows, each padded on its own
    ],
)
def test_tile_rows_per_image(device, shape, tile_rows):
    x = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), layout=TILE, device=device)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    blocking = artifacts.select_blocking(x, None, out)
    # The rows path holds the call's tile-rows; the W split one combine group per tile-row.
    rows = len(blocking.groups) if blocking.regime == "split" else blocking.num_rows
    assert rows == tile_rows, f"{shape}: {rows} tile-rows, expected {tile_rows} (regime {blocking.regime})"


@pytest.mark.parametrize(
    "shape,placement,forced",
    [
        ((8, 24, 42), "DRAM", None),
        ((8, 24, 42), "DRAM", "streamed"),
        ((2, 32, 127), "L1", None),
        ((4, 128, 512), "L1", "resident"),
        ((17, 64), "DRAM", None),
        ((128, 512), "L1", "streamed"),
        ((32, 5120), "DRAM", None),  # one tile-row: the W split
        ((1, 32, 4096), "L1", None),
        ((8, 24, 42), "width", None),
        ((4, 128, 512), "block", None),
        ((64, 256), "width", None),
        ((128, 512), "block", None),
        ((64,), "DRAM", None),  # rank 1
        ((50,), "L1", None),
        ((4096,), "DRAM", None),  # rank 1, one wide tile-row
        ((50,), "width", None),
        ((64,), "block", None),
        ((2, 1, 1, 32, 64), "DRAM", None),  # rank 5
        ((2, 1, 1, 32, 64), "L1", "streamed"),
        ((2, 1, 1, 32, 64), "block", None),
        ((1, 2, 1, 2, 17, 50), "DRAM", None),  # rank 6
        ((1, 2, 1, 2, 17, 50), "width", None),
        ((2, 1, 3, 1, 64, 128), "L1", "resident"),
    ],
    ids=lambda v: "x".join(map(str, v)) if isinstance(v, tuple) else str(v),
)
def test_values(device, regime, shape, placement, forced):
    if forced is not None:
        regime(forced)
    _run(device, shape, placement)


def test_one_session(device):
    """A rank-3 call after a rank-2 one, and before a tt-metal program (to_layout)."""
    _run(device, (17, 64), "DRAM")
    y = _run(device, (8, 24, 42), "L1")
    back = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
    assert list(back.shape) == [8, 24, 42]


def test_one_session_rank_1_and_6(device):
    """A rank-6 call after a rank-1 one, and before a tt-metal program (to_layout)."""
    _run(device, (50,), "DRAM")
    y = _run(device, (1, 2, 1, 2, 17, 50), "L1")
    back = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
    assert list(back.shape) == [1, 2, 1, 2, 17, 50]
