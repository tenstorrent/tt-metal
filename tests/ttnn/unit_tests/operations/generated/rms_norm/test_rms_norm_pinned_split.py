# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The split of a call by name (SPLIT_REGIMES), and the switch that pins one (PINNED_SPLIT).

  * the name of the split the op picks, on every regime;
  * a split pinned through PINNED_SPLIT is the program the op runs, with correct values; `select_blocking(split=)`
    answers for a split without pinning it;
  * a split that cannot take the call is refused with ValueError, by the selection and by the op.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import planned_output

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    assert_close,
    memory_config_for,
    program_config_for,
    reference,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _inputs(device, shape, where="DRAM", seed=0):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        tx,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config_for(device, shape, where),
    )
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
    return tx, tg, x, g


def _kwargs(x, g):
    sharded = artifacts.is_sharded(x)
    return {
        "epsilon": 1e-5,
        "weight": g,
        "memory_config": x.memory_config() if sharded else None,
        "program_config": program_config_for(x) if sharded else None,
    }


@pytest.fixture
def pinned(monkeypatch):
    def pin(split):
        monkeypatch.setattr(artifacts, "PINNED_SPLIT", split)

    yield pin
    artifacts.PINNED_SPLIT = None


def test_no_split_pinned_by_default():
    assert artifacts.PINNED_SPLIT is None


@pytest.mark.parametrize(
    "shape, where, split",
    [
        ((1, 1, 128, 256), "DRAM", "rows-resident"),
        ((1, 1, 32, 128), "L1", "rows-resident"),
        ((1, 1, 32, 2048), "DRAM", "width-split-combine"),
        ((1, 1, 32, 2048), "width", "sharded-width"),
        ((1, 1, 64, 2048), "block", "sharded-block"),
    ],
)
def test_name_of_the_pick(device, shape, where, split):
    """The split the op builds unpinned, by name."""
    _, _, x, g = _inputs(device, shape, where)
    kwargs = _kwargs(x, g)
    blocking = artifacts.select_blocking(x, g, planned_output(x, kwargs["memory_config"], kwargs["program_config"]))
    assert split == artifacts.split_name(blocking, x)


@pytest.mark.parametrize(
    "shape, where, split, regime",
    [
        ((1, 1, 128, 256), "DRAM", "rows-streamed", "streamed"),
        ((1, 1, 32, 2048), "DRAM", "rows-resident", "resident"),
        ((1, 1, 128, 256), "DRAM", "rows-resident+gamma-multicast", "resident"),
        ((1, 1, 128, 256), "L1", "rows-streamed+gamma-multicast", "streamed"),
    ],
)
def test_pinned_split_runs(device, pinned, shape, where, split, regime):
    """A split pinned through PINNED_SPLIT is what the op builds and runs, values correct."""
    tx, tg, x, g = _inputs(device, shape, where, seed=3)
    pinned(split)
    blocking = artifacts.select_blocking(x, g, ttnn.allocate_tensor_on_device(x.spec, device))
    assert blocking.regime == regime and artifacts.split_name(blocking, x) == split
    assert artifacts.gamma_multicast(blocking) == split.endswith("+gamma-multicast")
    out = rms_norm(x, epsilon=1e-5, weight=g)
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))


def test_split_argument_without_pin(device):
    """select_blocking(split=) answers for a split without pinning it: the op's own pick is untouched."""
    _, _, x, g = _inputs(device, (1, 1, 32, 2048))
    assert artifacts.split_name(artifacts.select_blocking(x, g, x, split="rows-resident"), x) == "rows-resident"
    assert artifacts.split_name(artifacts.select_blocking(x, g, x), x) == "width-split-combine"
    assert artifacts.PINNED_SPLIT is None


@pytest.mark.parametrize(
    "shape, where, split, why",
    [
        ((1, 1, 32, 2048), "width", "rows-resident", "interleaved input"),
        ((1, 1, 32, 2048), "DRAM", "sharded-width", "width-sharded input"),
        ((1, 1, 32, 2048), "width", "sharded-block", "block-sharded input"),
        ((1, 1, 32, 128), "L1", "width-split-combine", "cannot be split"),
        ((1, 1, 32, 128), "L1", "rows-resident+gamma-multicast", "more than one engaged cluster"),
        ((1, 1, 32, 128), "L1", "no_such_split", "has no split"),
    ],
)
def test_refusals(device, pinned, expect_error, shape, where, split, why):
    """A split that cannot take the call is refused with ValueError and the predicate, by the selection and by the
    op."""
    _, _, x, g = _inputs(device, shape, where)
    with expect_error(ValueError, why):
        artifacts.select_blocking(x, g, x, split=split)
    if split in artifacts.SPLIT_REGIMES:
        pinned(split)
        with expect_error(ValueError, why):
            rms_norm(x, **_kwargs(x, g))
