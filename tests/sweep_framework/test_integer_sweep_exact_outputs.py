# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import random

import pytest

import ttnn

from tests.sweep_framework.sweeps.composite.binary.gcd import gcd
from tests.sweep_framework.sweeps.composite.binary.lcm import lcm
from tests.sweep_framework.sweeps.data_movement.nonzero import nonzero


@pytest.mark.parametrize("sweep", [gcd, lcm, nonzero], ids=["gcd", "lcm", "nonzero"])
def test_integer_sweep_rejects_one_wrong_value(device, monkeypatch, sweep):
    rng = random.Random(0)
    monkeypatch.setattr(sweep, "random", rng)
    dram = ttnn.DRAM_MEMORY_CONFIG
    if sweep is nonzero:
        monkeypatch.setattr("tests.sweep_framework.sweep_utils.utils.random", rng)
        args = ((1, 1, 1, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dram, dram)
    else:
        layout = ttnn.TILE_LAYOUT
        args = ((32, 32), ttnn.int32, ttnn.int32, layout, layout, dram, dram, dram)

    (passed, message), _ = sweep.run(*args, device=device)
    assert passed, message

    to_torch = ttnn.to_torch
    conversions = 0

    def perturb_output(tensor, *args, **kwargs):
        nonlocal conversions
        conversions += 1
        result = to_torch(tensor, *args, **kwargs)
        # nonzero converts the count first and the coordinates second.
        if conversions == (2 if sweep is nonzero else 1):
            result = result.contiguous().clone()
            result.numpy().reshape(-1)[0] += 1
        return result

    rng.seed(0)
    monkeypatch.setattr(ttnn, "to_torch", perturb_output)
    (passed, message), _ = sweep.run(*args, device=device)
    assert not passed, message
