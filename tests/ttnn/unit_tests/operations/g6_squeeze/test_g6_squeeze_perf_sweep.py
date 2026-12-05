# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Knob sweep for g6_squeeze stream levers (run under run_safe_pytest.sh --profile).

G6_SWEEP = ';'-separated configs, each 'KNOB=val,KNOB=val' over the module constants of
g6_squeeze_program_descriptor. One op dispatch per config, in order; G6_SWEEP_CASE picks
the shape from CASES below. Asserts bit-exactness for every config (G6_NOCHECK=1 skips
the check, for ablation runs with a stubbed kernel half).
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze
import ttnn.operations.g6_squeeze.g6_squeeze_program_descriptor as pd

from .test_g6_squeeze_perf import CASES as _PERF_CASES

# Perf guards beyond the default perf probe (other RM row widths, other TILE sizes).
CASES = dict(
    _PERF_CASES,
    c5=((1, 1, 2304, 3072), 0, ttnn.TILE_LAYOUT),
    c20=((1, 1, 8192, 3072), 0, ttnn.TILE_LAYOUT),
    c27=((1, 1, 514, 1024, 256), 0, ttnn.ROW_MAJOR_LAYOUT),
    c29=((1, 1, 1026, 2048, 64), 0, ttnn.ROW_MAJOR_LAYOUT),
    c14=((1, 1, 514, 1024, 128), 0, ttnn.ROW_MAJOR_LAYOUT),
    c12=((1, 1, 258, 512, 256), 0, ttnn.ROW_MAJOR_LAYOUT),
    c10=((1, 1, 130, 256, 256), 0, ttnn.ROW_MAJOR_LAYOUT),
    c7=((1, 1, 66, 128, 256), 0, ttnn.ROW_MAJOR_LAYOUT),
)

_SWEEP = os.environ.get("G6_SWEEP", "")
_CASE = os.environ.get("G6_SWEEP_CASE", "c1")


@pytest.mark.skipif(not _SWEEP, reason="set G6_SWEEP to run the knob sweep")
def test_g6_squeeze_perf_sweep(device, monkeypatch):
    shape, dim, layout = CASES[_CASE]
    torch.manual_seed(0)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        torch_x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    want = torch.squeeze(ttnn.to_torch(x), dim).contiguous().view(torch.int16)
    for cfg in _SWEEP.split(";"):
        for kv in filter(None, cfg.split(",")):
            k, v = kv.split("=")
            monkeypatch.setattr(pd, k, int(v))
        pd._DESCRIPTOR_CACHE.clear()
        got = ttnn.to_torch(g6_squeeze(x, dim))
        assert os.environ.get("G6_NOCHECK") or torch.equal(got.view(torch.int16), want), cfg
        print(f"SWEEP_CFG {cfg}")
