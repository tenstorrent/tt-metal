# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The routed down projection's program at speculative verify shapes (tt/moe.py verify_down_config /
Qwen38MoE._down_config / _routed_down): host tests, no device. The Galaxy side (time vs the default program, rows vs
the plain step's) is test_galaxy_moe_verify_rows."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt import moe as moe_module
from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE, verify_down_config

T = 32
INTER, HIDDEN, EPD = 640, 2560, 16  # Qwen3.8-Flash-Next per chip: I, H, experts per device
GRID = ttnn.CoreCoord(11, 10)  # a Blackhole chip's compute grid


@pytest.mark.parametrize(
    "m, tuned", [(T, False), (2 * T, True), (3 * T, True), (4 * T, True), (5 * T, False), (40, False)]
)
def test_which_shapes_take_the_tuned_verify_program(m, tuned):
    """One tile row is the decode step's own config; 2 .. 4 whole tile rows (k = 1 .. 3) the widened one."""
    config = verify_down_config(m, INTER, HIDDEN, EPD, GRID)
    assert (config is not None) is tuned
    if tuned:
        assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
        assert config.per_core_M == m // T and config.mcast_in0  # every row on each core: the weights read once
        assert not config.fuse_batch  # one weight per expert


def test_a_small_grid_keeps_the_default_program():
    assert verify_down_config(2 * T, INTER, HIDDEN, EPD, ttnn.CoreCoord(4, 4)) is None


def _moe(decode_matmul_configs, decode_config="decode-config"):
    moe = SimpleNamespace(
        cfg=SimpleNamespace(inter=INTER, hidden=HIDDEN, decode_matmul_configs=decode_matmul_configs, decode_glue=True),
        experts_per_device=EPD,
        grid=GRID,
        w_down="w_down",
    )
    moe._decode_config = lambda name, x, w, batch=1: decode_config
    return moe


def test_the_down_program_by_shape():
    # one tile row: the decode step's tuned config (matmul_configs routed_down)
    assert Qwen38MoE._down_config(_moe(True), "act", 4, T) == "decode-config"
    # a verify shape: no decode config above one tile row -> the widened program
    config = Qwen38MoE._down_config(_moe(True, decode_config=None), "act", 8, 2 * T)
    assert config is not None and config.per_core_M == 2
    # the tuned configs off: the default program
    assert Qwen38MoE._down_config(_moe(False, decode_config=None), "act", 8, 2 * T) is None


def test_the_down_projection_is_one_call_on_that_program(monkeypatch):
    log = []
    monkeypatch.setattr(
        moe_module, "split_experts", lambda act, epd, inter, mem, as_view: log.append(("split", as_view)) or ("pe", act)
    )
    monkeypatch.setattr(
        moe_module.ttnn,
        "matmul",
        lambda a, w, program_config=None, compute_kernel_config=None, memory_config=None: log.append(
            ("matmul", a, w, program_config)
        )
        or "out",
    )
    monkeypatch.setattr(moe_module.ttnn, "deallocate", lambda t: log.append(("free", t)))
    moe = _moe(True, decode_config=None)
    moe._down_config = lambda a, n, m: f"config(m={m})"
    assert Qwen38MoE._routed_down(moe, "act", n=8, m=2 * T, mem="L1") == "out"
    assert log == [("split", False), ("matmul", "pe", "w_down", "config(m=64)"), ("free", "act")]
