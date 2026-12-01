# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The routed down projection's program at speculative verify shapes (tt/moe.py verify_down_config /
Qwen38MoE._down_config / _routed_down): host tests, no device. The Galaxy side (time vs the default program, rows vs
the plain step's) is test_galaxy_moe_verify_rows."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt import moe as moe_module
from models.demos.qwen38_flash_next.tt.matmul_configs import DECODE_CONFIGS
from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE, verify_down_config

T = 32
INTER, HIDDEN, EPD = 640, 2560, 16  # Qwen3.8-Flash-Next per chip: I, H, experts per device
GRID = ttnn.CoreCoord(11, 10)  # a Blackhole chip's compute grid


@pytest.mark.parametrize(
    "m, tuned", [(T, False), (2 * T, True), (3 * T, True), (4 * T, True), (5 * T, False), (40, False)]
)
def test_which_shapes_take_the_tuned_verify_program(m, tuned):
    """One tile row is the decode step's own config; 2 .. 4 whole tile rows (k = 1 .. 3) the widened one."""
    config = verify_down_config(m, INTER, HIDDEN, EPD, GRID, ttnn.bfloat4_b)
    assert (config is not None) is tuned
    if tuned:
        assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
        assert config.per_core_M == m // T and config.mcast_in0  # every row on each core: the weights read once
        assert not config.fuse_batch  # one weight per expert


def test_a_small_grid_keeps_the_default_program():
    assert verify_down_config(2 * T, INTER, HIDDEN, EPD, ttnn.CoreCoord(4, 4), ttnn.bfloat4_b) is None


@pytest.mark.parametrize(
    "weight_dtype, key", [(ttnn.bfloat4_b, "routed_down_bfp4"), (ttnn.bfloat8_b, "routed_down")], ids=["bfp4", "bf8"]
)
def test_the_verify_program_is_the_one_tuned_for_the_weights(weight_dtype, key):
    """The decode step's routed_down entry for the weights' dtype (matmul_configs.config_key), as at one tile row: on
    bfp4 weights the bf8 entry is bit-identical but slower at verify rows."""
    grid, in0_block_w = DECODE_CONFIGS[key]
    config = verify_down_config(4 * T, INTER, HIDDEN, EPD, GRID, weight_dtype)
    assert (config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y) == grid
    assert config.in0_block_w == in0_block_w


def _moe(decode_matmul_configs, decode_config="decode-config"):
    moe = SimpleNamespace(
        cfg=SimpleNamespace(
            inter=INTER,
            hidden=HIDDEN,
            decode_matmul_configs=decode_matmul_configs,
            decode_glue=True,
            expert_down_dtype=ttnn.bfloat4_b,
        ),
        expert_compute="expert-compute",  # Qwen38MoE's (main: HiFi2, or LoFi with expert_lofi)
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
    assert log == [("split", True), ("matmul", "pe", "w_down", "config(m=64)"), ("free", "act")]


class _Tiled:
    """A TILE-layout device tensor stand-in: its logical values, and its buffer as ttnn keeps it (32 x 32 tiles in
    row-major tile order over the batch dims, the tile rows and the tile columns), which is what a view reinterprets."""

    def __init__(self, values):
        self.values = values
        self.shape = tuple(values.shape)
        self.layout = ttnn.TILE_LAYOUT

    def tiles(self):
        *batch, r, c = self.shape
        x = self.values.reshape(-1, r // T, T, c // T, T).permute(0, 1, 3, 2, 4)
        return x.reshape(-1, T, T)  # buffer order

    @classmethod
    def from_tiles(cls, tiles, shape):
        *batch, r, c = shape
        x = tiles.reshape(-1, r // T, c // T, T, T).permute(0, 1, 3, 2, 4)
        return cls(x.reshape(shape))


class _TiledOps:
    """ttnn's slice / concat / experimental.view / deallocate on _Tiled (slice and concat on the values, view on the
    buffer), recording what is freed."""

    def __init__(self):
        self.freed, self.ops = [], 0
        self.experimental = SimpleNamespace(view=self.view)
        self.TILE_LAYOUT, self.TILE_SIZE = ttnn.TILE_LAYOUT, T

    def slice(self, x, start, end, **_):
        self.ops += 1
        return _Tiled(x.values[tuple(slice(s, e) for s, e in zip(start, end))].clone())

    def concat(self, parts, dim, memory_config=None):
        self.ops += 1
        return _Tiled(torch.cat([p.values for p in parts], dim=dim))

    @staticmethod
    def view(x, shape):
        assert x.values.numel() == torch.Size(shape).numel()
        return _Tiled.from_tiles(x.tiles(), tuple(shape))

    def deallocate(self, x):
        self.freed.append(x)


@pytest.mark.parametrize("m", [T, 2 * T, 3 * T, 4 * T])
def test_the_expert_split_by_tile_row_views_is_the_per_expert_column_blocks(monkeypatch, m):
    """split_experts' views (one per 32-row block, concatenated on the token dim at a verify step's m > 32) give
    [1, epd, m, I] with expert j's rows = act's columns j * I .. (j + 1) * I: the column-slice split's values, in
    1 + m / 32 ops (none at m = 32) instead of epd + 1; the result is not freed, act is (or kept for the view)."""
    ops = _TiledOps()
    monkeypatch.setattr(moe_module, "ttnn", ops)
    epd, inter = 4, 3 * T  # small: 4 experts of 3 tile columns
    act = _Tiled(torch.arange(m * epd * inter, dtype=torch.float32).reshape(1, 1, m, epd * inter))
    out, owner = moe_module.split_experts(act, epd, inter, "L1", as_view=True)
    want = torch.stack(act.values.split(inter, dim=-1), dim=1).reshape(1, epd, m, inter)
    assert torch.equal(out.values, want)
    assert ops.ops == (0 if m == T else m // T + 1)
    assert out not in ops.freed
    assert (owner is act) if m == T else (owner is out and act in ops.freed)
    plain_ops = _TiledOps()
    monkeypatch.setattr(moe_module, "ttnn", plain_ops)
    plain, _ = moe_module.split_experts(act, epd, inter, "L1", as_view=False)
    assert torch.equal(plain.values, want) and plain_ops.ops == epd + 1


@pytest.mark.parametrize("m, by_rows", [(T, True), (4 * T, True), (15 * T, True), (16 * T, False), (40, False)])
def test_the_routed_down_splits_by_rows_while_that_is_fewer_ops(monkeypatch, m, by_rows):
    log = []
    monkeypatch.setattr(
        moe_module, "split_experts", lambda act, epd, inter, mem, as_view: log.append(as_view) or (act, act)
    )
    monkeypatch.setattr(moe_module.ttnn, "matmul", lambda *a, **k: "out")
    monkeypatch.setattr(moe_module.ttnn, "deallocate", lambda t: None)
    moe = _moe(True, decode_config=None)
    moe._down_config = lambda a, n, m: None
    Qwen38MoE._routed_down(moe, "act", n=m // 8, m=m, mem="L1")
    assert log == [by_rows]
