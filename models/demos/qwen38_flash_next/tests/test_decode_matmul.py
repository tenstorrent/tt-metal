# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the decode projection configs (QWEN38_DECODE_MATMUL_1D, tt/decode_matmul.py): the configs are
valid 1D mcast_in0 configs for the Qwen3.8-Flash-Next per-chip shapes, and each projection takes its config in decode
only, and only with the switch on; the projections the 1D config does not speed up keep the TTNN default. No
device."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet
from models.demos.qwen38_flash_next.tt import decode_matmul as dm
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.slot_attention import Qwen38SlotAttention, _FullHeads

TILE = ttnn.TILE_SIZE
# Qwen3.8-Flash-Next, per chip on the Galaxy (TP 4 along mesh axis 1).
DIM, N_HEADS, N_KV_HEADS, HEAD_DIM = 2560, 24, 2, 256
GDN_QKVZ_TP = 4096  # (qkv + z) / tp
GRID = ttnn.CoreCoord(11, 10)  # Blackhole worker grid (compute_with_storage_grid_size)


def _tiles(n):
    return -(-n // TILE)


def _check(config, k, n, grid=GRID):
    """A valid single-tile-row 1D mcast_in0 config of [1 tile, k] x [k, n] inside grid."""
    assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
    assert config.mcast_in0
    cols, rows = config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y
    assert cols <= grid.x and rows <= grid.y
    assert config.per_core_M == 1
    assert _tiles(k) % config.in0_block_w == 0  # mcast_in0: every core streams the full K
    assert config.per_core_N * cols * rows >= _tiles(n)
    assert config.per_core_N % config.out_subblock_w == 0
    return -(-_tiles(n) // config.per_core_N)  # cores that hold output


SHAPES = {
    "slot_k": (DIM, N_KV_HEADS * HEAD_DIM, dm.SLOT_KV_CORES),
    "slot_v": (DIM, N_KV_HEADS * HEAD_DIM, dm.SLOT_KV_CORES),
    "slot_wo": (N_HEADS * HEAD_DIM, DIM, dm.SLOT_WO_CORES),
}


def _slot_configs(grid=GRID):
    c = dm.slot_attention_decode_configs(DIM, N_HEADS, N_KV_HEADS, HEAD_DIM, grid)
    return {"slot_k": c.k, "slot_v": c.v, "slot_wo": c.wo}


@pytest.mark.parametrize("name", list(SHAPES))
def test_slot_attention_configs_put_whole_tiles_on_every_core(name):
    """The swept core counts split each full-head projection into the same number of output tiles per core."""
    k, n, _ = SHAPES[name]
    config = _slot_configs()[name]
    _check(config, k, n)
    assert _tiles(n) % config.per_core_N == 0


def test_gdn_config_and_the_projections_that_keep_the_default():
    _check(dm.decode_1d_config(DIM, GDN_QKVZ_TP, dm.GDN_QKVZ_CORES, GRID), DIM, GDN_QKVZ_TP)
    c = dm.slot_attention_decode_configs(DIM, N_HEADS, N_KV_HEADS, HEAD_DIM, GRID)
    assert c.qg is None and c.qkv_fused is None


@pytest.mark.parametrize("grid", [ttnn.CoreCoord(8, 8), ttnn.CoreCoord(4, 2), ttnn.CoreCoord(1, 1)])
def test_smaller_grids_take_fewer_cores(grid):
    for name, config in _slot_configs(grid).items():
        k, n, _ = SHAPES[name]
        _check(config, k, n, grid)


def _mesh(grid=GRID):
    return SimpleNamespace(compute_with_storage_grid_size=lambda: grid)


def test_model_args_build_the_configs():
    """_init_decode_matmul_configs (switch on): qwen36's proj_1d_decode back on and the Qwen3.8 configs set."""
    args = SimpleNamespace(
        dim=DIM,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        head_dim=HEAD_DIM,
        gdn_qkvz_dim_tp=GDN_QKVZ_TP,
        proj_1d_decode=False,  # is_2d_tp turned it off
    )
    Qwen38FlashNextModelArgs._init_decode_matmul_configs(args, _mesh(), SimpleNamespace())
    assert args.proj_1d_decode
    _check(args.gdn_qkvz_split_decode_1d_progcfg, DIM, GDN_QKVZ_TP)
    _check(args.slot_attn_decode.wo, N_HEADS * HEAD_DIM, DIM)


def test_full_heads_expose_the_full_head_configs():
    configs = dm.slot_attention_decode_configs(DIM, N_HEADS, N_KV_HEADS, HEAD_DIM, GRID)
    tp_args = SimpleNamespace(
        slot_attn_decode=configs,
        proj_1d_decode=True,
        attn_wo_decode_1d_progcfg="tp-sliced",
        attn_qkv_decode_1d_progcfg="tp-sliced",
        attn_wo_weight_memcfg="sharded",
    )
    full = _FullHeads(tp_args)
    assert full.proj_1d_decode is True
    assert full.attn_wo_decode_1d_progcfg is configs.wo
    assert full.attn_qkv_decode_1d_progcfg is None  # the fused projection keeps the default
    assert full.attn_wo_weight_memcfg is None
    off = _FullHeads(SimpleNamespace(slot_attn_decode=None, proj_1d_decode=True, attn_wo_decode_1d_progcfg="tp"))
    assert off.proj_1d_decode is False and off.attn_wo_decode_1d_progcfg is None


def _x(rows):
    return SimpleNamespace(shape=(1, 1, rows, DIM))


def _w(n):
    return SimpleNamespace(shape=(1, 1, DIM, n))


@pytest.fixture
def calls(monkeypatch):
    """Which matmul ran: ('1d', config) for tp_common.matmul_1d_decode, ('default', ...) for the base class path."""
    seen = []
    monkeypatch.setattr(tpc, "matmul_1d_decode", lambda x, w, config, cfg, out_memory_config=None: seen.append(config))
    return seen


def _gdn(config):
    gdn = object.__new__(Qwen38GatedDeltaNet)
    gdn.args = SimpleNamespace(gdn_qkvz_split_decode_1d_progcfg=config, gdn_qkvz_dim_tp=GDN_QKVZ_TP)
    gdn._dram_sharded = False
    gdn.cfg = None
    return gdn


@pytest.mark.parametrize(
    "config, rows, n, takes_1d",
    [
        ("cfg", TILE, GDN_QKVZ_TP, True),  # decode
        ("cfg", 4 * TILE, GDN_QKVZ_TP, False),  # prefill
        (None, TILE, GDN_QKVZ_TP, False),  # switch off
        ("cfg", TILE, GDN_QKVZ_TP + 24, False),  # another weight (the fused qkvzab has qwen36's own branch)
    ],
    ids=["decode", "prefill", "off", "other_weight"],
)
def test_gdn_qkvz_takes_the_config_in_decode_only(monkeypatch, calls, config, rows, n, takes_1d):
    base = []
    monkeypatch.setattr(TPGatedDeltaNet, "_col_proj", lambda self, *a, **k: base.append(a))
    _gdn(config)._col_proj(_x(rows), _w(n), "dram-sharded")
    assert calls == (["cfg"] if takes_1d else []) and len(base) == (0 if takes_1d else 1)


def _slot(configs, fused=False):
    attn = object.__new__(Qwen38SlotAttention)
    attn.model_args = SimpleNamespace(slot_attn_decode=configs)
    attn._fused_qkv = fused
    attn.tw = {"wqkv": "qg", "wk": "k", "wv": "v"}
    attn.compute_cfg = None
    return attn


@pytest.mark.parametrize(
    "on, rows, fused, takes_1d",
    [(True, 1, False, True), (True, 2 * TILE, False, False), (False, 1, False, False), (True, 1, True, False)],
    ids=["decode", "prefill", "off", "fused"],
)
def test_slot_attention_qkv_takes_the_configs_in_decode_only(monkeypatch, calls, on, rows, fused, takes_1d):
    monkeypatch.setattr(TPAttention, "_qkv", lambda self, x: "base")
    monkeypatch.setattr(TPAttention, "_col_proj", lambda self, x, w, progcfg: ("default", w))
    configs = dm.slot_attention_decode_configs(DIM, N_HEADS, N_KV_HEADS, HEAD_DIM, GRID) if on else None
    out = _slot(configs, fused)._qkv(_x(rows))
    if takes_1d:
        assert calls == [configs.k, configs.v] and out[0] == ("default", "qg") and len(out) == 3
    else:
        assert out == "base" and not calls
