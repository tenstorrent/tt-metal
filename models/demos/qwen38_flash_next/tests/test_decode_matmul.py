# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the decode projection configs (QWEN38_DECODE_MATMUL_1D, tt/decode_matmul.py): the configs are
valid 1D mcast_in0 configs for the Qwen3.8-Flash-Next per-chip shapes and match the table of tt/decode_matmul.py; only
the swept projections take one, each at its own call site and selected by projection (not by shape), in decode only,
and only with the switch on; qwen36's proj_1d_decode stays off, so none of its other decode branches turn on. No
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
GDN_QKVZ_TP = 4096  # (2 * 16 * 128 [q, k] + 48 * 128 [v] + 48 * 128 [z]) / 4
GDN_VALUE_TP = 1536  # 48 * 128 / 4
GALAXY_GRID = ttnn.CoreCoord(12, 10)  # compute_with_storage_grid_size in the Galaxy sweep
ARGS = SimpleNamespace(
    dim=DIM,
    n_heads=N_HEADS,
    n_kv_heads=N_KV_HEADS,
    head_dim=HEAD_DIM,
    gdn_qkvz_dim_tp=GDN_QKVZ_TP,
    gdn_value_dim_tp=GDN_VALUE_TP,
)


def _tiles(n):
    return -(-n // TILE)


def _configs(grid=GALAXY_GRID):
    return dm.decode_matmul_configs(ARGS, grid)


# name: (K, N, (grid cols, grid rows, per_core_N, cores with output) on the Galaxy grid: the tt/decode_matmul.py table)
SHAPES = {
    "gdn_qkvz": (DIM, GDN_QKVZ_TP, (12, 2, 6, 22)),
    "gdn_out": (GDN_VALUE_TP, DIM, (12, 3, 3, 27)),
    "slot_k": (DIM, N_KV_HEADS * HEAD_DIM, (8, 1, 2, 8)),
    "slot_v": (DIM, N_KV_HEADS * HEAD_DIM, (8, 1, 2, 8)),
    "slot_wo": (N_HEADS * HEAD_DIM, DIM, (12, 2, 4, 20)),
}


def _check(config, k, n, grid):
    """A valid single-tile-row 1D mcast_in0 config of [1 tile, k] x [k, n] inside grid -> (cols, rows, per_core_N,
    cores that hold output)."""
    assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
    assert config.mcast_in0
    cols, rows = config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y
    assert cols <= grid.x and rows <= grid.y
    assert config.per_core_M == 1
    assert _tiles(k) % config.in0_block_w == 0  # mcast_in0: every core streams the full K
    assert config.per_core_N * cols * rows >= _tiles(n)
    assert config.per_core_N % config.out_subblock_w == 0
    return cols, rows, config.per_core_N, -(-_tiles(n) // config.per_core_N)


def test_the_configs_cover_the_swept_projections_only():
    assert set(vars(_configs())) == set(SHAPES)


@pytest.mark.parametrize("name", list(SHAPES))
def test_galaxy_configs_match_the_documented_table(name):
    k, n, expected = SHAPES[name]
    assert _check(getattr(_configs(), name), k, n, GALAXY_GRID) == expected


def test_gdn_out_is_qwen36s_config():
    """GDN out: the config qwen36 builds for this shape (gdn_out_decode_1d_progcfg), the one the sweep timed."""
    qwen36 = tpc.create_matmul_1d_decode_progcfg(1, GDN_VALUE_TP, DIM, num_cores=33, grid_w=GALAXY_GRID.x)
    ours = _configs().gdn_out
    for field in ("compute_with_storage_grid_size", "in0_block_w", "per_core_M", "per_core_N", "out_subblock_w"):
        assert getattr(ours, field) == getattr(qwen36, field), field


@pytest.mark.parametrize(
    "grid", [ttnn.CoreCoord(11, 10), ttnn.CoreCoord(8, 8), ttnn.CoreCoord(4, 2), ttnn.CoreCoord(1, 1)]
)
def test_other_grids_give_valid_configs(grid):
    configs = _configs(grid)
    for name, (k, n, _) in SHAPES.items():
        _check(getattr(configs, name), k, n, grid)


def _mesh(grid=GALAXY_GRID):
    return SimpleNamespace(compute_with_storage_grid_size=lambda: grid)


@pytest.mark.parametrize(
    "mesh, num_devices, is_2d_tp, switch, built",
    [
        (_mesh(), 32, True, True, True),  # Galaxy, switch on
        (_mesh(), 32, True, False, True),  # switch off: built, not active (decode_matmul.active_configs)
        (_mesh(), 4, False, True, False),  # 1D mesh: qwen36's own decode configs stay in charge
        (None, 1, False, True, False),  # host only
    ],
    ids=["galaxy", "off", "1d_mesh", "no_mesh"],
)
def test_model_args_build_the_configs_on_the_2d_mesh_only(mesh, num_devices, is_2d_tp, switch, built):
    args = SimpleNamespace(**vars(ARGS), num_devices=num_devices, is_2d_tp=is_2d_tp, decode_matmul_1d=switch)
    args.proj_1d_decode = False  # as is_2d_tp leaves it
    configs = Qwen38FlashNextModelArgs._decode_matmul_configs(args, mesh)
    assert (configs is not None) == built
    assert args.proj_1d_decode is False  # qwen36's other decode branches stay off
    if built:  # the program configs compare by identity: compare their fields as printed
        assert {k: repr(v) for k, v in vars(configs).items()} == {k: repr(v) for k, v in vars(_configs()).items()}
    args.decode_projection_configs = configs
    assert (dm.active_configs(args) is not None) == (built and switch)


def test_the_switch_turns_built_configs_on_and_off():
    """RunConfig.apply_to_args on args that already hold the configs: the call sites follow it both ways."""
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig

    args = SimpleNamespace(decode_projection_configs=_configs(), decode_matmul_1d=True)
    for switch in (False, True, False):
        RunConfig(decode_matmul_1d=switch).apply_to_args(args)
        assert (dm.decode_configs(args, _x(TILE)) is args.decode_projection_configs) == switch


def test_a_sharded_gdn_out_weight_is_refused(expect_error):
    """The GDN out config skips qwen36's DRAM-sharded _row_proj branch: it needs the interleaved weight."""
    args = SimpleNamespace(**vars(ARGS), num_devices=32, is_2d_tp=True, gdn_out_weight_memcfg="dram sharded")
    with expect_error(AssertionError, "interleaved"):
        Qwen38FlashNextModelArgs._decode_matmul_configs(args, _mesh())


def test_full_heads_keep_qwen36s_decode_branches_off():
    """The slot attention's TPAttention view: proj_1d_decode off (with or without the configs), so qwen36's fused
    _qkv and _wo_proj decode branches never take a TP-sliced config."""
    for configs in (_configs(), None):
        args = SimpleNamespace(decode_projection_configs=configs, proj_1d_decode=True, attn_wo_weight_memcfg=1)
        full = _FullHeads(args)
        assert not full.proj_1d_decode
        assert full.attn_wo_weight_memcfg is None


def _x(rows):
    return SimpleNamespace(shape=(1, 1, rows, DIM))


def _w(n):
    return SimpleNamespace(shape=(1, 1, DIM, n))


@pytest.fixture
def calls(monkeypatch):
    """The configs tp_common.matmul_1d_decode ran with."""
    seen = []
    monkeypatch.setattr(tpc, "matmul_1d_decode", lambda x, w, config, cfg, out_memory_config=None: seen.append(config))
    return seen


def _args(on):
    """Args built on the 2D mesh (the configs are there) with the switch on or off."""
    return SimpleNamespace(decode_projection_configs=_configs(), decode_matmul_1d=on)


def _gdn(on, fuse_ab=False):
    gdn = object.__new__(Qwen38GatedDeltaNet)
    gdn.args = _args(on)
    gdn.tw = {"qkvz": _w(GDN_QKVZ_TP + (24 if fuse_ab else 0)), "out": _w(DIM)}
    gdn._fuse_ab = fuse_ab
    gdn.cfg = None
    return gdn


@pytest.mark.parametrize(
    "on, rows, fuse_ab, same_width_weight, takes_1d",
    [
        (True, TILE, False, False, True),  # decode
        (True, 4 * TILE, False, False, False),  # prefill
        (False, TILE, False, False, False),  # switch off
        (True, TILE, True, False, False),  # the folded [qkv | z | a | b] weight: not swept, TTNN default
        (True, TILE, False, True, False),  # another projection as wide as qkvz: selected by projection, not width
    ],
    ids=["decode", "prefill", "off", "folded_qkvzab", "same_width_weight"],
)
def test_gdn_qkvz_takes_its_config_by_projection(monkeypatch, calls, on, rows, fuse_ab, same_width_weight, takes_1d):
    base = []
    monkeypatch.setattr(TPGatedDeltaNet, "_col_proj", lambda self, *a, **k: base.append(a))
    gdn = _gdn(on, fuse_ab)
    weight = _w(GDN_QKVZ_TP) if same_width_weight else gdn.tw["qkvz"]
    gdn._col_proj(_x(rows), weight, "qwen36 progcfg")
    assert calls == ([gdn.args.decode_projection_configs.gdn_qkvz] if takes_1d else [])
    assert len(base) == (0 if takes_1d else 1)


@pytest.mark.parametrize("on, rows, takes_1d", [(True, TILE, True), (True, 4 * TILE, False), (False, TILE, False)])
def test_gdn_out_takes_its_config_in_decode_only(monkeypatch, calls, on, rows, takes_1d):
    monkeypatch.setattr(TPGatedDeltaNet, "_row_proj", lambda self, x, w: "qwen36")
    gdn = _gdn(on)
    out = gdn._row_proj(_x(rows), gdn.tw["out"])
    assert calls == ([gdn.args.decode_projection_configs.gdn_out] if takes_1d else [])
    assert (out is None) == takes_1d  # the stubbed matmul_1d_decode returns None


def _slot(on, fused=False):
    attn = object.__new__(Qwen38SlotAttention)
    attn.model_args = _args(on)
    attn._fused_qkv = fused
    attn.tw = {"wqkv": "qg", "wk": "k", "wv": "v"}
    attn.compute_cfg = None
    return attn


@pytest.mark.parametrize(
    "on, rows, fused, takes_1d",
    [(True, 1, False, True), (True, 2 * TILE, False, False), (False, 1, False, False), (True, 1, True, False)],
    ids=["decode", "prefill", "off", "fused"],
)
def test_slot_attention_kv_take_their_configs_in_decode_only(monkeypatch, calls, on, rows, fused, takes_1d):
    monkeypatch.setattr(TPAttention, "_qkv", lambda self, x: "base")
    monkeypatch.setattr(TPAttention, "_col_proj", lambda self, x, w, progcfg: ("default", w))
    attn = _slot(on, fused)
    out = attn._qkv(_x(rows))
    if takes_1d:
        configs = attn.model_args.decode_projection_configs
        assert calls == [configs.slot_k, configs.slot_v] and out[0] == ("default", "qg") and len(out) == 3
    else:
        assert out == "base" and not calls


@pytest.mark.parametrize("on, rows, takes_1d", [(True, 1, True), (True, 2 * TILE, False), (False, 1, False)])
def test_slot_attention_out_takes_its_config_in_decode_only(monkeypatch, calls, on, rows, takes_1d):
    monkeypatch.setattr(TPAttention, "_wo_proj", lambda self, x, w: "qwen36")
    attn = _slot(on)
    out = attn._wo_proj(_x(rows), "wo")
    assert calls == ([attn.model_args.decode_projection_configs.slot_wo] if takes_1d else [])
    assert (out == "qwen36") != takes_1d
