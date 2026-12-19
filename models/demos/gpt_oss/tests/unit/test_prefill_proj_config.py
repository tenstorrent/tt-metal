# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the prefill QKV / o_proj 2D program configs (tt/attention/config.py).

prefill_proj_program_config sizes a 2D multicast matmul per sequence length from an L1 model of its circular
buffers. These tests sweep every M tile count up to 128K tokens on the Blackhole grids and check that each config is
well formed (block divisibility, subblock size, the grid covers the output) and that the modelled L1 stays within
PREFILL_PROJ_L1_BYTES. They also check that every case outside the measured envelope (Blackhole, TP = 4, bf8 in0 and
weight) gets None, which keeps the ttnn default. No device is needed.
"""

from unittest.mock import MagicMock

import pytest

import ttnn
from models.demos.gpt_oss.tt.attention.config import (
    PREFILL_PROJ_2D,
    PREFILL_PROJ_L1_BYTES,
    PREFILL_PROJ_L1_MARGIN,
    PREFILL_PROJ_TP,
    ProgramConfig,
    prefill_proj_program_config,
)
from models.demos.gpt_oss.tt.attention_configs import GPTOSSAttentionProgramConfig, gpt_oss_attention_program_config

# Per-device (K tiles, N tiles) of gpt-oss-20b at TP = 4: QKV [S, 2880] x [2880, 1280], o_proj [S, 1024] x [1024, 2880].
ROLE_KN = {"qkv": (90, 40), "o": (32, 90)}
# Output tile bytes per role: QKV writes bf16, o_proj bf8.
OUT_TILE = {"qkv": 2048, "o": 1088}
BF8_TILE = 1088
BF16_TILE = 2048
BH_GRIDS = [(11, 10), (12, 10), (13, 10)]
MAX_M_TILES = 128 * 1024 // 32
MAX_SUBBLOCK_TILES = 8


def modelled_l1_bytes(cfg, role, n_tiles, in0_tile=BF8_TILE):
    """L1 of the matmul's circular buffers, computed here independently of config.py: in0 (in0_tile bytes per tile)
    and in1 (bf8) blocks double buffered, the output block and a bf16 intermediate block."""
    in0 = 2 * cfg.out_block_h * cfg.in0_block_w * in0_tile
    in1 = 2 * cfg.in0_block_w * cfg.per_core_N * BF8_TILE
    out = cfg.out_block_h * cfg.per_core_N * (OUT_TILE[role] + BF16_TILE)
    return in0 + in1 + out


def config(grid, m_tiles, role, tp=PREFILL_PROJ_TP, in0_dtype=ttnn.bfloat8_b, weight_dtype=ttnn.bfloat8_b):
    k_tiles, n_tiles = ROLE_KN[role]
    return prefill_proj_program_config(
        ttnn.CoreCoord(*grid), m_tiles, k_tiles, n_tiles, role, tp=tp, in0_dtype=in0_dtype, weight_dtype=weight_dtype
    )


@pytest.mark.parametrize("in0_dtype", [ttnn.bfloat8_b, ttnn.bfloat16], ids=["in0_bf8", "in0_bf16"])
@pytest.mark.parametrize("grid", BH_GRIDS, ids=lambda g: f"{g[0]}x{g[1]}")
@pytest.mark.parametrize("role", ["qkv", "o"])
def test_configs_valid_for_every_m(grid, role, in0_dtype):
    k_tiles, n_tiles = ROLE_KN[role]
    in0_tile = BF8_TILE if in0_dtype == ttnn.bfloat8_b else BF16_TILE
    for m_tiles in range(1, MAX_M_TILES + 1):
        cfg = config(grid, m_tiles, role, in0_dtype=in0_dtype)
        assert cfg is not None, f"m_tiles {m_tiles}: no config"
        where = f"grid {grid}, {role}, m_tiles {m_tiles}: {cfg}"
        g = cfg.compute_with_storage_grid_size
        # Divisibility.
        assert k_tiles % cfg.in0_block_w == 0, where
        assert cfg.per_core_M % cfg.out_block_h == 0, where
        assert cfg.per_core_N % cfg.out_block_w == 0, where
        assert cfg.out_block_h % cfg.out_subblock_h == 0, where
        assert cfg.out_block_w % cfg.out_subblock_w == 0, where
        # Subblock fits the destination registers.
        assert cfg.out_subblock_h * cfg.out_subblock_w <= MAX_SUBBLOCK_TILES, where
        # The grid fits the device and covers the output exactly in N and without an idle row in M.
        assert g.x <= grid[0] and g.y <= grid[1], where
        assert g.x * cfg.per_core_N == n_tiles, where
        assert g.y * cfg.per_core_M >= m_tiles > (g.y - 1) * cfg.per_core_M, where
        # Circular buffers within the L1 budget.
        assert modelled_l1_bytes(cfg, role, n_tiles, in0_tile) <= PREFILL_PROJ_L1_BYTES, where
        # The K block does not depend on M (or on in0's dtype): a batched prefill's [B * S, K] rows accumulate in the
        # same order as each user's own [S, K] prefill.
        assert cfg.in0_block_w == PREFILL_PROJ_2D[role][2], where


@pytest.mark.parametrize("role", ["qkv", "o"])
@pytest.mark.parametrize("m_tiles", [4, 32, 256, 1024, 4096])
def test_none_outside_envelope(role, m_tiles):
    grid = BH_GRIDS[0]
    assert config(grid, m_tiles, role) is not None
    # Other TP: the geometries were measured at TP = 4 only.
    for tp in (1, 2, 8):
        assert config(grid, m_tiles, role, tp=tp) is None, f"tp {tp}"
    # in0 bf8 or bf16 (sized as such), the weight bf8 only.
    assert config(grid, m_tiles, role, in0_dtype=ttnn.bfloat16) is not None
    assert config(grid, m_tiles, role, in0_dtype=ttnn.float32) is None
    assert config(grid, m_tiles, role, weight_dtype=ttnn.bfloat16) is None
    # A grid narrower than the role's columns (Wormhole 8x8).
    assert config((8, 8), m_tiles, role) is None
    # Other shapes.
    k_tiles, n_tiles = ROLE_KN[role]
    args = (ttnn.CoreCoord(*grid), m_tiles)
    common = dict(tp=PREFILL_PROJ_TP, in0_dtype=ttnn.bfloat8_b, weight_dtype=ttnn.bfloat8_b)
    assert prefill_proj_program_config(*args, k_tiles, n_tiles * 2, role, **common) is None
    assert prefill_proj_program_config(*args, k_tiles + 1, n_tiles, role, **common) is None


def _fake(shape, dtype):
    t = MagicMock()
    t.padded_shape = list(shape)
    t.dtype = dtype
    return t


@pytest.mark.parametrize("blackhole", [True, False])
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_get_prefill_proj_config_gate(monkeypatch, blackhole, tp):
    """ProgramConfig.get_prefill_proj_config: a config only on Blackhole at TP = 4, for a bf8 or bf16 in0; the o_proj
    caller's in0_dtype override (apply_output_projection casts to bf8) decides over the tensor it passes."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda _: blackhole)
    mesh_device = MagicMock()
    mesh_device.compute_with_storage_grid_size.return_value = ttnn.CoreCoord(11, 10)
    mesh_device.lowest_occupied_compute_l1_address.return_value = None  # nothing resident in L1
    pc = GPTOSSAttentionProgramConfig()
    m = 8192
    x_qkv = _fake((1, 1, m, 2880), ttnn.bfloat8_b)
    w_qkv = _fake((1, 1, 2880, 1280), ttnn.bfloat8_b)
    x_o = _fake((1, 1, m, 1024), ttnn.bfloat16)
    w_o = _fake((1, 1, 1024, 2880), ttnn.bfloat8_b)
    expect = blackhole and tp == PREFILL_PROJ_TP
    assert (pc.get_prefill_proj_config(mesh_device, "qkv", x_qkv, w_qkv, tp) is not None) == expect
    assert (pc.get_prefill_proj_config(mesh_device, "o", x_o, w_o, tp, in0_dtype=ttnn.bfloat8_b) is not None) == expect
    # A bf16 QKV input (the bf16 prefill residual stream) gets the same geometry.
    x_qkv16 = _fake((1, 1, m, 2880), ttnn.bfloat16)
    assert (pc.get_prefill_proj_config(mesh_device, "qkv", x_qkv16, w_qkv, tp) is not None) == expect
    assert (pc.get_prefill_proj_config(mesh_device, "o", x_o, w_o, tp) is not None) == expect
    # A float32 input keeps the default.
    assert pc.get_prefill_proj_config(mesh_device, "qkv", _fake((1, 1, m, 2880), ttnn.float32), w_qkv, tp) is None
    # Batched [B, 1, S, K] inputs keep the default.
    assert pc.get_prefill_proj_config(mesh_device, "qkv", _fake((2, 1, m, 2880), ttnn.bfloat8_b), w_qkv, tp) is None


@pytest.mark.parametrize("m", [8192, 4 * 8192])
def test_get_prefill_proj_config_fits_below_resident_l1(monkeypatch, m):
    """With a buffer resident in L1 (the batch-32 dense model) and no prefill_l1_end, the config's circular buffers are
    budgeted below the lowest L1 buffer allocated now: the same config as passing that budget explicitly. With nothing
    in L1 the default budget holds. (S = 8192 x 4 users clashed at L1 1118976 before.)"""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda _: True)
    l1_base, resident = 112576, 1118976
    monkeypatch.setattr(ttnn, "get_allocator_base_address", lambda *_: l1_base)
    mesh_device = MagicMock()
    mesh_device.compute_with_storage_grid_size.return_value = ttnn.CoreCoord(11, 10)
    pc = GPTOSSAttentionProgramConfig()
    x_o, w_o = _fake((1, 1, m, 1024), ttnn.bfloat8_b), _fake((1, 1, 1024, 2880), ttnn.bfloat8_b)
    args = (ttnn.CoreCoord(11, 10), m // 32, 1024 // 32, 2880 // 32, "o")
    common = dict(tp=PREFILL_PROJ_TP, in0_dtype=ttnn.bfloat8_b, weight_dtype=ttnn.bfloat8_b)

    mesh_device.lowest_occupied_compute_l1_address.return_value = resident
    got = pc.get_prefill_proj_config(mesh_device, "o", x_o, w_o, PREFILL_PROJ_TP)
    budget = resident - l1_base - PREFILL_PROJ_L1_MARGIN
    assert repr(got) == repr(prefill_proj_program_config(*args, l1_bytes=budget, **common))

    mesh_device.lowest_occupied_compute_l1_address.return_value = None
    got = pc.get_prefill_proj_config(mesh_device, "o", x_o, w_o, PREFILL_PROJ_TP)
    assert repr(got) == repr(prefill_proj_program_config(*args, **common))


@pytest.mark.parametrize("resident", [None, 1118976])
def test_prefill_sdpa_candidates_with_resident_l1(monkeypatch, resident):
    """The prefill SDPA's halved-chunk fallbacks are offered when L1 holds a resident buffer even without
    prefill_l1_end (the batch-32 dense model: S = 16384 clashed), and only the tuned config with nothing in L1. The
    tuned config always comes first, so a config that fits is never changed."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda _: True)
    mesh_device = MagicMock()
    mesh_device.compute_with_storage_grid_size.return_value = ttnn.CoreCoord(11, 10)
    mesh_device.lowest_occupied_compute_l1_address.return_value = resident
    pc = GPTOSSAttentionProgramConfig()
    candidates = pc.prefill_sdpa_config_candidates(mesh_device, 16384)
    tuned = (candidates[0].q_chunk_size, candidates[0].k_chunk_size)
    assert pc.prefill_l1_floor(mesh_device) == (resident or 0)
    if resident is None:
        assert len(candidates) == 1
    else:
        sizes = [(c.q_chunk_size, c.k_chunk_size) for c in candidates]
        assert sizes[0] == tuned and sizes[-1] == (ttnn.TILE_SIZE, ttnn.TILE_SIZE) and len(sizes) > 1


@pytest.mark.parametrize("num_experts, tuned", [(32, True), (128, False)], ids=["gpt-oss-20b", "gpt-oss-120b"])
def test_attention_program_config_per_model(num_experts, tuned):
    """gpt-oss-20b gets the tuned Blackhole prefill attention; gpt-oss-120b keeps the base class's settings."""
    pc = gpt_oss_attention_program_config(MagicMock(num_local_experts=num_experts))
    base = ProgramConfig()
    fields = (
        "prefill_chunk_regimes",
        "prefill_sliding_chunk_regimes",
        "prefill_sdpa_math_fidelity",
        "prefill_proj_2d",
        "prefill_unpadded_o_proj",
    )
    if tuned:
        assert pc == GPTOSSAttentionProgramConfig()
        assert all(getattr(pc, f) != getattr(base, f) for f in fields)
    else:
        assert all(getattr(pc, f) == getattr(base, f) for f in fields)
