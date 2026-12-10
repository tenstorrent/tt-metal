# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only contracts for W1.2 (prefetcher scaling) and W1.3 (Saturn 3 MiB L1 / 120B memory budgets).

No device is opened: every test runs purely on the host in milliseconds.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.tt.experts import decode as experts_decode

_MIB = 1 << 20
_GIB = 1 << 30
_SATURN_L1_BYTES = 3 * _MIB  # 3,145,728 B per Saturn compute node


def _fake_device(grid_x, grid_y, dram_x=2, l1_bank_size=_SATURN_L1_BYTES):
    grid = SimpleNamespace(x=grid_x, y=grid_y)
    dram = SimpleNamespace(x=dram_x, y=1)
    return SimpleNamespace(
        compute_with_storage_grid_size=lambda: grid,
        dram_grid_size=lambda: dram,
        l1_bank_size=l1_bank_size,
    )


def _fake_weight(shape, dtype, device):
    return SimpleNamespace(
        shape=shape,
        padded_shape=shape,
        dtype=dtype,
        device=lambda: device,
    )


# ---------------------------------------------------------------------------
# W1.2: Parameterized NUM_PREFETCH_NODES, receiver grids, and DRAM banks
# ---------------------------------------------------------------------------


def test_num_prefetch_nodes_defaults_and_env(monkeypatch, expect_error):
    monkeypatch.delenv("GPT_OSS_PREFETCH_NODES", raising=False)
    dev_8x4 = _fake_device(8, 4, dram_x=8)
    assert prefetch.num_prefetch_nodes(dev_8x4) == 2

    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "3")
    assert prefetch.num_prefetch_nodes(dev_8x4) == 3

    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "32")
    assert prefetch.num_prefetch_nodes(dev_8x4) == 32

    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "auto")
    assert prefetch.num_prefetch_nodes(dev_8x4) == 32
    assert prefetch.num_prefetch_nodes(_fake_device(1, 3, dram_x=8)) == 3

    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "0")
    with expect_error(ValueError, ">= 1"):
        prefetch.num_prefetch_nodes(dev_8x4)


@pytest.mark.parametrize(
    "grid_xy, nodes, expected_grid",
    [
        ((3, 2), 2, (2, 1)),
        ((1, 3), 2, (1, 2)),
        ((1, 3), 3, (1, 3)),  # Saturn 1x3
        ((3, 1), 3, (3, 1)),  # Saturn 3x1
        ((3, 2), 3, (3, 1)),  # 3 nodes on 3x2 ttsim override
        ((3, 2), 6, (3, 2)),  # full 3x2 grid
        ((8, 4), 8, (8, 1)),  # 8-node row on full QSR ttsim
        ((8, 4), 16, (8, 2)),  # 16-node on full QSR ttsim
        ((8, 4), 32, (8, 4)),  # 32-node full QSR ttsim
    ],
)
def test_receiver_grid_layouts(monkeypatch, grid_xy, nodes, expected_grid):
    monkeypatch.delenv("TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE", raising=False)
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", str(nodes))
    dev = _fake_device(*grid_xy, dram_x=8)
    assert prefetch._receiver_grid(dev) == expected_grid
    cores, grid = prefetch._receivers(dev)
    assert grid == expected_grid
    assert len(cores) == nodes
    assert len(set(cores)) == nodes


def test_receiver_grid_rejects_oversized_nodes(monkeypatch, expect_error):
    monkeypatch.delenv("TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE", raising=False)
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "32")
    with expect_error(RuntimeError, "no rectangle fits"):
        prefetch._receiver_grid(_fake_device(3, 2, dram_x=2))


@pytest.mark.parametrize(
    "dram_x, nodes, expected_banks",
    [
        (1, 2, 1),
        (2, 2, 2),  # baseline quasar_32_arch.yaml
        (8, 2, 2),  # 8-bank 32 GiB ttsim (#67000) with 2 nodes
        (2, 3, 1),  # Saturn 3-node on 2-bank descriptor stays uniform (3 % 1 == 0)
        (8, 3, 3),  # Saturn 3-node on 8-bank descriptor uses 3 banks (1 recv/bank)
        (3, 3, 3),  # 3-bank Saturn / 3 nodes
        (12, 3, 3),  # QSR3.A2 12-bank with 3 nodes
        (8, 8, 8),  # 8-bank 32 GiB ttsim with 8 nodes
        (8, 16, 8),  # 8-bank 32 GiB ttsim with 16 nodes (2 recv/bank)
        (8, 32, 8),  # 8-bank 32 GiB ttsim with 32 nodes (4 recv/bank)
        (2, 32, 2),  # 2-bank descriptor with 32 nodes (16 recv/bank)
    ],
)
def test_dram_banks_uniform_topology(monkeypatch, dram_x, nodes, expected_banks):
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", str(nodes))
    dev = _fake_device(8, 4, dram_x=dram_x)
    banks = prefetch._dram_banks(dev)
    assert banks == expected_banks
    assert nodes % banks == 0

    receivers, _ = prefetch._receivers(dev)
    mapping = prefetch._bank_to_receivers(receivers, banks)
    assert len(mapping) == banks
    # Every bank has the exact same receiver count, disjoint receivers, matching ROUND_ROBIN_1D.
    expected_per_bank = nodes // banks
    seen = {}
    for bank, cores in mapping:
        assert len(cores) == expected_per_bank
        for slab, core in enumerate(cores):
            global_idx = bank + slab * banks
            assert core == receivers[global_idx]
            assert core not in seen
            seen[core] = global_idx
    assert len(seen) == nodes


def test_dram_banks_env_override_validation(monkeypatch, expect_error):
    dev = _fake_device(8, 4, dram_x=8)
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "8")
    monkeypatch.setenv("GPT_OSS_PREFETCH_DRAM_BANKS", "4")
    assert prefetch._dram_banks(dev) == 4

    monkeypatch.setenv("GPT_OSS_PREFETCH_DRAM_BANKS", "3")
    with expect_error(ValueError, "must divide"):
        prefetch._dram_banks(dev)

    monkeypatch.setenv("GPT_OSS_PREFETCH_DRAM_BANKS", "16")
    with expect_error(ValueError, "out of range"):
        prefetch._dram_banks(dev)


def test_tile_bytes_includes_quasar_mx_formats():
    assert prefetch._tile_bytes(ttnn.bfloat16) == 2048
    assert prefetch._tile_bytes(ttnn.bfloat8_b) == 1088
    assert prefetch._tile_bytes(ttnn.bfloat4_b) == 576
    if hasattr(ttnn, "float32"):
        assert prefetch._tile_bytes(ttnn.float32) == 4096
    if hasattr(ttnn, "mxfp4"):
        assert prefetch._tile_bytes(ttnn.mxfp4) == 544
    if hasattr(ttnn, "mxfp8_e4m3"):
        assert prefetch._tile_bytes(ttnn.mxfp8_e4m3) == 1056
    if hasattr(ttnn, "mxint8"):
        assert prefetch._tile_bytes(ttnn.mxint8) == 1056
    if hasattr(ttnn, "mxint2"):
        assert prefetch._tile_bytes(ttnn.mxint2) == 288


def test_120b_projection_width_fits_saturn_3node_and_2node(monkeypatch):
    """Verify GPT-OSS-120B projections under Saturn 1x3 (3 nodes) and 2-node topologies."""
    dev_saturn = _fake_device(1, 3, dram_x=8)
    dtype = getattr(ttnn, "mxfp4", ttnn.bfloat16)

    # Saturn 3-node: experts (TP=1 N=2880 -> 90 tiles, TP=8 N=384 -> 12 tiles) and o_proj (2880) fit cleanly;
    # wqkv (5120 -> 160 tiles) does not divide by 3 and falls back gracefully to DRAM.
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "3")
    assert prefetch._width_fits(_fake_weight((1, 128, 2880, 2880), dtype, dev_saturn))
    assert prefetch._width_fits(_fake_weight((1, 128, 2880, 384), dtype, dev_saturn))
    assert prefetch._width_fits(_fake_weight((4096, 2880), ttnn.bfloat16, dev_saturn))
    assert not prefetch._width_fits(_fake_weight((2880, 5120), ttnn.bfloat16, dev_saturn))

    # 2-node: 120B 128-expert router (N=128 -> 4 tiles) prefetches (unlike 20B's 32-expert router).
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "2")
    assert prefetch._width_fits(_fake_weight((2880, 128), ttnn.bfloat16, dev_saturn))
    assert not prefetch._width_fits(_fake_weight((2880, 32), ttnn.bfloat16, dev_saturn))


# ---------------------------------------------------------------------------
# W1.3: gate_up_output_memory_config tile-byte fix & Saturn Slide 2/3 budgets
# ---------------------------------------------------------------------------


def test_gate_up_output_memory_config_accounts_for_quasar_bf16(monkeypatch):
    """Verify gate_up_output_memory_config uses actual tile bytes instead of hardcoded bfloat8_b (1088 B).

    For 120B TP=8 (128 experts, width=384 -> 12 tiles, 1536 tiles total) on an 8-core 3 MiB L1 grid:
    - Old hardcoded 1088 B: 4 * 1536 * 1088 / 8 = 835,584 B <= 1.5 MiB -> wrongly chose L1!
    - Actual Quasar BF16 (2048 B): 4 * 1536 * 2048 / 8 = 1,572,864 B == 1.5 MiB (1536 KiB)
      and on Saturn 1x3 (3 cores, 3 MiB L1): 4.19 MiB > 1.5 MiB -> DRAM.
    """
    dev_8core_3m = _fake_device(4, 2, dram_x=8, l1_bank_size=_SATURN_L1_BYTES)
    dev_saturn_1x3 = _fake_device(1, 3, dram_x=8, l1_bank_size=_SATURN_L1_BYTES)

    def _fake_device_info(dev):
        return SimpleNamespace(l1_bank_size=dev.l1_bank_size)

    monkeypatch.setattr(ttnn._ttnn.reports, "get_device_info", _fake_device_info)

    # Non-Quasar (e.g. Blackhole) with bfloat8_b (1088 B): 128 experts x 384 on 8 cores fits in half of 3 MiB L1.
    monkeypatch.setattr(experts_decode, "is_quasar", lambda: False)
    assert (
        experts_decode.gate_up_output_memory_config(128, 384, dev_8core_3m, dtype=ttnn.bfloat8_b)
        == ttnn.L1_MEMORY_CONFIG
    )

    # Quasar promotes bfloat8_b -> bfloat16 (2048 B): 128 experts x 416 (13 tiles) on 8 cores exceeds 1.5 MiB -> DRAM.
    monkeypatch.setattr(experts_decode, "is_quasar", lambda: True)
    assert (
        experts_decode.gate_up_output_memory_config(128, 416, dev_8core_3m, dtype=ttnn.bfloat8_b)
        == ttnn.DRAM_MEMORY_CONFIG
    )
    # On Saturn 1x3 (3 MiB L1), both 120B TP=1 (2880) and TP=8 (384) must spill to DRAM.
    assert (
        experts_decode.gate_up_output_memory_config(128, 2880, dev_saturn_1x3, dtype=ttnn.bfloat8_b)
        == ttnn.DRAM_MEMORY_CONFIG
    )
    assert (
        experts_decode.gate_up_output_memory_config(128, 384, dev_saturn_1x3, dtype=ttnn.bfloat8_b)
        == ttnn.DRAM_MEMORY_CONFIG
    )

    # Native 8-bit MXFP8 (1056 B/tile) on 8-core 3 MiB L1 fits 128 x 384 in L1 (811 KiB <= 1.5 MiB).
    if hasattr(ttnn, "mxfp8_e4m3"):
        assert (
            experts_decode.gate_up_output_memory_config(128, 384, dev_8core_3m, dtype=ttnn.mxfp8_e4m3)
            == ttnn.L1_MEMORY_CONFIG
        )


def test_saturn_gpt_oss_120b_memory_budget_contracts():
    """Enforce Saturn Slide 2 (1-Mod B=1 S=128K) & Slide 3 (8-Mod TP=8 B=4 S=128K) memory budgets.

    Architecture constants from models/experimental/ops/quasar/gpt_oss/configs/gpt-oss-120b/config.json.
    """
    n_layers = 36
    n_full_attn_layers = n_layers // 2  # 18 full-attention + 18 sliding-window-128 layers
    n_swa_layers = n_layers // 2
    swa_window = 128
    hidden = 2880
    intermediate = 2880
    num_experts = 128
    num_kv_heads = 8
    head_dim = 64
    vocab = 201088
    seq_len = 128 * 1024

    # 1. MXFP4 expert weights (544 B per 32x32 tile = 0.53125 B/elem) + BF16 dense weights
    mxfp4_bytes_per_elem = 544 / 1024
    expert_elems_per_layer = num_experts * 3 * hidden * intermediate
    dense_attn_elems_per_layer = hidden * 5120 + 4096 * hidden + hidden * num_experts
    embed_and_lm_head_elems = 2 * vocab * hidden

    total_120b_mxfp4_bytes = (
        n_layers * (expert_elems_per_layer * mxfp4_bytes_per_elem + dense_attn_elems_per_layer * 2)
        + embed_and_lm_head_elems * 2
    )
    tp8_per_mod_120b_bytes = total_120b_mxfp4_bytes / 8
    # Full 120B MXFP4 (~61 GB) lives in HBF; per-module TP=8 shard (~7.6 GB) fits in 32 GiB 8-view ttsim DRAM.
    assert 55 * _GIB < total_120b_mxfp4_bytes < 68 * _GIB
    assert tp8_per_mod_120b_bytes < 10 * _GIB

    # Full 24-layer 20B MXFP4 (~10.2 GB) also fits inside 32 GiB 8-view ttsim DRAM.
    total_20b_mxfp4_bytes = (
        24 * (32 * 3 * hidden * intermediate * mxfp4_bytes_per_elem + dense_attn_elems_per_layer * 2)
        + embed_and_lm_head_elems * 2
    )
    assert total_20b_mxfp4_bytes < 16 * _GIB

    # 2. Hybrid KV cache at S=128K (18 full-attn layers at 128K + 18 SWA layers at 128 tokens)
    kv_8bit_b1_1mod = (n_full_attn_layers * seq_len + n_swa_layers * swa_window) * 2 * num_kv_heads * head_dim * 1
    kv_8bit_b4_tp8_per_mod = kv_8bit_b1_1mod * 4 / 8
    assert abs(kv_8bit_b1_1mod / _GIB - 2.25) < 0.01
    assert abs(kv_8bit_b4_tp8_per_mod / _GIB - 1.125) < 0.01

    # 3. 1K-chunk prefill peak activation envelope <= 37 MiB (Saturn L1 + L3 budget).
    # Attention and MoE execute sequentially in DecoderLayer (attention intermediates are freed before MLP).
    chunk_tokens = 1024
    peak_attn_1k_bf16_bytes = chunk_tokens * (hidden + hidden + 5120 + hidden) * 2  # ~26.9 MiB
    peak_moe_1k_bf16_bytes = chunk_tokens * (hidden + hidden + 4 * intermediate) * 2  # ~33.75 MiB (routed top-4)
    assert max(peak_attn_1k_bf16_bytes, peak_moe_1k_bf16_bytes) <= 37 * _MIB

    # 4. Saturn 3 MiB per-core L1 envelope: MXFP4 2-K-block prefetch ring on 3 nodes fits well inside 1 MiB budget
    mxfp4_ring_3node_tp1 = 2 * 2 * (90 // 3) * 544  # 2 double-buf * 2 K-blocks * 30 N-tiles * 544 B = 65,280 B
    mxfp4_ring_3node_tp8 = 2 * 2 * (12 // 3) * 544  # 2 double-buf * 2 K-blocks * 4 N-tiles * 544 B = 8,704 B
    assert mxfp4_ring_3node_tp1 < prefetch._RING_BUDGET
    assert mxfp4_ring_3node_tp8 < prefetch._RING_BUDGET
    # Even with the ring reserved, > 2.5 MiB remains per Saturn core for matmul output & partial buffers.
    assert _SATURN_L1_BYTES - mxfp4_ring_3node_tp1 > 2.5 * _MIB
