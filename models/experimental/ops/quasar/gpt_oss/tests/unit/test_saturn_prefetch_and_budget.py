# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit tests for parameterized prefetcher topology and expert L1 output sizing.

No device is opened: every test runs purely on the host in milliseconds.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.tt.attention.kv_cache import (
    get_kv_memory_config,
    paged_kv_cache_geometry,
)
from models.experimental.ops.quasar.gpt_oss.tt.experts import decode as experts_decode
from models.experimental.ops.quasar.gpt_oss.tt.experts import prefill as experts_prefill
from models.experimental.ops.quasar.gpt_oss.tt.experts.config import ProgramConfig as ExpertProgramConfig
from models.experimental.ops.quasar.gpt_oss.tt.experts.weights import _pad_sharded_dim
from models.experimental.ops.quasar.gpt_oss.tt.model_config import resolve_max_prefill_chunk_size
from models.experimental.ops.quasar.gpt_oss.utils import quasar_dtype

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
# Parameterized NUM_PREFETCH_NODES, receiver grids, and DRAM banks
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
        (2, 2, 2),  # 2-bank descriptor with 2 nodes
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
# Expert L1 output memory config and ring sizing under 3 MiB L1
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


def test_saturn_mxfp4_ring_fits_3mib_l1(monkeypatch):
    """Verify MXFP4 120B expert prefetch rings on 3 nodes expand to 16 K-blocks and leave >2.5 MiB on Saturn L1."""
    if not hasattr(ttnn, "mxfp4"):
        pytest.skip("ttnn.mxfp4 is not available in this build")
    monkeypatch.delenv("GPT_OSS_PREFETCH_RING_BLOCKS", raising=False)
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "3")
    dev_saturn = _fake_device(1, 3, dram_x=8)
    tp1_ring = prefetch._expert_ring_bytes(_fake_weight((1, 128, 2880, 2880), ttnn.mxfp4, dev_saturn))
    tp8_ring = prefetch._expert_ring_bytes(_fake_weight((1, 128, 2880, 384), ttnn.mxfp4, dev_saturn))
    assert tp1_ring == 16 * 2 * (90 // 3) * 544  # 522,240 B (510 KiB)
    assert tp8_ring == 16 * 2 * (12 // 3) * 544  # 69,632 B (68 KiB)
    assert tp1_ring < prefetch._RING_BUDGET
    assert tp8_ring < prefetch._RING_BUDGET
    assert _SATURN_L1_BYTES - tp1_ring > 2.5 * _MIB


def test_prefetch_ring_expansion_default_cap_and_override(monkeypatch, expect_error):
    """Ring sizing expands to 16 even K-blocks within 512 KiB by default, preserves 2-block min, and honors override."""
    monkeypatch.delenv("GPT_OSS_PREFETCH_RING_BLOCKS", raising=False)

    # 120B TP=8 MXFP4 on 2 nodes: 1 K-block = 2 * 6 * 544 = 6,528 B -> 16 blocks = 104,448 B.
    assert prefetch._ring_bytes_for_block(6528) == 16 * 6528
    # 120B TP=1 MXFP4 on 2 nodes: 1 K-block = 48,960 B -> capped at 10 even blocks (489,600 B <= 512 KiB).
    assert prefetch._ring_bytes_for_block(48960) == 10 * 48960
    assert prefetch._ring_bytes_for_block(48960) <= prefetch._DEFAULT_RING_EXPANSION_CAP
    # Large BF16 block (300 KiB) stays at the 2-block minimum (600 KiB <= _RING_BUDGET).
    assert prefetch._ring_bytes_for_block(300 * 1024) == 2 * 300 * 1024

    # Explicit opt-back to 2 K-blocks and deep override up to _RING_BUDGET.
    monkeypatch.setenv("GPT_OSS_PREFETCH_RING_BLOCKS", "2")
    assert prefetch._ring_bytes_for_block(6528) == 2 * 6528

    monkeypatch.setenv("GPT_OSS_PREFETCH_RING_BLOCKS", "64")
    assert prefetch._ring_bytes_for_block(6528) == 64 * 6528  # 417,792 B
    # Override expansion stays within _MAX_DFB_BYTES (1,048,560 B) so BF16 [1024, 512] on 2 nodes
    # (16,384 B/block) caps at 62 blocks (1,015,808 B) instead of 64 (1,048,576 B > _MAX_DFB_BYTES).
    assert prefetch._ring_bytes_for_block(16384) == 62 * 16384
    assert prefetch._ring_bytes_for_block(16384) <= prefetch._MAX_DFB_BYTES

    # Odd target rounds down to an even block count so pusher half_ring is exact.
    monkeypatch.setenv("GPT_OSS_PREFETCH_RING_BLOCKS", "9")
    assert prefetch._ring_bytes_for_block(6528) == 8 * 6528

    monkeypatch.setenv("GPT_OSS_PREFETCH_RING_BLOCKS", "1")
    with expect_error(ValueError, ">= 2"):
        prefetch._ring_bytes_for_block(6528)

    # Cap rounding can make width-1 rings larger than width-2 rings (e.g. MXFP8 N=2880 on 2 nodes:
    # width 2 -> 4*95040 = 380,160 B vs width 1 -> 10*47520 = 475,200 B); _expert_ring_bytes must
    # reserve at least the max across every supported K-block width.
    if hasattr(ttnn, "mxfp8_e4m3"):
        monkeypatch.delenv("GPT_OSS_PREFETCH_RING_BLOCKS", raising=False)
        monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "2")
        dev_2n = _fake_device(3, 2, dram_x=2)
        reserved = prefetch._expert_ring_bytes(_fake_weight((1, 32, 2880, 2880), ttnn.mxfp8_e4m3, dev_2n))
        for k_block in (1, 2):
            need = prefetch._sparse_ring_bytes(SimpleNamespace(in0_block_w=k_block, per_core_N=45), ttnn.mxfp8_e4m3)
            assert reserved >= need
        assert reserved == 475200


# ---------------------------------------------------------------------------
# Opt-in Quasar MX dtype resolution & native NdShardSpec cache contracts
# ---------------------------------------------------------------------------


def test_quasar_dtype_resolution_defaults_and_opt_in(monkeypatch, expect_error):
    for var in ("QSR_BFP8_DTYPE", "QSR_BFP4_DTYPE", "QSR_NATIVE_MXFP4", "BF8_AS_MXFP8P", "BF8_AS_MXFP8R"):
        monkeypatch.delenv(var, raising=False)

    # Default: preserve existing Quasar BF16 behavior and cache directory suffix.
    assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat8_b) == ttnn.bfloat16
    assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat4_b) == ttnn.bfloat16
    assert quasar_dtype.quasar_cache_suffix() == "_quasar_bf16"

    # Opt-in native MXFP4 experts (bfloat4_b -> mxfp4) while keeping bfloat8_b -> bf16.
    if hasattr(ttnn, "mxfp4"):
        monkeypatch.setenv("QSR_NATIVE_MXFP4", "1")
        assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat4_b) == ttnn.mxfp4
        assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat8_b) == ttnn.bfloat16
        assert quasar_dtype.quasar_cache_suffix() == "_quasar_bfp8_bf16_bfp4_mxfp4"
        assert quasar_dtype.is_mx_dtype(ttnn.mxfp4)

    # Opt-in MXFP8P (e4m3) + MXFP4 combined.
    if hasattr(ttnn, "mxfp8_e4m3") and hasattr(ttnn, "mxfp4"):
        monkeypatch.setenv("BF8_AS_MXFP8P", "1")
        assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat8_b) == ttnn.mxfp8_e4m3
        assert quasar_dtype.quasar_cache_suffix() == "_quasar_bfp8_mxfp8p_bfp4_mxfp4"
        # Activations and KV caches stay in bfloat16 even when MXFP8 weight flags are enabled,
        # while explicit native MX dtypes pass through unchanged.
        assert quasar_dtype.resolve_quasar_activation_dtype(ttnn.bfloat8_b) == ttnn.bfloat16
        assert quasar_dtype.resolve_quasar_activation_dtype(ttnn.bfloat4_b) == ttnn.bfloat16
        assert quasar_dtype.resolve_quasar_activation_dtype(ttnn.mxfp4) == ttnn.mxfp4

    # Explicit QSR_BFP8_DTYPE overrides shorthand flags; invalid values raise ValueError.
    if hasattr(ttnn, "mxfp8_e5m2"):
        monkeypatch.setenv("QSR_BFP8_DTYPE", "mxfp8r")
        assert quasar_dtype.resolve_quasar_dtype(ttnn.bfloat8_b) == ttnn.mxfp8_e5m2
        assert quasar_dtype.quasar_cache_suffix() == "_quasar_bfp8_mxfp8r_bfp4_mxfp4"

    monkeypatch.setenv("QSR_BFP4_DTYPE", "not_a_dtype")
    with expect_error(ValueError, "not recognized"):
        quasar_dtype.resolve_quasar_block_float_dtypes()


def test_prefetch_cache_dir_suffix_and_native_load_memory_config(monkeypatch):
    dev_1x1 = _fake_device(4, 2, dram_x=8)
    dev_multi = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=4, y=2),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        get_num_devices=lambda: 8,
    )
    monkeypatch.delenv("PREFETCH_WITH_SPARSE_MATMUL", raising=False)
    monkeypatch.delenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", raising=False)
    monkeypatch.delenv("GPT_OSS_PREFETCH_NODES", raising=False)
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)

    assert prefetch.cache_dir_suffix(dev_1x1) == ""
    assert (
        prefetch.weight_memory_config_for_load(dev_1x1, (1, 128, 2880, 384), ttnn.bfloat4_b, grouped=True)
        == ttnn.DRAM_MEMORY_CONFIG
    )

    # Enable sparse + experimental prefetch on Saturn 3-node (uses 3 of 8 DRAM banks).
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "3")
    assert prefetch.cache_dir_suffix(dev_1x1) == "_prefetch_sd_n3_b3"
    assert prefetch.cache_dir_suffix(dev_multi) == "_prefetch_sd_n3_b3"

    # Widths divisible by 3*32=96 receive an NdShardSpec MemoryConfig; non-divisible widths stay on DRAM.
    captured = {}

    def _fake_weight_mem_cfg(device, shape, *, grouped, nodes=None):
        captured["last"] = (shape, grouped, nodes)
        return SimpleNamespace(nd_shard_spec=("nd", shape, grouped, nodes))

    monkeypatch.setattr(prefetch, "_weight_memory_config", _fake_weight_mem_cfg)

    mem_exp = prefetch.weight_memory_config_for_load(dev_1x1, (1, 128, 2880, 384), ttnn.bfloat4_b, grouped=True)
    assert mem_exp.nd_shard_spec == ("nd", (1, 128, 2880, 384), True, 3)

    # wqkv N=5120 is not divisible by 96 -> stays on DRAM_MEMORY_CONFIG.
    assert (
        prefetch.weight_memory_config_for_load(dev_1x1, (1, 1, 2880, 5120), ttnn.bfloat8_b, grouped=False)
        == ttnn.DRAM_MEMORY_CONFIG
    )
    # Multi-device meshes (e.g. 1x8 TP=8) also load directly into per-device NdShardSpec MemoryConfig.
    mem_multi = prefetch.weight_memory_config_for_load(dev_multi, (1, 128, 2880, 384), ttnn.bfloat4_b, grouped=True)
    assert mem_multi.nd_shard_spec == ("nd", (1, 128, 2880, 384), True, 3)


def test_tp8_mx_expert_intermediate_padding_preserves_swiglu():
    """Zero-padding each TP=8 shard's intermediate dim (360 -> 384) preserves exact SwiGLU math."""
    import torch

    torch.manual_seed(0)
    tp, raw_i, pad = 8, 360, 24
    total_i = tp * raw_i  # 2880 (GPT-OSS-120B intermediate_size)
    E, H = 2, 64

    x = torch.randn(4, H)
    gate = torch.randn(1, E, H, total_i)
    up = torch.randn(1, E, H, total_i)
    gate_b = torch.randn(1, E, total_i)
    up_b = torch.randn(1, E, total_i)
    down = torch.randn(1, E, total_i, H)

    gate_p = _pad_sharded_dim(gate, dim=-1, num_shards=tp, pad_per_shard=pad)
    up_p = _pad_sharded_dim(up, dim=-1, num_shards=tp, pad_per_shard=pad)
    gate_bp = _pad_sharded_dim(gate_b, dim=-1, num_shards=tp, pad_per_shard=pad)
    up_bp = _pad_sharded_dim(up_b, dim=-1, num_shards=tp, pad_per_shard=pad)
    down_p = _pad_sharded_dim(down, dim=-2, num_shards=tp, pad_per_shard=pad)

    assert gate_p.shape[-1] == tp * (raw_i + pad)
    assert down_p.shape[-2] == tp * (raw_i + pad)
    assert (raw_i + pad) % 32 == 0

    # Per-shard forward across all 8 TP shards must match unpadded shard output exactly.
    for r in range(tp):
        g_raw = x @ gate[0, 0, :, r * raw_i : (r + 1) * raw_i] + gate_b[0, 0, r * raw_i : (r + 1) * raw_i]
        u_raw = x @ up[0, 0, :, r * raw_i : (r + 1) * raw_i] + up_b[0, 0, r * raw_i : (r + 1) * raw_i]
        ref = (g_raw * torch.sigmoid(1.702 * g_raw) * (u_raw + 1.0)) @ down[0, 0, r * raw_i : (r + 1) * raw_i, :]

        p_i = raw_i + pad
        g_pad = x @ gate_p[0, 0, :, r * p_i : (r + 1) * p_i] + gate_bp[0, 0, r * p_i : (r + 1) * p_i]
        u_pad = x @ up_p[0, 0, :, r * p_i : (r + 1) * p_i] + up_bp[0, 0, r * p_i : (r + 1) * p_i]
        got = (g_pad * torch.sigmoid(1.702 * g_pad) * (u_pad + 1.0)) @ down_p[0, 0, r * p_i : (r + 1) * p_i, :]
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_align_mxfp4_input_preserves_output_dtype(monkeypatch):
    """Casting BF16 input_a to MXFP4 preserves BF16 output dtype unless caller overrides it."""
    mxfp4 = getattr(ttnn, "mxfp4", None)
    if mxfp4 is None:
        pytest.skip("ttnn.mxfp4 not available in this build")

    cast_calls = []

    def _fake_typecast(tensor, dtype):
        cast_calls.append((tensor.dtype, dtype))
        return SimpleNamespace(dtype=dtype)

    monkeypatch.setattr(ttnn, "typecast", _fake_typecast)

    bf16_a = SimpleNamespace(dtype=ttnn.bfloat16)
    mx_w = SimpleNamespace(dtype=mxfp4)

    # No explicit output dtype: original BF16 dtype is preserved.
    kwargs = {}
    aligned_a, cast_a = prefetch._align_mxfp4_input_a(bf16_a, mx_w, kwargs)
    assert cast_a is True
    assert aligned_a.dtype == mxfp4
    assert kwargs["dtype"] == ttnn.bfloat16

    # Explicit dtype override is honored.
    explicit_kwargs = {"dtype": mxfp4}
    _, cast_a = prefetch._align_mxfp4_input_a(bf16_a, mx_w, explicit_kwargs)
    assert cast_a is True
    assert explicit_kwargs["dtype"] == mxfp4

    # Explicit optional_output_tensor is left untouched (dtype not injected).
    opt_out_kwargs = {"optional_output_tensor": object()}
    _, cast_a = prefetch._align_mxfp4_input_a(bf16_a, mx_w, opt_out_kwargs)
    assert cast_a is True
    assert "dtype" not in opt_out_kwargs


def test_topk_router_keeps_interleaved_weight_when_fused_op_enabled(monkeypatch):
    """When TopKRouter uses the fused topk_router_gpt op (128 experts, non-BH), self.weight must stay
    DRAM-interleaved even with PREFETCH_WITH_EXPERIMENTAL_MATMUL=1."""
    from models.experimental.ops.quasar.gpt_oss.tt.topk import TopKRouter

    fake_dev = SimpleNamespace(
        arch=lambda: "quasar",
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=4, y=2),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        get_num_devices=lambda: 1,
    )
    fake_nd_mem = SimpleNamespace(nd_shard_spec=("nd", "router"))
    as_tensor_mem_cfgs = []

    def _fake_as_tensor(*args, **kwargs):
        as_tensor_mem_cfgs.append(kwargs.get("memory_config"))
        return SimpleNamespace(memory_config=lambda: kwargs.get("memory_config"), deallocate=lambda *a, **k: None)

    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda dev: False)
    monkeypatch.setattr(ttnn, "as_tensor", _fake_as_tensor)
    monkeypatch.setattr(ttnn, "init_device_compute_kernel_config", lambda *a, **k: None)
    monkeypatch.setattr(prefetch, "weight_memory_config_for_load", lambda *a, **k: fake_nd_mem)
    monkeypatch.setattr(prefetch, "prepare_dense_weight", lambda w: SimpleNamespace(prepared_from=w))

    # 128 experts -> use_fused_op=True -> self.weight loads on DRAM_MEMORY_CONFIG, prefetched copy separate.
    hf_128 = SimpleNamespace(num_experts_per_tok=4, num_local_experts=128, hidden_size=2880)
    router_128 = TopKRouter(fake_dev, hf_128, state_dict=None)
    assert router_128.use_fused_op is True
    assert as_tensor_mem_cfgs[0] == ttnn.DRAM_MEMORY_CONFIG
    assert router_128.weight.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert router_128.prefetched_weight is not router_128.weight

    # 32 experts -> use_fused_op=False -> loads directly into the prefetch NdShardSpec memory config.
    as_tensor_mem_cfgs.clear()
    hf_32 = SimpleNamespace(num_experts_per_tok=4, num_local_experts=32, hidden_size=2880)
    router_32 = TopKRouter(fake_dev, hf_32, state_dict=None)
    assert router_32.use_fused_op is False
    assert as_tensor_mem_cfgs[0] is fake_nd_mem


def test_prefill_chunk_and_routed_env_resolution(monkeypatch, expect_error):
    for var in (
        "GPT_OSS_MAX_PREFILL_CHUNK_SIZE",
        "GPT_OSS_ROUTED_PREFILL",
        "GPT_OSS_EXPERT_PREFILL_CHUNK_SIZE",
        "GPT_OSS_EXPERT_DOWN_SPLIT_SIZE",
    ):
        monkeypatch.delenv(var, raising=False)

    # Defaults: Quasar caps prefill chunks to 1024 and enables dynamic group-sparse MoE prefill.
    assert resolve_max_prefill_chunk_size(quasar=True) == 1024
    assert resolve_max_prefill_chunk_size(quasar=False) == 128 * 1024
    assert experts_prefill.routed_prefill_enabled(quasar=True) is True
    assert experts_prefill.routed_prefill_enabled(quasar=False) is False

    cfg = ExpertProgramConfig(sequence_chunk_size=4096, base_down_split_size=1024)
    assert experts_prefill.resolve_expert_prefill_chunk_size(cfg, quasar=True) == 1024
    assert experts_prefill.resolve_expert_prefill_chunk_size(cfg, quasar=False) == 4096
    assert experts_prefill.resolve_expert_down_split_size(cfg, seq_len=1024) == 1024

    # Explicit overrides take precedence.
    monkeypatch.setenv("GPT_OSS_MAX_PREFILL_CHUNK_SIZE", "256")
    monkeypatch.setenv("GPT_OSS_ROUTED_PREFILL", "0")
    monkeypatch.setenv("GPT_OSS_EXPERT_PREFILL_CHUNK_SIZE", "128")
    monkeypatch.setenv("GPT_OSS_EXPERT_DOWN_SPLIT_SIZE", "64")
    assert resolve_max_prefill_chunk_size(quasar=True) == 256
    assert experts_prefill.routed_prefill_enabled(quasar=True) is False
    assert experts_prefill.resolve_expert_prefill_chunk_size(cfg, quasar=True) == 128
    assert experts_prefill.resolve_expert_down_split_size(cfg, seq_len=1024) == 64

    # Non-multiple of 32 is rejected.
    monkeypatch.setenv("GPT_OSS_MAX_PREFILL_CHUNK_SIZE", "50")
    with expect_error(ValueError, "multiple of 32"):
        resolve_max_prefill_chunk_size(quasar=True)

    monkeypatch.setenv("GPT_OSS_EXPERT_PREFILL_CHUNK_SIZE", "48")
    with expect_error(ValueError, "multiple of 32"):
        experts_prefill.resolve_expert_prefill_chunk_size(cfg, quasar=True)

    monkeypatch.setenv("GPT_OSS_EXPERT_DOWN_SPLIT_SIZE", "0")
    with expect_error(ValueError, "multiple of 32"):
        experts_prefill.resolve_expert_down_split_size(cfg, seq_len=1024)


def test_saturn_prefill_37mib_intermediate_budget(monkeypatch):
    """Verify resolved Quasar defaults for 1K attention + 120B TP=8 MoE prefill fit Saturn's 37 MiB L1+L3 budget."""
    for var in ("GPT_OSS_EXPERT_PREFILL_CHUNK_SIZE", "GPT_OSS_EXPERT_DOWN_SPLIT_SIZE"):
        monkeypatch.delenv(var, raising=False)

    saturn_l1_l3_budget = 37 * _MIB
    bf16_tile_bytes = 2048
    mxfp8_tile_bytes = 1056
    cfg = ExpertProgramConfig(sequence_chunk_size=4096, base_down_split_size=1024)
    prefill_chunk = resolve_max_prefill_chunk_size(quasar=True)
    assert prefill_chunk == 1024

    # GPT-OSS-120B TP=8 per-device dims: hidden=2880, intermediate=384 (360 padded to tile),
    # local_qkv = (64 + 2*8) * 64 / 8 = 640, E=128 experts.
    for tile_bytes in (bf16_tile_bytes, mxfp8_tile_bytes):
        expert_chunk = experts_prefill.resolve_expert_prefill_chunk_size(
            cfg,
            quasar=True,
            prefill_chunk_tokens=prefill_chunk,
            num_experts=128,
            intermediate_per_device=384,
            hidden_size=2880,
            activation_tile_bytes=tile_bytes,
        )
        down_split = experts_prefill.resolve_expert_down_split_size(
            cfg,
            expert_chunk,
            quasar=True,
            prefill_chunk_tokens=prefill_chunk,
            num_experts=128,
            intermediate_per_device=384,
            hidden_size=2880,
            activation_tile_bytes=tile_bytes,
        )
        assert expert_chunk % 32 == 0 and expert_chunk >= 32
        assert down_split % 32 == 0 and down_split >= 32
        budget = experts_prefill.estimate_prefill_peak_intermediate_bytes(
            prefill_chunk_tokens=prefill_chunk,
            expert_chunk_tokens=expert_chunk,
            down_split_tokens=down_split,
            num_experts=128,
            intermediate_per_device=384,
            hidden_size=2880,
            local_qkv_dim=640,
            activation_tile_bytes=tile_bytes,
        )
        assert budget["attention_bytes"] < 15 * _MIB
        assert budget["peak_bytes"] <= saturn_l1_l3_budget
        # Verify the down-routing stage (which explicitly counts the tile-padded [1, E, split, 32]
        # routing buffer after down_input_split is freed) also stays within budget.
        assert budget["moe_down_bytes"] <= saturn_l1_l3_budget

    # Realistic lifetime accounting: with retained 1K outer input + residual + 3x gate buffers,
    # 128-token BF16 chunks and 256-token MXFP8 chunks both exceed 37 MiB.
    too_large_bf16 = experts_prefill.estimate_prefill_peak_intermediate_bytes(
        prefill_chunk_tokens=1024,
        expert_chunk_tokens=128,
        down_split_tokens=32,
        num_experts=128,
        intermediate_per_device=384,
        hidden_size=2880,
        local_qkv_dim=640,
        activation_tile_bytes=bf16_tile_bytes,
    )
    assert too_large_bf16["moe_gate_up_bytes"] > saturn_l1_l3_budget

    too_large_mxfp8 = experts_prefill.estimate_prefill_peak_intermediate_bytes(
        prefill_chunk_tokens=1024,
        expert_chunk_tokens=256,
        down_split_tokens=64,
        num_experts=128,
        intermediate_per_device=384,
        hidden_size=2880,
        local_qkv_dim=640,
        activation_tile_bytes=mxfp8_tile_bytes,
    )
    assert too_large_mxfp8["moe_gate_up_bytes"] > saturn_l1_l3_budget

    # Sanity check: legacy unchunked 4096-token MoE chunk overflows Saturn's 37 MiB envelope.
    legacy_4k = experts_prefill.estimate_prefill_peak_intermediate_bytes(
        prefill_chunk_tokens=4096,
        expert_chunk_tokens=4096,
        down_split_tokens=1024,
        num_experts=128,
        intermediate_per_device=384,
        hidden_size=2880,
        local_qkv_dim=640,
        activation_tile_bytes=mxfp8_tile_bytes,
    )
    assert legacy_4k["peak_bytes"] > saturn_l1_l3_budget


def test_generator_chunk_sizing_supports_1k_quasar_and_preserves_2k_default(expect_error):
    """get_max_prefill_chunk_size and Generator.prefill_forward_single_user_text support 1K and
    non-power-of-two chunk overrides via gcd(2048, max_chunk) while keeping the 2048 default."""
    import torch

    from models.experimental.ops.quasar.gpt_oss.tt.model_config import resolve_min_prefill_chunk_size
    from models.ttt_compat.tt.common import get_max_prefill_chunk_size
    from models.ttt_compat.tt.generator import Generator

    # Default contract for other models still enforces 2048 alignment.
    assert get_max_prefill_chunk_size(4096, 4096) == 4096
    with expect_error(ValueError, "multiple of 2048"):
        get_max_prefill_chunk_size(4096, 1024)

    # Quasar GPT-OSS derives min_prefill_chunk_size = gcd(2048, max_prefill_chunk_size).
    assert resolve_min_prefill_chunk_size(1024) == 1024
    assert get_max_prefill_chunk_size(4096, 1024, min_chunk_size=1024) == 1024
    assert get_max_prefill_chunk_size(128 * 1024, 1024, min_chunk_size=1024) == 1024
    assert get_max_prefill_chunk_size(2048, 1024, min_chunk_size=1024) == 1024

    # Non-power-of-two overrides (e.g. 1536, 3072) pick the largest valid divisor of padded 4096.
    assert resolve_min_prefill_chunk_size(1536) == 512
    assert get_max_prefill_chunk_size(4096, 1536, min_chunk_size=512) == 1024
    assert resolve_min_prefill_chunk_size(3072) == 1024
    assert get_max_prefill_chunk_size(4096, 3072, min_chunk_size=1024) == 2048
    assert resolve_min_prefill_chunk_size(128 * 1024) == 2048

    # Exercise Generator.prefill_forward_single_user_text end-to-end for a 4096-token prompt with 1K chunks.
    seen_chunks = []

    class _FakeModel:
        def prepare_inputs_prefill(self, chunk_tokens, *, start_pos, page_table, chunk_page_table, **kwargs):
            return (chunk_tokens, None, None, page_table, chunk_page_table, start_pos)

        def ttnn_prefill_forward(self, chunk_tokens, *, chunk_start_idx, chunk_page_table, **kwargs):
            seen_chunks.append((chunk_tokens.shape[1], chunk_start_idx, chunk_page_table.shape[1]))
            return "logits"

    gen = Generator.__new__(Generator)
    gen.model = [_FakeModel()]
    gen.model_args = [SimpleNamespace(max_prefill_chunk_size=1024, min_prefill_chunk_size=1024)]
    gen._chunk_prefill_page_table = lambda pt, **kwargs: (pt, 64)
    gen._chunk_prefill_get_last_token = lambda **kwargs: -1

    tokens = torch.zeros(1, 4096, dtype=torch.int32)
    page_table = torch.arange(64, dtype=torch.int32).unsqueeze(0)
    out = gen.prefill_forward_single_user_text(
        tokens,
        page_table=page_table,
        user_id=0,
        last_token_idx=4095,
        kv_cache=[SimpleNamespace()],
    )
    assert out == "logits"
    assert seen_chunks == [(1024, 0, 16), (1024, 1024, 16), (1024, 2048, 16), (1024, 3072, 16)]


def test_chunk_page_table_preserves_users_row_sharded_isolation(monkeypatch):
    """Write tables keep -1 on padded tails & inactive rows; chunked SDPA read tables clamp <0 to 0."""
    import torch

    from models.experimental.ops.quasar.gpt_oss.tt.model import Model

    def _fake_from_torch(tensor, **kwargs):
        return SimpleNamespace(
            tensor=tensor.clone(),
            mapper=kwargs.get("mesh_mapper"),
            deallocate=lambda *a, **k: None,
        )

    monkeypatch.setattr(ttnn, "from_torch", _fake_from_torch)
    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda dev, dims, mesh_shape: ("shard2d", dims, mesh_shape))
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda dev: ("replicate",))
    monkeypatch.setattr(ttnn, "embedding", lambda toks, w, **kwargs: SimpleNamespace(shape=(1, 1, 64, 16)))

    def _make_model(users_row_sharded):
        m = Model.__new__(Model)
        m.mesh_device = SimpleNamespace(shape=(4, 2))
        m.users_row_sharded = users_row_sharded
        m.args = SimpleNamespace(max_local_batch_size=8, max_batch_size=32, max_seq_len=256)
        m._prefill_rope_slices = {}
        cos = torch.zeros(1, 1, 256, 64)
        sin = torch.zeros(1, 1, 256, 64)
        m.rope_setup = SimpleNamespace(cos_matrix_prefill=cos, sin_matrix_prefill=sin)
        m.embedding_weight = None
        return m

    tokens = torch.zeros(1, 64, dtype=torch.int32)
    # Padded prompt tail: last entry is -1 (write sentinel).
    full_pt = torch.tensor([[10, 11, 12, -1]], dtype=torch.int32)
    chunk_pt = torch.tensor([[12, -1]], dtype=torch.int32)

    # 1. Chunked users_row_sharded=True, global_user_id=17 -> target_row = 17 // 8 = 2.
    #    - tt_chunk_page_table (cache fill): keeps -1 on padded tail AND on inactive rows 0, 1, 3.
    #    - tt_page_table (SDPA read): clamps -1 -> 0 on padded tail AND uses 0 on inactive rows.
    m_sharded = _make_model(users_row_sharded=True)
    _, _, _, tt_pt, tt_cpt, _ = m_sharded.prepare_inputs_prefill(
        tokens,
        start_pos=64,
        page_table=full_pt,
        chunk_page_table=chunk_pt,
        global_user_id=17,
    )
    assert tt_pt.mapper == ("shard2d", (0, None), (4, 2))
    assert tt_cpt.mapper == ("shard2d", (0, None), (4, 2))
    assert tt_cpt.tensor.shape == (4, 2)
    assert torch.equal(tt_cpt.tensor[2], chunk_pt[0])
    for inactive_row in (0, 1, 3):
        assert torch.all(tt_cpt.tensor[inactive_row] == -1)
    assert torch.all(tt_pt.tensor >= 0)
    assert torch.equal(tt_pt.tensor[2], torch.tensor([10, 11, 12, 0], dtype=torch.int32))
    for inactive_row in (0, 1, 3):
        assert torch.all(tt_pt.tensor[inactive_row] == 0)

    # 2. Chunked users_row_sharded=False -> chunk_page_table preserves -1, page_table clamps -1 -> 0.
    m_rep = _make_model(users_row_sharded=False)
    _, _, _, tt_pt_r, tt_cpt_r, _ = m_rep.prepare_inputs_prefill(
        tokens,
        start_pos=64,
        page_table=full_pt,
        chunk_page_table=chunk_pt,
    )
    assert tt_pt_r.mapper == ("replicate",)
    assert tt_cpt_r.mapper == ("replicate",)
    assert torch.equal(tt_cpt_r.tensor, chunk_pt)
    assert torch.equal(tt_pt_r.tensor, torch.tensor([[10, 11, 12, 0]], dtype=torch.int32))

    # 3. Unchunked users_row_sharded=True (chunk_page_table=None) -> page_table is used for cache fill
    #    and therefore preserves -1 on padded tail and inactive rows.
    _, _, _, tt_pt_u, tt_cpt_u, _ = m_sharded.prepare_inputs_prefill(
        tokens,
        start_pos=0,
        page_table=full_pt,
        chunk_page_table=None,
        global_user_id=17,
    )
    assert tt_cpt_u is None
    assert torch.equal(tt_pt_u.tensor[2], full_pt[0])
    for inactive_row in (0, 1, 3):
        assert torch.all(tt_pt_u.tensor[inactive_row] == -1)


def test_saturn_128k_paged_kv_cache_geometry_and_budget(monkeypatch, expect_error):
    """Verify Saturn 128K paged KV geometry & tile-packed memory budgets (Target 1 B=1 & Target 2 TP=8 B=4).

    GPT-OSS-120B has 36 layers: 18 odd full-attention layers (128K KV) and 18 even SWA-128 layers
    (128-token KV). Verify packed-format metadata overhead (MXFP8 1056 B/tile, BF8 1088 B/tile,
    BF16 2048 B/tile) for both uniform and hybrid budgets.
    """
    # Target 1: 1-Module, TP=1, B=1, S=128K, 36 layers, 8 KV heads, head_dim=64, block_size=64.
    # Default packed 8-bit format is Quasar MXFP8 (1056 B / 32x32 tile = 1024 elem + 32 B scales).
    t1_uniform_mxfp8 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=1,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=1,
        tile_bytes=1056,
    )
    assert t1_uniform_mxfp8["local_kv_heads"] == 8
    assert t1_uniform_mxfp8["blocks_per_user"] == 2048
    assert t1_uniform_mxfp8["total_blocks"] == 2048
    assert t1_uniform_mxfp8["tile_bytes"] == 1056
    assert t1_uniform_mxfp8["total_bytes"] == 36 * 2048 * 64 * 1056

    t1_hybrid_mxfp8 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=1,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=1,
        tile_bytes=1056,
        sliding_window_layers=18,
        sliding_window_size=128,
    )
    # 18 full-attention layers at MXFP8 (1056/1024 * 2.25 GiB = 2.3203125 GiB) + 18 SWA-128 layers.
    assert t1_hybrid_mxfp8["full_attn_bytes"] == 18 * 2048 * 64 * 1056
    assert t1_hybrid_mxfp8["full_attn_bytes"] > int(2.25 * _GIB)
    assert t1_hybrid_mxfp8["swa_bytes"] == 18 * 2 * 64 * 1056
    assert t1_hybrid_mxfp8["total_bytes"] == t1_hybrid_mxfp8["full_attn_bytes"] + t1_hybrid_mxfp8["swa_bytes"]

    t1_hybrid_bf8 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=1,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=1,
        dtype=ttnn.bfloat8_b,
        sliding_window_layers=18,
        sliding_window_size=128,
    )
    assert t1_hybrid_bf8["tile_bytes"] == 1088
    assert t1_hybrid_bf8["full_attn_bytes"] == 18 * 2048 * 64 * 1088

    t1_hybrid_bf16 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=1,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=1,
        dtype=ttnn.bfloat16,
        sliding_window_layers=18,
        sliding_window_size=128,
    )
    assert t1_hybrid_bf16["tile_bytes"] == 2048
    assert t1_hybrid_bf16["full_attn_bytes"] == int(4.5 * _GIB)
    assert t1_hybrid_bf16["total_bytes"] == int(4.5 * _GIB) + int(4.5 * _MIB)
    # Packed 8-bit formats carry per-tile metadata, so BF16 is strictly less than 2x MXFP8.
    assert t1_hybrid_bf16["total_bytes"] < 2 * t1_hybrid_mxfp8["total_bytes"]

    # Target 2: 8-Module, TP=8, B=4, S=128K, 36 layers (1 local KV head per module).
    t2_hybrid_mxfp8 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=4,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=8,
        tile_bytes=1056,
        sliding_window_layers=18,
        sliding_window_size=128,
    )
    assert t2_hybrid_mxfp8["local_kv_heads"] == 1
    assert t2_hybrid_mxfp8["blocks_per_user"] == 2048
    assert t2_hybrid_mxfp8["total_blocks"] == 8192
    assert t2_hybrid_mxfp8["full_attn_bytes"] == 18 * 8192 * 8 * 1056
    assert t2_hybrid_mxfp8["total_bytes"] == 18 * (8192 + 8) * 8 * 1056

    t2_hybrid_bf16 = paged_kv_cache_geometry(
        max_seq_len=128 * 1024,
        batch_size=4,
        num_kv_heads=8,
        head_dim=64,
        block_size=64,
        num_layers=36,
        tp=8,
        dtype=ttnn.bfloat16,
        sliding_window_layers=18,
        sliding_window_size=128,
    )
    assert t2_hybrid_bf16["full_attn_bytes"] == int(2.25 * _GIB)
    assert t2_hybrid_bf16["total_bytes"] == int(2.25 * _GIB) + int(2.25 * _MIB)

    with expect_error(ValueError, "multiple of 32"):
        paged_kv_cache_geometry(
            max_seq_len=1024, batch_size=1, num_kv_heads=8, head_dim=64, block_size=50, num_layers=1
        )

    # get_kv_memory_config clamps kv_num_cores to grid_cores so B=4 does not fail on 2x1 or 1x3 grids.
    monkeypatch.delenv("TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE", raising=False)
    for grid_xy, expected_cores in [((2, 1), 2), ((1, 3), 3), ((4, 1), 4), ((8, 4), 4)]:
        dev = _fake_device(*grid_xy, dram_x=8)
        mem_cfg = get_kv_memory_config(dev, max_local_batch_size=4, num_local_kv_heads=8, head_dim=64)
        assert mem_cfg.shard_spec.grid.num_cores() == expected_cores
        assert tuple(mem_cfg.shard_spec.shape) == (32, 64)


def test_quasar_rope_setup_small_grid_uses_interleaved_batch_mats(monkeypatch):
    """On small Quasar grids (2x1, 1x3, 2x2) with B=4 > grid_cores, RotarySetup must use the
    actual compute grid and keep transformation_mat + get_rot_mats() DRAM-interleaved."""
    import torch

    from models.ttt_compat.tt import rope as rope_mod

    monkeypatch.setattr(ttnn, "get_arch_name", lambda: "quasar")
    monkeypatch.setattr(rope_mod, "get_rot_mats", lambda **kw: ("cos_tbl", "sin_tbl"))
    monkeypatch.setattr(rope_mod, "replicate_tensor_to_mesh_mapper", lambda dev: None)

    def _forbid_sharded(*args, **kwargs):
        raise AssertionError("RotarySetup must not shard B=4 across unavailable cores on small Quasar grids")

    monkeypatch.setattr(ttnn, "num_cores_to_corerangeset", _forbid_sharded)
    monkeypatch.setattr(ttnn, "create_sharded_memory_config", _forbid_sharded)
    monkeypatch.setattr(ttnn, "interleaved_to_sharded", _forbid_sharded)

    class _FakeTensor:
        def __init__(self, data, mem_cfg):
            self.data = data
            self._mem_cfg = mem_cfg
            self.shape = tuple(data.shape)

        def memory_config(self):
            return self._mem_cfg

        def __getitem__(self, slc):
            return _FakeTensor(self.data[slc], self._mem_cfg)

    monkeypatch.setattr(ttnn, "from_torch", lambda t, **kw: _FakeTensor(t, kw.get("memory_config")))
    monkeypatch.setattr(ttnn, "as_tensor", lambda t, **kw: SimpleNamespace(device=kw.get("device"), shape=t.shape))
    monkeypatch.setattr(
        ttnn,
        "embedding",
        lambda idxs, tbl, **kw: _FakeTensor(torch.zeros(1, 32, 64), kw.get("memory_config")),
    )
    monkeypatch.setattr(ttnn, "unsqueeze_to_4D", lambda x: _FakeTensor(x.data.unsqueeze(0), x._mem_cfg))
    monkeypatch.setattr(ttnn, "transpose", lambda x, d0, d1: _FakeTensor(x.data.transpose(d0, d1), x._mem_cfg))

    for grid_xy in ((2, 1), (1, 3)):
        dev = _fake_device(*grid_xy, dram_x=2)
        dev.shape = (1, 1)
        rs = rope_mod.RotarySetup(device=dev, batch_size=4, head_dim=64, max_seq_len=256, rope_theta=150000.0)
        assert (rs.core_grid.x, rs.core_grid.y) == grid_xy
        assert rs._interleaved_batch_mats is True
        assert rs.batch_grid is None
        assert rs.transformation_mat.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        cos, sin = rs.get_rot_mats(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        assert cos.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        assert sin.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        assert cos.shape[1] == 4 and sin.shape[1] == 4


def test_attention_decode_microbatch_rejects_non_paged(monkeypatch, expect_error):
    """When batch_size > grid_cores on a small grid, non-paged decode raises NotImplementedError."""
    from models.experimental.ops.quasar.gpt_oss.tt.attention.decode import decode_forward as attn_decode_forward

    monkeypatch.delenv("TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE", raising=False)
    dev = _fake_device(2, 1, dram_x=2)
    hs = SimpleNamespace(shape=(1, 1, 4, 128))
    with expect_error(NotImplementedError, "requires paged attention"):
        attn_decode_forward(
            hidden_states=hs,
            rope_mats=(None, None),
            weights=None,
            kv_cache=None,
            config=SimpleNamespace(num_kv_heads=8, head_dim=64),
            mesh_config=None,
            mesh_device=dev,
            program_config=None,
            transformation_mat=None,
            kv_mem_cfg=None,
            position_idx=None,
            page_table=None,
            ccl_manager=None,
        )


def test_zero_sync_prefetch_uses_op_signals_without_host_sync(monkeypatch):
    """Verify zero-sync sparse_matmul orders masks with op signals + persistent slots and zero host syncs."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "3")

    events = []
    allocated_slots = []

    class _FakeSlot:
        def __init__(self, idx, shape, dtype):
            self.idx = idx
            self.shape = shape
            self.dtype = dtype
            self._alive = True

        def is_allocated(self):
            return self._alive

        def deallocate(self, force=False):
            self._alive = False

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("ttnn.synchronize_device must not be called in zero-sync prefetch mode")

    def _fake_from_torch(t, *, device, dtype, layout, memory_config):
        slot = _FakeSlot(len(allocated_slots), tuple(t.shape), dtype)
        allocated_slots.append(slot)
        return slot

    def _fake_copy(src, dst):
        events.append(("copy", getattr(dst, "idx", None)))

    def _fake_signal(dev, sig_id):
        events.append(("signal", sig_id))

    def _fake_wait(dev, sig_id, capture_into_trace=False):
        events.append(("wait", sig_id, capture_into_trace))

    def _fake_stop(dev):
        events.append(("stop",))

    def _fake_sparse_mm(a, b, *, sparsity, **kwargs):
        events.append(("sparse_mm", getattr(sparsity, "idx", None)))
        return SimpleNamespace(shape=a.shape)

    dev = _fake_device(2, 1, dram_x=2)
    session = prefetch._Session(dev)
    session.started = True
    session.pipes = "fake_pipes"
    session.ring_bytes = 4096
    monkeypatch.setitem(prefetch._sessions, id(dev), session)

    monkeypatch.setattr(ttnn, "synchronize_device", _forbid_sync)
    monkeypatch.setattr(ttnn, "from_torch", _fake_from_torch)
    monkeypatch.setattr(ttnn, "copy", _fake_copy)
    monkeypatch.setattr(ttnn, "sparse_matmul", _fake_sparse_mm)
    monkeypatch.setattr(ttnn.experimental, "signal_tensor_prefetcher", _fake_signal, raising=False)
    monkeypatch.setattr(ttnn.experimental, "queue_tensor_prefetcher_wait_for_signal", _fake_wait, raising=False)
    monkeypatch.setattr(ttnn.experimental, "stop_tensor_prefetcher", _fake_stop, raising=False)
    monkeypatch.setattr(prefetch, "_as_grouped_weight", lambda w: w)
    monkeypatch.setattr(prefetch, "_ensure_started", lambda d: None)
    monkeypatch.setattr(prefetch, "_ensure_pipes", lambda d, r: "fake_pipes")
    monkeypatch.setattr(prefetch, "_sparse_program_config", lambda c, w, per_core_m=None: c)
    monkeypatch.setattr(prefetch, "_sparse_ring_bytes", lambda c, dt: 4096)
    monkeypatch.setattr(prefetch, "_l1_budget", lambda d: 2 * _MIB)

    assert prefetch.zero_sync_enabled() is True

    act = SimpleNamespace(shape=(1, 1, 32, 64), dtype=ttnn.bfloat16, device=lambda: dev)
    wt = SimpleNamespace(shape=(1, 32, 64, 64), padded_shape=(1, 32, 64, 64), dtype=ttnn.bfloat16, device=lambda: dev)
    mask = SimpleNamespace(shape=(1, 1, 1, 32), dtype=ttnn.bfloat16)
    pc = SimpleNamespace(per_core_M=1, per_core_N=1, in0_block_w=2)

    # Run 4 calls across a 3-slot ring: allocates exactly 3 slots once, wraps 0 -> 1 -> 2 -> 0, 0 host syncs.
    for _ in range(4):
        prefetch.sparse_matmul(act, wt, sparsity=mask, nnz=None, program_config=pc, dtype=ttnn.bfloat16)

    assert len(allocated_slots) == 3
    assert events == [
        ("copy", 0),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", 0),
        ("copy", 1),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", 1),
        ("copy", 2),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", 2),
        ("copy", 0),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", 0),
    ]

    prefetch.stop(dev)
    assert all(not s.is_allocated() for s in allocated_slots)

    # Opt-out flag cleanly disables zero-sync mode.
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "0")
    assert prefetch.zero_sync_enabled() is False


def test_zero_sync_prefetch_multi_group_per_group_staging(monkeypatch):
    """Multi-group zero-sync sparse_matmul stages each group's sliced mask row into its own slot with 0 host syncs."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "4")

    events = []
    allocated_slots = []
    temps = []

    class _FakeBuf:
        def __init__(self, shape, dtype, label=None):
            self.shape = shape
            self.dtype = dtype
            self.label = label
            self._alive = True

        def is_allocated(self):
            return self._alive

        def deallocate(self, force=False):
            self._alive = False

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("ttnn.synchronize_device must not be called in multi-group zero-sync mode")

    def _fake_from_torch(tensor, **kwargs):
        slot = _FakeBuf(tuple(tensor.shape), kwargs.get("dtype"), label=len(allocated_slots))
        allocated_slots.append(slot)
        return slot

    def _fake_slice(tensor, starts, ends):
        shape = tuple(e - s for s, e in zip(starts, ends))
        buf = _FakeBuf(shape, tensor.dtype, label=("slice", starts))
        temps.append(buf)
        return buf

    def _fake_copy(src, dst):
        events.append(("copy", src.label, dst.label))

    def _fake_signal(dev, sig_id):
        events.append(("signal", sig_id))

    def _fake_wait(dev, sig_id, capture_into_trace=False):
        events.append(("wait", sig_id, capture_into_trace))

    def _fake_sparse_mm(a, b, *, sparsity, **kwargs):
        events.append(("sparse_mm", a.label, sparsity.label, kwargs.get("nnz")))
        out = _FakeBuf((1, 1, 1, 32, 32, 64), a.dtype, label=("out", sparsity.label))
        temps.append(out)
        return out

    def _fake_concat(outs, *, dim, memory_config=None):
        events.append(("concat", dim, [o.label for o in outs]))
        return _FakeBuf((1, len(outs), 1, 32, 32, 64), outs[0].dtype, label="concat_out")

    dev = _fake_device(2, 1, dram_x=2)
    session = prefetch._Session(dev)
    session.started = True
    session.pipes = "fake_pipes"
    session.ring_bytes = 4096
    monkeypatch.setitem(prefetch._sessions, id(dev), session)

    monkeypatch.setattr(ttnn, "synchronize_device", _forbid_sync)
    monkeypatch.setattr(ttnn, "from_torch", _fake_from_torch)
    monkeypatch.setattr(ttnn, "slice", _fake_slice)
    monkeypatch.setattr(ttnn, "copy", _fake_copy)
    monkeypatch.setattr(ttnn, "sparse_matmul", _fake_sparse_mm)
    monkeypatch.setattr(ttnn, "concat", _fake_concat)
    monkeypatch.setattr(ttnn.experimental, "signal_tensor_prefetcher", _fake_signal, raising=False)
    monkeypatch.setattr(ttnn.experimental, "queue_tensor_prefetcher_wait_for_signal", _fake_wait, raising=False)
    monkeypatch.setattr(prefetch, "_as_grouped_weight", lambda w: w)
    monkeypatch.setattr(prefetch, "_ensure_started", lambda d: None)
    monkeypatch.setattr(prefetch, "_ensure_pipes", lambda d, r: "fake_pipes")
    monkeypatch.setattr(prefetch, "_sparse_program_config", lambda c, w, per_core_m=None: c)
    monkeypatch.setattr(prefetch, "_sparse_ring_bytes", lambda c, dt: 4096)
    monkeypatch.setattr(prefetch, "_l1_budget", lambda d: 2 * _MIB)

    act = SimpleNamespace(shape=(1, 2, 32, 64), dtype=ttnn.bfloat16, device=lambda: dev)
    wt = SimpleNamespace(shape=(1, 32, 64, 64), padded_shape=(1, 32, 64, 64), dtype=ttnn.bfloat16, device=lambda: dev)
    mask = SimpleNamespace(shape=(1, 1, 2, 32), dtype=ttnn.bfloat16)
    pc = SimpleNamespace(per_core_M=1, per_core_N=1, in0_block_w=2)

    out = prefetch.sparse_matmul(act, wt, sparsity=mask, nnz=None, program_config=pc, dtype=ttnn.bfloat16)
    assert out.label == "concat_out"
    assert events == [
        ("copy", ("slice", [0, 0, 0, 0]), 0),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", ("slice", [0, 0, 0, 0]), 0, None),
        ("copy", ("slice", [0, 0, 1, 0]), 1),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", ("slice", [0, 1, 0, 0]), 1, None),
        ("concat", 1, [("out", 0), ("out", 1)]),
    ]
    assert all(not t.is_allocated() for t in temps)
    assert all(s.is_allocated() for s in allocated_slots)


def test_indexed_decode_topk_signal_and_single_wait_contract(monkeypatch):
    """W4.1b contract: topk raises op signal 0 once; gate waits once; up & down reuse indices cleanly."""
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_ZERO_SYNC", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "1")

    events = []

    def _forbid(name):
        def _fn(*args, **kwargs):
            raise AssertionError(f"{name} must not be called in indexed decode path")

        return _fn

    def _fake_signal(dev, sig_id):
        events.append(("signal", sig_id))

    def _fake_wait(dev, sig_id, capture_into_trace=False):
        events.append(("wait", sig_id, capture_into_trace))

    def _fake_sparse_mm(a, b, *, sparsity, indices=None, **kwargs):
        assert "nnz" not in kwargs, "nnz must not be passed together with indices"
        events.append(("sparse_mm", b.name, indices is not None, kwargs.get("is_input_a_sparse", False)))
        return SimpleNamespace(shape=a.shape)

    dev = _fake_device(2, 1, dram_x=2)
    session = prefetch._Session(dev)
    session.started = True
    session.pipes = "fake_pipes"
    session.ring_bytes = 4096
    monkeypatch.setitem(prefetch._sessions, id(dev), session)

    monkeypatch.setattr(prefetch, "is_quasar", lambda: True)
    monkeypatch.setattr(ttnn, "synchronize_device", _forbid("synchronize_device"))
    monkeypatch.setattr(ttnn, "copy", _forbid("copy"))
    monkeypatch.setattr(ttnn, "sparse_matmul", _fake_sparse_mm)
    monkeypatch.setattr(ttnn.experimental, "signal_tensor_prefetcher", _fake_signal, raising=False)
    monkeypatch.setattr(ttnn.experimental, "queue_tensor_prefetcher_wait_for_signal", _fake_wait, raising=False)
    monkeypatch.setattr(prefetch, "_as_grouped_weight", lambda w: w)
    monkeypatch.setattr(prefetch, "_ensure_started", lambda d: None)
    monkeypatch.setattr(prefetch, "_ensure_pipes", lambda d, r: "fake_pipes")
    monkeypatch.setattr(prefetch, "_sparse_program_config", lambda c, w, per_core_m=None: c)
    monkeypatch.setattr(prefetch, "_sparse_ring_bytes", lambda c, dt: 4096)
    monkeypatch.setattr(prefetch, "_l1_budget", lambda d: 2 * _MIB)

    assert prefetch.indexed_decode_enabled() is True

    act = SimpleNamespace(shape=(1, 1, 1, 64), dtype=ttnn.bfloat16, device=lambda: dev)
    w_gate = SimpleNamespace(
        name="gate", shape=(1, 32, 64, 64), padded_shape=(1, 32, 64, 64), dtype=ttnn.bfloat16, device=lambda: dev
    )
    w_up = SimpleNamespace(
        name="up", shape=(1, 32, 64, 64), padded_shape=(1, 32, 64, 64), dtype=ttnn.bfloat16, device=lambda: dev
    )
    w_down = SimpleNamespace(
        name="down", shape=(1, 32, 64, 64), padded_shape=(1, 32, 64, 64), dtype=ttnn.bfloat16, device=lambda: dev
    )
    dummy_mask = SimpleNamespace(shape=(1, 1, 1, 32), dtype=ttnn.bfloat16)
    ids = SimpleNamespace(shape=(1, 4), dtype="uint16")
    pc = SimpleNamespace(per_core_M=1, per_core_N=1, in0_block_w=2)

    # 1. topk-signaled path: gate waits once (no extra signal_tensor_prefetcher); up and down skip wait & signal.
    prefetch.mark_indices_signaled(dev, ids, signal_id=0)
    prefetch.sparse_matmul(act, w_gate, sparsity=dummy_mask, indices=ids, nnz=4, program_config=pc, dtype=ttnn.bfloat16)
    prefetch.sparse_matmul(
        act, w_up, sparsity=dummy_mask, indices=ids, nnz=None, program_config=pc, dtype=ttnn.bfloat16
    )
    prefetch.sparse_matmul(
        act,
        w_down,
        sparsity=dummy_mask,
        indices=ids,
        is_input_a_sparse=True,
        program_config=pc,
        dtype=ttnn.bfloat16,
    )
    prefetch.clear_indices_state(dev, ids)

    assert events == [
        ("wait", 0, True),
        ("sparse_mm", "gate", True, False),
        ("sparse_mm", "up", True, False),
        ("sparse_mm", "down", True, True),
    ]
    assert not session.signaled_indices
    assert not session.ready_indices

    # 2. Standalone caller (no mark_indices_signaled): emits signal + wait on every call (safe for in-place reuse).
    events.clear()
    prefetch.sparse_matmul(act, w_gate, sparsity=dummy_mask, indices=ids, program_config=pc, dtype=ttnn.bfloat16)
    prefetch.sparse_matmul(act, w_gate, sparsity=dummy_mask, indices=ids, program_config=pc, dtype=ttnn.bfloat16)
    assert events == [
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", "gate", True, False),
        ("signal", 0),
        ("wait", 0, True),
        ("sparse_mm", "gate", True, False),
    ]

    # 3. Opt-out flag cleanly disables indexed decode.
    monkeypatch.setenv("GPT_OSS_PREFETCH_INDEXED_DECODE", "0")
    assert prefetch.indexed_decode_enabled() is False


def test_multidevice_tp8_prefetch_native_load_and_relayout(monkeypatch):
    """W5.1: multi-device TP=8 meshes load NdShardSpec weights natively, relayout per-device shards
    via get_device_tensors + ShardTensorToMesh(dim=0), and replicate mask slots via ReplicateTensorToMesh."""
    import torch

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "4")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "2")
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)

    dev_1x8 = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=4, y=2),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        get_num_devices=lambda: 8,
    )
    assert prefetch._multi_device(dev_1x8) is True
    assert prefetch.cache_dir_suffix(dev_1x8) == "_prefetch_sd_n4_b4"

    # 1. Native NdShardSpec weights on 1x8: prepare_* reserves rings with 0 _relayout calls and 0 warnings.
    warned = []
    monkeypatch.setattr(prefetch, "_warn_once", lambda key, msg: warned.append((key, msg)))
    monkeypatch.setattr(prefetch, "_ensure_started", lambda d: None)

    def _forbid_relayout(*args, **kwargs):
        raise AssertionError("unexpected relayout")

    monkeypatch.setattr(prefetch, "_relayout", _forbid_relayout)

    def _nd_weight(shape, dtype):
        return SimpleNamespace(
            shape=shape,
            padded_shape=shape,
            dtype=dtype,
            device=lambda: dev_1x8,
            memory_config=lambda: SimpleNamespace(nd_shard_spec=("nd", shape)),
        )

    exp_w = SimpleNamespace(
        gate_proj=_nd_weight((1, 128, 2880, 384), ttnn.bfloat16),
        up_proj=_nd_weight((1, 128, 2880, 384), ttnn.bfloat16),
        down_proj=_nd_weight((1, 128, 384, 2880), ttnn.bfloat16),
    )
    attn_w = SimpleNamespace(
        wqkv=_nd_weight((1, 1, 2880, 640), ttnn.bfloat16),
        o_proj=_nd_weight((512, 3072), ttnn.bfloat16),
    )
    prefetch.prepare_expert_weights(exp_w)
    prefetch.prepare_attention_weights(attn_w)
    assert prefetch.weight_fits_sparse_prefetch(exp_w.gate_proj) is True
    assert prefetch.ensure_started(dev_1x8) is True
    assert warned == []

    # 2. Multi-device _relayout fallback (e.g. TopKRouter DRAM weight): preserves each device's distinct shard.
    monkeypatch.undo()
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "4")
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "2")
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)

    shards = [torch.full((64, 128), float(rank), dtype=torch.bfloat16) for rank in range(8)]
    captured_as_tensor = {}
    updated_topologies = []

    def _fake_as_tensor(tensor, **kwargs):
        captured_as_tensor["tensor"] = tensor
        captured_as_tensor["kwargs"] = kwargs
        return SimpleNamespace(
            shape=tensor.shape,
            memory_config=lambda: kwargs["memory_config"],
            update_tensor_topology=lambda topo: updated_topologies.append(topo),
        )

    from_device_calls = []
    monkeypatch.setattr(ttnn, "from_device", lambda w: (from_device_calls.append(w), ("host", w))[-1])
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda h: shards if h[0] == "host" else [])
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(ttnn, "ShardTensorToMesh", lambda dev, dim: ("shard_mesh", dev, dim))
    monkeypatch.setattr(ttnn, "as_tensor", _fake_as_tensor)
    monkeypatch.setattr(
        prefetch,
        "_weight_memory_config",
        lambda dev, shape, *, grouped, nodes=None: SimpleNamespace(nd_shard_spec=("nd", shape, grouped)),
    )

    orig_topology = ("orig_topology", "Shard(-1)")
    dram_router_w = SimpleNamespace(
        shape=(64, 128),
        padded_shape=(64, 128),
        dtype=ttnn.bfloat16,
        device=lambda: dev_1x8,
        memory_config=lambda: SimpleNamespace(nd_shard_spec=None),
        tensor_topology=lambda: orig_topology,
    )
    relaid = prefetch._relayout(dram_router_w, grouped=False)
    assert relaid.memory_config().nd_shard_spec == ("nd", (64, 128), False)
    assert captured_as_tensor["tensor"].shape == (8 * 64, 128)
    assert captured_as_tensor["kwargs"]["mesh_mapper"] == ("shard_mesh", dev_1x8, 0)
    assert updated_topologies == [orig_topology]
    assert from_device_calls == [dram_router_w]
    for rank in range(8):
        assert torch.all(captured_as_tensor["tensor"][rank * 64 : (rank + 1) * 64] == float(rank))

    # 2b. Fallback relayout preserves padded dimensions (e.g. BF16 TP=8 gate/up logical N=360, padded N=384)
    # and restores original mesh topology.
    padded_shards = [torch.zeros((1, 2, 64, 360), dtype=torch.bfloat16) for _ in range(8)]
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda w: padded_shards)
    updated_topologies.clear()
    padded_gate_w = SimpleNamespace(
        shape=(1, 2, 64, 360),
        padded_shape=(1, 2, 64, 384),
        dtype=ttnn.bfloat16,
        device=lambda: dev_1x8,
        memory_config=lambda: SimpleNamespace(nd_shard_spec=None),
        tensor_topology=lambda: ("gate_topology", "Shard(-1)"),
    )
    relaid_gate = prefetch._relayout(padded_gate_w, grouped=True)
    assert relaid_gate.memory_config().nd_shard_spec == ("nd", (1, 2, 64, 384), True)
    assert updated_topologies == [("gate_topology", "Shard(-1)")]

    # 2c. Non-MX TP=8 down_proj (logical K=360, N=2880) tile-aligns K to 384 in _weight_memory_config.
    monkeypatch.undo()
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", "2")
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)
    captured_shard_shapes = []
    monkeypatch.setattr(ttnn, "Shape", lambda s: (captured_shard_shapes.append(list(s)), s)[-1])
    monkeypatch.setattr(ttnn, "NdShardSpec", lambda shape, grid, orient, strat: ("nd_spec", shape))
    monkeypatch.setattr(ttnn, "MemoryConfig", lambda buf, spec: SimpleNamespace(nd_shard_spec=spec))
    monkeypatch.setattr(ttnn, "CoreCoord", lambda x, y: (x, y))
    monkeypatch.setattr(ttnn, "CoreRange", lambda a, b: (a, b))
    monkeypatch.setattr(ttnn, "CoreRangeSet", lambda s: s)
    down_cfg = prefetch.weight_memory_config_for_load(dev_1x8, (1, 128, 360, 2880), ttnn.bfloat16, grouped=True)
    assert down_cfg != ttnn.DRAM_MEMORY_CONFIG
    assert captured_shard_shapes == [[128, 384, 1440]]

    # 3. Persistent DRAM mask slots replicate across all 8 devices via ReplicateTensorToMesh.
    monkeypatch.setenv("GPT_OSS_PREFETCH_MASK_SLOTS", "2")
    mask_mappers = []
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda dev: ("replicate_mesh", dev))
    monkeypatch.setattr(
        ttnn,
        "from_torch",
        lambda t, **kw: (mask_mappers.append(kw.get("mesh_mapper")), SimpleNamespace(is_allocated=lambda: False))[-1],
    )
    session = prefetch._Session(dev_1x8)
    session.next_mask_slot((1, 1, 1, 128), ttnn.bfloat16)
    assert mask_mappers == [("replicate_mesh", dev_1x8), ("replicate_mesh", dev_1x8)]


def test_gpt_oss_120b_tp8_projection_prefetch_coverage(monkeypatch):
    """Audit all 7 GPT-OSS-120B TP=8 per-device projections across 4-node, 2-node, and Saturn 3-node grids."""
    mxfp4 = getattr(ttnn, "mxfp4", None)
    mxfp8 = getattr(ttnn, "mxfp8_e4m3", None)
    if mxfp4 is None or mxfp8 is None:
        pytest.skip("MX dtypes not available in this build")

    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    monkeypatch.setenv("QSR_NATIVE_MXFP4", "1")
    monkeypatch.setenv("BF8_AS_MXFP8P", "1")
    monkeypatch.delenv("GPT_OSS_PREFETCH_DRAM_BANKS", raising=False)
    monkeypatch.setattr(prefetch, "is_quasar", lambda: True)
    monkeypatch.setattr(
        prefetch,
        "_weight_memory_config",
        lambda dev, shape, *, grouped, nodes=None: SimpleNamespace(nd_shard_spec=("nd", shape, grouped, nodes)),
    )

    dev_1x8 = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=4, y=2),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        get_num_devices=lambda: 8,
    )

    # All 7 per-device projections of GPT-OSS-120B TP=8 (with TP=8 360->384 intermediate & o_proj padding).
    projections = {
        "wqkv": ((1, 1, 2880, 640), ttnn.bfloat8_b, False),
        "o_proj": ((512, 3072), ttnn.bfloat8_b, False),
        "router": ((2880, 128), ttnn.bfloat16, False),
        "gate_proj": ((1, 128, 2880, 384), ttnn.bfloat4_b, True),
        "up_proj": ((1, 128, 2880, 384), ttnn.bfloat4_b, True),
        "down_proj": ((1, 128, 384, 2880), ttnn.bfloat4_b, True),
        "lm_head": ((2880, 32768), ttnn.bfloat8_b, False),
    }

    def _prefetched_set(nodes: int) -> set[str]:
        monkeypatch.setenv("GPT_OSS_PREFETCH_NODES", str(nodes))
        return {
            name
            for name, (shape, dtype, grouped) in projections.items()
            if prefetch.weight_memory_config_for_load(dev_1x8, shape, dtype, grouped=grouped) != ttnn.DRAM_MEMORY_CONFIG
        }

    # 2-node grid (2x1): all 6 decoder-layer projections prefetch (lm_head exceeds 1 MiB ring by 32 KiB).
    assert _prefetched_set(2) == {"wqkv", "o_proj", "router", "gate_proj", "up_proj", "down_proj"}
    # Saturn 3-node grid (1x3): all 3 MoE expert projections + o_proj (>98% of 120B weight bytes) prefetch.
    assert _prefetched_set(3) == {"o_proj", "gate_proj", "up_proj", "down_proj"}
    # 4-node grid (2x2 / 4x1): all 6 power-of-two-width projections including 128E router and lm_head prefetch
    # (down_proj has N=2880 -> 90 tiles, which is divisible by 2 and 3 but not 4).
    assert _prefetched_set(4) == {"wqkv", "o_proj", "router", "gate_proj", "up_proj", "lm_head"}
