# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import (
    DEPTH,
    KDA_SPILL_MIB,
    MIB,
    bank_bytes,
    capacity,
    combine_roofline,
    local_projection_work,
    prefix_workspace_bytes,
    roofline,
    routed_owner_cost,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig


@pytest.mark.parametrize(
    "users,lanes,expected",
    [
        (16, 1, 644.0771484375),
        (16, 4, 684.0673828125),
        (32, 1, 1288.154296875),
        (32, 4, 1328.14453125),
        (64, 1, 2576.30859375),
        (64, 4, 2616.298828125),
    ],
)
def test_capacity(users, lanes, expected):
    size = bank_bytes(users=users, forward_chunks=lanes)
    assert size == expected * MIB
    assert capacity(size / MIB, lanes) == users
    assert capacity((size - 1) / MIB, lanes) == users - 1
    assert capacity(0, lanes) == 0
    assert capacity(4096, lanes) == FlashConfig.MAX_USERS


@pytest.mark.parametrize("mode", ["F1", "AAAA", "ABCD"])
def test_component_compute_budget(mode):
    estimate = roofline(10240, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)
    assert estimate["routed_mib_per_bank"] == 850.5
    parts = estimate["component_compute_ms"]
    assert set(parts) == {"gdp", "moe", "dsa", "ffn"}
    assert sum(parts.values()) == pytest.approx(estimate["resource_ms"]["compute"])
    chunks = 1 if mode == "F1" else 4
    assert parts["ffn"] == pytest.approx(1.093626 * chunks)
    assert parts["moe"] == pytest.approx(12.455812 * chunks)


def test_dsa_projection_fidelity():
    # QKV and O use HiFi4. The three BF16 index projections use HiFi2.
    work = local_projection_work()["dsa"]
    main = 2 * 640 * (1408 * 8704 + 2048 * 5632)
    index = 2 * 640 * 1408 * (128 + 1024 + 32)
    assert work["flops"] == main + index
    assert work["hifi4_equivalent_flops"] == main + index // 2


def test_costs(expect_error):
    def estimate(mode, context):
        return roofline(context, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)

    one, same, separate = [estimate(mode, DEPTH) for mode in ("F1", "AAAA", "ABCD")]
    causal_keys = sum(range(DEPTH - 2559, DEPTH + 1))
    assert one["flops_and_bytes"]["index"] == (6 * 2 * 8 * 128 * causal_keys, 6 * DEPTH * 136)
    assert one["flops_and_bytes"]["sparse"][0] == 6 * 2 * 32 * (256 + 256) * 2560 * 2048
    assert separate["resource_ms"]["seam"] == 4 * one["resource_ms"]["seam"]
    assert one["flops_and_bytes"]["kda_intermediates"] == (0, 2 * 16 * 20 * 5.625 * MIB)
    for name in ("gdp", "dsa", "kda_intermediates"):
        assert separate["flops_and_bytes"][name][1] == 4 * one["flops_and_bytes"][name][1]
    for name in ("shared_dense", "latent_router"):
        assert separate["flops_and_bytes"][name][1] == one["flops_and_bytes"][name][1]
    for item in ("index", "gather", "exports"):
        assert separate["flops_and_bytes"][item][1] == 4 * one["flops_and_bytes"][item][1]
        assert same["flops_and_bytes"][item][1] < separate["flops_and_bytes"][item][1]
    mixed = [estimate(mode, DEPTH) for mode in ("AAAA", "AAAB", "AABB", "AABC", "ABCD")]
    assert all(a["flops_and_bytes"]["gather"][1] < b["flops_and_bytes"]["gather"][1] for a, b in zip(mixed, mixed[1:]))
    assert mixed[1]["flops_and_bytes"]["exports"] == mixed[2]["flops_and_bytes"]["exports"]
    assert one["tps_ceiling"] < estimate("F1", 2560)["tps_ceiling"]
    with expect_error(ValueError, "Invalid context or rates"):
        estimate("AAAA", 2560)
    with expect_error(ValueError, "Invalid context or rates"):
        estimate("F1", DEPTH + 1)


def test_shared_prefix_workspace(monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    # Units are allocated bytes per DRAM bank. One scratch covers the
    # maximum possible union of top-k rows and the last full gather.
    assert prefix_workspace_bytes() * 8 == 180 * MIB
    assert prefix_workspace_bytes(dispatch=False) * 8 == 585 * MIB
    assert prefix_workspace_bytes(2560) * 8 == 20_480 * 576
    monkeypatch.setattr(FlashConfig, "TWO_LEVEL_FROM", 330_240)
    assert prefix_workspace_bytes() * 8 == 330_240 * 576


def test_gdp_spill_matches_shared_kda_layout():
    from models.demos.deepseek_v3_d_p.tt.kda.config import KDA_CHUNK_SIZE, preparation_bytes
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import PREPARATION_L1_MASK, STEPS
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK

    shape = 12, (CHUNK // 4) * STEPS // KDA_CHUNK_SIZE, 128, 128
    total = preparation_bytes(*shape)
    on_chip = preparation_bytes(*shape, output_mask=PREPARATION_L1_MASK)
    assert total == 45 * MIB
    assert on_chip == 12 * 10 * 336 * 1024
    assert total - on_chip == KDA_SPILL_MIB * MIB
    assert preparation_bytes(*shape, output_mask=0) == 0


def test_dispatch_threshold_matches_capture_on_the_first_two_level_chunk():
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import SPARSE_DISPATCH_FROM, TWO_LEVEL_FROM
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK

    assert SPARSE_DISPATCH_FROM + CHUNK == TWO_LEVEL_FROM and TWO_LEVEL_FROM % CHUNK == 0
    for mode, offsets in (("F1", [0]), ("AAAA", [0, 1, 2, 3]), ("AABC", [0, 1, 0, 0])):
        for end in (TWO_LEVEL_FROM - CHUNK, TWO_LEVEL_FROM, TWO_LEVEL_FROM + CHUNK):
            model = roofline(end, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)
            # A full gather reads the prefix once. Dispatch reads each receiver's selected rows.
            keys = [end - n * CHUNK for n in offsets]
            compact = end >= TWO_LEVEL_FROM
            kv = (55000 * len(keys) if compact else sum(keys)) * 576
            assert model["flops_and_bytes"]["sparse"][1] == 6 * kv * (16 if compact else 1)
            assert model["flops_and_bytes"]["gather"][1] == 6 * 16 * (sum(keys) * 136 + kv)


def test_routed_useful_work():
    row = combine_roofline(1298.13)
    assert row["weight_bytes"] == 2 * 512 * 48 * 224 * 576
    assert row["weight_floor_us"] == pytest.approx(774.144)
    assert row["weight_floor_fraction"] == pytest.approx(0.59635, abs=0.0001)
    assert row["flops_per_weight_byte"] == pytest.approx(2 * 50 * 16 / 9)
    assert combine_roofline(1298.13, live_tokens=10240)["useful_tflops"] == 4 * row["useful_tflops"]


def test_split_down_worker_floor(expect_error):
    # Identical 4x4 layout. On L41 one owner receives 8,166 routes.
    light = routed_owner_cost(22, 3331, 113)
    heavy = routed_owner_cost(20, 8166, 268)
    assert light["floor_us"] == light["weight_us"] == pytest.approx(532.224)
    assert heavy["weight_us"] == pytest.approx(483.84)
    assert heavy["up_us"] == pytest.approx(heavy["down_us"] * 48 / 56)
    assert heavy["floor_us"] == heavy["down_us"] == pytest.approx(794.8, abs=0.1)
    with expect_error(ValueError, "Invalid routed owner"):
        routed_owner_cost(20, 8166, 255)
