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
    peak_weight_rate,
    roofline,
    routed_owner_cost,
)


@pytest.mark.parametrize("lanes,expected", [(1, 644.0771484375), (4, 684.0673828125)])
def test_capacity(lanes, expected):
    size = bank_bytes(users=16, forward_chunks=lanes)
    assert size == expected * MIB
    assert capacity(size / MIB, lanes) == 16
    assert capacity((size - 1) / MIB, lanes) == 15
    assert capacity(0, lanes) == 0
    assert capacity(4096, lanes) == 16


@pytest.mark.parametrize("mode", ["F1", "AAAA", "ABCD"])
def test_component_compute_budget(mode):
    estimate = roofline(10240, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)
    parts = estimate["component_compute_ms"]
    assert set(parts) == {"gdp", "moe", "dsa", "ffn"}
    assert sum(parts.values()) == pytest.approx(estimate["resource_ms"]["compute"])
    chunks = 1 if mode == "F1" else 4
    assert parts["ffn"] == pytest.approx(1.093626 * chunks)
    assert parts["moe"] == pytest.approx(12.455812 * chunks)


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


@pytest.mark.parametrize("mode", ["F1", "AAAA", "ABCD"])
@pytest.mark.parametrize(
    "conversion,bank",
    [("projected", 850.5), ("half-w1", 1063.125), ("half-both", 1275.75), ("wide-both", 1569.375), ("full-both", 1701)],
)
def test_uniform_conversion_prices_only_routed_products(mode, conversion, bank):
    def estimate(**opts):
        return roofline(10240, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100, **opts)

    plain, corrected = estimate(), estimate(conversion=conversion)
    assert plain["routed_mib_per_bank"] == 850.5
    assert corrected["routed_mib_per_bank"] == bank
    for name, work in plain["flops_and_bytes"].items():
        actual = corrected["flops_and_bytes"][name]
        if name == "routed":
            assert actual[1] == 16 * 8 * bank * MIB
            assert actual[0] == pytest.approx(work[0] * bank / 850.5)
        else:
            assert actual == work
    assert corrected["resource_ms"]["sp"] == plain["resource_ms"]["sp"]
    assert corrected["resource_ms"]["seam"] == plain["resource_ms"]["seam"]
    reread = estimate(conversion=conversion, expert_reads=2)
    assert reread["routed_mib_per_bank"] == bank
    assert reread["resource_ms"]["compute"] == corrected["resource_ms"]["compute"]
    assert reread["flops_and_bytes"]["routed"][1] == 2 * corrected["flops_and_bytes"]["routed"][1]


def test_aggregate_rejects_unknown_or_double_conversion(expect_error):
    for conversion, bf8 in (("bad", False), ("full-both", True)):
        with expect_error(ValueError, "uniform BFP4_B"):
            roofline(
                2560,
                "F1",
                chip_tflops=148.5,
                dram_gbs=512,
                cut_gbs=50,
                seam_gbs=100,
                conversion=conversion,
                routed_bf8=bf8,
            )


def test_gdp_spill_matches_shared_kda_layout():
    from models.demos.deepseek_v3_d_p.tt.kda.config import KDA_CHUNK_SIZE, preparation_bytes
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp import STEPS
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import PREPARATION_L1_MASK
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

    assert SPARSE_DISPATCH_FROM + CHUNK == TWO_LEVEL_FROM == 163840
    for mode, offsets in (("F1", [0]), ("AAAA", [0, 1, 2, 3]), ("AABC", [0, 1, 0, 0])):
        for end in (TWO_LEVEL_FROM - CHUNK, TWO_LEVEL_FROM, TWO_LEVEL_FROM + CHUNK):
            model = roofline(end, mode, chip_tflops=148.5, dram_gbs=512, cut_gbs=50, seam_gbs=100)
            # A full gather reads the prefix once. Dispatch reads each receiver's selected rows.
            keys = [end - n * CHUNK for n in offsets]
            rows = sum(16 * 55000 if length - CHUNK >= SPARSE_DISPATCH_FROM else length for length in keys)
            assert model["flops_and_bytes"]["sparse"][1] == 6 * rows * 704


def test_routed_useful_work():
    row = combine_roofline(1298.13)
    bf8 = combine_roofline(1298.13, routed_bf8=True)
    assert bf8["weight_bytes"] == row["weight_bytes"] * 17 // 9
    assert bf8["weight_floor_us"] == pytest.approx(1462.272)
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


def test_owner_floor(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import (
        local_projection_work,
        owner_roofline,
        prefix_workspace_bytes,
    )

    assert prefix_workspace_bytes() == 27.5 * MIB
    assert prefix_workspace_bytes(dispatch=False) == 89.375 * MIB
    assert prefix_workspace_bytes(20480) == prefix_workspace_bytes(20480, dispatch=False)
    with expect_error(ValueError, "Invalid workspace"):
        prefix_workspace_bytes(0)
    work = local_projection_work()
    assert work["gdp"]["weight_bytes"] == 5632 * (8448 + 768) * 17 // 16
    assert work["gdp"]["hifi4_equivalent_flops"] == 2 * 5632 * 640 * (8448 * 2 + 768 * 3) // 4
    assert work["dense"]["flops"] == work["dense"]["hifi4_equivalent_flops"]
    assert work["dsa"]["weight_bytes"] == 5632 * ((4096 + 128) * 17 // 16 + (1024 + 128 + 32) // 4 * 2)
    base = {"active": 512, "max_active": 32, "max_load": 1600, "tiles": 1024}
    layers = (
        3,
        4,
        5,
        7,
        8,
        9,
        11,
        12,
        13,
        15,
        16,
        17,
        19,
        20,
        21,
        23,
        24,
        25,
        27,
        28,
        29,
        30,
        32,
        33,
        34,
        36,
        37,
        38,
        40,
        41,
        42,
        44,
        45,
        46,
        48,
        49,
    )
    rows = {str(i): base for i in layers}
    out = owner_roofline(rows)
    for rank in out["stages"]:
        assert rank["serial_ms"]["routed"] == pytest.approx(0.774144 * 18)
    assert out["serial_ceiling"] * 2 == out["sustained_ceiling"]
    assert out["sustained_ceiling"] > owner_roofline(rows, routed_bf8=True)["sustained_ceiling"]
    split = dict(base, down_ksplit=8, down_workers=48, tiles_per_chip=[64] * 16, assignments_per_chip=[1600] * 16)
    rows["41"] = split
    trial = owner_roofline(rows)
    assert trial["stages"][1]["stage_ms"] == out["stages"][1]["stage_ms"]
    assert [x["peak_tiles"] for x in trial["stages"][1]["layers"] if x["layer"] == 41] == [64]
    rows["41"] = dict(split, tiles_per_chip=[64] * 15)
    with expect_error(ValueError, "Invalid split-down"):
        owner_roofline(rows)
    # At a low matmul rate, worst-owner token skew can move a layer off the DRAM floor.
    rows["41"] = dict(base, max_load=8172)
    slower = owner_roofline(rows, chip_tflops=25)
    assert slower["stages"][1]["stage_ms"] > slower["stages"][0]["stage_ms"]
    rows["41"] = dict(base, max_active=31)
    with expect_error(ValueError, "Invalid F1 owner"):
        owner_roofline(rows)
    del rows["41"]
    with expect_error(ValueError, "Expected 36"):
        owner_roofline(rows)


def test_peak_weight_bandwidth_encloses_every_mapping():
    # With three equally busy owners, the slowest of them must be at least
    # the third fastest physical chip. Never assume mesh order from chip ID.
    from itertools import combinations

    active = [32] * 3 + [18] * 13
    chips = list(reversed(range(16)))
    samples = [{c: 900 + 10 * c + d for c in chips} for d in (4, 10, 0, 2, 1)]
    bounds = peak_weight_rate(active, samples)
    assert bounds["chips"] is None and bounds["owners"] == [0, 1, 2]
    assert bounds["kernel_us"] == [922, 1052]
    assert bounds["useful_gbs"] == pytest.approx([396361.728 / 1052, 396361.728 / 922])
    found = []
    for owners in combinations(chips, 3):
        mapped = list(owners) + [c for c in chips if c not in owners]
        known = peak_weight_rate(active, samples, owner_chips=mapped)
        assert known["chips"] == list(owners)
        lo, hi = known["useful_gbs"]
        assert lo == hi
        found.append(lo)
    assert bounds["useful_gbs"] == [min(found), max(found)]


def test_uniform_w1_projection_matches_full_correction_and_preserves_inputs(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import owner_roofline

    row = dict(
        active=512,
        max_active=32,
        max_load=1600,
        tiles=1024,
        down_ksplit=8,
        down_workers=48,
        routed_weight_format="bfloat4_b",
        active_per_chip=[32] * 16,
        tiles_per_chip=[64] * 16,
        assignments_per_chip=[1600] * 16,
    )
    dense_or_attention = {0, 1, 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47, 50, 51}
    rows = {i: row for i in range(52) if i not in dense_or_attention}
    base = owner_roofline(rows)
    one = 32 * 1536 * 7168 * 576 // 1024
    complete = dict(
        row,
        up_residual_experts=32,
        extra_weight_bytes_per_chip=one,
        corrected_active_per_chip=row["active_per_chip"],
        corrected_tiles_per_chip=row["tiles_per_chip"],
    )
    corrected = {i: complete for i in rows}
    measured_layout = owner_roofline(corrected)
    compact = dict(complete, up_residual_k_blocks=3, extra_weight_bytes_per_chip=one // 2)
    observed = owner_roofline({i: compact for i in rows})
    estimate = owner_roofline(rows, extra_w1_fraction=0.5)
    assert observed["extra_resident_bytes_per_chip"] == 1701 * 1024**2
    assert observed["sustained_ceiling"] == pytest.approx(estimate["sustained_ceiling"])
    for stage in observed["stages"]:
        assert stage["extra_resident_bytes_per_chip"] == 1701 * 1024**2
        assert stage["layers"][0]["up_residual"]["peak_matrices"] == 80
        assert stage["layers"][0]["up_residual"]["peak_up_tiles"] == 96
    for bad in (True, -1, 0, 7, 1.5, 6):
        with expect_error(ValueError, "corrected W1 owner geometry"):
            owner_roofline({**rows, 41: dict(compact, up_residual_k_blocks=bad)})
    for fraction in (0.25, 0.5, 0.75, 1):
        trial = owner_roofline(rows, extra_w1_fraction=fraction)
        assert trial["extra_resident_bytes_per_chip"] == 18 * one * fraction
        assert trial["sustained_ceiling"] < base["sustained_ceiling"]
        for before, after in zip(base["stages"], trial["stages"], strict=True):
            assert after["routed_weight_ms"] == pytest.approx(before["routed_weight_ms"] * (1 + fraction / 2))
            assert after["routed_compute_ms"] == pytest.approx(before["routed_compute_ms"] * 48 / 56 * (1 + fraction))
    assert trial["sustained_ceiling"] == pytest.approx(measured_layout["sustained_ceiling"])
    for up, blocks in ((0, 1), (0.5, 7), (5 / 6, 12), (1, 14)):
        down = blocks / 14
        pair = owner_roofline(rows, extra_w1_fraction=up, extra_w2_blocks=blocks)
        assert pair["extra_w2_blocks"] == blocks
        initial = base["stages"][0]["layers"][0]["split_floor_us"]
        projected = pair["stages"][0]["layers"][0]["split_floor_us"]
        assert projected["w1"] == pytest.approx(initial["w1"] * (1 + up))
        assert projected["w2"] == pytest.approx(initial["w2"] * (1 + down))
        assert projected["dram"] == pytest.approx(initial["dram"] * (1 + (up + down) / 2))
        assert pair["extra_resident_bytes_per_chip"] == round(18 * one * (up + down))
        for before, after in zip(base["stages"], pair["stages"], strict=True):
            assert after["routed_weight_ms"] == pytest.approx(before["routed_weight_ms"] * (1 + (up + down) / 2))
            assert after["routed_compute_ms"] == pytest.approx(
                before["routed_compute_ms"] * max(48 / 56 * (1 + up), 1 + down)
            )
    for bad in (True, -1, 1.5, 15):
        with expect_error(ValueError, "extra W2 K blocks"):
            owner_roofline(rows, extra_w2_blocks=bad)
    with expect_error(ValueError, "uncorrected BFP4_B"):
        owner_roofline({**rows, 41: complete}, extra_w2_blocks=7)
    assert owner_roofline(rows) == base
    for bad in (True, -1, 0.6, 2, float("nan")):
        with expect_error(ValueError, "fraction in quarters"):
            owner_roofline(rows, extra_w1_fraction=bad)
    for bad in ({"down_workers": 64}, {"down_ksplit": 1}, {"routed_weight_format": "bfloat8_b"}, complete):
        with expect_error(ValueError, "uncorrected BFP4_B"):
            owner_roofline({**rows, 41: {**row, **bad}}, extra_w1_fraction=0.5)
    with expect_error(ValueError, "uncorrected BFP4_B"):
        owner_roofline(rows, routed_bf8=True, extra_w1_fraction=0.5)


def test_peak_weight_owner_can_change_with_w1(expect_error):
    active = [24] + [22] * 15
    extra = [0, 8] + [4] * 14
    samples = [{c: 800 + 10 * c for c in range(16)} for _ in range(5)]
    result = peak_weight_rate(active, samples, owner_chips=list(range(16)), corrected_active=extra)
    assert result["owners"] == [1] and result["chips"] == [1]
    assert result["kernel_us"] == [810, 810]
    assert result["weight_bytes"] == (2 * 22 + 8) * 6193152
    half = peak_weight_rate(active, samples, owner_chips=list(range(16)), corrected_active=extra, correction_blocks=3)
    assert half["owners"] == [0, 1] and half["chips"] == [0, 1]
    assert half["weight_bytes"] == 48 * 6193152
    with expect_error(ValueError, "correction K blocks"):
        peak_weight_rate(active, samples, corrected_active=extra, correction_blocks=0)
    with expect_error(ValueError, "active W1"):
        peak_weight_rate(active, samples, corrected_active=[0, 23] + [0] * 14)


def test_peak_weight_bandwidth_uses_max_before_median(expect_error):
    samples = [{c: 800 for c in range(16)} for _ in range(5)]
    for i, s in enumerate(samples):
        s[i] = 1200
    active = [16] * 16
    assert peak_weight_rate(active, samples)["kernel_us"] == [1200, 1200]
    with expect_error(ValueError, "active expert counts"):
        peak_weight_rate([0] * 16, samples)
    with expect_error(ValueError, "Owner map"):
        peak_weight_rate(active, samples, owner_chips=[0] * 16)
    with expect_error(ValueError, "five complete"):
        peak_weight_rate(active, samples[:-1])
    samples[0][4] = float("nan")
    with expect_error(ValueError, "five complete"):
        peak_weight_rate(active, samples)
    samples[0][17] = samples[0].pop(4)
    with expect_error(ValueError, "five complete"):
        peak_weight_rate(active, samples)
