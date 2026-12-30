# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from tests.fdc.model_tier.load_plan import (
    MODELS,
    STAGES,
    LoadPlanError,
    bias_vector,
    chip_experts,
    expert_mesh,
    kv_stripe,
    placement_rule,
    plan,
    ranges,
    ubb_chips,
    ubb_count,
    ubb_of,
)

GLM, KIMI = MODELS["glm-5.3"], MODELS["kimi-k3.1"]
S8X4, S4X4, SUB = STAGES["8x4"], STAGES["4x4"], STAGES["4x4-subtorus"]
CHIP_MAP_8X4 = json.loads((Path(__file__).parent / "testdata" / "chip_map_8x4.json").read_text())


def _hot(model, stage, meshes):
    return ranges(e for m in meshes for e in chip_experts(m, model, stage))


# PLAN.md table 3.4, row by row
@pytest.mark.parametrize(
    "stage, meshes, glm, kimi",
    [
        (S8X4, [(0, 0)], [[0, 7]], [[0, 27]]),
        (
            S8X4,
            ubb_chips(0, S8X4),
            [[0, 15], [32, 47], [64, 79], [96, 111]],
            [[0, 55], [112, 167], [224, 279], [336, 391]],
        ),
        (
            S8X4,
            ubb_chips(1, S8X4),
            [[128, 143], [160, 175], [192, 207], [224, 239]],
            [[448, 503], [560, 615], [672, 727], [784, 839]],
        ),
        (
            S8X4,
            ubb_chips(2, S8X4),
            [[16, 31], [48, 63], [80, 95], [112, 127]],
            [[56, 111], [168, 223], [280, 335], [392, 447]],
        ),
        (
            S8X4,
            ubb_chips(3, S8X4),
            [[144, 159], [176, 191], [208, 223], [240, 255]],
            [[504, 559], [616, 671], [728, 783], [840, 895]],
        ),
        (S4X4, [(0, 0)], [[0, 15]], [[0, 55]]),
        (
            S4X4,
            ubb_chips(0, S4X4),
            [[0, 31], [64, 95], [128, 159], [192, 223]],
            [[0, 111], [224, 335], [448, 559], [672, 783]],
        ),
        (
            S4X4,
            ubb_chips(1, S4X4),
            [[32, 63], [96, 127], [160, 191], [224, 255]],
            [[112, 223], [336, 447], [560, 671], [784, 895]],
        ),
        (SUB, [(0, 0)], [[0, 15]], [[0, 55]]),
    ],
)
def test_hot_experts_table(stage, meshes, glm, kimi):
    assert _hot(GLM, stage, meshes) == glm
    assert _hot(KIMI, stage, meshes) == kimi


@pytest.mark.parametrize("r, c", [(r, c) for r in range(8) for c in range(4)])
def test_8x4_hot_chip_is_row_major(r, c):
    n = 4 * r + c
    assert chip_experts((r, c), GLM, S8X4) == range(8 * n, 8 * n + 8)
    assert chip_experts((r, c), KIMI, S8X4) == range(28 * n, 28 * n + 28)


@pytest.mark.parametrize("r, c", [(r, c) for r in range(4) for c in range(4)])
def test_4x4_tray_half_and_subtorus_are_row_major(r, c):
    assert chip_experts((r, c), GLM, S4X4) == range(16 * (4 * r + c), 16 * (4 * r + c) + 16)
    assert chip_experts((r, c), GLM, SUB) == range(16 * (4 * r + c), 16 * (4 * r + c) + 16)


@pytest.mark.parametrize("stage", [S8X4, S4X4, SUB])
@pytest.mark.parametrize("model", [GLM, KIMI])
def test_every_expert_on_exactly_one_chip(model, stage):
    owners = [expert_mesh(e, model, stage) for e in range(model.experts)]
    for e, m in enumerate(owners):
        assert e in chip_experts(m, model, stage)
    assert len(set(owners)) == stage.chips


def test_placement_rule_text():
    assert placement_rule(S8X4) == "e//epc -> mesh (n//4, n%4), sp_axis 0"
    assert placement_rule(S4X4) == "e//epc -> mesh (n//4, n%4), sp_axis 0"
    assert placement_rule(SUB) == "e//epc -> mesh (n//4, n%4), sp_axis 0"


def test_ubb_formula():
    # u = (row // 4) + (R // 4) * (col // 2)
    assert [ubb_of((r, c), S8X4) for r, c in [(0, 0), (3, 1), (4, 0), (7, 1), (0, 2), (3, 3), (4, 2), (7, 3)]] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]
    assert [ubb_of((r, c), S4X4) for r, c in [(0, 0), (3, 1), (0, 2), (3, 3)]] == [0, 0, 1, 1]
    assert ubb_count(S8X4) == 4 and ubb_count(S4X4) == 2
    assert all(len(ubb_chips(u, S8X4)) == 8 for u in range(4))


def test_kv_stripes():
    assert [kv_stripe((r, c), S8X4) for r, c in [(0, 0), (0, 3), (1, 0), (7, 3)]] == [0, 3, 4, 31]
    assert [kv_stripe((r, c), S4X4) for r, c in [(0, 0), (1, 0), (0, 1), (3, 3)]] == [0, 4, 1, 15]
    assert [kv_stripe((r, c), SUB) for r, c in [(0, 0), (1, 0), (0, 1), (3, 3)]] == [0, 4, 1, 15]


def test_bias_vector():
    v = bias_vector(256, range(8), 2.0)
    assert len(v) == 256 and v[:8] == [2.0] * 8 and set(v[8:]) == {0.0}
    assert set(bias_vector(896, [], 2.0)) == {0.0}


def test_plan_average():
    p = plan("glm-5.3-l6-l7", "8x4", "average", 2.0)
    assert p["bias"] == {"hot": 0.0, "cold": 0.0, "hot_experts": []}
    assert "hot_mesh" not in p and "requested" not in p
    assert p["moe_rows_per_chunk"] == 40960 and p["experts_per_chip"] == 8


def test_plan_hot_chip_mesh_with_steered_indexer():
    p = plan("kimi-k3.1-l3", "8x4", "hot-chip", 2.0, hot_chip=(1, 0), steered_indexer=True)
    assert p["hot_from"] == "mesh" and p["hot_mesh"] == [[1, 0]]
    assert p["bias"]["hot_experts"] == [[112, 139]]
    assert p["hot_kv_stripes"] == [4]
    assert p["requested"] == {"moe_hot_share": 1.0, "idx_hot_share": 1.0}


def test_plan_hot_asic_resolves_from_chip_map():
    # the 8x4 graph descriptor pins tray 1 ASIC 1 to mesh (0,0)
    p = plan("glm-5.3-l6-l7", "8x4", "hot-chip", 2.0, hot_asic=(1, 1), chip_map=CHIP_MAP_8X4)
    assert p["hot_from"] == "physical" and p["hot_mesh"] == [[0, 0]]
    p = plan("glm-5.3-l6-l7", "8x4", "hot-chip", 2.0, hot_asic=(3, 7), chip_map=CHIP_MAP_8X4)
    assert p["hot_mesh"] == [[2, 2]] and p["bias"]["hot_experts"] == [[80, 87]]


def test_plan_hot_tray_is_a_ubb_on_8x4():
    for tray, u in [(1, 0), (2, 1), (3, 2), (4, 3)]:
        p = plan("glm-5.3-l6-l7", "8x4", "hot-ubb", 2.0, hot_tray=tray, chip_map=CHIP_MAP_8X4)
        assert p["hot_mesh"] == [list(m) for m in sorted(ubb_chips(u, S8X4))]


def test_plan_hot_tray_on_subtorus():
    sub_map = [
        {"mesh": [r, c], "tray": 1 + (r // 2) * 2 + c // 2, "asic": 1 + (r % 2) * 2 + c % 2}
        for r in range(4)
        for c in range(4)
    ]
    p = plan("glm-5.3-l6-l7", "4x4-subtorus", "hot-ubb", 2.0, hot_tray=3, chip_map=sub_map)
    assert p["hot_mesh"] == [[2, 0], [2, 1], [3, 0], [3, 1]]
    message = "tray 1 asic 5 is not on the 4x4-subtorus chips"
    with pytest.raises(LoadPlanError, match=message):  # allow-pytest.raises: --noconftest, no expect_error fixture
        plan("glm-5.3-l6-l7", "4x4-subtorus", "hot-chip", 2.0, hot_asic=(1, 5), chip_map=sub_map)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"pattern": "hot-chip"}, "needs a hot target"),
        ({"pattern": "average", "hot_chip": (0, 0)}, "does not match --load average"),
        ({"pattern": "hot-chip", "hot_ubb": 0}, "does not match --load hot-chip"),
        ({"pattern": "hot-chip", "hot_chip": (0, 0), "hot_asic": (1, 1)}, "give one hot target"),
        ({"pattern": "hot-chip", "hot_chip": (8, 0)}, "outside the 8x4 mesh"),
        ({"pattern": "hot-ubb", "hot_ubb": 4}, "out of range 0-3"),
        ({"pattern": "hot-ubb", "hot_ubb": 0, "stage_name": "4x4-subtorus"}, "holds no whole UBB"),
        ({"pattern": "hot-chip", "hot_asic": (1, 1)}, "no chip map"),
        ({"pattern": "hot-chip", "hot_asic": (5, 1), "chip_map": CHIP_MAP_8X4}, "tray 5 is out of range 1-4"),
        ({"pattern": "hot-chip", "hot_asic": (1, 9), "chip_map": CHIP_MAP_8X4}, "asic 9 is out of range 1-8"),
        ({"pattern": "hot-ubb", "hot_tray": 0, "chip_map": CHIP_MAP_8X4}, "tray 0 is out of range 1-4"),
        ({"pattern": "hot-chip", "hot_asic": (1, 1), "chip_map": CHIP_MAP_8X4[:16]}, "chip map has 16 chips"),
        ({"pattern": "spread"}, "unknown load pattern"),
        ({"pattern": "average", "stage_name": "2x2"}, "unknown stage"),
        ({"pattern": "average", "test": "glm-5.3-l9"}, "unknown test"),
    ],
)
def test_plan_refuses(kwargs, message):
    args = {"test": "glm-5.3-l6-l7", "stage_name": "8x4", "hot_bias": 2.0, **kwargs}
    with pytest.raises(LoadPlanError, match=message):  # allow-pytest.raises: --noconftest, no expect_error fixture
        plan(**args)
