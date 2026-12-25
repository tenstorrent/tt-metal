# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The block tests check the donor clock for each family and fail on any hot operator."""

import json

import pytest
import torch

from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import (
    MOE_US,
    TRACE_US,
    block_accuracy,
    budget_samples,
    check_budgets,
    moe_fixture_starts,
    moe_replay_groups,
)
from tt_py_test_utils_common.ci_failure import PerfGateFailure


@pytest.fixture(autouse=True)
def _no_cluster_probe(monkeypatch):
    monkeypatch.setattr("tt_py_test_utils_common.moe_block_op_checks.machine", lambda: "host")


def test_block_accuracy_distinguishes_packing_from_device_arithmetic():
    original = torch.tensor([1.0, -1.0, 4.0, 3.0], dtype=torch.float32)
    packed = torch.tensor([1.0, -1.0, 3.75, 3.0], dtype=torch.bfloat16)
    actual = torch.tensor([1.0, -1.0, 3.75, 3.0625], dtype=torch.float32)
    scores = block_accuracy(actual, original, packed)
    assert scores["accuracy_precision"] == "fp64"
    for key, reference in [("", original), ("packed_", packed)]:
        reference = reference.double()
        corr = torch.corrcoef(torch.stack((reference, actual.double())))[0, 1]
        assert scores[key + "pcc"] == pytest.approx(float(corr), abs=1e-12)
        assert scores[key + "nrmse"] == pytest.approx(float((actual - reference).norm() / reference.norm()), abs=1e-12)
    assert scores["conversion_nrmse"] == pytest.approx(float(0.25 / original.double().norm()), abs=1e-12)
    design = torch.stack((actual.double(), torch.ones_like(actual.double())), dim=1)
    target = original.double()
    fit = torch.linalg.lstsq(design, target).solution
    best = (design @ fit - target).norm() / target.norm()
    assert scores["best_affine_nrmse"] == pytest.approx(float(best), abs=1e-12)
    assert scores["best_affine_nrmse"] < scores["nrmse"]
    scaled = block_accuracy(1.25 * original, original)
    assert scaled["pcc"] == pytest.approx(1.0)
    assert scaled["nrmse"] == pytest.approx(0.25)
    assert "packed_nrmse" not in scaled


def test_dense_uses_device_sum_median(expect_error):
    row = dict(block="ffn", layer=0, start=0, device_us=[799] * 4 + [1001] * 3, replay_ms=[2.0] * 15)
    check_budgets([row])
    row["device_us"][0] = 805
    with expect_error(PerfGateFailure, "device"):
        check_budgets([row])


@pytest.mark.parametrize("block,start", [(b, n) for b, limits in TRACE_US.items() for n in limits])
def test_synchronized_trace_clock(block, start, expect_error):
    row = dict(block=block, layer=3, start=start, replay_ms=[TRACE_US[block][start] / 1000] * 15, op_us=MOE_US)
    check_budgets([row])
    row["replay_ms"][:8] = [9.0] * 8
    with expect_error(PerfGateFailure, "trace"):
        check_budgets([row])


@pytest.mark.parametrize("start", [0, 2560, 5120, 53760, 1044480])
def test_full_moe_chunk_has_one_limit_regardless_of_prompt_offset(start, expect_error):
    row = dict(block="moe", layer=29, start=start, replay_ms=[2.65] * 15, op_us=MOE_US)
    check_budgets([row])
    row["replay_ms"][:8] = [2.651] * 8
    with expect_error(PerfGateFailure, "trace"):
        check_budgets([row])


def test_moe_fixture_offsets():
    assert list(moe_fixture_starts(0, 3)) == [0, 2560, 5120]
    assert list(moe_fixture_starts(53760)) == [53760]
    assert list(moe_fixture_starts(1041920, 2)) == [1041920, 1044480]


@pytest.mark.parametrize(
    "start,chunks",
    [(-2560, 1), (False, 1), (2561, 1), (0, 0), (0, -1), (0, True), (1044480, 2), (1047040, 1)],
)
def test_reject_invalid_moe_offsets(start, chunks, expect_error):
    with expect_error(ValueError, "aligned MoE"):
        moe_fixture_starts(start, chunks)


def test_moe_replay_groups_keep_sources_separate(tmp_path, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE

    a, b = tmp_path / "one", tmp_path / "two"
    for i, folder in enumerate((a, b)):
        folder.mkdir()
        data = dict(tokens=[i] * (2560 * (i + 1)), chunk_size=2560, profile=ORIGINAL_PROFILE)
        (folder / "manifest.json").write_text(json.dumps(data))

    def groups(**params):
        other = dict(inputs=str(b / "blocks"), golden=str(b), **params)
        return moe_replay_groups(a / "blocks", moe_fixture_starts(), a, [other])

    first, second = groups(start=2560)
    assert first[0] == a / "blocks" and list(first[1]) == [0] and first[2]["tokens"][0] == 0
    assert second[0] == b / "blocks" and list(second[1]) == [2560] and second[2]["tokens"][0] == 1
    with expect_error(ValueError, "Duplicate MoE offset"):
        groups(start=0, chunks=2)
    with expect_error(ValueError, "outside the recorded prompt"):
        groups(start=2560, chunks=2)
    with expect_error(ValueError, "aligned MoE"):
        groups(start=2561)
    (b / "manifest.json").write_text(json.dumps(dict(data, profile="stored")))
    with expect_error(ValueError, "original full-chunk"):
        groups(start=2560)


def test_moe_operators_are_checked_even_within_trace_budget(expect_error):
    row = dict(block="moe", layer=41, start=0, replay_ms=[1.0] * 15, op_us={**MOE_US, "moe_head": 500, "moe_tail": 400})
    with expect_error(PerfGateFailure, "(?s)2 perf number.*moe_head.*moe_tail"):
        check_budgets([row])


@pytest.mark.parametrize("values", [[1] * 14, [1] * 14 + [float("nan")], [0] * 15])
def test_bad_clock_fails_closed(values, expect_error):
    with expect_error(ValueError, "positive finite samples"):
        list(budget_samples(dict(block="gdp", start=0, replay_ms=values)))
