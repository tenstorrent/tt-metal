# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Keep per-chip Flash MoE observations tied to the same shared profiler windows."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf import test_moe_load as load_benchmark
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_moe import measure_owners
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.test_moe_load import (
    WEIGHT_SWEEP,
    fixed_routes,
    weight_response,
    weight_sweep,
)
from tt_py_test_utils_common import moe_block_op_checks as checks
from tt_py_test_utils_common import realtime_profiler_utils as prof


def _records():
    rows = []
    for chip in range(16):
        # Deliberately disjoint chip clocks. Chip 0 enters the tail early
        # and waits, whereas chip 1 owns the longest complete pair.
        time = 10**15 + chip * 10**7
        lengths = (33, 7, 80 if chip == 1 else 60, 17 if chip == 0 else 5)
        for i, (tag, duration) in enumerate(zip(checks.BLOCK_OPS.values(), lengths, strict=True)):
            rows.append(
                dict(
                    runtime_id=1 + i,
                    chip_id=chip,
                    kernel_sources=(tag + "/test.cpp",),
                    start_timestamp=time,
                    end_timestamp=time + duration * 2000,
                    frequency=2.0,
                    duration_ns=duration * 1000,
                )
            )
            time += (duration + 1) * 2000
    return rows[::-1]


def test_shared_moe_profiler_reports_exact_gate_window(monkeypatch):
    window = _records()
    callbacks, runs = {}, []
    monkeypatch.setattr(ttnn.device, "RegisterProgramRealtimeProfilerCallback", lambda cb: callbacks.update(current=cb))
    monkeypatch.setattr(ttnn.device, "UnregisterProgramRealtimeProfilerCallback", lambda handle: callbacks.clear())
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: None)

    def execute(*args, **kwargs):
        runs.append(bool(callbacks))
        if callbacks:
            # An early replay can still be arriving during the first collected window.
            if len(runs) == checks.PERF_WARMUP + 1:
                previous = dict(window[0], start_timestamp=1, end_timestamp=1000000)
                callbacks["current"](SimpleNamespace(dropped=0, records=[SimpleNamespace(**previous)]))
            callbacks["current"](SimpleNamespace(dropped=0, records=[SimpleNamespace(**r) for r in window]))

    monkeypatch.setattr(ttnn, "execute_trace", execute)
    seen = []
    times = checks.traced_op_device_times(None, None, 2, on_records=seen.append)
    assert runs == [False] * checks.PERF_WARMUP + [True, True, True]
    assert seen == [window, window]
    assert times == checks.traced_op_device_times(None, None, 2)
    _, plain = prof.profile_realtime_program(None, execute)
    assert "start_timestamp" not in plain and "frequency" not in plain

    for i, rows in enumerate(seen):
        chips = list(reversed(range(16)))
        sample = measure_owners(rows, chips, {op: times[op][i] for op in checks.BLOCK_OPS})
        assert sample["head_dispatch_ns"] == [41000] * 16
        assert sample["expert_gaps_ns"] == [[1000, 1000]] * 16
        assert sample["by_owner_ns"]["moe_tail"][-1] == 17000
        assert sample["by_owner_ns"]["routed_experts_combine"][-2] == 80000
        pair = sample["pair"]
        assert pair["critical_chip"] == 1 and pair["max_tail_chip"] == 0
        assert pair["span_us"] == pytest.approx(86)
        assert pair["critical_gap_us"] == pytest.approx(1)
        assert pair["independent_excess_us"] == pytest.approx(12)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "clock", "chip", "order", "gates"])
def test_isolated_moe_rejects_mismatched_programs(fault, expect_error):
    rows = _records()
    chips = list(range(16))
    gates = dict(zip(checks.BLOCK_OPS, [33000, 7000, 80000, 17000], strict=True))
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "clock":
        rows[0]["frequency"] = float("nan")
    elif fault == "chip":
        chips[0] = 16
    elif fault == "order":
        rows[0]["start_timestamp"] -= 100000
        rows[0]["end_timestamp"] -= 100000
    else:
        gates["moe_head"] += 1
    with expect_error(ValueError, "MoE|gate"):
        measure_owners(rows, chips, gates)


def test_active_expert_sweep_preserves_destinations_and_tiled_work():
    order = list(weight_sweep())
    width = len(WEIGHT_SWEEP)
    assert len(order) == width**2
    for pos in range(width):
        assert {count for _, count in order[pos::width]} == set(WEIGHT_SWEEP)
    base = fixed_routes(32, 1600)
    for count in WEIGHT_SWEEP:
        ids = fixed_routes(count, 1600)
        assert torch.equal(ids // 32, base // 32)
        if count == 16:
            assert torch.equal(ids, base // 32 * 32 + base % 16)
        bins = torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)
        assert torch.all((bins > 0).sum(1) == count)
        assert torch.all(bins.sum(1) == 1600)
        assert torch.all(((bins + 31) // 32).sum(1) == 64)
        assert (ids.sort().values.diff() > 0).all()
    for count in (16, 32):
        for peak in (3331, 5120, 6400, 8166):
            ids = fixed_routes(count, peak)
            assert torch.bincount((ids // 32).flatten()).max() == peak


@pytest.mark.parametrize("active", [16, 32])
@pytest.mark.parametrize("hot", [1, 2])
def test_one_and_two_hot_routes_hold_work_fixed(active, hot):
    ids = load_benchmark.fixed_expert_skew(active, hot)
    assert torch.equal(ids // 32, fixed_routes(active, 1600) // 32)
    assert (ids.sort().values.diff() > 0).all()
    counts = torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)
    assert torch.all((counts > 0).sum(1) == active)
    assert torch.all(counts.sum(1) == 1600)
    assert torch.all(((counts + 31) // 32).sum(1) == 64)
    # Flash split-down. 128 rows per sub-block, a 4x trigger on the
    # first run, at least four sub-blocks on the second and two cold loads.
    blocks = ((counts + 127) // 128).sort(descending=True).values
    assert torch.all(blocks[:, 0] * (active - 1) >= 4 * blocks[:, 1:].sum(1))
    assert torch.all((blocks >= 4).sum(1) == hot)
    assert torch.all(((blocks > 0) & (blocks <= 2)).sum(1) >= 2)


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("count", [1023, 1024, 1025, 2560])
def test_hot_planner_routes(count, last):
    picks = load_benchmark.planner_routes(count, last=last)
    assert picks.shape == (2560, 10)
    assert (picks.sort().values.diff() > 0).all()
    assert picks.min() >= 0 and picks.max() < 512
    owner, expert = (15, 511) if last else (0, 0)
    mask = picks == expert
    assert torch.all((picks // 32 == owner).sum(1) == 1)
    assert torch.all(mask.sum(0)[1:] == 0)
    assert mask.sum() == count
    assert mask[-count:, 0].all() if last else mask[:count, 0].all()
    assert torch.bincount(picks.flatten(), minlength=512).max() == count


def test_load_benchmark_uses_the_block_clock_and_actual_dispatch(monkeypatch):
    measure = create_autospec(load_benchmark.measure_block, return_value=({"replay_ms": [1] * 15}, torch.tensor([1])))
    expected = fixed_routes(32, 1600)
    actual = expected.flip(-1)
    layer = Mock()
    head = layer._block.return_value.last_head
    dispatch = Mock(return_value={"peak_rows": 400})
    monkeypatch.setattr(load_benchmark, "measure_block", measure)
    monkeypatch.setattr(load_benchmark, "check_placement", lambda head: actual)
    monkeypatch.setattr(load_benchmark, "check_dispatch_traffic", dispatch)
    result = load_benchmark.measure_fixed_routes("mesh", layer, "in", "shared", 7232, expected)
    assert measure.call_args.kwargs == {"start": 0, "payload_bytes": 7232}
    assert measure.call_args.args[2:] == ("moe", None)
    measure.call_args.args[1]()
    layer.assert_called_once_with("in", "shared")
    dispatch.assert_called_once_with(head, actual)
    assert result["dispatch_traffic"] == {"peak_rows": 400}
    assert result["replay_ms"] == [1] * 15


def test_weight_response_conditions_on_tiles_and_load(expect_error):
    cases = [
        dict(
            trial=i,
            active_per_chip=n,
            peak=1600,
            peak_tiles=64,
            op_us={"routed_experts_combine": 150 + 24.192 * n + i - 2},
        )
        for i, n in weight_sweep()
    ]
    result = weight_response(cases)
    assert result["incremental_weight_gbs"] == pytest.approx(512.0)
    assert result["max_residual_us"] == pytest.approx(0)
    with expect_error(ValueError, "Incomplete"):
        weight_response([cases[1], *cases[1:]])
    with expect_error(ValueError, "balanced routing"):
        weight_response([dict(cases[0], peak_tiles=65), *cases[1:]])
    for row in cases:
        row["op_us"]["routed_experts_combine"] = 500
    assert weight_response(cases)["incremental_weight_gbs"] is None
    cases[0]["op_us"]["routed_experts_combine"] = float("inf")
    with expect_error(ValueError, "Invalid routed timing"):
        weight_response(cases)


def test_same_paired_moe_measurement_is_used_when_weights_are_resident(monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf import measure_block as timing

    feed = Mock()
    feed.options = SimpleNamespace(up_residual_experts=32, routed_bf8=False, pin_two_experts=True, combine_landing=None)
    feed.checkpoint_ids = torch.arange(511, -1, -1)
    feed.balance_experts = False
    feed.dims.router.remap_experts = True
    feed._block.return_value.gather_shared_input = False
    feed._routed_layout.return_value = dict(
        pin_two_experts=True,
        up_residual_experts=32,
        up_residual_k_blocks=6,
        down_residual_k_blocks=14,
        down_h_buffers=4,
        down_ksplit=8,
        down_core_count=48,
    )
    picks = torch.arange(25600).reshape(2560, 10) % 512
    routes = torch.zeros(2560, 512)
    routes.scatter_(1, feed.checkpoint_ids[picks], 0.1)
    correction = SimpleNamespace(
        k_blocks=6, delta=dict.fromkeys(range(512)), check_traffic=Mock(return_value=792723456)
    )
    actual = torch.tensor([1.0])
    fake = create_autospec(timing.measure_block, return_value=({"replay_ms": [2.4] * 15}, actual))
    monkeypatch.setattr(timing, "measure_block", fake)
    monkeypatch.setattr(timing, "put_block_input", lambda mesh, x: x)
    monkeypatch.setattr(timing, "check_placement", lambda head, return_weights: (picks, torch.ones_like(picks)))
    monkeypatch.setattr(timing, "check_dispatch_traffic", lambda head, ids: {"peak_rows": 160})
    drop = Mock()
    monkeypatch.setattr(ttnn, "deallocate", drop)
    record = timing.measure_moe_case(
        "mesh",
        feed,
        38,
        5120,
        "fixture",
        7232,
        "shortcut",
        "shared",
        routes,
        "original",
        "stored",
        conversion="full-both",
        correction=correction,
        routed_digest="a" * 64,
    )
    assert drop.call_count == 2 and fake.call_count == 1
    assert fake.call_args.args[2:] == ("moe", "original")
    assert fake.call_args.kwargs == dict(start=5120, payload_bytes=7232, packed_expected="stored")
    assert record["trace_median_ms"] == 2.4 and record["routed_sha256"] == "a" * 64
    assert record["picks"] == record["matched"] == 25600 and record["active"] == 512
    assert record["routed_conversion"] == "full-both-v1" and record["extra_weight_bytes_per_chip"] == 396361728
    assert record["corrected_tiles_per_chip"] == record["tiles_per_chip"]
    assert record["corrected_experts"][0] == list(range(511, 479, -1))
    correction.check_traffic.assert_called_once_with(feed._routed_layout.return_value)
