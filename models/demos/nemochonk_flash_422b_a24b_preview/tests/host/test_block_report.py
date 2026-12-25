# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The all-stage report must separate clocks, checkpoint accuracy and stored accuracy."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_report import (
    _active_dram,
    _balanced_routed_ms,
    _conversion_inputs,
    _matched_conversion,
    _split_summary,
    compare_conversion,
    compare_moe,
    compare_serving,
    dispatch_sweep,
    moe_sweep,
    owner_schedule,
    qkv_sweep,
    report,
    scan_sweep,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import MOE_US, TRACE_US, block_cases


@pytest.fixture
def schedule():
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")

    def rank_rows(rank):
        for kind, i in block_cases(cfg, rank):
            for start in TRACE_US[kind] if kind in ("dsa", "gdp") else [0]:
                row = dict(
                    block=kind,
                    layer=i,
                    start=start,
                    tokens=2560,
                    source=f"layer-{i}",
                    fabric_payload_bytes=7232,
                    trace_median_ms=1.0,
                    replay_ms=[1.0] * 15,
                    pcc=1,
                    nrmse=0,
                )
                if kind == "ffn":
                    row["device_us"] = [700] * 7
                if kind == "moe":
                    row.update(
                        op_us=dict(MOE_US),
                        op_samples_ns={key: [1000 * us] * 5 for key, us in MOE_US.items()},
                        picks=25600,
                        matched=25599,
                        active=512,
                        max_active=32,
                        max_load=1800,
                        tiles=1024,
                        packed_pcc=1,
                        packed_nrmse=0,
                    )
                yield row

    return cfg, list(rank_rows(0)), list(rank_rows(1))


@pytest.mark.parametrize("width", [64, 128.0, "64", True, None, 32])
def test_report_rejects_mixed_or_invalid_gdp_width(schedule, expect_error, width):
    cfg, top, bottom = schedule
    row = next(item for item in bottom if item["block"] == "gdp")
    row["relay_state_width"] = width
    with expect_error(ValueError, "Mixed or invalid GDP relay state"):
        report(cfg, top, bottom)


def test_report_rejects_mixed_qkv(schedule, expect_error):
    cfg, top, bottom = schedule
    next(row for row in bottom if row["block"] == "dsa")["gather_qkv"] = True
    with expect_error(ValueError, "Mixed or invalid DSA QKV"):
        report(cfg, top, bottom)


@pytest.mark.parametrize("flag", [True, 0, None, "serial"])
def test_report_rejects_mixed_gdp(schedule, expect_error, flag):
    cfg, top, bottom = schedule
    row = next(item for item in bottom if item["block"] == "gdp")
    row["share_summary_state"] = flag
    with expect_error(ValueError, "Mixed or invalid GDP scan state storage"):
        report(cfg, top, bottom)
    row["share_summary_state"] = False
    row["gdp_direct_prep"] = flag
    with expect_error(ValueError, "Mixed or invalid GDP preparation"):
        report(cfg, top, bottom)
    row["gdp_direct_prep"] = False
    row["parallel_summary_paths"] = flag
    with expect_error(ValueError, "Mixed or invalid GDP"):
        report(cfg, top, bottom)


def test_compare_native_clocks_without_replacing_flash_budgets(schedule):
    cfg, top, bottom = schedule
    for row in top + bottom:
        row.update(traced_ms=[1.025], eager_ms=[1.6] * 9 + [1.125])
        if row["block"] == "dsa" and row["start"] == 512000:
            row.update(traced_ms=[3.94], eager_ms=[4.5] * 9 + [3.55])
        if row["block"] == "moe":
            row.update(moe_perf_barrier=True)
    result = report(cfg, iter(top), iter(bottom))
    assert result["timing_passes"] == 168
    stats = result["reference_timings"]
    assert stats["moe_perf_barrier"] is True
    groups = {(p["block"], p["start"], p["metric"]): p for p in stats["comparisons"]}
    assert len(groups) == 13
    assert ("dsa", 1044480, "traced") not in groups
    assert ("gdp", 0, "traced") not in groups
    dsa = groups["dsa", 512000, "traced"]
    assert dsa["median_us"] == 3940 and dsa["layers"] == 12
    kimi, glm, ml4 = dsa["references"]
    assert kimi["model"] == "kimi_k3_1" and len(kimi["over"]) == 12
    assert kimi["over"] == glm["over"] == ml4["below"]
    assert kimi["upper_us"] == pytest.approx(3420 * 1.03)
    eager = groups["dsa", 512000, "untraced"]
    assert eager["median_us"] == 3550 and eager["references"][0]["over"] == []
    assert groups["gdp", 1600, "traced"]["references"][0]["target_us"] == pytest.approx(1025)
    assert groups["ffn", 0, "device_sum"]["median_us"] == 700
    assert groups["ffn", 0, "device_sum"]["references"][0]["upper_us"] == 485
    flash, large, line, k3, ring = groups["moe", 0, "sparse_dispatch_2d"]["references"]
    assert flash["upper_us"] == pytest.approx(69.4 * 1.10)
    assert large["lower_us"] == pytest.approx(94.9 * 0.95)
    assert line["model"] == ring["model"] == "glm_5_3"
    assert line["topology"] == "line_ring" and line["upper_us"] == pytest.approx(182.6 * 1.05 + 10)
    assert ring["topology"] == k3["topology"] == "ring_ring"
    assert ring["lower_us"] is None and ring["upper_us"] == pytest.approx(135.3 * 1.05 + 10)


def test_reference_device_times_require_a_consistent_barrier(schedule, expect_error):
    cfg, top, bottom = schedule
    moe = [r for r in top + bottom if r["block"] == "moe"]
    assert report(cfg, top, bottom)["reference_timings"]["moe_perf_barrier"] is None
    moe[0]["moe_perf_barrier"] = 1
    with expect_error(ValueError, "Invalid MoE profiling barrier"):
        report(cfg, top, bottom)
    moe[0]["moe_perf_barrier"] = True
    with expect_error(ValueError, "Inconsistent MoE profiling barriers"):
        report(cfg, top, bottom)
    for row in moe:
        row["moe_perf_barrier"] = False
    stats = report(cfg, top, bottom)["reference_timings"]
    assert stats["moe_perf_barrier"] is False
    assert not any(r["metric"] in MOE_US for r in stats["comparisons"])


@pytest.mark.parametrize("bad", [[], [1, 2], [float("nan")], [-1]])
def test_reference_timings_reject_bad_replays(schedule, expect_error, bad):
    cfg, top, bottom = schedule
    top[0]["traced_ms"] = bad
    with expect_error(ValueError, "positive traced_ms"):
        report(cfg, top, bottom)


def test_reference_timings_reject_partial_clock_data(schedule, expect_error):
    cfg, top, bottom = schedule
    top[0].update(traced_ms=[1], eager_ms=[1] * 9)
    with expect_error(ValueError, "positive eager_ms"):
        report(cfg, top, bottom)
    top[0]["eager_ms"].append(1)
    with expect_error(ValueError, "Inconsistent host timing clocks"):
        report(cfg, top, bottom)


def test_dispatch_profile_uses_verified_device_links(schedule, expect_error):
    import numpy as np

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import moe_traffic

    cfg, top, bottom = schedule
    moe = [x for x in top + bottom if x["block"] == "moe"]
    picks = np.arange(2560)[:, None] // 160 * 32 + np.arange(10)
    picks[0] = 32 * 3 + np.arange(10)
    words = np.zeros((16, 160), dtype=np.int64)
    words[0, 0] = 1 << 3
    saved = moe_traffic(words, picks=picks)
    moe[0]["dispatch_traffic"] = saved
    with expect_error(ValueError, "Missing isolated dispatch"):
        report(cfg, top, bottom)
    for row in moe:
        row["dispatch_traffic"] = deepcopy(saved)
    summary = report(cfg, top, bottom)
    traffic = summary["owner_roofline"]["stages"][0]["layers"][0]["dispatch_traffic"]
    assert traffic == dict(saved, dispatch_us=MOE_US["sparse_dispatch_2d"])
    base = summary["owner_roofline"]
    estimate = base["serial_estimate"]
    assert estimate["prior_tokens"] == 0 and estimate["link_gbs"] == 25
    assert estimate["sustained_ceiling"] < base["sustained_ceiling"]
    assert estimate["slow_stage_ms"] == max(row["stage_ms"] for row in estimate["stages"])
    assert estimate["sustained_ceiling"] == pytest.approx(2560000 / estimate["slow_stage_ms"])
    for row, stage in zip(estimate["stages"], base["stages"], strict=True):
        parts = row["parts_ms"]
        assert parts["projections_and_experts"] == stage["stage_ms"]
        assert parts["dispatch"] == pytest.approx(18 * 1664 / (25 * 1e6))
        assert parts["gdp_scan"] == pytest.approx(20 * 2 * 5.625 * 2**20 / (512 * 1e6))
        assert row["stage_ms"] == pytest.approx(sum(parts.values()))
    assert "balanced_ceiling_no_dispatch" not in estimate and "active_dram" not in base
    uniform = {
        r["layer"]: dict(
            r,
            routed_weight_format="bfloat4_b",
            down_ksplit=8,
            down_workers=48,
            max_load=1600,
            active_per_chip=[32] * 16,
            tiles_per_chip=[64] * 16,
            assignments_per_chip=[1600] * 16,
        )
        for r in moe
    }
    pair = owner_schedule(uniform, extra_w1_fraction=1, extra_w2_blocks=14)
    ceiling = pair["serial_estimate"]
    memory = pair["active_dram"]
    for row in memory["stages"]:
        assert row["active_expert_reads"] == 512 * 18
        assert row["routed_bytes"] == 16 * 8 * 1701 * 2**20
        assert row["routed_ms"] == pytest.approx(row["routed_bytes"] / (16 * 512e6))
        assert row["stage_ms"] == pytest.approx((row["non_routed_bytes"] + row["routed_bytes"]) / (16 * 512e6))
        assert 0 < row["routed_fraction"] < 1
        assert row["routed_fraction"] == pytest.approx(row["routed_ms"] / row["stage_ms"])
    assert memory["sustained_ceiling"] == pytest.approx(2560000 / memory["stages"][0]["stage_ms"])
    for row, stage in zip(ceiling["stages"], pair["stages"], strict=True):
        assert row["balanced_routed_ms"] == pytest.approx(stage["serial_ms"]["routed"])
        assert row["balanced_ms_no_dispatch"] == pytest.approx(row["stage_ms"] - row["parts_ms"]["dispatch"])
    assert ceiling["balanced_ceiling_no_dispatch"] == pytest.approx(
        2560000 / max(r["balanced_ms_no_dispatch"] for r in ceiling["stages"])
    )
    late = {r["layer"]: dict(r, start=53760) for r in moe}
    trial = owner_schedule(late, kda_spill_mib=0)["serial_estimate"]
    assert trial["gdp_spill_ms"] == 0
    for row, stage in zip(trial["stages"], estimate["stages"], strict=True):
        assert row["parts_ms"]["gdp_scan"] == trial["gdp_arithmetic_ms"]
        for name in ("index", "sparse"):
            assert row["parts_ms"][name] > stage["parts_ms"][name]
    with expect_error(ValueError, "GDP DRAM spill"):
        owner_schedule(late, kda_spill_mib=-1)
    with expect_error(ValueError, "same prior KV"):
        owner_schedule({**late, moe[0]["layer"]: moe[0]})
    for change in (
        dict(route_words_checked=False),
        dict(hops=2),
        dict(peak_link_bytes=7232),
        dict(direction="X+"),
        dict(remote_results=1),
    ):
        moe[0]["dispatch_traffic"] = dict(saved, **change)
        with expect_error(ValueError, "Inconsistent dispatch"):
            report(cfg, top, bottom)
    moe[0]["dispatch_traffic"] = saved
    saved["rows_by_link"][0][3][0] = 1
    with expect_error(ValueError, "Invalid 4x4 dispatch link counters"):
        report(cfg, top, bottom)


def test_all_layer_report(schedule):
    cfg, top, bottom = schedule
    row = next(item for item in top if item["block"] == "moe")
    row["op_us"].update(moe_head=400, moe_tail=122)
    row["op_samples_ns"].update(moe_head=[400000] * 5, moe_tail=[122000] * 5)
    row["nrmse"] = 0.16
    result = report(cfg, top, bottom)
    assert result["timing_cases"] == 168
    assert [r["dsa_prefix"] for r in result["estimates"]] == [0, 51200, 512000, 1044480]
    assert result["fabric_payload_bytes"] == 7232
    assert result["router_matches"][3] == dict(matched=25599, picks=25600)
    assert len(result["overruns"]) == 2 and result["timing_passes"] == 167
    assert result["first_chunk_passes"] == 91 and result["stored_moe_passes"] == 36
    assert result["raw_failures"] == [("moe", 3, 0)]
    for estimate in result["estimates"]:
        assert estimate["stage_ms"] == [46.0, 46.0]
        assert estimate["block_only_tps"] == 2560000 / 46


def test_trace_spread_is_the_sum_of_per_layer_quartiles(schedule):
    cfg, top, bottom = schedule
    ffn = [r for r in top if r["block"] == "ffn"]
    # Opposite replay orders must not cancel each other. Neither the
    # extrema nor the independent seven-sample FFN device gate belongs here.
    for idx, row in enumerate(ffn):
        values = [0.2] + [0.90] * 6 + [1.0] + [1.1] * 6 + [5.0]
        row["replay_ms"] = values[::-1] if idx else values
    summary = report(cfg, top, bottom)
    groups = summary["trace_spread"]
    assert len(groups) == 16 and sum(x["calls"] for x in groups) == 168
    a, b = [group for group in groups if group["block"] == "ffn"]
    assert a == dict(block="ffn", rank=0, start=0, calls=2, q1_ms=1.8, median_ms=2.0, q3_ms=2.2)
    assert b["q1_ms"] == b["median_ms"] == b["q3_ms"] == 2.0
    assert summary["timing_passes"] == 168


def test_isolated_moe_at_real_prompt_offset(schedule, expect_error):
    cfg, first, last = schedule
    top, bottom = ([dict(r, start=53760) for r in rows if r["block"] == "moe"] for rows in (first, last))
    records = {f"53760-L{r['layer']}": r["source"] for r in top + bottom}
    bottom[-1]["nrmse"] = 0.11
    top[0]["packed_pcc"] = 0.9
    result = report(cfg, top, bottom, moe_start=53760, records=records)
    assert result["timing_passes"] == result["timing_cases"] == 36
    assert result["original_moe_passes"] == result["stored_moe_passes"] == 35
    assert result["raw_failures"] == [("moe", bottom[-1]["layer"], 53760)]
    assert result["stored_moe_failures"] == [top[0]["layer"]]
    assert result["first_chunk_passes"] is None and result["estimates"] == []
    assert result["moe_start"] == 53760 and result["moe_trace_median_ms"] == 1.0
    assert result["moe_stage_sums_ms"] == [18.0, 18.0]
    assert set(result["owner_roofline"]) == {"stages"}
    sample = result["owner_roofline"]["stages"][0]["layers"][0]
    assert sample["trace_ms"] == 1.0 and sample["op_us"] == MOE_US
    assert sample["original_passed"] and not sample["stored_passed"]
    with expect_error(ValueError, "Replay input"):
        report(cfg, top, bottom, moe_start=53760, records={})
    with expect_error(ValueError, "wrong-stage"):
        report(cfg, top, bottom, moe_start=0)
    with expect_error(ValueError, "Missing"):
        report(cfg, top, bottom[:-1], moe_start=53760)
    with expect_error(ValueError, "Missing|wrong-stage"):
        report(cfg, top, bottom)
    top[0]["routed_weight_format"] = "bfloat8_b"
    with expect_error(ValueError, "BFP4_B"):
        report(cfg, top, bottom, moe_start=53760)


def _sweep_inputs(schedule):
    cfg, top, bottom = schedule
    offsets = (0, 2560, 5120)
    records = {}

    def expand(rows):
        for row in rows:
            if row["block"] != "moe":
                continue
            for offset in reversed(offsets):
                digest = f"input-{offset}-{row['layer']}"
                records[f"{offset}-L{row['layer']}"] = digest
                t = 1.0 + offset / 25600
                yield dict(
                    row,
                    start=offset,
                    source=digest,
                    trace_median_ms=t,
                    replay_ms=[t] * 15,
                    op_us=row["op_us"].copy(),
                    op_samples_ns=row["op_samples_ns"].copy(),
                    routed_weight_format="bfloat4_b",
                    down_ksplit=8,
                    down_workers=48,
                    max_load=1600,
                    assignments_per_chip=[1600] * 16,
                    tiles_per_chip=[64] * 16,
                )

    return cfg, list(expand(top)), list(expand(bottom)), records


def test_routed_split_floor_uses_paired_durations_and_skips_legacy_logs(expect_error):
    def case(dram, up, down, elapsed):
        return dict(split_floor_us=dict(dram=dram, w1=up, w2=down), op_us=dict(routed_experts_combine=elapsed))

    legacy = {"weight_ms": 0.3, "compute_ms": 0.2}
    assert _split_summary([legacy])["median_floor_fraction"] is None
    rows = [legacy, case(400, 240, 320, 1000), case(100, 200, 150, 250), case(550, 580, 600, 1200)]
    result = _split_summary(rows)
    assert result["calls"] == 3
    assert result["largest_floor"] == dict(dram=1, w1=1, w2=1, tie=0)
    assert result["floor_median_us"] == 400 and result["experts_combine_median_us"] == 1000
    assert result["median_floor_fraction"] == 0.5
    assert _split_summary([case(300, 300, 250, 400)])["largest_floor"]["tie"] == 1
    for bad in (0.0, float("nan")):
        with expect_error(ValueError, "experts and combine"):
            _split_summary([case(10, 5, 5, bad)])


def test_moe_sweep_matches_layers_across_prompt_offsets(schedule):
    cfg, top, bottom, records = _sweep_inputs(schedule)
    top[0].update(nrmse=0.11, packed_pcc=0.91)
    top[0]["op_us"]["moe_tail"] = 153.0
    top[0]["op_samples_ns"]["moe_tail"] = [153000] * 5
    bottom[2].update(trace_median_ms=2.7, replay_ms=[2.7] * 15)
    result = moe_sweep(cfg, iter(top), reversed(bottom), start=0, chunks=3, records=records)
    assert result["starts"] == [0, 2560, 5120]
    assert result["timing_cases"] == result["weight_above_math"] == 108
    assert result["split_floor"]["largest_floor"] == dict(dram=108, w1=0, w2=0, tie=0)
    assert result["split_floor"]["median_floor_fraction"] == pytest.approx(774.144 / MOE_US["routed_experts_combine"])
    assert [(x["start"], x["calls"]) for x in result["split_floor_by_start"]] == [(0, 36), (2560, 36), (5120, 36)]
    assert result["timing_passes"] == 106
    assert result["misses_by_metric"] == {**dict.fromkeys(MOE_US, 0), "moe_tail": 1, "trace": 1}
    assert result["original_moe_passes"] == result["stored_moe_passes"] == 107
    assert result["moe_trace_median_ms"] == 1.1 and result["program_medians_us"] == MOE_US
    assert len(result["matched_layers"]) == 36
    assert [r["timing_passes"] for r in result["chunks"]] == [35, 36, 35]
    first = result["matched_layers"][0]
    assert first["trace_ms"] == [1.0, 1.1, 1.2] and first["tile_peak"] == [64] * 3
    assert first["range_us"] == pytest.approx(200)
    assert first["tail_us"][-1] == 153.0


def test_moe_sweep_distinguishes_calibration_by_layer(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)

    def run():
        return moe_sweep(cfg, top, bottom, start=0, chunks=3, records=records)

    assert run()["calibrated_weights"] is False
    for row in top:
        row["calibration_sha256"] = f"{row['layer']:064x}"
    with expect_error(ValueError, "Mixed standard and calibrated"):
        run()
    for row in bottom:
        row["calibration_sha256"] = f"{row['layer']:064x}"
    assert run()["calibrated_weights"] is True
    top[0]["calibration_sha256"] = "d" * 64
    with expect_error(ValueError, "Mixed MoE configuration"):
        run()


def test_checkpoint_conversion_is_separate_from_standard_and_calibrated_sweeps(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)

    def run():
        return moe_sweep(cfg, top, bottom, start=0, chunks=3, records=records)

    assert run()["routed_conversion"] == "plain"
    for row in top + bottom:
        row["routed_conversion"] = "projected-v1"
    with expect_error(ValueError, "requires a weight digest"):
        run()
    for row in top + bottom:
        row["routed_sha256"] = f"{row['layer']:064x}"
    assert run()["routed_conversion"] == "projected-v1"
    assert run()["calibrated_weights"] is False
    for row in bottom:
        row.pop("routed_conversion")
        row.pop("routed_sha256")
    with expect_error(ValueError, "Mixed or invalid MoE conversion"):
        run()
    for row in top + bottom:
        row["calibration_sha256"] = "a" * 64
    with expect_error(ValueError, "without calibration"):
        run()


def test_moe_sweep_holds_each_fitted_pair_fixed(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)

    def run():
        return moe_sweep(cfg, top, bottom, start=0, chunks=3, records=records)

    for row in top + bottom:
        row["routed_sha256"] = f"{row['layer']:064x}"
    with expect_error(ValueError, "Invalid fitted MoE weight digest"):
        run()
    for row in top + bottom:
        row["calibration_sha256"] = "a" * 64
    assert run()["calibrated_weights"] is True
    top[0]["routed_sha256"] = "d" * 64
    with expect_error(ValueError, "Mixed MoE configuration"):
        run()
    top[0].pop("routed_sha256")
    with expect_error(ValueError, "Mixed MoE configuration"):
        run()
    for row in top:
        row["routed_sha256"] = "bad"
    with expect_error(ValueError, "Invalid fitted MoE weight digest"):
        run()


def test_moe_sweep_separates_shared_input_paths(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)

    def run():
        return moe_sweep(cfg, top, bottom, start=0, chunks=3, records=records)

    original = run()
    assert original["moe_head_gather"] is False
    top[0]["moe_head_gather"] = True
    with expect_error(ValueError, "shared-input gather"):
        run()
    for row in top + bottom:
        row["moe_head_gather"] = row["start"] == 0
    with expect_error(ValueError, "shared-input gather across chunks"):
        run()
    for row in top + bottom:
        row["moe_head_gather"] = True
    candidate = run()
    assert candidate["moe_head_gather"] is True
    assert candidate["timing_passes"] == original["timing_passes"]


def test_two_input_head_compares_matched_full_calls(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)
    for row in top + bottom:
        row.update(combine_landing="default", output_sha256="e" * 64, topk_sha256="f" * 64)
    paired = deepcopy((top, bottom))
    for rank in paired:
        rank.reverse()
        for row in rank:
            t = row["trace_median_ms"] - 0.06
            row.update(moe_head_gather=True, trace_median_ms=t, replay_ms=[t] * 15)
            row["op_us"]["moe_head"] += 20
            row["op_samples_ns"]["moe_head"] = [row["op_us"]["moe_head"] * 1000] * 5

    def run():
        return compare_moe(cfg, paired, (top, bottom), start=0, chunks=3, records=records)

    result = run()
    assert result["calls"] == result["faster"] == 108
    assert result["median_saved_us"] == pytest.approx(60)
    flags = result["replay_comparison"]
    assert flags["faster_groups"] == flags["affected_groups"] == 6
    assert flags["timing_passes"] == 0 and flags["timing_cases"] == 108
    assert flags["stored_passes"] == flags["original_passes"] == 108
    assert result["matched"][0]["head_delta_us"] == 20
    assert result["paired"]["timing_passes"] == 0  # A shorter full call cannot relax the head limit.
    for row in top + bottom + paired[0] + paired[1]:
        row.update(calibration_sha256="a" * 64, routed_sha256="b" * 64)
    for row in top[:3]:
        row["routed_sha256"] = "c" * 64
    with expect_error(ValueError, "Mismatched fitted MoE weights"):
        run()
    for row in top[:3]:
        row["routed_sha256"] = "b" * 64
    for key, value in (("topk_sha256", "a" * 64), ("output_sha256", "b" * 64), ("combine_landing", "changed")):
        old = top[0][key]
        for row in top[:3]:
            row[key] = value
        with expect_error(ValueError, "Mismatched " + key):
            run()
        for row in top[:3]:
            row[key] = old
    top[0].pop("output_sha256")
    with expect_error(ValueError, "Missing output_sha256"):
        run()
    with expect_error(ValueError, "gather mode"):
        compare_moe(cfg, (top, bottom), paired, start=0, chunks=3, records=records)


def _placement_inputs(schedule):
    import numpy as np

    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import moe_traffic

    cfg, top, bottom, records = _sweep_inputs(schedule)
    ids = np.arange(2560)[:, None] // 160 * 32 + (np.arange(2560)[:, None] * 10 + np.arange(10)) % 32
    traffic = moe_traffic(np.zeros((16, 160), dtype=np.int64), picks=ids)
    for row in top + bottom:
        row.update(
            combine_landing="default",
            output_sha256="e" * 64,
            topk_sha256="f" * 64,
            pin_two_experts=False,
            dispatch_traffic=traffic,
            balanced_experts=False,
            logical_topk_sha256="a" * 64,
            router_weights_sha256="b" * 64,
        )
    return cfg, top, bottom, records


def _serving_inputs(schedule):
    cfg, top, bottom, records = _placement_inputs(schedule)
    for stage in (top, bottom):
        for row in list(stage):
            row.update(
                serving_conversion="plain",
                relay_requested=True,
                pin_two_experts=True,
                moe_perf_barrier=True,
                moe_head_gather=False,
                accuracy_precision="fp64",
                active_per_chip=[32] * 16,
                nrmse=0.14,
            )
            for key in ("packed_pcc", "packed_nrmse"):
                row.pop(key)
            if row["start"] == 0:
                key = f"53760-L{row['layer']}"
                records[key] = f"held-out-{key}"
                stage.append(dict(row, start=53760, source=records[key]))
    projected = deepcopy((top, bottom))
    for row in projected[0] + projected[1]:
        row.update(serving_conversion="projected", routed_conversion="projected-v1", nrmse=0.09, output_sha256="c" * 64)

    return cfg, (top, bottom), records, projected


def test_serving_comparison_requires_complete_matched_two_rank_runs(schedule, expect_error):
    cfg, (top, bottom), records, projected = _serving_inputs(schedule)

    def compare():
        return compare_serving(cfg, projected, (top, bottom), start=0, chunks=3, records=records, extra_starts=(53760,))

    one = projected[0][-1]
    one["nrmse"] = 0.11
    data = compare()
    assert data["original_cases"] == data["timing_passes"] == data["improved"] == 144
    assert data["original_passes"] == 143 and data["control_passes"] == 0
    assert data["stored_passes"] == data["stored_cases"] == 0
    assert data["overlapping_groups"] == 8
    assert data["accuracy_misses"] == [((one["layer"], 53760), 0.11, 1)]
    for key, bad, match in (
        ("source", "wrong", "Replay input"),
        ("router_weights_sha256", "9" * 64, "router_weights_sha256"),
        ("down_ksplit", 4, "serving configuration"),
        ("relay_requested", False, "serving configuration"),
        ("trace_median_ms", 20, "Trace median"),
        ("serving_conversion", "plain", "serving configuration"),
    ):
        saved = one[key]
        one[key] = bad
        with expect_error(ValueError, match):
            compare()
        one[key] = saved
    projected[0].pop()
    with expect_error(ValueError, "Missing 1 serving"):
        compare()


def test_remapped_serving_preserves_logical_choices_and_device_bytes(schedule, expect_error):
    cfg, _, records, original = _serving_inputs(schedule)
    for stage in original:
        for row in stage:
            row.update(remapped_slots=False)
    remapped = deepcopy(original)
    for stage in remapped:
        for row in stage:
            row.update(
                balanced_experts=True, remapped_slots=True, topk_sha256="d" * 64, assignments_per_chip=[1600] * 16
            )

    def compare():
        return compare_serving(
            cfg, remapped, original, start=0, chunks=3, records=records, extra_starts=(53760,), placement=True
        )

    report = compare()
    assert report["comparison"] == "placement" and report["original_cases"] == 144
    assert report["improved"] == 0 and report["control_passes"] == report["original_passes"]
    one = remapped[1][-1]
    for field, changed, reason in (
        ("output_sha256", "a" * 64, "output_sha256"),
        ("router_weights_sha256", "4" * 64, "router_weights_sha256"),
        ("logical_topk_sha256", "5" * 64, "logical_topk_sha256"),
        ("remapped_slots", False, "remapped"),
        ("balanced_experts", False, "remapped"),
        ("serving_conversion", "plain", "serving configuration"),
        ("dispatch_traffic", {}, "dispatch traffic"),
    ):
        old = one[field]
        one[field] = changed
        with expect_error(ValueError, reason):
            compare()
        one[field] = old


def test_compare_conversion_binds_inputs_routes_and_both_accuracy_controls(schedule, expect_error):
    cfg, top, bottom, records = _placement_inputs(schedule)
    for row in top + bottom:
        row.update(
            moe_perf_barrier=True,
            moe_head_gather=False,
            accuracy_precision="fp64",
            active_per_chip=[32] * 16,
            nrmse=0.12,
            conversion_nrmse=0.11,
        )
    new = deepcopy((top, bottom))
    for row in new[0] + new[1]:
        t = row["trace_median_ms"] + 0.2
        row.update(
            routed_conversion="projected-v1",
            routed_sha256=f"{row['layer']:064x}",
            trace_median_ms=t,
            replay_ms=[t] * 15,
            output_sha256="c" * 64,
            nrmse=0.09,
            conversion_nrmse=0.08,
        )
    new[0][0]["packed_nrmse"] = 0.11
    new[1][1]["conversion_nrmse"] = 0.10

    def compare(boundary=5120):
        return compare_conversion(cfg, new, (top, bottom), start=0, chunks=2, records=records, extra_starts=(boundary,))

    result = compare()
    assert result["calls"] == result["improved"] == 108
    assert result["control"]["original_moe_passes"] == 0
    assert result["converted"]["original_moe_passes"] == 108
    assert result["original_and_stored_passes"] == 107
    assert result["conversion_over_limit"] == result["original_failures_already_over_limit"] == 0
    new[1][1].update(conversion_nrmse=0.101, nrmse=0.104)
    new[1][2].update(conversion_nrmse=0.101)
    new[1][3].update(nrmse=0.103)
    count = compare()
    assert count["conversion_over_limit"] == 2
    assert count["original_failures_already_over_limit"] == 1
    assert result["matched"][0]["original_nrmse"] == [0.12, 0.09]
    assert result["median_added_us"] == pytest.approx(200)
    assert result["replay_comparison"]["timing_passes"] == 108
    with expect_error(ValueError, "Duplicate MoE offset"):
        compare(2560)
    for key, value in (
        ("router_weights_sha256", "9" * 64),
        ("logical_topk_sha256", "x"),
        ("topk_sha256", None),
        ("dispatch_traffic", {}),
        ("assignments_per_chip", [1601] * 16),
        ("tiles_per_chip", [63] * 16),
        ("moe_head_gather", True),
        ("accuracy_precision", "fp32"),
    ):
        with expect_error(ValueError, "mismatched|FP64"):
            _matched_conversion(top[0], dict(new[0][0], **{key: value}))


def test_held_out_moe_replay_uses_its_own_layer_hashes(tmp_path, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE

    base, tail = tmp_path / "base", tmp_path / "tail"
    base.mkdir()
    tail.mkdir()
    manifest = dict(profile=ORIGINAL_PROFILE, tokens=[1] * 7680, chunk_size=2560, inputs={"model": "a"})
    primary = dict(manifest, records={"0-L3": "a", "5120-L3": "b", "5120-L4": "c"})
    other = dict(manifest, records={"0-L3": "other", "5120-L3": "held-out"}, layer_record_start=5120)
    (base / "manifest.json").write_text(json.dumps(primary))
    (tail / "manifest.json").write_text(json.dumps(other))
    records, extra = _conversion_inputs(base, tail, 0, 1)
    assert records == {"0-L3": "a", "5120-L3": "held-out"} and extra == (5120,)
    with expect_error(ValueError, "held-out"):
        _conversion_inputs(base, tail, 0, 3)
    (tail / "manifest.json").write_text(json.dumps(dict(other, inputs={"model": "b"})))
    with expect_error(ValueError, "checkpoint"):
        _conversion_inputs(base, tail, 0, 1)


def test_placement_preserves_ordered_logical_routes_weights_and_outputs(schedule, expect_error):
    cfg, top, bottom, records = _placement_inputs(schedule)
    trial = deepcopy((top, bottom))
    for row in trial[0] + trial[1]:
        row.update(balanced_experts=True, topk_sha256="d" * 64)

    def run():
        return compare_moe(cfg, trial, (top, bottom), start=0, chunks=3, records=records)

    result = run()
    assert result["calls"] == 108 and result["feature"] == "balanced_experts"
    assert result["balanced"]["balanced_experts"] and not result["original"]["balanced_experts"]
    for key in ("logical_topk_sha256", "router_weights_sha256", "output_sha256"):
        original = trial[0][0][key]
        trial[0][0][key] = "c" * 64
        with expect_error(ValueError, f"Mismatched {key}"):
            run()
        trial[0][0][key] = original
    trial[0][0]["balanced_experts"] = False
    with expect_error(ValueError, "Mixed or invalid MoE expert placements"):
        run()
    for row in trial[0] + trial[1]:
        row["balanced_experts"] = row["start"] != 0
    with expect_error(ValueError, "Mixed MoE expert placements across chunks"):
        run()


def test_expert_schedule_requires_the_same_work_and_output(schedule, expect_error):
    cfg, top, bottom, records = _placement_inputs(schedule)
    trial = deepcopy((top, bottom))
    for row in trial[0] + trial[1]:
        row["pin_two_experts"] = True
        row["op_us"]["routed_experts_combine"] -= 41
        row["op_samples_ns"]["routed_experts_combine"] = [row["op_us"]["routed_experts_combine"] * 1000] * 5

    def run():
        return compare_moe(cfg, trial, (top, bottom), start=0, chunks=3, records=records)

    result = run()
    assert result["calls"] == 108 and result["feature"] == "pin_two_experts"
    assert result["matched"][0]["combine_delta_us"] == -41
    assert result["median_saved_us"] == 0  # The kernel got faster but the full trace did not.
    assert not result["single"]["pin_two_experts"] and result["two"]["pin_two_experts"]
    trial[0][0]["pin_two_experts"] = False
    with expect_error(ValueError, "Mixed or invalid MoE expert schedules"):
        run()
    for row in trial[0] + trial[1]:
        row["pin_two_experts"] = row["start"] != 0
    with expect_error(ValueError, "Mixed MoE expert schedules across chunks"):
        run()
    for row in trial[0] + trial[1]:
        row.update(moe_head_gather=True, pin_two_experts=True)
    with expect_error(ValueError, "exactly one"):
        run()
    for row in trial[0] + trial[1]:
        row["moe_head_gather"] = False
    top[0]["output_sha256"] = "b" * 64
    with expect_error(ValueError, "Mismatched output_sha256"):
        run()
    top[0]["output_sha256"] = "e" * 64
    for row in top + bottom:
        row.pop("dispatch_traffic")
    with expect_error(ValueError, "Missing device routes"):
        run()


def test_moe_sweep_rejects_mismatched_inputs(schedule, expect_error):
    cfg, top, bottom, records = _sweep_inputs(schedule)

    def run():
        return moe_sweep(cfg, top, bottom, start=0, chunks=3, records=records)

    with expect_error(ValueError, "Missing"):
        moe_sweep(cfg, top[1:], bottom, start=0, chunks=3, records=records)
    with expect_error(ValueError, "Duplicate"):
        moe_sweep(cfg, top + top[:1], bottom, start=0, chunks=3, records=records)
    with expect_error(ValueError, "Unexpected MoE start"):
        moe_sweep(cfg, top, bottom, start=2560, chunks=3, records=records)
    with expect_error(ValueError, "replay manifest"):
        moe_sweep(cfg, top, bottom, start=0, chunks=3, records=None)
    for key, value, reason in (
        ("source", top[1]["source"], "Replay input"),
        ("down_ksplit", 4, "Mixed MoE"),
    ):
        saved = top[0][key]
        top[0][key] = value
        with expect_error(ValueError, reason):
            run()
        top[0][key] = saved
    for row in top + bottom:
        if row["start"] == 2560:
            row["fabric_payload_bytes"] = 6208
    with expect_error(ValueError, "payload across chunks"):
        run()


def test_incomplete_report(schedule, expect_error):
    cfg, top, bottom = schedule
    with expect_error(ValueError, "Missing"):
        report(cfg, top[:-1], bottom)
    with expect_error(ValueError, "Duplicate"):
        report(cfg, top + [top[0]], bottom)
    with expect_error(ValueError, "wrong-stage"):
        report(cfg, bottom, top)
    top[0]["replay_ms"][-1] = float("nan")
    with expect_error(ValueError, "Invalid trace"):
        report(cfg, top, bottom)


@pytest.mark.parametrize(
    "field, bad, reason",
    [
        ("source", "another prompt", "input"),
        ("fabric_payload_bytes", 6208, "payload"),
        ("trace_median_ms", 1.1, "median"),
        ("matched", 25601, "assignments"),
    ],
)
def test_mixed_sweep(schedule, expect_error, field, bad, reason):
    cfg, top, bottom = schedule
    row = next(item for item in bottom if item["block"] == "moe")
    row[field] = bad
    with expect_error(ValueError, reason):
        report(cfg, top, bottom)


def test_inconsistent_program_time(schedule, expect_error):
    cfg, top, bottom = schedule
    row = next(item for item in top if item["block"] == "moe")
    row["op_us"]["sparse_dispatch_2d"] -= 5
    with expect_error(ValueError, "samples for sparse_dispatch_2d"):
        report(cfg, top, bottom)


@pytest.fixture
def gdp_logs(schedule):
    cfg, top, bottom = schedule
    serial = tuple([r for r in stage if r["block"] == "gdp"] for stage in (top, bottom))
    manifest = {}
    for stage in serial:
        for row in stage:
            row.update(
                parallel_summary_paths=False,
                summary_workers=48,
                prepare_l1_mask=95,
                prepare_dram_bytes=5_898_240,
                prepare_in_dram=True,
                terms_in_dram=False,
                correction_cores_per_head=6,
                projection_plans={},
                output_sha256="a" * 64,
                gdp_state_sha256="b" * 64,
                programs_us={"projection": 210, "scan": 250, "relay": 90, "pack": 65, "prepare": 90, "rest": 265},
                device_us=[970] * 7,
            )
            manifest[f"0-L{row['layer']}"] = row["source"]
    parallel = deepcopy(serial)
    for stage in parallel:
        stage.reverse()
        for row in stage:
            row.update(
                parallel_summary_paths=True,
                summary_workers=96,
                programs_us={"projection": 210, "scan": 180, "relay": 100, "pack": 65, "prepare": 90, "rest": 265},
                device_us=[910] * 7,
                trace_median_ms=0.94,
                replay_ms=[0.94] * 15,
            )

    return cfg, parallel, serial, manifest


@pytest.mark.parametrize("parallel_paths", [False, True])
def test_gdp_relay_then_resident_decay(gdp_logs, expect_error, parallel_paths):
    cfg, parallel, serial, manifest = gdp_logs
    standard = parallel if parallel_paths else serial
    single = deepcopy(standard)
    for stage in single:
        for row in stage:
            row.update(gdp_placement="single", heads_per_relay_core=1)
            row["programs_us"]["relay"] -= 5
            row["programs_us"]["rest"] += 5
    resident = deepcopy(single)
    for stage in resident:
        for row in stage:
            row.update(gdp_placement="resident", prepare_l1_mask=127, prepare_dram_bytes=0, prepare_in_dram=False)
            row["programs_us"]["prepare"] -= 7
            row["programs_us"]["rest"] += 7

    relay = scan_sweep(cfg, single, standard, records=manifest)
    assert relay["change"] == "relay"
    assert all(s["relay_saved_us"] == 5 and s["prepare_saved_us"] == 0 for s in relay["by_stage"])
    decay = scan_sweep(cfg, resident, single, records=manifest)
    assert decay["change"] == "decay" and decay["control_parallel"] is parallel_paths
    assert decay["first_chunk_passes"] == 40
    assert decay["matched"][0]["single"]["decay_dram_bytes"] == 11_796_480
    assert decay["matched"][0]["resident"]["decay_dram_bytes"] == 0
    assert all(s["relay_saved_us"] == 0 and s["prepare_saved_us"] == 7 for s in decay["by_stage"])
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, resident, standard, records=manifest)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, single, serial if parallel_paths else parallel, records=manifest)
    resident[0][0]["heads_per_relay_core"] = 2
    with expect_error(ValueError, "GDP relay geometry"):
        scan_sweep(cfg, resident, single, records=manifest)


@pytest.mark.parametrize("parallel_paths", [False, True])
def test_gdp_packing_and_preparation_compared_together(gdp_logs, parallel_paths, expect_error):
    cfg, parallel, serial, manifest = gdp_logs
    packed = parallel if parallel_paths else serial
    direct = deepcopy(packed)
    for stage in direct:
        for row in stage:
            row["gdp_direct_prep"] = True
            assert row["programs_us"].pop("pack") == 65
            row["programs_us"]["prepare"] += 45
            row["device_us"] = [v - 20 for v in row["device_us"]]
            row["trace_median_ms"] -= 0.01
            row["replay_ms"] = [t - 0.01 for t in row["replay_ms"]]

    result = scan_sweep(cfg, direct, packed, records=manifest)
    assert result["change"] == "preparation" and len(result["matched"]) == 80
    for stage in result["by_stage"]:
        assert stage["pack_saved_us"] == 65 and stage["prepare_saved_us"] == -45
        assert stage["pack_prepare_saved_ms"] == pytest.approx(0.4)
        assert stage["trace_saved_ms"] == pytest.approx(0.2)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, direct, serial if parallel_paths else parallel, records=manifest)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, packed, direct, records=manifest)
    row = direct[1][-1]
    row["gdp_direct_prep"] = False
    with expect_error(ValueError, "Wrong GDP scan"):
        scan_sweep(cfg, direct, packed, records=manifest)
    row["gdp_direct_prep"] = True
    row["programs_us"]["pack"] = row["programs_us"].pop("rest")
    with expect_error(ValueError, "Wrong GDP pack count"):
        scan_sweep(cfg, direct, packed, records=manifest)


@pytest.mark.parametrize("parallel_paths", [False, True])
def test_gdp_compact_relay_compares_only_the_state_width(gdp_logs, parallel_paths, expect_error):
    cfg, parallel, serial, manifest = gdp_logs
    square = parallel if parallel_paths else serial
    compact = deepcopy(square)
    for stage in compact:
        for row in stage:
            row["relay_state_width"] = 64
            row["programs_us"]["projection"] -= 3
            row["programs_us"]["relay"] -= 27
            row["device_us"] = [v - 30 for v in row["device_us"]]
            row["trace_median_ms"] -= 0.025
            row["replay_ms"] = [t - 0.025 for t in row["replay_ms"]]

    def compare():
        return scan_sweep(cfg, compact, square, records=manifest)

    result = compare()
    assert result["change"] == "state" and len(result["matched"]) == 80
    assert (result["control_state_width"], result["candidate_state_width"]) == (128, 64)
    assert result["first_chunk_passes"] == 40
    for stage in result["by_stage"]:
        wire = stage["relay_model_per_call"]
        assert wire["square"]["payload_bytes"] == 2 * wire["compact"]["payload_bytes"]
        assert wire["square"]["packets"] == 2 * wire["compact"]["packets"]
        assert stage["projection_saved_us"] == 3 and stage["relay_saved_us"] == 27
        assert stage["projection_saved_ms"] == pytest.approx(0.06)
        assert stage["relay_saved_ms"] == pytest.approx(0.54)
        assert stage["trace_saved_ms"] == pytest.approx(0.5)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, compact, serial if parallel_paths else parallel, records=manifest)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, square, compact, records=manifest)
    current = compact[-1][-1]
    for key, value, pattern in (
        ("relay_state_width", 128, "Wrong GDP scan"),
        ("relay_state_width", 64.0, "Wrong GDP scan"),
        ("relay_state_width", 32, "Wrong GDP scan"),
        ("gdp_state_sha256", "c" * 64, "Mismatched gdp_state"),
        ("output_sha256", "c" * 64, "Mismatched output"),
        ("projection_plans", {"extra": []}, "Mismatched projection"),
    ):
        saved = current[key]
        current[key] = value
        with expect_error(ValueError, pattern):
            compare()
        current[key] = saved
    current["programs_us"]["hidden"] = current["programs_us"].pop("projection")
    with expect_error(ValueError, "Incomplete GDP profile"):
        compare()


@pytest.mark.parametrize("parallel", [False, True])
def test_gdp_state_sharing_preserves_paths_and_geometry(gdp_logs, parallel, expect_error):
    cfg, dual, serial, manifest = gdp_logs
    separate = dual if parallel else serial
    shared = deepcopy(separate)
    for stage in shared:
        for row in stage:
            row["share_summary_state"] = True
            row["programs_us"]["scan"] -= 12
            row["device_us"] = [x - 12 for x in row["device_us"]]
            row["trace_median_ms"] -= 0.009
            row["replay_ms"] = [x - 0.009 for x in row["replay_ms"]]

    result = scan_sweep(cfg, shared, separate, records=manifest)
    assert result["change"] == "storage"
    assert result["control_share_summary_state"] is False and result["candidate_share_summary_state"] is True
    assert result["first_chunk_passes"] == 40 and len(result["matched"]) == 80
    for stage in result["by_stage"]:
        model = stage["scan_state_per_call"]
        assert model["shared"]["update_pack_bytes"] == 90 * 2**20
        assert model["separate"]["update_pack_bytes"] == 180 * 2**20
        assert stage["scan_saved_ms"] == pytest.approx(0.24)
        assert stage["trace_saved_ms"] == pytest.approx(0.18)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, shared, serial if parallel else dual, records=manifest)
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, separate, shared, records=manifest)
    for stage in shared:
        for row in stage:
            row["relay_state_width"] = 64
    with expect_error(ValueError, "one GDP change"):
        scan_sweep(cfg, shared, separate, records=manifest)
    for value in (False, 1, None, "enabled"):
        shared[1][-1]["share_summary_state"] = value
        with expect_error(ValueError, "Wrong GDP scan"):
            scan_sweep(cfg, shared, separate, records=manifest)


def test_gdp_speed_is_separate_from_accuracy_budgets_and_replay_variation(gdp_logs):
    cfg, parallel, serial, manifest = gdp_logs
    for row in parallel[0]:
        if row["start"] == 0:
            # The median is faster, but the control sits inside the replay range.
            row.update(replay_ms=[1.05, 0.94, 0.9] * 5)
        else:
            row.update(trace_median_ms=1.1, replay_ms=[1.1] * 15)
    next(row for row in parallel[1] if row["start"] == 0)["nrmse"] = 0.11
    summary = scan_sweep(cfg, parallel, serial, records=manifest)["replay_comparison"]
    assert summary["original_passes"] == 39 and summary["original_cases"] == 40
    assert summary["timing_passes"] == summary["timing_cases"] == 80
    assert summary["faster_groups"] == 2 and summary["slower_groups"] == summary["overlapping_groups"] == 1
    first, second, *rest = summary["by_stage"]
    assert (first["rank"], first["start"], first["signal"]) == (0, 0, "overlap")
    assert first["saved_ms"] == pytest.approx(1.2)
    assert second["rank"] == 0 and second["start"] == 1600 and second["signal"] == "slower"
    assert all(x["rank"] == 1 and x["signal"] == "faster" for x in rest)


@pytest.mark.parametrize("sides", [0, 1, 3])
def test_comparison_requires_both_stages(gdp_logs, expect_error, sides):
    cfg, parallel, serial, manifest = gdp_logs
    with expect_error(ValueError, "Expected both 4x4 stages"):
        scan_sweep(cfg, (parallel + parallel)[:sides], serial, records=manifest)


def test_parallel_gdp_scan_requires_matching_outputs_states_and_timing(gdp_logs, expect_error):
    cfg, parallel, serial, manifest = gdp_logs

    def run():
        return scan_sweep(cfg, parallel, serial, records=manifest)

    result = run()
    assert len(result["matched"]) == 80 and len(result["by_stage"]) == 4
    for stage in result["by_stage"]:
        assert stage["serial_ms"] == 20.0 and stage["parallel_ms"] == pytest.approx(18.8)
        assert stage["trace_passes"] == 20 and stage["scan_saved_us"] == 70
    assert result["matched"][0]["trace_saved_us"] == pytest.approx(60)
    case = parallel[0][0]
    for field, bad, err in (
        ("output_sha256", "c" * 64, "Mismatched output"),
        ("gdp_state_sha256", "c" * 64, "Mismatched gdp_state"),
        ("summary_workers", 48, "Wrong GDP"),
        ("parallel_summary_paths", False, "Wrong GDP"),
        ("prepare_l1_mask", 0, "Mismatched prepare"),
        ("prepare_dram_bytes", 0, "spilled bytes"),
        ("prepare_in_dram", False, "spilled bytes"),
        ("terms_in_dram", True, "Mismatched terms"),
        ("device_us", [909] * 7, "device profile"),
        ("source", "incorrect", "activation mismatch"),
    ):
        saved = case[field]
        case[field] = bad
        with expect_error(ValueError, err):
            run()
        case[field] = saved
    parallel[1].pop()
    with expect_error(ValueError, "Missing 1 GDP"):
        run()


@pytest.fixture
def dsa_packets(schedule):
    cfg, *stages = schedule
    records = {}
    full = ([], [])
    for rank, rows in enumerate(stages):
        for row in rows:
            if row["block"] != "dsa":
                continue
            records[f'0-L{row["layer"]}'] = row["source"]
            dispatch = row["start"] >= 512000
            selection = (
                dict(topk=100, plan=120, dispatch=180, query_layout=100)
                if dispatch
                else dict(select_gather=400, query_layout=100)
            )
            counts = {}
            if dispatch:
                counts.update(dispatch=dict(page_stride=704, row_bytes=704, rows_per_packet=10, payload_bytes=7232))
            full[rank].append(
                dict(
                    row,
                    vk_packets=False,
                    kv_transfer="dispatch" if dispatch else "overlap",
                    kv_rows=counts,
                    scratch_rows=327680,
                    projection_plans=[{"dtype": "BF16"}],
                    topk_sha256=f'{row["start"]+row["layer"]:064x}',
                    output_sha256="a" * 64,
                    selection_us=selection,
                    programs_us=dict(selection=500, output=500),
                    device_us=[1000] * 7,
                )
            )
    short = deepcopy(full)
    for stage in short:
        stage.reverse()
        for row in stage:
            row.update(vk_packets=True)
            if row["kv_transfer"] == "dispatch":
                row["kv_rows"]["dispatch"].update(row_bytes=576, rows_per_packet=12)
                row["selection_us"]["dispatch"] -= 25
                row["programs_us"]["selection"] -= 25
                row.update(device_us=[975] * 7, replay_ms=[0.99] * 15, trace_median_ms=0.99)
    return cfg, short, full, records


@pytest.fixture
def qkv_pair_rows(dsa_packets):
    cfg, pairs, _, records = dsa_packets
    for stage in pairs:
        for row in stage:
            row.update(
                gather_qkv=False,
                main_kv_us=dict(qkv=310, kv_gather=0, kv_write=10),
                projection_plans=[dict(m=640, k=1408, n=8704, scatter_dim=-2, fidelity="HiFi4")],
            )
            row["programs_us"].update(projection=320, output=180)
            base = deepcopy(row)
            row.update(
                scatter_control=base,
                gather_qkv=True,
                projection_plans=[],
                scatter_pcc=0.9999,
                scatter_nrmse=0.01,
                output_sha256="b" * 64,
                trace_median_ms=base["trace_median_ms"] - 0.05,
                replay_ms=[t - 0.05 for t in base["replay_ms"]],
                device_us=[t - 80 for t in base["device_us"]],
                main_kv_us=dict(qkv=200, query_exchange=23, kv_exchange=7, kv_gather=0, kv_write=10),
            )
            row["programs_us"]["projection"] = 240
    return cfg, pairs, records


def test_gathered_qkv_uses_matched_replays(qkv_pair_rows):
    cfg, stages, records = qkv_pair_rows
    summary = qkv_sweep(cfg, stages, records=records)
    signal = summary["replay_comparison"]
    assert signal["faster_groups"] == signal["affected_groups"] == 8
    assert signal["timing_passes"] == 48 and signal["original_passes"] == 12
    assert len(summary["pairs"]) == 48 and len(summary["prefixes"]) == 4
    for row in summary["prefixes"]:
        assert row["median_projection_saved_us"] == 80
        assert row["median_trace_saved_us"] == pytest.approx(50)
        assert row["faster_traces"] == row["trace_passes"] == row["pairs"] == 12


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda r: r.update(scatter_control=None), "Missing DSA scatter"),
        (lambda r: r.update(scatter_nrmse=0.12), "QKV parity"),
        (lambda r: r["scatter_control"].update(topk_sha256="e" * 64), "QKV topk_sha256"),
        (lambda r: r["scatter_control"].update(source="different"), "QKV source"),
        (lambda r: r["scatter_control"].update(device_us=[900] * 7), "device profile"),
        (lambda r: r["scatter_control"].update(projection_plans=[]), "QKV projection plans"),
        (lambda r: r["main_kv_us"].update(query_exchange=0), "QKV projection profile"),
    ],
)
def test_reject_unmatched_qkv(qkv_pair_rows, change, error, expect_error):
    cfg, stages, records = qkv_pair_rows
    change(stages[1][-1])
    with expect_error(ValueError, error):
        qkv_sweep(cfg, stages, records=records)


def test_dsa_packet_overlap_is_a_negative_control(dsa_packets):
    cfg, short, full, records = dsa_packets
    for row in short[0]:
        if row["start"] == 0:
            row.update(trace_median_ms=0.95, replay_ms=[0.95] * 15)
    summary = dispatch_sweep(cfg, short, full, records=records)["replay_comparison"]
    assert len(summary["by_stage"]) == 8 and summary["affected_groups"] == summary["faster_groups"] == 4
    assert summary["control_shifts"] == 1 and summary["original_passes"] == 12
    assert all(x["affected"] == (x["start"] >= 512000) for x in summary["by_stage"])


def test_compare_dsa_packets(dsa_packets):
    cfg, short, full, records = dsa_packets
    row = dispatch_sweep(cfg, short, full, records=records)
    assert len(row["pairs"]) == 48 and row["first_chunk_passes"] == 12
    assert [x["pairs"] for x in row["prefixes"]] == [12] * 4
    assert [x["faster_traces"] for x in row["prefixes"]] == [0, 0, 12, 12]
    assert [x["median_trace_saved_us"] for x in row["prefixes"]] == [0, 0, 10, 10]
    assert [x["median_dispatch_saved_us"] for x in row["prefixes"]] == [None, None, 25, 25]
    short[0][0].update(trace_median_ms=7.5, replay_ms=[7.5] * 15)
    row = dispatch_sweep(cfg, short, full, records=records)
    assert row["prefixes"][-1]["trace_passes"] == row["prefixes"][-1]["faster_traces"] == 11


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda x: x.update(topk_sha256="c" * 64), "Mismatched topk"),
        (lambda x: x.update(output_sha256="b" * 64), "Mismatched output"),
        (lambda x: x.pop("output_sha256"), "Missing output"),
        (lambda x: x.update(vk_packets=False), "packet control"),
        (lambda x: x.update(gather_qkv=True), "Mismatched DSA QKV"),
        (lambda x: x.update(scratch_rows=10), "scratch_rows"),
        (lambda x: x.update(projection_plans=[]), "projection_plans"),
        (lambda x: x.update(kv_transfer="overlap"), "transport"),
        (lambda x: x["kv_rows"]["dispatch"].update(page_stride=576), "geometry"),
        (lambda x: x["kv_rows"]["dispatch"].update(row_bytes=704), "geometry"),
        (lambda x: x["kv_rows"]["dispatch"].update(rows_per_packet=10), "geometry"),
        (lambda x: x.update(fabric_payload_bytes=6208), "packet control"),
        (lambda x: x["selection_us"].update(dispatch=200), "device profile"),
        (lambda x: x.update(device_us=[0] * 7), "device profile"),
        (lambda x: x.update(trace_median_ms=7), "trace median"),
        (lambda x: x.update(replay_ms=[1.0] * 14), "finite samples"),
        (lambda x: x.update(source="different"), "activation mismatch"),
    ],
)
def test_reject_invalid_dsa_pairs(dsa_packets, change, error, expect_error):
    cfg, short, full, records = dsa_packets
    change(short[0][0])
    with expect_error(ValueError, error):
        dispatch_sweep(cfg, short, full, records=records)


def test_reject_wrong_dsa_coverage(dsa_packets, expect_error):
    cfg, short, full, records = dsa_packets
    first = full[0].pop(0)
    with expect_error(ValueError, "Missing 1 DSA"):
        dispatch_sweep(cfg, short, full, records=records)
    full[0].append(first)
    full[1].insert(0, first)
    with expect_error(ValueError, "wrong-stage"):
        dispatch_sweep(cfg, short, full, records=records)
    full[1].pop(0)
    first["kv_rows"]["dispatch"] = {}
    with expect_error(ValueError, "gather"):
        dispatch_sweep(cfg, short, full, records=records)


def test_uniform_compact_correction_uses_checkpoint_only_and_charges_real_bytes(schedule, expect_error):
    cfg, top, bottom = schedule
    rows = [r for r in top + bottom if r["block"] == "moe"]
    for r in rows:
        r.update(
            down_ksplit=8,
            down_workers=48,
            active=512,
            max_active=32,
            max_load=1600,
            tiles=1024,
            assignments_per_chip=[1600] * 16,
            tiles_per_chip=[64] * 16,
            active_per_chip=[32] * 16,
            routed_weight_format="bfloat4_b",
            remapped_slots=True,
            routed_conversion="half-w1-v1",
            routed_sha256=f"{r['layer']:064x}",
            up_residual_experts=32,
            up_residual_k_blocks=3,
            extra_weight_bytes_per_chip=32 * 3096576,
            corrected_experts=[list(range(i * 32, (i + 1) * 32)) for i in range(16)],
            corrected_active_per_chip=[32] * 16,
            corrected_tiles_per_chip=[64] * 16,
        )
    result = report(cfg, top, bottom)
    assert result["routed_conversion"] == "half-w1-v1"
    assert result["owner_roofline"]["extra_resident_bytes_per_chip"] == 1701 * 1024**2
    for key, bad, reason in (
        ("up_residual_k_blocks", 6, "Half W1"),
        ("up_residual_experts", 31, "Half W1"),
        ("extra_weight_bytes_per_chip", 32 * 6193152, "corrected W1 owner geometry"),
        ("calibration_sha256", "a" * 64, "without calibration"),
    ):
        before = dict(rows[0])
        rows[0][key] = bad
        with expect_error(ValueError, reason):
            report(cfg, top, bottom)
        rows[0].clear()
        rows[0].update(before)

    for recipe, up, down in (("half-both", 3, 7), ("wide-both", 5, 12), ("full-both", 6, 14)):
        extra = 32 * (6193152 // 6 * up + 6193152 // 14 * down)
        for row in rows:
            row.update(
                routed_conversion=recipe + "-v1",
                up_residual_k_blocks=up,
                down_residual_k_blocks=down,
                extra_weight_bytes_per_chip=extra,
            )
        result = report(cfg, top, bottom)
        assert result["owner_roofline"]["extra_resident_bytes_per_chip"] == 18 * extra
        rows[0]["down_residual_k_blocks"] -= 1
        with expect_error(ValueError, "Both projections"):
            report(cfg, top, bottom)
        rows[0]["down_residual_k_blocks"] = down


def test_corrected_w1_charges_selected_owners_only(schedule, expect_error):
    cfg, top, bottom = schedule
    rows = [r for r in top + bottom if r["block"] == "moe"]
    for r in rows:
        r["calibration_sha256"] = "c" * 64
    trial = rows[0]
    trial.update(
        down_ksplit=8,
        down_workers=48,
        active=512,
        max_active=32,
        max_load=1600,
        tiles=1024,
        assignments_per_chip=[1600] * 16,
        tiles_per_chip=[64] * 16,
        active_per_chip=[32] * 16,
        routed_weight_format="bfloat4_b",
        remapped_slots=True,
        up_residual_experts=8,
        extra_weight_bytes_per_chip=8 * 6193152,
        corrected_experts=[list(range(i * 32, i * 32 + 8)) for i in range(16)],
        corrected_active_per_chip=[8] * 16,
        corrected_tiles_per_chip=[30] + [8] * 15,
    )
    result = report(cfg, top, bottom)
    assert result["up_residual_experts"] == {trial["layer"]: 8}
    work = next(r for r in result["owner_roofline"]["stages"][0]["layers"] if r["layer"] == trial["layer"])
    assert work["up_residual"]["peak_up_tiles"] == 94
    assert work["weight_ms"] == pytest.approx(0.870912)
    assert work["compute_ms"] == pytest.approx(2 * 1536 * 7168 * 94 * 32 / (148.5 * 4 * 56 / 120 * 1e9))
    trial["corrected_tiles_per_chip"][0] = 41
    with expect_error(ValueError, "padded W1"):
        report(cfg, top, bottom)
    trial["corrected_tiles_per_chip"][0] = 30
    trial["corrected_experts"][0][0] = 1
    with expect_error(ValueError, "W1 placement"):
        report(cfg, top, bottom)
    trial["corrected_experts"][0][0] = 0
    del trial["up_residual_experts"]
    with expect_error(ValueError, "W1 placement"):
        report(cfg, top, bottom)


def test_isolated_weight_bandwidth_uses_the_saved_map(schedule, expect_error):
    cfg, top, bottom = schedule
    rows = [x for x in top + bottom if x["block"] == "moe"]
    for r in rows:
        r.update(
            down_ksplit=8,
            down_workers=48,
            active=511,
            max_load=1600,
            assignments_per_chip=[1600] * 16,
            tiles_per_chip=[64] * 16,
            active_per_chip=[32] * 15 + [31],
            owner_profile=dict(
                chips=list(reversed(range(16))),
                replays=[dict(by_owner_ns=dict(routed_experts_combine=[1100000] * 15 + [2050000])) for _ in range(5)],
            ),
        )
    out = report(cfg, top, bottom)
    for s in out["owner_roofline"]["stages"]:
        for l in s["layers"]:
            rate = l["peak_weight_rate"]
            assert rate["chips"] == list(range(15, 0, -1))
            assert rate["kernel_us"] == [1100] * 2
            assert rate["useful_gbs"] == pytest.approx([396361.728 / 1100] * 2)
    profile = rows[0]["owner_profile"]
    profile["replays"][2]["by_owner_ns"]["routed_experts_combine"][-1] = 1900000
    with expect_error(ValueError, "combine gate"):
        report(cfg, top, bottom)
    del rows[0]["owner_profile"]
    with expect_error(ValueError, "Missing isolated owner"):
        report(cfg, top, bottom)


@pytest.fixture
def profiled_moe(schedule):
    cfg, top, bottom = schedule
    rows = [r for r in top + bottom if r["block"] == "moe"]
    for r in rows:
        r.update(
            down_ksplit=8,
            down_workers=48,
            active=512,
            max_load=2000,
            assignments_per_chip=[2000, 1200] + [1600] * 14,
            tiles_per_chip=[80, 48] + [64] * 14,
            active_per_chip=[32] * 16,
            owner_profile=dict(
                chips=list(reversed(range(16))),
                replays=[
                    dict(
                        by_owner_ns=dict(
                            routed_experts_combine=[2050000] * 16,
                            moe_head=[350000] + [290000] * 15,
                            sparse_dispatch_2d=[70000, 110000] + [72000] * 14,
                        ),
                        head_dispatch_ns=[421000, 401000] + [363000] * 14,
                    )
                    for _ in range(5)
                ],
            ),
        )
    return cfg, top, bottom, rows


def test_tail_spread_includes_local_gaps_on_each_tp_row(profiled_moe, expect_error):
    cfg, top, bottom, rows = profiled_moe
    for row in rows:
        for replay in row["owner_profile"]["replays"]:
            replay["expert_gaps_ns"] = [[1200, 800] for _ in range(16)]
            replay["by_owner_ns"]["moe_tail"] = [72000, 80000, 120000] + [89000] * 13
    # Different clocks on each chip. The third chip has the slowest tail
    # but the first chip has the longest full window on three replays.
    for replay in rows[0]["owner_profile"]["replays"][:2]:
        replay["expert_gaps_ns"][2][1] += 20000
    work = report(cfg, top, bottom)["owner_roofline"]["stages"][0]["layers"][0]
    window = work["moe_window"]
    assert window["different_chips"] == 3
    assert window["span_us"] == 2545 and window["critical_tail_us"] == 72
    assert window["peak_entry_spread_us"] == 58 and window["peak_exit_spread_us"] == 41
    assert window["independent_excess_us"] == 48
    assert window["cases"][0]["critical_chip"] == 13
    assert window["cases"][0]["critical_gap_us"] == 22
    assert window["cases"][2]["critical_chip"] == 15
    assert window["cases"][2]["max_tail_chip"] == 13
    assert window["cases"][2]["entry_spread_us"] == [58, 0, 0, 0]

    replay = rows[-1]["owner_profile"]["replays"][1]
    replay["by_owner_ns"]["moe_tail"][2] -= 1
    with expect_error(ValueError, "moe_tail gate"):
        report(cfg, top, bottom)
    replay["by_owner_ns"]["moe_tail"][2] += 1
    for malformed in (None, [0], [1, -1], [False, 10], [0, 1000.5]):
        replay["expert_gaps_ns"][7] = malformed
        with expect_error(ValueError, "expert gaps"):
            report(cfg, top, bottom)
    del replay["expert_gaps_ns"]
    with expect_error(ValueError, "expert gaps"):
        report(cfg, top, bottom)


def test_moe_window_reselects_the_longest_owner_after_each_change(profiled_moe):
    cfg, top, bottom, rows = profiled_moe
    for row in rows:
        for replay in row["owner_profile"]["replays"]:
            replay["expert_gaps_ns"] = [[0, 0] for _ in range(16)]
            replay["by_owner_ns"]["moe_tail"] = [120000] * 16
    row = rows[0]
    for index, replay in enumerate(row["owner_profile"]["replays"]):
        row["op_samples_ns"]["sparse_dispatch_2d"][index] = 140000
        row["op_samples_ns"]["moe_tail"][index] = 140000
        replay["by_owner_ns"]["sparse_dispatch_2d"][1] = 140000
        replay["by_owner_ns"]["moe_tail"][1] = 140000
        replay["head_dispatch_ns"][1] = 431000 if index < 3 else 501000
    row["op_us"].update(sparse_dispatch_2d=140, moe_tail=140)
    window = report(cfg, top, bottom)["owner_roofline"]["stages"][0]["layers"][0]["moe_window"]
    # The first chip still needs 2591 us, even with 50 us removed on the second chip.
    assert window["span_us"] == 2621
    assert window["fixed_duration_savings_us"] == {
        "dispatch_at_gate": 30,
        "tail_at_gate": 20,
        "both_at_gate": 30,
        "combine_10pct_shorter": 205,
    }
    assert [s["both_at_gate_us"] for s in window["cases"]] == [2591, 2591, 2591, 2641, 2641]


def test_adjacent_head_and_dispatch_use_local_time(profiled_moe, expect_error):
    cfg, top, bottom, rows = profiled_moe
    report_row = report(cfg, top, bottom)["owner_roofline"]["stages"][0]["layers"][0]
    assert "moe_window" not in report_row
    pair = report_row["head_dispatch"]
    assert pair["span_us"] == 421 and pair["independent_minus_span_us"] == 39
    assert pair["dispatch_at_gate_saved_us"] == 0
    assert pair["different_chips"] == 5 and pair["peak_load_at_longest_head"] == 5
    for case in pair["cases"]:
        assert case["head_chip"] == case["critical_chip"] == 15 and case["dispatch_chip"] == 14
        assert case["dispatch_after_longest_head_us"] == 70
    # The second chip misses by 30 µs. Only 10 µs is visible on the pair
    # because the first chip still takes 421 µs. A minority of slow
    # replays must not move the median, even with a different critical chip.
    row = rows[0]
    for i, replay in enumerate(row["owner_profile"]["replays"]):
        row["op_samples_ns"]["sparse_dispatch_2d"][i] = 140000
        replay["by_owner_ns"]["sparse_dispatch_2d"][1] = 140000
        replay["head_dispatch_ns"][1] = 431000 if i < 3 else 501000
    row["op_us"]["sparse_dispatch_2d"] = 140
    clipped = report(cfg, top, bottom)["owner_roofline"]["stages"][0]["layers"][0]["head_dispatch"]
    assert clipped["span_us"] == 431
    assert clipped["dispatch_at_gate_span_us"] == 421
    assert clipped["dispatch_at_gate_saved_us"] == 10
    assert [c["dispatch_at_gate_span_us"] for c in clipped["cases"]] == [421, 421, 421, 471, 471]
    entry = rows[-1]["owner_profile"]["replays"][3]
    entry["by_owner_ns"]["moe_head"][0] += 20
    with expect_error(ValueError, "moe_head gate"):
        report(cfg, top, bottom)
    entry["by_owner_ns"]["moe_head"][0] -= 20
    entry["head_dispatch_ns"][3] = 360000
    with expect_error(ValueError, "shorter than"):
        report(cfg, top, bottom)
    del entry["head_dispatch_ns"]
    with expect_error(ValueError, "Missing or malformed"):
        report(cfg, top, bottom)


def test_active_dram_counts_each_read_once_without_rounding_individual_owners():
    weights = 24_772_608

    def item(n, busiest):
        return dict(active=n, peak=busiest, weight_ms=weights * busiest / 512e6)

    stages = [dict(rank=0, layers=[item(257, 32), item(273, 19)]), dict(rank=1, layers=[item(462, 31)])]
    work = {"routed": (1, 999_999_999_999), "dsa": (0, 16 * 512_000_000), "other": (0, 32)}
    result = _active_dram(stages, work, 512)
    stage0, stage1 = result["stages"]
    assert stage0["routed_bytes"] == (257 + 273) * weights
    assert stage1["routed_bytes"] == 462 * weights
    assert stage0["non_routed_bytes"] == stage1["non_routed_bytes"] == 16 * 512_000_000 + 32
    assert 0 < stage1["routed_fraction"] < stage0["routed_fraction"] < 1
    assert result["sustained_ceiling"] == pytest.approx(2560000 / stage0["stage_ms"])


def test_best_placement_keeps_whole_experts_and_whole_tiles():
    # Peak counts and total counts need independent rounding. Eighteen experts
    # on the current busiest chip can fall no lower than seventeen.
    first = dict(
        active=257,
        peak=18,
        tiles=1024,
        peak_tiles=96,
        split_floor_us=dict(dram=1800, w1=1200, w2=1100),
    )
    second = dict(
        active=400,
        peak=32,
        tiles=1025,
        peak_tiles=100,
        split_floor_us=dict(dram=1200, w1=1600, w2=2000),
        up_residual=dict(per_chip=32),
    )
    assert _balanced_routed_ms([first, second]) == pytest.approx((1700 + 1300) / 1000)
    assert _balanced_routed_ms([dict(second, up_residual={"per_chip": 16})]) is None
    assert _balanced_routed_ms([{"active": 512}]) is None
