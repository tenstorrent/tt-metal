# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full-stage timing arithmetic and evidence completeness checks."""

import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import (
    compare_programs,
    dsa_row_counts,
    indexer_score_cost,
    operation_costs,
    schedule_comparison,
    schedule_estimate,
    summary_storage,
)
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stage_profile import (
    MOE,
    WIDE,
    adjacent_spreads,
    bf16_profile,
    block_replays,
    call_ranges,
    isolated_profile,
    moe_sensitivity,
    routed_payload,
    routing_work,
    selected_calls,
    stage_sample,
    write_calls,
)


def test_dispatch_counts_compact_rows_by_destination_and_owner():
    # Every query repeats the same 2048 keys. Destinations 0..14 want 12
    # full owner stripes and 128 rows of owner 12. The last chip requests a
    # current row on owner 15 in place of the very first historical key.
    ids = np.broadcast_to(np.arange(2048, dtype=np.int32), (16, 160, 2048)).copy()
    ids[15, :, 0] = 2560 + 15 * 160
    work = dsa_row_counts(ids, 2560)
    assert work["historical"] == [2048] * 15 + [2047]
    assert work["current"] == [0] * 15 + [1]
    assert work["global_distinct"] == 2049
    assert work["owner_rows"][:15] == [[160] * 12 + [128, 0, 0, 0]] * 15
    assert work["owner_rows"][15] == [159] + [160] * 11 + [128, 0, 0, 1]


def test_first_chunk_topk_excludes_causal_padding():
    keys = np.arange(2048, dtype=np.int32)
    ids = np.where(keys <= np.arange(2560)[:, None], keys, -1).reshape(16, 160, 2048)
    work = dsa_row_counts(ids, 0)
    assert work["historical"] == [0] * 16
    assert work["current"] == [min(160 * (j + 1), 2048) for j in range(16)]
    assert work["global_distinct"] == 2048


def test_dispatch_rejects_malformed_topk(expect_error):
    ids = np.broadcast_to(np.arange(2048, dtype=np.int32), (16, 160, 2048)).copy()
    with expect_error(ValueError, "16 chips"):
        dsa_row_counts(ids[0], 2560)
    with expect_error(ValueError, "aligned F1"):
        dsa_row_counts(ids, 2559)
    for first, error in [(2561, "noncausal"), (-2, "Invalid"), (-1, "Incomplete"), (1, "Repeated")]:
        ids[0, 0, 0] = first
        with expect_error(ValueError, error):
            dsa_row_counts(ids, 2560)


@pytest.fixture
def profile():
    return _stage_fixture()


def _stage_fixture(*, shared_shortcut=False, gather_qkv=False, direct_prep=False):
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    spans = [[0, 2560], [2560, 5120]]
    ir = []
    read = [WIDE, "/layernorm/"]
    rs = "matmul_reduce_scatter_prefill/"
    kv = "update_padded_kv_cache/"
    indexer = [
        rs,
        "all_gather/",
        "/layernorm/",
        kv,
        "dit_layernorm_fused_compute",
        rs,
        "nlp_create_qkv_heads",
        rs,
        "slice/",
    ]
    project = (
        ["all_gather_minimal_matmul_async/", "all_to_all_async_generic/", "all_to_all_async_generic/"]
        if gather_qkv
        else [rs]
    )
    dsa = [
        *indexer,
        "indexer_score/",
        *project,
        kv,
        "topk_large_indices/",
        "high_bw_all_gather/",
        "nlp_create_qkv_heads",
        "data_movement/untilize/",
        "sparse_sdpa",
        "all_to_all_async_generic/",
        "nlp_concat_heads/",
        rs,
    ]
    gdp = [
        "gather_matmul",
        "qkv_causal_conv1d_silu/",
        "decay",
        *([] if direct_prep else ["/tt/kernels/gdp/"]),
        "prepare_chunk_recurrence/",
        "recurrent_chunk_scan/",
        "relay_chunk_scan/",
        "sigmoid_gated_rms_norm/",
        rs,
    ]
    for i in range(26):
        sparse = cfg["layer_types"][i] == "deepseek_sparse_attention"
        ffn = cfg["ffn_layer_types"][i]
        pair = shared_shortcut and ffn == "moe"
        leading = [WIDE, "dit_rmsnorm_fused_compute", "dit_rmsnorm_fused_compute"] if pair else read
        ir.extend([*leading, *(dsa if sparse else gdp), WIDE])
        if ffn == "dense":
            ir.extend([*read, "gather_matmul", "tanh", "square", rs, WIDE])
        elif ffn == "moe":
            ir.extend([*read, *([] if pair else read), "gather", *MOE, WIDE])
    sources = list(dict.fromkeys(ir))
    records = []
    for c in range(16):
        # Use disjoint time origins to catch cross-chip timestamp subtraction.
        for j, s in enumerate(ir * 2):
            start = (c * 100000 + (j + 1) * (2 if c == 15 else 1)) * 1000
            records.append((c, j, start, start + 500, 1.0, sources.index(s)))
    raw = dict(rank=0, spans=spans, dropped=0, kernels=[[s] for s in sources], records=records[::-1])
    return raw, cfg, spans


@pytest.mark.parametrize("share", [False, True])
def test_profile_keeps_contiguous_cross_block_times_on_one_chip(share):
    raw, cfg, spans = _stage_fixture(shared_shortcut=share)
    stages = stage_sample(raw, cfg, 0, spans, shared_shortcut_read=share)
    for stage in stages:
        entries = adjacent_spreads([[stage["adjacent"]]])
        assert len([x for x in entries if x["path"] == "moe_gdp"]) == 17
        assert len([x for x in entries if x["path"] == "dsa_moe"]) == 6
        for case in entries:
            assert case["rank"] == case["replay"] == 0
            layer = case["layer"]
            if case["path"] == "dsa_moe":
                # Write, FFN read and norm, optional shortcut read and norm, input gather.
                expected = (20, 4 if share else 6, 2)
            else:
                # FFN write, next attention read and norm(s), then projection.
                extra = int(share and cfg["ffn_layer_types"][layer + 1] == "moe")
                expected = (5, 4 + extra, 1)
            assert case["chip_us"][0] == pytest.approx(expected)
            assert case["chip_us"][15] == pytest.approx(tuple(2 * t for t in expected))
            assert case["together_range_us"] == pytest.approx(sum(expected))
            assert case["independent_excess_us"] == pytest.approx(0)


def test_adjacent_spans_keep_the_same_chip_through_the_wait(expect_error):
    # The early chip waits 90 µs longer. Adding independent maxima invents
    # 90 µs on the combined interval.
    chips = {chip: (1000, 100, 50) for chip in range(16)}
    chips[1] = (900, 100, 140)
    samples = [[[dict(path="moe_gdp", layer=3, chip_us=chips)]]]
    (item,) = adjacent_spreads(samples)
    assert item["first_range_us"] == item["before_range_us"] == 100
    assert item["next_range_us"] == item["independent_excess_us"] == 90
    assert item["together_range_us"] == 10
    for bad in ((0, 1, 3), (2, 3), (1, 2, float("nan"))):
        chips[1] = bad
        with expect_error(ValueError, "local intervals"):
            adjacent_spreads(samples)
    del chips[1]
    with expect_error(ValueError, "local intervals"):
        adjacent_spreads(samples)


def test_shared_shortcut_timings_preserve_independent_norms(profile, expect_error):
    raw, cfg, spans = _stage_fixture(shared_shortcut=True)
    before = stage_sample(profile[0], cfg, 0, spans)
    after = stage_sample(raw, cfg, 0, spans, shared_shortcut_read=True)
    for a, b in zip(before, after, strict=True):
        assert len(b["residual_calls"]["read"]) == 64
        assert b["read_parts"] == pytest.approx(dict(mix=0.092, norm=0.128))
        assert a["ms"] - b["ms"] == pytest.approx(18 * 0.002)
        for kind in ("gdp", "dsa", "ffn", "moe", "write"):
            assert a["parts"][kind] == pytest.approx(b["parts"][kind])
    with expect_error(ValueError, "wide programs"):
        stage_sample(raw, cfg, 0, spans)
    raw["kernels"][raw["kernels"].index(["dit_rmsnorm_fused_compute"])] = ["/layernorm/"]
    with expect_error(ValueError, "shortcut RMSNorm"):
        stage_sample(raw, cfg, 0, spans, shared_shortcut_read=True)


@pytest.mark.parametrize("direct", [False, True])
def test_stage_gdp_matches_recorded_preparation(direct, expect_error):
    raw, cfg, spans = _stage_fixture(shared_shortcut=True, direct_prep=direct)
    stages = stage_sample(raw, cfg, 0, spans, shared_shortcut_read=True, gdp_direct_prep=direct)
    for stage in stages:
        gdp = [call for call in stage["calls"] if call["block"] == "gdp"]
        assert len(gdp) == 20
        for call in gdp:
            assert ("pack" in call["parts_ms"]) != direct
            assert sum(call["parts_ms"].values()) == pytest.approx(call["ms"])
    with expect_error(ValueError, "Unexpected GDP pack count"):
        stage_sample(raw, cfg, 0, spans, shared_shortcut_read=True, gdp_direct_prep=not direct)


@pytest.mark.parametrize("block", ["ffn", "dsa", "gdp"])
def test_isolated_programs_split_the_exact_median_sample(profile, block, expect_error):
    raw, cfg, spans = profile
    sample = stage_sample(raw, cfg, 0, spans)[0]
    # The synthetic stage has uniform 2 us spacings on chip 15. Extract
    # just the first call using the independent wide residual boundaries.
    records = sorted(r for r in raw["records"] if r[0] == 15)
    names = [raw["kernels"][r[-1]][0] for r in records]
    if block == "dsa":
        first = names.index("indexer_score/") - 9
    else:
        first = names.index("tanh") - 1 if block == "ffn" else names.index("gather_matmul")
    stop = names.index(WIDE, first)
    selected = [(2000, [p]) for p in names[first:stop]]
    total = len(selected) * 2
    samples = [total + t for t in (-1, 3, 1, -2, 2, 0, -3)]
    split = isolated_profile(block, selected, samples)
    result = split["programs_us"]
    if block == "dsa":
        assert split["selection_us"] == dict(select_gather=4, query_layout=4)
        assert split["indexer_us"]["key_gather"] == 2
        assert sum(split["indexer_us"].values()) == result["index"]
        assert split["heads_us"] == dict(exchange=2, concat=2)
        assert sum(split["heads_us"].values()) == result["heads"]
        for index, msg in ((1, "indexer stem"), (4, "Expected query_norm"), (-2, "concat_heads")):
            malformed = selected.copy()
            malformed[index] = (2000, ["other"])
            with expect_error(ValueError, msg):
                isolated_profile(block, malformed, samples)
    else:
        assert "selection_us" not in split
    if block == "gdp":
        direct = [program for program in selected if program[1] != ["/tt/kernels/gdp/"]]
        shorter = [t - 2 for t in samples]
        trial = isolated_profile(block, direct, shorter, gdp_direct_prep=True)
        assert trial["programs_us"] == {k: v for k, v in result.items() if k != "pack"}
        with expect_error(ValueError, "GDP pack count"):
            isolated_profile(block, direct, shorter)
        with expect_error(ValueError, "GDP pack count"):
            isolated_profile(block, selected, samples, gdp_direct_prep=True)
    parts = next(c["parts_ms"] for c in sample["calls"] if c["block"] == block)
    assert result == pytest.approx({k: ms * 1000 for k, ms in parts.items()})
    with expect_error(ValueError, "seven positive"):
        isolated_profile(block, selected, samples[1:])
    with expect_error(ValueError, "median device sample"):
        isolated_profile(block, selected[1:], samples)
    with expect_error(ValueError, "positive-duration"):
        isolated_profile(block, [(0, ["bad"]), *selected], samples)
    with expect_error(ValueError, "after isolated output"):
        isolated_profile(block, [*selected, (1000, ["extra"])], [t + 1 for t in samples])


@pytest.mark.parametrize(
    "transfer,expected",
    [
        (["high_bw_all_gather/"], dict(select_gather=1)),
        (["topk_large_indices/", "high_bw_all_gather/"], dict(select_gather=3)),
        (
            ["topk_large_indices/", "sparse_kv_dispatch/plan/", "sparse_kv_dispatch/dispatch/"],
            dict(topk=1, plan=2, dispatch=3),
        ),
        (["topk_large_indices/", "sparse_kv_dispatch/dispatch/"], None),
        (["topk_large_indices/", "sparse_kv_dispatch/dispatch/", "sparse_kv_dispatch/plan/"], None),
        (["other", "high_bw_all_gather/"], None),
    ],
)
def test_selection_keeps_the_overlapped_gather_together(transfer, expected, expect_error):
    mrs = "matmul_reduce_scatter_prefill/"
    programs = [
        mrs,
        "/layernorm/",
        "update_padded_kv_cache/",
        "dit_layernorm_fused_compute",
        mrs,
        "nlp_create_qkv_heads",
        mrs,
        "slice/",
        "indexer_score/",
        mrs,
        "update_padded_kv_cache/",
        *transfer,
        "nlp_create_qkv_heads",
        "data_movement/untilize/",
        "sparse_sdpa",
        "all_to_all_async_generic/",
        "nlp_concat_heads/",
        mrs,
    ]
    records = [(1000 * max(1, j - 10), [p]) for j, p in enumerate(programs)]
    samples = [sum(t for t, _ in records) / 1000] * 7
    if expected is None:
        with expect_error(ValueError, "Unexpected DSA selection"):
            isolated_profile("dsa", records, samples)
        return
    report = isolated_profile("dsa", records, samples)
    assert report["selection_us"] == {**expected, "query_layout": 2 * len(transfer) + 3}
    assert sum(report["selection_us"].values()) == report["programs_us"]["selection"]
    assert "key_gather" not in report["indexer_us"]
    assert sum(report["indexer_us"].values()) == report["programs_us"]["index"]
    records[-5] = (records[-5][0], ["other"])
    with expect_error(ValueError, "query heads and untilize"):
        isolated_profile("dsa", records, samples)


def test_profiler_uses_one_chip_per_stage(profile):
    raw, cfg, spans = profile
    a, b = stage_sample(raw, cfg, 0, spans)
    assert a == b
    assert len(a["layers"]) == 26
    assert a["chip"] == 15 and len(a["calls"]) == 46
    for c in a["calls"]:
        assert sum(c["parts_ms"].values()) == pytest.approx(c["ms"])
        assert c["ms"] == a["layers"][c["layer"]][c["block"]]
    for block in ("gdp", "ffn", "dsa", "moe"):
        samples = [c for c in a["calls"] if c["block"] == block]
        assert sum(c["ms"] for c in samples) == pytest.approx(a["parts"][block])
    assert a["parts"]["gdp"] == pytest.approx(0.360)
    assert a["parts"]["dsa"] == pytest.approx(0.240)
    assert a["heads"] == pytest.approx(dict(exchange=0.012, concat=0.012))
    assert len(a["indexer"]) == 9 and not a["index_key_row_scatter"]
    assert sum(a["indexer"].values()) == pytest.approx(a["breakdown"]["dsa"]["index"])
    for call in a["calls"]:
        if call["block"] == "dsa":
            assert sum(call["indexer_ms"].values()) == pytest.approx(call["parts_ms"]["index"])
            assert call["indexer_ms"]["index_query"] == pytest.approx(0.002)
            assert sum(call["heads_ms"].values()) == pytest.approx(call["parts_ms"]["heads"])
            assert call["selection_ms"] == pytest.approx(dict(select_gather=0.004, query_layout=0.004))
            assert call["main_kv_ms"] == pytest.approx(dict(qkv=0.002, kv_gather=0.0, kv_write=0.002))
        else:
            assert "indexer_ms" not in call
    assert a["parts"]["ffn"] == pytest.approx(0.016)
    assert a["breakdown"]["gdp"]["scan"] == pytest.approx(0.040)
    assert a["breakdown"]["dsa"]["projection"] == pytest.approx(0.024)
    assert a["breakdown"]["dsa"]["selection"] == pytest.approx(0.048)
    assert sum(a["selection"].values()) == pytest.approx(a["breakdown"]["dsa"]["selection"])
    assert a["breakdown"]["ffn"]["activation"] == pytest.approx(0.008)
    for block, timing in a["breakdown"].items():
        assert sum(timing.values()) == pytest.approx(a["parts"][block])
    assert a["parts"]["moe"] == pytest.approx(0.180)
    assert a["moe"]["combine"] == pytest.approx(0.036)
    assert a["ms"] == pytest.approx(sum(a["parts"].values()))
    for key, count in (("read", 64), ("write", 46)):
        calls = a["residual_calls"][key]
        assert len(calls) == count
        assert sum(calls) == pytest.approx(a["parts"][key])
    assert a["residual_calls"]["read"] == pytest.approx([0.004] * 64)
    assert a["read_parts"] == pytest.approx(dict(mix=0.128, norm=0.128))


def test_full_row_reader_accounts_for_only_a_tp_gather(profile, expect_error):
    raw, cfg, spans = profile
    # Insert a gather before each of the 64 norms per chunk on the selected
    # chip. Keep the same total time and leave the indexer's norm alone.
    gather = raw["kernels"].index(["all_gather/"])
    norm = raw["kernels"].index(["/layernorm/"])
    wide = raw["kernels"].index([WIDE])
    chip = sorted(r for r in raw["records"] if r[0] == 15)
    extra = [
        (c, i, a - 1000, a - 500, rate, gather)
        for prior, (c, i, a, _, rate, tag) in zip(chip, chip[1:])
        if prior[-1] == wide and tag == norm
    ]
    assert len(extra) == 128
    raw["records"].extend(extra)
    for sample in stage_sample(raw, cfg, 0, spans):
        assert sample["read_parts"] == pytest.approx(dict(mix=0.064, gather=0.064, norm=0.128))
        assert sum(sample["read_parts"].values()) == pytest.approx(sample["parts"]["read"])
    raw["kernels"][gather] = ["unexpected_op"]
    with expect_error(ValueError, "Missing norm"):
        stage_sample(raw, cfg, 0, spans)


def test_selected_calls_use_the_stage_sample_on_a_single_chip(profile, expect_error):
    raw, cfg, spans = profile
    first, second = stage_sample(raw, cfg, 0, spans)
    # Stage durations sort in a different order from the per-chip calls.
    first["chip_ms"][0][0] = 0.010
    second["chip"] = 0
    second["chip_ms"][0] = [c["ms"] for c in second["calls"]]
    samples = block_replays([first, second, first])
    row = dict(
        start=0,
        end=2560,
        device_samples_ms=[[3.0, 2.0, 1.0]],
        total=[2.0],
        layers=[second["layers"]],
        block_replays=[samples],
    )
    calls = list(selected_calls(row, 0))
    assert len(calls) == 46
    assert {(c["chip"], c["replay"]) for c in calls} == {(0, 2)}
    assert calls[0]["same_chip_range_us"] == pytest.approx(abs(10.0 - calls[0]["call_us"]))
    assert all(sum(c["parts_us"].values()) == pytest.approx(c["call_us"]) for c in calls)
    assert "by_layer" not in call_ranges(calls)["moe"]
    output = io.StringIO()
    write_calls(output, calls)
    saved = list(csv.DictReader(io.StringIO(output.getvalue())))
    assert len(saved) == len(calls)
    assert all(r["combine_us"] == "" for r in saved if r["block"] != "moe")
    first_moe = next(c for c in saved if c["block"] == "moe")
    assert float(first_moe["combine_us"]) == pytest.approx(2.0)
    row["total"][0] = 1.0
    with expect_error(ValueError, "median"):
        list(selected_calls(row, 0))
    row["total"][0] = 2.0
    samples[1]["calls"][0]["parts_ms"].clear()
    with expect_error(ValueError, "block sample mismatch"):
        list(selected_calls(row, 0))


def test_cross_chunk_ranges_pair_the_fastest_and_slowest_complete_calls():
    calls = [
        dict(start=i * 2560, block="moe", layer=3, call_us=sum(parts.values()), same_chip_range_us=3.0, parts_us=parts)
        for i, parts in enumerate([dict(head=2, combine=8), dict(head=6, combine=2, tail=1), dict(head=1, combine=12)])
    ]
    s = call_ranges(calls)["moe"]
    assert s["calls"] == 3 and s["median_same_chip_range_us"] == 3
    assert s["median_input_range_us"] == 4
    assert s["by_layer"] == [
        dict(layer=3, low_start=2560, high_start=5120, range_us=4, delta_us=dict(head=-5, combine=10, tail=-1))
    ]


def test_gathered_qkv_profiles_charge_both_exchanges(expect_error):
    raw, cfg, spans = _stage_fixture(gather_qkv=True)
    for sample in stage_sample(raw, cfg, 0, spans):
        assert sample["gather_qkv"]
        parts = sample["main_kv"]
        assert parts == pytest.approx(
            dict(qkv=0.012, query_exchange=0.012, kv_exchange=0.012, kv_gather=0, kv_write=0.012)
        )
        assert sum(parts.values()) == pytest.approx(sample["breakdown"]["dsa"]["projection"])
    ordered = [raw["kernels"][row[-1]][0] for row in sorted(raw["records"]) if row[0] == 15]
    first = ordered.index("indexer_score/") - 9
    selected = [(2000, [p]) for p in ordered[first : ordered.index(WIDE, first)]]
    profile = isolated_profile("dsa", selected, [len(selected) * 2] * 7)
    assert profile["main_kv_us"] == dict(qkv=2, query_exchange=2, kv_exchange=2, kv_gather=0, kv_write=2)
    assert profile["programs_us"]["projection"] == 8
    selected[12] = (2000, ["ccl/all_gather/"])
    with expect_error(ValueError, "Expected kv_exchange"):
        isolated_profile("dsa", selected, [len(selected) * 2] * 7)


def test_gathered_qkv_model():
    def cost(**kwargs):
        return next(
            c
            for c in operation_costs(1.35, gather_qkv=True, **kwargs)
            if (c["block"], c["region"]) == ("dsa", "projection")
        )

    projected = cost()
    assert projected["workers"] == 100 and projected["fidelity"] == "HiFi4"
    assert projected["weight_reads"] == 1 and projected["weight_bytes"] == 176 * 68 * 1088
    assert projected["input_bytes"] == 640 * 1408 * 2
    assert projected["compute_us"] == pytest.approx(2 * 7 * 176 * 64 / 1350)
    assert projected["tp_bytes"] == 640 * 1408 * 3 * 2
    assert projected["exchange_bytes"] == 640 * 2176 * 2
    assert projected["estimate_us"] == pytest.approx(projected["compute_us"] + projected["exchange_us"])
    slow = cost(link_gbs=5)
    assert slow["estimate_us"] == pytest.approx(slow["tp_us"] + slow["exchange_us"])


def test_main_kv_gather_stays_in_the_projection_interval(profile, expect_error):
    raw, cfg, spans = profile
    chip = sorted(r for r in raw["records"] if r[0] == 15)
    kv = raw["kernels"].index(["update_padded_kv_cache/"])
    mrs = raw["kernels"].index(["matmul_reduce_scatter_prefill/"])
    gather = len(raw["kernels"])
    raw["kernels"].append(["ccl/all_gather/"])
    extra = [
        (c, i, a - 1000, a - 500, rate, gather)
        for prior, (c, i, a, _, rate, tag) in zip(chip, chip[1:])
        if prior[-1] == mrs and tag == kv
    ]
    assert len(extra) == 12
    raw["records"].extend(extra)
    for sample in stage_sample(raw, cfg, 0, spans):
        assert sample["main_kv"] == pytest.approx(dict(qkv=0.006, kv_gather=0.006, kv_write=0.012))
        assert sum(sample["main_kv"].values()) == pytest.approx(sample["breakdown"]["dsa"]["projection"])
    raw["kernels"][gather] = ["unexpected"]
    with expect_error(ValueError, "Unexpected KV transfer"):
        stage_sample(raw, cfg, 0, spans)


def test_profiler_detects_index_key_row_scatter(profile, expect_error):
    raw, cfg, spans = profile
    gather = raw["kernels"].index(["all_gather/"])
    removed = [r for r in raw["records"] if r[-1] == gather]
    assert len(removed) == 16 * 6 * len(spans)
    raw["records"] = [r for r in raw["records"] if r[-1] != gather]
    for sample in stage_sample(raw, cfg, 0, spans):
        assert sample["index_key_row_scatter"]
        assert len(sample["indexer"]) == 8 and "key_gather" not in sample["indexer"]
        assert sum(sample["indexer"].values()) == pytest.approx(sample["breakdown"]["dsa"]["index"])
        row = {k: [v] for k, v in sample.items()}
        row.update(mode="pipeline", start=0, end=2560)
        key = next(c for c in compare_programs(row, 0) if c["region"] == "index_key")
        assert key["workers"] == 20 and key["weight_reads"] == 1
        assert key["compute_us"] == pytest.approx(4 * 44 * 32 / 1000)
    raw["records"].append(next(r for r in removed if r[0] == 15))
    with expect_error(ValueError, "Different index-key scatter"):
        stage_sample(raw, cfg, 0, spans)


def test_profiler_refuses_reordered_indexer(profile, expect_error):
    raw, cfg, spans = profile
    raw["kernels"][raw["kernels"].index(["dit_layernorm_fused_compute"])] = ["unrecognized"]
    with expect_error(ValueError, "Expected query_norm"):
        stage_sample(raw, cfg, 0, spans)


@pytest.mark.parametrize("fault", ["dropped", "rank", "spans", "chip", "missing_marker", "missing_dispatch"])
def test_profiler_refuses_partial_data(profile, fault, expect_error):
    raw, cfg, spans = profile
    if fault == "chip":
        raw["records"] = [r for r in raw["records"] if r[0] != 15]
    elif fault in ("missing_marker", "missing_dispatch"):
        term = WIDE if fault == "missing_marker" else MOE[1]
        raw["records"].pop(next(i for i, r in enumerate(raw["records"]) if term in raw["kernels"][r[-1]]))
    else:
        raw[fault] = 1
    with expect_error(ValueError, ".*"):
        stage_sample(raw, cfg, 0, spans)


@pytest.mark.parametrize("program", ["indexer_score/", "recurrent_chunk_scan/", "matmul_reduce_scatter_prefill/"])
def test_missing_internal_boundary(profile, program, expect_error):
    raw, cfg, spans = profile
    raw["kernels"][raw["kernels"].index([program])] = ["unrecognized"]
    with expect_error(ValueError, "Missing"):
        stage_sample(raw, cfg, 0, spans)


def test_matched_chips_across_replays(profile, expect_error):
    raw, cfg, spans = profile
    first, second = stage_sample(raw, cfg, 0, spans)
    for replay in block_replays([first, second]):
        assert replay["chip"] == 15
        # A 5-program MoE with 1 us spacing on chip 0 and 2 us on chip 15.
        pos = next(i for i, c in enumerate(replay["calls"]) if c["block"] == "moe")
        assert replay["chip_ms"][0][pos] == pytest.approx(0.005)
        assert replay["chip_ms"][15][pos] == pytest.approx(0.010)
    second["chip_ms"][16] = second["chip_ms"].pop(0)
    with expect_error(ValueError, "Mismatched chips"):
        block_replays([first, second])
    second["chip_ms"][0] = second["chip_ms"].pop(16)
    second["calls"].reverse()
    with expect_error(ValueError, "Mismatched block"):
        block_replays([first, second])
    second["calls"].reverse()
    second["chip_ms"][0].pop()
    with expect_error(ValueError, "Incomplete block"):
        block_replays([first, second])


def test_profiler_requires_a_stable_owner_map_if_recorded(profile, expect_error):
    raw, cfg, spans = profile
    assert stage_sample(raw, cfg, 0, spans)[0]["owner_chips"] is None
    raw["owner_chips"] = list(reversed(range(16)))
    first = stage_sample(raw, cfg, 0, spans)[0]
    assert first["owner_chips"][0] == 15
    raw["owner_chips"] = list(range(16))
    second = stage_sample(raw, cfg, 0, spans)[0]
    with expect_error(ValueError, "Mismatched chip placement"):
        block_replays([first, second])
    for invalid in ([0] * 16, list(range(1, 17)), list(range(15)), [False, *range(1, 16)]):
        raw["owner_chips"] = invalid
        with expect_error(ValueError, "Invalid chip mapping"):
            stage_sample(raw, cfg, 0, spans)


def test_tail_wait_is_not_counted_twice(profile):
    raw, cfg, spans = profile
    # Chip 15 starts the tail after 2 us and spends 0.5 us in it.
    # Chip 0 launches the tail after 1 us and spends 0.9 us in it.
    records = raw["records"]
    pos = min(
        (j for j, r in enumerate(records) if r[0] == 0 and raw["kernels"][r[-1]] == [MOE[-1]]),
        key=lambda j: records[j][1],
    )
    chip, rid, start, _, rate, src = records[pos]
    records[pos] = (chip, rid, start, start + 900, rate, src)
    # Make the longest combine unique so iteration order cannot decide the chip.
    j = min(
        (j for j, r in enumerate(records) if r[0] == 15 and raw["kernels"][r[-1]] == [MOE[-2]]),
        key=lambda j: records[j][1],
    )
    chip, rid, start, _, rate, src = records[j]
    records[j] = (chip, rid, start, start + 800, rate, src)
    first, second = stage_sample(raw, cfg, 0, spans)
    assert first["ms"] == second["ms"]
    assert len(first["combine_tail"]) == 18
    assert first["combine_tail"][3] == pytest.approx(
        dict(
            combine_kernel_us=0.8,
            combine_chip=15,
            span_us=2.5,
            critical_chip=15,
            critical_combine_us=0.8,
            critical_gap_us=1.2,
            max_tail_chip=0,
            max_tail_combine_us=0.5,
            independent_excess_us=0.4,
            critical_tail_us=0.5,
            max_tail_us=0.9,
            before_max_tail_us=1.0,
            max_before_tail_us=2.0,
        )
    )
    assert second["combine_tail"][3]["max_tail_us"] == pytest.approx(0.5)


def test_routed_payload_uses_all_owners_and_the_slowest_kernel(expect_error):
    # Equal weight bytes per bank, 24 live experts/chip on average, 32 on one chip.
    work = routed_payload(384, 32, 1000.0)
    assert work["total_bytes"] == 384 * 2 * 1536 * 7168 * 9 // 16
    assert work["peak_bank_bytes"] == 49_545_216
    assert work["peak_owner_bytes"] == 396_361_728
    assert work["mean_chip_gbs"] == pytest.approx(297.271296)
    assert work["peak_owner_gbs"] == pytest.approx(396.361728)
    for args in ((385, 24, 1000), (512, 33, 1000), (512, 32, 0), (512, 32, float("nan"))):
        with expect_error(ValueError, "Inconsistent active expert counts|Expected a positive finite kernel duration"):
            routed_payload(*args)


def workload(cfg):
    return [
        dict(layer=i, start=0, active=[32] * 16, assignments=[1600] * 16, tiles=[64] * 16)
        for i, ffn in enumerate(cfg["ffn_layer_types"])
        if ffn == "moe"
    ]


def _timed_stages(profile):
    _, cfg, _ = profile
    work = routing_work(["Flash routed work " + json.dumps(r) for r in workload(cfg)], [[0, 2560]])[0]
    return dict(
        owner_roofline=work,
        host=[66.0, 64.0],
        parts=[{"moe": 32.0}, {"moe": 29.0}],
        moe=[{"combine": 21.0, "rest": 11.0}, {"combine": 17.0, "rest": 12.0}],
    )


def test_sensitivity_reselects_limiting_stage_and_does_not_double_count(profile):
    row = _timed_stages(profile)
    for stage in row["owner_roofline"]["stages"]:
        for layer in stage["layers"]:
            layer["combine_us"] = 2000.0  # independent maxima cannot replace the measured additive window
    report = moe_sensitivity(row)
    routed = report["scenarios"]["routed"]
    assert routed["limiting_stage"] == 1
    floor = 18 * 0.774144
    assert routed["stage_ms"] == pytest.approx([66 - 21 + floor, 64 - 17 + floor])
    assert routed["stage_tps"] == pytest.approx(2560000 / (64 - 17 + floor))
    assert all(stage["weight_limited"] == 18 for stage in report["stages"])
    whole = report["scenarios"]["whole_moe"]
    assert whole["limiting_stage"] == 1
    projections = row["owner_roofline"]["stages"][1]["serial_ms"]["shared_latent_router"]
    assert whole["stage_ms"] == pytest.approx([34 + floor + projections, 35 + floor + projections])


@pytest.mark.parametrize("fault", ["duplicate", "missing_stage", "nan", "extra", "below_floor"])
def test_sensitivity_rejects_mismatched_clocks(profile, fault, expect_error):
    row = _timed_stages(profile)
    if fault == "duplicate":
        row["owner_roofline"]["stages"][1]["rank"] = 0
    elif fault == "missing_stage":
        row["host"].pop()
    elif fault == "nan":
        row["host"][0] = float("nan")
    elif fault == "extra":
        row["moe"][0]["input"] = 1
    else:
        row["moe"][0] = {"combine": 1, "rest": 31}
    with expect_error(ValueError, ".*stage.*"):
        moe_sensitivity(row)


def test_profile_uses_recorded_per_chip_work(profile):
    _, cfg, _ = profile
    rows = workload(cfg)
    lines = ["[1,0]<stdout>:Flash routed work " + json.dumps(row) for row in rows]
    # A second prompt may use the same offsets or retain only a later layer window.
    for prefix, start in (("Flash held-out", 53760), ("Flash handoff", 0)):
        lines.append(f"{prefix} routed work " + json.dumps(dict(rows[0], start=start)))
    bound = routing_work(lines, [[0, 2560]])[0]
    assert len(bound["stages"]) == 2
    for stage in bound["stages"]:
        assert len(stage["layers"]) == 18
        assert stage["routed_weight_ms"] == pytest.approx(18 * 0.774144)
        assert all(r["peak_tiles"] == 64 and r["weight_ms"] > r["compute_ms"] for r in stage["layers"])


@pytest.mark.parametrize("fault", ["duplicate", "missing", "start", "tiles", "owners", "total", "type", "bf8"])
def test_routing_work_rejects_invalid_coverage(profile, fault, expect_error):
    _, cfg, _ = profile
    rows = workload(cfg)
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "start":
        rows[0]["start"] = 2560
    elif fault == "tiles":
        rows[0]["tiles"][0] = 49
    elif fault == "total":
        rows[0]["assignments"][0] += 1
    elif fault == "owners":
        rows[0]["active"].pop()
    elif fault == "bf8":
        rows[0]["routed_weight_format"] = "bfloat8_b"
    else:
        rows[0]["active"][0] = True
    with expect_error(ValueError, ".*"):
        routing_work(["Flash routed work " + json.dumps(row) for row in rows], [[0, 2560]])


def test_coverage_requires_two_matching_bf16_banners():
    logs = [f"[1,{rank}]<stdout>:Flash run rank={rank} F=1 residual=DataType.BFLOAT16" for rank in (1, 0)]
    assert bf16_profile(logs)
    assert not bf16_profile(logs[:1])
    assert not bf16_profile([*logs, *logs])
    for before, after in (("BFLOAT16", "FLOAT32"), ("F=1", "F=4"), ("rank=0", "rank=1")):
        assert not bf16_profile([s.replace(before, after) for s in logs])


@pytest.mark.parametrize("clock,bandwidth", [(0, 512), (float("inf"), 512), (1.35, float("nan")), (1.35, -1)])
def test_bad_cost_assumptions(clock, bandwidth, expect_error):
    with expect_error(ValueError, "positive finite"):
        operation_costs(clock, dram_gbs=bandwidth)


def test_program_floors_use_active_workers_and_kernel_fidelity():
    costs = {(c["block"], c["region"]): c for c in operation_costs(1.35)}
    dense = costs["ffn", "up"]
    assert dense["workers"] == 110 and dense["fidelity"] == "HiFi4"
    assert dense["compute_us"] == pytest.approx(2 * 640 * 5632**2 / (110 * 1024 * 1350))
    assert dense["weight_bytes"] == 176**2 * 1088
    assert dense["dram_bytes"] == dense["weight_bytes"] + 640 * 1408 * 2
    assert dense["estimate_us"] == dense["compute_us"]
    main = costs["gdp", "projection"]
    assert main["compute_us"] == pytest.approx(0.75 * dense["compute_us"])
    scan = costs["gdp", "scan"]
    assert scan["workers"] == 48 and scan["fidelity"] == "HiFi4"
    assert scan["compute_us"] == pytest.approx(92.44, abs=0.01)
    assert scan["dram_bytes"] == 60 * 12 * 128 * 32 * 2
    qkv = costs["dsa", "projection"]
    assert qkv["workers"] == 60 and qkv["weight_reads"] == 4
    assert qkv["compute_us"] == pytest.approx(4 * 23 * 44 * 2 * 32**3 / (1024 * 1350))
    assert qkv["weight_bytes"] == 4 * 44 * 272 * 1088
    assert qkv["dram_bytes"] == qkv["weight_bytes"] + 640 * 1408 * 2
    for name, workers, columns, tiles in (
        ("index_key", 10, 128, 2),
        ("index_query", 55, 1024, 3),
        ("index_weight", 5, 32, 1),
    ):
        index = costs["dsa", name]
        assert index["calls"] == 6 and index["workers"] == workers
        assert index["fidelity"] == "HiFi2" and index["weight_reads"] == 1
        assert index["compute_us"] == pytest.approx(4 * tiles * 44 * 32 / 1350)
        assert index["dram_bytes"] == 2 * 1408 * (640 + columns)
    for key in (("ffn", "down"), ("dsa", "output"), ("gdp", "output")):
        assert costs[key]["workers"] == 110 and costs[key]["weight_reads"] == 1
    assert costs["ffn", "down"]["estimate_us"] == dense["compute_us"]
    assert costs["read", "read"]["dram_us"] == pytest.approx(21.12)
    assert costs["write", "write"]["estimate_us"] == pytest.approx(24.64)
    assert costs["moe", "input"]["dram_us"] == pytest.approx(17.6)
    assert costs["moe", "input"]["estimate_us"] == pytest.approx(54.0672)
    head, tail = costs["moe", "head"], costs["moe", "tail"]
    assert head["workers"] == tail["workers"] == 110
    assert head["peak_tile_products"] == dict(up=2816, down=1792, router=176)
    assert head["compute_us"] == pytest.approx(((2816 + 1792) * 32 + 176 * 48) / 1350)
    assert head["weight_bytes"] == 23744512 + 1441792
    assert head["input_bytes"] == 2 * 640 * (2 * 5632 + 1408)
    assert tail["compute_us"] == pytest.approx(4 * 24 * 4 * 32 / 1350)
    assert tail["weight_bytes"] == 48 * 44 * 1088
    assert tail["input_bytes"] == (160 * 1536 + 640 * 1408) * 2
    slow = {(c["block"], c["region"]): c for c in operation_costs(0.675)}
    assert slow["gdp", "projection"]["compute_us"] == pytest.approx(2 * main["compute_us"])
    assert slow["moe", "input"]["estimate_us"] == costs["moe", "input"]["estimate_us"]


def test_summary_storage_tracks_one_seed_per_segment_and_aliasing(expect_error):
    for start in range(0, 2560, 32):
        for parallel in (False, True):
            for shared in (False, True):
                model = summary_storage(start, parallel=parallel, shared=shared)
                state = 12 * 2 * 128 * 128 * 4 * (1 if shared else 2)
                assert model["workers"] == (96 if parallel else 48)
                assert model["state_per_worker_bytes"] * model["workers"] == model["state_per_chip_bytes"] == state
                assert model["updates"] == 60 and model["update_pack_bytes"] == state * 60
                expected = [state] * 4
                if start % 640:
                    expected[start // 640] += state
                assert model["seed_pack_bytes_by_rank"] == expected
    for start in (-32, 15, 0.0, 1048576 - 2560 + 32):
        with expect_error(ValueError, "complete aligned"):
            summary_storage(start, parallel=False, shared=False)
    with expect_error(ValueError, "boolean GDP"):
        summary_storage(0, parallel=1, shared=False)


def test_kda_summary_assigns_one_path_per_worker_without_changing_total_work():
    def scan(parallel):
        return next(c for c in operation_costs(1.35, parallel_summary_paths=parallel) if c["region"] == "scan")

    original, parallel = scan(False), scan(True)
    assert parallel["workers"] == 96
    assert parallel["compute_us"] == pytest.approx(original["compute_us"] / 2)
    assert parallel["fidelity"] == original["fidelity"] == "HiFi4"
    assert parallel["dram_bytes"] == original["dram_bytes"]


def test_two_input_head_preserves_tp_bytes_and_removes_dram_round_trip():
    def moe(paired):
        return {
            c["region"]: c
            for c in operation_costs(1.35, moe_shared_reuse=True, moe_head_gather=paired)
            if c["block"] == "moe"
        }

    old, paired = moe(False), moe(True)
    assert "input" not in paired and paired["tail"] == old["tail"]
    assert paired["head"]["weight_bytes"] == old["head"]["weight_bytes"]
    assert paired["head"]["compute_us"] == old["head"]["compute_us"]
    size = 640 * 1408 * 2
    assert paired["head"]["input_bytes"] == 2 * size
    assert paired["head"]["tp_bytes"] == old["head"]["tp_bytes"] + old["input"]["tp_bytes"] == 6 * size
    assert old["head"]["dram_bytes"] + old["input"]["dram_bytes"] - paired["head"]["dram_bytes"] == 8 * size


def test_tp_floor_matches_four_chip_ring_payloads(expect_error):
    costs = {(c["block"], c["region"]): c for c in operation_costs(1.35)}
    assert sum(c["tp_us"] is not None for c in costs.values()) == 12
    assert costs["moe", "head"]["tp_us"] == pytest.approx(54.0672)
    for key in (("gdp", "projection"), ("gdp", "output"), ("moe", "input"), ("ffn", "up"), ("ffn", "down")):
        assert costs[key]["tp_bytes"] == 3 * 640 * 1408 * 2
        assert costs[key]["tp_us"] == pytest.approx(54.0672)
    assert costs["dsa", "projection"]["tp_bytes"] == 3 * 160 * 8704 * 2
    assert costs["moe", "tail"]["tp_bytes"] == 3 * 160 * 1536 * 2
    assert costs["gdp", "output"]["estimate_us"] == costs["gdp", "output"]["tp_us"]
    assert costs["dsa", "projection"]["estimate_us"] == costs["dsa", "projection"]["compute_us"]
    assert costs["read", "read"]["tp_us"] is None
    slow = {(c["block"], c["region"]): c for c in operation_costs(1.35, link_gbs=12.5)}
    for key, cost in costs.items():
        assert slow[key]["dram_us"] == cost["dram_us"]
        assert slow[key]["compute_us"] == cost["compute_us"]
        assert slow[key]["estimate_us"] == pytest.approx(
            max(cost["dram_us"], cost["compute_us"] or 0, 2 * (cost["tp_us"] or 0), 2 * cost.get("ring_us", 0))
        )
    for speed in (0, float("inf"), float("nan")):
        with expect_error(ValueError, "Expected positive finite"):
            operation_costs(1.35, link_gbs=speed)


def test_program_costs_use_the_selected_chip_and_same_call_count(profile, expect_error):
    raw, cfg, spans = profile
    sample = stage_sample(raw, cfg, 0, spans)[0]
    row = {k: [v] for k, v in sample.items()}
    row.update(mode="pipeline", start=0, end=2560)
    result = compare_programs(row, 0)
    for r in result:
        assert r["measured_us"] > 0
        assert r["gap_ms"] == pytest.approx((r["measured_us"] - r["estimate_us"]) * r["calls"] / 1000)
    assert [r["measured_us"] for r in result if r["region"] == "scan"] == pytest.approx([2])
    assert [r["measured_us"] for r in result if r["region"].startswith("index_")] == pytest.approx([2, 2, 2])
    row["indexer"][0]["index_query"] += 1
    with expect_error(ValueError, "Indexer timing"):
        compare_programs(row, 0)
    row["indexer"][0]["index_query"] -= 1
    row["residual_calls"][0]["write"].pop()
    with expect_error(ValueError, "write interval"):
        compare_programs(row, 0)
    row["end"] = 2559
    with expect_error(ValueError, "full F1"):
        compare_programs(row, 0)


def _schedule_sample(profile):
    row = _timed_stages(profile)
    row.update(mode="pipeline", start=0, end=2560, clock_ghz=[1.35, 1.35])
    return row


def test_scan_model_uses_recorded_worker_count_per_stage(profile):
    row = _schedule_sample(profile)
    parallel = dict(row, parallel_summary_paths=[False, True])
    assert schedule_estimate(parallel, 0) == schedule_estimate(row, 0)
    assert schedule_estimate(parallel, 1) == schedule_estimate(row, 1, parallel_summary_paths=True)
    assert schedule_estimate(parallel, 1, parallel_summary_paths=False) == schedule_estimate(row, 1)
    for enabled, workers in ((False, 48), (True, 96)):
        sample = dict(_profiled_schedule(profile), parallel_summary_paths=[enabled])
        scan = next(c for c in compare_programs(sample, 0) if c["region"] == "scan")
        assert scan["workers"] == workers


def test_shared_input_reuse_removes_one_read_without_changing_math_or_historical_times(profile):
    raw, cfg, spans = profile
    measured = {k: [v] for k, v in stage_sample(raw, cfg, 0, spans)[0].items()}
    measured.update(mode="pipeline", start=0, end=2560)
    before = compare_programs(measured, 0)
    after = compare_programs(dict(measured, moe_shared_reuse=[True, False]), 0)
    for a, b in zip(before, after, strict=True):
        if a["region"] == "head":
            assert a["measured_us"] == b["measured_us"]
            assert a["weight_bytes"] == b["weight_bytes"]
            assert a["compute_us"] == b["compute_us"] == b["estimate_us"]
            assert a["dram_bytes"] - b["dram_bytes"] == 640 * 5632 * 2
            assert b["input_bytes"] == 640 * (5632 + 1408) * 2
        else:
            assert a == b
    # At peak bandwidth, math still costs more. Reducing DRAM pressure
    # changes the estimate only when memory limits the head.
    row = _schedule_sample(profile)
    reused = dict(row, moe_shared_reuse=[True, False])
    assert schedule_estimate(row, 0) == schedule_estimate(reused, 0)
    assert schedule_estimate(row, 1, dram_gbs=256) == schedule_estimate(reused, 1, dram_gbs=256)
    delta = schedule_estimate(row, 0, dram_gbs=256)["stage_ms"] - schedule_estimate(reused, 0, dram_gbs=256)["stage_ms"]
    assert delta == pytest.approx(18 * 640 * 5632 * 2 / 256e6)


def test_shared_shortcut_read_removes_exactly_one_triplet_per_moe(profile):
    row = _schedule_sample(profile)
    row["wide_mix_l1"] = [True, True]
    base = [schedule_estimate(row, rank) for rank in (0, 1)]
    row["shared_shortcut_read"] = [False, True]
    assert base[0] == schedule_estimate(row, 0)
    changed = schedule_estimate(row, 1)
    saved = 18 * 3 * 640 * 1408 * 2
    assert base[1]["stage_ms"] - changed["stage_ms"] == pytest.approx(saved / 512e6)
    assert changed["parts_ms"]["read"] == pytest.approx((64 * 4 - 18 * 3) * 640 * 1408 * 2 / 512e6)


def test_l1_mixture_removes_one_bf16_round_trip_only_from_the_recorded_stage(profile):
    row = _schedule_sample(profile)
    old = [schedule_estimate(row, rank) for rank in (0, 1)]
    row["wide_mix_l1"] = [True, False]
    new = schedule_estimate(row, 0)
    assert old[1] == schedule_estimate(row, 1)
    assert old[0]["stage_ms"] - new["stage_ms"] == pytest.approx(0.45056)
    assert new["parts_ms"]["read"] == pytest.approx(64 * 0.01408)
    raw, cfg, spans = profile
    measured = {k: [v] for k, v in stage_sample(raw, cfg, 0, spans)[0].items()}
    measured.update(mode="pipeline", start=0, end=2560)
    before = compare_programs(measured, 0)
    after = compare_programs(dict(measured, wide_mix_l1=[True, False]), 0)
    for a, b in zip(before, after, strict=True):
        if a["block"] == "read":
            assert a["measured_us"] == b["measured_us"]
            assert a["dram_bytes"] - b["dram_bytes"] == 2 * 640 * 1408 * 2
        else:
            assert a == b


@pytest.mark.parametrize(
    "prior, active, peak",
    [
        (0, 16, 2),
        (2560, 16, 2),
        (5120, 32, 3),
        (51200, 176, 9),
        (158720, 512, 24),
        (161280, 512, 24),
        (512000, 1616, 75),
        (1044480, 3280, 151),
    ],
)
def test_score_uses_the_full_ring_and_only_live_bands(prior, active, peak):
    # Counts from indexer_ring_schedule::for_lane with 2 blocks × 11 columns,
    # 208 units per shard and a 160-row block-cyclic run.
    cost = indexer_score_cost(prior, 1.35)
    end = prior + 2560
    assert cost["workers"] == 110 and cost["fidelity"] == "HiFi2"
    assert cost["calls"] == 6 and cost["key_chunk"] == 320
    assert (cost["active_units"], cost["max_units"]) == (active, peak)
    assert cost["compute_us"] == pytest.approx(peak * 8 * 4 * 10 * 32 / 1350)
    assert cost["key_bytes"] == end * 136
    assert cost["remote_bytes"] == 15 * end * 136 // 16
    assert cost["direction_bytes"] == 8 * end * 136 // 16
    assert cost["score_bytes"] == 160 * end * 2
    assert cost["maxima_bytes"] == (160 * (end // 32) * 2 if end >= 163840 else 0)
    assert cost["dram_us"] == pytest.approx((end * (272 + 320) + cost["maxima_bytes"]) / 512000)
    assert cost["tp_us"] is None
    assert cost["ring_us"] == pytest.approx(cost["direction_bytes"] / 50000)
    assert cost["estimate_us"] == max(cost["compute_us"], cost["dram_us"], cost["ring_us"])
    slow = indexer_score_cost(prior, 1.35, link_gbs=12.5)
    assert slow["ring_us"] == 2 * cost["ring_us"] and slow["dram_us"] == cost["dram_us"]


@pytest.mark.parametrize("prior", [-2560, 1, 2559, 1047040, 1048576, 0.0, False])
def test_score_requires_a_live_full_chunk(prior, expect_error):
    with expect_error(ValueError, "complete aligned"):
        indexer_score_cost(prior, 1.35)


def test_schedule_charges_ring_scoring_once_at_the_measured_kv(profile):
    first = _schedule_sample(profile)
    deep = dict(first, start=512000, end=514560)
    a, b = (schedule_estimate(row, 0) for row in (first, deep))
    extra = 6 * (699.8016 - 2 * 8 * 4 * 10 * 32 / 1350) / 1000
    assert b["parts_ms"]["dsa"] - a["parts_ms"]["dsa"] == pytest.approx(extra)
    assert b["stage_ms"] - a["stage_ms"] == pytest.approx(extra)
    assert schedule_estimate(deep, 0, link_gbs=12.5)["parts_ms"]["dsa"] > b["parts_ms"]["dsa"]


def test_schedule_uses_disjoint_regions_at_one_clock(profile):
    row = _schedule_sample(profile)
    result = schedule_estimate(row, 0)
    assert result["hifi4_tflops"] == pytest.approx(165.888)
    assert result["weight_limited"] == 18
    times = result["parts_ms"]
    assert times["routed"] == pytest.approx(18 * 32 * (2 * 7168 * 1536) * 9 / 16 / 512e6)
    assert result["tp_gbs"] == 100
    assert times["shared_gather"] == pytest.approx(18 * 0.0540672)
    assert times["read"] + times["write"] == pytest.approx(64 * 0.02112 + 46 * 0.02464)
    modeled = sum(c["calls"] * c["estimate_us"] for c in operation_costs(1.35)) / 1000
    assert result["stage_ms"] == pytest.approx(modeled + times["routed"])
    assert times["shared_latent_router"] == pytest.approx(18 * (115.48444444444445 + 14.7456) / 1000)
    # Slow only DRAM. The scan and dense projections remain compute limited.
    slow = schedule_estimate(row, 0, dram_gbs=0.8 * 512)["parts_ms"]
    # At 80% DRAM bandwidth the five-worker index weight matmul
    # crosses from compute to input bandwidth limited.
    weight = next(c for c in operation_costs(1.35) if c["region"] == "index_weight")
    delta = (weight["dram_us"] / 0.8 - weight["compute_us"]) * 6 / 1000
    assert delta > 0 and slow["dsa"] == pytest.approx(times["dsa"] + delta)
    # The latent tail and shared gather remain link limited.
    for k in ("gdp", "ffn", "shared_gather", "shared_latent_router"):
        assert slow[k] == pytest.approx(times[k])
    for k in ("routed", "read", "write"):
        assert slow[k] == pytest.approx(times[k] / 0.8)


def _profiled_schedule(profile):
    raw, cfg, spans = profile
    sample = stage_sample(raw, cfg, 0, spans)[0]
    row = _schedule_sample(profile)
    row.update({k: [v] for k, v in sample.items()})
    row.update(total=[sample["ms"]], host=[sample["ms"] + 0.38], clock_ghz=[1.35])
    return row


@pytest.mark.parametrize("bandwidth", [512, 409.6])
def test_schedule_comparison_keeps_all_unmodeled_intervals(profile, bandwidth):
    row = _profiled_schedule(profile)
    original = json.dumps(row, sort_keys=True)
    result = schedule_comparison(row, 0, dram_gbs=bandwidth)
    assert json.dumps(row, sort_keys=True) == original
    assert sum(result["original_ms"].values()) == pytest.approx(
        schedule_estimate(row, 0, dram_gbs=bandwidth)["stage_ms"]
    )
    for block, ms in row["parts"][0].items():
        assert result["covered_ms"][block] + result["omitted_ms"][block] == pytest.approx(ms)
    omitted = result["omitted_ms"]
    assert omitted["moe"] == pytest.approx(row["moe"][0]["dispatch"])
    assert omitted["ffn"] == pytest.approx(row["breakdown"][0]["ffn"]["activation"])
    assert omitted["read"] == omitted["write"] == 0
    assert result["outside_ms"] == pytest.approx(0.38)
    assert result["both_with_remainder_ms"] == pytest.approx(
        sum(result["both_ms"].values()) + sum(omitted.values()) + 0.38
    )
    # The head absorbs the standalone gather. Nothing else changes in that step.
    for step, after, block in (
        ("serial_summary_ms", "paired_head_ms", "moe"),
        ("paired_head_ms", "both_ms", "gdp"),
        ("serial_summary_ms", "current_ms", "gdp"),
        ("current_ms", "both_ms", "moe"),
    ):
        assert {k for k in result[step] if result[step][k] != result[after][k]} == {block}
    assert result["current_ms"]["moe"] - result["paired_head_ms"]["moe"] == pytest.approx(18 * 0.0540672)
    assert result["paired_head_ms"]["gdp"] - result["both_ms"]["gdp"] == pytest.approx(20 * 0.0462222222222)


def test_routed_weight_requirement_is_conditional_on_positive_stage_budget(profile, expect_error):
    row = _profiled_schedule(profile)
    result = schedule_comparison(row, 0)
    weights = 18 * 32 * 2 * 1536 * 7168 * 9 // 16
    assert result["peak_weight_bytes"] == weights
    assert result["target_ms"] is result["routed_budget_ms"] is result["required_weight_gbs"] is None
    scenario = schedule_comparison(row, 0, target_tps=64_000)
    assert scenario["target_ms"] == 40
    assert scenario["current_ms"] == result["current_ms"]
    routed = weights / 512e6
    available = 40 - (sum(result["current_ms"].values()) - routed)
    assert scenario["routed_budget_ms"] == pytest.approx(available)
    assert scenario["required_weight_gbs"] == pytest.approx(weights / (available * 1e6))
    # If other work exhausts the budget even an infinite weight rate would fail.
    short = schedule_comparison(row, 0, target_tps=256_000)
    assert short["target_ms"] == 10 and short["routed_budget_ms"] < 0 and short["required_weight_gbs"] is None
    for invalid in (0, float("inf"), -1, float("nan")):
        with expect_error(ValueError, "positive finite stage target"):
            schedule_comparison(row, 0, target_tps=invalid)


def test_schedule_comparison_keeps_prior_changes_and_rejects_overlap(profile, expect_error):
    row = _profiled_schedule(profile)
    row.update(shared_shortcut_read=[True], wide_mix_l1=[True], index_key_row_scatter=[True], moe_shared_reuse=[True])
    result = schedule_comparison(row, 0)
    assert result["original_ms"] == result["serial_summary_ms"]
    row["parallel_summary_paths"] = [True]
    result = schedule_comparison(row, 0)
    assert result["original_ms"] == result["current_ms"]
    row["total"][0] += 1
    with expect_error(ValueError, "Incomplete measured stage"):
        schedule_comparison(row, 0)
    row["total"][0] -= 1
    row["moe"][0]["combine"] += 1
    with expect_error(ValueError, "invalid moe"):
        schedule_comparison(row, 0)


def test_schedule_recomputes_down_work_from_owner_tiles(profile):
    row = _schedule_sample(profile)
    layer = row["owner_roofline"]["stages"][1]["layers"][0]
    layer.update(peak=20, load=8156, peak_tiles=268)
    # Previous floors were calculated at a different fixed clock.
    layer.update(compute_ms=999, weight_ms=1000)
    result = schedule_estimate(row, 1)
    expected = 2 * 7168 * 1536 * 268 * 32 / (48 * 4096 * 1.35e6)
    assert result["weight_limited"] == 17
    assert result["parts_ms"]["routed"] == pytest.approx(17 * 0.774144 + expected)


@pytest.mark.parametrize("fault", ["short", "unprofiled", "wrong_rank", "missing", "duplicate", "wrong_layer"])
def test_schedule_requires_one_full_stage(profile, fault, expect_error):
    row = _schedule_sample(profile)
    owner = row["owner_roofline"]["stages"][0]
    if fault == "short":
        row["end"] -= 1
    elif fault == "unprofiled":
        owner["layers"][0]["peak_tiles"] = None
    elif fault == "wrong_rank":
        owner["rank"] = 1
    elif fault == "missing":
        owner["layers"].pop()
    elif fault == "duplicate":
        owner["layers"][0] = owner["layers"][1]
    else:
        owner["layers"][0]["layer"] = 26
    with expect_error(ValueError, "full F1|distinct routed"):
        schedule_estimate(row, 0)
